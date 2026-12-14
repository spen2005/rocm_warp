# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wave32-packed (block_dim=128) + wave-owned LDS row accumulator for 2D (nworld, 32) tiled kernels on gfx1201."""

from __future__ import annotations

import re

from warp._src.hip_linesearch_efc import (
    _callees_wave32_safe,
    _eligible_common,
    _lower_tiles_to_wave32,
    _strip_cpp_line_comments,
)
from warp._src.types import array, float32, matches_array_class

_TID2D_LOWERED_RE = re.compile(
    r"\b(?P<w>var_\d+)\s*=\s*static_cast<wp::int32>\(_idx\s*>>\s*5\)\s*;\s*"
    r"(?P<tid>var_\d+)\s*=\s*static_cast<wp::int32>\(_idx\s*&\s*31\)\s*;"
)

_WAVE_BARRIER_TOKEN = "__builtin_amdgcn_wave_barrier()"


def _const_int_map(code_only: str) -> dict[str, int]:
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*(-?\d+)\s*;", code_only)}


def _const_zero_floats(code_only: str) -> set[str]:
    return set(re.findall(r"\bconst\s+wp::float32\s+(var_\d+)\s*=\s*0\.0f?\s*;", code_only))


def _same_bound(a: str, b: str, const_ints: dict[str, int]) -> bool:
    if a == b:
        return True
    return a in const_ints and b in const_ints and const_ints[a] == const_ints[b]


def _project_tiled_lm_solve_wave32(adj, options, forward_body: str):
    """Emit a gfx1201 block_dim=128 (4 waves/WG) register-resident wave32 sibling for 1D tiled LM normal-equation solves.

    Structurally matches any 1D block_dim=32 tiled kernel computing:
      JtJ = J^T J, A = JtJ + lam * I, g = J^T r, L = chol(A),
      delta = chol_solve(L, -g), pred_red = 0.5 * sum(delta * (lam * delta - g))
    for contiguous FP32 tiles with 2 <= DOF <= 16, 1 <= RES <= 64, RES * DOF <= 512.
    """
    if (
        adj.kernel_dim != 1
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or len(adj.args) != 5
    ):
        return None

    expected_ndims = (3, 3, 1, 2, 1)
    arg_vars: list[str] = []
    for arg, ndim in zip(adj.args, expected_ndims, strict=True):
        if not (matches_array_class(arg.type, array) and arg.type.ndim == ndim and arg.type.dtype == float32):
            return None
        arg_vars.append(f"var_{arg.label}")
    j_arg, r_arg, lam_arg, dq_arg, pred_arg = arg_vars

    code_only = _strip_cpp_line_comments(forward_body)

    # Must have a single 1D tid binding and no extra global ops/atomics.
    tid_m = re.findall(r"\b(var_\d+)\s*=\s*builtin_tid1d\(\)\s*;", code_only)
    if len(tid_m) != 1 or "atomic_" in code_only:
        return None
    row_var = tid_m[0]

    # Match tile_load of J (RES, DOF) and r (RES, 1).
    j_load = re.search(
        rf"\b(var_\d+)\s*=\s*wp::view\(\s*{re.escape(j_arg)}\s*,\s*{re.escape(row_var)}\s*\)\s*;.*?"
        r"\b(var_\d+)\s*=\s*wp::tile_load<wp::float32,\s*true,\s*false,\s*(\d+),\s*(\d+)>\(\s*\1\s*,",
        code_only,
        re.DOTALL,
    )
    if not j_load:
        return None
    j_tile = j_load.group(2)
    res_dim = int(j_load.group(3))
    dof_dim = int(j_load.group(4))
    if not (2 <= dof_dim <= 16 and 1 <= res_dim <= 64 and res_dim * dof_dim <= 512):
        return None

    r_load = re.search(
        rf"\b(var_\d+)\s*=\s*wp::view\(\s*{re.escape(r_arg)}\s*,\s*{re.escape(row_var)}\s*\)\s*;.*?"
        rf"\b(var_\d+)\s*=\s*wp::tile_load<wp::float32,\s*true,\s*false,\s*{res_dim},\s*1>\(\s*\1\s*,",
        code_only,
        re.DOTALL,
    )
    if not r_load:
        return None
    r_tile = r_load.group(2)

    # Confirm exact op counts (no extra loads/stores/cholesky/matmuls).
    if (
        len(re.findall(r"\bwp::tile_load<", code_only)) != 2
        or len(re.findall(r"\bwp::tile_store<", code_only)) != 1
        or len(re.findall(r"\bwp::array_store\(", code_only)) != 1
        or len(re.findall(r"\bwp::tile_matmul_acc\(", code_only)) != 2
        or len(re.findall(r"\bwp::tile_cholesky<false>\(", code_only)) != 1
        or len(re.findall(r"\bwp::tile_cholesky_solve<false>\(", code_only)) != 1
        or len(re.findall(r"\bwp::tile_diag_add\(", code_only)) != 1
        or len(re.findall(r"\bwp::tile_sum\(", code_only)) != 1
    ):
        return None

    # Verify Jt = tile_transpose(J), JtJ = Jt @ J, A = diag_add(JtJ, diag), g = Jt @ r,
    # rhs = neg(g), L = chol(A), delta = chol_solve(L, rhs), store(dq[row], delta),
    # diff = sub(lambda_delta, g), prod = mul(delta, diff), pred[row] = 0.5 * sum(prod)[0].
    jt_m = re.search(rf"\b(var_\d+)\s*=\s*wp::tile_transpose\(\s*{re.escape(j_tile)}\s*\)\s*;", code_only)
    if not jt_m:
        return None
    jt_tile = jt_m.group(1)

    jtj_m = re.search(
        rf"wp::tile_matmul_acc\([^,]+,[^,]+,[^,]+,\s*{re.escape(jt_tile)}\s*,\s*{re.escape(j_tile)}\s*,\s*(var_\d+)\s*,",
        code_only,
    )
    jtr_m = re.search(
        rf"wp::tile_matmul_acc\([^,]+,[^,]+,[^,]+,\s*{re.escape(jt_tile)}\s*,\s*{re.escape(r_tile)}\s*,\s*(var_\d+)\s*,",
        code_only,
    )
    if not jtj_m or not jtr_m:
        return None
    jtj_tile = jtj_m.group(1)

    diag_m = re.search(rf"\b(var_\d+)\s*=\s*wp::tile_diag_add\(\s*{re.escape(jtj_tile)}\s*,\s*(var_\d+)\s*,\s*\1\s*\)\s*;", code_only)
    if not diag_m:
        return None
    a_tile = diag_m.group(1)

    chol_m = re.search(rf"\b(var_\d+)\s*=\s*wp::tile_cholesky<false>\([^,]+,[^,]+,[^,]+,\s*{re.escape(a_tile)}\s*,\s*\1\s*\)\s*;", code_only)
    if not chol_m:
        return None
    l_tile = chol_m.group(1)

    neg_m = re.search(r"\b(var_\d+)\s*=\s*wp::tile_unary_map\(\s*wp::neg\s*,\s*(var_\d+)\s*\)\s*;", code_only)
    if not neg_m:
        return None
    rhs_tile, g_tile = neg_m.group(1), neg_m.group(2)

    solve_m = re.search(
        rf"\b(var_\d+)\s*=\s*wp::tile_cholesky_solve<false>\([^,]+,\s*{re.escape(l_tile)}\s*,\s*{re.escape(rhs_tile)}\s*,\s*\1\s*\)\s*;",
        code_only,
    )
    if not solve_m:
        return None
    delta_tile = solve_m.group(1)

    if not re.search(
        rf"\b(var_\d+)\s*=\s*wp::view\(\s*{re.escape(dq_arg)}\s*,\s*{re.escape(row_var)}\s*\)\s*;.*?"
        rf"wp::tile_store<wp::float32,\s*true,\s*false>\(\s*\1\s*,\s*var_\d+\s*,\s*{re.escape(delta_tile)}\s*\)\s*;",
        code_only,
        re.DOTALL,
    ):
        return None

    sub_m = re.search(rf"\b(var_\d+)\s*=\s*wp::tile_binary_map\(\s*wp::sub\s*,\s*(var_\d+)\s*,\s*{re.escape(g_tile)}\s*\)\s*;", code_only)
    if not sub_m:
        return None
    diff_tile = sub_m.group(1)

    mul_m = re.search(rf"\b(var_\d+)\s*=\s*wp::tile_binary_map\(\s*wp::mul\s*,\s*{re.escape(delta_tile)}\s*,\s*{re.escape(diff_tile)}\s*\)\s*;", code_only)
    if not mul_m:
        return None
    prod_tile = mul_m.group(1)

    sum_m = re.search(rf"\b(var_\d+)\s*=\s*wp::tile_sum\(\s*{re.escape(prod_tile)}\s*\)\s*;", code_only)
    if not sum_m:
        return None

    if not re.search(rf"wp::array_store\(\s*{re.escape(pred_arg)}\s*,\s*{re.escape(row_var)}\s*,", code_only):
        return None
    if not re.search(rf"wp::address\(\s*{re.escape(lam_arg)}\s*,\s*{re.escape(row_var)}\s*\)", code_only):
        return None
    if "const wp::float32" not in code_only or "= 0.5;" not in code_only:
        return None

    j_elems = res_dim * dof_dim
    # For small DOF (2 <= DOF <= 8) where 32 problems' J fits in <= 12 KB LDS (5+ WGs/CU on RDNA4),
    # assign 1 thread per problem (block_dim=32, 32 problems/wave32) with direct __shared__ indexing
    # (guaranteed ds_load_b32/ds_store_b128, zero flat_load, zero readlane/s_wait_alu, 100% lane utilization).
    if dof_dim <= 8 and j_elems * 32 <= 3072:
        tri_elems = dof_dim * (dof_dim + 1) // 2
        j_wave_elems = 32 * j_elems
        dq_wave_elems = 32 * dof_dim

        def _tri(r: int, c: int) -> int:
            return r * (r + 1) // 2 + c

        j_loads = "\n            ".join(
            f"const float j_{i} = wp_lm_J.f[wp_j_off + k * {dof_dim} + {i}];" for i in range(dof_dim)
        )
        jtj_lines: list[str] = []
        for i in range(dof_dim):
            jtj_lines.append(f"wp_g[{i}] = fmaf(j_{i}, rk, wp_g[{i}]);")
            for c in range(i + 1):
                jtj_lines.append(f"wp_a[{_tri(i, c)}] = fmaf(j_{i}, j_{c}, wp_a[{_tri(i, c)}]);")
        jtj_code = "\n            ".join(jtj_lines)

        diag_add_code = "\n        ".join(f"wp_a[{_tri(i, i)}] += wp_lam;" for i in range(dof_dim))

        chol_lines: list[str] = []
        for j in range(dof_dim):
            s = f"wp_a[{_tri(j, j)}]"
            for k in range(j):
                s = f"fmaf(-wp_a[{_tri(j, k)}], wp_a[{_tri(j, k)}], {s})"
            chol_lines.append(f"const float wp_s{j} = {s};")
            chol_lines.append(f"const float wp_id{j} = rsqrtf(wp_s{j});")
            chol_lines.append(f"wp_a[{_tri(j, j)}] = wp_s{j} * wp_id{j};")
            for i in range(j + 1, dof_dim):
                v = f"wp_a[{_tri(i, j)}]"
                for k in range(j):
                    v = f"fmaf(-wp_a[{_tri(i, k)}], wp_a[{_tri(j, k)}], {v})"
                chol_lines.append(f"wp_a[{_tri(i, j)}] = ({v}) * wp_id{j};")
        chol_code = "\n        ".join(chol_lines)

        fwd_lines: list[str] = []
        for i in range(dof_dim):
            s = f"-wp_g[{i}]"
            for k in range(i):
                s = f"fmaf(-wp_a[{_tri(i, k)}], wp_x[{k}], {s})"
            fwd_lines.append(f"wp_x[{i}] = ({s}) * wp_id{i};")
        fwd_code = "\n        ".join(fwd_lines)

        bwd_lines: list[str] = []
        for i in range(dof_dim - 1, -1, -1):
            s = f"wp_x[{i}]"
            for k in range(i + 1, dof_dim):
                s = f"fmaf(-wp_a[{_tri(k, i)}], wp_x[{k}], {s})"
            bwd_lines.append(f"wp_x[{i}] = ({s}) * wp_id{i};")
        bwd_code = "\n        ".join(bwd_lines)

        dq_lds_stores = "\n        ".join(
            f"wp_lm_J.f[wp_lane * {dof_dim} + {i}] = wp_x[{i}];" for i in range(dof_dim)
        )
        pred_terms = " + ".join(f"(wp_x[{i}] * fmaf(wp_lam, wp_x[{i}], -wp_g[{i}]))" for i in range(dof_dim))

        storage_str = f"__shared__ union {{ float f[{j_wave_elems}]; float4 f4[{j_wave_elems >> 2}]; }} wp_lm_J;"
        reset_str = ""
        r_wave_elems = 32 * res_dim
        if res_dim <= 16:
            r_stage_code = f"""
        const float* __restrict__ wp_r_base = {r_arg}.data + static_cast<size_t>(wp_base_row) * {res_dim};
        if (wp_full_wave) {{
            if ((reinterpret_cast<size_t>(wp_r_base) & 15u) == 0u) {{
                const float4* __restrict__ wp_r4 = reinterpret_cast<const float4*>(wp_r_base);
                constexpr int wp_r_vec4 = {r_wave_elems} >> 2;
                #pragma unroll
                for (int idx = wp_lane; idx < wp_r_vec4; idx += 32)
                    wp_lm_J.f4[idx] = wp_r4[idx];
            }} else {{
                #pragma unroll
                for (int idx = wp_lane; idx < {r_wave_elems}; idx += 32)
                    wp_lm_J.f[idx] = wp_r_base[idx];
            }}
        }} else {{
            const int wp_rem_r = (wp_n_batch - wp_base_row) * {res_dim};
            for (int idx = wp_lane; idx < {r_wave_elems}; idx += 32)
                wp_lm_J.f[idx] = (idx < wp_rem_r) ? wp_r_base[idx] : 0.0f;
        }}
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        float wp_r[{res_dim}];
        const int wp_r_off = wp_lane * {res_dim};
        #pragma unroll
        for (int k = 0; k < {res_dim}; ++k)
            wp_r[k] = wp_lm_J.f[wp_r_off + k];
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");"""
            r_ptr_decl = ""
            rk_expr = "wp_r[k]"
            k_unroll = "#pragma unroll 2"
        else:
            r_stage_code = ""
            r_ptr_decl = f"const float* __restrict__ wp_r_ptr = {r_arg}.data + static_cast<size_t>(wp_row) * {res_dim};"
            rk_expr = "wp_valid ? wp_r_ptr[k] : 0.0f"
            k_unroll = "#pragma unroll 1"

        body = f"""
        const int wp_n_batch = static_cast<int>(dim.shape[0]);
        const int wp_lane = static_cast<int>(threadIdx.x & 31);
        const int wp_base_row = static_cast<int>(_idx & ~static_cast<size_t>(31));
        if (wp_base_row >= wp_n_batch)
            return;
        const int wp_row = wp_base_row + wp_lane;
        const bool wp_full_wave = (wp_base_row + 32 <= wp_n_batch);
        const bool wp_valid = (wp_row < wp_n_batch);

        const float* __restrict__ wp_j_base = {j_arg}.data + static_cast<size_t>(wp_base_row) * {j_elems};
        {r_ptr_decl}
        const float wp_lam = wp_valid ? {lam_arg}.data[wp_row] : 1.0f;
        {r_stage_code}

        if (wp_full_wave) {{
            if ((reinterpret_cast<size_t>(wp_j_base) & 15u) == 0u) {{
                const float4* __restrict__ wp_j4 = reinterpret_cast<const float4*>(wp_j_base);
                constexpr int wp_j_vec4 = {j_wave_elems} >> 2;
                #pragma unroll 4
                for (int idx = wp_lane; idx < wp_j_vec4; idx += 32)
                    wp_lm_J.f4[idx] = wp_j4[idx];
            }} else {{
                #pragma unroll 4
                for (int idx = wp_lane; idx < {j_wave_elems}; idx += 32)
                    wp_lm_J.f[idx] = wp_j_base[idx];
            }}
        }} else {{
            const int wp_rem = wp_n_batch - wp_base_row;
            const int wp_rem_j = wp_rem > 0 ? wp_rem * {j_elems} : 0;
            for (int idx = wp_lane; idx < {j_wave_elems}; idx += 32)
                wp_lm_J.f[idx] = (idx < wp_rem_j) ? wp_j_base[idx] : 0.0f;
        }}
        float wp_a[{tri_elems}];
        #pragma unroll
        for (int i = 0; i < {tri_elems}; ++i)
            wp_a[i] = 0.0f;
        float wp_g[{dof_dim}];
        #pragma unroll
        for (int i = 0; i < {dof_dim}; ++i)
            wp_g[i] = 0.0f;
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");

        const int wp_j_off = wp_lane * {j_elems};
        {k_unroll}
        for (int k = 0; k < {res_dim}; ++k) {{
            const float rk = {rk_expr};
            {j_loads}
            {jtj_code}
        }}
        {diag_add_code}

        // In-register scalar Cholesky L L^T = A (lower triangle).
        {chol_code}

        // In-register forward & backward substitution: L L^T delta = -g.
        float wp_x[{dof_dim}];
        {fwd_code}
        {bwd_code}

        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        {dq_lds_stores}
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");

        float* __restrict__ wp_dq_base = {dq_arg}.data + static_cast<size_t>(wp_base_row) * {dof_dim};
        if (wp_full_wave) {{
            if ((reinterpret_cast<size_t>(wp_dq_base) & 15u) == 0u) {{
                float4* __restrict__ wp_dq4 = reinterpret_cast<float4*>(wp_dq_base);
                constexpr int wp_dq_vec4 = {dq_wave_elems} >> 2;
                #pragma unroll
                for (int idx = wp_lane; idx < wp_dq_vec4; idx += 32)
                    wp_dq4[idx] = wp_lm_J.f4[idx];
            }} else {{
                #pragma unroll
                for (int idx = wp_lane; idx < {dq_wave_elems}; idx += 32)
                    wp_dq_base[idx] = wp_lm_J.f[idx];
            }}
        }} else {{
            const int wp_rem_dq = (wp_n_batch - wp_base_row) * {dof_dim};
            for (int idx = wp_lane; idx < {dq_wave_elems}; idx += 32) {{
                if (idx < wp_rem_dq)
                    wp_dq_base[idx] = wp_lm_J.f[idx];
            }}
        }}
        if (wp_valid)
            {pred_arg}.data[wp_row] = 0.5f * ({pred_terms});
    """
        meta = {"mode": "lm_solve_wave32", "dof": dof_dim, "res": res_dim, "pack": 32, "block_dim": 32}
        return storage_str, reset_str, body, meta

    j_stride = (j_elems + 3) & ~3
    j_iters = (j_elems + 31) // 32
    r_in_reg = res_dim <= 32
    r_stride = (res_dim + 3) & ~3
    r_iters = (res_dim + 31) // 32

    if r_in_reg:
        storage_str = f"__shared__ float wp_lm_J[4][{j_stride}];"
        r_load_code = f"const float wp_r_reg = (wp_lane < {res_dim}) ? wp_r_ptr[wp_lane] : 0.0f;"
        r_store_code = ""
        r_read_expr = "__builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wp_r_reg), k))"
    else:
        storage_str = (
            f"__shared__ float wp_lm_J[4][{j_stride}];\n"
            f"    __shared__ float wp_lm_r[4][{r_stride}];"
        )
        r_load_code = f"""float wp_rtmp[{r_iters}];
        #pragma unroll
        for (int k = 0; k < {r_iters}; ++k) {{
            const int idx = wp_lane + k * 32;
            if (idx < {res_dim})
                wp_rtmp[k] = wp_r_ptr[idx];
        }}"""
        r_store_code = f"""#pragma unroll
        for (int k = 0; k < {r_iters}; ++k) {{
            const int idx = wp_lane + k * 32;
            if (idx < {res_dim})
                wp_lm_r[wp_wave][idx] = wp_rtmp[k];
        }}"""
        r_read_expr = "wp_lm_r[wp_wave][k]"

    reset_str = "const unsigned wp_wave = threadIdx.x >> 5;"

    body = f"""
        const int wp_row = static_cast<int>(_idx >> 5);
        const int wp_lane = static_cast<int>(threadIdx.x & 31);
        const float* __restrict__ wp_j_ptr = {j_arg}.data + static_cast<size_t>(wp_row) * {j_elems};
        const float* __restrict__ wp_r_ptr = {r_arg}.data + static_cast<size_t>(wp_row) * {res_dim};
        const float wp_lam = {lam_arg}.data[wp_row];

        // Prefetch J into registers before storing to wave-private LDS; keep r in registers when RES <= 32.
        float wp_jtmp[{j_iters}];
        #pragma unroll
        for (int k = 0; k < {j_iters}; ++k) {{
            const int idx = wp_lane + k * 32;
            if (idx < {j_elems})
                wp_jtmp[k] = wp_j_ptr[idx];
        }}
        {r_load_code}
        #pragma unroll
        for (int k = 0; k < {j_iters}; ++k) {{
            const int idx = wp_lane + k * 32;
            if (idx < {j_elems})
                wp_lm_J[wp_wave][idx] = wp_jtmp[k];
        }}
        {r_store_code}
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");

        // Accumulate A = J^T J + lam * I (row-per-lane in registers) and g = J^T r.
        float wp_a[{dof_dim}];
        #pragma unroll
        for (int j = 0; j < {dof_dim}; ++j)
            wp_a[j] = 0.0f;
        float wp_g = 0.0f;
        #pragma unroll
        for (int k = 0; k < {res_dim}; ++k) {{
            const float j_ki = (wp_lane < {dof_dim}) ? wp_lm_J[wp_wave][k * {dof_dim} + wp_lane] : 0.0f;
            const float rk = {r_read_expr};
            wp_g = fmaf(j_ki, rk, wp_g);
            #pragma unroll
            for (int j = 0; j < {dof_dim}; ++j) {{
                const float j_kj = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, j_ki), j));
                wp_a[j] = fmaf(j_ki, j_kj, wp_a[j]);
            }}
        }}
        #pragma unroll
        for (int j = 0; j < {dof_dim}; ++j) {{
            if (wp_lane == j)
                wp_a[j] += wp_lam;
        }}

        // In-register Cholesky factorization L L^T = A (lane i owns row i of L).
        float wp_inv_diag = 0.0f;
        #pragma unroll
        for (int j = 0; j < {dof_dim}; ++j) {{
            float val = wp_a[j];
            #pragma unroll
            for (int k = 0; k < j; ++k) {{
                const float pivot = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wp_a[k]), j));
                val = fmaf(-wp_a[k], pivot, val);
            }}
            const float diag_sq = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, val), j));
            const float inv_d = rsqrtf(diag_sq);
            const float diag = diag_sq * inv_d;
            if (wp_lane == j)
                wp_inv_diag = inv_d;
            wp_a[j] = (wp_lane == j) ? diag : (val * inv_d);
        }}

        // In-register forward substitution: L y = -g.
        float wp_x = -wp_g;
        #pragma unroll
        for (int j = 0; j < {dof_dim}; ++j) {{
            if (wp_lane == j)
                wp_x *= wp_inv_diag;
            const float pivot = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wp_x), j));
            if (wp_lane > j && wp_lane < {dof_dim})
                wp_x = fmaf(-wp_a[j], pivot, wp_x);
        }}

        // In-register backward substitution: L^T delta = y.
        #pragma unroll
        for (int j = {dof_dim} - 1; j >= 0; --j) {{
            if (wp_lane == j)
                wp_x *= wp_inv_diag;
            const float pivot = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wp_x), j));
            #pragma unroll
            for (int i = 0; i < j; ++i) {{
                const float l_ji = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wp_a[i]), j));
                if (wp_lane == i)
                    wp_x = fmaf(-l_ji, pivot, wp_x);
            }}
        }}

        if (wp_lane < {dof_dim})
            {dq_arg}.data[static_cast<size_t>(wp_row) * {dof_dim} + wp_lane] = wp_x;

        // Predicted reduction: 0.5 * sum_i(delta_i * (lam * delta_i - g_i)).
        float wp_term = (wp_lane < {dof_dim}) ? (wp_x * fmaf(wp_lam, wp_x, -wp_g)) : 0.0f;
        wp_term += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, wp_term), 0xb1, 0xf, 0xf, true));
        wp_term += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, wp_term), 0x4e, 0xf, 0xf, true));
        wp_term += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, wp_term), 0x164, 0xf, 0xf, true));
        wp_term += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, wp_term), 0x168, 0xf, 0xf, true));
        if (wp_lane == 0)
            {pred_arg}.data[wp_row] = 0.5f * wp_term;
    """
    meta = {"mode": "lm_solve_wave32", "dof": dof_dim, "res": res_dim}
    return storage_str, reset_str, body, meta


def project_tiled_wave_lds_row(adj, options, forward_body: str):
    """Emit a gfx1201 block_dim=128 (4 worlds/WG) sibling with wave-owned LDS row accumulation.

    Targets 2D (nworld, 32) block_dim=32 tile-reduce kernels that:
      1. Zero a 2D FP32 row target[worldid, 0..nv-1]
      2. Sync intra-wave and scatter into target[worldid, col] via row-owned FP32 atomics
      3. Sync intra-wave and read target[worldid, dofid] back in a matching 0..nv-1 loop.

    The sibling packs 4 worlds per 128-thread WG, lowers tile_reduce(wp.add) to wave32 shuffles,
    lowers _syncthreads to wave barriers, accumulates the scatter in __shared__ float wp_lds_row[4][64],
    and stores each element back to target[worldid, dofid] once in the post-sync loop.
    """
    if adj.kernel_dim == 1:
        return _project_tiled_lm_solve_wave32(adj, options, forward_body)
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or not options.get("hip_coalesce_local_fp32")
        or getattr(adj, "hip_tid_axis0_mutated", False)
        or not _callees_wave32_safe(adj)
    ):
        return None

    wave_body = _lower_tiles_to_wave32(forward_body)
    if wave_body is None:
        return None

    code_only = _strip_cpp_line_comments(wave_body)
    tid_matches = list(_TID2D_LOWERED_RE.finditer(code_only))
    if len(tid_matches) != 1:
        return None
    w_emit = tid_matches[0].group("w")
    tid_emit = tid_matches[0].group("tid")

    arg_index = {
        f"var_{arg.label}": i
        for i, arg in enumerate(adj.args)
        if matches_array_class(arg.type, array) and arg.type.ndim == 2 and arg.type.dtype == float32
    }
    if not arg_index:
        return None

    # Find row-owned FP32 atomic scatter sites (distinct_row view or direct 2D atomic_add).
    distinct_re = re.compile(
        r"^(?P<indent>[ \t]*)(?P<ret>var_\d+)\s*=\s*wp::hip_atomic_add_distinct_row\(\s*"
        r"(?P<view>var_\d+)\s*,\s*(?P<col>var_\d+)\s*,\s*(?P<val>var_\d+)\s*,\s*"
        r"(?P<target>var_[a-zA-Z0-9_]+)\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*_idx\s*,\s*dim\s*\)\s*;$",
        re.MULTILINE,
    )
    direct_re = re.compile(
        r"^(?P<indent>[ \t]*)(?P<ret>var_\d+)\s*=\s*wp::atomic_add\(\s*"
        r"(?P<target>var_[a-zA-Z0-9_]+)\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P<col>var_\d+)\s*,\s*(?P<val>var_\d+)\s*\)\s*;$",
        re.MULTILINE,
    )

    distinct_matches = [m for m in distinct_re.finditer(wave_body) if m.group("target") in arg_index]
    direct_matches = [m for m in direct_re.finditer(wave_body) if m.group("target") in arg_index]
    all_scatters = distinct_matches + direct_matches
    if not all_scatters:
        return None

    targets = {m.group("target") for m in all_scatters}
    if len(targets) != 1:
        return None
    target_emit = next(iter(targets))
    target_idx = arg_index[target_emit]

    const_ints = _const_int_map(code_only)
    zero_floats = _const_zero_floats(code_only)

    # 1. Match the zeroing loop: for dofid in range(tid, upper, 32): target[worldid, dofid] = 0.0
    zero_loop_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*(?P<upper>var_\d+)\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<dof>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"(?P<store_indent>[ \t]*)wp::array_store\(\s*"
        + re.escape(target_emit)
        + r"\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=dof)\s*,\s*(?P<zvar>var_\d+)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    zero_matches = list(zero_loop_re.finditer(wave_body))
    if len(zero_matches) != 1:
        return None
    zm = zero_matches[0]
    if zm.group("zvar") not in zero_floats:
        return None
    zero_upper = zm.group("upper")

    # 2. Match the post-sync read loop containing target[worldid, dofid] load.
    read_loop_re = re.compile(
        r"(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*(?P<upper>var_\d+)\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<dof>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?P<body_mid>.*?)"
        r"(?P<load_indent>[ \t]*)(?P<addr>var_\d+)\s*=\s*wp::address\(\s*"
        + re.escape(target_emit)
        + r"\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=dof)\s*\);\s*\n"
        r"[ \t]*(?P<loaded>var_\d+)\s*=\s*wp::load\(\s*(?P=addr)\s*,\s*"
        + re.escape(target_emit)
        + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"(?P<body_tail>.*?)"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;",
        re.DOTALL,
    )
    read_matches = list(read_loop_re.finditer(wave_body))
    if len(read_matches) != 1:
        return None
    rm = read_matches[0]
    if not _same_bound(zero_upper, rm.group("upper"), const_ints):
        return None

    # Verify ordering: zero loop -> wave barrier -> all scatters -> wave barrier -> read loop.
    first_scatter_pos = min(m.start() for m in all_scatters)
    last_scatter_end = max(m.end() for m in all_scatters)
    if not (zm.end() < first_scatter_pos and last_scatter_end < rm.start()):
        return None
    if _WAVE_BARRIER_TOKEN not in wave_body[zm.end() : first_scatter_pos]:
        return None
    if _WAVE_BARRIER_TOKEN not in wave_body[last_scatter_end : rm.start()]:
        return None

    # Verify addr_var in the read loop is used nowhere else (declaration + address + load = 3 occurrences).
    addr_var = rm.group("addr")
    if len(re.findall(rf"\b{re.escape(addr_var)}\b", code_only)) != 3:
        return None

    # Verify view_var(s) for distinct_row scatters are used nowhere else (declaration + view + scatter = 3 occurrences).
    view_replacements: list[tuple[str, str]] = []
    for m in distinct_matches:
        view_var = m.group("view")
        if len(re.findall(rf"\b{re.escape(view_var)}\b", code_only)) != 3:
            return None
        view_pat = re.compile(
            rf"^(?P<indent>[ \t]*){re.escape(view_var)}\s*=\s*wp::view\(\s*{re.escape(target_emit)}\s*,\s*{re.escape(w_emit)}\s*\)\s*;$",
            re.MULTILINE,
        )
        vm = list(view_pat.finditer(wave_body))
        if len(vm) != 1:
            return None
        view_replacements.append((vm[0].group(0), f"{vm[0].group('indent')}/* wp_lds_row view elided */"))

    # Apply rewrites.
    rewritten = wave_body

    # Rewrite 1: zero loop -> zero wp_lds_row[wp_wave][dof]
    old_zero_store = (
        f"{zm.group('store_indent')}wp::array_store({target_emit}, {w_emit}, {zm.group('dof')}, {zm.group('zvar')});"
    )
    new_zero_store = (
        f"{zm.group('store_indent')}if (static_cast<unsigned>({zm.group('dof')}) < 64u) "
        f"wp_lds_row[wp_wave][{zm.group('dof')}] = {zm.group('zvar')};"
    )
    if rewritten.count(old_zero_store) != 1:
        return None
    rewritten = rewritten.replace(old_zero_store, new_zero_store, 1)

    # Rewrite 2: elide view(s) and replace atomic scatter(s) with LDS atomicAdd.
    for old_view, new_view in view_replacements:
        rewritten = rewritten.replace(old_view, new_view, 1)

    for m in all_scatters:
        ind = m.group("indent")
        ret = m.group("ret")
        col = m.group("col")
        val = m.group("val")
        lds_add = (
            f"{ind}{ret} = (static_cast<unsigned>({col}) < static_cast<unsigned>({target_emit}.shape[1])) "
            f"? ::atomicAdd(&wp_lds_row[wp_wave][{col}], {val}) : 0.0f;"
        )
        rewritten = rewritten.replace(m.group(0), lds_add, 1)

    # Rewrite 3: read loop -> read wp_lds_row[wp_wave][dof] and store once to global target[worldid, dof].
    load_pair_re = re.compile(
        rf"^(?P<indent>[ \t]*){re.escape(addr_var)}\s*=\s*wp::address\(\s*{re.escape(target_emit)}\s*,\s*"
        rf"{re.escape(w_emit)}\s*,\s*{re.escape(rm.group('dof'))}\s*\);\s*\n"
        rf"[ \t]*{re.escape(rm.group('loaded'))}\s*=\s*wp::load\(\s*{re.escape(addr_var)}\s*,\s*"
        rf"{re.escape(target_emit)}\s*,\s*var_\d+\s*\);$",
        re.MULTILINE,
    )
    ind = rm.group("load_indent")
    dof = rm.group("dof")
    loaded = rm.group("loaded")
    lds_read_and_store = (
        f"{ind}{loaded} = (static_cast<unsigned>({dof}) < 64u) ? wp_lds_row[wp_wave][{dof}] : 0.0f;\n"
        f"{ind}wp::array_store({target_emit}, {w_emit}, {dof}, {loaded});"
    )
    rewritten, n_load = load_pair_re.subn(lambda _m: lds_read_and_store, rewritten, count=1)
    if n_load != 1:
        return None

    # Final safety check: every remaining reference to target_emit in code must be our bounds check or final store.
    final_code = _strip_cpp_line_comments(rewritten)
    allowed_refs = len(all_scatters) + 1  # shape[1] in each scatter + 1 array_store in post-sync loop
    actual_refs = len(re.findall(rf"\b{re.escape(target_emit)}\b", final_code))
    if actual_refs != allowed_refs:
        return None

    storage_str = "__shared__ float wp_lds_row[4][64];"
    reset_str = "const unsigned wp_wave = threadIdx.x >> 5;"
    return storage_str, reset_str, rewritten, target_idx
