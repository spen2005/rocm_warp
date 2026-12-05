# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General gfx1201 codegen helpers:
1. 32-bit tid2d rewrite for 2D _nogs siblings (eliminates 64-bit udiv64).
2. Wave32-cooperative coalesced 2D CSR row-copy rewrite.
3. Zero-length-array dead-branch / empty-array specialization analysis.
"""

from __future__ import annotations

import re

from warp._src.types import (
    array,
    float32,
    int32,
    matches_array_class,
    type_is_matrix,
    type_is_vector,
    type_size_in_bytes,
)


def large_local_vec_bytes(adj, min_elem_bytes: int = 64) -> int:
    """Return total bytes of large local (non-param, non-return) vec_t/mat_t vars in adj."""
    if not hasattr(adj, "variables"):
        return 0
    arg_labels = {a.label for a in getattr(adj, "args", ())}
    ret_labels = {r.label for r in (getattr(adj, "return_var", None) or ())}
    total = 0
    for v in adj.variables:
        if v.label in arg_labels or v.label in ret_labels:
            continue
        t = v.type
        if (type_is_vector(t) or type_is_matrix(t)) and type_size_in_bytes(t) >= min_elem_bytes:
            total += type_size_in_bytes(t)
    return total


def _transitive_callees(func) -> list:
    """Return all transitive user Function callees starting from func (inclusive)."""
    seen = set()
    stack = [func]
    out = []
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        out.append(f)
        f_adj = getattr(f, "adj", None)
        if f_adj is not None:
            for sub in getattr(f_adj, "called_user_functions", ()):
                if sub not in seen:
                    stack.append(sub)
    return out


def _func_is_readonly_and_heavy(func, min_frame_bytes: int = 256) -> bool:
    """Return True if func transitively allocates >= min_frame_bytes of large local vec/mat
    and performs no array stores or atomics."""
    callees = _transitive_callees(func)
    max_frame = 0
    for f in callees:
        f_adj = getattr(f, "adj", None)
        if f_adj is None:
            return False
        max_frame += large_local_vec_bytes(f_adj)
        for blk in getattr(f_adj, "blocks", ()):
            for stmt in getattr(blk, "body_forward", ()):
                if "wp::array_store(" in stmt or "atomic_" in stmt or "wp_hip_atomic_" in stmt:
                    return False
    return max_frame >= min_frame_bytes


def _func_uses_shape_on_param(func, param_idx: int) -> bool:
    """Conservatively check if func or any transitive callee queries .shape on parameter param_idx."""
    f_adj = getattr(func, "adj", None)
    if f_adj is None or param_idx >= len(f_adj.args):
        return True
    # Check AST / generated forward statements for .shape on any array param in transitive callees
    pname = f_adj.args[param_idx].emit()
    pat = re.compile(rf"\b{re.escape(pname)}\.shape\b")
    for blk in getattr(f_adj, "blocks", ()):
        for stmt in getattr(blk, "body_forward", ()):
            if pat.search(stmt):
                return True
    # Also conservatively check if any transitive callee queries .shape on any array parameter
    # that shares the same type/name, by scanning all callees' forward bodies for `.shape`
    # on parameters passed from func.
    for sub in _transitive_callees(func)[1:]:
        s_adj = getattr(sub, "adj", None)
        if s_adj is None:
            return True
        for blk in getattr(s_adj, "blocks", ()):
            for stmt in getattr(blk, "body_forward", ()):
                if ".shape" in stmt:
                    # Check if any array param of sub has .shape accessed
                    for a in s_adj.args:
                        if matches_array_class(a.type, array) and f"{a.emit()}.shape" in stmt:
                            return True
    return False


def _top_level_indexed_param_indices(func) -> set[int]:
    """Return parameter indices of func that are indexed at brace depth 0 in func
    or passed to a direct callee at brace depth 0 and indexed at brace depth 0 there."""
    f_adj = getattr(func, "adj", None)
    if f_adj is None or not getattr(f_adj, "blocks", ()):
        return set()

    param_map = {a.emit(): idx for idx, a in enumerate(f_adj.args) if matches_array_class(a.type, array)}
    if not param_map:
        return set()

    indexed: set[int] = set()
    # Build map of direct callees by emitted name prefix
    callee_by_key = {sub.key: sub for sub in getattr(f_adj, "called_user_functions", ())}

    # Track brace depth across statements in top-level block(s)
    depth = 0
    for blk in f_adj.blocks:
        for stmt in getattr(blk, "body_forward", ()):
            s = stmt.strip()
            if depth == 0:
                for pname, pidx in param_map.items():
                    if f"wp::address({pname}," in s or f"wp::index({pname}," in s:
                        indexed.add(pidx)
                # Check direct call at depth 0 to a user function
                for ckey, cobj in callee_by_key.items():
                    cm = re.search(rf"\b{re.escape(ckey)}_\d+\s*\(([^;]*)\)\s*;", s)
                    if cm is not None:
                        sub_indexed = _top_level_indexed_param_indices(cobj)
                        call_args = [a.strip() for a in cm.group(1).split(",")]
                        for pos in sub_indexed:
                            if pos < len(call_args) and call_args[pos] in param_map:
                                indexed.add(param_map[call_args[pos]])
            depth += s.count("{") - s.count("}")
            if depth < 0:
                depth = 0
    return indexed


def _find_matching_brace(s: str, open_pos: int) -> int:
    """Return index of matching '}' for '{' at open_pos, or -1."""
    depth = 0
    i = open_pos
    n = len(s)
    while i < n:
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def maybe_emit_lds_atomic_func_sibling(
    adj,
    c_func_name: str,
    return_type: str,
    forward_args: list[str],
    forward_body: str,
) -> str:
    """Emit a gfx1201 `__shared__` (LDS) sibling `<c_func_name>_lds` for a `@wp.func`
    that performs `wp_hip_atomic_add_f32_noret` on a row-viewed 2D float32 array parameter.

    Replaces `v_row = wp::view(arr, row); wp_hip_atomic_add_f32_noret(&wp::index(v_row, idx), val);`
    with direct hardware LDS `__builtin_amdgcn_ds_faddf(arr + idx, val, 0, 0, false);` and records
    `adj.hip_lds_atomic_spec = (c_func_name, arr_param_idx, row_param_idx)` for calling kernels.
    """
    adj.hip_lds_atomic_spec = None
    if "wp_hip_atomic_add_f32_noret(" not in forward_body:
        return ""
    if return_type != "void":
        return ""

    # Map param emit name -> (idx, arg)
    param_by_name = {a.emit(): (i, a) for i, a in enumerate(adj.args)}

    # Find all `v_row = wp::view(arr, row);` + `wp_hip_atomic_add_f32_noret(&wp::index(v_row, idx), val);`
    ws = r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"
    pat = re.compile(
        r"(?P<vrow>var_\d+)\s*=\s*wp::view\(\s*(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*(?P<row>var_[a-zA-Z0-9_]+)\s*\)\s*;"
        + ws
        + r"wp_hip_atomic_add_f32_noret\(\s*&wp::index\(\s*(?P=vrow)\s*,\s*(?P<idx>var_[a-zA-Z0-9_]+)\s*\)\s*,\s*(?P<val>var_[a-zA-Z0-9_]+)\s*\)\s*;"
    )
    matches = list(pat.finditer(forward_body))
    if not matches:
        return ""

    arr_names = {m.group("arr") for m in matches}
    row_names = {m.group("row") for m in matches}
    if len(arr_names) != 1 or len(row_names) != 1:
        return ""

    arr_name = next(iter(arr_names))
    row_name = next(iter(row_names))
    if arr_name not in param_by_name or row_name not in param_by_name:
        return ""

    arr_idx, arr_arg = param_by_name[arr_name]
    row_idx, _ = param_by_name[row_name]
    if not (matches_array_class(arr_arg.type, array) and arr_arg.type.ndim == 2 and arr_arg.type.dtype == float32):
        return ""

    lds_body = pat.sub(
        lambda m: (
            f"__builtin_amdgcn_ds_faddf("
            f"(float __attribute__((address_space(3)))*)({m.group('arr')} + {m.group('idx')}), "
            f"{m.group('val')}, 0, 0, false);"
        ),
        forward_body,
    )
    # Ensure no other references to arr_name or wp_hip_atomic_add_f32_noret remain
    if "wp_hip_atomic_add_f32_noret(" in lds_body:
        return ""
    if re.search(rf"wp::(?:load|address|store|array_store|view|index)\([^;]*\b{re.escape(arr_name)}\b", lds_body):
        return ""

    lds_args = list(forward_args)
    if arr_idx >= len(lds_args):
        return ""
    lds_args[arr_idx] = f"float* __restrict__ {arr_name}"
    args_str = ",\n    ".join(lds_args)

    adj.hip_lds_atomic_spec = (c_func_name, arr_idx, row_idx)
    return (
        f"\n#if defined(__gfx1201__)\n"
        f"static inline __device__ void {c_func_name}_lds(\n"
        f"    {args_str})\n"
        f"{{\n"
        f"{lds_body}\n"
        f"}}\n"
        f"#endif\n"
    )


def rewrite_2d_row_lds_atomics(adj, forward_body: str) -> tuple[str, bool]:
    """Redirect row-owned 2D FP32 atomic_add outputs to LDS `ds_add_f32` + coalesced flush.

    Matches 2D _nogs kernels (x, y = wp.tid()) that:
    - Perform float32 `atomic_add` ONLY on 1 or 2 write-only 2D float32 array parameters
      at row `x` (directly via `hip_atomic_add_distinct_row` / `wp::atomic_add` and/or via
      direct `@wp.func` callees that have a `_lds` sibling).
    - At runtime, when `dim.shape[1] <= 256` and the combined row width of the atomic
      outputs is `<= 2048` floats (8 KB/row; 2 rows per 256-thread block when
      `dim.shape[1] <= 128`, 1 row when `<= 256`), each workgroup accumulates all atomics
      in LDS using native `ds_add_f32`, then flushes non-zero entries coalesced and
      non-atomically into global memory (`dst[i] += lds[i]`).
    """
    if adj.kernel_dim != 2 or adj.deterministic.enabled:
        return forward_body, False
    m_tid = re.search(r"\bbuiltin_tid2d\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*;", forward_body)
    if m_tid is None:
        return forward_body, False
    x_var, y_var = m_tid.group(1), m_tid.group(2)

    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return forward_body, False
    decl_part = forward_body[: fwd_pos + len(fwd_marker)]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]

    # Map 2D float32 array params
    f32_2d_params = {
        arg.emit(): arg
        for arg in adj.args
        if matches_array_class(arg.type, array) and arg.type.ndim == 2 and arg.type.dtype == float32
    }
    if not f32_2d_params:
        return forward_body, False

    # Collect callees that have an `_lds` sibling
    lds_callees: dict[str, tuple[int, int]] = {}
    for sub in getattr(adj, "called_user_functions", ()):
        s_adj = getattr(sub, "adj", None)
        spec = getattr(s_adj, "hip_lds_atomic_spec", None) if s_adj is not None else None
        if spec is not None:
            cname, arr_pos, row_pos = spec
            lds_callees[cname] = (arr_pos, row_pos)

    if not lds_callees:
        return forward_body, False

    target_arrays: list[str] = []
    lds_exec = exec_part

    # 1. Rewrite direct callee calls with `_lds` siblings
    callee_rewritten = 0
    for cname, (arr_pos, row_pos) in lds_callees.items():
        call_pat = re.compile(rf"\b{re.escape(cname)}\s*\(([^;]*)\)\s*;")

        def _repl_call(m: re.Match) -> str:
            nonlocal callee_rewritten
            args = [a.strip() for a in m.group(1).split(",")]
            if arr_pos >= len(args) or row_pos >= len(args):
                return m.group(0)
            arr_tok = args[arr_pos]
            row_tok = args[row_pos]
            if arr_tok not in f32_2d_params or row_tok != x_var:
                return m.group(0)
            if arr_tok not in target_arrays:
                target_arrays.append(arr_tok)
            args[arr_pos] = f"_lds_{arr_tok}"
            callee_rewritten += 1
            return f"{cname}_lds({', '.join(args)});"

        lds_exec = call_pat.sub(_repl_call, lds_exec)

    if callee_rewritten < 3:
        return forward_body, False

    # 2. Rewrite direct `v = wp::view(arr, x_var); ... var_r = wp::hip_atomic_add_distinct_row(v, col, val, arr, x_var, _idx, dim);`
    # Map view var -> arr name for views at row x_var
    view_pat = re.compile(
        rf"(?P<vrow>var_\d+)\s*=\s*wp::view\(\s*(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*{re.escape(x_var)}\s*\)\s*;"
    )
    view_to_arr: dict[str, str] = {}
    for vm in view_pat.finditer(lds_exec):
        if vm.group("arr") in f32_2d_params:
            view_to_arr[vm.group("vrow")] = vm.group("arr")

    dist_pat = re.compile(
        r"(?P<ret>var_\d+)\s*=\s*wp::hip_atomic_add_distinct_row\(\s*"
        r"(?P<vrow>var_\d+)\s*,\s*(?P<col>var_[a-zA-Z0-9_]+)\s*,\s*(?P<val>var_[a-zA-Z0-9_]+)\s*,\s*"
        r"(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*" + re.escape(x_var) + r"\s*,\s*_idx\s*,\s*dim\s*\)\s*;"
    )

    def _repl_dist(m: re.Match) -> str:
        arr_tok = m.group("arr")
        vrow = m.group("vrow")
        if arr_tok not in f32_2d_params or view_to_arr.get(vrow) != arr_tok:
            return m.group(0)
        if arr_tok not in target_arrays:
            target_arrays.append(arr_tok)
        return (
            f"__builtin_amdgcn_ds_faddf("
            f"(float __attribute__((address_space(3)))*)(_lds_{arr_tok} + {m.group('col')}), "
            f"{m.group('val')}, 0, 0, false);"
        )

    lds_exec = dist_pat.sub(_repl_dist, lds_exec)

    # Also remove now-unused `vrow = wp::view(arr, x_var);` for target arrays
    for vrow, arr_tok in view_to_arr.items():
        if arr_tok in target_arrays and not re.search(rf"\b{re.escape(vrow)}\b", re.sub(
            rf"{re.escape(vrow)}\s*=\s*wp::view\([^;]*\)\s*;", "", lds_exec
        )):
            lds_exec = re.sub(rf"{re.escape(vrow)}\s*=\s*wp::view\([^;]*\)\s*;", "", lds_exec)

    if not target_arrays or len(target_arrays) > 2:
        return forward_body, False

    # Safety: ensure no remaining atomic_add or reads/writes on target_arrays in lds_exec (strip comments)
    code_only = "\n".join(line.split("//", 1)[0] for line in lds_exec.splitlines())
    if "atomic_add" in code_only or "wp_hip_atomic_add" in code_only:
        return forward_body, False
    for arr_tok in target_arrays:
        if re.search(rf"\b{re.escape(arr_tok)}\b", code_only):
            return forward_body, False

    # Rewrite tid2d and returns/labels in lds_exec
    lds_exec = re.sub(
        r"\bbuiltin_tid2d\(\s*" + re.escape(x_var) + r"\s*,\s*" + re.escape(y_var) + r"\s*\)\s*;",
        f"{x_var} = static_cast<wp::int32>(_lds_row); {y_var} = static_cast<wp::int32>(_lds_col);",
        lds_exec,
    )
    lds_exec = re.sub(r"\breturn\s*;", "goto _lds_row_done;", lds_exec)
    lds_exec = re.sub(r"\b((?:start|end)_(?:while|for)_\d+)\b", r"_lds_\1", lds_exec)

    fb_exec = rewrite_tid2d_u32(exec_part)

    guard_checks = ["(_lds_s1 <= blockDim.x)"]
    nvar_decls = []
    ptr_decls = []
    flush_lines = []
    offset_expr = "0u"
    for idx_a, pname in enumerate(target_arrays):
        nvar = f"_lds_n{idx_a}"
        nvar_decls.append(f"    const unsigned int {nvar} = static_cast<unsigned int>({pname}.shape[1]);")
        guard_checks.append(f"({pname}.strides[1] == 4)")
        guard_checks.append(f"({pname}.strides[0] >= 0)")
        guard_checks.append(f"(({pname}.strides[0] & 3) == 0)")
        guard_checks.append(f"({pname}.shape[0] == static_cast<int>(_lds_s0))")
        guard_checks.append(f"({pname}.shape[1] > 0)")
        ptr_decls.append(
            f"        float* __restrict__ _lds_{pname} = _lds_base + ({offset_expr});"
        )
        flush_lines.append(
            f"            {{\n"
            f"                float* __restrict__ _dst = {pname}.data + static_cast<size_t>(_lds_row) * (static_cast<size_t>({pname}.strides[0]) >> 2);\n"
            f"                for (unsigned int _fi = _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) {{\n"
            f"                    const float _v = _lds_{pname}[_fi];\n"
            f"                    if (_v != 0.0f) _dst[_fi] += _v;\n"
            f"                }}\n"
            f"            }}"
        )
        offset_expr = f"({offset_expr}) + {nvar}"

    total_floats_expr = offset_expr
    guard_expr = " && ".join(guard_checks) + f" && (({total_floats_expr}) <= 2048u)"

    combined = (
        f"{decl_part}\n"
        f"    const unsigned int _lds_s0 = static_cast<unsigned int>(dim.shape[0]);\n"
        f"    const unsigned int _lds_s1 = static_cast<unsigned int>(dim.shape[1]);\n"
        + "\n".join(nvar_decls)
        + f"\n    const unsigned int _lds_tot = {total_floats_expr};\n"
        f"    if ({guard_expr}) {{\n"
        f"        __shared__ alignas(16) float _lds_mem[2][2048];\n"
        f"        const unsigned int _lds_rows_per_blk = (_lds_s1 <= 128u && blockDim.x == 256u) ? 2u : 1u;\n"
        f"        const unsigned int _lds_sub_dim = (_lds_rows_per_blk == 2u) ? 128u : blockDim.x;\n"
        f"        const unsigned int _lds_sub = (_lds_rows_per_blk == 2u) ? (threadIdx.x >> 7) : 0u;\n"
        f"        const unsigned int _lds_tid = (_lds_rows_per_blk == 2u) ? (threadIdx.x & 127u) : threadIdx.x;\n"
        f"        float* __restrict__ _lds_base = _lds_mem[_lds_sub];\n"
        + "\n".join(ptr_decls)
        + "\n"
        f"        const unsigned int _lds_tot4 = (_lds_tot + 3u) >> 2;\n"
        f"        for (unsigned int _lds_base_row = blockIdx.x * _lds_rows_per_blk; _lds_base_row < _lds_s0; _lds_base_row += gridDim.x * _lds_rows_per_blk) {{\n"
        f"            const unsigned int _lds_row = _lds_base_row + _lds_sub;\n"
        f"            const bool _lds_row_valid = (_lds_row < _lds_s0);\n"
        f"            float4* __restrict__ _lds_z4 = reinterpret_cast<float4*>(_lds_base);\n"
        f"            for (unsigned int _zi = _lds_tid; _zi < _lds_tot4; _zi += _lds_sub_dim) _lds_z4[_zi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        f"            __syncthreads();\n"
        f"            if (_lds_row_valid && _lds_tid < _lds_s1) {{\n"
        f"                const unsigned int _lds_col = _lds_tid;\n"
        + lds_exec
        + "\n            _lds_row_done:;\n"
        + f"            }}\n"
        f"            __syncthreads();\n"
        f"            if (_lds_row_valid) {{\n"
        + "\n".join(flush_lines)
        + "\n            }\n"
        f"            __syncthreads();\n"
        f"        }}\n"
        f"    }} else {{\n"
        f"        if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;\n"
        + fb_exec
        + "\n    }\n"
    )
    return combined, True


def rewrite_2d_row_lds_staging(adj, forward_body: str) -> tuple[str, bool]:
    """Stage scattered 2D row-owned writes in LDS and flush coalesced to global memory.

    Matches 2D _nogs kernels (x, y = wp.tid()) with no atomics and no shared memory that:
    - Have 1 or 2 write-only 2D output array parameters (dtype vec/scalar, 4-byte aligned)
      whose writes are indexed by row `x` and computed/scattered column indices inside a
      `while` loop or helper function.
    - At runtime, when `dim.shape[1] <= 256` and the combined row byte size of the staged
      outputs fits in 16 KB LDS, each workgroup owns complete rows (2 rows per 256-thread
      block when `dim.shape[1] <= 128`, 1 row when `<= 256`), redirects the output array
      descriptors to LDS (`strides[0] = 0`), executes the kernel body with `return;`
      lowered to a label before `__syncthreads()`, and flushes the full row to global
      memory with coalesced 128-bit `uint4` stores.
    """
    if adj.kernel_dim != 2 or adj.deterministic.enabled:
        return forward_body, False
    if "atomic_add" in forward_body or "wp_hip_atomic_add" in forward_body:
        return forward_body, False
    if "start_while_" not in forward_body:
        return forward_body, False
    m_tid = re.search(r"\bbuiltin_tid2d\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*;", forward_body)
    if m_tid is None:
        return forward_body, False
    x_var, y_var = m_tid.group(1), m_tid.group(2)

    # Identify write-only 2D array parameters that are written via array_store or passed
    # to a helper function that stores into them, and never read via wp::load.
    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return forward_body, False
    decl_part = forward_body[: fwd_pos + len(fwd_marker)]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]

    # Collect callee write/read behavior for array params
    callee_by_key = {sub.key: sub for sub in getattr(adj, "called_user_functions", ())}

    staged_args = []
    for arg in adj.args:
        if not matches_array_class(arg.type, array) or arg.type.ndim != 2:
            continue
        elem_bytes = type_size_in_bytes(arg.type.dtype)
        if elem_bytes < 4 or (elem_bytes % 4) != 0:
            continue
        pname = arg.emit()
        ep = re.escape(pname)
        # Must not be loaded directly in kernel
        if re.search(rf"wp::load\([^;]*\b{ep}\b", exec_part):
            continue
        if re.search(rf"wp::address\(\s*{ep}\b", exec_part):
            continue
        # Must be written directly at row x_var or passed to a helper that writes to it
        direct_store = bool(re.search(rf"wp::array_store\(\s*{ep}\s*,\s*{re.escape(x_var)}\s*,", exec_part))
        helper_store = False
        helper_read = False
        for ckey, cobj in callee_by_key.items():
            for cm in re.finditer(rf"\b{re.escape(ckey)}_\d+\s*\(([^;]*)\)\s*;", exec_part):
                cargs = [a.strip() for a in cm.group(1).split(",")]
                c_adj = getattr(cobj, "adj", None)
                if c_adj is None:
                    continue
                row_param_names = {
                    c_adj.args[rpos].emit()
                    for rpos, rtok in enumerate(cargs)
                    if rtok == x_var and rpos < len(c_adj.args)
                }
                for pos, tok in enumerate(cargs):
                    if tok == pname and pos < len(c_adj.args):
                        cpname = c_adj.args[pos].emit()
                        cep = re.escape(cpname)
                        for blk in getattr(c_adj, "blocks", ()):
                            for stmt in getattr(blk, "body_forward", ()):
                                if re.search(rf"wp::load\([^;]*\b{cep}\b", stmt):
                                    helper_read = True
                                sm = re.search(rf"wp::(?:store|array_store)\(\s*{cep}\s*,\s*([^,]+),", stmt)
                                if sm:
                                    row_arg = sm.group(1).strip()
                                    if row_arg not in row_param_names:
                                        helper_read = True
                                    else:
                                        helper_store = True
                                elif re.search(rf"wp::(?:store|array_store)\([^;]*\b{cep}\b", stmt):
                                    helper_read = True
        if helper_read:
            continue
        if direct_store and helper_store:
            staged_args.append((pname, elem_bytes, arg.ctype()))

    if not staged_args or len(staged_args) > 2:
        return forward_body, False

    # Build the LDS-staged body:
    # 1. Replace builtin_tid2d(x, y); with x = _row; y = _col;
    # 2. Replace `return;` with `goto _lds_row_done;`
    # 3. Replace staged param names with `_lds_<pname>` inside exec_part
    lds_exec = re.sub(
        r"\bbuiltin_tid2d\(\s*" + re.escape(x_var) + r"\s*,\s*" + re.escape(y_var) + r"\s*\)\s*;",
        f"{x_var} = static_cast<wp::int32>(_lds_row); {y_var} = static_cast<wp::int32>(_lds_col);",
        exec_part,
    )
    lds_exec = re.sub(r"\breturn\s*;", "goto _lds_row_done;", lds_exec)
    lds_exec = re.sub(r"\b((?:start|end)_(?:while|for)_\d+)\b", r"_lds_\1", lds_exec)
    for pname, _, _ in staged_args:
        lds_exec = re.sub(rf"\b{re.escape(pname)}\b", f"_lds_{pname}", lds_exec)

    # Standard fallback body (with 32-bit tid2d)
    fb_exec = rewrite_tid2d_u32(exec_part)

    # Build runtime guard, LDS descriptor setup, preload, and coalesced flush
    guard_checks = ["(_lds_s1 <= blockDim.x)"]
    byte_sum_terms = []
    desc_setup_lines = []
    preload_lines = []
    flush_lines = []
    offset_expr = "0u"
    for idx_a, (pname, elem_bytes, ctype) in enumerate(staged_args):
        guard_checks.append(f"({pname}.strides[1] == {elem_bytes})")
        guard_checks.append(f"({pname}.strides[0] >= 0)")
        guard_checks.append(f"({pname}.shape[0] == static_cast<int>(_lds_s0))")
        guard_checks.append(f"({pname}.shape[1] > 0)")
        bvar = f"_lds_b{idx_a}"
        byte_sum_terms.append(bvar)
        desc_setup_lines.append(
            f"        {ctype} _lds_{pname} = {pname};\n"
            f"        _lds_{pname}.data = reinterpret_cast<decltype({pname}.data)>(_lds_base + ({offset_expr}));\n"
            f"        _lds_{pname}.strides[0] = 0;"
        )
        preload_lines.append(
            f"        {{\n"
            f"            const unsigned char* __restrict__ _gsrc = reinterpret_cast<const unsigned char*>({pname}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({pname}.strides[0]);\n"
            f"            unsigned char* __restrict__ _ldst = _lds_base + ({offset_expr});\n"
            f"            if (((reinterpret_cast<size_t>(_gsrc) | static_cast<size_t>({bvar})) & 15u) == 0u) {{\n"
            f"                typedef unsigned int _u32x4 __attribute__((ext_vector_type(4)));\n"
            f"                const unsigned int _nq = {bvar} >> 4;\n"
            f"                const _u32x4* __restrict__ _sq = reinterpret_cast<const _u32x4*>(_gsrc);\n"
            f"                _u32x4* __restrict__ _dq = reinterpret_cast<_u32x4*>(_ldst);\n"
            f"                for (unsigned int _fi = _lds_tid; _fi < _nq; _fi += _lds_sub_dim) _dq[_fi] = _sq[_fi];\n"
            f"            }} else {{\n"
            f"                const unsigned int _nw = {bvar} >> 2;\n"
            f"                const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_gsrc);\n"
            f"                unsigned int* __restrict__ _dw = reinterpret_cast<unsigned int*>(_ldst);\n"
            f"                for (unsigned int _fi = _lds_tid; _fi < _nw; _fi += _lds_sub_dim) _dw[_fi] = _sw[_fi];\n"
            f"            }}\n"
            f"        }}"
        )
        flush_lines.append(
            f"        {{\n"
            f"            unsigned char* __restrict__ _dst = reinterpret_cast<unsigned char*>({pname}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({pname}.strides[0]);\n"
            f"            const unsigned char* __restrict__ _src = _lds_base + ({offset_expr});\n"
            f"            if (((reinterpret_cast<size_t>(_dst) | static_cast<size_t>({bvar})) & 15u) == 0u) {{\n"
            f"                typedef unsigned int _u32x4 __attribute__((ext_vector_type(4)));\n"
            f"                const unsigned int _nq = {bvar} >> 4;\n"
            f"                _u32x4* __restrict__ _dq = reinterpret_cast<_u32x4*>(_dst);\n"
            f"                const _u32x4* __restrict__ _sq = reinterpret_cast<const _u32x4*>(_src);\n"
            f"                for (unsigned int _fi = _lds_tid; _fi < _nq; _fi += _lds_sub_dim) __builtin_nontemporal_store(_sq[_fi], _dq + _fi);\n"
            f"            }} else {{\n"
            f"                const unsigned int _nw = {bvar} >> 2;\n"
            f"                unsigned int* __restrict__ _dw = reinterpret_cast<unsigned int*>(_dst);\n"
            f"                const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_src);\n"
            f"                for (unsigned int _fi = _lds_tid; _fi < _nw; _fi += _lds_sub_dim) _dw[_fi] = _sw[_fi];\n"
            f"            }}\n"
            f"        }}"
        )
        offset_expr = f"({offset_expr}) + (({bvar} + 15u) & ~15u)"

    bvar_decls = "\n".join(
        f"    const unsigned int _lds_b{i} = static_cast<unsigned int>({pname}.shape[1]) * {elem_bytes}u;"
        for i, (pname, elem_bytes, _) in enumerate(staged_args)
    )
    total_bytes_expr = offset_expr
    guard_expr = " && ".join(guard_checks) + f" && (({total_bytes_expr}) <= 16384u)"

    # Note: we must guard the entry `if (_idx_u32 >= dim.size) return;`?
    # In cuda_kernel_template_forward_nogs_2d, the template already has:
    #   if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;
    # Wait: if the last block in the grid has _idx_u32 >= dim.size for SOME threads,
    # those threads would have returned BEFORE reaching __syncthreads()!
    # Therefore, when we use this LDS staging template, we use a dedicated template
    # without the early per-thread return before the LDS check!
    combined = (
        f"{decl_part}\n"
        f"    const unsigned int _lds_s0 = static_cast<unsigned int>(dim.shape[0]);\n"
        f"    const unsigned int _lds_s1 = static_cast<unsigned int>(dim.shape[1]);\n"
        f"{bvar_decls}\n"
        f"    if ({guard_expr}) {{\n"
        f"        __shared__ alignas(16) unsigned char _lds_mem[2][16384];\n"
        f"        const unsigned int _lds_rows_per_blk = (_lds_s1 <= 128u && blockDim.x == 256u) ? 2u : 1u;\n"
        f"        const unsigned int _lds_sub_dim = (_lds_rows_per_blk == 2u) ? 128u : blockDim.x;\n"
        f"        const unsigned int _lds_sub = (_lds_rows_per_blk == 2u) ? (threadIdx.x >> 7) : 0u;\n"
        f"        const unsigned int _lds_tid = (_lds_rows_per_blk == 2u) ? (threadIdx.x & 127u) : threadIdx.x;\n"
        f"        unsigned char* _lds_base = _lds_mem[_lds_sub];\n"
        f"        for (unsigned int _lds_base_row = blockIdx.x * _lds_rows_per_blk; _lds_base_row < _lds_s0; _lds_base_row += gridDim.x * _lds_rows_per_blk) {{\n"
        f"            const unsigned int _lds_row = _lds_base_row + _lds_sub;\n"
        f"            const bool _lds_row_valid = (_lds_row < _lds_s0);\n"
        f"            if (_lds_row_valid) {{\n"
        + "\n".join(preload_lines)
        + "\n            }\n"
        f"            __syncthreads();\n"
        f"            if (_lds_row_valid && _lds_tid < _lds_s1) {{\n"
        f"                const unsigned int _lds_col = _lds_tid;\n"
        + "\n".join(desc_setup_lines)
        + "\n"
        + lds_exec
        + "\n            _lds_row_done:;\n"
        + f"            }}\n"
        f"            __syncthreads();\n"
        f"            if (_lds_row_valid) {{\n"
        + "\n".join(flush_lines)
        + "\n            }\n"
        f"            __syncthreads();\n"
        f"        }}\n"
        f"    }} else {{\n"
        f"        if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;\n"
        + fb_exec
        + "\n    }\n"
    )
    return combined, True


def rewrite_tid2d_u32(forward_body: str) -> str:
    """Rewrite builtin_tid2d(x, y); to 32-bit unsigned division using _idx_u32."""
    return re.sub(
        r"\bbuiltin_tid2d\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*;",
        (
            r"do { const unsigned int _s1 = static_cast<unsigned int>(dim.shape[1]); "
            r"const unsigned int _q = _idx_u32 / _s1; "
            r"\1 = static_cast<wp::int32>(_q); "
            r"\2 = static_cast<wp::int32>(_idx_u32 - _q * _s1); } while (0);"
        ),
        forward_body,
    )


def rewrite_csr_row_copy_wave(adj, forward_body: str) -> tuple[str, bool]:
    """Structurally match and rewrite 2D CSR row-copy loops into wave32-cooperative coalesced copies.

    Matches loops of the form:
        for k in range(rownnz):
            s_in = rowadr_in + k
            s_out = rowadr_out + k
            col_out[w, s_out] = col_in[s_in]
            val_out[w, s_out] = val_in[w, s_in] * scale
    """
    if adj.kernel_dim != 2:
        return forward_body, False

    arg_info: dict[str, tuple[int, object]] = {}
    for arg in adj.args:
        if matches_array_class(arg.type, array):
            arg_info[arg.emit()] = (arg.type.ndim, arg.type.dtype)

    # Match the generated goto-based for loop in Warp's forward body.
    # Comments and #line directives may appear between statements.
    def _opt_ws():
        return r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"

    ws = _opt_ws()
    pat = re.compile(
        r"(?P<full>"
        r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P<nnz>var_[a-zA-Z0-9_]+)\);"
        + ws
        + r"start_for_(?P<lid>\d+):;"
        + ws
        + r"if\s*\(iter_cmp\((?P=rng)\)\s*==\s*0\)\s*goto\s+end_for_(?P=lid);"
        + ws
        + r"(?P<k>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);"
        + ws
        + r"(?P<s_in>var_\d+)\s*=\s*wp::add\((?P<r_in>var_[a-zA-Z0-9_]+),\s*(?P=k)\);"
        + ws
        + r"(?P<s_out>var_\d+)\s*=\s*wp::add\((?P<r_out>var_[a-zA-Z0-9_]+),\s*(?P=k)\);"
        + ws
        + r"(?P<ci_ptr>var_\d+)\s*=\s*wp::address\((?P<col_in>var_[a-zA-Z0-9_]+),\s*(?P=s_in)\);"
        + ws
        + r"(?P<ci_ld>var_\d+)\s*=\s*wp::load\((?P=ci_ptr)(?:,\s*(?P=col_in),\s*var_\d+)?\);"
        + ws
        + r"(?:(?P<ci_cp>var_\d+)\s*=\s*wp::copy\((?P=ci_ld)\);" + ws + r")?"
        + r"wp::array_store\((?P<col_out>var_[a-zA-Z0-9_]+),\s*(?P<w>var_[a-zA-Z0-9_]+),\s*(?P=s_out),\s*(?:(?P=ci_cp)|(?P=ci_ld))\);"
        + ws
        + r"(?P<vi_ptr>var_\d+)\s*=\s*wp::address\((?P<val_in>var_[a-zA-Z0-9_]+),\s*(?P=w),\s*(?P=s_in)\);"
        + ws
        + r"(?P<vi_ld>var_\d+)\s*=\s*wp::load\((?P=vi_ptr)(?:,\s*(?P=val_in),\s*var_\d+)?\);"
        + ws
        + r"(?P<prod>var_\d+)\s*=\s*wp::mul\((?P=vi_ld),\s*(?P<scale>var_[a-zA-Z0-9_]+)\);"
        + ws
        + r"wp::array_store\((?P<val_out>var_[a-zA-Z0-9_]+),\s*(?P=w),\s*(?P=s_out),\s*(?P=prod)\);"
        + ws
        + r"goto\s+start_for_(?P=lid);"
        + ws
        + r"end_for_(?P=lid):;"
        r")"
    )

    changed = False

    def _repl(m: re.Match) -> str:
        nonlocal changed
        col_in = m.group("col_in")
        col_out = m.group("col_out")
        val_in = m.group("val_in")
        val_out = m.group("val_out")
        if arg_info.get(col_in) != (1, int32):
            return m.group(0)
        if arg_info.get(col_out) != (2, int32):
            return m.group(0)
        if arg_info.get(val_in) != (2, float32):
            return m.group(0)
        if arg_info.get(val_out) != (2, float32):
            return m.group(0)

        w = m.group("w")
        nnz = m.group("nnz")
        r_in = m.group("r_in")
        r_out = m.group("r_out")
        scale = m.group("scale")
        orig = m.group("full")
        changed = True
        return (
            f"if (static_cast<unsigned int>(__activemask()) == 0xffffffffu"
            f" && {col_in}.strides[0] == 4"
            f" && {col_out}.strides[1] == 4"
            f" && {val_in}.strides[1] == 4"
            f" && {val_out}.strides[1] == 4) {{\n"
            f"    unsigned int _wm = static_cast<unsigned int>(__ballot({nnz} > 0));\n"
            f"    const int _wl = __lane_id();\n"
            f"    const wp::int32* __restrict__ _ci_base = {col_in}.data;\n"
            f"    const size_t _co_s0 = static_cast<size_t>({col_out}.strides[0]) >> 2;\n"
            f"    const size_t _vi_s0 = static_cast<size_t>({val_in}.strides[0]) >> 2;\n"
            f"    const size_t _vo_s0 = static_cast<size_t>({val_out}.strides[0]) >> 2;\n"
            f"    while (_wm != 0u) {{\n"
            f"        const int _ws = __ffs(_wm) - 1;\n"
            f"        _wm &= _wm - 1u;\n"
            f"        const int _ww = __shfl({w}, _ws);\n"
            f"        const int _wn = __shfl({nnz}, _ws);\n"
            f"        const int _wri = __shfl({r_in}, _ws);\n"
            f"        const int _wro = __shfl({r_out}, _ws);\n"
            f"        const wp::float32 _wsc = __shfl({scale}, _ws);\n"
            f"        const wp::int32* __restrict__ _ci_row = _ci_base + _wri;\n"
            f"        wp::int32* __restrict__ _co_row = {col_out}.data + static_cast<size_t>(_ww) * _co_s0 + _wro;\n"
            f"        const wp::float32* __restrict__ _vi_row = {val_in}.data + static_cast<size_t>(_ww) * _vi_s0 + _wri;\n"
            f"        wp::float32* __restrict__ _vo_row = {val_out}.data + static_cast<size_t>(_ww) * _vo_s0 + _wro;\n"
            f"        for (int _wk = _wl; _wk < _wn; _wk += 32) {{\n"
            f"            _co_row[_wk] = _ci_row[_wk];\n"
            f"            _vo_row[_wk] = _vi_row[_wk] * _wsc;\n"
            f"        }}\n"
            f"    }}\n"
            f"}} else {{\n"
            f"{orig}\n"
            f"}}"
        )

    rewritten = pat.sub(_repl, forward_body)
    return rewritten, changed


def analyze_zero_array_dead_branch(adj, forward_body: str, options: dict):
    """Detect cold branches gated by zero-length array parameters and produce a specialized body.

    Handles two general patterns on gfx1201:
    1. A branch arm (`if (...) { ... }` or `else { ... }`) calling a pure read-only heavy
       @wp.func (>= 256B local vec/mat) and passing kernel array parameter(s) that are
       never referenced outside that arm and never have `.shape` queried.
    2. A kernel array parameter with large element size (>= 128B, e.g. vec128) that never
       has `.shape` queried and is passed to a @wp.func; shadowing it with a compile-time
       zero-initialized array_t lets LLVM dead-code-eliminate branches guarded by
       `if (arr.shape[0] == 0) __builtin_unreachable();` and SROA-collapse the large vec.

    Returns (rewritten_body, tuple_of_zero_arr_param_indices) or None.
    """
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or options.get("mode", "release") != "release"
        or options.get("enable_backward")
        or options.get("verify_fp")
        or adj.deterministic.enabled
        or adj.uses_grad_call
    ):
        return None

    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return None
    decl_part = forward_body[: fwd_pos + len(fwd_marker)]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]

    # Map emitted param name -> (arg_idx, arg)
    array_params: dict[str, tuple[int, object]] = {}
    for i, arg in enumerate(adj.args):
        if matches_array_class(arg.type, array):
            array_params[arg.emit()] = (i, arg)

    if not array_params:
        return None

    any_zero_indices: set[int] = set()
    all_zero_indices: set[int] = set()
    new_exec = exec_part

    # Pattern 1: Heavy read-only callee inside an if/else arm using branch-exclusive array params.
    heavy_funcs: dict[str, object] = {}
    for f in getattr(adj, "called_user_functions", ()):
        if _func_is_readonly_and_heavy(f, min_frame_bytes=256):
            f_adj = getattr(f, "adj", None)
            if f_adj is not None:
                heavy_funcs[f.key] = f

    if heavy_funcs:
        replacements: list[tuple[int, int, str]] = []
        for m in re.finditer(r"\b(?:else\s*|if\s*\([^)]*\)\s*)\{", new_exec):
            open_pos = m.end() - 1
            close_pos = _find_matching_brace(new_exec, open_pos)
            if close_pos < 0:
                continue
            block_inner = new_exec[open_pos + 1 : close_pos]
            matched_func = None
            matched_call_args = None
            for fkey, fobj in heavy_funcs.items():
                cm = re.search(rf"\b{re.escape(fkey)}_\d+\s*\(([^;]*)\)\s*;", block_inner)
                if cm is not None:
                    prefix = block_inner[: cm.start()]
                    if prefix.count("{") != prefix.count("}"):
                        continue
                    if re.search(r"\b(?:wp::(?:store|array_store|atomic_\w+)|return\s*;)", prefix):
                        continue
                    matched_func = fobj
                    matched_call_args = [a.strip() for a in cm.group(1).split(",")]
                    break
            if matched_func is None:
                continue
            if any(s <= open_pos and close_pos <= e for s, e, _ in replacements):
                continue

            top_indexed = _top_level_indexed_param_indices(matched_func)
            if not top_indexed:
                continue

            outside_text = new_exec[:open_pos] + new_exec[close_pos + 1 :]
            exclusive_top_indices = []
            for call_arg_pos in sorted(top_indexed):
                if call_arg_pos >= len(matched_call_args):
                    continue
                arg_tok = matched_call_args[call_arg_pos]
                if arg_tok not in array_params:
                    continue
                if re.search(rf"\b{re.escape(arg_tok)}\b", outside_text):
                    continue
                if re.search(rf"\b{re.escape(arg_tok)}\.shape\b", block_inner):
                    continue
                if _func_uses_shape_on_param(matched_func, call_arg_pos):
                    continue
                exclusive_top_indices.append(array_params[arg_tok][0])

            if exclusive_top_indices:
                replacements.append((open_pos + 1, close_pos, "\n    /* empty-array dead branch */\n"))
                any_zero_indices.update(exclusive_top_indices)

        if replacements:
            for start, end, repl_txt in sorted(replacements, reverse=True):
                new_exec = new_exec[:start] + repl_txt + new_exec[end:]

    if not any_zero_indices:
        return None

    rewritten_body = decl_part + new_exec
    return rewritten_body, tuple(sorted(any_zero_indices)), ()
