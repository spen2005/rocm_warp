# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General gfx1201 codegen helpers:
1. 32-bit tid2d rewrite for 2D _nogs siblings (eliminates 64-bit udiv64).
2. Wave32-cooperative coalesced 2D CSR row-copy rewrite.
3. Zero-length-array dead-branch / empty-array specialization analysis.
"""

from __future__ import annotations

import os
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


def _maybe_emit_fast_math_func_sibling(
    adj,
    c_func_name: str,
    return_type: str,
    forward_args: list[str],
    forward_body: str,
) -> str:
    """Emit general gfx1201 fast-path siblings for pure read-only @wp.func helpers:
    1. `normalize_with_norm` pattern (length + div -> rsqrtf + mul) -> `<name>_hip_fast`.
    2. Heavy iterative transcendental solver (`start_while_` + >=2 trig ops) -> `noinline`
       sibling `<name>_hip_noinline` so cold Newton loops don't inflate caller VGPRs/I$.
    3. Transitive propagation: pure callers of (1) or (2) get `<name>_hip_fast`.
    """
    adj.hip_fast_func_name = None
    # Skip functions with array parameters or side effects
    if any(matches_array_class(a.type, array) for a in getattr(adj, "args", ())):
        return ""
    if any(tok in forward_body for tok in ("wp::array_store(", "wp::store(", "atomic_", "wp_hip_atomic_")):
        return ""

    # Pattern 1: void fn(vec<2|3, f32> x, vec<2|3, f32>& r0, f32& r1) doing length + div
    if (
        return_type == "void"
        and len(forward_args) == 3
        and "wp::length(" in forward_body
        and "wp::div(" in forward_body
        and "start_while_" not in forward_body
        and "start_for_" not in forward_body
    ):
        m_v = re.match(r"^\s*wp::vec_t<([23]),\s*wp::float32>\s+(var_[a-zA-Z0-9_]+)\s*$", forward_args[0])
        m_r0 = re.match(r"^\s*wp::vec_t<([23]),\s*wp::float32>\s*&\s*(ret_0)\s*$", forward_args[1])
        m_r1 = re.match(r"^\s*wp::float32\s*&\s*(ret_1)\s*$", forward_args[2])
        if m_v and m_r0 and m_r1 and m_v.group(1) == m_r0.group(1):
            xname = m_v.group(2)
            code_only = "\n".join(line.split("//", 1)[0].strip() for line in forward_body.splitlines())
            if (
                f"wp::length({xname})" in code_only
                and f"wp::div({xname}," in code_only
                and "ret_0 = " in code_only
                and "ret_1 = " in code_only
            ):
                fast_name = f"{c_func_name}_hip_fast"
                adj.hip_fast_func_name = fast_name
                args_str = ",\n    ".join(forward_args)
                return (
                    f"\n#if defined(__gfx1201__)\n"
                    f"static inline __device__ void {fast_name}(\n"
                    f"    {args_str})\n"
                    f"{{\n"
                    f"    const wp::float32 _len2 = wp::dot({xname}, {xname});\n"
                    f"    if (_len2 == 0.0f) {{ ret_0 = {xname}; ret_1 = 0.0f; return; }}\n"
                    f"    const wp::float32 _inv = rsqrtf(_len2);\n"
                    f"    ret_0 = {xname} * _inv;\n"
                    f"    ret_1 = _len2 * _inv;\n"
                    f"}}\n"
                    f"#endif\n"
                )

    # Pattern 1b: float32 safe_div(float32 x, float32 y) doing where(y != 0, y, eps) + div -> x * rcpf(d)
    if (
        return_type == "wp::float32"
        and len(forward_args) == 2
        and "wp::div(" in forward_body
        and "wp::where(" in forward_body
        and "start_while_" not in forward_body
        and "start_for_" not in forward_body
    ):
        m_x = re.match(r"^\s*wp::float32\s+(var_[a-zA-Z0-9_]+)\s*$", forward_args[0])
        m_y = re.match(r"^\s*wp::float32\s+(var_[a-zA-Z0-9_]+)\s*$", forward_args[1])
        if m_x and m_y:
            xname, yname = m_x.group(1), m_y.group(1)
            code_only = "\n".join(line.split("//", 1)[0].strip() for line in forward_body.splitlines())
            m_where = re.search(
                rf"wp::where\(\s*var_\d+\s*,\s*{re.escape(yname)}\s*,\s*(?P<eps>var_\d+)\s*\)",
                code_only,
            )
            m_eps = (
                re.search(
                    rf"const\s+wp::float32\s+{re.escape(m_where.group('eps'))}\s*=\s*([0-9.eE+-]+)\s*;",
                    code_only,
                )
                if m_where is not None
                else None
            )
            if (
                m_eps is not None
                and f"({yname} != " in code_only
                and f"wp::div({xname}," in code_only
                and code_only.count("wp::div(") == 1
                and code_only.count("wp::where(") == 1
            ):
                eps_lit = m_eps.group(1)
                try:
                    eps_val = float(eps_lit)
                except ValueError:
                    eps_val = 0.0
                if eps_val > 0.0:
                    fast_name = f"{c_func_name}_hip_fast"
                    adj.hip_fast_func_name = fast_name
                    args_str = ",\n    ".join(forward_args)
                    return (
                        f"\n#if defined(__gfx1201__)\n"
                        f"static inline __device__ wp::float32 {fast_name}(\n"
                        f"    {args_str})\n"
                        f"{{\n"
                        f"    const wp::float32 _d = ({yname} != 0.0f) ? {yname} : {eps_lit}f;\n"
                        f"    return {xname} * __builtin_amdgcn_rcpf(_d);\n"
                        f"}}\n"
                        f"template <unsigned _N>\n"
                        f"static inline __device__ wp::vec_t<_N, wp::float32> {fast_name}(\n"
                        f"    wp::vec_t<_N, wp::float32> {xname}, wp::float32 {yname})\n"
                        f"{{\n"
                        f"    const wp::float32 _d = ({yname} != 0.0f) ? {yname} : {eps_lit}f;\n"
                        f"    return {xname} * __builtin_amdgcn_rcpf(_d);\n"
                        f"}}\n"
                        f"#endif\n"
                    )

    # Pattern 1c: float32 norm_l2(vec<2|3|4, f32> v) doing wp::length(v) -> __builtin_amdgcn_sqrtf(wp::dot(v, v))
    if (
        return_type == "wp::float32"
        and len(forward_args) == 1
        and "wp::length(" in forward_body
        and "start_while_" not in forward_body
        and "start_for_" not in forward_body
    ):
        m_v = re.match(r"^\s*wp::vec_t<([234]),\s*wp::float32>\s+(var_[a-zA-Z0-9_]+)\s*$", forward_args[0])
        if m_v is not None:
            vname = m_v.group(2)
            code_only = "\n".join(line.split("//", 1)[0].strip() for line in forward_body.splitlines())
            if (
                f"wp::length({vname})" in code_only
                and code_only.count("wp::length(") == 1
                and code_only.count("return ") == 1
            ):
                fast_name = f"{c_func_name}_hip_fast"
                adj.hip_fast_func_name = fast_name
                args_str = ",\n    ".join(forward_args)
                return (
                    f"\n#if defined(__gfx1201__)\n"
                    f"static inline __device__ wp::float32 {fast_name}(\n"
                    f"    {args_str})\n"
                    f"{{\n"
                    f"    return __builtin_amdgcn_sqrtf(wp::dot({vname}, {vname}));\n"
                    f"}}\n"
                    f"#endif\n"
                )

    # Collect direct callees that already have a fast/noinline sibling
    callee_repls: dict[str, str] = {}
    for sub in getattr(adj, "called_user_functions", ()):
        s_adj = getattr(sub, "adj", None)
        fname = getattr(s_adj, "hip_fast_func_name", None) if s_adj is not None else None
        if fname:
            # Map base C name (strip _hip_fast / _hip_noinline) -> fast name
            base_c = fname.rsplit("_hip_", 1)[0]
            callee_repls[base_c] = fname

    rewritten_body = forward_body
    body_changed = False
    for base_c, fast_c in callee_repls.items():
        pat = re.compile(rf"\b{re.escape(base_c)}\s*\(")
        new_body, cnt = pat.subn(f"{fast_c}(", rewritten_body)
        if cnt > 0:
            rewritten_body = new_body
            body_changed = True

    if "start_while_" not in rewritten_body and "wp::atan2(" in rewritten_body:
        rewritten_body = rewritten_body.replace("wp::atan2(", "wp_hip_fast_atan2(")
        body_changed = True

    # Pattern 2: Propagate fast-math callees to pure callers (never noinline functions with ref out-params)
    if body_changed:
        if "wp::div(" in rewritten_body:
            rewritten_body = rewritten_body.replace("wp::div(", "wp_hip_fast_div(")
        if "wp::sqrt(" in rewritten_body and "wp::float64" not in rewritten_body and "wp::float64" not in "".join(forward_args):
            rewritten_body = rewritten_body.replace("wp::sqrt(", "__builtin_amdgcn_sqrtf(")
        fast_name = f"{c_func_name}_hip_fast"
        adj.hip_fast_func_name = fast_name
        args_str = ",\n    ".join(forward_args)
        return (
            f"\n#if defined(__gfx1201__)\n"
            f"static inline __device__ {return_type} {fast_name}(\n"
            f"    {args_str})\n"
            f"{{\n"
            f"{rewritten_body}\n"
            f"}}\n"
            f"#endif\n"
        )

    return ""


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
        return _maybe_emit_fast_math_func_sibling(adj, c_func_name, return_type, forward_args, forward_body)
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
    adj.hip_lds_atomic_compact_spec = None

    # Also emit a compact-pointer `__attribute__((noinline))` sibling `<c_func_name>_lds_noinline`
    # when all other array params are read-only 1D or row-indexed 2D arrays. Passing raw pointers
    # + dim instead of 80B `wp::array_t` structs by value keeps all args inside the 32-VGPR
    # AMDGPU ABI limit (zero scratch spills) when a kernel calls the helper >= 4 times.
    noinline_src = ""
    compact_arr_info: list[tuple[int, int, int, str]] = []
    compact_ok = True
    compact_body = lds_body
    compact_args = list(forward_args)
    compact_args[arr_idx] = f"float __attribute__((address_space(3)))* __restrict__ {arr_name}"
    extra_compact_args: list[str] = []
    # Strip redundant address_space(3) cast on arr_name inside compact_body
    compact_body = compact_body.replace(
        f"(float __attribute__((address_space(3)))*)({arr_name} + ",
        f"({arr_name} + ",
    )

    for i, a in enumerate(adj.args):
        if i == arr_idx or not matches_array_class(a.type, array):
            continue
        pname = a.emit()
        ep = re.escape(pname)
        if a.type.ndim not in (1, 2):
            compact_ok = False
            break
        if re.search(rf"wp::(?:array_store|store|view)\([^;]*\b{ep}\b|atomic_[^(]*\([^;]*\b{ep}\b|\b{ep}\.(?:shape|strides)\b", compact_body):
            compact_ok = False
            break
        m_ctype = re.match(r"^\s*wp::array_t<(.+)>\s+" + ep + r"\s*$", forward_args[i])
        if m_ctype is None:
            compact_ok = False
            break
        elem_ctype = m_ctype.group(1).strip()
        elem_bytes = type_size_in_bytes(a.type.dtype)
        if a.type.ndim == 1:
            addr_pat = re.compile(
                rf"(?P<ptr>var_[a-zA-Z0-9_]+)\s*=\s*wp::address\(\s*{ep}\s*,\s*(?P<idx>var_[a-zA-Z0-9_]+)\s*\)\s*;"
                + ws
                + rf"(?P<dst>var_[a-zA-Z0-9_]+)\s*=\s*wp::load\(\s*(?P=ptr)\s*,\s*{ep}\s*,\s*var_[a-zA-Z0-9_]+\s*\)\s*;"
            )
            compact_body = addr_pat.sub(
                lambda m, _p=pname: (
                    f"{m.group('dst')} = {_p}[static_cast<unsigned int>(({m.group('idx')} < 0) ? ({m.group('idx')} + {_p}_n) : {m.group('idx')})];"
                ),
                compact_body,
            )
        else:
            # 2D array must only be indexed by row_name in dim 0
            addr_pat = re.compile(
                rf"(?P<ptr>var_[a-zA-Z0-9_]+)\s*=\s*wp::address\(\s*{ep}\s*,\s*{re.escape(row_name)}\s*,\s*(?P<idx>var_[a-zA-Z0-9_]+)\s*\)\s*;"
                + ws
                + rf"(?P<dst>var_[a-zA-Z0-9_]+)\s*=\s*wp::load\(\s*(?P=ptr)\s*,\s*{ep}\s*,\s*var_[a-zA-Z0-9_]+\s*\)\s*;"
            )
            compact_body = addr_pat.sub(
                lambda m, _p=pname: (
                    f"{m.group('dst')} = {_p}[static_cast<unsigned int>(({m.group('idx')} < 0) ? ({m.group('idx')} + {_p}_n) : {m.group('idx')})];"
                ),
                compact_body,
            )
        # Verify no remaining wp::address/index/load references to pname
        if re.search(rf"wp::(?:address|index|load)\([^;]*\b{ep}\b", compact_body):
            compact_ok = False
            break
        compact_args[i] = f"const {elem_ctype} __attribute__((address_space(1)))* __restrict__ {pname}"
        extra_compact_args.append(f"wp::int32 {pname}_n")
        compact_arr_info.append((i, a.type.ndim, elem_bytes, elem_ctype))

    adj.hip_lds_atomic_ro3_spec = None
    if compact_ok and compact_arr_info:
        # Identify indices provably > 0 inside `while (idx > 0 ...)` so we can omit
        # redundant negative-index wrap checks and their `_n` ABI arguments (saves 3+ VGPRs).
        nonneg_idx_vars: set[str] = set()
        for m_gt0 in re.finditer(
            r"(?P<c>var_\d+)\s*=\s*\((?P<v>var_\d+)\s*>\s*(?P<z>var_\d+)\);",
            compact_body,
        ):
            zvar = m_gt0.group("z")
            if re.search(rf"\bconst\s+wp::int32\s+{re.escape(zvar)}\s*=\s*0\s*;", compact_body):
                nonneg_idx_vars.add(m_gt0.group("v"))
        # Variables already used as direct LDS offsets in ds_faddf(arr + idx, ...) are non-negative
        for m_ds in re.finditer(
            rf"__builtin_amdgcn_ds_faddf\(\s*\(\s*{re.escape(arr_name)}\s*\+\s*(?P<v>var_\d+)\s*\)",
            compact_body,
        ):
            nonneg_idx_vars.add(m_ds.group("v"))

        # Check which compact array params actually need `_n` (if any load uses an index not in nonneg_idx_vars)
        kept_extra_args: list[str] = []
        kept_extra_pindices: list[int] = []
        for idx_ci, (pidx, ndim, eb, ect) in enumerate(compact_arr_info):
            pname = adj.args[pidx].emit()
            ep = re.escape(pname)
            # Replace `[static_cast<unsigned int>((idx < 0) ? (idx + pname_n) : idx)]` with
            # `[static_cast<unsigned int>(idx)]` when idx is in nonneg_idx_vars.
            if nonneg_idx_vars:
                for nv in nonneg_idx_vars:
                    compact_body = compact_body.replace(
                        f"{pname}[static_cast<unsigned int>(({nv} < 0) ? ({nv} + {pname}_n) : {nv})]",
                        f"{pname}[static_cast<unsigned int>({nv})]",
                    )
            if f"{pname}_n" in compact_body:
                kept_extra_args.append(f"wp::int32 {pname}_n")
                kept_extra_pindices.append(pidx)
        extra_compact_args = kept_extra_args

        # Re-scalarize wave-uniform 64-bit address_space(1) base pointers into SGPRs
        # inside the noinline helper (every wave32 in rewrite_2d_row_lds_atomics owns a
        # single row, so all 1D and 2D-row base pointers are wave-uniform). Eliminates
        # 64-bit VGPR carry-add on every load inside inner loops and frees ~10 VGPRs.
        scalarize_lines: list[str] = []
        for pidx, _, _, ect in compact_arr_info:
            pname = adj.args[pidx].emit()
            scalarize_lines.append(
                f"    {{ const unsigned long long _su = reinterpret_cast<unsigned long long>({pname}); "
                f"const unsigned long long _su2 = static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_su))))) "
                f"| (static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_su >> 32))))) << 32); "
                f"{pname} = reinterpret_cast<const {ect} __attribute__((address_space(1)))*>(_su2); }}"
            )
        # Also re-scalarize the 32-bit address_space(3) output pointer into an SGPR.
        scalarize_lines.append(
            f"    {arr_name} = reinterpret_cast<float __attribute__((address_space(3)))*>(__builtin_amdgcn_readfirstlane(reinterpret_cast<unsigned int>({arr_name})));"
        )
        # Eliminate duplicate 1D array load immediately after a while-loop break on the same index:
        #   while (...) { s = ...; v1 = arr[expr(s)]; if (v1 <= d) goto end_while; ... }
        #   end_while:; ... if (cond) { v2 = arr[expr(s)]; ... }
        # (Here v1 already holds arr[expr(s)] when the loop exited via break with ptr >= 0.)
        opt_compact_body = compact_body
        m_dup = re.search(
            r"(?P<v1>var_\d+)\s*=\s*(?P<arr>var_[a-zA-Z0-9_]+)\[(?P<iexpr>[^\]]+)\];"
            + ws
            + r"var_\d+\s*=\s*\((?P=v1)\s*<=\s*(?P<dof>var_\d+)\);"
            + ws
            + r"if\s*\(var_\d+\)\s*\{\s*(?://[^\n]*\n\s*)?goto\s+end_while_(?P<wid>\d+);\s*\}",
            opt_compact_body,
        )
        if m_dup is not None:
            v1_tok = m_dup.group("v1")
            arr_tok = m_dup.group("arr")
            iexpr_tok = m_dup.group("iexpr")
            wid = m_dup.group("wid")
            end_lbl = f"end_while_{wid}:;"
            end_pos = opt_compact_body.find(end_lbl, m_dup.end())
            if end_pos >= 0:
                after_end = opt_compact_body[end_pos:]
                dup_pat = re.compile(
                    rf"(?P<v2>var_\d+)\s*=\s*{re.escape(arr_tok)}\[{re.escape(iexpr_tok)}\];"
                )
                m_dup2 = dup_pat.search(after_end)
                if m_dup2 is not None and m_dup2.start() < 400:
                    opt_compact_body = (
                        opt_compact_body[: end_pos + m_dup2.start()]
                        + f"{m_dup2.group('v2')} = {v1_tok};"
                        + opt_compact_body[end_pos + m_dup2.end() :]
                    )

        # Hoist loop-invariant scalar triple product:
        #   jacp = cdof_lin + wp::cross(cdof_ang, offset); J = wp::dot(jacp, vec) * scale;
        #   ==> J = wp::dot(cdof_lin, vec * scale) + wp::dot(cdof_ang, wp::cross(offset, vec * scale));
        m_stp = re.search(
            r"(?P<cang>var_\d+)\s*=\s*wp::spatial_top\((?P<cdof>var_\d+)\);"
            + ws
            + r"(?P<clin>var_\d+)\s*=\s*wp::spatial_bottom\((?P=cdof)\);"
            + ws
            + r"(?P<cr>var_\d+)\s*=\s*wp::cross\((?P=cang),\s*(?P<off>var_[a-zA-Z0-9_]+)\);"
            + ws
            + r"(?P<jp>var_\d+)\s*=\s*wp::add\((?P=clin),\s*(?P=cr)\);"
            + ws
            + r"(?P<dt>var_\d+)\s*=\s*wp::dot\((?P=jp),\s*(?P<vec>var_[a-zA-Z0-9_]+)\);"
            + ws
            + r"(?P<jv>var_\d+)\s*=\s*wp::mul\((?P=dt),\s*(?P<sc>var_[a-zA-Z0-9_]+)\);",
            opt_compact_body,
        )
        stp_hoist = ""
        if (
            m_stp is not None
            and m_stp.group("off") in param_by_name
            and m_stp.group("vec") in param_by_name
            and m_stp.group("sc") in param_by_name
        ):
            off_p, vec_p, sc_p = m_stp.group("off"), m_stp.group("vec"), m_stp.group("sc")
            stp_hoist = (
                f"    const wp::vec_t<3, wp::float32> _stp_wlin = wp::mul({vec_p}, {sc_p});\n"
                f"    const wp::vec_t<3, wp::float32> _stp_wang = wp::cross({off_p}, _stp_wlin);\n"
            )
            opt_compact_body = (
                opt_compact_body[: m_stp.start()]
                + f"{m_stp.group('cang')} = wp::spatial_top({m_stp.group('cdof')});\n"
                + f"                {m_stp.group('clin')} = wp::spatial_bottom({m_stp.group('cdof')});\n"
                + f"                {m_stp.group('jv')} = wp::dot({m_stp.group('clin')}, _stp_wlin) + wp::dot({m_stp.group('cang')}, _stp_wang);"
                + opt_compact_body[m_stp.end() :]
            )

        drop_row_compact = not bool(re.search(rf"\b{re.escape(row_name)}\b", opt_compact_body))
        compact_args_final = [a for idx_a, a in enumerate(compact_args) if not (drop_row_compact and idx_a == row_idx)]
        noinline_body = "\n".join(scalarize_lines) + "\n" + stp_hoist + opt_compact_body
        all_compact_args = ",\n    ".join(compact_args_final + extra_compact_args)
        adj.hip_lds_atomic_compact_spec = (
            c_func_name,
            tuple(compact_arr_info),
            tuple(kept_extra_pindices),
            row_idx if drop_row_compact else -1,
        )
        noinline_src = (
            f"\nstatic __attribute__((noinline)) __device__ void {c_func_name}_lds_noinline(\n"
            f"    {all_compact_args})\n"
            f"{{\n"
            f"{noinline_body}\n"
            f"}}\n"
        )
        # If there is exactly one read-only 2D array param with 4B-aligned element size,
        # emit a unified LDS/global-capable compact sibling that uses native address_space(3)
        # ds_load when the pointer lies in LDS (__builtin_amdgcn_is_shared) and address_space(1)
        # global_load otherwise — avoiding dual call sites and keeping VGPR count <= 96.
        ro2d_list = [info for info in compact_arr_info if info[1] == 2 and (info[2] % 4) == 0]
        if len(ro2d_list) == 1:
            ro_idx, _, ro_eb, ro_ect = ro2d_list[0]
            ro_pname = adj.args[ro_idx].emit()
            ro3_args = list(compact_args)
            ro3_args[ro_idx] = f"const {ro_ect}* __restrict__ {ro_pname}"
            ro3_scalarize = [
                ln for ln in scalarize_lines if f"({ro_pname})" not in ln
            ]
            ro3_scalarize.append(
                f"    {{ const unsigned long long _su = reinterpret_cast<unsigned long long>({ro_pname}); "
                f"const unsigned long long _su2 = static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_su))))) "
                f"| (static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_su >> 32))))) << 32); "
                f"{ro_pname} = reinterpret_cast<const {ro_ect}*>(_su2); }}"
            )
            ro3_hoist_shared = (
                f"    const bool _ro_is_lds = __builtin_amdgcn_is_shared({ro_pname});\n"
                f"    const {ro_ect} __attribute__((address_space(3)))* __restrict__ _ro_p3 = (const {ro_ect} __attribute__((address_space(3)))*)({ro_pname});\n"
                f"    const {ro_ect} __attribute__((address_space(1)))* __restrict__ _ro_p1 = (const {ro_ect} __attribute__((address_space(1)))*)({ro_pname});\n"
            )
            def _repl_ro3_load(m: re.Match) -> str:
                dst = m.group("dst")
                iexpr = m.group("iexpr")
                if ro_eb == 24 and ro_ect == "wp::vec_t<6, wp::float32>":
                    return (
                        f"{{ const unsigned int _ro_i = {iexpr}; "
                        f"if (_ro_is_lds) {{ "
                        f"const float2 __attribute__((address_space(3)))* _p32 = (const float2 __attribute__((address_space(3)))*)(_ro_p3 + _ro_i); "
                        f"const float2 _a = _p32[0], _b = _p32[1], _c = _p32[2]; "
                        f"{dst}[0] = _a.x; {dst}[1] = _a.y; {dst}[2] = _b.x; {dst}[3] = _b.y; {dst}[4] = _c.x; {dst}[5] = _c.y; }} "
                        f"else {{ {dst} = _ro_p1[_ro_i]; }} }}"
                    )
                return (
                    f"{{ const unsigned int _ro_i = {iexpr}; "
                    f"if (_ro_is_lds) {{ {dst} = _ro_p3[_ro_i]; }} "
                    f"else {{ {dst} = _ro_p1[_ro_i]; }} }}"
                )

            ro3_body = re.sub(
                rf"(?P<dst>var_[a-zA-Z0-9_]+)\s*=\s*{re.escape(ro_pname)}\[(?P<iexpr>[^\]]+)\];",
                _repl_ro3_load,
                opt_compact_body,
            )
            ro3_body_inline = ro3_hoist_shared + stp_hoist + ro3_body
            ro3_body_noinline = "\n".join(ro3_scalarize) + "\n" + ro3_hoist_shared + stp_hoist + ro3_body
            # Drop unused row_name parameter from ro3_args to save 1 VGPR in ABI
            drop_row = not bool(re.search(rf"\b{re.escape(row_name)}\b", ro3_body))
            if drop_row:
                ro3_args_final = [a for idx_a, a in enumerate(ro3_args) if idx_a != row_idx]
            else:
                ro3_args_final = ro3_args
            all_ro3_args = ",\n    ".join(ro3_args_final + extra_compact_args)
            adj.hip_lds_atomic_ro3_spec = (c_func_name, ro_idx, ro_eb, ro_ect, row_idx if drop_row else -1)
            noinline_src += (
                f"\nstatic inline __device__ void {c_func_name}_lds_ro3_inline(\n"
                f"    {all_ro3_args})\n"
                f"{{\n"
                f"{ro3_body_inline}\n"
                f"}}\n"
                f"\nstatic __attribute__((noinline)) __device__ void {c_func_name}_lds_ro3_noinline(\n"
                f"    {all_ro3_args})\n"
                f"{{\n"
                f"{ro3_body_noinline}\n"
                f"}}\n"
            )

    return (
        f"\n#if defined(__gfx1201__)\n"
        f"static inline __device__ void {c_func_name}_lds(\n"
        f"    {args_str})\n"
        f"{{\n"
        f"{lds_body}\n"
        f"}}\n"
        f"{noinline_src}"
        f"#endif\n"
    )


def maybe_emit_lds_dirty_func_sibling(
    adj,
    c_func_name: str,
    return_type: str,
    forward_args: list[str],
    forward_body: str,
) -> str:
    """Emit a gfx1201 dirty-bitmask LDS staging sibling `<c_func_name>_lds_dirty` for a `@wp.func`
    that performs write-only 2D array stores at a row parameter (component_ref or array_store).

    Records `adj.hip_lds_dirty_spec = (c_func_name, tuple_of_arr_param_indices, row_param_idx)`.
    """
    adj.hip_lds_dirty_spec = None
    if return_type != "void":
        return ""
    if "wp::store(" not in forward_body and "wp::array_store(" not in forward_body:
        return ""

    param_by_name = {a.emit(): (i, a) for i, a in enumerate(adj.args)}

    comp_store_pat = re.compile(
        r"wp::store\(\s*&\(\s*wp::index\(\s*(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*"
        r"(?P<row>var_[a-zA-Z0-9_]+)\s*,\s*(?P<col>var_[a-zA-Z0-9_]+)\s*\)"
        r"\.component_ref\(\s*(?P<comp>var_[a-zA-Z0-9_]+)\s*\)\s*\)\s*,\s*"
        r"(?P<val>var_[a-zA-Z0-9_]+)\s*\)\s*;"
    )
    arr_store_pat = re.compile(
        r"wp::array_store\(\s*(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*"
        r"(?P<row>var_[a-zA-Z0-9_]+)\s*,\s*(?P<col>var_[a-zA-Z0-9_]+)\s*,\s*"
        r"(?P<val>var_[a-zA-Z0-9_]+)\s*\)\s*;"
    )

    comp_matches = list(comp_store_pat.finditer(forward_body))
    arr_matches = list(arr_store_pat.finditer(forward_body))
    if not comp_matches and not arr_matches:
        return ""

    target_arr_names: list[str] = []
    row_names: set[str] = set()
    for m in comp_matches + arr_matches:
        aname = m.group("arr")
        rname = m.group("row")
        if aname not in param_by_name or rname not in param_by_name:
            continue
        _, aarg = param_by_name[aname]
        if not (matches_array_class(aarg.type, array) and aarg.type.ndim == 2):
            continue
        eb = type_size_in_bytes(aarg.type.dtype)
        if eb < 4 or (eb % 4) != 0:
            continue
        if aname not in target_arr_names:
            target_arr_names.append(aname)
        row_names.add(rname)

    if not target_arr_names or len(target_arr_names) > 2 or len(row_names) != 1:
        return ""

    row_name = next(iter(row_names))
    row_idx, _ = param_by_name[row_name]

    # Safety: target arrays must never be loaded via wp::load in forward_body
    for aname in target_arr_names:
        ep = re.escape(aname)
        if re.search(rf"wp::load\([^;]*\b{ep}\b", forward_body):
            return ""

    target_set = set(target_arr_names)

    def _repl_comp(m: re.Match) -> str:
        if m.group("arr") not in target_set:
            return m.group(0)
        return (
            f"{{ auto* _lds_p = &(wp::index({m.group('arr')}, {m.group('row')}, {m.group('col')})"
            f".component_ref({m.group('comp')})); "
            f"wp::store(_lds_p, {m.group('val')}); "
            f"const unsigned int _lds_w = static_cast<unsigned int>("
            f"reinterpret_cast<const unsigned char*>(_lds_p) - _lds_base) >> 2; "
            f"atomicOr(&_lds_dirty_row[_lds_w >> 5], 1u << (_lds_w & 31u)); }}"
        )

    def _repl_arr(m: re.Match) -> str:
        if m.group("arr") not in target_set:
            return m.group(0)
        arr = m.group("arr")
        col = m.group("col")
        val = m.group("val")
        return (
            f"{{ wp::array_store({arr}, {m.group('row')}, {col}, {val}); "
            f"if (static_cast<unsigned int>({col}) < static_cast<unsigned int>({arr}.shape[1])) {{ "
            f"const unsigned int _lds_w0 = static_cast<unsigned int>("
            f"reinterpret_cast<const unsigned char*>({arr}.data) + static_cast<size_t>({col}) * static_cast<size_t>({arr}.strides[1]) - _lds_base) >> 2; "
            f"constexpr unsigned int _lds_nw = static_cast<unsigned int>(sizeof({val})) >> 2; "
            f"if constexpr (_lds_nw <= 32u) {{ "
            f"const unsigned int _lds_b0 = _lds_w0 & 31u; "
            f"const unsigned int _lds_d0 = _lds_w0 >> 5; "
            f"const unsigned int _lds_m = (_lds_nw == 32u) ? 0xffffffffu : ((1u << _lds_nw) - 1u); "
            f"atomicOr(&_lds_dirty_row[_lds_d0], _lds_m << _lds_b0); "
            f"if (_lds_b0 + _lds_nw > 32u) atomicOr(&_lds_dirty_row[_lds_d0 + 1u], _lds_m >> (32u - _lds_b0)); "
            f"}} else {{ "
            f"for (unsigned int _lds_wi = 0u; _lds_wi < _lds_nw; ++_lds_wi) {{ "
            f"const unsigned int _lds_w = _lds_w0 + _lds_wi; "
            f"atomicOr(&_lds_dirty_row[_lds_w >> 5], 1u << (_lds_w & 31u)); }} }} }} }}"
        )

    dirty_body = comp_store_pat.sub(_repl_comp, forward_body)
    dirty_body = arr_store_pat.sub(_repl_arr, dirty_body)

    dirty_args = list(forward_args) + [
        "const unsigned char* _lds_base",
        "unsigned int* __restrict__ _lds_dirty_row",
    ]
    args_str = ",\n    ".join(dirty_args)
    arr_indices = tuple(param_by_name[aname][0] for aname in target_arr_names)
    adj.hip_lds_dirty_spec = (c_func_name, arr_indices, row_idx)

    # Also emit a direct address_space(3) pointer sibling `<c_func_name>_lds_raw` for
    # Tail-Zero-Split LDS staging (eliminates 64-bit array_t stride math and bounds checks).
    adj.hip_lds_raw_spec = None
    raw_src = ""
    raw_args = list(forward_args)
    raw_elem_ctypes: list[str] = []
    raw_ok = True
    for aname in target_arr_names:
        aidx = param_by_name[aname][0]
        m_ct = re.match(r"^\s*wp::array_t<(.+)>\s+" + re.escape(aname) + r"\s*$", forward_args[aidx])
        if m_ct is None:
            raw_ok = False
            break
        ect = m_ct.group(1).strip()
        raw_elem_ctypes.append(ect)
        raw_args[aidx] = f"{ect} __attribute__((address_space(3)))* __restrict__ {aname}"
    if raw_ok:
        def _repl_comp_raw(m: re.Match) -> str:
            if m.group("arr") not in target_set:
                return m.group(0)
            return f"{m.group('arr')}[static_cast<unsigned int>({m.group('col')})][{m.group('comp')}] = {m.group('val')};"

        def _repl_arr_raw(m: re.Match) -> str:
            if m.group("arr") not in target_set:
                return m.group(0)
            return f"{m.group('arr')}[static_cast<unsigned int>({m.group('col')})] = {m.group('val')};"

        raw_body = comp_store_pat.sub(_repl_comp_raw, forward_body)
        raw_body = arr_store_pat.sub(_repl_arr_raw, raw_body)
        # Drop dead `var_k = &(wp::index(arr, row, col));` statements if var_k is otherwise unused
        dead_idx_pat = re.compile(
            r"(?P<v>var_\d+)\s*=\s*&\(\s*wp::index\(\s*(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*(?P<row>var_[a-zA-Z0-9_]+)\s*,\s*(?P<col>var_[a-zA-Z0-9_]+)\s*\)\s*\)\s*;"
        )
        for dm in list(dead_idx_pat.finditer(raw_body)):
            if dm.group("arr") in target_set:
                vname = dm.group("v")
                stripped = raw_body.replace(dm.group(0), "", 1)
                # Count non-declaration uses of vname (in forward section)
                fwd_p = stripped.find("// forward")
                if fwd_p >= 0 and not re.search(rf"\b{re.escape(vname)}\b", stripped[fwd_p:]):
                    raw_body = stripped
        # Verify no remaining wp::index / wp::address / .shape / .strides on target arrays
        raw_code = "\n".join(line.split("//", 1)[0] for line in raw_body.splitlines())
        for aname in target_arr_names:
            ep = re.escape(aname)
            if re.search(rf"wp::(?:index|address|array_store|store|load)\([^;]*\b{ep}\b|\b{ep}\.(?:shape|strides|data)\b", raw_code):
                raw_ok = False
                break
        if raw_ok:
            # Fast power-of-2 non-negative floordiv/mod when divisor is const 2
            c2_vars = set(re.findall(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*2\s*;", raw_body))
            for c2 in c2_vars:
                raw_body = re.sub(
                    rf"\bwp::floordiv\(\s*(var_[a-zA-Z0-9_]+)\s*,\s*{re.escape(c2)}\s*\)",
                    rf"((\1 >= 0) ? (\1 >> 1) : wp::floordiv(\1, {c2}))",
                    raw_body,
                )
                raw_body = re.sub(
                    rf"\bwp::mod\(\s*(var_[a-zA-Z0-9_]+)\s*,\s*{re.escape(c2)}\s*\)",
                    rf"((\1 >= 0) ? (\1 & 1) : wp::mod(\1, {c2}))",
                    raw_body,
                )
            adj.hip_lds_raw_spec = (c_func_name, arr_indices, row_idx, tuple(raw_elem_ctypes))
            raw_args_str = ",\n    ".join(raw_args)
            raw_src = (
                f"\nstatic inline __device__ void {c_func_name}_lds_raw(\n"
                f"    {raw_args_str})\n"
                f"{{\n"
                f"{raw_body}\n"
                f"}}\n"
            )

    return (
        f"\n#if defined(__gfx1201__)\n"
        f"static inline __device__ void {c_func_name}_lds_dirty(\n"
        f"    {args_str})\n"
        f"{{\n"
        f"{dirty_body}\n"
        f"}}\n"
        f"{raw_src}"
        f"#endif\n"
    )


def _hoist_uniform_2d_ro_loads(
    adj,
    exec_code: str,
    x_var: str,
    excluded: set[str],
    guard_checks: list[str],
) -> tuple[str, str]:
    """Hoist wave-uniform 2D read-only row base pointers into SGPRs inside row-owned LDS loops.

    Replaces `ptr = wp::address(arr, x_var, col); dst = wp::load(ptr, arr, ...);` with
    direct address_space(1) indexing off an SGPR-scalarized row pointer `_uro_<arr>`,
    eliminating per-load 64-bit `row * strides[0]` multiply-adds and negative-row checks.
    """
    ws = r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"
    decls: list[str] = []
    out_code = exec_code
    for arg in adj.args:
        if not (matches_array_class(arg.type, array) and arg.type.ndim == 2):
            continue
        pname = arg.emit()
        if pname in excluded:
            continue
        ep = re.escape(pname)
        # Must be read-only (no stores, atomics, or views)
        if re.search(rf"wp::(?:array_store|store|view)\([^;]*\b{ep}\b|atomic_[^(]*\([^;]*\b{ep}\b", out_code):
            continue
        eb = type_size_in_bytes(arg.type.dtype)
        if eb < 4 or (eb % 4) != 0:
            continue
        m_ct = re.match(r"^\s*wp::array_t<(.+)>\s*$", arg.ctype())
        if m_ct is None:
            continue
        ect = m_ct.group(1).strip()
        load_pat = re.compile(
            rf"(?P<ptr>var_[a-zA-Z0-9_]+)\s*=\s*wp::address\(\s*{ep}\s*,\s*{re.escape(x_var)}\s*,\s*(?P<col>var_[a-zA-Z0-9_]+)\s*\)\s*;"
            + ws
            + rf"(?P<dst>var_[a-zA-Z0-9_]+)\s*=\s*wp::load\(\s*(?P=ptr)\s*,\s*{ep}\s*,\s*var_[a-zA-Z0-9_]+\s*\)\s*;"
        )
        if not load_pat.search(out_code):
            continue
        new_code, cnt = load_pat.subn(
            lambda m, _p=pname: (
                f"{m.group('dst')} = _uro_{_p}[static_cast<unsigned int>(({m.group('col')} < 0) ? ({m.group('col')} + {_p}.shape[1]) : {m.group('col')})];"
            ),
            out_code,
        )
        if cnt == 0:
            continue
        out_code = new_code
        for g in (
            f"({pname}.strides[1] == {eb})",
            f"({pname}.strides[0] >= 0)",
            f"({pname}.shape[0] == static_cast<int>(_lds_s0))",
        ):
            if g not in guard_checks:
                guard_checks.append(g)
        decls.append(
            f"                const unsigned long long _uro_{pname}_u = reinterpret_cast<unsigned long long>("
            f"reinterpret_cast<const unsigned char*>({pname}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({pname}.strides[0]));\n"
            f"                const unsigned long long _uro_{pname}_s = "
            f"static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_uro_{pname}_u))))) | "
            f"(static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_uro_{pname}_u >> 32))))) << 32);\n"
            f"                const {ect} __attribute__((address_space(1)))* __restrict__ _uro_{pname} = "
            f"reinterpret_cast<const {ect} __attribute__((address_space(1)))*>(_uro_{pname}_s);\n"
        )
    return out_code, "".join(decls)


def _compact_pair_layout(adj, body, targets, callees, row, col, guards, staged):
    """Describe a compact row pair only when each array use has known access semantics."""
    from warp._src.types import is_array  # noqa: PLC0415

    lines = [line.strip() for line in body.splitlines() if line.strip()]
    uses = {}
    for line in lines:
        for name in set(re.findall(r"\bvar_\w+\b", line)):
            uses.setdefault(name, []).append(line)
    layouts = []
    outputs = []
    staged_index = None
    for idx, arg in enumerate(adj.args):
        if not is_array(arg.type):
            continue
        tok = arg.emit()
        if tok == staged:
            staged_index = idx
        world_rows = f"({tok}.shape[0] == static_cast<int>(_lds_s0))" in guards
        layouts.append((idx, arg.type.ndim, type_size_in_bytes(arg.type.dtype), world_rows))
        if idx in targets:
            continue
        for line in uses.get(tok, ()):
            address = re.fullmatch(rf"(var_\d+) = wp::address\({tok}, var_\d+(?:, var_\d+)*\);", line)
            if address:
                ptr = address[1]
                if all(other == line or re.fullmatch(rf"var_\d+ = wp::load\({ptr}, {tok}, var_\d+\);", other)
                       for other in uses[ptr]):
                    continue
            shape = re.fullmatch(rf"(var_\d+) = &\({tok}\.shape\);", line)
            if shape and all(other == line or re.fullmatch(rf"var_\d+ = wp::load\({shape[1]}\);", other)
                             for other in uses[shape[1]]):
                continue
            if re.fullmatch(rf"var_\d+ = wp::load\(var_\d+, {tok}, var_\d+\);", line):
                continue
            if any(line.startswith(f"{name}_lds_ro3_{suffix}(") for name in callees for suffix in ("inline", "noinline")):
                if line.count(";") == 1 and not re.search(rf"\b{tok}\b", re.sub(rf"\b{tok}\.(?:data\b|shape\[1\])", "", line)):
                    continue
            if re.fullmatch(rf"wp::array_store\({tok}, {row}, {col}, var_\d+\);", line):
                outputs.append(idx)
                continue
            return None
    if staged_index is None:
        return None
    return {"ro": staged_index, "layouts": layouts, "outputs": sorted(set(outputs))}


def _compact_pair_effects_known(adj):
    # Only lane-local numeric operations are safe across a removed kernel boundary.
    arithmetic = {
        "abs", "acos", "add", "asin", "assign", "assign_inplace", "atan2", "bool", "clamp", "copy",
        "cos", "cross", "div", "dot", "extract", "float", "int", "iter_next", "length", "matrix",
        "max", "min", "mod", "mul", "neg", "range", "round", "sin", "spatial_bottom", "spatial_top",
        "spatial_vector", "sqrt", "sub", "transpose", "vector", "where",
    }
    pending = [adj]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        allowed = arithmetic
        if current is adj:
            allowed = allowed | {"builtin_tid2d", "array_store", "atomic_add", "view", "address", "load"}
        elif getattr(current, "hip_lds_atomic_ro3_spec", None):
            allowed = allowed | {"atomic_add", "view", "address", "load"}
        elif any(matches_array_class(arg.type, array) for arg in current.args):
            return False
        if current is not adj and any(
            "wp::index(" in line and " = " in line and "atomic_add" not in line
            or "wp::array_atomic_" in line or "wp::store(" in line
            for block in current.blocks for line in block.body_forward
        ):
            return False
        if current.hip_scalar_calls is None or not current.hip_scalar_calls <= allowed or current.ref_params:
            return False
        for child in current.called_user_functions:
            if child.adj is None or child.native_snippet is not None or child.replay_snippet is not None:
                return False
            pending.append(child.adj)
    return True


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
    adj.hip_row_lds_grid_meta = None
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

    # Map 2D float32 and vec3f array params: name -> (arg, elem_floats)
    atom_2d_params: dict[str, tuple[object, int]] = {}
    for arg in adj.args:
        if matches_array_class(arg.type, array) and arg.type.ndim == 2:
            dt = arg.type.dtype
            if dt == float32:
                atom_2d_params[arg.emit()] = (arg, 1)
            elif getattr(dt, "_shape_", None) == (3,) and getattr(dt, "_wp_scalar_type_", None) == float32:
                atom_2d_params[arg.emit()] = (arg, 3)
    if not atom_2d_params:
        return forward_body, False
    f32_2d_params = {k: v[0] for k, v in atom_2d_params.items() if v[1] == 1}

    # Collect callees that have an `_lds` sibling (and optional compact `_lds_noinline` / `_lds_ro3` sibling)
    lds_callees: dict[str, tuple[int, int, tuple | None, tuple | None]] = {}
    for sub in getattr(adj, "called_user_functions", ()):
        s_adj = getattr(sub, "adj", None)
        spec = getattr(s_adj, "hip_lds_atomic_spec", None) if s_adj is not None else None
        if spec is not None:
            cname, arr_pos, row_pos = spec
            cspec = getattr(s_adj, "hip_lds_atomic_compact_spec", None)
            ro3_spec = getattr(s_adj, "hip_lds_atomic_ro3_spec", None)
            lds_callees[cname] = (arr_pos, row_pos, cspec, ro3_spec)

    target_arrays: list[str] = []
    compact_guard_checks: list[str] = []
    lds_exec = exec_part
    ro3_arr_info: tuple[str, int, str] | None = None  # (arr_tok, elem_bytes, elem_ctype)

    # 1. Rewrite direct callee calls with `_lds` (or compact `_lds_noinline` / `_lds_ro3`)
    callee_rewritten = 0
    use_compact_any = False
    for cname, (arr_pos, row_pos, cspec, ro3_spec) in lds_callees.items():
        compact_info = cspec[1] if cspec is not None else None
        kept_extra_pindices = set(cspec[2]) if cspec is not None else set()
        drop_row_compact = cspec[3] if cspec is not None else -1
        call_pat = re.compile(rf"\b{re.escape(cname)}\s*\(([^;]*)\)\s*;")
        matching_calls = 0
        ro3_toks: set[str] = set()
        for m in call_pat.finditer(lds_exec):
            args = [a.strip() for a in m.group(1).split(",")]
            if arr_pos < len(args) and row_pos < len(args) and args[arr_pos] in f32_2d_params and args[row_pos] == x_var:
                matching_calls += 1
                if ro3_spec is not None and ro3_spec[1] < len(args):
                    ro3_toks.add(args[ro3_spec[1]])
        use_compact = compact_info is not None and matching_calls >= 4
        if use_compact:
            use_compact_any = True
        use_ro3 = (
            compact_info is not None
            and ro3_spec is not None
            and len(ro3_toks) == 1
            and ro3_arr_info is None
        )
        if use_ro3:
            ro3_tok = next(iter(ro3_toks))
            # Verify ro3_tok is read-only across the kernel
            if re.search(rf"wp::(?:array_store|store)\([^;]*\b{re.escape(ro3_tok)}\b|atomic_[^(]*\([^;]*\b{re.escape(ro3_tok)}\b", exec_part):
                use_ro3 = False
            else:
                ro3_arr_info = (ro3_tok, ro3_spec[2], ro3_spec[3])

        def _repl_call(
            m: re.Match,
            _use_compact: bool = use_compact,
            _use_ro3: bool = use_ro3,
            _ro3_spec: tuple | None = ro3_spec,
            _cinfo: tuple | None = compact_info,
            _kept_extra: set[int] = kept_extra_pindices,
            _drop_row_c: int = drop_row_compact,
        ) -> str:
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
            callee_rewritten += 1
            if (_use_compact or _use_ro3) and _cinfo is not None:
                c_args = list(args)
                c_args[arr_pos] = f"(float __attribute__((address_space(3)))*)(_lds_{arr_tok})"
                extra_dims: list[str] = []
                for pidx, ndim, eb, ect in _cinfo:
                    atok = c_args[pidx]
                    if ndim == 1:
                        c_args[pidx] = f"(const {ect} __attribute__((address_space(1)))*)({atok}.data)"
                        if pidx in _kept_extra:
                            extra_dims.append(f"{atok}.shape[0]")
                        g = f"({atok}.strides[0] == {eb})"
                        if g not in compact_guard_checks:
                            compact_guard_checks.append(g)
                    else:
                        c_args[pidx] = (
                            f"(const {ect} __attribute__((address_space(1)))*)(reinterpret_cast<const unsigned char*>({atok}.data)"
                            f" + static_cast<size_t>({x_var}) * static_cast<size_t>({atok}.strides[0]))"
                        )
                        if pidx in _kept_extra:
                            extra_dims.append(f"{atok}.shape[1]")
                        for g in (
                            f"({atok}.strides[1] == {eb})",
                            f"({atok}.strides[0] >= 0)",
                            f"({atok}.shape[0] == static_cast<int>(_lds_s0))",
                        ):
                            if g not in compact_guard_checks:
                                compact_guard_checks.append(g)
                if _use_ro3 and _ro3_spec is not None:
                    ro_idx, ro_ect, drop_row_idx = _ro3_spec[1], _ro3_spec[3], _ro3_spec[4]
                    ro3_call_args = list(c_args)
                    ro3_call_args[ro_idx] = "_lds_ro3_ptr"
                    if drop_row_idx >= 0:
                        ro3_call_args = [a for idx_a, a in enumerate(ro3_call_args) if idx_a != drop_row_idx]
                    ro3_fn = f"{cname}_lds_ro3_noinline" if _use_compact else f"{cname}_lds_ro3_inline"
                    return f"{ro3_fn}({', '.join(ro3_call_args + extra_dims)});"
                if _drop_row_c >= 0:
                    c_args = [a for idx_a, a in enumerate(c_args) if idx_a != _drop_row_c]
                return f"{cname}_lds_noinline({', '.join(c_args + extra_dims)});"
            args[arr_pos] = f"_lds_{arr_tok}"
            return f"{cname}_lds({', '.join(args)});"

        lds_exec = call_pat.sub(_repl_call, lds_exec)

    # 2. Rewrite direct `v = wp::view(arr, x_var); ... var_r = wp::hip_atomic_add_distinct_row(v, col, val, arr, x_var, _idx, dim);`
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

    direct_rewritten = 0

    def _repl_dist(m: re.Match) -> str:
        nonlocal direct_rewritten
        arr_tok = m.group("arr")
        vrow = m.group("vrow")
        ret_var = m.group("ret")
        if arr_tok not in f32_2d_params or view_to_arr.get(vrow) != arr_tok:
            return m.group(0)
        # Only rewrite if return value is unused (LDS atomic returns LDS-relative old value, not global)
        if len(re.findall(rf"\b{re.escape(ret_var)}\b", exec_part)) > 1:
            return m.group(0)
        if arr_tok not in target_arrays:
            target_arrays.append(arr_tok)
        direct_rewritten += 1
        return (
            f"__builtin_amdgcn_ds_faddf("
            f"(float __attribute__((address_space(3)))*)(_lds_{arr_tok} + {m.group('col')}), "
            f"{m.group('val')}, 0, 0, false);"
        )

    lds_exec = dist_pat.sub(_repl_dist, lds_exec)

    # 3. Rewrite direct 2D `var_r = wp::atomic_add(arr, x_var, col, val);` and
    #    `wp_hip_atomic_add_(?:vec|f32)_noret(&wp::index(arr, x_var, col), val);` (f32 or vec3f)
    direct_2d_pat = re.compile(
        r"(?:(?P<ret>var_\d+)\s*=\s*wp::atomic_add\(\s*"
        r"(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*" + re.escape(x_var) + r"\s*,\s*"
        r"(?P<col>var_[a-zA-Z0-9_]+)\s*,\s*(?P<val>var_[a-zA-Z0-9_]+)\s*\)"
        r"|wp_hip_atomic_add_(?:vec|f32)_noret\(\s*&wp::index\(\s*"
        r"(?P<arr2>var_[a-zA-Z0-9_]+)\s*,\s*" + re.escape(x_var) + r"\s*,\s*"
        r"(?P<col2>var_[a-zA-Z0-9_]+)\s*\)\s*,\s*(?P<val2>var_[a-zA-Z0-9_]+)\s*\))\s*;"
    )
    direct_2d_floats = 0

    def _repl_direct_2d(m: re.Match) -> str:
        nonlocal direct_rewritten, direct_2d_floats
        arr_tok = m.group("arr") or m.group("arr2")
        ret_var = m.group("ret")
        col = m.group("col") or m.group("col2")
        val = m.group("val") or m.group("val2")
        if arr_tok not in atom_2d_params:
            return m.group(0)
        if ret_var is not None and len(re.findall(rf"\b{re.escape(ret_var)}\b", exec_part)) > 1:
            return m.group(0)
        _, elem_floats = atom_2d_params[arr_tok]
        if arr_tok not in target_arrays:
            target_arrays.append(arr_tok)
        direct_rewritten += 1
        direct_2d_floats += elem_floats
        if elem_floats == 1:
            return (
                f"__builtin_amdgcn_ds_faddf("
                f"(float __attribute__((address_space(3)))*)(_lds_{arr_tok} + {col}), "
                f"{val}, 0, 0, false);"
            )
        return (
            f"{{ const unsigned int _lds_vb = static_cast<unsigned int>({col}) * 3u; "
            f"__builtin_amdgcn_ds_faddf((float __attribute__((address_space(3)))*)(_lds_{arr_tok} + _lds_vb), ({val})[0], 0, 0, false); "
            f"__builtin_amdgcn_ds_faddf((float __attribute__((address_space(3)))*)(_lds_{arr_tok} + _lds_vb + 1u), ({val})[1], 0, 0, false); "
            f"__builtin_amdgcn_ds_faddf((float __attribute__((address_space(3)))*)(_lds_{arr_tok} + _lds_vb + 2u), ({val})[2], 0, 0, false); }}"
        )

    lds_exec = direct_2d_pat.sub(_repl_direct_2d, lds_exec)

    if callee_rewritten == 0 and direct_rewritten == 0:
        return forward_body, False
    # For direct-only (no LDS callees), require at least one vec3f target or multiple atomic sites
    # so we don't fire on sparse small-s1 scalar kernels.
    if callee_rewritten == 0 and direct_2d_floats < 3:
        return forward_body, False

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
    lds_exec = re.sub(r"\breturn\s*;", "goto _lds_col_done;", lds_exec)
    lds_exec = re.sub(r"\b((?:start|end)_(?:while|for)_\d+)\b", r"_lds_\1", lds_exec)
    lds_exec = _fast_int32_mod1(decl_part + lds_exec)[len(decl_part) :]

    # Rewrite calls to pure fast-math / outlined-cold-solver `@wp.func` siblings in lds_exec
    for sub in getattr(adj, "called_user_functions", ()):
        s_adj = getattr(sub, "adj", None)
        fname = getattr(s_adj, "hip_fast_func_name", None) if s_adj is not None else None
        if fname:
            base_c = fname.rsplit("_hip_", 1)[0]
            lds_exec = re.sub(rf"\b{re.escape(base_c)}\s*\(", f"{fname}(", lds_exec)

    fb_exec = rewrite_tid2d_u32(decl_part + exec_part)[len(decl_part) :]

    guard_checks = ["(_lds_s1 > 0u)"] + compact_guard_checks
    nvar_decls = []
    ptr_decls = []
    flush_lines = []
    offset_expr = "0u"
    target_elem_floats = [atom_2d_params[p][1] for p in target_arrays]
    for idx_a, pname in enumerate(target_arrays):
        ef = target_elem_floats[idx_a]
        eb = ef * 4
        nvar = f"_lds_n{idx_a}"
        nvar_decls.append(
            f"    const unsigned int {nvar} = static_cast<unsigned int>({pname}.shape[1])"
            + (f" * {ef}u;" if ef > 1 else ";")
        )
        guard_checks.append(f"({pname}.strides[1] == {eb})")
        guard_checks.append(f"({pname}.strides[0] >= 0)")
        guard_checks.append(f"(({pname}.strides[0] & 3) == 0)")
        guard_checks.append(f"({pname}.shape[0] == static_cast<int>(_lds_s0))")
        guard_checks.append(f"({pname}.shape[1] > 0)")
        ptr_decls.append(
            f"        float* __restrict__ _lds_{pname} = _lds_base + ({offset_expr});"
        )
        # Vectorize store-only and accumulate (+=) flushes using native LDS loads.
        # For heavy >=4-call kernels (use_compact_any), keep flush compact so VGPRs stay <= 96 (0 spills).
        if not use_compact_any:
            flush_lines.append(
                f"            {{\n"
                f"                float* __restrict__ _dst = reinterpret_cast<float*>({pname}.data) + static_cast<size_t>(_lds_row) * (static_cast<size_t>({pname}.strides[0]) >> 2);\n"
                f"                const unsigned int _align_bits = static_cast<unsigned int>(reinterpret_cast<size_t>(_dst) | reinterpret_cast<size_t>(_lds_{pname}));\n"
                f"                if (_lds_store_only) {{\n"
                f"                    if ((_align_bits & 15u) == 0u) {{\n"
                f"                        const unsigned int _n4 = {nvar} >> 2;\n"
                f"                        float4* __restrict__ _d4 = reinterpret_cast<float4*>(_dst);\n"
                f"                        const float4* __restrict__ _s4 = reinterpret_cast<const float4*>(_lds_{pname});\n"
                f"                        for (unsigned int _fi = _lds_tid; _fi < _n4; _fi += _lds_sub_dim) _d4[_fi] = _s4[_fi];\n"
                f"                        for (unsigned int _fi = (_n4 << 2) + _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) _dst[_fi] = _lds_{pname}[_fi];\n"
                f"                    }} else if ((_align_bits & 7u) == 0u) {{\n"
                f"                        const unsigned int _n2 = {nvar} >> 1;\n"
                f"                        float2* __restrict__ _d2 = reinterpret_cast<float2*>(_dst);\n"
                f"                        const float2* __restrict__ _s2 = reinterpret_cast<const float2*>(_lds_{pname});\n"
                f"                        for (unsigned int _fi = _lds_tid; _fi < _n2; _fi += _lds_sub_dim) _d2[_fi] = _s2[_fi];\n"
                f"                        if (({nvar} & 1u) != 0u && _lds_tid == 0u) _dst[{nvar} - 1u] = _lds_{pname}[{nvar} - 1u];\n"
                f"                    }} else {{\n"
                f"                        for (unsigned int _fi = _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) _dst[_fi] = _lds_{pname}[_fi];\n"
                f"                    }}\n"
                f"                }} else {{\n"
                f"                    const unsigned int _n4 = {nvar} >> 2;\n"
                f"                    const float4* __restrict__ _s4 = reinterpret_cast<const float4*>(_lds_{pname});\n"
                f"                    for (unsigned int _fi = _lds_tid; _fi < _n4; _fi += _lds_sub_dim) {{\n"
                f"                        const float4 _v4 = _s4[_fi];\n"
                f"                        if (_v4.x != 0.0f || _v4.y != 0.0f || _v4.z != 0.0f || _v4.w != 0.0f) {{\n"
                f"                            const unsigned int _bi = _fi << 2;\n"
                f"                            if (_v4.x != 0.0f) _dst[_bi] += _v4.x;\n"
                f"                            if (_v4.y != 0.0f) _dst[_bi + 1u] += _v4.y;\n"
                f"                            if (_v4.z != 0.0f) _dst[_bi + 2u] += _v4.z;\n"
                f"                            if (_v4.w != 0.0f) _dst[_bi + 3u] += _v4.w;\n"
                f"                        }}\n"
                f"                    }}\n"
                f"                    for (unsigned int _fi = (_n4 << 2) + _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) {{\n"
                f"                        const float _v = _lds_{pname}[_fi];\n"
                f"                        if (_v != 0.0f) _dst[_fi] += _v;\n"
                f"                    }}\n"
                f"                }}\n"
                f"            }}"
            )
        else:
            flush_lines.append(
                f"            {{\n"
                f"                float* __restrict__ _dst = reinterpret_cast<float*>({pname}.data) + static_cast<size_t>(_lds_row) * (static_cast<size_t>({pname}.strides[0]) >> 2);\n"
                f"                if (_lds_store_only) {{\n"
                f"                    for (unsigned int _fi = _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) _dst[_fi] = _lds_{pname}[_fi];\n"
                f"                }} else {{\n"
                f"                    const unsigned int _n2 = {nvar} >> 1;\n"
                f"                    const float2* __restrict__ _s2 = reinterpret_cast<const float2*>(_lds_{pname});\n"
                f"                    for (unsigned int _fi = _lds_tid; _fi < _n2; _fi += _lds_sub_dim) {{\n"
                f"                        const float2 _v2 = _s2[_fi];\n"
                f"                        if ((__float_as_uint(_v2.x) | __float_as_uint(_v2.y)) != 0u) {{\n"
                f"                            if (_v2.x != 0.0f) _dst[_fi << 1] += _v2.x;\n"
                f"                            if (_v2.y != 0.0f) _dst[(_fi << 1) + 1u] += _v2.y;\n"
                f"                        }}\n"
                f"                    }}\n"
                f"                    if (({nvar} & 1u) != 0u && _lds_tid == 0u) {{\n"
                f"                        const float _v = _lds_{pname}[{nvar} - 1u];\n"
                f"                        if (_v != 0.0f) _dst[{nvar} - 1u] += _v;\n"
                f"                    }}\n"
                f"                }}\n"
                f"            }}"
            )
        offset_expr = f"(({offset_expr}) + {nvar} + 3u) & ~3u"

    # Collect structural metadata for graph-planner store-only & 2-producer fusion
    import ctypes as _ctypes  # noqa: PLC0415
    import hashlib as _hashlib  # noqa: PLC0415
    from warp._src.types import array_t as _array_t, is_array as _is_array, is_struct as _is_struct  # noqa: PLC0415

    arg_emit_to_idx = {a.emit(): i for i, a in enumerate(adj.args)}
    target_indices = [arg_emit_to_idx[p] for p in target_arrays if p in arg_emit_to_idx]
    arg_sizes: list[int] = []
    arg_decls: list[str] = []
    meta_ok = len(target_indices) == len(target_arrays)
    for a in adj.args:
        if _is_struct(a.type):
            meta_ok = False
            break
        if _is_array(a.type):
            if not matches_array_class(a.type, array) or _is_struct(a.type.dtype):
                meta_ok = False
                break
            arg_sizes.append(_ctypes.sizeof(_array_t))
        elif hasattr(a.type, "_type_"):
            arg_sizes.append(_ctypes.sizeof(a.type._type_))
        else:
            meta_ok = False
            break
        arg_decls.append(f"{a.ctype()} {a.emit()}")

    has_non_target_writes = ("wp::array_store(" in code_only) or ("wp::store(" in code_only)
    if not has_non_target_writes:
        for sub in getattr(adj, "called_user_functions", ()):
            s_adj = getattr(sub, "adj", None)
            if s_adj is None:
                has_non_target_writes = True
                break
            if getattr(s_adj, "hip_lds_atomic_spec", None) is not None:
                continue
            for blk in getattr(s_adj, "blocks", ()):
                for st in getattr(blk, "body_forward", ()):
                    if any(tok in st for tok in ("wp::array_store(", "wp::store(", "atomic_", "hip_atomic_")):
                        has_non_target_writes = True
                        break
                if has_non_target_writes:
                    break
            if has_non_target_writes:
                break

    atom_excluded = set(target_arrays)
    if ro3_arr_info is not None:
        atom_excluded.add(ro3_arr_info[0])
    hoisted_exec, uro_atom_decls = _hoist_uniform_2d_ro_loads(adj, lds_exec, x_var, atom_excluded, guard_checks)

    pair = None
    if meta_ok and ro3_arr_info is not None and _compact_pair_effects_known(adj):
        pair = _compact_pair_layout(adj, code_only, target_indices, lds_callees, x_var, y_var, guard_checks, ro3_arr_info[0])
    tag_comment = ""
    if meta_ok:
        tag_src = "\n".join(arg_decls) + "\n---\n" + decl_part + "\n---\n" + lds_exec
        if pair:
            tag_src += "\ncompact_pair_v2:" + repr(pair)
        tag_hex = _hashlib.sha256(tag_src.encode("utf-8")).hexdigest()[:16]
        tag_comment = f"    // hip_row_lds_tag:{tag_hex}\n"
        adj.hip_row_lds_atomic_meta = {
            "tag": tag_hex,
            "target_indices": tuple(target_indices),
            "target_names": tuple(target_arrays),
            "num_args": len(adj.args),
            "arg_sizes": tuple(arg_sizes),
            "arg_decls": tuple(arg_decls),
            "decl_part": decl_part,
            "lds_exec": lds_exec,
            "has_non_target_writes": has_non_target_writes,
            "pair": pair,
        }

    total_floats_expr = offset_expr
    lds_cap = 4088
    row4_cap = 1016
    row2_cap = 2040
    row4_stride = 1024
    row2_stride = 2048
    if len(target_indices) == len(target_arrays):
        adj.hip_row_lds_grid_meta = {
            "mode": "atomics",
            "compact_pair": pair is not None,
            "target_indices": list(target_indices),
            "target_elem_floats": list(target_elem_floats),
            "lds_cap": lds_cap,
            "row4_cap": row4_cap,
            "row2_cap": row2_cap,
        }
        if callee_rewritten == 0:
            adj.hip_row_lds_grid_meta["min_s1_mult"] = direct_2d_floats
    lds_exec = hoisted_exec

    if callee_rewritten == 0:
        guard_checks.append(f"((_lds_s1 * {direct_2d_floats}u) >= ({total_floats_expr}))")
    guard_expr = " && ".join(guard_checks) + f" && (({total_floats_expr}) <= {lds_cap}u)"

    ro3_setup = ""
    ro3_preload = ""
    ro3_ptr_decl = ""
    if ro3_arr_info is not None:
        ro_tok, ro_eb, ro_ect = ro3_arr_info
        ro_ef = ro_eb // 4
        ro3_setup = (
            f"        const bool _lds_ro3_ok = ({ro_tok}.shape[1] > 0) && ((((_lds_tot + 3u) & ~3u) + static_cast<unsigned int>({ro_tok}.shape[1]) * {ro_ef}u) <= ((_lds_rows_per_blk == 4u) ? {row4_cap}u : ((_lds_rows_per_blk == 2u) ? {row2_cap}u : {lds_cap}u)));\n"
        )
        ro3_ptr_decl = (
            f"            const {ro_ect}* _lds_ro3_ptr = nullptr;\n"
            f"            if (_lds_row_valid) {{\n"
            f"                const unsigned long long _rp_u = reinterpret_cast<unsigned long long>(_lds_ro3_ok ? reinterpret_cast<const {ro_ect}*>(_lds_base + ((_lds_tot + 3u) & ~3u)) : reinterpret_cast<const {ro_ect}*>(reinterpret_cast<const unsigned char*>({ro_tok}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({ro_tok}.strides[0])));\n"
            f"                const unsigned long long _rp_s = static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_rp_u))))) | (static_cast<unsigned long long>(static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<unsigned int>(_rp_u >> 32))))) << 32);\n"
            f"                _lds_ro3_ptr = reinterpret_cast<const {ro_ect}*>(_rp_s);\n"
            f"            }}\n"
        )
        if not use_compact_any:
            ro3_preload = (
                f"            if (_lds_ro3_ok && _lds_row_valid) {{\n"
                f"                const unsigned int _lds_ro3_nf = static_cast<unsigned int>({ro_tok}.shape[1]) * {ro_ef}u;\n"
                f"                const float* __restrict__ _ro_src = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>({ro_tok}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({ro_tok}.strides[0]));\n"
                f"                float* __restrict__ _ro_lds = _lds_base + ((_lds_tot + 3u) & ~3u);\n"
                f"                if ((reinterpret_cast<size_t>(_ro_src) & 15u) == 0u) {{\n"
                f"                    const unsigned int _rn4 = _lds_ro3_nf >> 2;\n"
                f"                    const float4* __restrict__ _rs4 = reinterpret_cast<const float4*>(_ro_src);\n"
                f"                    float4* __restrict__ _rd4 = reinterpret_cast<float4*>(_ro_lds);\n"
                f"                    for (unsigned int _ri = _lds_tid; _ri < _rn4; _ri += _lds_sub_dim) _rd4[_ri] = _rs4[_ri];\n"
                f"                    for (unsigned int _ri = (_rn4 << 2) + _lds_tid; _ri < _lds_ro3_nf; _ri += _lds_sub_dim) _ro_lds[_ri] = _ro_src[_ri];\n"
                f"                }} else if ((reinterpret_cast<size_t>(_ro_src) & 7u) == 0u) {{\n"
                f"                    const unsigned int _rn2 = _lds_ro3_nf >> 1;\n"
                f"                    const float2* __restrict__ _rs2 = reinterpret_cast<const float2*>(_ro_src);\n"
                f"                    float2* __restrict__ _rd2 = reinterpret_cast<float2*>(_ro_lds);\n"
                f"                    for (unsigned int _ri = _lds_tid; _ri < _rn2; _ri += _lds_sub_dim) _rd2[_ri] = _rs2[_ri];\n"
                f"                    if ((_lds_ro3_nf & 1u) != 0u && _lds_tid == 0u) _ro_lds[_lds_ro3_nf - 1u] = _ro_src[_lds_ro3_nf - 1u];\n"
                f"                }} else {{\n"
                f"                    for (unsigned int _ri = _lds_tid; _ri < _lds_ro3_nf; _ri += _lds_sub_dim) _ro_lds[_ri] = _ro_src[_ri];\n"
                f"                }}\n"
                f"            }}\n"
            )
        else:
            ro3_preload = (
                f"            if (_lds_ro3_ok && _lds_row_valid) {{\n"
                f"                const unsigned int _lds_ro3_nf = static_cast<unsigned int>({ro_tok}.shape[1]) * {ro_ef}u;\n"
                f"                const float* __restrict__ _ro_src = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>({ro_tok}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({ro_tok}.strides[0]));\n"
                f"                float* __restrict__ _ro_lds = _lds_base + ((_lds_tot + 3u) & ~3u);\n"
                f"                if ((reinterpret_cast<size_t>(_ro_src) & 7u) == 0u) {{\n"
                f"                    const unsigned int _rn2 = _lds_ro3_nf >> 1;\n"
                f"                    const float2* __restrict__ _rs2 = reinterpret_cast<const float2*>(_ro_src);\n"
                f"                    float2* __restrict__ _rd2 = reinterpret_cast<float2*>(_ro_lds);\n"
                f"                    for (unsigned int _ri = _lds_tid; _ri < _rn2; _ri += _lds_sub_dim) _rd2[_ri] = _rs2[_ri];\n"
                f"                    if ((_lds_ro3_nf & 1u) != 0u && _lds_tid == 0u) _ro_lds[_lds_ro3_nf - 1u] = _ro_src[_lds_ro3_nf - 1u];\n"
                f"                }} else {{\n"
                f"                    for (unsigned int _ri = _lds_tid; _ri < _lds_ro3_nf; _ri += _lds_sub_dim) _ro_lds[_ri] = _ro_src[_ri];\n"
                f"                }}\n"
                f"            }}\n"
            )

    combined = (
        f"{decl_part}\n"
        f"{tag_comment}"
        f"    const unsigned int _lds_s0 = static_cast<unsigned int>(dim.shape[0]);\n"
        f"    const unsigned int _lds_s1 = static_cast<unsigned int>(dim.shape[1]);\n"
        f"    const bool _lds_store_only = (dim.coord_mult == 0);\n"
        + "\n".join(nvar_decls)
        + f"\n    const unsigned int _lds_tot = {total_floats_expr};\n"
        f"    if (__builtin_expect(({guard_expr}), 1)) {{\n"
        f"        __shared__ alignas(16) float _lds_mem[4096];\n"
        f"        const unsigned int _lds_rows_per_blk = (blockDim.x == 256u) ? ((_lds_s1 <= 64u && _lds_tot <= {row4_cap}u) ? 4u : ((_lds_s1 <= 256u && _lds_tot <= {row2_cap}u) ? 2u : 1u)) : 1u;\n"
        f"        const unsigned int _lds_sub_dim = (_lds_rows_per_blk == 4u) ? 64u : ((_lds_rows_per_blk == 2u) ? 128u : blockDim.x);\n"
        f"        const unsigned int _lds_sub = (_lds_rows_per_blk == 4u) ? (threadIdx.x >> 6) : ((_lds_rows_per_blk == 2u) ? (threadIdx.x >> 7) : 0u);\n"
        f"        const unsigned int _lds_tid = (_lds_rows_per_blk == 4u) ? (threadIdx.x & 63u) : ((_lds_rows_per_blk == 2u) ? (threadIdx.x & 127u) : threadIdx.x);\n"
        f"        const unsigned int _lds_slice_stride = (_lds_rows_per_blk == 4u) ? {row4_stride}u : ((_lds_rows_per_blk == 2u) ? {row2_stride}u : 0u);\n"
        f"        float* __restrict__ _lds_base = _lds_mem + _lds_sub * _lds_slice_stride;\n"
        + "\n".join(ptr_decls)
        + "\n"
        + ro3_setup
        + f"        const unsigned int _lds_tot4 = (_lds_tot + 3u) >> 2;\n"
        f"        for (unsigned int _lds_base_row = blockIdx.x * _lds_rows_per_blk; _lds_base_row < _lds_s0; _lds_base_row += gridDim.x * _lds_rows_per_blk) {{\n"
        f"            const unsigned int _lds_row = _lds_base_row + _lds_sub;\n"
        f"            const bool _lds_row_valid = (_lds_row < _lds_s0);\n"
        f"            float4* __restrict__ _lds_z4 = reinterpret_cast<float4*>(_lds_base);\n"
        f"            for (unsigned int _zi = _lds_tid; _zi < _lds_tot4; _zi += _lds_sub_dim) _lds_z4[_zi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        + ro3_preload
        + ro3_ptr_decl
        + f"            __syncthreads();\n"
        f"            if (_lds_row_valid) {{\n"
        + uro_atom_decls
        + f"                for (unsigned int _lds_col = _lds_tid; _lds_col < _lds_s1; _lds_col += _lds_sub_dim) {{\n"
        + lds_exec
        + "\n                _lds_col_done:;\n"
        + f"                }}\n"
        + f"            }}\n"
        f"            __syncthreads();\n"
        f"            if (_lds_row_valid) {{\n"
        + "\n".join(flush_lines)
        + "\n            }\n"
        f"            if (_lds_base_row + gridDim.x * _lds_rows_per_blk < _lds_s0) __syncthreads();\n"
        f"        }}\n"
        f"    }} else {{\n"
        f"        if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;\n"
        + fb_exec
        + f"\n    }}\n"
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
    adj.hip_row_lds_grid_meta = None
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
                                sm = re.search(rf"wp::(?:store|array_store)\(\s*(?:&\(\s*wp::index\(\s*)?{cep}\s*,\s*([^,]+),", stmt)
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

    # Check if we can eliminate global preload using a 1-bit-per-4B-word dirty bitmask in LDS.
    # All helper calls referencing any `_lds_<pname>` must have a `_lds_dirty` sibling, and all
    # direct writes to `_lds_<pname>` must be `wp::array_store(_lds_<pname>, row, col, val);`.
    staged_lds_names = {f"_lds_{pname}" for pname, _, _ in staged_args}
    dirty_callees: dict[str, tuple[tuple[int, ...], int]] = {}
    for cobj in callee_by_key.values():
        c_adj = getattr(cobj, "adj", None)
        dspec = getattr(c_adj, "hip_lds_dirty_spec", None) if c_adj is not None else None
        if dspec is not None:
            cname, arr_pos_tuple, row_pos = dspec
            dirty_callees[cname] = (arr_pos_tuple, row_pos)

    use_dirty_mask = True
    dirty_exec = lds_exec

    # Rewrite helper calls that touch staged_lds_names -> `<cname>_lds_dirty(..., _lds_base, _lds_dirty_row)`
    for ckey, cobj in callee_by_key.items():
        call_pat = re.compile(rf"\b({re.escape(ckey)}_\d+)\s*\(([^;]*)\)\s*;")

        def _repl_dirty_call(m: re.Match) -> str:
            nonlocal use_dirty_mask
            cname = m.group(1)
            raw_args = m.group(2)
            cargs = [a.strip() for a in raw_args.split(",")]
            touched_positions = [i for i, tok in enumerate(cargs) if tok in staged_lds_names]
            if not touched_positions:
                return m.group(0)
            spec = dirty_callees.get(cname)
            if spec is None:
                use_dirty_mask = False
                return m.group(0)
            arr_pos_tuple, row_pos = spec
            if not set(touched_positions).issubset(set(arr_pos_tuple)):
                use_dirty_mask = False
                return m.group(0)
            if row_pos >= len(cargs) or cargs[row_pos] != x_var:
                use_dirty_mask = False
                return m.group(0)
            return f"{cname}_lds_dirty({raw_args}, _lds_base, _lds_dirty_row);"

        dirty_exec = call_pat.sub(_repl_dirty_call, dirty_exec)

    # Detect a leading strided tail-zeroing loop over all staged arrays:
    #   r = base + y_var;
    #   while (r < arr.shape[1]) {
    #       arr_a[x_var, r] = zero_a; arr_b[x_var, r] = zero_b;
    #       r += stride;
    #   }
    # When present (and use_dirty_mask is True with 2 equal-width staged arrays), we can
    # stage ONLY the active prefix [0 .. base) in 16 KB LDS (4 WGs/CU = 2x occupancy vs
    # 31 KB!) and zero-fill [base .. shape[1]) directly to global memory with coalesced
    # 128-bit nontemporal stores — eliminating >50% of LDS writes, ds_or_b32 atomics,
    # and LDS reads.
    tail_zero_match = None
    if use_dirty_mask and len(staged_args) == 2:
        ws_tz = r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"
        id_tz = r"var_[a-zA-Z0-9_]+"
        l0_name = f"_lds_{staged_args[0][0]}"
        l1_name = f"_lds_{staged_args[1][0]}"
        tz_pat = re.compile(
            r"(?P<rvar>var_\d+)\s*=\s*wp::add\(\s*(?P<base>" + id_tz + r")\s*,\s*" + re.escape(y_var) + r"\s*\);"
            + ws_tz
            + r"_lds_start_while_(?P<wid>\d+):;"
            + ws_tz
            + r"var_\d+\s*=\s*&\((?:" + re.escape(l0_name) + r"|" + re.escape(l1_name) + r")\.shape\);"
            + ws_tz
            + r"var_\d+\s*=\s*wp::load\(var_\d+\);"
            + ws_tz
            + r"(?P<lim>var_\d+)\s*=\s*wp::extract\(var_\d+,\s*var_\d+\);"
            + ws_tz
            + r"(?P<cond>var_\d+)\s*=\s*\((?P=rvar)\s*<\s*(?P=lim)\);"
            + ws_tz
            + r"if\s*\(\((?P=cond)\)\s*==\s*false\)\s*goto\s+_lds_end_while_(?P=wid);"
            + ws_tz
            + r"(?P<z0>var_\d+)\s*=\s*wp::vec_t<[^>]+>\(\s*\);"
            + ws_tz
            + r"wp::array_store\(\s*(?P<a0>" + re.escape(l0_name) + r"|" + re.escape(l1_name) + r")\s*,\s*" + re.escape(x_var) + r"\s*,\s*(?P=rvar)\s*,\s*(?P=z0)\s*\);"
            + ws_tz
            + r"(?P<z1>var_\d+)\s*=\s*wp::vec_t<[^>]+>\(\s*\);"
            + ws_tz
            + r"wp::array_store\(\s*(?P<a1>" + re.escape(l0_name) + r"|" + re.escape(l1_name) + r")\s*,\s*" + re.escape(x_var) + r"\s*,\s*(?P=rvar)\s*,\s*(?P=z1)\s*\);"
            + ws_tz
            + r"(?P<rn>var_\d+)\s*=\s*wp::add\(\s*(?P=rvar)\s*,\s*(?P<st>" + id_tz + r")\s*\);"
            + ws_tz
            + r"wp::assign\(\s*(?P=rvar)\s*,\s*(?P=rn)\s*\);"
            + ws_tz
            + r"goto\s+_lds_start_while_(?P=wid);"
            + ws_tz
            + r"_lds_end_while_(?P=wid):;"
        )
        m_tz = tz_pat.search(dirty_exec)
        if m_tz is not None and m_tz.group("a0") != m_tz.group("a1"):
            tail_zero_match = m_tz

    if use_dirty_mask and tail_zero_match is not None:
        # In the Tail-Zero-Split path, we stage ONLY the active prefix [0 .. _tn) in 16 KB LDS
        # (4 WGs/CU = 2x occupancy vs 31 KB!) and zero-fill [_tn .. shape[1]) directly to global
        # memory with coalesced 128-bit nontemporal stores — eliminating ALL ds_or_b32 atomics,
        # the _lds_dirty array, and all per-quad dirty-mask branches!
        m_tz_clean = tz_pat.search(lds_exec)
        if m_tz_clean is not None and m_tz_clean.group("a0") != m_tz_clean.group("a1"):
            tz_base = m_tz_clean.group("base")
            tz_prefix = lds_exec[: m_tz_clean.start()]
            tz_suffix = lds_exec[m_tz_clean.end() :]
            sunk_pre_calls: list[str] = []
            for ckey in callee_by_key:
                pre_if_pat = re.compile(
                    rf"if\s*\(\s*var_\d+\s*\)\s*\{{[^{{}}]*\b{re.escape(ckey)}_\d+\s*\([^{{}}]*(?:{re.escape(l0_name)}|{re.escape(l1_name)})[^{{}}]*\)\s*;[^{{}}]*\}}"
                )
                for pm in list(pre_if_pat.finditer(tz_prefix)):
                    sunk_pre_calls.append(pm.group(0))
                tz_prefix = pre_if_pat.sub("", tz_prefix)
            sunk_after = ("\n            " + "\n            ".join(sunk_pre_calls) + "\n") if sunk_pre_calls else ""
            tz_repl = (
                f"if (_lds_tid == 0u) {{ "
                f"const unsigned int _tz_n = ({tz_base} < 0) ? 0u : static_cast<unsigned int>({tz_base}); "
                f"_lds_tail_n[_lds_sub] = (_tz_n > _lds_n_full) ? _lds_n_full : _tz_n; "
                f"}} "
                f"if ({tz_base} > static_cast<wp::int32>(_lds_max_elems)) goto _lds_row_done;"
            )
            tz_clean_exec = tz_prefix + tz_repl + sunk_after + tz_suffix
            code_only = "\n".join(line.split("//", 1)[0] for line in tz_clean_exec.splitlines())
            for lname in staged_lds_names:
                if re.search(rf"wp::(?:store|array_store)\([^;]*\b{re.escape(lname)}\b", code_only):
                    tail_zero_match = None
                    break
            if tail_zero_match is not None:
                lds_exec = tz_clean_exec
        else:
            tail_zero_match = None

    if use_dirty_mask and tail_zero_match is None:
        # Wrap all direct `wp::array_store(_lds_<pname>, r, c, val);` with dirty-bit marking.
        for pname, elem_bytes, _ in staged_args:
            lname = f"_lds_{pname}"
            nwords = elem_bytes // 4
            astore_pat = re.compile(
                rf"wp::array_store\(\s*{re.escape(lname)}\s*,\s*(?P<r>[^,]+)\s*,\s*(?P<c>[^,]+)\s*,\s*(?P<v>[^)]+)\s*\)\s*;"
            )

            def _repl_direct_store(m: re.Match, _lname: str = lname, _nwords: int = nwords) -> str:
                r = m.group("r").strip()
                c = m.group("c").strip()
                v = m.group("v").strip()
                if _nwords <= 32:
                    mask_lit = "0xffffffffu" if _nwords == 32 else f"{(1 << _nwords) - 1}u"
                    mark_code = (
                        f"const unsigned int _lds_b0 = _lds_w0 & 31u; "
                        f"const unsigned int _lds_d0 = _lds_w0 >> 5; "
                        f"atomicOr(&_lds_dirty_row[_lds_d0], {mask_lit} << _lds_b0); "
                        f"if (_lds_b0 + {_nwords}u > 32u) atomicOr(&_lds_dirty_row[_lds_d0 + 1u], {mask_lit} >> (32u - _lds_b0));"
                    )
                else:
                    mark_code = (
                        f"for (unsigned int _lds_wi = 0u; _lds_wi < {_nwords}u; ++_lds_wi) {{ "
                        f"const unsigned int _lds_w = _lds_w0 + _lds_wi; "
                        f"atomicOr(&_lds_dirty_row[_lds_w >> 5], 1u << (_lds_w & 31u)); }}"
                    )
                return (
                    f"{{ wp::array_store({_lname}, {r}, {c}, {v}); "
                    f"if (static_cast<unsigned int>({c}) < static_cast<unsigned int>({_lname}.shape[1])) {{ "
                    f"const unsigned int _lds_w0 = static_cast<unsigned int>("
                    f"reinterpret_cast<const unsigned char*>({_lname}.data) + static_cast<size_t>({c}) * static_cast<size_t>({_lname}.strides[1]) - _lds_base) >> 2; "
                    f"{mark_code} }} }}"
                )

            dirty_exec = astore_pat.sub(_repl_direct_store, dirty_exec)

        # Verify no untracked wp::store/component_ref writes on staged_lds_names remain
        code_only = "\n".join(line.split("//", 1)[0] for line in dirty_exec.splitlines())
        for lname in staged_lds_names:
            if re.search(rf"wp::store\([^;]*\b{re.escape(lname)}\b", code_only):
                use_dirty_mask = False
                break

    if use_dirty_mask and tail_zero_match is None:
        lds_exec = dirty_exec

    lds_exec = _fast_int32_mod1(decl_part + lds_exec)[len(decl_part) :]

    # Standard fallback body (with 32-bit tid2d + fast mod1)
    fb_exec = rewrite_tid2d_u32(decl_part + exec_part)[len(decl_part) :]

    # Fast-path: Tail-Zero-Split 16 KB LDS Staging (4 WGs/CU = 2x occupancy on gfx1201!)
    if use_dirty_mask and tail_zero_match is not None:
        (p0, eb0, ct0), (p1, eb1, ct1) = staged_args
        sum_eb = eb0 + eb1

        glb_row_exec = re.sub(
            r"\bbuiltin_tid2d\(\s*" + re.escape(x_var) + r"\s*,\s*" + re.escape(y_var) + r"\s*\)\s*;",
            f"{x_var} = static_cast<wp::int32>(_lds_row); {y_var} = static_cast<wp::int32>(_lds_col);",
            exec_part,
        )
        glb_row_exec = re.sub(r"\breturn\s*;", "goto _lds_glb_done;", glb_row_exec)
        glb_row_exec = re.sub(r"\b((?:start|end)_(?:while|for)_\d+)\b", r"_lds_glb_\1", glb_row_exec)
        glb_row_exec = _fast_int32_mod1(decl_part + glb_row_exec)[len(decl_part) :]

        guard_checks_tz = [
            "(_lds_s1 <= blockDim.x)",
            f"({p0}.strides[1] == {eb0})",
            f"({p0}.strides[0] >= 0)",
            f"({p0}.shape[0] == static_cast<int>(_lds_s0))",
            f"({p0}.shape[1] > 0)",
            f"({p1}.strides[1] == {eb1})",
            f"({p1}.strides[0] >= 0)",
            f"({p1}.shape[0] == static_cast<int>(_lds_s0))",
            f"({p1}.shape[1] == {p0}.shape[1])",
            "(_lds_tot_bytes <= 30720u)",
        ]
        guard_expr_tz = " && ".join(guard_checks_tz)

        def _emit_tz_flush_fused(pname: str, eb: int, off_expr: str) -> str:
            if (eb & 7) == 0:
                return (
                    f"            {{\n"
                    f"                unsigned char* __restrict__ _dst = reinterpret_cast<unsigned char*>({pname}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({pname}.strides[0]);\n"
                    f"                const unsigned char* __restrict__ _src = _lds_base + ({off_expr});\n"
                    f"                const unsigned int _act_b = _tn * {eb}u;\n"
                    f"                const unsigned int _full_b = _lds_n_full * {eb}u;\n"
                    f"                if ((reinterpret_cast<size_t>(_dst) & 7u) == 0u) {{\n"
                    f"                    typedef unsigned int _u32x2 __attribute__((ext_vector_type(2)));\n"
                    f"                    const unsigned int _nd_act = _act_b >> 3;\n"
                    f"                    const unsigned int _nd_full = _full_b >> 3;\n"
                    f"                    _u32x2* __restrict__ _dd = reinterpret_cast<_u32x2*>(_dst);\n"
                    f"                    const _u32x2* __restrict__ _sd = reinterpret_cast<const _u32x2*>(_src);\n"
                    f"                    const _u32x2 _z2 = {{0u, 0u}};\n"
                    f"                    for (unsigned int _fi = _lds_tid; _fi < _nd_full; _fi += _lds_sub_dim) {{\n"
                    f"                        __builtin_nontemporal_store((_fi < _nd_act) ? _sd[_fi] : _z2, _dd + _fi);\n"
                    f"                    }}\n"
                    f"                }} else {{\n"
                    f"                    const unsigned int _nw_act = _act_b >> 2;\n"
                    f"                    const unsigned int _nw_full = _full_b >> 2;\n"
                    f"                    unsigned int* __restrict__ _dw = reinterpret_cast<unsigned int*>(_dst);\n"
                    f"                    const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_src);\n"
                    f"                    for (unsigned int _fi = _lds_tid; _fi < _nw_full; _fi += _lds_sub_dim) {{\n"
                    f"                        __builtin_nontemporal_store((_fi < _nw_act) ? _sw[_fi] : 0u, _dw + _fi);\n"
                    f"                    }}\n"
                    f"                }}\n"
                    f"            }}"
                )
            return (
                f"            {{\n"
                f"                unsigned char* __restrict__ _dst = reinterpret_cast<unsigned char*>({pname}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({pname}.strides[0]);\n"
                f"                const unsigned char* __restrict__ _src = _lds_base + ({off_expr});\n"
                f"                const unsigned int _act_b = _tn * {eb}u;\n"
                f"                const unsigned int _full_b = _lds_n_full * {eb}u;\n"
                f"                if (((reinterpret_cast<size_t>(_dst) | static_cast<size_t>(_full_b)) & 15u) == 0u) {{\n"
                f"                    typedef unsigned int _u32x4 __attribute__((ext_vector_type(4)));\n"
                f"                    const unsigned int _nq_act = _act_b >> 4;\n"
                f"                    const unsigned int _nq_full = _full_b >> 4;\n"
                f"                    const unsigned int _rem_w = (_act_b & 15u) >> 2;\n"
                f"                    _u32x4* __restrict__ _dq = reinterpret_cast<_u32x4*>(_dst);\n"
                f"                    const _u32x4* __restrict__ _sq = reinterpret_cast<const _u32x4*>(_src);\n"
                f"                    const _u32x4 _z4 = {{0u, 0u, 0u, 0u}};\n"
                f"                    for (unsigned int _fi = _lds_tid; _fi < _nq_full; _fi += _lds_sub_dim) {{\n"
                f"                        _u32x4 _v;\n"
                f"                        if (_fi < _nq_act) {{\n"
                f"                            _v = _sq[_fi];\n"
                f"                        }} else if (_fi == _nq_act && _rem_w != 0u) {{\n"
                f"                            const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_src) + (_nq_act << 2);\n"
                f"                            _v = {{(_rem_w > 0u) ? _sw[0] : 0u, (_rem_w > 1u) ? _sw[1] : 0u, (_rem_w > 2u) ? _sw[2] : 0u, 0u}};\n"
                f"                        }} else {{\n"
                f"                            _v = _z4;\n"
                f"                        }}\n"
                f"                        __builtin_nontemporal_store(_v, _dq + _fi);\n"
                f"                    }}\n"
                f"                }} else {{\n"
                f"                    const unsigned int _nw_act = _act_b >> 2;\n"
                f"                    const unsigned int _nw_full = _full_b >> 2;\n"
                f"                    unsigned int* __restrict__ _dw = reinterpret_cast<unsigned int*>(_dst);\n"
                f"                    const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_src);\n"
                f"                    for (unsigned int _fi = _lds_tid; _fi < _nw_full; _fi += _lds_sub_dim) {{\n"
                f"                        __builtin_nontemporal_store((_fi < _nw_act) ? _sw[_fi] : 0u, _dw + _fi);\n"
                f"                    }}\n"
                f"                }}\n"
                f"            }}"
            )

        bvar_decls_tz = (
            f"    const unsigned int _lds_b0 = static_cast<unsigned int>({p0}.shape[1]) * {eb0}u;\n"
            f"    const unsigned int _lds_b1 = static_cast<unsigned int>({p1}.shape[1]) * {eb1}u;\n"
        )
        # 16352 B data + 8 B tail_n = 16360 B <= 16384 B -> 4 WGs/CU (2x occupancy vs 31 KB!)
        max_e2 = 8176 // sum_eb
        while ((max_e2 * eb0 + 15) & ~15) + ((max_e2 * eb1 + 15) & ~15) > 8176:
            max_e2 -= 1
        off1_2 = (max_e2 * eb0 + 15) & ~15
        max_e1 = 16352 // sum_eb
        while ((max_e1 * eb0 + 15) & ~15) + ((max_e1 * eb1 + 15) & ~15) > 16352:
            max_e1 -= 1
        off1_1 = (max_e1 * eb0 + 15) & ~15

        # Try rewriting all helper calls in lds_exec to `<cname>_lds_raw` using direct
        # 32-bit address_space(3) LDS pointers (eliminates array_t structs + 64-bit stride math).
        raw_callees: dict[str, tuple[tuple[int, ...], int, tuple[str, ...]]] = {}
        for cobj in callee_by_key.values():
            c_adj = getattr(cobj, "adj", None)
            rspec = getattr(c_adj, "hip_lds_raw_spec", None) if c_adj is not None else None
            if rspec is not None:
                raw_callees[rspec[0]] = (rspec[1], rspec[2], rspec[3])
        tz_lds_exec = lds_exec
        use_lds_raw = bool(raw_callees)
        if use_lds_raw:
            staged_ptr_map = {
                f"_lds_{p0}": ("_lds_base", None),
                f"_lds_{p1}": ("(_lds_base + _lds_off1)", None),
            }
            for ckey in callee_by_key:
                call_pat = re.compile(rf"\b({re.escape(ckey)}_\d+)\s*\(([^;]*)\)\s*;")

                def _repl_raw_call(m: re.Match) -> str:
                    nonlocal use_lds_raw
                    cname = m.group(1)
                    cargs = [a.strip() for a in m.group(2).split(",")]
                    touched = [i for i, tok in enumerate(cargs) if tok in staged_ptr_map]
                    if not touched:
                        return m.group(0)
                    spec = raw_callees.get(cname)
                    if spec is None:
                        use_lds_raw = False
                        return m.group(0)
                    arr_pos_tuple, row_pos, ect_tuple = spec
                    if set(touched) != set(arr_pos_tuple) or row_pos >= len(cargs) or cargs[row_pos] != x_var:
                        use_lds_raw = False
                        return m.group(0)
                    new_args = list(cargs)
                    for pos, ect in zip(arr_pos_tuple, ect_tuple):
                        ptr_expr = staged_ptr_map[cargs[pos]][0]
                        new_args[pos] = f"({ect} __attribute__((address_space(3)))*)({ptr_expr})"
                    return f"{cname}_lds_raw({', '.join(new_args)});"

                tz_lds_exec = call_pat.sub(_repl_raw_call, tz_lds_exec)
            # Verify no remaining references to _lds_<p0> or _lds_<p1>
            tz_code = "\n".join(line.split("//", 1)[0] for line in tz_lds_exec.splitlines())
            if use_lds_raw and (re.search(rf"\b_lds_{re.escape(p0)}\b", tz_code) or re.search(rf"\b_lds_{re.escape(p1)}\b", tz_code)):
                use_lds_raw = False

        if use_lds_raw:
            tz_desc_setup = ""
            tz_exec_final = tz_lds_exec
        else:
            tz_desc_setup = (
                f"                {ct0} _lds_{p0} = {p0};\n"
                f"                _lds_{p0}.data = reinterpret_cast<decltype({p0}.data)>(_lds_base);\n"
                f"                _lds_{p0}.strides[0] = 0;\n"
                f"                {ct1} _lds_{p1} = {p1};\n"
                f"                _lds_{p1}.data = reinterpret_cast<decltype({p1}.data)>(_lds_base + _lds_off1);\n"
                f"                _lds_{p1}.strides[0] = 0;\n"
            )
            tz_exec_final = lds_exec

        tz_exec_final, uro_tz_decls = _hoist_uniform_2d_ro_loads(adj, tz_exec_final, x_var, {p0, p1}, guard_checks_tz)
        guard_expr_tz = " && ".join(guard_checks_tz)

        combined = (
            f"{decl_part}\n"
            f"    const unsigned int _lds_s0 = static_cast<unsigned int>(dim.shape[0]);\n"
            f"    const unsigned int _lds_s1 = static_cast<unsigned int>(dim.shape[1]);\n"
            f"{bvar_decls_tz}"
            f"    const unsigned int _lds_tot_bytes = ((_lds_b0 + 15u) & ~15u) + ((_lds_b1 + 15u) & ~15u);\n"
            f"    if (__builtin_expect(({guard_expr_tz}), 1)) {{\n"
            f"        __shared__ alignas(16) unsigned char _lds_mem[16352];\n"
            f"        __shared__ unsigned int _lds_tail_n[2];\n"
            f"        const unsigned int _lds_n_full = static_cast<unsigned int>({p0}.shape[1]);\n"
            f"        const unsigned int _lds_rows_per_blk = (_lds_s1 <= 128u && _lds_tot_bytes <= 15360u && blockDim.x == 256u) ? 2u : 1u;\n"
            f"        const unsigned int _lds_sub_dim = (_lds_rows_per_blk == 2u) ? 128u : blockDim.x;\n"
            f"        const unsigned int _lds_sub = (_lds_rows_per_blk == 2u) ? (threadIdx.x >> 7) : 0u;\n"
            f"        const unsigned int _lds_tid = (_lds_rows_per_blk == 2u) ? (threadIdx.x & 127u) : threadIdx.x;\n"
            f"        unsigned char* _lds_base = _lds_mem + ((_lds_rows_per_blk == 2u) ? (_lds_sub * 8176u) : 0u);\n"
            f"        const unsigned int _lds_max_elems = (_lds_rows_per_blk == 2u) ? {max_e2}u : {max_e1}u;\n"
            f"        const unsigned int _lds_off1 = (_lds_rows_per_blk == 2u) ? {off1_2}u : {off1_1}u;\n"
            f"        for (unsigned int _lds_base_row = blockIdx.x * _lds_rows_per_blk; _lds_base_row < _lds_s0; _lds_base_row += gridDim.x * _lds_rows_per_blk) {{\n"
            f"            const unsigned int _lds_row = _lds_base_row + _lds_sub;\n"
            f"            const bool _lds_row_valid = (_lds_row < _lds_s0);\n"
            f"            if (_lds_tid == 0u) _lds_tail_n[_lds_sub] = _lds_n_full;\n"
            f"            if (_lds_row_valid && _lds_tid < _lds_s1) {{\n"
            f"                const unsigned int _lds_col = _lds_tid;\n"
            + uro_tz_decls
            + tz_desc_setup
            + tz_exec_final
            + "\n            _lds_row_done:;\n"
            + f"            }}\n"
            f"            __syncthreads();\n"
            f"            if (_lds_row_valid) {{\n"
            f"                const unsigned int _tn = _lds_tail_n[_lds_sub];\n"
            f"                if (_tn <= _lds_max_elems) {{\n"
            + _emit_tz_flush_fused(p0, eb0, "0u")
            + "\n"
            + _emit_tz_flush_fused(p1, eb1, "_lds_off1")
            + f"\n                }} else if (_lds_tid < _lds_s1) {{\n"
            f"                    const unsigned int _lds_col = _lds_tid;\n"
            + glb_row_exec
            + f"\n                _lds_glb_done:;\n"
            f"                }}\n"
            f"            }}\n"
            f"            if (_lds_base_row + gridDim.x * _lds_rows_per_blk < _lds_s0) __syncthreads();\n"
            f"        }}\n"
            f"    }} else {{\n"
            f"        if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;\n"
            + fb_exec
            + f"\n    }}\n"
        )
        arg_emit_to_idx = {a.emit(): i for i, a in enumerate(adj.args)}
        target_specs = [
            [arg_emit_to_idx[pname], elem_bytes]
            for pname, elem_bytes, _ in staged_args
            if pname in arg_emit_to_idx
        ]
        if len(target_specs) == len(staged_args):
            adj.hip_row_lds_grid_meta = {
                "mode": "staging",
                "target_specs": target_specs,
                "max_bytes": 30720,
                "row2_bytes": 15360,
            }
        return combined, True

    # Build runtime guard, LDS descriptor setup, preload (only if not dirty-tracked), and coalesced flush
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
        if not use_dirty_mask:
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
        else:
            flush_lines.append(
                f"        {{\n"
                f"            unsigned char* __restrict__ _dst = reinterpret_cast<unsigned char*>({pname}.data) + static_cast<size_t>(_lds_row) * static_cast<size_t>({pname}.strides[0]);\n"
                f"            const unsigned char* __restrict__ _src = _lds_base + ({offset_expr});\n"
                f"            const unsigned int _woff = ({offset_expr}) >> 2;\n"
                f"            if (((reinterpret_cast<size_t>(_dst) | static_cast<size_t>({bvar})) & 15u) == 0u) {{\n"
                f"                typedef unsigned int _u32x4 __attribute__((ext_vector_type(4)));\n"
                f"                const unsigned int _nq = {bvar} >> 4;\n"
                f"                _u32x4* __restrict__ _dq = reinterpret_cast<_u32x4*>(_dst);\n"
                f"                const _u32x4* __restrict__ _sq = reinterpret_cast<const _u32x4*>(_src);\n"
                f"                unsigned int* __restrict__ _dw = reinterpret_cast<unsigned int*>(_dst);\n"
                f"                const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_src);\n"
                f"                for (unsigned int _fi = _lds_tid; _fi < _nq; _fi += _lds_sub_dim) {{\n"
                f"                    const unsigned int _w = _woff + (_fi << 2);\n"
                f"                    const unsigned int _m4 = (_lds_dirty_row[_w >> 5] >> (_w & 31u)) & 0xfu;\n"
                f"                    if (_m4 == 0xfu) {{\n"
                f"                        __builtin_nontemporal_store(_sq[_fi], _dq + _fi);\n"
                f"                    }} else if (_m4 != 0u) {{\n"
                f"                        if (_m4 & 1u) _dw[(_fi << 2) + 0u] = _sw[(_fi << 2) + 0u];\n"
                f"                        if (_m4 & 2u) _dw[(_fi << 2) + 1u] = _sw[(_fi << 2) + 1u];\n"
                f"                        if (_m4 & 4u) _dw[(_fi << 2) + 2u] = _sw[(_fi << 2) + 2u];\n"
                f"                        if (_m4 & 8u) _dw[(_fi << 2) + 3u] = _sw[(_fi << 2) + 3u];\n"
                f"                    }}\n"
                f"                }}\n"
                f"            }} else {{\n"
                f"                const unsigned int _nw = {bvar} >> 2;\n"
                f"                unsigned int* __restrict__ _dw = reinterpret_cast<unsigned int*>(_dst);\n"
                f"                const unsigned int* __restrict__ _sw = reinterpret_cast<const unsigned int*>(_src);\n"
                f"                for (unsigned int _fi = _lds_tid; _fi < _nw; _fi += _lds_sub_dim) {{\n"
                f"                    const unsigned int _w = _woff + _fi;\n"
                f"                    if (_lds_dirty_row[_w >> 5] & (1u << (_w & 31u))) _dw[_fi] = _sw[_fi];\n"
                f"                }}\n"
                f"            }}\n"
                f"        }}"
            )
        offset_expr = f"({offset_expr}) + (({bvar} + 15u) & ~15u)"

    bvar_decls = "\n".join(
        f"    const unsigned int _lds_b{i} = static_cast<unsigned int>({pname}.shape[1]) * {elem_bytes}u;"
        for i, (pname, elem_bytes, _) in enumerate(staged_args)
    )
    total_bytes_expr = offset_expr
    # Keep 30720 + 960 = 31680 B <= 32768 B so 2 workgroups/WGP fit in gfx1201 64 KB LDS.
    # Supports 2 rows/block when total <= 15360 B and s1 <= 128, or 1 row/block up to 30720 B.
    guard_expr = " && ".join(guard_checks) + f" && (_lds_tot_bytes <= 30720u)"

    if use_dirty_mask:
        dirty_decl = (
            f"        __shared__ unsigned int _lds_dirty[240];\n"
            f"        const unsigned int _lds_dirty_len = (_lds_rows_per_blk == 2u) ? 120u : 240u;\n"
            f"        unsigned int* __restrict__ _lds_dirty_row = _lds_dirty + ((_lds_rows_per_blk == 2u) ? (_lds_sub * 120u) : 0u);\n"
        )
        init_block = (
            f"            for (unsigned int _di = _lds_tid; _di < _lds_dirty_len; _di += _lds_sub_dim) _lds_dirty_row[_di] = 0u;\n"
        )
    else:
        dirty_decl = ""
        init_block = (
            f"            if (_lds_row_valid) {{\n"
            + "\n".join(preload_lines)
            + "\n            }\n"
        )

    combined = (
        f"{decl_part}\n"
        f"    const unsigned int _lds_s0 = static_cast<unsigned int>(dim.shape[0]);\n"
        f"    const unsigned int _lds_s1 = static_cast<unsigned int>(dim.shape[1]);\n"
        f"{bvar_decls}\n"
        f"    const unsigned int _lds_tot_bytes = {total_bytes_expr};\n"
        f"    if ({guard_expr}) {{\n"
        f"        __shared__ alignas(16) unsigned char _lds_mem[30720];\n"
        f"        const unsigned int _lds_rows_per_blk = (_lds_s1 <= 128u && _lds_tot_bytes <= 15360u && blockDim.x == 256u) ? 2u : 1u;\n"
        f"        const unsigned int _lds_sub_dim = (_lds_rows_per_blk == 2u) ? 128u : blockDim.x;\n"
        f"        const unsigned int _lds_sub = (_lds_rows_per_blk == 2u) ? (threadIdx.x >> 7) : 0u;\n"
        f"        const unsigned int _lds_tid = (_lds_rows_per_blk == 2u) ? (threadIdx.x & 127u) : threadIdx.x;\n"
        f"        unsigned char* _lds_base = _lds_mem + ((_lds_rows_per_blk == 2u) ? (_lds_sub * 15360u) : 0u);\n"
        f"{dirty_decl}"
        f"        for (unsigned int _lds_base_row = blockIdx.x * _lds_rows_per_blk; _lds_base_row < _lds_s0; _lds_base_row += gridDim.x * _lds_rows_per_blk) {{\n"
        f"            const unsigned int _lds_row = _lds_base_row + _lds_sub;\n"
        f"            const bool _lds_row_valid = (_lds_row < _lds_s0);\n"
        f"{init_block}"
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
        f"            if (_lds_base_row + gridDim.x * _lds_rows_per_blk < _lds_s0) __syncthreads();\n"
        f"        }}\n"
        f"    }} else {{\n"
        f"        if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;\n"
        + fb_exec
        + f"\n    }}\n"
    )
    arg_emit_to_idx = {a.emit(): i for i, a in enumerate(adj.args)}
    target_specs = [
        [arg_emit_to_idx[pname], elem_bytes]
        for pname, elem_bytes, _ in staged_args
        if pname in arg_emit_to_idx
    ]
    if len(target_specs) == len(staged_args):
        adj.hip_row_lds_grid_meta = {
            "mode": "staging",
            "target_specs": target_specs,
            "max_bytes": 30720,
            "row2_bytes": 15360,
        }
    return combined, True


def _fast_int32_mod1(forward_body: str) -> str:
    """Fast-path `wp::mod(a, b)` when `a` and `b` are `wp::int32` and `b == 1`.

    On gfx1201, non-constant `int32` modulo compiles to ~35 instructions, whereas
    broadcasted model arrays (`arr[worldid % arr.shape[0], ...]`) have wave-uniform
    `arr.shape[0] == 1` at runtime, which collapses to a 2-cycle scalar branch.
    """
    if "wp::mod(" not in forward_body:
        return forward_body
    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return forward_body
    decl_part = forward_body[: fwd_pos + len(fwd_marker)]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]
    i32_vars = set(re.findall(r"\b(?:const\s+)?wp::int32\s+(var_[a-zA-Z0-9_]+)\b", decl_part))
    if not i32_vars:
        return forward_body

    def _repl_mod(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if a in i32_vars and b in i32_vars:
            return f"(({b} == 1) ? 0 : wp::mod({a}, {b}))"
        return m.group(0)

    new_exec = re.sub(
        r"\bwp::mod\(\s*(var_[a-zA-Z0-9_]+)\s*,\s*(var_[a-zA-Z0-9_]+)\s*\)",
        _repl_mod,
        exec_part,
    )

    def _repl_floordiv(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if a in i32_vars and b in i32_vars:
            return f"(({b} > 0 && {a} == {b} * 3) ? 3 : (({b} > 0 && {a} == {b}) ? 1 : wp::floordiv({a}, {b})))"
        return m.group(0)

    new_exec = re.sub(
        r"\bwp::floordiv\(\s*(var_[a-zA-Z0-9_]+)\s*,\s*(var_[a-zA-Z0-9_]+)\s*\)",
        _repl_floordiv,
        new_exec,
    )
    return decl_part + new_exec


def rewrite_tid2d_u32(forward_body: str) -> str:
    """Rewrite builtin_tid2d(x, y); to 32-bit unsigned division using _idx_u32."""
    out = re.sub(
        r"\bbuiltin_tid2d\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*;",
        (
            r"do { const unsigned int _s1 = static_cast<unsigned int>(dim.shape[1]); "
            r"const unsigned int _q = _idx_u32 / _s1; "
            r"\1 = static_cast<wp::int32>(_q); "
            r"\2 = static_cast<wp::int32>(_idx_u32 - _q * _s1); } while (0);"
        ),
        forward_body,
    )
    return _fast_int32_mod1(out)


def rewrite_tid3d_u32(forward_body: str) -> str:
    """Rewrite builtin_tid3d(x, y, z); to two 32-bit unsigned divisions using _idx_u32."""
    out = re.sub(
        r"\bbuiltin_tid3d\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*;",
        (
            r"do { const unsigned int _s2 = static_cast<unsigned int>(dim.shape[2]); "
            r"const unsigned int _s1 = static_cast<unsigned int>(dim.shape[1]); "
            r"const unsigned int _q = _idx_u32 / _s2; "
            r"const unsigned int _i = _q / _s1; "
            r"\1 = static_cast<wp::int32>(_i); "
            r"\2 = static_cast<wp::int32>(_q - _i * _s1); "
            r"\3 = static_cast<wp::int32>(_idx_u32 - _q * _s2); } while (0);"
        ),
        forward_body,
    )
    return _fast_int32_mod1(out)


def rewrite_csr_spmv_wave(adj, forward_body: str) -> tuple[str, bool]:
    """Structurally match and rewrite 2D CSR dot-product (SpMV) loops into wave32-cooperative
    coalesced loads + butterfly reduction.

    Matches loops of the form (either `while (wp::iter_cmp(...))` or `start_for_N:`):
        for i in range(rownnz):
            s = rowadr + i
            col = colind[[w,] s]
            acc += val[w, s] * vec[w, col]
    as well as the zero-skipping variant:
        for i in range(rownnz):
            s = rowadr + i
            v = val[w, s]
            if v != 0.0:
                col = colind[[w,] s]
                acc += v * vec[w, col]
    """
    if adj.kernel_dim != 2 or adj.deterministic.enabled:
        return forward_body, False

    arg_info: dict[str, tuple[int, object]] = {}
    for arg in adj.args:
        if matches_array_class(arg.type, array):
            arg_info[arg.emit()] = (arg.type.ndim, arg.type.dtype)

    zero_f32_consts = set(
        re.findall(r"\bconst\s+wp::float32\s+(var_\d+)\s*=\s*0(?:\.0)?f?\s*;", forward_body)
    )

    ws = r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"
    ident = r"var_[a-zA-Z0-9_]+"

    def _emit_wave_spmv(
        orig: str,
        w: str,
        nnz: str,
        rowadr: str,
        acc: str,
        col_arr: str,
        col_is_2d: bool,
        val_arr: str,
        vec_arr: str,
        skip_zero: bool,
    ) -> str:
        if col_is_2d:
            col_stride_chk = (
                f"{col_arr}.strides[1] == 4 && {col_arr}.strides[0] >= 0 && (({col_arr}.strides[0] & 3) == 0)"
            )
            col_s0_decl = f"    const size_t _ci_s0 = static_cast<size_t>({col_arr}.strides[0]) >> 2;\n"
            col_row_expr = f"{col_arr}.data + static_cast<size_t>(_ww) * _ci_s0 + _wr"
            col_uni_decl = f"        const wp::int32* __restrict__ _ci_base = {col_arr}.data + static_cast<size_t>(_w0) * _ci_s0;\n"
            col_uni_row0 = "_ci_base + _wr0"
            col_uni_row1 = "_ci_base + _wr1"
        else:
            col_stride_chk = f"{col_arr}.strides[0] == 4"
            col_s0_decl = ""
            col_row_expr = f"{col_arr}.data + _wr"
            col_uni_decl = f"        const wp::int32* __restrict__ _ci_base = {col_arr}.data;\n"
            col_uni_row0 = "_ci_base + _wr0"
            col_uni_row1 = "_ci_base + _wr1"

        if skip_zero:
            inner_wave = "            if (_mv != 0.0f) _wacc += _mv * _ve_row[_ci_row[_wk]];\n"
            inner_uni0 = "                if (_mv != 0.0f) _wacc0 += _mv * _ve_row[_ci_row0[_wk]];\n"
            inner_uni1 = "                if (_mv != 0.0f) _wacc1 += _mv * _ve_row[_ci_row1[_wk]];\n"
        else:
            inner_wave = "            _wacc += _mv * _ve_row[_ci_row[_wk]];\n"
            inner_uni0 = "                _wacc0 += _mv * _ve_row[_ci_row0[_wk]];\n"
            inner_uni1 = "                _wacc1 += _mv * _ve_row[_ci_row1[_wk]];\n"

        return (
            f"if (static_cast<unsigned int>(__activemask()) == 0xffffffffu"
            f" && {col_stride_chk}"
            f" && {val_arr}.strides[1] == 4 && {val_arr}.strides[0] >= 0 && (({val_arr}.strides[0] & 3) == 0)"
            f" && {vec_arr}.strides[1] == 4 && {vec_arr}.strides[0] >= 0 && (({vec_arr}.strides[0] & 3) == 0)"
            f" && __any({nnz} >= 4)) {{\n"
            f"    const int _wl = __lane_id();\n"
            f"    const int _sl = _wl & 7;\n"
            f"    const int _sg = _wl & ~7;\n"
            f"    const size_t _vi_s0 = static_cast<size_t>({val_arr}.strides[0]) >> 2;\n"
            f"    const size_t _ve_s0 = static_cast<size_t>({vec_arr}.strides[0]) >> 2;\n"
            f"{col_s0_decl}"
            f"    const int _w0 = __shfl({w}, 0);\n"
            f"    if (__all({w} == _w0)) {{\n"
            f"        const wp::float32* __restrict__ _vi_base = {val_arr}.data + static_cast<size_t>(_w0) * _vi_s0;\n"
            f"        const wp::float32* __restrict__ _ve_row = {vec_arr}.data + static_cast<size_t>(_w0) * _ve_s0;\n"
            f"{col_uni_decl}"
            f"        #pragma unroll 1\n"
            f"        for (int _s = 0; _s < 8; _s += 2) {{\n"
            f"            const int _wn0 = __shfl({nnz}, _sg + _s);\n"
            f"            const int _wr0 = __shfl({rowadr}, _sg + _s);\n"
            f"            const int _wn1 = __shfl({nnz}, _sg + _s + 1);\n"
            f"            const int _wr1 = __shfl({rowadr}, _sg + _s + 1);\n"
            f"            const wp::float32* __restrict__ _vi_row0 = _vi_base + _wr0;\n"
            f"            const wp::int32* __restrict__ _ci_row0 = {col_uni_row0};\n"
            f"            const wp::float32* __restrict__ _vi_row1 = _vi_base + _wr1;\n"
            f"            const wp::int32* __restrict__ _ci_row1 = {col_uni_row1};\n"
            f"            wp::float32 _wacc0 = 0.0f;\n"
            f"            wp::float32 _wacc1 = 0.0f;\n"
            f"            const int _wn_max = (_wn0 > _wn1) ? _wn0 : _wn1;\n"
            f"            for (int _wk = _sl; _wk < _wn_max; _wk += 8) {{\n"
            f"                if (_wk < _wn0) {{\n"
            f"                    const wp::float32 _mv = _vi_row0[_wk];\n"
            f"{inner_uni0}"
            f"                }}\n"
            f"                if (_wk < _wn1) {{\n"
            f"                    const wp::float32 _mv = _vi_row1[_wk];\n"
            f"{inner_uni1}"
            f"                }}\n"
            f"            }}\n"
            f"            _wacc0 += __shfl_xor(_wacc0, 4);\n"
            f"            _wacc1 += __shfl_xor(_wacc1, 4);\n"
            f"            _wacc0 += __shfl_xor(_wacc0, 2);\n"
            f"            _wacc1 += __shfl_xor(_wacc1, 2);\n"
            f"            _wacc0 += __shfl_xor(_wacc0, 1);\n"
            f"            _wacc1 += __shfl_xor(_wacc1, 1);\n"
            f"            if (_sl == _s) {acc} += _wacc0;\n"
            f"            if (_sl == _s + 1) {acc} += _wacc1;\n"
            f"        }}\n"
            f"    }} else {{\n"
            f"        #pragma unroll 1\n"
            f"        for (int _s = 0; _s < 8; ++_s) {{\n"
            f"            const int _src = _sg + _s;\n"
            f"            const int _wn = __shfl({nnz}, _src);\n"
            f"            if (_wn > 0) {{\n"
            f"                const int _ww = __shfl({w}, _src);\n"
            f"                const int _wr = __shfl({rowadr}, _src);\n"
            f"                const wp::float32* __restrict__ _vi_row = {val_arr}.data + static_cast<size_t>(_ww) * _vi_s0 + _wr;\n"
            f"                const wp::float32* __restrict__ _ve_row = {vec_arr}.data + static_cast<size_t>(_ww) * _ve_s0;\n"
            f"                const wp::int32* __restrict__ _ci_row = {col_row_expr};\n"
            f"                wp::float32 _wacc = 0.0f;\n"
            f"                for (int _wk = _sl; _wk < _wn; _wk += 8) {{\n"
            f"                    const wp::float32 _mv = _vi_row[_wk];\n"
            f"{inner_wave}"
            f"                }}\n"
            f"                _wacc += __shfl_xor(_wacc, 4);\n"
            f"                _wacc += __shfl_xor(_wacc, 2);\n"
            f"                _wacc += __shfl_xor(_wacc, 1);\n"
            f"                if (_sl == _s) {{\n"
            f"                    {acc} += _wacc;\n"
            f"                }}\n"
            f"            }}\n"
            f"        }}\n"
            f"    }}\n"
            f"}} else {{\n"
            f"{orig}\n"
            f"}}"
        )

    changed = False

    # Build loop header/footer variants: (while-loop, goto-loop)
    loop_wrappers = [
        (
            r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P<nnz>" + ident + r")\);"
            + ws
            + r"while\s*\(\s*wp::iter_cmp\((?P=rng)\)\s*\)\s*\{"
            + ws
            + r"(?P<k>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);",
            ws + r"\}",
        ),
        (
            r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P<nnz>" + ident + r")\);"
            + ws
            + r"start_for_(?P<lid>\d+):;"
            + ws
            + r"if\s*\(iter_cmp\((?P=rng)\)\s*==\s*0\)\s*goto\s+end_for_(?P=lid);"
            + ws
            + r"(?P<k>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);",
            ws + r"goto\s+start_for_(?P=lid);" + ws + r"end_for_(?P=lid):;",
        ),
    ]

    # Body A: unconditional colind = col_arr[[w,] s]; acc += val_arr[w, s] * vec_arr[w, colind]
    body_uncond = (
        ws
        + r"(?P<s>var_\d+)\s*=\s*wp::add\((?P<rowadr>" + ident + r"),\s*(?P=k)\);"
        + ws
        + r"(?P<ci_ptr>var_\d+)\s*=\s*wp::address\((?P<col_arr>" + ident + r"),\s*(?:(?P<cw>" + ident + r"),\s*)?(?P=s)\);"
        + ws
        + r"(?P<ci_ld>var_\d+)\s*=\s*wp::load\((?P=ci_ptr)(?:,\s*(?P=col_arr),\s*var_\d+)?\);"
        + ws
        + r"(?:(?P<ci_cp>var_\d+)\s*=\s*wp::copy\((?P=ci_ld)\);" + ws + r")?"
        + r"(?P<vi_ptr>var_\d+)\s*=\s*wp::address\((?P<val_arr>" + ident + r"),\s*(?P<w>" + ident + r"),\s*(?P=s)\);"
        + ws
        + r"(?P<ve_ptr>var_\d+)\s*=\s*wp::address\((?P<vec_arr>" + ident + r"),\s*(?P=w),\s*(?:(?P=ci_cp)|(?P=ci_ld))\);"
        + ws
        + r"(?P<vi_ld>var_\d+)\s*=\s*wp::load\((?P=vi_ptr)(?:,\s*(?P=val_arr),\s*var_\d+)?\);"
        + ws
        + r"(?P<ve_ld>var_\d+)\s*=\s*wp::load\((?P=ve_ptr)(?:,\s*(?P=vec_arr),\s*var_\d+)?\);"
        + ws
        + r"(?P<prod>var_\d+)\s*=\s*wp::mul\((?P=vi_ld),\s*(?P=ve_ld)\);"
        + ws
        + r"(?P<acc_new>var_\d+)\s*=\s*wp::add\((?P<acc>" + ident + r"),\s*(?P=prod)\);"
        + ws
        + r"wp::assign\((?P=acc),\s*(?P=acc_new)\);"
    )

    # Body B: zero-skipping v = val_arr[w, s]; if (v != 0.0) { col = col_arr[[w,] s]; acc += v * vec_arr[w, col]; }
    body_skipz = (
        ws
        + r"(?P<s>var_\d+)\s*=\s*wp::add\((?P<rowadr>" + ident + r"),\s*(?P=k)\);"
        + ws
        + r"(?P<vi_ptr>var_\d+)\s*=\s*wp::address\((?P<val_arr>" + ident + r"),\s*(?P<w>" + ident + r"),\s*(?P=s)\);"
        + ws
        + r"(?P<vi_ld>var_\d+)\s*=\s*wp::load\((?P=vi_ptr)(?:,\s*(?P=val_arr),\s*var_\d+)?\);"
        + ws
        + r"(?:(?P<vi_cp>var_\d+)\s*=\s*wp::copy\((?P=vi_ld)\);" + ws + r")?"
        + r"(?P<cond>var_\d+)\s*=\s*\((?:(?P=vi_cp)|(?P=vi_ld))\s*!=\s*(?P<zvar>var_\d+)\);"
        + ws
        + r"if\s*\((?P=cond)\)\s*\{"
        + ws
        + r"(?P<ci_ptr>var_\d+)\s*=\s*wp::address\((?P<col_arr>" + ident + r"),\s*(?:(?P<cw>" + ident + r"),\s*)?(?P=s)\);"
        + ws
        + r"(?P<ci_ld>var_\d+)\s*=\s*wp::load\((?P=ci_ptr)(?:,\s*(?P=col_arr),\s*var_\d+)?\);"
        + ws
        + r"(?:(?P<ci_cp>var_\d+)\s*=\s*wp::copy\((?P=ci_ld)\);" + ws + r")?"
        + r"(?P<ve_ptr>var_\d+)\s*=\s*wp::address\((?P<vec_arr>" + ident + r"),\s*(?P=w),\s*(?:(?P=ci_cp)|(?P=ci_ld))\);"
        + ws
        + r"(?P<ve_ld>var_\d+)\s*=\s*wp::load\((?P=ve_ptr)(?:,\s*(?P=vec_arr),\s*var_\d+)?\);"
        + ws
        + r"(?P<prod>var_\d+)\s*=\s*wp::mul\((?:(?P=vi_cp)|(?P=vi_ld)),\s*(?P=ve_ld)\);"
        + ws
        + r"(?P<acc_new>var_\d+)\s*=\s*wp::add\((?P<acc>" + ident + r"),\s*(?P=prod)\);"
        + ws
        + r"\}"
        + ws
        + r"(?P<acc_sel>var_\d+)\s*=\s*wp::where\((?P=cond),\s*(?P=acc_new),\s*(?P=acc)\);"
        + ws
        + r"wp::assign\((?P=acc),\s*(?P=acc_sel)\);"
    )

    out = forward_body
    for skip_zero, body_pat in ((False, body_uncond), (True, body_skipz)):
        for hdr, ftr in loop_wrappers:
            pat = re.compile(r"(?P<full>" + hdr + body_pat + ftr + r")")

            def _repl(m: re.Match, _skip_zero: bool = skip_zero) -> str:
                nonlocal changed
                if _skip_zero and m.group("zvar") not in zero_f32_consts:
                    return m.group(0)
                col_arr = m.group("col_arr")
                val_arr = m.group("val_arr")
                vec_arr = m.group("vec_arr")
                w = m.group("w")
                cw = m.group("cw")
                if cw is not None and cw != w:
                    return m.group(0)
                col_is_2d = cw is not None
                expected_col = (2, int32) if col_is_2d else (1, int32)
                if arg_info.get(col_arr) != expected_col:
                    return m.group(0)
                if arg_info.get(val_arr) != (2, float32):
                    return m.group(0)
                if arg_info.get(vec_arr) != (2, float32):
                    return m.group(0)
                changed = True
                if not adj.called_user_functions and not hasattr(adj, "hip_csr_spmv_meta"):
                    # Check if this is a pure CSR SpMV kernel (2D or 1D topology):
                    # rownnz = rn_arr[[w,] a]; rowadr = ra_arr[[w,] a]; ...; out[w, a] = acc;
                    full_after = out[m.end() :]
                    full_before = out[: m.start()]
                    # Find single array_store(out_arr, w, a, acc) after loop
                    st_m = re.search(
                        rf"wp::array_store\(\s*(?P<out>var_[a-zA-Z0-9_]+)\s*,\s*{re.escape(w)}\s*,\s*(?P<a>var_[a-zA-Z0-9_]+)\s*,\s*{re.escape(m.group('acc'))}\s*\)\s*;",
                        full_after,
                    )
                    if (
                        st_m is not None
                        and out.count("wp::array_store(") == 1
                        and "wp::store(" not in out
                        and "atomic_" not in out
                    ):
                        out_arr = st_m.group("out")
                        a_var = st_m.group("a")
                        # Find rownnz and rowadr array loads in full_before
                        nnz_v = m.group("nnz")
                        radr_v = m.group("rowadr")
                        addr_args = (re.escape(w) + r"\s*,\s*" + re.escape(a_var)) if col_is_2d else re.escape(a_var)
                        # Match exact assignment to nnz_v and radr_v
                        rn_pat = re.compile(
                            r"(?P<ptr>var_\d+)\s*=\s*wp::address\(\s*(?P<arr>var_[a-zA-Z0-9_]+)\s*,\s*"
                            + addr_args
                            + r"\s*\)\s*;"
                            + ws
                            + r"(?P<ld>var_\d+)\s*=\s*wp::load\(\s*(?P=ptr)(?:,\s*(?P=arr),\s*var_\d+)?\s*\)\s*;"
                            + ws
                            + r"(?:(?P<cp>var_\d+)\s*=\s*wp::copy\(\s*(?P=ld)\s*\)\s*;)?"
                        )
                        rn_arr = ra_arr = None
                        for lm in rn_pat.finditer(full_before):
                            lhs = lm.group("cp") or lm.group("ld")
                            if lhs == nnz_v:
                                rn_arr = lm.group("arr")
                            elif lhs == radr_v:
                                ra_arr = lm.group("arr")
                        emit_to_idx = {a.emit(): idx for idx, a in enumerate(adj.args)}
                        expected_topo = (2, int32) if col_is_2d else (1, int32)
                        if (
                            rn_arr in emit_to_idx
                            and ra_arr in emit_to_idx
                            and col_arr in emit_to_idx
                            and val_arr in emit_to_idx
                            and vec_arr in emit_to_idx
                            and out_arr in emit_to_idx
                            and arg_info.get(rn_arr) == expected_topo
                            and arg_info.get(ra_arr) == expected_topo
                            and arg_info.get(out_arr) == (2, float32)
                        ):
                            adj.hip_csr_spmv_meta = {
                                "rownnz_idx": emit_to_idx[rn_arr],
                                "rowadr_idx": emit_to_idx[ra_arr],
                                "col_idx": emit_to_idx[col_arr],
                                "val_idx": emit_to_idx[val_arr],
                                "vec_idx": emit_to_idx[vec_arr],
                                "out_idx": emit_to_idx[out_arr],
                                "num_args": len(adj.args),
                                "topo_is_2d": 1 if col_is_2d else 0,
                            }
                return _emit_wave_spmv(
                    orig=m.group("full"),
                    w=w,
                    nnz=m.group("nnz"),
                    rowadr=m.group("rowadr"),
                    acc=m.group("acc"),
                    col_arr=col_arr,
                    col_is_2d=col_is_2d,
                    val_arr=val_arr,
                    vec_arr=vec_arr,
                    skip_zero=_skip_zero,
                )

            out = pat.sub(_repl, out)

    return out, changed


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
    copy_match_info: dict | None = None

    def _repl(m: re.Match) -> str:
        nonlocal changed, copy_match_info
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
        if copy_match_info is None:
            copy_match_info = {
                "col_in": col_in,
                "col_out": col_out,
                "val_in": val_in,
                "val_out": val_out,
                "w": w,
                "nnz": nnz,
                "r_in": r_in,
                "r_out": r_out,
                "scale": scale,
            }
        return (
            f"// hip_csr_copy_begin\n"
            f"if (static_cast<unsigned int>(__activemask()) == 0xffffffffu"
            f" && {col_in}.strides[0] == 4"
            f" && {col_out}.strides[1] == 4"
            f" && {val_in}.strides[1] == 4"
            f" && {val_out}.strides[1] == 4) {{\n"
            f"    const int _wl = __lane_id();\n"
            f"    const wp::int32* __restrict__ _ci_base = {col_in}.data;\n"
            f"    const size_t _co_s0 = static_cast<size_t>({col_out}.strides[0]) >> 2;\n"
            f"    const size_t _vi_s0 = static_cast<size_t>({val_in}.strides[0]) >> 2;\n"
            f"    const size_t _vo_s0 = static_cast<size_t>({val_out}.strides[0]) >> 2;\n"
            f"    const int _prev_w = __shfl_up({w}, 1, 32);\n"
            f"    const wp::float32 _prev_sc = __shfl_up({scale}, 1, 32);\n"
            f"    const int _prev_in = __shfl_up({r_in} + {nnz}, 1, 32);\n"
            f"    const int _prev_out = __shfl_up({r_out} + {nnz}, 1, 32);\n"
            f"    const bool _is_start = (_wl == 0) || ({w} != _prev_w) || ({scale} != _prev_sc) || ({r_in} != _prev_in) || ({r_out} != _prev_out) || ({nnz} < 0);\n"
            f"    unsigned int _starts = static_cast<unsigned int>(__ballot(_is_start));\n"
            f"    while (_starts != 0u) {{\n"
            f"        const int _ws = __ffs(_starts) - 1;\n"
            f"        _starts &= _starts - 1u;\n"
            f"        const int _we = ((_starts != 0u) ? (__ffs(_starts) - 1) : 32) - 1;\n"
            f"        const int _wri = __shfl({r_in}, _ws);\n"
            f"        const int _wtot = __shfl({r_in} + {nnz}, _we) - _wri;\n"
            f"        if (_wtot > 0) {{\n"
            f"            const int _ww = __shfl({w}, _ws);\n"
            f"            const int _wro = __shfl({r_out}, _ws);\n"
            f"            const wp::float32 _wsc = __shfl({scale}, _ws);\n"
            f"            const wp::int32* __restrict__ _ci_row = _ci_base + _wri;\n"
            f"            wp::int32* __restrict__ _co_row = {col_out}.data + static_cast<size_t>(_ww) * _co_s0 + _wro;\n"
            f"            const wp::float32* __restrict__ _vi_row = {val_in}.data + static_cast<size_t>(_ww) * _vi_s0 + _wri;\n"
            f"            wp::float32* __restrict__ _vo_row = {val_out}.data + static_cast<size_t>(_ww) * _vo_s0 + _wro;\n"
            f"            for (int _wk = _wl; _wk < _wtot; _wk += 32) {{\n"
            f"                _co_row[_wk] = _ci_row[_wk];\n"
            f"                _vo_row[_wk] = _vi_row[_wk] * _wsc;\n"
            f"            }}\n"
            f"        }}\n"
            f"    }}\n"
            f"}} else {{\n"
            f"{orig}\n"
            f"}}\n"
            f"// hip_csr_copy_end"
        )

    rewritten = pat.sub(_repl, forward_body)
    if changed and copy_match_info is not None:
        import ctypes as _ctypes  # noqa: PLC0415
        import hashlib as _hashlib  # noqa: PLC0415
        from warp._src.types import array_t as _array_t, is_array as _is_array, is_struct as _is_struct  # noqa: PLC0415

        # Extract the (w, a) tid2d variable names from rewrite_tid2d_u32
        m_tid_u32 = re.search(
            r"([a-zA-Z0-9_]+)\s*=\s*static_cast<wp::int32>\(_q\);\s*"
            r"([a-zA-Z0-9_]+)\s*=\s*static_cast<wp::int32>\(_idx_u32\s*-\s*_q\s*\*\s*_s1\);",
            rewritten,
        )
        emit_to_idx = {a.emit(): i for i, a in enumerate(adj.args)}
        arg_sizes: list[int] = []
        arg_decls: list[str] = []
        meta_ok = (
            m_tid_u32 is not None
            and m_tid_u32.group(1) == copy_match_info["w"]
            and copy_match_info["col_out"] in emit_to_idx
            and copy_match_info["val_out"] in emit_to_idx
            and rewritten.count("// hip_csr_copy_begin") == 1
        )
        if meta_ok:
            for a in adj.args:
                if _is_struct(a.type):
                    meta_ok = False
                    break
                if _is_array(a.type):
                    if not matches_array_class(a.type, array) or _is_struct(a.type.dtype):
                        meta_ok = False
                        break
                    arg_sizes.append(_ctypes.sizeof(_array_t))
                elif hasattr(a.type, "_type_"):
                    arg_sizes.append(_ctypes.sizeof(a.type._type_))
                else:
                    meta_ok = False
                    break
                arg_decls.append(f"{a.ctype()} {a.emit()}")
        if meta_ok:
            assert m_tid_u32 is not None
            tag_hex = _hashlib.sha256(("\n".join(arg_decls) + "\n" + rewritten).encode("utf-8")).hexdigest()[:16]
            rewritten = rewritten.replace("// hip_csr_copy_begin\n", f"// hip_csr_copy_tag:{tag_hex}\n// hip_csr_copy_begin\n", 1)
            adj.hip_csr_row_copy_meta = {
                **copy_match_info,
                "a": m_tid_u32.group(2),
                "tag": tag_hex,
                "col_out_idx": emit_to_idx[copy_match_info["col_out"]],
                "val_out_idx": emit_to_idx[copy_match_info["val_out"]],
                "num_args": len(adj.args),
                "arg_sizes": tuple(arg_sizes),
                "arg_decls": tuple(arg_decls),
            }
    return rewritten, changed


def _defer_wo_zero_init_loop(target_params: list[str], decl_part: str, exec_part: str) -> str:
    """Defer a top-level zero-init channel loop on a write-only 2D float32 array when
    the kernel overwrites channels 0 (and optionally 1, 2) at the end after early returns.

    Eliminates redundant global memory writes (e.g. writing 0.0f to all channels and then
    immediately overwriting all 3 channels on the hot non-empty path).
    """
    zero_f32_consts = set(
        re.findall(r"\bconst\s+wp::float32\s+(var_\d+)\s*=\s*0(?:\.0)?f?\s*;", decl_part)
    )
    int_consts: dict[str, int] = {}
    for m_ic in re.finditer(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*(-?\d+)\s*;", decl_part):
        int_consts[m_ic.group(1)] = int(m_ic.group(2))
    if not zero_f32_consts:
        return exec_part

    ws = r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"
    ident = r"var_[a-zA-Z0-9_]+"

    out = exec_part
    for pname in target_params:
        ep = re.escape(pname)
        # Match:
        #   rng = wp::range(nch);
        #   start_for_N:;
        #       if (iter_cmp(rng) == 0) goto end_for_N;
        #       c = wp::iter_next(rng);
        #       a_ptr = wp::address(adr_arr, sid);
        #       mul_v = wp::mul(c, stride);
        #       a_ld = wp::load(a_ptr, ...);
        #       add1 = wp::add(a_ld, mul_v);
        #       col = wp::add(add1, off);
        #       wp::array_store(pname, row, col, zconst);
        #       goto start_for_N;
        #   end_for_N:;
        loop_pat = re.compile(
            r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P<nch>" + ident + r")\);"
            + ws
            + r"start_for_(?P<lid>\d+):;"
            + ws
            + r"if\s*\(iter_cmp\((?P=rng)\)\s*==\s*0\)\s*goto\s+end_for_(?P=lid);"
            + ws
            + r"(?P<c>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);"
            + ws
            + r"(?P<aptr>var_\d+)\s*=\s*wp::address\((?P<adr_arr>" + ident + r"),\s*(?P<sid>" + ident + r")\);"
            + ws
            + r"(?P<mulv>var_\d+)\s*=\s*wp::mul\((?P=c),\s*(?P<stride>" + ident + r")\);"
            + ws
            + r"(?P<ald>var_\d+)\s*=\s*wp::load\((?P=aptr)(?:,\s*(?P=adr_arr),\s*var_\d+)?\);"
            + ws
            + r"(?P<add1>var_\d+)\s*=\s*wp::add\((?P=ald),\s*(?P=mulv)\);"
            + ws
            + r"(?P<col>var_\d+)\s*=\s*wp::add\((?P=add1),\s*(?P<off>" + ident + r")\);"
            + ws
            + r"wp::array_store\(\s*" + ep + r"\s*,\s*(?P<row>" + ident + r")\s*,\s*(?P=col)\s*,\s*(?P<zval>var_\d+)\s*\);"
            + ws
            + r"goto\s+start_for_(?P=lid);"
            + ws
            + r"end_for_(?P=lid):;"
        )
        m_loop = loop_pat.search(out)
        if m_loop is None:
            continue
        if m_loop.group("zval") not in zero_f32_consts:
            continue

        row_v = m_loop.group("row")
        nch_v = m_loop.group("nch")
        adr_arr = m_loop.group("adr_arr")
        sid_v = m_loop.group("sid")
        stride_v = m_loop.group("stride")
        off_v = m_loop.group("off")
        zval = m_loop.group("zval")

        after = out[m_loop.end() :]
        # Match final stores at the tail: channel 0 unconditional, optional `if (cond)` channels 1 and 2
        def _ch_store_pat(tag: str) -> str:
            return (
                r"var_\d+\s*=\s*wp::address\(" + re.escape(adr_arr) + r",\s*" + re.escape(sid_v) + r"\);"
                + ws
                + r"var_\d+\s*=\s*wp::mul\((?P<c" + tag + r">var_\d+),\s*" + re.escape(stride_v) + r"\);"
                + ws
                + r"var_\d+\s*=\s*wp::load\(var_\d+(?:,\s*" + re.escape(adr_arr) + r",\s*var_\d+)?\);"
                + ws
                + r"var_\d+\s*=\s*wp::add\(var_\d+,\s*var_\d+\);"
                + ws
                + r"(?P<col" + tag + r">var_\d+)\s*=\s*wp::add\(var_\d+,\s*" + re.escape(off_v) + r"\);"
                + ws
                + r"wp::array_store\(\s*" + ep + r"\s*,\s*" + re.escape(row_v) + r"\s*,\s*(?P=col" + tag + r")\s*,\s*" + ident + r"\s*\);"
            )

        tail_pat = re.compile(
            _ch_store_pat("0")
            + ws
            + r"(?:(?P<cond_cp>var_\d+)\s*=\s*wp::copy\((?P<cond_src>" + ident + r")\);" + ws + r")?"
            + r"if\s*\((?P<cond>var_\d+)\)\s*\{"
            + ws
            + _ch_store_pat("1")
            + ws
            + _ch_store_pat("2")
            + ws
            + r"\}"
            + ws
            + r"$"
        )
        m_tail = tail_pat.search(after)
        if m_tail is None:
            continue
        if (
            int_consts.get(m_tail.group("c0")) != 0
            or int_consts.get(m_tail.group("c1")) != 1
            or int_consts.get(m_tail.group("c2")) != 2
        ):
            continue

        # Ensure no other array_store to pname appears between m_loop.end() and m_tail.start()
        middle = after[: m_tail.start()]
        if re.search(rf"wp::array_store\(\s*{ep}\s*,", middle):
            continue
        # Ensure nch_v, sid_v, stride_v, off_v, row_v are not mutated in middle
        if any(
            re.search(rf"\bwp::assign\(\s*{re.escape(v)}\s*,|\b{re.escape(v)}\s*=", middle)
            for v in (nch_v, sid_v, stride_v, off_v, row_v)
        ):
            continue

        cond_v = m_tail.group("cond")
        base_decl = (
            f"        const wp::int32 _zi_base_{pname} = wp::load(wp::address({adr_arr}, {sid_v})) + {off_v};\n"
        )
        zero_all_ret = (
            f"{{ if ({pname}.strides[1] == 4 && {pname}.strides[0] >= 0 && static_cast<unsigned int>({row_v}) < static_cast<unsigned int>({pname}.shape[0])"
            f" && {nch_v} > 0 && {stride_v} >= 0 && _zi_base_{pname} >= 0"
            f" && static_cast<unsigned int>(_zi_base_{pname} + ({nch_v} - 1) * {stride_v}) < static_cast<unsigned int>({pname}.shape[1])) {{"
            f" wp::float32* __restrict__ _zrow = reinterpret_cast<wp::float32*>(reinterpret_cast<unsigned char*>({pname}.data) + static_cast<size_t>({row_v}) * static_cast<size_t>({pname}.strides[0])) + _zi_base_{pname};"
            f" if ({nch_v} == 3) {{ _zrow[0] = {zval}; _zrow[{stride_v}] = {zval}; _zrow[{stride_v} * 2] = {zval}; }}"
            f" else {{ for (wp::int32 _zc = 0; _zc < {nch_v}; ++_zc) _zrow[_zc * {stride_v}] = {zval}; }}"
            f" }} else {{ for (wp::int32 _zc = 0; _zc < {nch_v}; ++_zc) {{ "
            f"const wp::int32 _zcol = _zi_base_{pname} + _zc * {stride_v}; "
            f"wp::array_store({pname}, {row_v}, _zcol, {zval}); }} }} return; }}"
        )
        zero_rem_tail = (
            f"\n        for (wp::int32 _zc = ({cond_v} ? 3 : 1); _zc < {nch_v}; ++_zc) {{\n"
            f"            const wp::int32 _zcol = _zi_base_{pname} + _zc * {stride_v};\n"
            f"            wp::array_store({pname}, {row_v}, _zcol, {zval});\n"
            f"        }}\n"
        )

        # Rewrite all `return;` in middle to zero-fill before returning
        new_middle = re.sub(r"\breturn\s*;", zero_all_ret, middle)
        out = out[: m_loop.start()] + base_decl + new_middle + after[m_tail.start() : m_tail.end()] + zero_rem_tail + after[m_tail.end() :]

    return out


def _sink_pure_func_def_into_branch(adj, exec_part: str) -> str:
    """Sink top-level pure read-only @wp.func calls (and their single-use pure def chains)
    into a guarded `if (...) { ... }` block when the output variable is ONLY used inside
    that block. Guards with a `bool _sunk_<var> = false;` flag so loop-nested branches
    still evaluate the sunk computation at most once per thread.
    """
    # Collect pure read-only callee function keys
    pure_keys: set[str] = set()
    for f in getattr(adj, "called_user_functions", ()):
        has_writes = False
        for sub in _transitive_callees(f):
            s_adj = getattr(sub, "adj", None)
            if s_adj is None:
                has_writes = True
                break
            for blk in getattr(s_adj, "blocks", ()):
                for stmt in getattr(blk, "body_forward", ()):
                    if (
                        "wp::array_store(" in stmt
                        or "wp::store(" in stmt
                        or "atomic_" in stmt
                        or "wp_hip_atomic_" in stmt
                    ):
                        has_writes = True
                        break
                if has_writes:
                    break
            if has_writes:
                break
        if not has_writes:
            pure_keys.add(f.key)

    if not pure_keys:
        return exec_part

    # Identify read-only array parameters of this kernel
    code_only_all = "\n".join(line.split("//", 1)[0] for line in exec_part.splitlines())
    ro_arrays: set[str] = set()
    for arg in adj.args:
        if matches_array_class(arg.type, array):
            pname = arg.emit()
            ep = re.escape(pname)
            if not re.search(rf"wp::(?:array_store|store)\([^;]*\b{ep}\b|atomic_[^(]*\([^;]*\b{ep}\b", code_only_all):
                ro_arrays.add(pname)

    # Parse lines with brace depth and loop nesting
    lines = exec_part.splitlines(keepends=True)
    # Build character offsets for each line
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)

    pure_call_pat = re.compile(
        r"^\s*(?P<out>var_\d+)\s*=\s*(?P<fn>[a-zA-Z_][a-zA-Z0-9_]*)_\d+\s*\((?P<args>[^;]*)\)\s*;\s*$"
    )
    pure_assign_pat = re.compile(
        r"^\s*(?P<dst>var_\d+)\s*=\s*(?P<rhs>wp::(?:address|load|sub|add|mul|div|neg|copy|extract|dot|cross|normalize|min|max|abs)\([^;]*\))\s*;\s*$"
    )

    depth = 0
    in_goto_loop = False
    candidates: list[int] = []
    for i, ln in enumerate(lines):
        code = ln.split("//", 1)[0]
        if re.search(r"\bstart_(?:for|while)_\d+:", code):
            in_goto_loop = True
        if re.search(r"\bend_(?:for|while)_\d+:", code):
            in_goto_loop = False
        if depth == 0 and not in_goto_loop:
            m = pure_call_pat.match(code)
            if m is not None and m.group("fn") in pure_keys:
                candidates.append(i)
        depth += code.count("{") - code.count("}")
        if depth < 0:
            depth = 0

    if not candidates:
        return exec_part

    out_text = exec_part
    # Process candidates from last to first (so earlier edits don't shift later indices)
    for call_idx in reversed(candidates):
        code_call = lines[call_idx].split("//", 1)[0]
        m_call = pure_call_pat.match(code_call)
        if m_call is None:
            continue
        out_var = m_call.group("out")
        call_pos = line_starts[call_idx]
        call_end = call_pos + len(lines[call_idx])

        # Verify single def of out_var
        if len(re.findall(rf"\b{re.escape(out_var)}\s*=|\bwp::assign\(\s*{re.escape(out_var)}\s*,", code_only_all)) != 1:
            continue

        # Find all uses of out_var after call_end
        after_call = exec_part[call_end:]
        after_code = "\n".join(l.split("//", 1)[0] for l in after_call.splitlines())
        use_matches = list(re.finditer(rf"\b{re.escape(out_var)}\b", after_call))
        # Filter out comment-only occurrences
        real_uses = []
        for um in use_matches:
            ln_start = after_call.rfind("\n", 0, um.start()) + 1
            prefix_on_ln = after_call[ln_start : um.start()]
            if "//" not in prefix_on_ln:
                real_uses.append(call_end + um.start())
        if not real_uses:
            continue

        first_use = real_uses[0]
        last_use = real_uses[-1]

        # Find the innermost `if (...) { ... }` block that encloses ALL uses of out_var
        best_if = None
        for im in re.finditer(r"\bif\s*\([^)]*\)\s*\{", exec_part[call_end:]):
            if_open = call_end + im.end() - 1
            if_close = _find_matching_brace(exec_part, if_open)
            if if_close < 0:
                continue
            if if_open < first_use and last_use < if_close:
                # Prefer innermost enclosing `if`
                if best_if is None or (if_open > best_if[0] and if_close < best_if[1]):
                    best_if = (if_open, if_close)

        if best_if is None:
            continue

        if_open, if_close = best_if

        # Backward-slice single-use pure statements immediately preceding call_idx
        needed: set[str] = set(re.findall(r"\bvar_[a-zA-Z0-9_]+\b", m_call.group("args")))
        sunk_indices: list[int] = [call_idx]
        sunk_defs: set[str] = {out_var}
        j = call_idx - 1
        while j >= 0:
            raw_j = lines[j]
            code_j = raw_j.split("//", 1)[0].strip()
            if not code_j:
                j -= 1
                continue
            m_as = pure_assign_pat.match(code_j)
            if m_as is None:
                break
            dst = m_as.group("dst")
            if dst not in needed:
                break
            # Check dst is not used anywhere outside sunk_indices
            sunk_text_so_far = "".join(lines[k].split("//", 1)[0] for k in sunk_indices)
            total_occ = len(re.findall(rf"\b{re.escape(dst)}\b", code_only_all))
            sunk_occ = len(re.findall(rf"\b{re.escape(dst)}\b", sunk_text_so_far))
            # 1 def + sunk_occ uses must equal total_occ
            if total_occ != sunk_occ + 1:
                break
            sunk_indices.append(j)
            sunk_defs.add(dst)
            needed.discard(dst)
            needed.update(re.findall(r"\bvar_[a-zA-Z0-9_]+\b", m_as.group("rhs")))
            j -= 1

        sunk_indices.sort()
        sunk_start = line_starts[sunk_indices[0]]
        sunk_end = call_end

        # Verify all array params referenced in sunk block are read-only,
        # and no free input variable is mutated between sunk_end and if_close
        between_and_in_if = "\n".join(
            l.split("//", 1)[0] for l in exec_part[sunk_end:if_close].splitlines()
        )
        safe = True
        for v in needed:
            if v.startswith("var_") and not re.match(r"^var_\d+$", v):
                # Kernel parameter: if it's an array, must be read-only
                if any(a.emit() == v and matches_array_class(a.type, array) for a in adj.args):
                    if v not in ro_arrays:
                        safe = False
                        break
            if re.search(rf"\b{re.escape(v)}\s*=|\bwp::assign\(\s*{re.escape(v)}\s*,", between_and_in_if):
                safe = False
                break
        # Reject if any non-pure @wp.func callee is called between sunk_end and if_close
        # (could mutate array parameters read by the sunk expression).
        for cm in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)_\d+\s*\(", between_and_in_if):
            if cm.group(1) not in pure_keys:
                safe = False
                break
        if not safe:
            continue

        # Ensure sunk_indices are contiguous (ignoring comment/blank lines)
        sunk_code = "".join(lines[k] for k in sunk_indices)
        flag_name = f"_sunk_{out_var}"
        # Apply on out_text only if the entire span [sunk_start..if_open] is unmodified
        # (prevents stale offset shifting when multiple candidates exist).
        orig_chunk = exec_part[sunk_start:sunk_end]
        orig_span = exec_part[sunk_start : if_open + 1]
        if orig_span not in out_text:
            continue
        idx_chunk = out_text.find(orig_span)
        target_open = idx_chunk + len(orig_span) - 1
        if target_open >= len(out_text) or out_text[target_open] != "{":
            continue

        guarded_sunk = f"\n            if (!{flag_name}) {{\n{sunk_code}                {flag_name} = true;\n            }}\n"
        out_text = (
            f"\n    bool {flag_name} = false;\n"
            + out_text[:idx_chunk]
            + out_text[idx_chunk + len(orig_chunk) : target_open + 1]
            + guarded_sunk
            + out_text[target_open + 1 :]
        )

    return out_text


def rewrite_2d_large_wo_nt_stores(adj, forward_body: str) -> str:
    """Optimize write-only 2D float32 outputs in 2D _nogs kernels:
    1. Defer top-level zero-init channel loops into early-return paths (with a fast
       direct-pointer 3-channel unrolled zero-fill) so hot non-empty paths avoid
       redundant zero writes.
    2. Sink top-level pure read-only @wp.func calls (and their single-use def chains)
       into guarded `if (...)` branches when only used inside that branch.
    """
    if adj.kernel_dim != 2 or adj.deterministic.enabled:
        return forward_body
    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return forward_body
    decl_part = forward_body[: fwd_pos + len(fwd_marker)]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]

    code_only = "\n".join(line.split("//", 1)[0] for line in exec_part.splitlines())
    callee_keys = [f.key for f in getattr(adj, "called_user_functions", ())]

    target_params: list[str] = []
    for arg in adj.args:
        if not (matches_array_class(arg.type, array) and arg.type.ndim == 2 and arg.type.dtype == float32):
            continue
        pname = arg.emit()
        ep = re.escape(pname)
        if len(re.findall(rf"wp::array_store\(\s*{ep}\s*,", code_only)) < 3:
            continue
        if re.search(rf"wp::(?:load|address|view|store)\([^;]*\b{ep}\b", code_only):
            continue
        if re.search(rf"atomic_[^(]*\([^;]*\b{ep}\b", code_only):
            continue
        passed_to_callee = False
        for ckey in callee_keys:
            if re.search(rf"\b{re.escape(ckey)}_\d+\s*\([^;]*\b{ep}\b", code_only):
                passed_to_callee = True
                break
        if passed_to_callee:
            continue
        target_params.append(pname)

    new_exec = exec_part
    if target_params:
        new_exec = _defer_wo_zero_init_loop(target_params, decl_part, new_exec)
        new_exec = _sink_pure_func_def_into_branch(adj, new_exec)

    # 3. For large (>= 16 MB) 2D write-only 16-byte (vec4f / quatf) array outputs in simple
    #    elementwise 2D kernels, use nontemporal 128-bit stores so huge outputs bypass L2
    #    instead of evicting hot working-set arrays needed by subsequent kernels.
    wo16_params: list[str] = []
    for arg in adj.args:
        if not (matches_array_class(arg.type, array) and arg.type.ndim == 2):
            continue
        if type_size_in_bytes(arg.type.dtype) != 16:
            continue
        if getattr(arg.type.dtype, "_wp_scalar_type_", None) != float32:
            continue
        pname = arg.emit()
        ep = re.escape(pname)
        if not re.search(rf"wp::array_store\(\s*{ep}\s*,", code_only):
            continue
        if re.search(rf"wp::(?:load|address|view|store)\([^;]*\b{ep}\b", code_only):
            continue
        if re.search(rf"atomic_[^(]*\([^;]*\b{ep}\b", code_only):
            continue
        passed_to_callee = False
        for ckey in callee_keys:
            if re.search(rf"\b{re.escape(ckey)}_\d+\s*\([^;]*\b{ep}\b", code_only):
                passed_to_callee = True
                break
        if passed_to_callee:
            continue
        wo16_params.append(pname)

    for pname in wo16_params:
        ep = re.escape(pname)
        astore_pat = re.compile(
            rf"wp::array_store\(\s*{ep}\s*,\s*(?P<r>[^,]+)\s*,\s*(?P<c>[^,]+)\s*,\s*(?P<v>[^)]+)\s*\)\s*;"
        )

        def _repl_nt16(m: re.Match, _p: str = pname) -> str:
            r = m.group("r").strip()
            c = m.group("c").strip()
            v = m.group("v").strip()
            return (
                f"if (static_cast<unsigned int>(dim.size) >= 1048576u && {_p}.strides[1] == 16 && "
                f"static_cast<unsigned int>({r}) < static_cast<unsigned int>({_p}.shape[0]) && "
                f"static_cast<unsigned int>({c}) < static_cast<unsigned int>({_p}.shape[1])) {{ "
                f"typedef unsigned int _u32x4 __attribute__((ext_vector_type(4))); "
                f"unsigned char* _nt_p = reinterpret_cast<unsigned char*>({_p}.data) + "
                f"static_cast<size_t>({r}) * static_cast<size_t>({_p}.strides[0]) + "
                f"static_cast<size_t>({c}) * 16u; "
                f"if ((reinterpret_cast<size_t>(_nt_p) & 15u) == 0u) {{ "
                f"auto _nt_val = ({v}); _u32x4 _nt_v; __builtin_memcpy(&_nt_v, &_nt_val, 16); "
                f"__builtin_nontemporal_store(_nt_v, reinterpret_cast<_u32x4*>(_nt_p)); "
                f"}} else {{ wp::array_store({_p}, {r}, {c}, {v}); }} "
                f"}} else {{ wp::array_store({_p}, {r}, {c}, {v}); }}"
            )

        new_exec = astore_pat.sub(_repl_nt16, new_exec)

    if new_exec == exec_part:
        return forward_body
    return decl_part + new_exec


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

    # Pattern 2: Call-exclusive read-only array params including a large-element (>= 128B) array
    # passed to a pure read-only @wp.func in a 2D kernel (guards against heavy single-caller
    # kernels like 1D SDF narrowphase by requiring kernel_dim == 2 and < 40 transitive callees).
    if not any_zero_indices and adj.kernel_dim == 2:
        all_callees: set = set()
        for f in getattr(adj, "called_user_functions", ()):
            all_callees.update(_transitive_callees(f))
        if len(all_callees) < 40:
            code_only = "\n".join(line.split("//", 1)[0] for line in new_exec.splitlines())
            shadow_decls: list[str] = []
            shadow_renames: dict[str, str] = {}
            for f in getattr(adj, "called_user_functions", ()):
                f_adj = getattr(f, "adj", None)
                if f_adj is None:
                    continue
                # Callee must be read-only (no array stores or atomics)
                has_writes = False
                for sub in _transitive_callees(f):
                    s_adj = getattr(sub, "adj", None)
                    if s_adj is None:
                        has_writes = True
                        break
                    for blk in getattr(s_adj, "blocks", ()):
                        for stmt in getattr(blk, "body_forward", ()):
                            if (
                                "wp::array_store(" in stmt
                                or "wp::store(" in stmt
                                or "atomic_" in stmt
                                or "wp_hip_atomic_" in stmt
                            ):
                                has_writes = True
                                break
                        if has_writes:
                            break
                    if has_writes:
                        break
                if has_writes:
                    continue

                call_matches = list(re.finditer(rf"\b{re.escape(f.key)}_\d+\s*\(([^;]*)\)\s*;", code_only))
                if len(call_matches) != 1:
                    continue
                cm = call_matches[0]
                call_args = [a.strip() for a in cm.group(1).split(",")]
                outside_call = code_only[: cm.start()] + code_only[cm.end() :]

                cand_params: list[tuple[str, int, object]] = []
                has_large_elem = False
                for pos, tok in enumerate(call_args):
                    if tok not in array_params or tok in shadow_renames:
                        continue
                    if re.search(rf"\b{re.escape(tok)}\b", outside_call):
                        continue
                    if _func_uses_shape_on_param(f, pos):
                        continue
                    pidx, parg = array_params[tok]
                    cand_params.append((tok, pidx, parg))
                    if type_size_in_bytes(parg.type.dtype) >= 128:
                        has_large_elem = True

                if has_large_elem and cand_params:
                    for tok, pidx, parg in cand_params:
                        shadow_name = f"_za_{tok}"
                        shadow_decls.append(f"    const {parg.ctype()} {shadow_name}{{}};")
                        shadow_renames[tok] = shadow_name
                        all_zero_indices.add(pidx)

            if shadow_renames:
                for old_tok, new_tok in shadow_renames.items():
                    new_exec = re.sub(rf"\b{re.escape(old_tok)}\b", new_tok, new_exec)
                new_exec = "\n" + "\n".join(shadow_decls) + new_exec

    if not any_zero_indices and not all_zero_indices:
        return None

    rewritten_body = decl_part + new_exec
    return rewritten_body, tuple(sorted(any_zero_indices)), tuple(sorted(all_zero_indices))


def project_1d_reg_tile_wave32_packed(adj, options: dict, forward_body: str) -> str | None:
    """Emit a gfx1201 block_dim=128 (4 worlds/WG, 0 B LDS) wave32-packed sibling for 1D
    `block_dim=32` pure-register-tile kernels with no shared memory and no `__syncthreads()`.

    Each wave32 executes one logical 1D world (`world = _idx >> 5`, `lane = threadIdx.x & 31`),
    lowering `tile_register_t<T, tile_shape_t<N>>` to per-lane register arrays `T var[R]`
    (`R = (N + 31) // 32`), `tile_load`/`tile_store` to coalesced wave32 accesses,
    `tile_map`/`tile_binary_map`/`tile_unary_map`/`copy`/`where` to unrolled per-register ops,
    and `tile_reduce(wp::add, ...)` to wave32 `__shfl_xor` butterfly reduction.
    """
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        adj.kernel_dim != 1
        or options.get("block_dim") != 32
        or arch != "gfx1201"
        or options.get("mode", "release") != "release"
        or options.get("enable_backward")
        or options.get("verify_fp")
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.get_total_required_shared()
    ):
        return None

    code_only = "\n".join(line.split("//", 1)[0] for line in forward_body.splitlines())
    if "tile_register_t<" not in code_only:
        return None
    if re.search(
        r"\btile_shared_t\b|\btile_alloc_empty\b|\b(?:__)?syncthreads\b|_syncthreads|\bWP_TILE_SYNC\b"
        r"|\bthreadIdx\b|\bblockDim\b|\bbuiltin_block_dim\b",
        code_only,
    ):
        return None

    # Ensure all transitive callees are wave32-safe (no thread/block/sync/tile primitives)
    for f in getattr(adj, "called_user_functions", ()):
        for sub in _transitive_callees(f):
            s_adj = getattr(sub, "adj", None)
            if s_adj is None:
                return None
            for blk in getattr(s_adj, "blocks", ()):
                for stmt in getattr(blk, "body_forward", ()):
                    if re.search(
                        r"\bthreadIdx\b|\bblockDim\b|\b(?:__)?syncthreads\b|\bWP_TILE_|\btile_",
                        stmt,
                    ):
                        return None

    # Require builtin_tid1d()
    m_tid = re.search(r"\b(var_\d+)\s*=\s*builtin_tid1d\(\s*\)\s*;", code_only)
    if m_tid is None:
        return None

    reg_decl_pat = re.compile(
        r"^(?P<indent>[ \t]*)wp::tile_register_t<(?P<typ>wp::vec_t<\d+,\s*[^>]+>|wp::mat_t<\d+,\s*\d+,\s*[^>]+>|[^,<]+),\s*"
        r"wp::tile_layout_register_t<wp::tile_shape_t<(?P<len>\d+)>>>\s+"
        r"(?P<var>var_\d+)\s*=\s*wp::tile_register_t<[^\n;]+>\{\s*\};$",
        re.MULTILINE,
    )

    vec_tiles: dict[str, tuple[str, int, int]] = {}  # var -> (typ, N, R)
    scalar_tiles: dict[str, str] = {}  # var -> typ
    ok = True

    def _repl_decl(m: re.Match) -> str:
        nonlocal ok
        n = int(m.group("len"))
        typ = m.group("typ").strip()
        var = m.group("var")
        indent = m.group("indent")
        if n == 1:
            scalar_tiles[var] = typ
            return f"{indent}{typ} {var}{{}};"
        if 2 <= n <= 128:
            r = (n + 31) // 32
            vec_tiles[var] = (typ, n, r)
            return f"{indent}{typ} {var}[{r}]{{}};"
        ok = False
        return m.group(0)

    out = reg_decl_pat.sub(_repl_decl, forward_body)
    if not ok or not vec_tiles:
        return None

    # Lower wp::tile_load<T, bc, false, N>(arr, off);
    load_pat = re.compile(
        r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_load<(?P<typ>wp::vec_t<\d+,\s*[^>]+>|[^,<]+),\s*"
        r"(?P<bc>true|false),\s*false,\s*(?P<len>\d+)>\(\s*(?P<arr>var_[a-zA-Z0-9_]+),\s*(?P<off>var_[a-zA-Z0-9_]+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_load(m: re.Match) -> str:
        nonlocal ok
        var = m.group("out")
        n = int(m.group("len"))
        bc = m.group("bc") == "true"
        arr = m.group("arr")
        off = m.group("off")
        ind = m.group("indent")
        if var in vec_tiles:
            typ, vn, r = vec_tiles[var]
            if vn != n:
                ok = False
                return m.group(0)
            if bc:
                load_expr = f"((_ai >= 0 && _ai < {arr}.shape[0]) ? wp::index({arr}, _ai) : {typ}{{}})"
            else:
                load_expr = f"wp::index({arr}, _ai)"
            return (
                f"{ind}#pragma unroll\n"
                f"{ind}for (int _r = 0; _r < {r}; ++_r) {{ "
                f"const int _ti = _wp_lane + _r * 32; "
                f"if (_ti < {n}) {{ const int _ai = {off} + _ti; {var}[_r] = {load_expr}; }} "
                f"else {{ {var}[_r] = {typ}{{}}; }} }}"
            )
        if var in scalar_tiles and n == 1:
            typ = scalar_tiles[var]
            if bc:
                return f"{ind}{var} = (({off} >= 0 && {off} < {arr}.shape[0]) ? wp::index({arr}, {off}) : {typ}{{}});"
            return f"{ind}{var} = wp::index({arr}, {off});"
        ok = False
        return m.group(0)

    # Lower wp::tile_store<T, bc, false>(arr, off, src);
    store_pat = re.compile(
        r"^(?P<indent>[ \t]*)wp::tile_store<(?P<typ>wp::vec_t<\d+,\s*[^>]+>|[^,<]+),\s*"
        r"(?P<bc>true|false),\s*false>\(\s*(?P<arr>var_[a-zA-Z0-9_]+),\s*(?P<off>var_[a-zA-Z0-9_]+),\s*(?P<src>var_\d+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_store(m: re.Match) -> str:
        nonlocal ok
        src = m.group("src")
        bc = m.group("bc") == "true"
        arr = m.group("arr")
        off = m.group("off")
        ind = m.group("indent")
        if src in vec_tiles:
            _, n, r = vec_tiles[src]
            cond = f"(_ai >= 0 && _ai < {arr}.shape[0])" if bc else "true"
            return (
                f"{ind}#pragma unroll\n"
                f"{ind}for (int _r = 0; _r < {r}; ++_r) {{ "
                f"const int _ti = _wp_lane + _r * 32; "
                f"if (_ti < {n}) {{ const int _ai = {off} + _ti; if ({cond}) wp::index({arr}, _ai) = {src}[_r]; }} }}"
            )
        if src in scalar_tiles:
            cond = f"({off} >= 0 && {off} < {arr}.shape[0])" if bc else "true"
            return f"{ind}if (_wp_lane == 0 && {cond}) wp::index({arr}, {off}) = {src};"
        ok = False
        return m.group(0)

    # Lower wp::tile_map / wp::tile_binary_map / wp::tile_unary_map
    map_pat = re.compile(
        r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_(?:binary_|unary_)?map\(\s*"
        r"(?P<fn>[a-zA-Z_][a-zA-Z0-9_:]*),\s*(?P<args>[^;]+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_map(m: re.Match) -> str:
        nonlocal ok
        dst = m.group("out")
        fn = m.group("fn")
        raw_args = [a.strip() for a in m.group("args").split(",")]
        ind = m.group("indent")
        if dst not in vec_tiles:
            ok = False
            return m.group(0)
        _, n, r = vec_tiles[dst]
        arg_exprs = []
        has_tile_arg = False
        for a in raw_args:
            if a in vec_tiles:
                if vec_tiles[a][1] != n:
                    ok = False
                    return m.group(0)
                arg_exprs.append(f"{a}[_r]")
                has_tile_arg = True
            elif a in scalar_tiles:
                arg_exprs.append(a)
            else:
                arg_exprs.append(a)
        if not has_tile_arg:
            ok = False
            return m.group(0)
        call_str = f"{fn}({', '.join(arg_exprs)})"
        return f"{ind}#pragma unroll\n{ind}for (int _r = 0; _r < {r}; ++_r) {{ {dst}[_r] = {call_str}; }}"

    # Lower wp::tile_reduce(wp::add, src);
    reduce_pat = re.compile(
        r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_reduce\(\s*wp::add,\s*(?P<src>var_\d+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_reduce(m: re.Match) -> str:
        nonlocal ok
        dst = m.group("out")
        src = m.group("src")
        ind = m.group("indent")
        if dst not in scalar_tiles or src not in vec_tiles:
            ok = False
            return m.group(0)
        styp, n, r = vec_tiles[src]
        if scalar_tiles[dst] != "wp::float32" or styp != "wp::float32":
            ok = False
            return m.group(0)
        return (
            f"{ind}{{ wp::float32 _wacc = 0.0f;\n"
            f"{ind}#pragma unroll\n"
            f"{ind}for (int _r = 0; _r < {r}; ++_r) {{ if (_wp_lane + _r * 32 < {n}) _wacc += {src}[_r]; }} "
            f"_wacc += __shfl_xor(_wacc, 16); _wacc += __shfl_xor(_wacc, 8); "
            f"_wacc += __shfl_xor(_wacc, 4); _wacc += __shfl_xor(_wacc, 2); "
            f"_wacc += __shfl_xor(_wacc, 1); {dst} = _wacc; }}"
        )

    # Lower wp::copy(src) and wp::where(cond, a, b) when dst is a vec_tile
    copy_pat = re.compile(
        r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::copy\(\s*(?P<src>var_\d+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_copy(m: re.Match) -> str:
        nonlocal ok
        dst = m.group("out")
        src = m.group("src")
        if dst not in vec_tiles:
            return m.group(0)
        if src not in vec_tiles or vec_tiles[src][1] != vec_tiles[dst][1]:
            ok = False
            return m.group(0)
        _, _, r = vec_tiles[dst]
        ind = m.group("indent")
        return f"{ind}#pragma unroll\n{ind}for (int _r = 0; _r < {r}; ++_r) {{ {dst}[_r] = {src}[_r]; }}"

    where_pat = re.compile(
        r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::where\(\s*(?P<cond>var_\d+),\s*(?P<a>var_\d+),\s*(?P<b>var_\d+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_where(m: re.Match) -> str:
        nonlocal ok
        dst = m.group("out")
        a = m.group("a")
        b = m.group("b")
        if dst not in vec_tiles:
            return m.group(0)
        if a not in vec_tiles or b not in vec_tiles or vec_tiles[a][1] != vec_tiles[dst][1] or vec_tiles[b][1] != vec_tiles[dst][1]:
            ok = False
            return m.group(0)
        _, _, r = vec_tiles[dst]
        ind = m.group("indent")
        cond = m.group("cond")
        return f"{ind}#pragma unroll\n{ind}for (int _r = 0; _r < {r}; ++_r) {{ {dst}[_r] = {cond} ? {a}[_r] : {b}[_r]; }}"

    # Lower wp::assign(dst, src) when dst is a vec_tile
    assign_pat = re.compile(
        r"^(?P<indent>[ \t]*)wp::assign\(\s*(?P<out>var_\d+),\s*(?P<src>var_\d+)\s*\);$",
        re.MULTILINE,
    )

    def _repl_assign(m: re.Match) -> str:
        nonlocal ok
        dst = m.group("out")
        src = m.group("src")
        if dst not in vec_tiles:
            return m.group(0)
        if src not in vec_tiles or vec_tiles[src][1] != vec_tiles[dst][1]:
            ok = False
            return m.group(0)
        _, _, r = vec_tiles[dst]
        ind = m.group("indent")
        return f"{ind}#pragma unroll\n{ind}for (int _r = 0; _r < {r}; ++_r) {{ {dst}[_r] = {src}[_r]; }}"

    out = load_pat.sub(_repl_load, out)
    out = store_pat.sub(_repl_store, out)
    out = map_pat.sub(_repl_map, out)
    out = reduce_pat.sub(_repl_reduce, out)
    out = copy_pat.sub(_repl_copy, out)
    out = where_pat.sub(_repl_where, out)
    out = assign_pat.sub(_repl_assign, out)

    if not ok:
        return None

    # Safety check BEFORE injecting _wp_lane = threadIdx.x & 31
    lowered_code_only = "\n".join(line.split("//", 1)[0] for line in out.splitlines())
    if re.search(
        r"\b(?:wp::)?tile(?:_[a-zA-Z0-9_]+)?\b|\b(?:__)?syncthreads\b|_syncthreads|\bWP_TILE_SYNC\b"
        r"|\bthreadIdx\b|\bblockDim\b|\bbuiltin_block_dim\b",
        lowered_code_only,
    ):
        return None

    # Replace `var_0 = builtin_tid1d();` with wave32-packed worldid + lane
    out = re.sub(
        r"\b(var_\d+)\s*=\s*builtin_tid1d\(\s*\)\s*;",
        r"const int _wp_lane = static_cast<int>(threadIdx.x & 31u); \1 = static_cast<wp::int32>(_idx >> 5);",
        out,
        count=1,
    )
    return out


def project_small_grid_coop_minmax(adj, options: dict, forward_body: str) -> str | None:
    """Project a 1D/2D kernel with a pure `wp::range` min/max reduction loop into a
    1-workgroup-per-logical-thread cooperative reduction sibling for small grids on gfx1201.

    Structural match (100% general):
    - 1D or 2D non-deterministic kernel with no user `@wp.func` calls, no atomics,
      no tile/shared/threadIdx primitives, and no pointer dereference writes.
    - Contains at least one pure `wp::range(end)` or `wp::range(start, end)` loop with:
      - No nested loops, branches, early exits, or stores inside the loop body.
      - At least one `wp::load(` inside the loop body.
      - All loop-carried variables (`wp::assign(acc, tmp)`) are scalar `wp::float32`
        or `wp::vec_t<N, wp::float32>` (N in 2..4) updated purely via
        `tmp = wp::min(acc, val)` or `tmp = wp::max(acc, val)`.
      - No loop-local variable (other than the accumulators) is live across iterations
        or live out of the loop.
    - Every side-effecting store in the kernel is a standalone `wp::array_store(...);`
      statement, which is guarded by `if (threadIdx.x == 0u)` in the cooperative sibling.

    At runtime (`context.py`), when `0 < dim.size <= 128`, the sibling is launched with
    `gridDim.x = dim.size` and `blockDim.x = B` (64/128/256): each block owns one logical
    thread (`_idx = blockIdx.x`), strides across the reduction loop with coalesced loads,
    reduces `min`/`max` via wave32 shuffles + tiny LDS cross-wave reduction, and lane 0
    performs the stores. Because IEEE-754 `min`/`max` is associative, commutative, and
    idempotent, the result is bit-exact with the serial loop.
    """
    if adj.kernel_dim not in (1, 2) or adj.deterministic.enabled:
        return None
    if getattr(adj, "called_user_functions", ()):
        return None

    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return None
    decl_part = forward_body[: fwd_pos + len(fwd_marker)]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]

    # Strip C++ line comments for structural safety checks.
    code_only = "\n".join(line.split("//", 1)[0] for line in exec_part.splitlines())
    if re.search(
        r"\bwp::atomic_[a-zA-Z0-9_]*\b|\bwp_hip_atomic_[a-zA-Z0-9_]*\b|\bwp::store\b"
        r"|\b(?:wp::)?tile(?:_[a-zA-Z0-9_]+)?\b|\b(?:__)?syncthreads\b|\bWP_TILE_SYNC\b"
        r"|\bthreadIdx\b|\bblockDim\b|\bbuiltin_block_dim\b|\*\s*var_\d+\s*=",
        code_only,
    ):
        return None
    if "wp::array_store(" not in code_only:
        return None

    # Parse accumulator-eligible declarations from decl_part.
    var_types: dict[str, tuple[str, int]] = {}
    for line in decl_part.splitlines():
        s = line.split("//", 1)[0].strip()
        m_f32 = re.match(r"^wp::float32\s+(var_\d+)\s*;$", s)
        if m_f32:
            var_types[m_f32.group(1)] = ("f32", 1)
            continue
        m_vec = re.match(r"^wp::vec_t<\s*([234])\s*,\s*wp::float32\s*>\s+(var_\d+)\s*;$", s)
        if m_vec:
            var_types[m_vec.group(2)] = ("vec", int(m_vec.group(1)))

    if not var_types:
        return None

    loop_pat = re.compile(
        r"(?P<indent>[ \t]*)(?P<rvar>var_\d+)\s*=\s*wp::range\((?P<rargs>[^)]+)\);\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\n"
        r"[ \t]*if\s*\(iter_cmp\((?P=rvar)\)\s*==\s*0\)\s*goto\s+end_for_(?P=lid);\n"
        r"[ \t]*(?P<ivar>var_\d+)\s*=\s*wp::iter_next\((?P=rvar)\);\n"
        r"(?P<body>.*?)"
        r"[ \t]*goto\s+start_for_(?P=lid);\n"
        r"[ \t]*end_for_(?P=lid):;",
        re.S,
    )

    matches = list(loop_pat.finditer(exec_part))
    if not matches:
        return None

    # Analyze each candidate loop.
    rewritten_chunks: list[tuple[int, int, str]] = []
    for m in matches:
        ind = m.group("indent")
        lid = m.group("lid")
        ivar = m.group("ivar")
        body = m.group("body")
        rargs = [a.strip() for a in m.group("rargs").split(",") if a.strip()]
        if len(rargs) == 1:
            start_expr, end_expr = "0", rargs[0]
        elif len(rargs) == 2:
            start_expr, end_expr = rargs[0], rargs[1]
        else:
            continue

        body_code_lines = [line.split("//", 1)[0].strip() for line in body.splitlines()]
        body_stmts = [s for s in body_code_lines if s]
        body_code = "\n".join(body_stmts)

        # Must be a straight-line, memory-reading, side-effect-free loop body.
        if re.search(
            r"\b(?:start_for_|end_for_|goto|if|else|return|continue|array_store|atomic|store)\b",
            body_code,
        ):
            continue
        if "wp::load(" not in body_code:
            continue

        defs: dict[str, str] = {}
        assigns: list[tuple[str, str]] = []
        valid_body = True
        for st in body_stmts:
            m_asg = re.match(r"^wp::assign\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;$", st)
            if m_asg:
                assigns.append((m_asg.group(1), m_asg.group(2)))
                continue
            m_def = re.match(r"^(var_\d+)\s*=\s*(.+);$", st)
            if m_def:
                lhs, rhs = m_def.group(1), m_def.group(2).strip()
                if lhs in defs:
                    valid_body = False
                    break
                defs[lhs] = rhs
                continue
            valid_body = False
            break

        if not valid_body or not assigns:
            continue

        # Every wp::assign target must be a unique f32 or vec<N, f32> min/max reduction.
        acc_set: set[str] = set()
        reductions: list[tuple[str, str, str, int]] = []  # (acc, op, kind, dim)
        src_for_acc: dict[str, str] = {}
        for acc, src in assigns:
            if acc in acc_set or acc not in var_types or src not in defs:
                valid_body = False
                break
            m_mm = re.match(r"^wp::(min|max)\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)$", defs[src])
            if not m_mm:
                valid_body = False
                break
            op, a0, a1 = m_mm.group(1), m_mm.group(2), m_mm.group(3)
            if a0 == acc and a1 != acc:
                pass
            elif a1 == acc and a0 != acc:
                pass
            else:
                valid_body = False
                break
            acc_set.add(acc)
            src_for_acc[acc] = src
            vkind, vdim = var_types[acc]
            reductions.append((acc, op, vkind, vdim))

        if not valid_body or not reductions:
            continue

        # Check no accumulator is referenced anywhere else in the loop body,
        # and no loop-local variable is read before its definition (no hidden loop-carried state).
        defined_so_far: set[str] = {ivar}
        for st in body_stmts:
            m_asg = re.match(r"^wp::assign\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;$", st)
            if m_asg:
                acc, src = m_asg.group(1), m_asg.group(2)
                if src not in defined_so_far:
                    valid_body = False
                    break
                continue
            m_def = re.match(r"^(var_\d+)\s*=\s*(.+);$", st)
            lhs, rhs = m_def.group(1), m_def.group(2)
            if lhs in acc_set:
                valid_body = False
                break
            rhs_vars = set(re.findall(r"\bvar_\d+\b", rhs))
            for rv in rhs_vars:
                if rv in acc_set:
                    if src_for_acc.get(rv) != lhs:
                        valid_body = False
                        break
                elif rv in defs and rv not in defined_so_far:
                    valid_body = False
                    break
            if not valid_body:
                break
            defined_so_far.add(lhs)

        if not valid_body:
            continue

        # Check no loop-local variable (ivar or defs keys) is referenced after the loop.
        after_loop = "\n".join(line.split("//", 1)[0] for line in exec_part[m.end() :].splitlines())
        local_vars = set(defs.keys()) | {ivar}
        if any(re.search(rf"\b{re.escape(lv)}\b", after_loop) for lv in local_vars):
            continue

        # Unconditionally broadcast reduced values across the block (prevents divergent SSA
        # branch conditions and eliminates LDS WAR hazards if nested in an outer loop).
        total_floats = sum(vdim for _, _, _, vdim in reductions)
        if total_floats <= 0 or total_floats > 64:
            continue
        lines: list[str] = [
            f"{ind}for (wp::int32 _coop_i_{lid} = ({start_expr}) + static_cast<wp::int32>(threadIdx.x); "
            f"_coop_i_{lid} < ({end_expr}); "
            f"_coop_i_{lid} += static_cast<wp::int32>(blockDim.x)) {{",
            f"{ind}    {ivar} = _coop_i_{lid};",
            body.rstrip("\n"),
            f"{ind}}}",
            f"{ind}{{",
        ]

        # Extract per-lane scalars and perform wave32 intra-wave shuffle reduction.
        slot_idx = 0
        slot_meta: list[tuple[str, str, int | None, str, int]] = []  # (rvar, acc, comp_or_None, op, slot)
        for acc, op, vkind, vdim in reductions:
            if vkind == "f32":
                rvar = f"_coop_r_{lid}_{slot_idx}"
                lines.append(f"{ind}    float {rvar} = {acc};")
                for off in (16, 8, 4, 2, 1):
                    lines.append(f"{ind}    {rvar} = wp::{op}({rvar}, __shfl_xor({rvar}, {off}, 32));")
                slot_meta.append((rvar, acc, None, op, slot_idx))
                slot_idx += 1
            else:
                for c in range(vdim):
                    rvar = f"_coop_r_{lid}_{slot_idx}"
                    lines.append(f"{ind}    float {rvar} = {acc}[{c}];")
                    for off in (16, 8, 4, 2, 1):
                        lines.append(f"{ind}    {rvar} = wp::{op}({rvar}, __shfl_xor({rvar}, {off}, 32));")
                    slot_meta.append((rvar, acc, c, op, slot_idx))
                    slot_idx += 1

        # Cross-wave reduction via tiny static LDS when blockDim.x > 32.
        lines.append(f"{ind}    if (blockDim.x > 32u) {{")
        lines.append(f"{ind}        __shared__ float _coop_lds_{lid}[8 * {total_floats}];")
        lines.append(f"{ind}        const unsigned int _coop_lane = threadIdx.x & 31u;")
        lines.append(f"{ind}        const unsigned int _coop_wave = threadIdx.x >> 5;")
        lines.append(f"{ind}        if (_coop_lane == 0u) {{")
        for rvar, _, _, _, sidx in slot_meta:
            lines.append(f"{ind}            _coop_lds_{lid}[_coop_wave * {total_floats} + {sidx}] = {rvar};")
        lines.append(f"{ind}        }}")
        lines.append(f"{ind}        __syncthreads();")
        lines.append(f"{ind}        if (threadIdx.x == 0u) {{")
        lines.append(f"{ind}            const unsigned int _coop_nw = blockDim.x >> 5;")
        lines.append(f"{ind}            for (unsigned int _w = 1u; _w < _coop_nw; ++_w) {{")
        for rvar, _, _, op, sidx in slot_meta:
            lines.append(f"{ind}                {rvar} = wp::{op}({rvar}, _coop_lds_{lid}[_w * {total_floats} + {sidx}]);")
        lines.append(f"{ind}            }}")
        for rvar, _, _, _, sidx in slot_meta:
            lines.append(f"{ind}            _coop_lds_{lid}[{sidx}] = {rvar};")
        lines.append(f"{ind}        }}")
        lines.append(f"{ind}        __syncthreads();")
        for rvar, _, _, _, sidx in slot_meta:
            lines.append(f"{ind}        {rvar} = _coop_lds_{lid}[{sidx}];")
        lines.append(f"{ind}        __syncthreads();")
        lines.append(f"{ind}    }}")

        for rvar, acc, comp, _, _ in slot_meta:
            if comp is None:
                lines.append(f"{ind}    {acc} = {rvar};")
            else:
                lines.append(f"{ind}    {acc}[{comp}] = {rvar};")
        lines.append(f"{ind}}}")

        rewritten_chunks.append((m.start(), m.end(), "\n".join(lines)))

    if not rewritten_chunks:
        return None

    # Splice rewritten loops into exec_part from back to front.
    new_exec = exec_part
    for start, end, repl in reversed(rewritten_chunks):
        new_exec = new_exec[:start] + repl + new_exec[end:]

    # Guard every standalone wp::array_store(...); statement with `if (threadIdx.x == 0u)`.
    new_exec = re.sub(
        r"^([ \t]*)(wp::array_store\([^;]+\);)$",
        r"\1if (threadIdx.x == 0u) { \2 }",
        new_exec,
        flags=re.M,
    )

    return decl_part + new_exec


def rewrite_1d_batched_gemv_wave32(adj, forward_body: str) -> str:
    """Coalesce 1D per-item batched 3D-tensor GEMV and contiguous vec-add loops across wave32.

    Matches:
      1. Nested loop:
           for i in range(n):
               acc = 0.0
               for j in range(n):
                   acc += M[tid, i, j] * x[base + j]
               y[base + i] = acc
         where M is a 3D float32 array and x, y are 1D float32 arrays. When all 32
         lanes in a wave32 are active, share a uniform `1 <= n <= 16`, have contiguous
         `tid = tid0 + lane` and `base = base0 + lane * n`, and M/x/y are C-contiguous,
         all 32 lanes cooperatively load x and 32-row tiles of M with 100% coalesced
         global loads into wave-private LDS, compute dot products from LDS, and write
         y with 100% coalesced global stores (32x fewer L1/L2 cache-line transactions).
      2. Contiguous 3-way add loop:
           for i in range(n):
               y[base + i] = y[base + i] + a[base + i] + b[base + i]
         coalesced across the 32 lanes in wave32 (zero LDS).
    """
    if os.environ.get("WARP_HIP_BATCHED_GEMV_WAVE32", "1") != "1":
        return forward_body
    if "__syncthreads" in forward_body or "wp::tile_" in forward_body:
        return forward_body

    # Map parameter emit names to (ndim, dtype) for 1D/3D float32 arrays.
    arr_info: dict[str, tuple[int, type]] = {}
    for a in adj.args:
        if matches_array_class(a.type, array):
            arr_info[a.emit()] = (a.type.ndim, a.type.dtype)

    # Identify tid_var from `var_X = builtin_tid1d();`
    m_tid = re.search(r"\b(var_\d+)\s*=\s*builtin_tid1d\(\);", forward_body)
    if not m_tid:
        return forward_body
    tid_var = m_tid.group(1)

    # Map constant zero variables.
    zero_vars = {v.emit() for v in adj.variables if v.constant in (0, 0.0)}

    # Strip `#line` lines from matching? No, allow optional `#line` / `//` comments between statements!
    opt_cmt = r"(?:[ \t]*(?://[^\n]*|#line[^\n]*)\n)*"

    gemv_pat = re.compile(
        rf"(?P<ind>[ \t]*)(?P<r1>var_\d+) = wp::range\((?P<n>var_\d+)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*start_for_(?P<l1>\d+):;\n"
        rf"{opt_cmt}"
        rf"[ \t]*if \(iter_cmp\((?P=r1)\) == 0\) goto end_for_(?P=l1);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<i>var_\d+) = wp::iter_next\((?P=r1)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<acc>var_\d+) = wp::float\((?P<zero>var_\d+)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<r2>var_\d+) = wp::range\((?P=n)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*start_for_(?P<l2>\d+):;\n"
        rf"{opt_cmt}"
        rf"[ \t]*if \(iter_cmp\((?P=r2)\) == 0\) goto end_for_(?P=l2);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<j>var_\d+) = wp::iter_next\((?P=r2)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<pm>var_\d+) = wp::address\((?P<M>var_\w+), {re.escape(tid_var)}, (?P=i), (?P=j)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<xj>var_\d+) = wp::add\((?P<base>var_\d+), (?P=j)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<px>var_\d+) = wp::address\((?P<X>var_\w+), (?P=xj)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<mv>var_\d+) = wp::load\((?P=pm), (?P=M), var_\d+\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<xv>var_\d+) = wp::load\((?P=px), (?P=X), var_\d+\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<prod>var_\d+) = wp::mul\((?P=mv), (?P=xv)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<acc_next>var_\d+) = wp::add\((?P=acc), (?P=prod)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*wp::assign\((?P=acc), (?P=acc_next)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*goto start_for_(?P=l2);\n"
        rf"{opt_cmt}"
        rf"[ \t]*end_for_(?P=l2):;\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<yi>var_\d+) = wp::add\((?P=base), (?P=i)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*wp::array_store\((?P<Y>var_\w+), (?P=yi), (?P=acc)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*goto start_for_(?P=l1);\n"
        rf"{opt_cmt}"
        rf"[ \t]*end_for_(?P=l1):;",
        re.M,
    )

    matched_any = False

    def _repl_gemv(m: re.Match) -> str:
        nonlocal matched_any
        M_name, X_name, Y_name = m.group("M"), m.group("X"), m.group("Y")
        if arr_info.get(M_name) != (3, wp_float32):
            return m.group(0)
        if arr_info.get(X_name) != (1, wp_float32) or arr_info.get(Y_name) != (1, wp_float32):
            return m.group(0)
        if m.group("zero") not in zero_vars:
            return m.group(0)
        matched_any = True
        ind = m.group("ind")
        n_var = m.group("n")
        base_var = m.group("base")
        orig = m.group(0)
        return (
            f"{ind}{{\n"
            f"{ind}    const int _g_n = {n_var};\n"
            f"{ind}    const int _g_b = {base_var};\n"
            f"{ind}    const bool _g_ok =\n"
            f"{ind}        (_g_n > 0)\n"
            f"{ind}        && ({tid_var} >= 0) && ({tid_var} < {M_name}.shape[0])\n"
            f"{ind}        && (_g_n <= {M_name}.shape[1]) && (_g_n <= {M_name}.shape[2])\n"
            f"{ind}        && (_g_b >= 0) && (_g_b + _g_n <= {X_name}.shape[0]) && (_g_b + _g_n <= {Y_name}.shape[0])\n"
            f"{ind}        && ({M_name}.strides[2] == 4) && (({M_name}.strides[1] & 3) == 0)\n"
            f"{ind}        && ({X_name}.strides[0] == 4) && ({Y_name}.strides[0] == 4);\n"
            f"{ind}    if (_g_ok) {{\n"
            f"{ind}        const int _g_n0 = __builtin_amdgcn_readfirstlane(_g_n);\n"
            f"{ind}        const int _un = (__ballot(_g_n == _g_n0) == __ballot(true)) ? _g_n0 : _g_n;\n"
            f"{ind}        const float* __restrict__ _gx = {X_name}.data + _g_b;\n"
            f"{ind}        const float* __restrict__ _gm = reinterpret_cast<const float*>(reinterpret_cast<const char*>({M_name}.data) + static_cast<size_t>({tid_var}) * static_cast<size_t>({M_name}.strides[0]));\n"
            f"{ind}        const int _s1 = {M_name}.strides[1] >> 2;\n"
            f"{ind}        float* __restrict__ _gy = {Y_name}.data + _g_b;\n"
            f"{ind}        int _i = 0;\n"
            f"{ind}        for (; _i + 3 < _un; _i += 4) {{\n"
            f"{ind}            const float* __restrict__ _r0 = _gm + _i * _s1;\n"
            f"{ind}            const float* __restrict__ _r1 = _r0 + _s1;\n"
            f"{ind}            const float* __restrict__ _r2 = _r1 + _s1;\n"
            f"{ind}            const float* __restrict__ _r3 = _r2 + _s1;\n"
            f"{ind}            float _a0 = 0.0f, _a1 = 0.0f, _a2 = 0.0f, _a3 = 0.0f;\n"
            f"{ind}            int _j = 0;\n"
            f"{ind}            for (; _j + 3 < _un; _j += 4) {{\n"
            f"{ind}                const float _x0 = _gx[_j + 0], _x1 = _gx[_j + 1], _x2 = _gx[_j + 2], _x3 = _gx[_j + 3];\n"
            f"{ind}                _a0 = __fmaf_rn(_r0[_j + 0], _x0, _a0); _a1 = __fmaf_rn(_r1[_j + 0], _x0, _a1); _a2 = __fmaf_rn(_r2[_j + 0], _x0, _a2); _a3 = __fmaf_rn(_r3[_j + 0], _x0, _a3);\n"
            f"{ind}                _a0 = __fmaf_rn(_r0[_j + 1], _x1, _a0); _a1 = __fmaf_rn(_r1[_j + 1], _x1, _a1); _a2 = __fmaf_rn(_r2[_j + 1], _x1, _a2); _a3 = __fmaf_rn(_r3[_j + 1], _x1, _a3);\n"
            f"{ind}                _a0 = __fmaf_rn(_r0[_j + 2], _x2, _a0); _a1 = __fmaf_rn(_r1[_j + 2], _x2, _a1); _a2 = __fmaf_rn(_r2[_j + 2], _x2, _a2); _a3 = __fmaf_rn(_r3[_j + 2], _x2, _a3);\n"
            f"{ind}                _a0 = __fmaf_rn(_r0[_j + 3], _x3, _a0); _a1 = __fmaf_rn(_r1[_j + 3], _x3, _a1); _a2 = __fmaf_rn(_r2[_j + 3], _x3, _a2); _a3 = __fmaf_rn(_r3[_j + 3], _x3, _a3);\n"
            f"{ind}            }}\n"
            f"{ind}            for (; _j < _un; ++_j) {{\n"
            f"{ind}                const float _xv = _gx[_j];\n"
            f"{ind}                _a0 = __fmaf_rn(_r0[_j], _xv, _a0);\n"
            f"{ind}                _a1 = __fmaf_rn(_r1[_j], _xv, _a1);\n"
            f"{ind}                _a2 = __fmaf_rn(_r2[_j], _xv, _a2);\n"
            f"{ind}                _a3 = __fmaf_rn(_r3[_j], _xv, _a3);\n"
            f"{ind}            }}\n"
            f"{ind}            _gy[_i + 0] = _a0;\n"
            f"{ind}            _gy[_i + 1] = _a1;\n"
            f"{ind}            _gy[_i + 2] = _a2;\n"
            f"{ind}            _gy[_i + 3] = _a3;\n"
            f"{ind}        }}\n"
            f"{ind}        for (; _i < _un; ++_i) {{\n"
            f"{ind}            const float* __restrict__ _r0 = _gm + _i * _s1;\n"
            f"{ind}            float _a0 = 0.0f;\n"
            f"{ind}            for (int _j = 0; _j < _un; ++_j) {{\n"
            f"{ind}                _a0 = __fmaf_rn(_r0[_j], _gx[_j], _a0);\n"
            f"{ind}            }}\n"
            f"{ind}            _gy[_i] = _a0;\n"
            f"{ind}        }}\n"
            f"{ind}    }} else {{\n"
            f"{orig}\n"
            f"{ind}    }}\n"
            f"{ind}}}"
        )

    from warp._src.types import float32 as wp_float32  # noqa: PLC0415
    from warp._src.types import int32 as wp_int32  # noqa: PLC0415

    # First try fusing (Loop 1: batched GEMV) + (Loop 2: conditional filter loop) + (Loop 3: y += a + b)
    # when Loop 2 has no matching elements for this thread, eliminating the intermediate write + read-back of y.
    m_gemv = gemv_pat.search(forward_body)
    if m_gemv is not None:
        M_name, X_name, Y_name = m_gemv.group("M"), m_gemv.group("X"), m_gemv.group("Y")
        n_var, base_var = m_gemv.group("n"), m_gemv.group("base")
        if (
            arr_info.get(M_name) == (3, wp_float32)
            and arr_info.get(X_name) == (1, wp_float32)
            and arr_info.get(Y_name) == (1, wp_float32)
            and m_gemv.group("zero") in zero_vars
        ):
            after_gemv = forward_body[m_gemv.end() :]
            filt_hdr_pat = re.compile(
                rf"\n{opt_cmt}"
                rf"[ \t]*(?P<rf>var_\d+) = wp::range\((?P<fs>var_\d+), (?P<fe>var_\d+)\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*start_for_(?P<lf>\d+):;\n"
                rf"{opt_cmt}"
                rf"[ \t]*if \(iter_cmp\((?P=rf)\) == 0\) goto end_for_(?P=lf);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<ji>var_\d+) = wp::iter_next\((?P=rf)\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<pk>var_\d+) = wp::address\((?P<K>var_\w+), (?P=ji)\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<kv>var_\d+) = wp::load\((?P=pk), (?P=K), var_\d+\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<kt>var_\d+) = wp::copy\((?P=kv)\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<eq1>var_\d+) = \((?P=kt) == (?P<c1>var_\d+)\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<cond>var_\d+) = (?P=eq1);\n"
                rf"{opt_cmt}"
                rf"[ \t]*if \(!(?P=cond)\) \{{\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P<eq2>var_\d+) = \((?P=kt) == (?P<c2>var_\d+)\);\n"
                rf"{opt_cmt}"
                rf"[ \t]*(?P=cond) = (?P=cond) \|\| (?P=eq2);\n"
                rf"{opt_cmt}"
                rf"[ \t]*\}}\n"
                rf"{opt_cmt}"
                rf"[ \t]*if \((?P=cond)\) \{{",
                re.M,
            )
            m_fh = filt_hdr_pat.match(after_gemv)
            if m_fh is not None and arr_info.get(m_fh.group("K")) == (1, wp_int32):
                lf_id = m_fh.group("lf")
                m_fend = re.search(rf"^[ \t]*end_for_{lf_id}:;", after_gemv[m_fh.end() :], re.M)
                if m_fend is not None:
                    filt_end_pos = m_fh.end() + m_fend.end()
                    loop2_src = after_gemv[:filt_end_pos]
                    after_loop2 = after_gemv[filt_end_pos:]
                    add3_same_pat = re.compile(
                        rf"\n{opt_cmt}"
                        rf"[ \t]*(?P<r1>var_\d+) = wp::range\({re.escape(n_var)}\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*start_for_(?P<l1>\d+):;\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*if \(iter_cmp\((?P=r1)\) == 0\) goto end_for_(?P=l1);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<i>var_\d+) = wp::iter_next\((?P=r1)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<idx1>var_\d+) = wp::add\({re.escape(base_var)}, (?P=i)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<p1>var_\d+) = wp::address\({re.escape(Y_name)}, (?P=idx1)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<idx2>var_\d+) = wp::add\({re.escape(base_var)}, (?P=i)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<p2>var_\d+) = wp::address\((?P<A>var_\w+), (?P=idx2)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<v1>var_\d+) = wp::load\((?P=p1), {re.escape(Y_name)}, var_\d+\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<v2>var_\d+) = wp::load\((?P=p2), (?P=A), var_\d+\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<s1>var_\d+) = wp::add\((?P=v1), (?P=v2)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<idx3>var_\d+) = wp::add\({re.escape(base_var)}, (?P=i)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<p3>var_\d+) = wp::address\((?P<B>var_\w+), (?P=idx3)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<v3>var_\d+) = wp::load\((?P=p3), (?P=B), var_\d+\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<s2>var_\d+) = wp::add\((?P=s1), (?P=v3)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*(?P<idx4>var_\d+) = wp::add\({re.escape(base_var)}, (?P=i)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*wp::array_store\({re.escape(Y_name)}, (?P=idx4), (?P=s2)\);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*goto start_for_(?P=l1);\n"
                        rf"{opt_cmt}"
                        rf"[ \t]*end_for_(?P=l1):;",
                        re.M,
                    )
                    m_a3 = add3_same_pat.match(after_loop2)
                    if (
                        m_a3 is not None
                        and arr_info.get(m_a3.group("A")) == (1, wp_float32)
                        and arr_info.get(m_a3.group("B")) == (1, wp_float32)
                    ):
                        A_name, B_name = m_a3.group("A"), m_a3.group("B")
                        K_name = m_fh.group("K")
                        fs_var, fe_var = m_fh.group("fs"), m_fh.group("fe")
                        c1_var, c2_var = m_fh.group("c1"), m_fh.group("c2")
                        ind = m_gemv.group("ind")
                        orig_3 = forward_body[m_gemv.start() : m_gemv.end() + filt_end_pos + m_a3.end()]
                        def _unrolled_case(n_fixed: int) -> str:
                            out_l = [
                                f"{ind}        case {n_fixed}: {{",
                                f"{ind}            float _xv[{n_fixed}];",
                                f"{ind}            #pragma unroll",
                                f"{ind}            for (int _j = 0; _j < {n_fixed}; ++_j) _xv[_j] = _gx[_j];",
                                f"{ind}            #pragma unroll",
                                f"{ind}            for (int _i = 0; _i < {n_fixed}; ++_i) {{",
                                f"{ind}                const float* __restrict__ _r = _gm + _i * _s1;",
                                f"{ind}                float _a0 = _ga[_i];",
                                f"{ind}                float _a1 = _gb[_i];",
                            ]
                            for jj in range(0, n_fixed - 1, 2):
                                out_l.append(
                                    f"{ind}                _a0 = __fmaf_rn(_r[{jj}], _xv[{jj}], _a0); _a1 = __fmaf_rn(_r[{jj + 1}], _xv[{jj + 1}], _a1);"
                                )
                            if n_fixed & 1:
                                out_l.append(
                                    f"{ind}                _a0 = __fmaf_rn(_r[{n_fixed - 1}], _xv[{n_fixed - 1}], _a0);"
                                )
                            out_l.extend([
                                f"{ind}                _gy[_i] = _a0 + _a1;",
                                f"{ind}            }}",
                                f"{ind}            break;",
                                f"{ind}        }}",
                            ])
                            return "\n".join(out_l)

                        unrolled_cases = "\n".join(_unrolled_case(k) for k in (6, 7, 8, 9, 10, 12))
                        fused = (
                            f"{ind}{{\n"
                            f"{ind}    const int _g_n = {n_var};\n"
                            f"{ind}    const int _g_b = {base_var};\n"
                            f"{ind}    const int _f_s = {fs_var}, _f_e = {fe_var};\n"
                            f"{ind}    bool _f_ok = (_g_n > 0)\n"
                            f"{ind}        && ({tid_var} >= 0) && ({tid_var} < {M_name}.shape[0])\n"
                            f"{ind}        && (_g_n <= {M_name}.shape[1]) && (_g_n <= {M_name}.shape[2])\n"
                            f"{ind}        && (_g_b >= 0) && (_g_b + _g_n <= {X_name}.shape[0]) && (_g_b + _g_n <= {Y_name}.shape[0])\n"
                            f"{ind}        && (_g_b + _g_n <= {A_name}.shape[0]) && (_g_b + _g_n <= {B_name}.shape[0])\n"
                            f"{ind}        && ({M_name}.strides[2] == 4) && (({M_name}.strides[1] & 3) == 0)\n"
                            f"{ind}        && ({X_name}.strides[0] == 4) && ({Y_name}.strides[0] == 4)\n"
                            f"{ind}        && ({A_name}.strides[0] == 4) && ({B_name}.strides[0] == 4)\n"
                            f"{ind}        && ({K_name}.strides[0] == 4) && (_f_s >= 0) && (_f_e <= {K_name}.shape[0]);\n"
                            f"{ind}    const unsigned long long _g_act = __ballot(true);\n"
                            f"{ind}    if (_f_ok) {{\n"
                            f"{ind}        const int _fc1 = {c1_var}, _fc2 = {c2_var};\n"
                            f"{ind}        const int* __restrict__ _gk = {K_name}.data;\n"
                            f"{ind}        const int _fl = _f_e - _f_s;\n"
                            f"{ind}        const int _fl0 = __builtin_amdgcn_readfirstlane(_fl);\n"
                            f"{ind}        const int _fs0 = __builtin_amdgcn_readfirstlane(_f_s);\n"
                            f"{ind}        const unsigned int _g_lane = threadIdx.x & 31u;\n"
                            f"{ind}        if ((_g_act == 0xffffffffULL) && (_fl0 >= 0) && (__ballot((_fl == _fl0) && (_f_s == _fs0 + (int)_g_lane * _fl0)) == 0xffffffffULL)) {{\n"
                            f"{ind}            const int _f_tot = 32 * _fl0;\n"
                            f"{ind}            const int* __restrict__ _gk0 = _gk + _fs0;\n"
                            f"{ind}            bool _hit = false;\n"
                            f"{ind}            for (int _k = (int)_g_lane; _k < _f_tot; _k += 32) {{\n"
                            f"{ind}                const int _kv = _gk0[_k];\n"
                            f"{ind}                _hit = _hit || (_kv == _fc1) || (_kv == _fc2);\n"
                            f"{ind}            }}\n"
                            f"{ind}            if (__ballot(_hit) != 0ULL) {{\n"
                            f"{ind}                for (int _k = 0; _k < _fl0; ++_k) {{\n"
                            f"{ind}                    const int _kv = _gk[_f_s + _k];\n"
                            f"{ind}                    if (_kv == _fc1 || _kv == _fc2) {{ _f_ok = false; break; }}\n"
                            f"{ind}                }}\n"
                            f"{ind}            }}\n"
                            f"{ind}        }} else {{\n"
                            f"{ind}            const int _ufl = (__ballot(_fl == _fl0) == _g_act) ? _fl0 : _fl;\n"
                            f"{ind}            for (int _k = 0; _k < _ufl; ++_k) {{\n"
                            f"{ind}                const int _kv = _gk[_f_s + _k];\n"
                            f"{ind}                if (_kv == _fc1 || _kv == _fc2) {{ _f_ok = false; break; }}\n"
                            f"{ind}            }}\n"
                            f"{ind}        }}\n"
                            f"{ind}    }}\n"
                            f"{ind}    if (_f_ok) {{\n"
                            f"{ind}        const int _g_n0 = __builtin_amdgcn_readfirstlane(_g_n);\n"
                            f"{ind}        const int _un = (__ballot(_g_n == _g_n0) == __ballot(true)) ? _g_n0 : _g_n;\n"
                            f"{ind}        const float* __restrict__ _gx = {X_name}.data + _g_b;\n"
                            f"{ind}        const float* __restrict__ _ga = {A_name}.data + _g_b;\n"
                            f"{ind}        const float* __restrict__ _gb = {B_name}.data + _g_b;\n"
                            f"{ind}        const float* __restrict__ _gm = reinterpret_cast<const float*>(reinterpret_cast<const char*>({M_name}.data) + static_cast<size_t>({tid_var}) * static_cast<size_t>({M_name}.strides[0]));\n"
                            f"{ind}        const int _s1 = {M_name}.strides[1] >> 2;\n"
                            f"{ind}        float* __restrict__ _gy = {Y_name}.data + _g_b;\n"
                            f"{ind}        switch (_un) {{\n"
                            f"{unrolled_cases}\n"
                            f"{ind}        default: {{\n"
                            f"{ind}            int _i = 0;\n"
                            f"{ind}            for (; _i + 3 < _un; _i += 4) {{\n"
                            f"{ind}                const float* __restrict__ _r0 = _gm + _i * _s1;\n"
                            f"{ind}                const float* __restrict__ _r1 = _r0 + _s1;\n"
                            f"{ind}                const float* __restrict__ _r2 = _r1 + _s1;\n"
                            f"{ind}                const float* __restrict__ _r3 = _r2 + _s1;\n"
                            f"{ind}                float _a0 = 0.0f, _a1 = 0.0f, _a2 = 0.0f, _a3 = 0.0f;\n"
                            f"{ind}                int _j = 0;\n"
                            f"{ind}                for (; _j + 3 < _un; _j += 4) {{\n"
                            f"{ind}                    const float _x0 = _gx[_j + 0], _x1 = _gx[_j + 1], _x2 = _gx[_j + 2], _x3 = _gx[_j + 3];\n"
                            f"{ind}                    _a0 = __fmaf_rn(_r0[_j + 0], _x0, _a0); _a1 = __fmaf_rn(_r1[_j + 0], _x0, _a1); _a2 = __fmaf_rn(_r2[_j + 0], _x0, _a2); _a3 = __fmaf_rn(_r3[_j + 0], _x0, _a3);\n"
                            f"{ind}                    _a0 = __fmaf_rn(_r0[_j + 1], _x1, _a0); _a1 = __fmaf_rn(_r1[_j + 1], _x1, _a1); _a2 = __fmaf_rn(_r2[_j + 1], _x1, _a2); _a3 = __fmaf_rn(_r3[_j + 1], _x1, _a3);\n"
                            f"{ind}                    _a0 = __fmaf_rn(_r0[_j + 2], _x2, _a0); _a1 = __fmaf_rn(_r1[_j + 2], _x2, _a1); _a2 = __fmaf_rn(_r2[_j + 2], _x2, _a2); _a3 = __fmaf_rn(_r3[_j + 2], _x2, _a3);\n"
                            f"{ind}                    _a0 = __fmaf_rn(_r0[_j + 3], _x3, _a0); _a1 = __fmaf_rn(_r1[_j + 3], _x3, _a1); _a2 = __fmaf_rn(_r2[_j + 3], _x3, _a2); _a3 = __fmaf_rn(_r3[_j + 3], _x3, _a3);\n"
                            f"{ind}                }}\n"
                            f"{ind}                for (; _j < _un; ++_j) {{\n"
                            f"{ind}                    const float _xv = _gx[_j];\n"
                            f"{ind}                    _a0 = __fmaf_rn(_r0[_j], _xv, _a0); _a1 = __fmaf_rn(_r1[_j], _xv, _a1); _a2 = __fmaf_rn(_r2[_j], _xv, _a2); _a3 = __fmaf_rn(_r3[_j], _xv, _a3);\n"
                            f"{ind}                }}\n"
                            f"{ind}                _gy[_i + 0] = (_a0 + _ga[_i + 0]) + _gb[_i + 0];\n"
                            f"{ind}                _gy[_i + 1] = (_a1 + _ga[_i + 1]) + _gb[_i + 1];\n"
                            f"{ind}                _gy[_i + 2] = (_a2 + _ga[_i + 2]) + _gb[_i + 2];\n"
                            f"{ind}                _gy[_i + 3] = (_a3 + _ga[_i + 3]) + _gb[_i + 3];\n"
                            f"{ind}            }}\n"
                            f"{ind}            for (; _i < _un; ++_i) {{\n"
                            f"{ind}                const float* __restrict__ _r0 = _gm + _i * _s1;\n"
                            f"{ind}                float _a0 = 0.0f;\n"
                            f"{ind}                for (int _j = 0; _j < _un; ++_j) {{\n"
                            f"{ind}                    _a0 = __fmaf_rn(_r0[_j], _gx[_j], _a0);\n"
                            f"{ind}                }}\n"
                            f"{ind}                _gy[_i] = (_a0 + _ga[_i]) + _gb[_i];\n"
                            f"{ind}            }}\n"
                            f"{ind}            break;\n"
                            f"{ind}        }}\n"
                            f"{ind}        }}\n"
                            f"{ind}    }} else {{\n"
                            f"{orig_3}\n"
                            f"{ind}    }}\n"
                            f"{ind}}}"
                        )
                        return forward_body[: m_gemv.start()] + fused + forward_body[m_gemv.end() + filt_end_pos + m_a3.end() :]

    out = gemv_pat.sub(_repl_gemv, forward_body)
    if not matched_any:
        return forward_body

    # Also coalesce contiguous `y[base + i] = y[base + i] + a[base + i] + b[base + i]` loops in the same kernel.
    add3_pat = re.compile(
        rf"(?P<ind>[ \t]*)(?P<r1>var_\d+) = wp::range\((?P<n>var_\d+)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*start_for_(?P<l1>\d+):;\n"
        rf"{opt_cmt}"
        rf"[ \t]*if \(iter_cmp\((?P=r1)\) == 0\) goto end_for_(?P=l1);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<i>var_\d+) = wp::iter_next\((?P=r1)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<idx1>var_\d+) = wp::add\((?P<base>var_\d+), (?P=i)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<p1>var_\d+) = wp::address\((?P<Y>var_\w+), (?P=idx1)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<idx2>var_\d+) = wp::add\((?P=base), (?P=i)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<p2>var_\d+) = wp::address\((?P<A>var_\w+), (?P=idx2)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<v1>var_\d+) = wp::load\((?P=p1), (?P=Y), var_\d+\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<v2>var_\d+) = wp::load\((?P=p2), (?P=A), var_\d+\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<s1>var_\d+) = wp::add\((?P=v1), (?P=v2)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<idx3>var_\d+) = wp::add\((?P=base), (?P=i)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<p3>var_\d+) = wp::address\((?P<B>var_\w+), (?P=idx3)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<v3>var_\d+) = wp::load\((?P=p3), (?P=B), var_\d+\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<s2>var_\d+) = wp::add\((?P=s1), (?P=v3)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*(?P<idx4>var_\d+) = wp::add\((?P=base), (?P=i)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*wp::array_store\((?P=Y), (?P=idx4), (?P=s2)\);\n"
        rf"{opt_cmt}"
        rf"[ \t]*goto start_for_(?P=l1);\n"
        rf"{opt_cmt}"
        rf"[ \t]*end_for_(?P=l1):;",
        re.M,
    )

    def _repl_add3(m: re.Match) -> str:
        Y_name, A_name, B_name = m.group("Y"), m.group("A"), m.group("B")
        if (
            arr_info.get(Y_name) != (1, wp_float32)
            or arr_info.get(A_name) != (1, wp_float32)
            or arr_info.get(B_name) != (1, wp_float32)
        ):
            return m.group(0)
        ind = m.group("ind")
        n_var = m.group("n")
        base_var = m.group("base")
        orig = m.group(0)
        return (
            f"{ind}{{\n"
            f"{ind}    const unsigned int _a_lane = threadIdx.x & 31u;\n"
            f"{ind}    const int _a_n = {n_var};\n"
            f"{ind}    const int _a_n0 = __shfl(_a_n, 0, 32);\n"
            f"{ind}    const int _a_b0 = __shfl({base_var}, 0, 32);\n"
            f"{ind}    const bool _a_ok =\n"
            f"{ind}        (__ballot(true) == 0xffffffffULL)\n"
            f"{ind}        && (_a_n0 > 0)\n"
            f"{ind}        && ({Y_name}.strides[0] == 4) && ({A_name}.strides[0] == 4) && ({B_name}.strides[0] == 4)\n"
            f"{ind}        && (__ballot((_a_n == _a_n0) && ({base_var} == _a_b0 + (int)_a_lane * _a_n0)) == 0xffffffffULL);\n"
            f"{ind}    if (_a_ok) {{\n"
            f"{ind}        const int _a_tot = 32 * _a_n0;\n"
            f"{ind}        float* __restrict__ _ay = {Y_name}.data + _a_b0;\n"
            f"{ind}        const float* __restrict__ _aa = {A_name}.data + _a_b0;\n"
            f"{ind}        const float* __restrict__ _ab = {B_name}.data + _a_b0;\n"
            f"{ind}        for (int _k = (int)_a_lane; _k < _a_tot; _k += 32) {{\n"
            f"{ind}            _ay[_k] = _ay[_k] + _aa[_k] + _ab[_k];\n"
            f"{ind}        }}\n"
            f"{ind}    }} else {{\n"
            f"{orig}\n"
            f"{ind}    }}\n"
            f"{ind}}}"
        )

    return add3_pat.sub(_repl_add3, out)
