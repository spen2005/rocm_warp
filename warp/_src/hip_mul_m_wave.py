# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct-pointer 32-bit tid gfx1201 sibling for 2D (nworld, nv) sparse CSR gather matvec."""

from __future__ import annotations

import re

from warp._src.hip_linesearch_efc import _strip_cpp_line_comments
from warp._src.types import array, bool as wp_bool, float32, int32, is_array, is_struct, matches_array_class, uint64


def _has_unsupported_param(adj) -> bool:
    for arg in adj.args:
        if is_struct(arg.type):
            return True
        if is_array(arg.type):
            if not matches_array_class(arg.type, array) or is_struct(arg.type.dtype):
                return True
    return False


def _match_mul_m_body(adj, forward_body: str):
    """Match a 2D (nworld, nv) sparse CSR gather matvec kernel body.

    Matches:
        worldid, dofid = wp.tid()
        [if skip[worldid]: return]
        acc = 0.0
        start = rowadr[dofid]
        end = rowadr[dofid + 1]
        for k in range(start, end):
            col, madr = unpack(entry[k])
            acc += M_in[worldid, madr] * vec[worldid, col]
        res[worldid, dofid] = acc
    """
    code = _strip_cpp_line_comments(forward_body)

    # Split primal declarations from executable body.
    fwd_marker = "// forward"
    idx = forward_body.find(fwd_marker)
    if idx < 0:
        return None
    decl_code = _strip_cpp_line_comments(forward_body[:idx])
    exec_code = _strip_cpp_line_comments(forward_body[idx + len(fwd_marker) :])

    const_ints = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*(-?\d+)\s*;", decl_code)
    }
    const_zero_floats = set(re.findall(r"\bconst\s+wp::float32\s+(var_\d+)\s*=\s*0\.0f?\s*;", decl_code))

    # Map emitted arg names -> (arg_idx, ndim, dtype).
    arg_info: dict[str, tuple[int, int, object]] = {}
    for i, arg in enumerate(adj.args):
        if matches_array_class(arg.type, array):
            arg_info[f"var_{arg.label}"] = (i, arg.type.ndim, arg.type.dtype)

    # Collapse whitespace/preprocessor directives in exec_code into clean lines.
    lines = []
    for raw in exec_code.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
    flat = "\n".join(lines)

    # Match the full executable body from start to end to guarantee no extra side effects.
    pattern = re.compile(
        r"^builtin_tid2d\((?P<w>var_\d+),\s*(?P<dof>var_\d+)\);\n"
        r"(?:"
        r"(?P<skip_ptr>var_\d+)\s*=\s*wp::address\((?P<skip>var_[a-zA-Z0-9_]+),\s*(?P=w)\);\n"
        r"(?P<skip_val>var_\d+)\s*=\s*wp::load\((?P=skip_ptr),\s*(?P=skip),\s*var_\d+\);\n"
        r"if\s*\((?P=skip_val)\)\s*\{\n"
        r"return;\n"
        r"\}\n"
        r"(?:var_\d+\s*=\s*wp::load\((?P=skip_ptr),\s*(?P=skip),\s*var_\d+\);\n)?"
        r")?"
        r"(?P<acc>var_\d+)\s*=\s*wp::float\((?P<zero>var_\d+)\);\n"
        r"(?P<s_ptr>var_\d+)\s*=\s*wp::address\((?P<rowadr>var_[a-zA-Z0-9_]+),\s*(?P=dof)\);\n"
        r"(?P<s_ld>var_\d+)\s*=\s*wp::load\((?P=s_ptr),\s*(?P=rowadr),\s*var_\d+\);\n"
        r"(?P<start>var_\d+)\s*=\s*wp::copy\((?P=s_ld)\);\n"
        r"(?P<dof1>var_\d+)\s*=\s*wp::add\((?P=dof),\s*(?P<one>var_\d+)\);\n"
        r"(?P<e_ptr>var_\d+)\s*=\s*wp::address\((?P=rowadr),\s*(?P=dof1)\);\n"
        r"(?P<e_ld>var_\d+)\s*=\s*wp::load\((?P=e_ptr),\s*(?P=rowadr),\s*var_\d+\);\n"
        r"(?P<end>var_\d+)\s*=\s*wp::copy\((?P=e_ld)\);\n"
        r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P=start),\s*(?P=end)\);\n"
        r"while\s*\(wp::iter_cmp\((?P=rng)\)\)\s*\{\n"
        r"(?P<k>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);\n"
        r"(?P<ent_ptr>var_\d+)\s*=\s*wp::address\((?P<entry>var_[a-zA-Z0-9_]+),\s*(?P=k)\);\n"
        r"(?P<ent_val>var_\d+)\s*=\s*wp::load\((?P=ent_ptr),\s*(?P=entry),\s*var_\d+\);\n"
        r"(?P<unpack_fn>[a-zA-Z_][a-zA-Z0-9_]*)\((?P=ent_val),\s*(?P<col>var_\d+),\s*(?P<madr>var_\d+)\);\n"
        r"(?P<m_ptr>var_\d+)\s*=\s*wp::address\((?P<m_arr>var_[a-zA-Z0-9_]+),\s*(?P=w),\s*(?P=madr)\);\n"
        r"(?P<v_ptr>var_\d+)\s*=\s*wp::address\((?P<vec_arr>var_[a-zA-Z0-9_]+),\s*(?P=w),\s*(?P=col)\);\n"
        r"(?P<m_ld>var_\d+)\s*=\s*wp::load\((?P=m_ptr),\s*(?P=m_arr),\s*var_\d+\);\n"
        r"(?P<v_ld>var_\d+)\s*=\s*wp::load\((?P=v_ptr),\s*(?P=vec_arr),\s*var_\d+\);\n"
        r"(?P<prod>var_\d+)\s*=\s*wp::mul\((?P=m_ld),\s*(?P=v_ld)\);\n"
        r"(?P<sum>var_\d+)\s*=\s*wp::add\((?P=acc),\s*(?P=prod)\);\n"
        r"wp::assign\((?P=acc),\s*(?P=sum)\);\n"
        r"\}\n"
        r"wp::array_store\((?P<res_arr>var_[a-zA-Z0-9_]+),\s*(?P=w),\s*(?P=dof),\s*(?P=acc)\);$"
    )
    m = pattern.match(flat)
    if m is None:
        return None

    if m.group("zero") not in const_zero_floats:
        return None
    if const_ints.get(m.group("one")) != 1:
        return None

    rowadr_name = m.group("rowadr")
    entry_name = m.group("entry")
    m_name = m.group("m_arr")
    vec_name = m.group("vec_arr")
    res_name = m.group("res_arr")
    skip_name = m.group("skip")
    unpack_fn = m.group("unpack_fn")

    for name, req_ndim, req_dtype in (
        (rowadr_name, 1, int32),
        (entry_name, 1, uint64),
        (m_name, 2, float32),
        (vec_name, 2, float32),
        (res_name, 2, float32),
    ):
        info = arg_info.get(name)
        if info is None or info[1] != req_ndim or info[2] != req_dtype:
            return None

    skip_idx = None
    if skip_name is not None:
        sinfo = arg_info.get(skip_name)
        if sinfo is None or sinfo[1] != 1 or sinfo[2] != wp_bool:
            return None
        skip_idx = sinfo[0]

    # Verify the unpack helper takes a single uint64 and returns two int32s (no array side effects).
    if re.search(rf"\bwp::int32\s+{re.escape(m.group('col'))}\s*;", decl_code) is None:
        return None
    if re.search(rf"\bwp::int32\s+{re.escape(m.group('madr'))}\s*;", decl_code) is None:
        return None

    return {
        "rowadr_name": rowadr_name,
        "entry_name": entry_name,
        "m_name": m_name,
        "vec_name": vec_name,
        "res_name": res_name,
        "skip_name": skip_name,
        "unpack_fn": unpack_fn,
        "meta": {
            "role": "mul_m_sparse",
            "rowadr_idx": arg_info[rowadr_name][0],
            "entry_idx": arg_info[entry_name][0],
            "m_idx": arg_info[m_name][0],
            "vec_idx": arg_info[vec_name][0],
            "res_idx": arg_info[res_name][0],
            "skip_idx": skip_idx,
            "num_args": len(adj.args),
            "kernel_dim": 2,
        },
    }


def project_mul_m_wave(adj, options, forward_body: str, forward_name: str, forward_args: str):
    """Emit a gfx1201 block_dim=128 wave32-per-world sibling for 2D (nworld, nv<=64) sparse CSR matvec."""
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or adj.kernel_dim != 2
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or _has_unsupported_param(adj)
    ):
        return None

    matched = _match_mul_m_body(adj, forward_body)
    if matched is None:
        return None

    mw_name = forward_name + "_mul_m_wave"
    skip_stmt = ""
    if matched["skip_name"] is not None:
        skip_stmt = f"    if ({matched['skip_name']}.data[worldid]) return;\n"

    rowadr_var = matched["rowadr_name"]
    entry_var = matched["entry_name"]
    m_var = matched["m_name"]
    vec_var = matched["vec_name"]
    res_var = matched["res_name"]
    unpack_fn = matched["unpack_fn"]

    kernel_src = f"""
extern "C" __launch_bounds__(256) __global__ void {mw_name}(
    {forward_args})
{{
    const unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    const unsigned int nv = static_cast<unsigned int>(dim.shape[1]);
    const unsigned int total = static_cast<unsigned int>(dim.shape[0]) * nv;
    if (idx >= total) return;
    const unsigned int worldid = idx / nv;
    const unsigned int dofid = idx - worldid * nv;
{skip_stmt}
    const size_t vec_s0 = static_cast<size_t>({vec_var}.strides[0] >> 2);
    const size_t m_s0 = static_cast<size_t>({m_var}.strides[0] >> 2);
    const size_t res_s0 = static_cast<size_t>({res_var}.strides[0] >> 2);
    const float* __restrict__ vec_row = {vec_var}.data + static_cast<size_t>(worldid) * vec_s0;
    const float* __restrict__ m_row = {m_var}.data + static_cast<size_t>(worldid) * m_s0;
    float* __restrict__ res_row = {res_var}.data + static_cast<size_t>(worldid) * res_s0;
    const wp::int32* __restrict__ rowadr = {rowadr_var}.data;
    const wp::uint64* __restrict__ entries = {entry_var}.data;

    const int start = rowadr[dofid];
    const int end = rowadr[dofid + 1];
    float acc = 0.0f;
    #pragma clang loop unroll_count(4)
    for (int k = start; k < end; ++k) {{
        wp::int32 col = 0;
        wp::int32 madr = 0;
        {unpack_fn}(entries[k], col, madr);
        acc += m_row[madr] * vec_row[col];
    }}
    res_row[dofid] = acc;
}}
"""
    return mw_name, kernel_src, matched["meta"]
