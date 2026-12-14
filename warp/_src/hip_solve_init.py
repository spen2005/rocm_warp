# SPDX-License-Identifier: Apache-2.0
"""Compiler metadata and sibling emission for gfx1201 Pass 11c: fuse _inertia_scale + _solve_init_efc (+ nsolving fill)."""

from __future__ import annotations

import ast
import builtins
import os

import warp.config
from warp._src.hip_muljac_efc import (
    _FoldStatic,
    _arg_byte_sizes,
    _clone_ast,
    _eligible_common,
    _extract_tid2d_names,
    _is_float_const,
    _is_int_const,
    _is_wp_call,
    _match_1d_sub,
    _match_2d_sub,
    _resolve_const,
    _strip_docstring,
)
from warp._src.types import array, bool as wp_bool, float32, int32, matches_array_class


def _extract_tid1d_name(adj, stmt: ast.stmt) -> str | None:
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and _is_wp_call(adj, stmt.value, "tid")
        and not stmt.value.args
        and not stmt.value.keywords
    ):
        return None
    return stmt.targets[0].id


def match_solve_init_efc(adj, options):
    """Match a 1D kernel that zeroes one int32, one float32, and one bool 1D array at worldid = wp.tid()."""
    if (
        os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") == "0"
        or not _eligible_common(adj, options)
        or adj.kernel_dim != 1
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 4:
        return None

    w_name = _extract_tid1d_name(adj, body[0])
    if w_name is None:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    niter_idx = None
    sdot_idx = None
    done_idx = None

    for stmt in body[1:]:
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Subscript)
            and isinstance(stmt.targets[0].value, ast.Name)
            and stmt.targets[0].value.id in arg_map
            and isinstance(stmt.targets[0].slice, ast.Name)
            and stmt.targets[0].slice.id == w_name
        ):
            return None
        ai, at = arg_map[stmt.targets[0].value.id]
        if not matches_array_class(at, array) or at.ndim != 1:
            return None
        val = stmt.value
        if at.dtype == int32 and _is_int_const(val, 0):
            if niter_idx is not None:
                return None
            niter_idx = ai
        elif at.dtype == float32 and _is_float_const(val, 0.0):
            if sdot_idx is not None:
                return None
            sdot_idx = ai
        elif at.dtype == wp_bool and isinstance(val, ast.Constant) and val.value is False:
            if done_idx is not None:
                return None
            done_idx = ai
        else:
            return None

    if niter_idx is None or sdot_idx is None or done_idx is None:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None
    return {
        "role": "solve_init_efc",
        "niter_idx": niter_idx,
        "sdot_idx": sdot_idx,
        "done_idx": done_idx,
        "num_args": len(adj.args),
        "arg_sizes": arg_sizes,
        "kernel_dim": 1,
    }


def match_solve_init_dof(adj, options):
    """Match 2D _solve_init_dof(warmstart=True, sparse=True, run_qacc_smooth=True)."""
    if (
        os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") == "0"
        or not _eligible_common(adj, options)
        or adj.kernel_dim != 2
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 3:
        return None

    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, d_name = tid_names
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # 1. if nefc_in[worldid] > 0: qacc_out[w,d] = qwarm[w,d] else: qacc_out[w,d] = qsmooth[w,d]
    s1 = body[1]
    if not (
        isinstance(s1, ast.If)
        and isinstance(s1.test, ast.Compare)
        and len(s1.test.ops) == 1
        and isinstance(s1.test.ops[0], ast.Gt)
        and len(s1.test.comparators) == 1
        and _is_int_const(s1.test.comparators[0], 0)
        and len(s1.body) == 1
        and len(s1.orelse) == 1
    ):
        return None
    nefc_idx = _match_1d_sub(s1.test.left, w_name, arg_map, int32)
    if nefc_idx is None:
        return None
    b1, e1 = s1.body[0], s1.orelse[0]
    if not (
        isinstance(b1, ast.Assign)
        and len(b1.targets) == 1
        and isinstance(e1, ast.Assign)
        and len(e1.targets) == 1
    ):
        return None
    qacc_idx = _match_2d_sub(b1.targets[0], w_name, d_name, arg_map, float32)
    qacc_idx2 = _match_2d_sub(e1.targets[0], w_name, d_name, arg_map, float32)
    qwarm_idx = _match_2d_sub(b1.value, w_name, d_name, arg_map, float32)
    qsmooth_idx = _match_2d_sub(e1.value, w_name, d_name, arg_map, float32)
    if qacc_idx is None or qacc_idx != qacc_idx2 or qwarm_idx is None or qsmooth_idx is None:
        return None

    # 2. if nefc_in[worldid] == 0: qfrc_constraint_out[w,d] = 0.0
    s2 = body[2]
    if not (
        isinstance(s2, ast.If)
        and not s2.orelse
        and isinstance(s2.test, ast.Compare)
        and len(s2.test.ops) == 1
        and isinstance(s2.test.ops[0], ast.Eq)
        and len(s2.test.comparators) == 1
        and _is_int_const(s2.test.comparators[0], 0)
        and len(s2.body) == 1
    ):
        return None
    if _match_1d_sub(s2.test.left, w_name, arg_map, int32) != nefc_idx:
        return None
    b2 = s2.body[0]
    if not (isinstance(b2, ast.Assign) and len(b2.targets) == 1 and _is_float_const(b2.value, 0.0)):
        return None
    qfrc_idx = _match_2d_sub(b2.targets[0], w_name, d_name, arg_map, float32)
    if qfrc_idx is None:
        return None

    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None
    return {
        "role": "solve_init_dof",
        "nefc_idx": nefc_idx,
        "qwarm_idx": qwarm_idx,
        "qsmooth_idx": qsmooth_idx,
        "qacc_idx": qacc_idx,
        "qfrc_idx": qfrc_idx,
        "num_args": len(adj.args),
        "arg_sizes": arg_sizes,
        "kernel_dim": 2,
    }


def project_inertia_scale_init_efc(adj, options, forward_name: str, forward_args: str):
    """Match a 1D per-world diagonal trace reduction and emit a fused sibling for Pass 11c."""
    if (
        os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") == "0"
        or not _eligible_common(adj, options)
        or adj.kernel_dim != 1
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 4:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    w_name = _extract_tid1d_name(adj, body[0])
    if w_name is None:
        return None

    # 1. trace = float(0.0)
    if not (isinstance(body[1], ast.Assign) and len(body[1].targets) == 1 and isinstance(body[1].targets[0], ast.Name)):
        return None
    tr_name = body[1].targets[0].id
    if not (
        isinstance(body[1].value, ast.Call)
        and isinstance(body[1].value.func, ast.Name)
        and body[1].value.func.id == "float"
        and len(body[1].value.args) == 1
        and _is_float_const(body[1].value.args[0], 0.0)
    ):
        return None

    # 2. for i in range(nv): trace += M_in[worldid, M_rowadr[i] + M_rownnz[i] - 1]
    loop = body[2]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and adj.resolve_path([loop.iter.func.id]) is builtins.range
        and len(loop.iter.args) == 1
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.Name)
        and loop.iter.args[0].id in arg_map
        and len(loop.body) == 1
    ):
        return None
    i_name = loop.target.id
    nv_idx, nv_typ = arg_map[loop.iter.args[0].id]
    if nv_typ != int32:
        return None

    ls = loop.body[0]
    if not (
        isinstance(ls, ast.AugAssign)
        and isinstance(ls.op, ast.Add)
        and isinstance(ls.target, ast.Name)
        and ls.target.id == tr_name
        and isinstance(ls.value, ast.Subscript)
        and isinstance(ls.value.value, ast.Name)
        and ls.value.value.id in arg_map
        and isinstance(ls.value.slice, ast.Tuple)
        and len(ls.value.slice.elts) == 2
        and isinstance(ls.value.slice.elts[0], ast.Name)
        and ls.value.slice.elts[0].id == w_name
    ):
        return None
    m_idx, m_typ = arg_map[ls.value.value.id]
    if not matches_array_class(m_typ, array) or m_typ.ndim != 2 or m_typ.dtype != float32:
        return None

    idx_expr = ls.value.slice.elts[1]
    if not (
        isinstance(idx_expr, ast.BinOp)
        and isinstance(idx_expr.op, ast.Sub)
        and _is_int_const(idx_expr.right, 1)
        and isinstance(idx_expr.left, ast.BinOp)
        and isinstance(idx_expr.left.op, ast.Add)
    ):
        return None

    def _match_1d_i(node):
        if not (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in arg_map
            and isinstance(node.slice, ast.Name)
            and node.slice.id == i_name
        ):
            return None
        ai, at = arg_map[node.value.id]
        if not matches_array_class(at, array) or at.ndim != 1 or at.dtype != int32:
            return None
        return ai

    arr1_idx = _match_1d_i(idx_expr.left.left)
    arr2_idx = _match_1d_i(idx_expr.left.right)
    if arr1_idx is None or arr2_idx is None or arr1_idx == arr2_idx:
        return None

    # 3. out[worldid] = 1.0 / wp.max(MINVAL, trace)
    s3 = body[3]
    if not (
        isinstance(s3, ast.Assign)
        and len(s3.targets) == 1
        and isinstance(s3.targets[0], ast.Subscript)
        and isinstance(s3.targets[0].value, ast.Name)
        and s3.targets[0].value.id in arg_map
        and isinstance(s3.targets[0].slice, ast.Name)
        and s3.targets[0].slice.id == w_name
    ):
        return None
    out_idx, out_typ = arg_map[s3.targets[0].value.id]
    if not matches_array_class(out_typ, array) or out_typ.ndim != 1 or out_typ.dtype != float32:
        return None

    rhs = s3.value
    if not (
        isinstance(rhs, ast.BinOp)
        and isinstance(rhs.op, ast.Div)
        and _is_float_const(rhs.left, 1.0)
        and _is_wp_call(adj, rhs.right, "max")
        and len(rhs.right.args) == 2
        and not rhs.right.keywords
    ):
        return None
    a0, a1 = rhs.right.args
    if isinstance(a0, ast.Name) and a0.id == tr_name:
        minval = _resolve_const(adj, a1)
    elif isinstance(a1, ast.Name) and a1.id == tr_name:
        minval = _resolve_const(adj, a0)
    else:
        return None
    if not isinstance(minval, (int, float)) or isinstance(minval, bool):
        return None
    minval_f = float(minval)

    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    a_nv = adj.args[nv_idx].emit()
    a_m = adj.args[m_idx].emit()
    a_1 = adj.args[arr1_idx].emit()
    a_2 = adj.args[arr2_idx].emit()
    a_out = adj.args[out_idx].emit()

    sib_name = forward_name + "_init_efc_fused"
    dof_sib_name = forward_name + "_init_dof_efc_fused"
    new_args = (
        forward_args
        + ",\n    wp::int32* __restrict__ wp_efc_niter_ptr"
        + ",\n    wp::float32* __restrict__ wp_efc_sdot_ptr"
        + ",\n    bool* __restrict__ wp_efc_done_ptr"
        + ",\n    wp::int32* __restrict__ wp_nsolving_ptr"
        + ",\n    wp::int32 wp_nsolving_val"
    )
    dof_new_args = (
        new_args
        + ",\n    const wp::int32* __restrict__ wp_dof_nefc_ptr"
        + ",\n    const wp::float32* __restrict__ wp_dof_qwarm_ptr"
        + ",\n    wp::int32 wp_dof_s_qwarm"
        + ",\n    const wp::float32* __restrict__ wp_dof_qsmooth_ptr"
        + ",\n    wp::int32 wp_dof_s_qsmooth"
        + ",\n    wp::float32* __restrict__ wp_dof_qacc_ptr"
        + ",\n    wp::int32 wp_dof_s_qacc"
        + ",\n    wp::float32* __restrict__ wp_dof_qfrc_ptr"
        + ",\n    wp::int32 wp_dof_s_qfrc"
    )
    src = f"""
extern "C" __global__ void {sib_name}(
    {new_args})
{{
    const uint32_t _idx32 = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) + static_cast<uint32_t>(threadIdx.x);
    if (_idx32 >= static_cast<uint32_t>(dim.shape[0])) return;
    const int worldid = static_cast<int>(_idx32);
    const int nv = {a_nv};
    const wp::int32* __restrict__ p1 = {a_1}.data;
    const wp::int32* __restrict__ p2 = {a_2}.data;
    const wp::float32* __restrict__ m_row = {a_m}.data + static_cast<size_t>(worldid) * static_cast<size_t>({a_m}.strides[0] >> 2);
    wp::float32 trace = 0.0f;
    #pragma clang loop unroll_count(4)
    for (int i = 0; i < nv; ++i) {{
        trace += m_row[p1[i] + p2[i] - 1];
    }}
    const wp::float32 denom = (trace > {minval_f!r}f) ? trace : {minval_f!r}f;
    {a_out}.data[worldid] = 1.0f / denom;
    wp_efc_niter_ptr[worldid] = 0;
    wp_efc_sdot_ptr[worldid] = 0.0f;
    wp_efc_done_ptr[worldid] = false;
    if (worldid == 0 && wp_nsolving_ptr != nullptr) {{
        wp_nsolving_ptr[0] = wp_nsolving_val;
    }}
}}

extern "C" __global__ void {dof_sib_name}(
    {dof_new_args})
{{
    __shared__ wp::float32 lds_diag[256];
    const int nworld = static_cast<int>(dim.shape[0]);
    const int nv = {a_nv};
    const int dofid = static_cast<int>(threadIdx.x);
    int diag_idx = 0;
    if (dofid < nv) {{
        diag_idx = {a_1}.data[dofid] + {a_2}.data[dofid] - 1;
    }}
    const size_t m_s0 = static_cast<size_t>({a_m}.strides[0] >> 2);
    for (int worldid = static_cast<int>(blockIdx.x); worldid < nworld; worldid += static_cast<int>(gridDim.x)) {{
        const size_t wu = static_cast<size_t>(worldid);
        const int nefc = wp_dof_nefc_ptr[worldid];
        if (dofid < nv) {{
            const wp::float32* src = (nefc > 0)
                ? (wp_dof_qwarm_ptr + wu * static_cast<size_t>(wp_dof_s_qwarm))
                : (wp_dof_qsmooth_ptr + wu * static_cast<size_t>(wp_dof_s_qsmooth));
            wp_dof_qacc_ptr[wu * static_cast<size_t>(wp_dof_s_qacc) + dofid] = src[dofid];
            if (nefc == 0) {{
                wp_dof_qfrc_ptr[wu * static_cast<size_t>(wp_dof_s_qfrc) + dofid] = 0.0f;
            }}
            lds_diag[dofid] = {a_m}.data[wu * m_s0 + diag_idx];
        }}
        __syncthreads();
        if (dofid == 0) {{
            wp::float32 trace = 0.0f;
            for (int i = 0; i < nv; ++i) {{
                trace += lds_diag[i];
            }}
            const wp::float32 denom = (trace > {minval_f!r}f) ? trace : {minval_f!r}f;
            {a_out}.data[worldid] = 1.0f / denom;
            wp_efc_niter_ptr[worldid] = 0;
            wp_efc_sdot_ptr[worldid] = 0.0f;
            wp_efc_done_ptr[worldid] = false;
            if (worldid == 0 && wp_nsolving_ptr != nullptr) {{
                wp_nsolving_ptr[0] = wp_nsolving_val;
            }}
        }}
        if (worldid + static_cast<int>(gridDim.x) < nworld) {{
            __syncthreads();
        }}
    }}
}}
"""
    meta = {
        "role": "inertia_scale",
        "minval": minval_f,
        "fast_math": bool(options.get("fast_math", False)),
        "sib_name": sib_name,
        "dof_sib_name": dof_sib_name,
        "nv_idx": nv_idx,
        "m_idx": m_idx,
        "arr1_idx": arr1_idx,
        "arr2_idx": arr2_idx,
        "out_idx": out_idx,
        "num_args": len(adj.args),
        "arg_sizes": arg_sizes,
        "kernel_dim": 1,
    }
    return src, meta
