# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pass 14: Persistent wave32-per-world Newton solver loop fusion for gfx1201.

Structurally matches the 6-node unblocked per-world solver chain inside a
conditional while-loop body graph:
  mul_m_sparse -> linesearch_iter (FUSE_JV, pyramidal, sparse, incremental)
  -> tiled_constraint_grad -> h_incremental -> unblocked_chol_solve -> solve_done
and fuses all 6 nodes across all Newton iterations into a single persistent
wave32-per-world (block_dim=128, 4 worlds/WG, 1 KB static LDS) HIP kernel.
"""

from __future__ import annotations

import ast
import builtins
import ctypes
import hashlib
import os
import re
from typing import Any

import warp.config
from warp._src.hip_linesearch_efc import _eligible_common, _strip_cpp_line_comments
from warp._src.hip_muljac_efc import (
    _FoldStatic,
    _clone_ast,
    _extract_tid2d_names,
    _is_float_const,
    _is_int_const,
    _is_wp_call,
    _match_1d_sub,
    _match_2d_sub,
    _resolve_const,
    _strip_docstring,
)
from warp._src.types import (
    array,
    bool as wp_bool,
    float32,
    int32,
    matches_array_class,
    uint64,
)

# ---------------------------------------------------------------------------
# 1. Structural role metadata extractors (ZERO hardcoded kernel names)
# ---------------------------------------------------------------------------


def _match_1d_world_or_mod(node: ast.AST, w_name: str, arg_map: dict[str, tuple[int, Any]], dtype) -> int | None:
    """Match arr[w] or arr[w % arr.shape[0]] for a 1D array of given dtype."""
    idx = _match_1d_sub(node, w_name, arg_map, dtype)
    if idx is not None:
        return idx
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in arg_map
        and isinstance(node.slice, ast.BinOp)
        and isinstance(node.slice.op, ast.Mod)
        and isinstance(node.slice.left, ast.Name)
        and node.slice.left.id == w_name
        and isinstance(node.slice.right, ast.Subscript)
        and isinstance(node.slice.right.value, ast.Attribute)
        and node.slice.right.value.attr == "shape"
        and isinstance(node.slice.right.value.value, ast.Name)
        and node.slice.right.value.value.id == node.value.id
        and _is_int_const(node.slice.right.slice, 0)
    ):
        ai, at = arg_map[node.value.id]
        if matches_array_class(at, array) and at.ndim == 1 and at.dtype == dtype:
            return ai
    return None


def _match_3d_zero_sub(node: ast.AST, w_name: str, arg_map: dict[str, tuple[int, Any]], dtype) -> int | None:
    """Match arr[w, 0, <expr>] for a 3D array of given dtype."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in arg_map
        and isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 3
        and isinstance(node.slice.elts[0], ast.Name)
        and node.slice.elts[0].id == w_name
        and _is_int_const(node.slice.elts[1], 0)
    ):
        ai, at = arg_map[node.value.id]
        if matches_array_class(at, array) and at.ndim == 3 and at.dtype == dtype:
            return ai
    return None


def _match_3d_sub(
    node: ast.AST, i0_name: str, i1_name: str, i2_name: str, arg_map: dict[str, tuple[int, Any]], dtype
) -> int | None:
    """Match arr[i0, i1, i2] for a 3D array of given dtype."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in arg_map
        and isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 3
        and isinstance(node.slice.elts[0], ast.Name)
        and node.slice.elts[0].id == i0_name
        and isinstance(node.slice.elts[1], ast.Name)
        and node.slice.elts[1].id == i1_name
        and isinstance(node.slice.elts[2], ast.Name)
        and node.slice.elts[2].id == i2_name
    ):
        ai, at = arg_map[node.value.id]
        if matches_array_class(at, array) and at.ndim == 3 and at.dtype == dtype:
            return ai
    return None


def _resolve_int_const(adj, node: ast.AST) -> int | None:
    val = _resolve_const(adj, node)
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return None


def extract_linesearch_persistent_meta(adj, options) -> dict[str, Any] | None:
    """Structurally extract full parameter indices and compile-time constants
    from a pyramidal, sparse, FUSE_JV=True, INCREMENTAL=True iterative linesearch kernel.
    """
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 12:
        return None

    # Reject if wp.printf appears outside the overflow warning branch in the final tid==0 epilogue.
    printf_nodes = [
        n for n in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(n, ast.Call) and _is_wp_call(adj, n, "printf")
    ]
    if len(printf_nodes) > 1:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, tid_name = tid_names

    # Walk the folded AST to extract each structural component.
    # 1. done check: if done[w]: return
    done_idx = None
    if (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None:
        return None

    # 2. ne, nf, nefc = wp.min(njmax, nefc_in[w])
    ne_idx = nf_idx = nefc_idx = njmax_idx = None
    ne_var = nf_var = nefc_var = None
    if isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name):
        ne_var = body[2].targets[0].id
        ne_idx = _match_1d_sub(body[2].value, w_name, arg_map, int32)
    if isinstance(body[3], ast.Assign) and len(body[3].targets) == 1 and isinstance(body[3].targets[0], ast.Name):
        nf_var = body[3].targets[0].id
        nf_idx = _match_1d_sub(body[3].value, w_name, arg_map, int32)
    if (
        isinstance(body[4], ast.Assign)
        and len(body[4].targets) == 1
        and isinstance(body[4].targets[0], ast.Name)
        and isinstance(body[4].value, ast.Call)
        and _is_wp_call(adj, body[4].value, "min")
        and len(body[4].value.args) == 2
    ):
        nefc_var = body[4].targets[0].id
        a0, a1 = body[4].value.args
        c0 = _match_1d_sub(a0, w_name, arg_map, int32)
        c1 = _match_1d_sub(a1, w_name, arg_map, int32)
        if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
            nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
        elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
            nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    if any(x is None for x in (ne_idx, nf_idx, nefc_idx, njmax_idx)):
        return None

    # 3. FUSE_JV + INCREMENTAL + (IS_SPARSE=True or IS_SPARSE=False) block:
    #    recompute_jv = True; recompute_jv = not search_unchanged[w]; if recompute_jv:
    #      sparse: for efcid ...: jv = _sparse_row_dot(...); jv_out[w, efcid] = jv
    #      dense:  for efcid ...: jv = float(0.0); for i in range(nv): jv += J[w, efcid, i] * search[w, i]; jv_out[w, efcid] = jv
    search_unchanged_idx = None
    rownnz_idx = rowadr_idx = colind_idx = j_idx = search_idx = jv_out_idx = None
    is_sparse_jv: bool | None = None
    for stmt in body[5:]:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.UnaryOp)
            and isinstance(stmt.value.op, ast.Not)
        ):
            su = _match_1d_sub(stmt.value.operand, w_name, arg_map, wp_bool)
            if su is not None:
                search_unchanged_idx = su
        if isinstance(stmt, ast.If) and not stmt.orelse:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name) and len(sub.body) == 2:
                    s_call, s_store = sub.body
                    if (
                        isinstance(s_call, ast.Assign)
                        and len(s_call.targets) == 1
                        and isinstance(s_call.value, ast.Call)
                        and len(s_call.value.args) == 7
                        and isinstance(s_store, ast.Assign)
                        and len(s_store.targets) == 1
                    ):
                        ca = s_call.value.args
                        if (
                            all(isinstance(ca[k], ast.Name) and ca[k].id in arg_map for k in (0, 1, 2, 3, 6))
                            and isinstance(ca[4], ast.Name)
                            and ca[4].id == w_name
                            and isinstance(ca[5], ast.Name)
                            and ca[5].id == sub.target.id
                        ):
                            r0, t0 = arg_map[ca[0].id]
                            r1, t1 = arg_map[ca[1].id]
                            r2, t2 = arg_map[ca[2].id]
                            r3, t3 = arg_map[ca[3].id]
                            r6, t6 = arg_map[ca[6].id]
                            jv_o = _match_2d_sub(s_store.targets[0], w_name, sub.target.id, arg_map, float32)
                            if (
                                jv_o is not None
                                and matches_array_class(t0, array) and t0.ndim == 2 and t0.dtype == int32
                                and matches_array_class(t1, array) and t1.ndim == 2 and t1.dtype == int32
                                and matches_array_class(t2, array) and t2.ndim == 3 and t2.dtype == int32
                                and matches_array_class(t3, array) and t3.ndim == 3 and t3.dtype == float32
                                and matches_array_class(t6, array) and t6.ndim == 2 and t6.dtype == float32
                            ):
                                rownnz_idx, rowadr_idx, colind_idx, j_idx, search_idx, jv_out_idx = (
                                    r0, r1, r2, r3, r6, jv_o
                                )
                                is_sparse_jv = True
                elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name) and len(sub.body) == 3:
                    s_init, s_inner, s_store = sub.body
                    if (
                        isinstance(s_init, ast.Assign)
                        and len(s_init.targets) == 1
                        and isinstance(s_init.targets[0], ast.Name)
                        and isinstance(s_inner, ast.For)
                        and isinstance(s_inner.target, ast.Name)
                        and len(s_inner.body) == 1
                        and isinstance(s_inner.body[0], ast.AugAssign)
                        and isinstance(s_inner.body[0].op, ast.Add)
                        and isinstance(s_inner.body[0].target, ast.Name)
                        and s_inner.body[0].target.id == s_init.targets[0].id
                        and isinstance(s_inner.body[0].value, ast.BinOp)
                        and isinstance(s_inner.body[0].value.op, ast.Mult)
                        and isinstance(s_store, ast.Assign)
                        and len(s_store.targets) == 1
                        and isinstance(s_store.value, ast.Name)
                        and s_store.value.id == s_init.targets[0].id
                    ):
                        efc_v = sub.target.id
                        dof_v = s_inner.target.id
                        mul_l, mul_r = s_inner.body[0].value.left, s_inner.body[0].value.right
                        jc = _match_3d_sub(mul_l, w_name, efc_v, dof_v, arg_map, float32)
                        sc = _match_2d_sub(mul_r, w_name, dof_v, arg_map, float32)
                        if jc is None or sc is None:
                            jc = _match_3d_sub(mul_r, w_name, efc_v, dof_v, arg_map, float32)
                            sc = _match_2d_sub(mul_l, w_name, dof_v, arg_map, float32)
                        jv_o = _match_2d_sub(s_store.targets[0], w_name, efc_v, arg_map, float32)
                        if jc is not None and sc is not None and jv_o is not None:
                            j_idx, search_idx, jv_out_idx = jc, sc, jv_o
                            is_sparse_jv = False
    fuse_jv = is_sparse_jv is not None
    if fuse_jv:
        if search_unchanged_idx is None or j_idx is None or search_idx is None or jv_out_idx is None:
            return None
        if is_sparse_jv and any(x is None for x in (rownnz_idx, rowadr_idx, colind_idx)):
            return None

    # 4. tolerance, ls_tolerance, snorm = wp.sqrt(sdot[w]), gtol = tol * ls_tol * snorm / scale[w]
    tol_idx = ls_tol_idx = sdot_idx = scale_idx = None
    tol_var = ls_tol_var = snorm_var = None
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            val = stmt.value
            if isinstance(val, ast.Call) and _is_wp_call(adj, val, "sqrt") and len(val.args) == 1:
                sd = _match_1d_sub(val.args[0], w_name, arg_map, float32)
                if sd is not None:
                    sdot_idx = sd
                    snorm_var = vname
            elif (
                isinstance(val, ast.BinOp)
                and isinstance(val.op, ast.Div)
                and isinstance(val.left, ast.BinOp)
                and isinstance(val.left.op, ast.Mult)
                and isinstance(val.left.left, ast.BinOp)
                and isinstance(val.left.left.op, ast.Mult)
            ):
                sc = _match_1d_sub(val.right, w_name, arg_map, float32)
                if (
                    sc is not None
                    and isinstance(val.left.right, ast.Name)
                    and val.left.right.id == snorm_var
                    and isinstance(val.left.left.left, ast.Name)
                    and isinstance(val.left.left.right, ast.Name)
                ):
                    scale_idx = sc
                    tol_var = val.left.left.left.id
                    ls_tol_var = val.left.left.right.id
    if scale_idx is None or sdot_idx is None or tol_var is None or ls_tol_var is None:
        return None
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == tol_var:
                tol_idx = _match_1d_world_or_mod(stmt.value, w_name, arg_map, float32)
            elif stmt.targets[0].id == ls_tol_var:
                ls_tol_idx = _match_1d_world_or_mod(stmt.value, w_name, arg_map, float32)
    if tol_idx is None or ls_tol_idx is None:
        return None

    # 5. local_gauss DOF loop: for dofid in range(tid, nv, wp.block_dim()):
    #    search = search_in[w, dof]; local_gauss += wp.vec2(search * (Ma[w, dof] - qfrc_smooth[w, dof]), 0.5 * search * mv[w, dof])
    nv_idx = ma_idx = qfrc_smooth_idx = mv_idx = None
    # 6. equality loop + pyramidal p0 loop -> d_idx, floss_idx, jaref_in_idx, jv_in_idx
    d_idx = floss_idx = jaref_in_idx = jv_in_idx = None
    # 7. main LS_ITERATIONS loop -> ls_iterations
    ls_iterations = None
    # 8. qacc/Ma update loop, Jaref update loop, tid == 0 scalar stores
    qacc_idx = jaref_out_idx = imp_idx = alpha_idx = ls_exh_idx = overflow_idx = overflow_ls_bit = None

    for stmt in body:
        if isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call) and len(stmt.iter.args) == 3:
            a0, a1, _a2 = stmt.iter.args
            # DOF loop for local_gauss
            if (
                isinstance(a0, ast.Name)
                and a0.id == tid_name
                and isinstance(a1, ast.Name)
                and a1.id in arg_map
                and arg_map[a1.id][1] == int32
                and len(stmt.body) == 2
            ):
                dof_var = stmt.target.id if isinstance(stmt.target, ast.Name) else None
                if dof_var is not None:
                    # Check if this is local_gauss or qacc/Ma update
                    s0, s1 = stmt.body
                    if (
                        isinstance(s0, ast.AugAssign)
                        and isinstance(s0.op, ast.Add)
                        and isinstance(s1, ast.AugAssign)
                        and isinstance(s1.op, ast.Add)
                    ):
                        qa = _match_2d_sub(s0.target, w_name, dof_var, arg_map, float32)
                        ma = _match_2d_sub(s1.target, w_name, dof_var, arg_map, float32)
                        if qa is not None and ma is not None:
                            qacc_idx = qa
                            ma_idx = ma
                            nv_idx = arg_map[a1.id][0]
                    elif isinstance(s0, ast.Assign) and isinstance(s1, ast.AugAssign) and isinstance(s1.op, ast.Add):
                        # local_gauss
                        s_cand = _match_2d_sub(s0.value, w_name, dof_var, arg_map, float32)
                        if s_cand is not None and (search_idx is None or s_cand == search_idx):
                            search_idx = s_cand
                            nv_idx = arg_map[a1.id][0]
                            if isinstance(s1.value, ast.Call) and len(s1.value.args) == 2:
                                e0, e1 = s1.value.args
                                # e0: search * (Ma[w, dof] - qfrc_smooth[w, dof])
                                if (
                                    isinstance(e0, ast.BinOp)
                                    and isinstance(e0.op, ast.Mult)
                                    and isinstance(e0.right, ast.BinOp)
                                    and isinstance(e0.right.op, ast.Sub)
                                ):
                                    ma_c = _match_2d_sub(e0.right.left, w_name, dof_var, arg_map, float32)
                                    qs_c = _match_2d_sub(e0.right.right, w_name, dof_var, arg_map, float32)
                                    if ma_c is not None and qs_c is not None:
                                        ma_idx = ma_c
                                        qfrc_smooth_idx = qs_c
                                # e1: 0.5 * search * mv[w, dof]
                                if isinstance(e1, ast.BinOp) and isinstance(e1.op, ast.Mult):
                                    mv_c = _match_2d_sub(e1.right, w_name, dof_var, arg_map, float32)
                                    if mv_c is not None:
                                        mv_idx = mv_c
            # Equality loop: range(tid, ne, ...)
            elif isinstance(a0, ast.Name) and a0.id == tid_name and isinstance(a1, ast.Name) and a1.id == ne_var:
                efc_var = stmt.target.id if isinstance(stmt.target, ast.Name) else None
                if efc_var is not None:
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Subscript):
                            m_jv = _match_2d_sub(sub, w_name, efc_var, arg_map, float32)
                            if m_jv == jv_out_idx:
                                jv_in_idx = m_jv
            # Jaref update loop: range(tid, nefc, ...)
            elif (
                isinstance(a0, ast.Name)
                and a0.id == tid_name
                and isinstance(a1, ast.Name)
                and a1.id == nefc_var
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.AugAssign)
                and isinstance(stmt.body[0].op, ast.Add)
            ):
                efc_var = stmt.target.id if isinstance(stmt.target, ast.Name) else None
                if efc_var is not None:
                    jo = _match_2d_sub(stmt.body[0].target, w_name, efc_var, arg_map, float32)
                    if jo is not None:
                        jaref_out_idx = jo
                    if isinstance(stmt.body[0].value, ast.BinOp) and isinstance(stmt.body[0].value.op, ast.Mult):
                        ji = _match_2d_sub(stmt.body[0].value.right, w_name, efc_var, arg_map, float32)
                        if ji is not None:
                            jv_in_idx = ji
            # Pyramidal p0 loop: range(ne + tid, nefc, ...)
            elif isinstance(a0, ast.BinOp) and isinstance(a0.op, ast.Add) and isinstance(a1, ast.Name) and a1.id == nefc_var:
                efc_var = stmt.target.id if isinstance(stmt.target, ast.Name) else None
                if efc_var is not None and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.AugAssign):
                    call = stmt.body[0].value
                    if isinstance(call, ast.Call) and len(call.args) == 7:
                        # (efcid, ne, nf, D[w, efcid], floss[w], Jaref[w, efcid], jv[w, efcid])
                        d_c = _match_2d_sub(call.args[3], w_name, efc_var, arg_map, float32)
                        fl_c = _match_1d_sub(call.args[4], w_name, arg_map, float32)
                        if fl_c is None and isinstance(call.args[4], ast.Subscript) and isinstance(call.args[4].value, ast.Name):
                            ai, at = arg_map.get(call.args[4].value.id, (None, None))
                            if ai is not None and matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                                fl_c = ai
                        ja_c = _match_2d_sub(call.args[5], w_name, efc_var, arg_map, float32)
                        jv_c = _match_2d_sub(call.args[6], w_name, efc_var, arg_map, float32)
                        if all(x is not None for x in (d_c, fl_c, ja_c, jv_c)):
                            d_idx, floss_idx, jaref_in_idx, jv_in_idx = d_c, fl_c, ja_c, jv_c

        # Find LS_ITERATIONS loop inside `if not ls_converged:`
        if isinstance(stmt, ast.If) and not stmt.orelse:
            for sub in stmt.body:
                if (
                    isinstance(sub, ast.For)
                    and isinstance(sub.iter, ast.Call)
                    and isinstance(sub.iter.func, ast.Name)
                    and adj.resolve_path([sub.iter.func.id]) is builtins.range
                    and len(sub.iter.args) == 1
                ):
                    nit = _resolve_int_const(adj, sub.iter.args[0])
                    if nit is not None and nit > 0:
                        ls_iterations = nit

    # Extract tid == 0 epilogue: improvement, alpha, ls_exhausted, overflow_out
    last_stmt = body[-1]
    if (
        isinstance(last_stmt, ast.If)
        and not last_stmt.orelse
        and isinstance(last_stmt.test, ast.Compare)
        and len(last_stmt.test.ops) == 1
        and isinstance(last_stmt.test.ops[0], ast.Eq)
        and isinstance(last_stmt.test.left, ast.Name)
        and last_stmt.test.left.id == tid_name
        and _is_int_const(last_stmt.test.comparators[0], 0)
        and len(last_stmt.body) == 4
    ):
        s_imp, s_alp, s_exh, s_ov = last_stmt.body
        if isinstance(s_imp, ast.Assign) and len(s_imp.targets) == 1:
            imp_idx = _match_1d_sub(s_imp.targets[0], w_name, arg_map, float32)
        if isinstance(s_alp, ast.Assign) and len(s_alp.targets) == 1:
            alpha_idx = _match_1d_sub(s_alp.targets[0], w_name, arg_map, float32)
        if isinstance(s_exh, ast.Assign) and len(s_exh.targets) == 1:
            ls_exh_idx = _match_1d_sub(s_exh.targets[0], w_name, arg_map, wp_bool)
        if (
            isinstance(s_ov, ast.If)
            and not s_ov.orelse
            and len(s_ov.body) in (1, 2)
        ):
            ov_atomic_stmt = None
            if len(s_ov.body) == 1:
                if printf_nodes:
                    return None
                ov_atomic_stmt = s_ov.body[0]
            else:
                pf_s, ov_atomic_stmt = s_ov.body
                if not (
                    isinstance(pf_s, ast.Expr)
                    and isinstance(pf_s.value, ast.Call)
                    and _is_wp_call(adj, pf_s.value, "printf")
                    and pf_s.value in printf_nodes
                ):
                    return None
            if (
                isinstance(ov_atomic_stmt, ast.Expr)
                and isinstance(ov_atomic_stmt.value, ast.Call)
                and _is_wp_call(adj, ov_atomic_stmt.value, "atomic_or")
                and len(ov_atomic_stmt.value.args) == 3
            ):
                oa = ov_atomic_stmt.value.args
                if isinstance(oa[0], ast.Name) and oa[0].id in arg_map and isinstance(oa[1], ast.Name) and oa[1].id == w_name:
                    ai, at = arg_map[oa[0].id]
                    bit = _resolve_int_const(adj, oa[2])
                    if matches_array_class(at, array) and at.ndim == 1 and at.dtype == int32 and bit is not None:
                        overflow_idx = ai
                        overflow_ls_bit = bit

    req: tuple[Any, ...] = (
        nv_idx, tol_idx, ls_tol_idx, ne_idx, nf_idx, nefc_idx, qfrc_smooth_idx,
        d_idx, floss_idx, njmax_idx,
        scale_idx, jaref_in_idx, search_idx, sdot_idx, mv_idx, jv_in_idx, done_idx,
        qacc_idx, ma_idx, overflow_idx, jaref_out_idx, imp_idx, alpha_idx, ls_exh_idx,
        ls_iterations, overflow_ls_bit,
    )
    if fuse_jv:
        req = req + (j_idx, search_unchanged_idx, jv_out_idx)
    if any(x is None for x in req):
        return None

    return {
        "nv_idx": nv_idx,
        "tol_idx": tol_idx,
        "ls_tol_idx": ls_tol_idx,
        "ne_idx": ne_idx,
        "nf_idx": nf_idx,
        "nefc_idx": nefc_idx,
        "qfrc_smooth_idx": qfrc_smooth_idx,
        "rownnz_idx": rownnz_idx,
        "rowadr_idx": rowadr_idx,
        "colind_idx": colind_idx,
        "j_idx": j_idx,
        "d_idx": d_idx,
        "floss_idx": floss_idx,
        "njmax_idx": njmax_idx,
        "scale_idx": scale_idx,
        "search_unchanged_idx": search_unchanged_idx,
        "jaref_in_idx": jaref_in_idx,
        "search_idx": search_idx,
        "sdot_idx": sdot_idx,
        "mv_idx": mv_idx,
        "jv_in_idx": jv_in_idx,
        "done_idx": done_idx,
        "qacc_idx": qacc_idx,
        "ma_idx": ma_idx,
        "overflow_idx": overflow_idx,
        "jaref_out_idx": jaref_out_idx,
        "jv_out_idx": jv_out_idx,
        "imp_idx": imp_idx,
        "alpha_idx": alpha_idx,
        "ls_exh_idx": ls_exh_idx,
        "ls_iterations": int(ls_iterations),
        "overflow_ls_bit": int(overflow_ls_bit),
        "fuse_jv": bool(fuse_jv),
        "is_sparse": bool(is_sparse_jv) if fuse_jv else False,
        "incremental": True,
        "is_elliptic": False,
    }


def match_tiled_constraint_grad(adj, options) -> dict[str, Any] | None:
    """Structurally match the 2D (nworld, 32) tiled pyramidal constraint + qfrc_constraint + gradient kernel."""
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 16:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, tid_name = tid_names

    # 1. if done[w]: if tid == 0: qcnt[w]=0; scnt[w]=0; search_unchanged[w]=True; return
    if not (isinstance(body[1], ast.If) and not body[1].orelse and len(body[1].body) == 2):
        return None
    done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None or not isinstance(body[1].body[1], ast.Return):
        return None
    if_t0 = body[1].body[0]
    if not (isinstance(if_t0, ast.If) and len(if_t0.body) == 3):
        return None
    qcnt_idx = _match_1d_sub(if_t0.body[0].targets[0], w_name, arg_map, int32) if isinstance(if_t0.body[0], ast.Assign) else None
    scnt_idx = _match_1d_sub(if_t0.body[1].targets[0], w_name, arg_map, int32) if isinstance(if_t0.body[1], ast.Assign) else None
    su_idx = _match_1d_sub(if_t0.body[2].targets[0], w_name, arg_map, wp_bool) if isinstance(if_t0.body[2], ast.Assign) else None
    if any(x is None for x in (qcnt_idx, scnt_idx, su_idx)):
        return None

    # Extract ne, nf, nefc, njmax, ls_exh
    ne_idx = nf_idx = nefc_idx = njmax_idx = ls_exh_idx = None
    for stmt in body[2:10]:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            c = _match_1d_sub(stmt.value, w_name, arg_map, int32)
            if c is not None:
                if ne_idx is None:
                    ne_idx = c
                elif nf_idx is None:
                    nf_idx = c
            elif isinstance(stmt.value, ast.Call) and _is_wp_call(adj, stmt.value, "min") and len(stmt.value.args) == 2:
                a0, a1 = stmt.value.args
                c0 = _match_1d_sub(a0, w_name, arg_map, int32)
                c1 = _match_1d_sub(a1, w_name, arg_map, int32)
                if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
                    nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
                elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
                    nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
        elif isinstance(stmt, ast.If) and isinstance(stmt.test, ast.BoolOp) and isinstance(stmt.test.op, ast.And):
            for v in stmt.test.values:
                ex = _match_1d_sub(v, w_name, arg_map, wp_bool)
                if ex is not None:
                    ls_exh_idx = ex
    if any(x is None for x in (ne_idx, nf_idx, nefc_idx, njmax_idx, ls_exh_idx)):
        return None

    # Walk remaining statements for:
    # - constraint eval loop: state_idx, floss_idx, jaref_idx, d_idx, force_idx, qids_idx, st_quad
    # - changed_sum == 0 branch: grad_scale_idx, alpha_idx, grad_dot_idx, ndec_idx
    # - zero loop: nv_const, qfrc_constraint_idx
    # - scatter loop: rownnz_idx, rowadr_idx, colind_idx, j_idx
    # - grad loop: ma_idx, qfrc_smooth_idx, grad_idx
    state_idx = floss_idx = jaref_idx = d_idx = force_idx = qids_idx = None
    grad_scale_idx = alpha_idx = grad_dot_idx = ndec_idx = None
    nv_const = qfrc_constraint_idx = None
    rownnz_idx = rowadr_idx = colind_idx = j_idx = None
    ma_idx = qfrc_smooth_idx = grad_idx = None
    st_quad = 1

    for stmt in body[5:]:
        if isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call) and len(stmt.iter.args) == 3:
            a0, a1, _a2 = stmt.iter.args
            v_iter = stmt.target.id if isinstance(stmt.target, ast.Name) else None
            if v_iter is None:
                continue
            # Zero loop: single store target[w, dof] = 0.0
            if (
                len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Assign)
                and len(stmt.body[0].targets) == 1
                and _is_float_const(stmt.body[0].value, 0.0)
            ):
                qc = _match_2d_sub(stmt.body[0].targets[0], w_name, v_iter, arg_map, float32)
                nvc = _resolve_int_const(adj, a1)
                if qc is not None and nvc is not None and 0 < nvc <= 64:
                    qfrc_constraint_idx = qc
                    nv_const = nvc
            # Constraint eval loop: has call to _eval_constraint (13 args, 3rd is False)
            elif any(
                isinstance(n, ast.Call) and len(n.args) == 13 and isinstance(n.args[2], ast.Constant) and n.args[2].value is False
                for n in ast.walk(stmt)
            ):
                for s in stmt.body:
                    if isinstance(s, ast.Assign) and len(s.targets) == 1:
                        # old_state = state[w, efcid]
                        if state_idx is None:
                            st = _match_2d_sub(s.value, w_name, v_iter, arg_map, int32)
                            if st is not None:
                                state_idx = st
                        # floss = floss_in[w, efcid] if ... else 0.0
                        if isinstance(s.value, ast.IfExp) and floss_idx is None:
                            fl = _match_2d_sub(s.value.body, w_name, v_iter, arg_map, float32)
                            if fl is not None:
                                floss_idx = fl
                        # Jaref, D
                        f2 = _match_2d_sub(s.value, w_name, v_iter, arg_map, float32)
                        if f2 is not None:
                            if jaref_idx is None:
                                jaref_idx = f2
                            elif d_idx is None:
                                d_idx = f2
                        # efc_force_out[w, efcid] = res[0]
                        fo = _match_2d_sub(s.targets[0], w_name, v_iter, arg_map, float32)
                        if fo is not None:
                            force_idx = fo
                    elif isinstance(s, ast.If) and not s.orelse:
                        for sub in s.body:
                            if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                                if (
                                    isinstance(sub.targets[0], ast.Subscript)
                                    and isinstance(sub.targets[0].value, ast.Name)
                                    and sub.targets[0].value.id in arg_map
                                ):
                                    ai, at = arg_map[sub.targets[0].value.id]
                                    if matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32:
                                        qids_idx = ai
            # Scatter loop: inner For with atomic_add
            elif any(isinstance(n, ast.For) for n in stmt.body):
                for s in stmt.body:
                    if isinstance(s, ast.Assign) and len(s.targets) == 1:
                        i2 = _match_2d_sub(s.value, w_name, v_iter, arg_map, int32)
                        if i2 is not None:
                            if rownnz_idx is None:
                                rownnz_idx = i2
                            elif rowadr_idx is None:
                                rowadr_idx = i2
                    elif isinstance(s, ast.For):
                        for n in ast.walk(s):
                            if isinstance(n, ast.Subscript):
                                ci = _match_3d_zero_sub(n, w_name, arg_map, int32)
                                if ci is not None:
                                    colind_idx = ci
                                ji = _match_3d_zero_sub(n, w_name, arg_map, float32)
                                if ji is not None:
                                    j_idx = ji
            # Grad loop: grad = Ma[w, dof] - qs[w, dof] - qfrc[w, dof]; ctx_grad[w, dof] = grad
            elif nv_const is not None and _resolve_int_const(adj, a1) == nv_const and len(stmt.body) == 3:
                s0, s1, _s2 = stmt.body
                if (
                    isinstance(s0, ast.Assign)
                    and isinstance(s0.value, ast.BinOp)
                    and isinstance(s0.value.op, ast.Sub)
                    and isinstance(s0.value.left, ast.BinOp)
                    and isinstance(s0.value.left.op, ast.Sub)
                    and isinstance(s1, ast.Assign)
                ):
                    ma_c = _match_2d_sub(s0.value.left.left, w_name, v_iter, arg_map, float32)
                    qs_c = _match_2d_sub(s0.value.left.right, w_name, v_iter, arg_map, float32)
                    gr_c = _match_2d_sub(s1.targets[0], w_name, v_iter, arg_map, float32)
                    if all(x is not None for x in (ma_c, qs_c, gr_c)):
                        ma_idx, qfrc_smooth_idx, grad_idx = ma_c, qs_c, gr_c

        # changed_sum == 0 branch:
        if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 2 and isinstance(stmt.body[1], ast.Return):
            inner = stmt.body[0]
            if isinstance(inner, ast.If) and len(inner.body) >= 7:
                # sigma = grad_scale[w]; new_sigma = sigma - alpha[w]; ... grad_dot[w] *= ...; ndec[w] *= ...; grad_scale[w] = new_sigma
                s_sig = inner.body[0]
                s_nsig = inner.body[1]
                if isinstance(s_sig, ast.Assign):
                    grad_scale_idx = _match_1d_sub(s_sig.value, w_name, arg_map, float32)
                if isinstance(s_nsig, ast.Assign) and isinstance(s_nsig.value, ast.BinOp) and isinstance(s_nsig.value.op, ast.Sub):
                    alpha_idx = _match_1d_sub(s_nsig.value.right, w_name, arg_map, float32)
                aug_targets = []
                for s in inner.body:
                    if isinstance(s, ast.AugAssign) and isinstance(s.op, ast.Mult):
                        t = _match_1d_sub(s.target, w_name, arg_map, float32)
                        if t is not None:
                            aug_targets.append(t)
                if len(aug_targets) == 2:
                    grad_dot_idx, ndec_idx = aug_targets[0], aug_targets[1]

    req = (
        nv_const, ne_idx, nf_idx, nefc_idx, qfrc_smooth_idx,
        rownnz_idx, rowadr_idx, colind_idx, j_idx, d_idx, floss_idx, ma_idx, njmax_idx,
        jaref_idx, ls_exh_idx, alpha_idx, done_idx,
        qfrc_constraint_idx, force_idx, state_idx, qids_idx, qcnt_idx, scnt_idx,
        grad_idx, grad_dot_idx, ndec_idx, grad_scale_idx, su_idx,
    )
    if any(x is None for x in req):
        return None

    return {
        "role": "tiled_constraint_grad",
        "nv_const": int(nv_const),
        "ne_idx": ne_idx,
        "nf_idx": nf_idx,
        "nefc_idx": nefc_idx,
        "qfrc_smooth_idx": qfrc_smooth_idx,
        "rownnz_idx": rownnz_idx,
        "rowadr_idx": rowadr_idx,
        "colind_idx": colind_idx,
        "j_idx": j_idx,
        "d_idx": d_idx,
        "floss_idx": floss_idx,
        "ma_idx": ma_idx,
        "njmax_idx": njmax_idx,
        "jaref_idx": jaref_idx,
        "ls_exh_idx": ls_exh_idx,
        "alpha_idx": alpha_idx,
        "done_idx": done_idx,
        "qfrc_constraint_idx": qfrc_constraint_idx,
        "force_idx": force_idx,
        "state_idx": state_idx,
        "qids_idx": qids_idx,
        "qcnt_idx": qcnt_idx,
        "scnt_idx": scnt_idx,
        "grad_idx": grad_idx,
        "grad_dot_idx": grad_dot_idx,
        "ndec_idx": ndec_idx,
        "grad_scale_idx": grad_scale_idx,
        "search_unchanged_idx": su_idx,
        "st_sat": 0,
        "st_quad": int(st_quad),
        "st_lneg": 2,
        "st_lpos": 3,
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


_CHOL_DIRECT_META_RE = re.compile(
    r"wp::hip_wave32_cholesky_solve_direct<(?P<n>\d+),\s*(?P<upper>true|false),\s*(?P<bc>true|false)>"
)


def match_unblocked_chol_solve(adj, options, forward_body: str) -> dict[str, Any] | None:
    """Structurally match the 1D unblocked wave32 Cholesky+solve+negate+sums kernel."""
    if (
        adj.kernel_dim != 1
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    m = _CHOL_DIRECT_META_RE.search(_strip_cpp_line_comments(forward_body))
    if m is None:
        return None
    tile_size = int(m.group("n"))
    upper = m.group("upper") == "true"
    if not (2 <= tile_size <= 48):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 8:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # body[0]: worldid = wp.tid()
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name = body[0].targets[0].id

    done_idx = scnt_idx = h_idx = grad_idx = sdot_idx = ndec_idx = search_idx = None
    skip_noflip = False

    for stmt in body[1:]:
        if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return):
            d = _match_1d_sub(stmt.test, w_name, arg_map, wp_bool)
            if d is not None:
                done_idx = d
            elif (
                isinstance(stmt.test, ast.Compare)
                and len(stmt.test.ops) == 1
                and isinstance(stmt.test.ops[0], ast.Eq)
                and _is_int_const(stmt.test.comparators[0], 0)
            ):
                sc = _match_1d_sub(stmt.test.left, w_name, arg_map, int32)
                if sc is not None:
                    scnt_idx = sc
                    skip_noflip = True
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            # tile_load(h_in[w], shape=(T, T)) or tile_load(grad[w], shape=T)
            if (
                isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "tile_load"
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.args
            ):
                a0 = stmt.value.args[0]
                if isinstance(a0, ast.Subscript) and isinstance(a0.value, ast.Name) and a0.value.id in arg_map:
                    ai, at = arg_map[a0.value.id]
                    if matches_array_class(at, array) and at.dtype == float32:
                        if at.ndim == 3 and h_idx is None:
                            h_idx = ai
                        elif at.ndim == 2 and grad_idx is None:
                            grad_idx = ai
            # sdot[w] = sums[0]; ndec[w] = sums[1]
            elif isinstance(stmt.value, ast.Subscript):
                t1 = _match_1d_sub(stmt.targets[0], w_name, arg_map, float32)
                if t1 is not None:
                    if _is_int_const(stmt.value.slice, 0):
                        sdot_idx = t1
                    elif _is_int_const(stmt.value.slice, 1):
                        ndec_idx = t1
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and _is_wp_call(adj, stmt.value, "tile_store")
            and len(stmt.value.args) == 2
        ):
            a0 = stmt.value.args[0]
            if isinstance(a0, ast.Subscript) and isinstance(a0.value, ast.Name) and a0.value.id in arg_map:
                ai, at = arg_map[a0.value.id]
                if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                    search_idx = ai

    if any(x is None for x in (done_idx, h_idx, grad_idx, sdot_idx, ndec_idx, search_idx)):
        return None
    if skip_noflip and scnt_idx is None:
        return None

    return {
        "role": "unblocked_chol_solve",
        "tile_size": tile_size,
        "upper": upper,
        "skip_noflip": skip_noflip,
        "done_idx": done_idx,
        "scnt_idx": scnt_idx,
        "h_idx": h_idx,
        "grad_idx": grad_idx,
        "sdot_idx": sdot_idx,
        "ndec_idx": ndec_idx,
        "search_idx": search_idx,
        "num_args": len(adj.args),
        "kernel_dim": 1,
    }


def _is_zero_float_expr(node: ast.AST) -> bool:
    if _is_float_const(node, 0.0):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and not node.keywords
        and _is_float_const(node.args[0], 0.0)
    ):
        return True
    return False


def match_qfrc_dense(adj) -> dict[str, Any] | None:
    """Structurally match the 2D (nworld, nv) dense qfrc_constraint = J^T @ force kernel (write_grad=False)."""
    if (
        adj.kernel_dim != 2
        or adj.called_user_functions
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) not in (5, 6):
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, dof_name = tid_names

    # body[1]: if done[w]: return
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
        and body[1].body[0].value is None
    ):
        return None
    done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None:
        return None

    idx_off = 2
    changed_idx = -1
    if len(body) == 6:
        # body[2]: if state_changed_count[w] == 0: return
        if not (
            isinstance(body[2], ast.If)
            and not body[2].orelse
            and len(body[2].body) == 1
            and isinstance(body[2].body[0], ast.Return)
            and body[2].body[0].value is None
            and isinstance(body[2].test, ast.Compare)
            and len(body[2].test.ops) == 1
            and isinstance(body[2].test.ops[0], ast.Eq)
            and len(body[2].test.comparators) == 1
            and _is_int_const(body[2].test.comparators[0], 0)
        ):
            return None
        c_idx = _match_1d_sub(body[2].test.left, w_name, arg_map, int32)
        if c_idx is None:
            return None
        changed_idx = c_idx
        idx_off = 3

    # body[idx_off]: sum_qfrc = float(0.0)
    if not (
        isinstance(body[idx_off], ast.Assign)
        and len(body[idx_off].targets) == 1
        and isinstance(body[idx_off].targets[0], ast.Name)
        and _is_zero_float_expr(body[idx_off].value)
    ):
        return None
    sum_var = body[idx_off].targets[0].id

    # body[idx_off + 1]: for efcid in range(min(njmax_in, nefc_in[w])):
    loop = body[idx_off + 1]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and adj.resolve_path([loop.iter.func.id]) is builtins.range
        and len(loop.iter.args) == 1
        and len(loop.body) == 3
    ):
        return None
    efc_var = loop.target.id
    min_call = loop.iter.args[0]
    if not (
        isinstance(min_call, ast.Call)
        and len(min_call.args) == 2
        and (
            _is_wp_call(adj, min_call, "min")
            or (
                isinstance(min_call.func, ast.Name)
                and min_call.func.id == "min"
                and (
                    adj.resolve_path(["min"]) is builtins.min
                    or getattr(adj.resolve_path(["min"]), "key", None) == "min"
                )
            )
        )
    ):
        return None
    nefc_idx = njmax_idx = None
    a0, a1 = min_call.args
    c0 = _match_1d_sub(a0, w_name, arg_map, int32)
    c1 = _match_1d_sub(a1, w_name, arg_map, int32)
    if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
        nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
    elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
        nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    if nefc_idx is None or njmax_idx is None:
        return None

    s0, s1, s2 = loop.body
    if not (
        isinstance(s0, ast.Assign)
        and len(s0.targets) == 1
        and isinstance(s0.targets[0], ast.Name)
        and isinstance(s1, ast.Assign)
        and len(s1.targets) == 1
        and isinstance(s1.targets[0], ast.Name)
        and isinstance(s2, ast.AugAssign)
        and isinstance(s2.op, ast.Add)
        and isinstance(s2.target, ast.Name)
        and s2.target.id == sum_var
        and isinstance(s2.value, ast.BinOp)
        and isinstance(s2.value.op, ast.Mult)
        and isinstance(s2.value.left, ast.Name)
        and isinstance(s2.value.right, ast.Name)
        and {s2.value.left.id, s2.value.right.id} == {s0.targets[0].id, s1.targets[0].id}
    ):
        return None
    j_idx = _match_3d_sub(s0.value, w_name, efc_var, dof_name, arg_map, float32)
    force_idx = _match_2d_sub(s1.value, w_name, efc_var, arg_map, float32)
    if j_idx is None or force_idx is None:
        return None

    # body[idx_off + 2]: qfrc_constraint_out[w, dof] = sum_qfrc
    store_stmt = body[idx_off + 2]
    if not (
        isinstance(store_stmt, ast.Assign)
        and len(store_stmt.targets) == 1
        and isinstance(store_stmt.value, ast.Name)
        and store_stmt.value.id == sum_var
    ):
        return None
    qfrc_idx = _match_2d_sub(store_stmt.targets[0], w_name, dof_name, arg_map, float32)
    if qfrc_idx is None:
        return None

    return {
        "role": "qfrc_dense",
        "nefc_idx": nefc_idx,
        "njmax_idx": njmax_idx,
        "j_idx": j_idx,
        "force_idx": force_idx,
        "changed_idx": changed_idx,
        "done_idx": done_idx,
        "qfrc_idx": qfrc_idx,
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


def match_h_incremental_dense(adj) -> dict[str, Any] | None:
    """Structurally match the 2D (nworld, threads_per_world) dense incremental upper-triangle Hessian update kernel."""
    if (
        adj.kernel_dim != 2
        or adj.called_user_functions
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 4:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, tid_name = tid_names

    # body[1]: n_changes = quad_changed_count_in[w]
    if not (
        isinstance(body[1], ast.Assign)
        and len(body[1].targets) == 1
        and isinstance(body[1].targets[0], ast.Name)
    ):
        return None
    nchg_var = body[1].targets[0].id
    qcnt_idx = _match_1d_sub(body[1].value, w_name, arg_map, int32)
    if qcnt_idx is None:
        return None

    # body[2]: if n_changes == 0: return
    if not (
        isinstance(body[2], ast.If)
        and not body[2].orelse
        and len(body[2].body) == 1
        and isinstance(body[2].body[0], ast.Return)
        and body[2].body[0].value is None
        and isinstance(body[2].test, ast.Compare)
        and isinstance(body[2].test.left, ast.Name)
        and body[2].test.left.id == nchg_var
        and len(body[2].test.ops) == 1
        and isinstance(body[2].test.ops[0], ast.Eq)
        and len(body[2].test.comparators) == 1
        and _is_int_const(body[2].test.comparators[0], 0)
    ):
        return None

    # body[3]: for elementid in range(threadid, nv * (nv + 1) // 2, threads_per_world):
    outer = body[3]
    if not (
        isinstance(outer, ast.For)
        and not outer.orelse
        and isinstance(outer.target, ast.Name)
        and isinstance(outer.iter, ast.Call)
        and isinstance(outer.iter.func, ast.Name)
        and adj.resolve_path([outer.iter.func.id]) is builtins.range
        and len(outer.iter.args) == 3
        and isinstance(outer.iter.args[0], ast.Name)
        and outer.iter.args[0].id == tid_name
        and isinstance(outer.iter.args[2], ast.Name)
        and outer.iter.args[2].id in arg_map
        and arg_map[outer.iter.args[2].id][1] == int32
        and len(outer.body) == 5
    ):
        return None
    elem_var = outer.target.id
    tpw_idx = arg_map[outer.iter.args[2].id][0]

    # Match nv * (nv + 1) // 2
    lim = outer.iter.args[1]
    if not (
        isinstance(lim, ast.BinOp)
        and isinstance(lim.op, ast.FloorDiv)
        and _is_int_const(lim.right, 2)
        and isinstance(lim.left, ast.BinOp)
        and isinstance(lim.left.op, ast.Mult)
        and isinstance(lim.left.left, ast.Name)
        and lim.left.left.id in arg_map
        and arg_map[lim.left.left.id][1] == int32
        and isinstance(lim.left.right, ast.BinOp)
        and isinstance(lim.left.right.op, ast.Add)
        and isinstance(lim.left.right.left, ast.Name)
        and lim.left.right.left.id == lim.left.left.id
        and _is_int_const(lim.left.right.right, 1)
    ):
        return None
    nv_idx = arg_map[lim.left.left.id][0]

    # outer.body[0]: col = (int(wp.sqrt(float(1 + 8 * elementid))) - 1) // 2
    # outer.body[1]: row = elementid - (col * (col + 1)) // 2
    # outer.body[2]: delta = float(0.0)
    b0, b1, b2, inner, b4 = outer.body
    if not (
        isinstance(b0, ast.Assign)
        and len(b0.targets) == 1
        and isinstance(b0.targets[0], ast.Name)
        and isinstance(b1, ast.Assign)
        and len(b1.targets) == 1
        and isinstance(b1.targets[0], ast.Name)
        and isinstance(b1.value, ast.BinOp)
        and isinstance(b1.value.op, ast.Sub)
        and isinstance(b1.value.left, ast.Name)
        and b1.value.left.id == elem_var
        and isinstance(b2, ast.Assign)
        and len(b2.targets) == 1
        and isinstance(b2.targets[0], ast.Name)
        and _is_zero_float_expr(b2.value)
    ):
        return None
    col_var = b0.targets[0].id
    row_var = b1.targets[0].id
    delta_var = b2.targets[0].id

    # inner: for change_idx in range(n_changes):
    if not (
        isinstance(inner, ast.For)
        and not inner.orelse
        and isinstance(inner.target, ast.Name)
        and isinstance(inner.iter, ast.Call)
        and isinstance(inner.iter.func, ast.Name)
        and adj.resolve_path([inner.iter.func.id]) is builtins.range
        and len(inner.iter.args) == 1
        and isinstance(inner.iter.args[0], ast.Name)
        and inner.iter.args[0].id == nchg_var
        and len(inner.body) == 7
    ):
        return None
    ch_var = inner.target.id
    i0, i1, i2, i3, i4, i5, i6 = inner.body
    if not (
        isinstance(i0, ast.Assign)
        and len(i0.targets) == 1
        and isinstance(i0.targets[0], ast.Name)
        and isinstance(i1, ast.Assign)
        and len(i1.targets) == 1
        and isinstance(i1.targets[0], ast.Name)
        and isinstance(i2, ast.If)
        and isinstance(i3, ast.Assign)
        and len(i3.targets) == 1
        and isinstance(i3.targets[0], ast.Name)
        and isinstance(i4, ast.If)
        and isinstance(i5, ast.Assign)
        and len(i5.targets) == 1
        and isinstance(i5.targets[0], ast.Name)
        and isinstance(i6, ast.If)
        and len(i6.body) == 1
        and len(i6.orelse) == 1
        and isinstance(i6.body[0], ast.AugAssign)
        and isinstance(i6.body[0].op, ast.Add)
        and isinstance(i6.body[0].target, ast.Name)
        and i6.body[0].target.id == delta_var
        and isinstance(i6.orelse[0], ast.AugAssign)
        and isinstance(i6.orelse[0].op, ast.Sub)
        and isinstance(i6.orelse[0].target, ast.Name)
        and i6.orelse[0].target.id == delta_var
    ):
        return None
    efc_var = i0.targets[0].id
    qids_idx = _match_2d_sub(i0.value, w_name, ch_var, arg_map, int32)
    j_idx_r = _match_3d_sub(i1.value, w_name, efc_var, row_var, arg_map, float32)
    j_idx_c = _match_3d_sub(i3.value, w_name, efc_var, col_var, arg_map, float32)
    d_idx = _match_2d_sub(i5.value, w_name, efc_var, arg_map, float32)
    if qids_idx is None or j_idx_r is None or j_idx_r != j_idx_c or d_idx is None:
        return None

    # if efc_state[w, efcid] == ACTIVE_VAL:
    if not (
        isinstance(i6.test, ast.Compare)
        and len(i6.test.ops) == 1
        and isinstance(i6.test.ops[0], ast.Eq)
        and len(i6.test.comparators) == 1
    ):
        return None
    state_idx = _match_2d_sub(i6.test.left, w_name, efc_var, arg_map, int32)
    active_val = _resolve_int_const(adj, i6.test.comparators[0])
    if state_idx is None or active_val is None:
        return None

    # outer.body[4]: if delta != 0.0: ctx_h_out[w, row, col] += delta
    if not (
        isinstance(b4, ast.If)
        and not b4.orelse
        and len(b4.body) == 1
        and isinstance(b4.body[0], ast.AugAssign)
        and isinstance(b4.body[0].op, ast.Add)
        and isinstance(b4.body[0].value, ast.Name)
        and b4.body[0].value.id == delta_var
    ):
        return None
    h_idx = _match_3d_sub(b4.body[0].target, w_name, row_var, col_var, arg_map, float32)
    if h_idx is None:
        return None

    return {
        "role": "h_incremental_dense",
        "nv_idx": nv_idx,
        "j_idx": j_idx_r,
        "d_idx": d_idx,
        "state_idx": state_idx,
        "qids_idx": qids_idx,
        "qcnt_idx": qcnt_idx,
        "tpw_idx": tpw_idx,
        "h_idx": h_idx,
        "active_value": int(active_val),
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


# ---------------------------------------------------------------------------
# 2. Compact C++ / ctypes PersistentSolveArgs struct
# ---------------------------------------------------------------------------


class PersistentSolveArgs(ctypes.Structure):
    _fields_ = [
        # 42 device pointers (8-byte aligned)
        ("M_mulm_rowadr", ctypes.c_uint64),
        ("M_mulm_entry", ctypes.c_uint64),
        ("M_in", ctypes.c_uint64),
        ("opt_tol", ctypes.c_uint64),
        ("opt_ls_tol", ctypes.c_uint64),
        ("ne_in", ctypes.c_uint64),
        ("nf_in", ctypes.c_uint64),
        ("nefc_in", ctypes.c_uint64),
        ("qfrc_smooth", ctypes.c_uint64),
        ("efc_J_rownnz", ctypes.c_uint64),
        ("efc_J_rowadr", ctypes.c_uint64),
        ("efc_J_colind", ctypes.c_uint64),
        ("efc_J", ctypes.c_uint64),
        ("efc_D", ctypes.c_uint64),
        ("efc_frictionloss", ctypes.c_uint64),
        ("inertia_scale", ctypes.c_uint64),
        ("search_unchanged", ctypes.c_uint64),
        ("Jaref", ctypes.c_uint64),
        ("search", ctypes.c_uint64),
        ("search_dot", ctypes.c_uint64),
        ("mv", ctypes.c_uint64),
        ("jv", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
        ("qacc", ctypes.c_uint64),
        ("Ma", ctypes.c_uint64),
        ("overflow", ctypes.c_uint64),
        ("improvement", ctypes.c_uint64),
        ("alpha", ctypes.c_uint64),
        ("ls_exhausted", ctypes.c_uint64),
        ("qfrc_constraint", ctypes.c_uint64),
        ("efc_force", ctypes.c_uint64),
        ("efc_state", ctypes.c_uint64),
        ("quad_changed_ids", ctypes.c_uint64),
        ("quad_changed_count", ctypes.c_uint64),
        ("state_changed_count", ctypes.c_uint64),
        ("grad", ctypes.c_uint64),
        ("grad_dot", ctypes.c_uint64),
        ("newton_decrement", ctypes.c_uint64),
        ("grad_scale", ctypes.c_uint64),
        ("H", ctypes.c_uint64),
        ("solver_niter", ctypes.c_uint64),
        ("nsolving", ctypes.c_uint64),
        ("M_colind", ctypes.c_uint64),
        ("M_hinit_i", ctypes.c_uint64),
        ("efc_aref", ctypes.c_uint64),
        # 36 int32 scalars & element strides (4-byte aligned)
        ("nworld", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("njmax", ctypes.c_int32),
        ("opt_iterations", ctypes.c_int32),
        ("opt_tol_len", ctypes.c_int32),
        ("opt_ls_tol_len", ctypes.c_int32),
        ("overflow_ls_bit", ctypes.c_int32),
        ("overflow_iter_bit", ctypes.c_int32),
        ("h_shape1", ctypes.c_int32),
        ("h_shape2", ctypes.c_int32),
        ("j_flat_len", ctypes.c_int32),
        ("qids_cols", ctypes.c_int32),
        ("s0_M", ctypes.c_int32),
        ("s0_qfrc_smooth", ctypes.c_int32),
        ("s0_rownnz", ctypes.c_int32),
        ("s0_rowadr", ctypes.c_int32),
        ("s0_colind", ctypes.c_int32),
        ("s0_J", ctypes.c_int32),
        ("s0_D", ctypes.c_int32),
        ("s0_floss", ctypes.c_int32),
        ("s0_Jaref", ctypes.c_int32),
        ("s0_search", ctypes.c_int32),
        ("s0_mv", ctypes.c_int32),
        ("s0_jv", ctypes.c_int32),
        ("s0_qacc", ctypes.c_int32),
        ("s0_Ma", ctypes.c_int32),
        ("s0_qfrc_constraint", ctypes.c_int32),
        ("s0_efc_force", ctypes.c_int32),
        ("s0_efc_state", ctypes.c_int32),
        ("s0_qids", ctypes.c_int32),
        ("s0_grad", ctypes.c_int32),
        ("s0_H", ctypes.c_int32),
        ("s1_H", ctypes.c_int32),
        ("s1_J", ctypes.c_int32),
        ("nC", ctypes.c_int32),
        ("s0_aref", ctypes.c_int32),
    ]


# ---------------------------------------------------------------------------
# 3. Persistent Wave32-per-World HIP Kernel Codegen & Disk/Memory Cache
# ---------------------------------------------------------------------------

_KERNEL_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}


def _emit_persistent_solver_cu(
    tile_size: int,
    nv_const: int,
    ls_iterations: int,
    upper: bool,
    skip_noflip: bool,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    is_sparse: bool = True,
    rc_cap: int = 128,
    always_rc: bool = False,
    fuse_init: bool = False,
    subwave_size: int = 32,
) -> tuple[str, str]:
    upper_s = "true" if upper else "false"
    skip_s = "true" if skip_noflip else "false"
    sparse_s = "true" if is_sparse else "false"
    always_rc_s = "true" if always_rc else "false"
    fuse_init_s = "true" if fuse_init else "false"
    if subwave_size not in (8, 16, 32):
        raise ValueError("Unsupported HIP subwave size")
    if subwave_size == 8 and not (
        fuse_init and not is_sparse and always_rc and rc_cap == 8 and 1 <= nv_const <= tile_size <= 8
    ):
        raise ValueError("Eight-lane solves require a dense fused system with one row chunk")
    sub_shift = subwave_size.bit_length() - 1
    worlds_per_wg = 128 // subwave_size
    block_dim = 128
    tri_nv = (nv_const * (nv_const + 1)) >> 1
    lds_h_cols = tri_nv if fuse_init else 1
    no_lds_buf = (not is_sparse) and (subwave_size == 32) and (nv_const > 0) and (nv_const <= 32) and (rc_cap >= nv_const)
    lds_buf_cols = 1 if no_lds_buf else (nv_const if nv_const > 0 else 1)
    # Keep total static LDS <= 16,384 B (4 WG/CU on gfx1201's 64 KB LDS/CU) when
    # shrinking rc_cap to a multiple of subwave_size still leaves >= max(96, lds_buf_cols) rows.
    cache_d_in_lds = True
    lds_bytes = worlds_per_wg * (lds_buf_cols + 3 * rc_cap + lds_h_cols) * 4
    if lds_bytes > 16384:
        max_rc_floats = (16384 // (4 * worlds_per_wg)) - lds_buf_cols - lds_h_cols
        budget_rc = (max_rc_floats // 3) & ~(subwave_size - 1)
        if budget_rc >= max(96, lds_buf_cols) and budget_rc < rc_cap:
            rc_cap = budget_rc
            always_rc = False
            always_rc_s = "false"
    # General LDS occupancy boost: drop lds_D (read-only per world, L1-cached) and, when
    # !always_rc, optionally tighten rc_cap (multiple of 4, >= max(64, nv_const)) whenever
    # doing so unlocks an additional WG/CU on a 64 KB LDS CU.
    lds_with_d = worlds_per_wg * (lds_buf_cols + 3 * rc_cap + lds_h_cols) * 4
    lds_no_d = worlds_per_wg * (lds_buf_cols + 1 + 2 * rc_cap + lds_h_cols) * 4
    wg_with_d = 65536 // lds_with_d if lds_with_d > 0 else 16
    wg_no_d = 65536 // lds_no_d if lds_no_d > 0 else 16
    if wg_no_d > wg_with_d and wg_with_d < 6:
        cache_d_in_lds = False
    elif (not always_rc) and rc_cap > 64 and wg_with_d < 6:
        target_wg = wg_with_d + 1
        max_floats_per_w = (65536 // target_wg) // (4 * worlds_per_wg)
        cand_rc = ((max_floats_per_w - lds_buf_cols - 1 - lds_h_cols) // 2) & ~3
        if cand_rc >= max(64, nv_const) and cand_rc < rc_cap:
            cache_d_in_lds = False
            rc_cap = cand_rc
    rc_chunks = (rc_cap + subwave_size - 1) >> sub_shift
    lds_d_cols = rc_cap if cache_d_in_lds else 1
    final_lds_bytes = worlds_per_wg * (lds_buf_cols + lds_d_cols + 2 * rc_cap + lds_h_cols) * 4
    scalarize_wave = (subwave_size == 32) and (final_lds_bytes <= 13104)
    lb_min = 10 if (final_lds_bytes <= 13104 and nv_const <= 32) else 8
    min_blocks = 20 if nv_const <= 24 else (16 if nv_const <= 48 else 4)
    fi_suf = "_fi1" if fuse_init else ""
    sw_suf = f"_sw{subwave_size}" if subwave_size != 32 else ""
    kernel_name = (
        f"wp_hip_persistent_wave32_solver_t{tile_size}_nv{nv_const}_ls{ls_iterations}"
        f"_u{int(upper)}_sn{int(skip_noflip)}_sp{int(is_sparse)}_rc{rc_cap}_ar{int(always_rc)}{fi_suf}{sw_suf}"
    )
    # Enable row-local DPP fused updates for all wave32 Cholesky tiles (nv <= 48).
    chol_config = "#define WP_HIP_FUSE_CHOL_ROWS\n" if nv_const <= 48 else ""
    src = f"""{chol_config}#define WP_NO_BFLOAT16
#define WP_TILE_BLOCK_DIM 32
#define WP_NO_CRT
#include "builtin.h"

struct PersistentSolveArgs {{
    const wp::int32* M_mulm_rowadr;
    const wp::uint64* M_mulm_entry;
    const float* M_in;
    const float* opt_tol;
    const float* opt_ls_tol;
    const wp::int32* ne_in;
    const wp::int32* nf_in;
    const wp::int32* nefc_in;
    const float* qfrc_smooth;
    const wp::int32* efc_J_rownnz;
    const wp::int32* efc_J_rowadr;
    const wp::int32* efc_J_colind;
    const float* efc_J;
    const float* efc_D;
    const float* efc_frictionloss;
    const float* inertia_scale;
    unsigned char* search_unchanged;
    float* Jaref;
    float* search;
    float* search_dot;
    float* mv;
    float* jv;
    unsigned char* done;
    float* qacc;
    float* Ma;
    wp::int32* overflow;
    float* improvement;
    float* alpha;
    unsigned char* ls_exhausted;
    float* qfrc_constraint;
    float* efc_force;
    wp::int32* efc_state;
    wp::int32* quad_changed_ids;
    wp::int32* quad_changed_count;
    wp::int32* state_changed_count;
    float* grad;
    float* grad_dot;
    float* newton_decrement;
    float* grad_scale;
    float* H;
    wp::int32* solver_niter;
    wp::int32* nsolving;
    const wp::int32* M_colind;
    const wp::int32* M_hinit_i;
    const float* efc_aref;

    wp::int32 nworld;
    wp::int32 nv;
    wp::int32 njmax;
    wp::int32 opt_iterations;
    wp::int32 opt_tol_len;
    wp::int32 opt_ls_tol_len;
    wp::int32 overflow_ls_bit;
    wp::int32 overflow_iter_bit;
    wp::int32 h_shape1;
    wp::int32 h_shape2;
    wp::int32 j_flat_len;
    wp::int32 qids_cols;
    wp::int32 s0_M;
    wp::int32 s0_qfrc_smooth;
    wp::int32 s0_rownnz;
    wp::int32 s0_rowadr;
    wp::int32 s0_colind;
    wp::int32 s0_J;
    wp::int32 s0_D;
    wp::int32 s0_floss;
    wp::int32 s0_Jaref;
    wp::int32 s0_search;
    wp::int32 s0_mv;
    wp::int32 s0_jv;
    wp::int32 s0_qacc;
    wp::int32 s0_Ma;
    wp::int32 s0_qfrc_constraint;
    wp::int32 s0_efc_force;
    wp::int32 s0_efc_state;
    wp::int32 s0_qids;
    wp::int32 s0_grad;
    wp::int32 s0_H;
    wp::int32 s1_H;
    wp::int32 s1_J;
    wp::int32 nC;
    wp::int32 s0_aref;
}};

namespace {{

constexpr int kTileSize = {tile_size};
constexpr int kNv = {nv_const};
constexpr int kLsIters = {ls_iterations};
constexpr bool kUpper = {upper_s};
constexpr bool kSkipNoflip = {skip_s};
constexpr bool kIsSparse = {sparse_s};
constexpr bool kFuseInit = {fuse_init_s};
constexpr int kTriTile = (kTileSize * (kTileSize + 1)) >> 1;
constexpr int kTriNv = (kNv * (kNv + 1)) >> 1;
constexpr int kRcCap = {rc_cap};
constexpr int kRcSlots = {(rc_cap + 31) // 32};
constexpr int kRcChunks = {rc_chunks};
constexpr int kSubWave = {subwave_size};
constexpr int kSubShift = {sub_shift};
constexpr int kWorldsPerWg = {worlds_per_wg};
constexpr bool kScalarizeWave = {"true" if scalarize_wave else "false"};
constexpr bool kNoLdsBuf = {"true" if no_lds_buf else "false"};
constexpr int kLdsBufCols = {lds_buf_cols};
constexpr bool kAlwaysRc = {always_rc_s};
constexpr bool kCacheDInLds = {"true" if cache_d_in_lds else "false"};
constexpr int kLdsDLen = kCacheDInLds ? kRcCap : 1;
constexpr int kStSat = {st_sat};
constexpr int kStQuad = {st_quad};
constexpr int kStLneg = {st_lneg};
constexpr int kStLpos = {st_lpos};
constexpr float kMjMinval = 1.0e-15f;
constexpr float kMjMaxval = 1.0e10f;
constexpr float kAlphaNoiseEps = 8.0f * 1.1920929e-07f;

__device__ __forceinline__ float ps_safe_div(float x, float y) {{
    return x / ((y != 0.0f) ? y : kMjMinval);
}}

__device__ __forceinline__ float ps_wave_sum_f32(float v) {{
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
    // A DPP row rotation would cross the boundary between eight-lane systems.
    if constexpr (kSubWave == 8) return v + __shfl_xor(v, 4, 8);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
    if constexpr (kSubWave == 32) {{
        const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
        const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
        return lo + hi;
    }}
    return v;
}}

__device__ __forceinline__ int ps_wave_sum_i32(int v) {{
    v += __builtin_amdgcn_mov_dpp(v, 0xb1, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x4e, 0xf, 0xf, true);
    if constexpr (kSubWave == 8) return v + __shfl_xor(v, 4, 8);
    v += __builtin_amdgcn_mov_dpp(v, 0x164, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x168, 0xf, 0xf, true);
    if constexpr (kSubWave == 32) {{
        return __builtin_amdgcn_readlane(v, 0) + __builtin_amdgcn_readlane(v, 16);
    }}
    return v;
}}

template <int N, bool Upper, typename LoadTri>
__device__ __forceinline__ void ps_subwave_cholesky_solve_reg_core(float& val0, LoadTri load_tri) {{
    static_assert(N >= 2 && N <= kSubWave, "The Cholesky tile must fit in one subgroup");
    const int lane = static_cast<int>(threadIdx.x & (kSubWave - 1));
    auto read_subwave_lane = [](float value, int source) {{
        return __shfl(value, source, kSubWave);
    }};
    float factors[N];
    float my_solve_inv_diag = 1.0f;
    wp::hip_chol_columns<N>([&](auto tag) {{
        constexpr int j = decltype(tag)::value;
        float value = (lane >= j && lane < N) ? load_tri(lane, j) : 0.0f;
#pragma unroll
        for (int k = 0; k < j; ++k) {{
#if defined(__gfx1201__)
            if constexpr (kSubWave == 16) {{
                // Both 16-lane half-waves independently broadcast their own lane j via DPP.
                asm("v_fmac_f32_dpp %0, -%1, %1 row_share:%2" : "+v"(value) : "v"(factors[k]), "n"(j));
                continue;
            }}
#endif
            value -= factors[k] * read_subwave_lane(factors[k], j);
        }}
        const float diag_sq = read_subwave_lane(value, j);
        const float inv_diag = (diag_sq > 0.0f) ? rsqrtf(diag_sq) : 0.0f;
        const float diag = diag_sq * inv_diag;
        const float solve_inv_diag = (diag_sq > 0.0f) ? inv_diag : 1.0f;
        if (lane == j) my_solve_inv_diag = solve_inv_diag;
        factors[j] = (lane == j) ? diag : value * inv_diag;
        if (lane == j) val0 *= solve_inv_diag;
        const float pivot = read_subwave_lane(val0, j);
        if (lane > j && lane < N) val0 -= factors[j] * pivot;
        __builtin_amdgcn_sched_barrier(0);
    }});
    if (lane == N - 1) val0 *= my_solve_inv_diag;
#pragma unroll
    for (int i = N - 2; i >= 0; --i) {{
        float dot;
        if (i == N - 2) {{
            dot = read_subwave_lane(factors[i] * val0, N - 1);
        }} else {{
            const float prod = (lane > i && lane < N) ? (factors[i] * val0) : 0.0f;
            dot = ps_wave_sum_f32(prod);
        }}
        if (lane == i) val0 = (val0 - dot) * my_solve_inv_diag;
    }}
}}

__device__ __forceinline__ void ps_wave_barrier() {{
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}}

__device__ __forceinline__ float ps_readlane_f32(float v, int src) {{
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src));
}}

struct Vec3f {{
    float x, y, z;
    __device__ __forceinline__ Vec3f() : x(0.0f), y(0.0f), z(0.0f) {{}}
    __device__ __forceinline__ Vec3f(float a, float b, float c) : x(a), y(b), z(c) {{}}
    __device__ __forceinline__ Vec3f operator+(const Vec3f& o) const {{ return Vec3f(x + o.x, y + o.y, z + o.z); }}
    __device__ __forceinline__ Vec3f& operator+=(const Vec3f& o) {{ x += o.x; y += o.y; z += o.z; return *this; }}
}};

__device__ __forceinline__ bool ps_in_bracket(const Vec3f& x, const Vec3f& y) {{
    return (x.y < y.y && y.y < 0.0f) || (x.y > y.y && y.y > 0.0f);
}}

__device__ __forceinline__ Vec3f ps_eval_pt(float q1, float q2, float alpha) {{
    float aq2 = alpha * q2;
    return Vec3f(alpha * aq2 + alpha * q1, 2.0f * aq2 + q1, 2.0f * q2);
}}

__device__ __forceinline__ Vec3f ps_eval_direct_shifted(float jaref, float jv, float d, float alpha, float offset) {{
    float jvD = jv * d;
    float h = jv * jvD;
    float ah = alpha * h;
    return Vec3f(alpha * (jvD * jaref + 0.5f * ah) + offset, jvD * jaref + ah, h);
}}

__device__ __forceinline__ float ps_floss_cost_diff(float start, float dx, float f, float rf, float d) {{
    float x = start + dx;
    if (-rf < start && start < rf && -rf < x && x < rf) {{
        return 0.5f * d * dx * (x + start);
    }}
    if (start <= -rf && x <= -rf) return -f * dx;
    if (start >= rf && x >= rf) return f * dx;
    if (-rf < start && start < rf) {{
        float gap = (x >= rf) ? (rf - start) : (rf + start);
        return ((x >= rf) ? (f * dx) : (-f * dx)) - 0.5f * d * gap * gap;
    }}
    if (-rf < x && x < rf) {{
        float abs_x = fabsf(x);
        if (x * start >= 0.0f) {{
            float gap = rf - abs_x;
            return ((start >= rf) ? (f * dx) : (-f * dx)) + 0.5f * d * gap * gap;
        }}
        return -(f * (fabsf(start) - rf) + 0.5f * d * (rf - abs_x) * (rf + abs_x));
    }}
    return ((x >= rf) ? f : -f) * (x + start);
}}

__device__ __forceinline__ Vec3f ps_floss_shifted_one(
    float start, float dx, float f, float rf, float d, float jvD, float h, float f_jv)
{{
    float x = start + dx;
    float cost = ps_floss_cost_diff(start, dx, f, rf, d);
    if (-rf < x && x < rf) return Vec3f(cost, jvD * x, h);
    if (x <= -rf) return Vec3f(cost, -f_jv, 0.0f);
    return Vec3f(cost, f_jv, 0.0f);
}}

__device__ __forceinline__ Vec3f ps_eval_efc_alpha0(
    int efcid, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        if (ja < 0.0f) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }}
        return Vec3f(0.0f, 0.0f, 0.0f);
    }}
    if (efcid >= ne) {{
        float rf = ps_safe_div(fl, d);
        if (-rf < ja && ja < rf) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }} else if (ja <= -rf) {{
            return Vec3f(fl * (-0.5f * rf - ja), -fl * jv, 0.0f);
        }} else {{
            return Vec3f(fl * (-0.5f * rf + ja), fl * jv, 0.0f);
        }}
    }}
    float jvD = jv * d;
    return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
}}

__device__ __forceinline__ Vec3f ps_eval_efc_1alpha(
    int efcid, float alpha, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        float x = ja + alpha * jv;
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        if (x < 0.0f) return ps_eval_direct_shifted(ja, jv, d, alpha, offset);
        return Vec3f(-cost0, 0.0f, 0.0f);
    }}
    if (efcid >= ne) {{
        float rf = ps_safe_div(fl, d);
        float jvD = jv * d;
        return ps_floss_shifted_one(ja, alpha * jv, fl, rf, d, jvD, jv * jvD, fl * jv);
    }}
    return ps_eval_direct_shifted(ja, jv, d, alpha, 0.0f);
}}

__device__ __forceinline__ void ps_eval_efc_3alphas(
    int efcid, float a_lo, float a_hi, float a_mid, int ne, int nf,
    float d, float fl, float ja, float jv,
    Vec3f& out_lo, Vec3f& out_hi, Vec3f& out_mid)
{{
    if (efcid >= ne + nf) {{
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        float jvD = jv * d;
        float g0 = jvD * ja;
        float h = jv * jvD;
        if (ja + a_lo * jv < 0.0f) {{
            float ah = a_lo * h;
            out_lo += Vec3f(a_lo * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_lo.x -= cost0;
        }}
        if (ja + a_hi * jv < 0.0f) {{
            float ah = a_hi * h;
            out_hi += Vec3f(a_hi * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_hi.x -= cost0;
        }}
        if (ja + a_mid * jv < 0.0f) {{
            float ah = a_mid * h;
            out_mid += Vec3f(a_mid * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_mid.x -= cost0;
        }}
        return;
    }}
    if (efcid >= ne) {{
        float rf = ps_safe_div(fl, d);
        float jvD = jv * d;
        float h = jv * jvD;
        float f_jv = fl * jv;
        out_lo += ps_floss_shifted_one(ja, a_lo * jv, fl, rf, d, jvD, h, f_jv);
        out_hi += ps_floss_shifted_one(ja, a_hi * jv, fl, rf, d, jvD, h, f_jv);
        out_mid += ps_floss_shifted_one(ja, a_mid * jv, fl, rf, d, jvD, h, f_jv);
        return;
    }}
    float jvD = jv * d;
    float g0 = jvD * ja;
    float h = jv * jvD;
    float ah_lo = a_lo * h;
    float ah_hi = a_hi * h;
    float ah_mid = a_mid * h;
    out_lo += Vec3f(a_lo * (g0 + 0.5f * ah_lo), g0 + ah_lo, h);
    out_hi += Vec3f(a_hi * (g0 + 0.5f * ah_hi), g0 + ah_hi, h);
    out_mid += Vec3f(a_mid * (g0 + 0.5f * ah_mid), g0 + ah_mid, h);
}}

__device__ __forceinline__ void ps_eval_constraint(
    bool is_eq, bool is_fr, float ja, float d, float fl, float& out_force, int& out_state)
{{
    if (is_eq) {{
        out_force = -d * ja;
        out_state = kStQuad;
        return;
    }}
    if (is_fr) {{
        float rf = ps_safe_div(fl, d);
        if (ja <= -rf) {{
            out_force = fl;
            out_state = kStLneg;
        }} else if (ja >= rf) {{
            out_force = -fl;
            out_state = kStLpos;
        }} else {{
            out_force = -d * ja;
            out_state = kStQuad;
        }}
        return;
    }}
    if (ja >= 0.0f) {{
        out_force = 0.0f;
        out_state = kStSat;
    }} else {{
        out_force = -d * ja;
        out_state = kStQuad;
    }}
}}

// Incremental Hessian update (batched 4-row wave32 non-atomic fast path + atomic fallback).
__device__ __forceinline__ void ps_inc_hessian(
    const wp::int32* __restrict__ qids_w,
    int qcnt,
    const float* __restrict__ D_w,
    const wp::int32* __restrict__ state_w,
    const wp::int32* __restrict__ rownnz_w,
    const wp::int32* __restrict__ rowadr_w,
    const wp::int32* __restrict__ colind_w,
    const float* __restrict__ J_w,
    float* __restrict__ H_w,
    int h_rows,
    int h_cols,
    int h_s1,
    int flat_len,
    int qids_cols,
    int lane)
{{
    int change_idx = 0;
    while (change_idx < qcnt) {{
        const int efcid = qids_w[change_idx];
        const float D = D_w[efcid];
        const float sign = (state_w[efcid] == kStQuad) ? D : -D;
        const int rownnz = rownnz_w[efcid];
        const int rowadr = rowadr_w[efcid];
        const int n_entries = (rownnz * (rownnz + 1)) >> 1;

        bool fast_ok = (rownnz > 0 && rownnz <= 32 && rowadr >= 0 && rowadr + rownnz <= flat_len && h_rows <= 128);
        int my_col = -1;
        float my_j0 = 0.0f;
        if (fast_ok) {{
            my_col = (lane < rownnz) ? colind_w[rowadr + lane] : -1;
            my_j0 = (sign != 0.0f && lane < rownnz) ? J_w[rowadr + lane] : 0.0f;
            const bool ok_col = (lane >= rownnz) || (my_col >= 0 && my_col < h_rows && my_col < h_cols);
            if (!__all(ok_col)) {{
                fast_ok = false;
            }} else {{
                unsigned long long lo = (lane < rownnz && my_col < 64) ? (1ull << my_col) : 0ull;
                unsigned long long hi = (lane < rownnz && my_col >= 64) ? (1ull << (my_col - 64)) : 0ull;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {{
                    lo |= __shfl_xor(lo, off, 32);
                    hi |= __shfl_xor(hi, off, 32);
                }}
                if (static_cast<int>(__popcll(lo) + __popcll(hi)) != rownnz) fast_ok = false;
            }}
        }}

        if (fast_ok) {{
            float s_k[4] = {{ sign, 0.0f, 0.0f, 0.0f }};
            float j_k[4] = {{ my_j0, 0.0f, 0.0f, 0.0f }};
            int batch_n = 1;
            bool any_nz = (sign != 0.0f);
            const int max_b = ((qcnt - change_idx) < 4) ? (qcnt - change_idx) : 4;
            for (int k = 1; k < max_b; ++k) {{
                const int nidx = change_idx + k;
                if (nidx >= qids_cols) break;
                const int nefc = qids_w[nidx];
                if (rownnz_w[nefc] != rownnz) break;
                const int nadr = rowadr_w[nefc];
                if (nadr < 0 || nadr + rownnz > flat_len) break;
                const int ncol = (lane < rownnz) ? colind_w[nadr + lane] : -1;
                if (!__all(ncol == my_col)) break;
                const float nD = D_w[nefc];
                const float ns = (state_w[nefc] == kStQuad) ? nD : -nD;
                s_k[k] = ns;
                j_k[k] = (ns != 0.0f && lane < rownnz) ? J_w[nadr + lane] : 0.0f;
                any_nz = any_nz || (ns != 0.0f);
                batch_n = k + 1;
            }}
            if (any_nz) {{
                for (int base = 0; base < n_entries; base += 32) {{
                    const int entry = base + lane;
                    const int clamped = (entry < n_entries) ? entry : 0;
                    const int ii = wp::hip_inc_tri_c(clamped);
                    const int jj = clamped - ((ii * (ii + 1)) >> 1);
                    const int ci = __shfl(my_col, ii, 32);
                    const int cj = __shfl(my_col, jj, 32);
                    float hval = s_k[0] * __shfl(j_k[0], ii, 32) * __shfl(j_k[0], jj, 32);
                    if (batch_n > 1) hval += s_k[1] * __shfl(j_k[1], ii, 32) * __shfl(j_k[1], jj, 32);
                    if (batch_n > 2) hval += s_k[2] * __shfl(j_k[2], ii, 32) * __shfl(j_k[2], jj, 32);
                    if (batch_n > 3) hval += s_k[3] * __shfl(j_k[3], ii, 32) * __shfl(j_k[3], jj, 32);
                    if (entry < n_entries && hval != 0.0f) {{
                        const int r = (ci < cj) ? ci : cj;
                        const int c = (ci < cj) ? cj : ci;
                        H_w[r * h_s1 + c] += hval;
                    }}
                }}
            }}
            change_idx += batch_n;
        }} else {{
            for (int entry = lane; entry < n_entries; entry += 32) {{
                const int ii = static_cast<int>((sqrtf(static_cast<float>(8 * entry + 1)) - 1.0f) * 0.5f);
                const int jj = entry - ((ii * (ii + 1)) >> 1);
                const float hval = sign * J_w[rowadr + ii] * J_w[rowadr + jj];
                if (hval != 0.0f) {{
                    const int ci = colind_w[rowadr + ii];
                    const int cj = colind_w[rowadr + jj];
                    const int r = (ci < cj) ? ci : cj;
                    const int c = (ci < cj) ? cj : ci;
                    ::atomicAdd(&H_w[r * h_s1 + c], hval);
                }}
            }}
            change_idx += 1;
        }}
    }}
}}

// Dense incremental upper-triangle Hessian update (batched 4-row wave32 shuffle for kNv <= 32, LDS for 33..48).
__device__ __forceinline__ void ps_inc_hessian_dense(
    const wp::int32* __restrict__ qids_w,
    int qcnt,
    const float* __restrict__ D_w,
    const wp::int32* __restrict__ state_w,
    const float* __restrict__ J_w,
    size_t s1_J,
    float* __restrict__ H_w,
    int h_s1,
    int qids_cols,
    float* __restrict__ lds_j,
    int lane)
{{
    const int n_changes = (qcnt < qids_cols) ? qcnt : qids_cols;
    constexpr int kTriEntries = (kNv * (kNv + 1)) >> 1;
    if constexpr (kNv <= 32) {{
        int change_idx = 0;
        while (change_idx < n_changes) {{
            const int max_b = ((n_changes - change_idx) < 2) ? (n_changes - change_idx) : 2;
            float s_k[2] = {{ 0.0f, 0.0f }};
            float j_k[2] = {{ 0.0f, 0.0f }};
            bool any_nz = false;
            for (int k = 0; k < max_b; ++k) {{
                const int efcid = qids_w[change_idx + k];
                const float D = D_w[efcid];
                const float sign = (state_w[efcid] == kStQuad) ? D : -D;
                s_k[k] = sign;
                if (sign != 0.0f) {{
                    any_nz = true;
                    if (lane < kNv) {{
                        j_k[k] = J_w[static_cast<size_t>(efcid) * s1_J + lane];
                    }}
                }}
            }}
            if (any_nz) {{
                for (int base = 0; base < kTriEntries; base += 32) {{
                    const int entry = base + lane;
                    const int clamped = (entry < kTriEntries) ? entry : 0;
                    const int col = wp::hip_inc_tri_c(clamped);
                    const int row = clamped - ((col * (col + 1)) >> 1);
                    float delta = s_k[0] * __shfl(j_k[0], row, 32) * __shfl(j_k[0], col, 32);
                    if (max_b > 1) delta += s_k[1] * __shfl(j_k[1], row, 32) * __shfl(j_k[1], col, 32);
                    if (entry < kTriEntries && delta != 0.0f) {{
                        H_w[row * h_s1 + col] += delta;
                    }}
                }}
            }}
            change_idx += max_b;
        }}
    }} else {{
        for (int change_idx = 0; change_idx < n_changes; ++change_idx) {{
            const int efcid = qids_w[change_idx];
            const float D = D_w[efcid];
            const float sign = (state_w[efcid] == kStQuad) ? D : -D;
            if (sign == 0.0f) continue;
            const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
            if (lane < kNv) lds_j[lane] = J_row[lane];
            if (lane + 32 < kNv) lds_j[lane + 32] = J_row[lane + 32];
            ps_wave_barrier();
            for (int entry = lane; entry < kTriEntries; entry += 32) {{
                const int col = static_cast<int>((sqrtf(static_cast<float>(8 * entry + 1)) - 1.0f) * 0.5f);
                const int row = entry - ((col * (col + 1)) >> 1);
                const float delta = sign * lds_j[row] * lds_j[col];
                if (delta != 0.0f) {{
                    H_w[row * h_s1 + col] += delta;
                }}
            }}
            ps_wave_barrier();
        }}
    }}
}}

__device__ __forceinline__ int ps_tri_col_py(int entry) {{
    if (entry < 528) return wp::hip_inc_tri_c(entry);
    int c = static_cast<int>((sqrtf(static_cast<float>(8 * entry + 1)) - 1.0f) * 0.5f);
    if (((c + 1) * (c + 2)) >> 1 <= entry) ++c;
    if ((c * (c + 1)) >> 1 > entry) --c;
    return c;
}}

__device__ __forceinline__ int ps_select_nth_bit(unsigned int mask, int n) {{
    int pos = 0;
    int c = __popc(mask & 0x0000FFFFu);
    if (n >= c) {{ n -= c; pos += 16; mask >>= 16; }}
    c = __popc(mask & 0x00FFu);
    if (n >= c) {{ n -= c; pos += 8; mask >>= 8; }}
    c = __popc(mask & 0x0Fu);
    if (n >= c) {{ n -= c; pos += 4; mask >>= 4; }}
    c = __popc(mask & 0x3u);
    if (n >= c) {{ n -= c; pos += 2; mask >>= 2; }}
    if (n >= static_cast<int>(mask & 1u)) {{ pos += 1; }}
    return pos;
}}

__device__ __forceinline__ void ps_inc_hessian_dense_lds(
    const wp::int32* __restrict__ qids_w,
    int qcnt,
    const float* __restrict__ D_w,
    const wp::int32* __restrict__ state_w,
    const float* __restrict__ J_w,
    size_t s1_J,
    float* __restrict__ H_tri,
    int qids_cols,
    float* __restrict__ lds_j,
    int lane)
{{
    const int n_changes = (qcnt < qids_cols) ? qcnt : qids_cols;
    if constexpr (kNv <= 32) {{
        const unsigned int lower_mask_h = (1u << lane) - 1u;
        int change_idx = 0;
        while (change_idx < n_changes) {{
            const int max_b = ((n_changes - change_idx) < 4) ? (n_changes - change_idx) : 4;
            float s_k[4] = {{ 0.0f, 0.0f, 0.0f, 0.0f }};
            float j_k[4] = {{ 0.0f, 0.0f, 0.0f, 0.0f }};
            int n_b = 0;
            unsigned int nz_mask = 0u;
            for (int k = 0; k < max_b; ++k) {{
                const int efcid = qids_w[change_idx + k];
                const float D = D_w[efcid];
                const float sign = (state_w[efcid] == kStQuad) ? D : -D;
                if (sign != 0.0f) {{
                    const float j_l = (lane < kNv) ? J_w[static_cast<size_t>(efcid) * s1_J + lane] : 0.0f;
                    const unsigned int rmask_raw = __ballot(j_l != 0.0f);
                    const unsigned int rmask = (kSubWave < 32)
                        ? ((rmask_raw >> (threadIdx.x & (32 - kSubWave))) & (0xffffffffu >> (32 - kSubWave)))
                        : rmask_raw;
                    const int rcnt = __popc(rmask);
                    if (rcnt == 1) {{
                        if (j_l != 0.0f) H_tri[((lane * (lane + 1)) >> 1) + lane] += sign * j_l * j_l;
                    }} else if (rcnt > 1) {{
                        s_k[n_b] = sign;
                        j_k[n_b] = j_l;
                        nz_mask |= rmask;
                        ++n_b;
                    }}
                }}
            }}
            if (n_b > 0) {{
                const int n_nz = __popc(nz_mask);
                const int d_lane = (lane < n_nz) ? ps_select_nth_bit(nz_mask, lane) : 0;
                const int n_tri_nz = (n_nz * (n_nz + 1)) >> 1;
                for (int base = 0; base < n_tri_nz; base += kSubWave) {{
                    const int entry = base + lane;
                    const int clamped = (entry < n_tri_nz) ? entry : 0;
                    const int bc = wp::hip_inc_tri_c(clamped);
                    const int br = clamped - ((bc * (bc + 1)) >> 1);
                    const int row = __shfl(d_lane, br, kSubWave);
                    const int col = __shfl(d_lane, bc, kSubWave);
                    float delta = s_k[0] * __shfl(j_k[0], row, kSubWave) * __shfl(j_k[0], col, kSubWave);
                    if (n_b > 1) delta += s_k[1] * __shfl(j_k[1], row, kSubWave) * __shfl(j_k[1], col, kSubWave);
                    if (n_b > 2) delta += s_k[2] * __shfl(j_k[2], row, kSubWave) * __shfl(j_k[2], col, kSubWave);
                    if (n_b > 3) delta += s_k[3] * __shfl(j_k[3], row, kSubWave) * __shfl(j_k[3], col, kSubWave);
                    if (entry < n_tri_nz && delta != 0.0f) {{
                        H_tri[((col * (col + 1)) >> 1) + row] += delta;
                    }}
                }}
            }}
            change_idx += max_b;
        }}
    }} else {{
        for (int change_idx = 0; change_idx < n_changes; ++change_idx) {{
            const int efcid = qids_w[change_idx];
            const float D = D_w[efcid];
            const float sign = (state_w[efcid] == kStQuad) ? D : -D;
            if (sign == 0.0f) continue;
            const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
            if (lane < kNv) lds_j[lane] = J_row[lane];
            if (lane + 32 < kNv) lds_j[lane + 32] = J_row[lane + 32];
            ps_wave_barrier();
            for (int entry = lane; entry < kTriNv; entry += 32) {{
                const int col = ps_tri_col_py(entry);
                const int row = entry - ((col * (col + 1)) >> 1);
                const float delta = sign * lds_j[row] * lds_j[col];
                if (delta != 0.0f) {{
                    H_tri[entry] += delta;
                }}
            }}
            ps_wave_barrier();
        }}
    }}
}}

__device__ __forceinline__ void ps_accum_outer_tri_lds(
    float* __restrict__ H_tri, int lane, int rnnz, int c_lane, float j_lane, float d)
{{
    if (rnnz <= 15) {{
        const int half = (rnnz + 1) >> 1;
        const int slot_half = lane >> 4;
        const int pos = lane & 15;
        for (int t = 0; (t << 1) < half; ++t) {{
            const int k = (t << 1) + slot_half;
            int ia = 0;
            int ib = 0;
            bool valid = false;
            if (k < half && pos <= rnnz) {{
                const int len_first = rnnz - k;
                if (pos < len_first) {{
                    ia = k;
                    ib = k + pos;
                    valid = true;
                }} else {{
                    const int b = rnnz - 1 - k;
                    if (b > k) {{
                        ia = b;
                        ib = b + (pos - len_first);
                        valid = (ib < rnnz);
                    }}
                }}
            }}
            const int ca = __shfl(c_lane, ia, 32);
            const int cb = __shfl(c_lane, ib, 32);
            const float ja = __shfl(j_lane, ia, 32);
            const float jb = __shfl(j_lane, ib, 32);
            if (valid) {{
                const float prod = (d * ja) * jb;
                if (prod != 0.0f) {{
                    const int lo = (ca <= cb) ? ca : cb;
                    const int hi = (ca <= cb) ? cb : ca;
                    H_tri[((hi * (hi + 1)) >> 1) + lo] += prod;
                }}
            }}
        }}
    }} else {{
        for (int a = 0; a < rnnz; ++a) {{
            const int ca = __shfl(c_lane, a, 32);
            const float dja = d * __shfl(j_lane, a, 32);
            if (lane >= a && lane < rnnz && dja != 0.0f) {{
                const float prod = dja * j_lane;
                if (prod != 0.0f) {{
                    const int lo = (ca <= c_lane) ? ca : c_lane;
                    const int hi = (ca <= c_lane) ? c_lane : ca;
                    H_tri[((hi * (hi + 1)) >> 1) + lo] += prod;
                }}
            }}
        }}
    }}
}}

__device__ __forceinline__ void ps_inc_hessian_sparse_lds(
    const wp::int32* __restrict__ qids_w,
    int qcnt,
    const float* __restrict__ D_w,
    const wp::int32* __restrict__ state_w,
    const wp::int32* __restrict__ rownnz_w,
    const wp::int32* __restrict__ rowadr_w,
    const wp::int32* __restrict__ colind_w,
    const float* __restrict__ J_w,
    float* __restrict__ H_tri,
    int qids_cols,
    int lane)
{{
    const int n_changes = (qcnt < qids_cols) ? qcnt : qids_cols;
    int change_idx = 0;
    while (change_idx < n_changes) {{
        const int efcid = qids_w[change_idx];
        const float D = D_w[efcid];
        const float sign = (state_w[efcid] == kStQuad) ? D : -D;
        const int rnnz = rownnz_w[efcid];
        const int radr = rowadr_w[efcid];
        if (rnnz == 1) {{
            if (lane == 0 && sign != 0.0f) {{
                const int col = colind_w[radr];
                const float j0 = J_w[radr];
                H_tri[((col * (col + 1)) >> 1) + col] += sign * j0 * j0;
            }}
            change_idx += 1;
            continue;
        }}
        if (rnnz <= 32) {{
            int c_lane = (lane < rnnz) ? colind_w[radr + lane] : -1;
            float s_k[4] = {{ sign, 0.0f, 0.0f, 0.0f }};
            float j_k[4] = {{ (sign != 0.0f && lane < rnnz) ? J_w[radr + lane] : 0.0f, 0.0f, 0.0f, 0.0f }};
            int batch_n = 1;
            bool any_nz = (sign != 0.0f);
            const int max_b = ((n_changes - change_idx) < 4) ? (n_changes - change_idx) : 4;
            for (int k = 1; k < max_b; ++k) {{
                const int nefc = qids_w[change_idx + k];
                if (rownnz_w[nefc] != rnnz) break;
                const int nadr = rowadr_w[nefc];
                const int ncol = (lane < rnnz) ? colind_w[nadr + lane] : -1;
                if (!__all(ncol == c_lane)) break;
                const float nD = D_w[nefc];
                const float ns = (state_w[nefc] == kStQuad) ? nD : -nD;
                s_k[k] = ns;
                j_k[k] = (ns != 0.0f && lane < rnnz) ? J_w[nadr + lane] : 0.0f;
                any_nz = any_nz || (ns != 0.0f);
                batch_n = k + 1;
            }}
            if (any_nz) {{
                if (batch_n == 1) {{
                    ps_accum_outer_tri_lds(H_tri, lane, rnnz, c_lane, j_k[0], s_k[0]);
                }} else {{
                    const int n_entries = (rnnz * (rnnz + 1)) >> 1;
                    for (int base = 0; base < n_entries; base += 32) {{
                        const int entry = base + lane;
                        const int clamped = (entry < n_entries) ? entry : 0;
                        const int ii = wp::hip_inc_tri_c(clamped);
                        const int jj = clamped - ((ii * (ii + 1)) >> 1);
                        const int ci = __shfl(c_lane, ii, 32);
                        const int cj = __shfl(c_lane, jj, 32);
                        float hval = s_k[0] * __shfl(j_k[0], ii, 32) * __shfl(j_k[0], jj, 32);
                        if (batch_n > 1) hval += s_k[1] * __shfl(j_k[1], ii, 32) * __shfl(j_k[1], jj, 32);
                        if (batch_n > 2) hval += s_k[2] * __shfl(j_k[2], ii, 32) * __shfl(j_k[2], jj, 32);
                        if (batch_n > 3) hval += s_k[3] * __shfl(j_k[3], ii, 32) * __shfl(j_k[3], jj, 32);
                        if (entry < n_entries && hval != 0.0f) {{
                            const int lo = (ci <= cj) ? ci : cj;
                            const int hi = (ci <= cj) ? cj : ci;
                            H_tri[((hi * (hi + 1)) >> 1) + lo] += hval;
                        }}
                    }}
                }}
            }}
            change_idx += batch_n;
        }} else {{
            if (sign != 0.0f) {{
                for (int a = 0; a < rnnz; ++a) {{
                    const int sa = radr + a;
                    const int ca = colind_w[sa];
                    const float dja = sign * J_w[sa];
                    if (dja == 0.0f) continue;
                    for (int b = a + lane; b < rnnz; b += 32) {{
                        const int sb = radr + b;
                        const int cb = colind_w[sb];
                        const int lo = (ca <= cb) ? ca : cb;
                        const int hi = (ca <= cb) ? cb : ca;
                        ::atomicAdd(&H_tri[((hi * (hi + 1)) >> 1) + lo], dja * J_w[sb]);
                    }}
                }}
            }}
            change_idx += 1;
        }}
    }}
}}

}}  // namespace

extern "C" __launch_bounds__({block_dim}, {lb_min}) __global__ void {kernel_name}(PersistentSolveArgs args) {{
    __shared__ float lds_buf[kWorldsPerWg][kLdsBufCols];
    __shared__ float lds_D[kWorldsPerWg][kLdsDLen];
    __shared__ float lds_ja[kWorldsPerWg][kRcCap];
    __shared__ float lds_jv[kWorldsPerWg][kRcCap];
    __shared__ float lds_H[kWorldsPerWg][kFuseInit ? kTriNv : 1];

    const int wave = kScalarizeWave
        ? __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5))
        : static_cast<int>(threadIdx.x >> kSubShift);
    const int lane = static_cast<int>(threadIdx.x & (kSubWave - 1));
    const int w = kScalarizeWave
        ? __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x) * kWorldsPerWg + wave)
        : (static_cast<int>(blockIdx.x) * kWorldsPerWg + wave);
    if (w >= args.nworld) return;

    const size_t uw = static_cast<size_t>(w);
    const bool has0 = (lane < kNv);
    const bool has1 = (kSubWave == 32) && (kNv > 32) && ((lane + 32) < kNv);
    const int ne = args.ne_in[w];
    const int nf = args.nf_in[w];
    const int nefc_raw = args.nefc_in[w];
    const int nefc = (nefc_raw < args.njmax) ? nefc_raw : args.njmax;
    const bool use_rc = kAlwaysRc || (nefc <= kRcCap);

    int niter = 0;
    float search_dot = 0.0f;
    float grad_dot = 0.0f;
    float ndec = 0.0f;
    float grad_scale = 1.0f;
    bool search_unchanged = false;
    constexpr bool kCacheQaccReg = (kSubWave == 32) && (kNv > 32);
    float s0 = 0.0f, s1 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f;
    float ma0 = 0.0f, ma1 = 0.0f;
    float mv0 = 0.0f, mv1 = 0.0f;
    float qa0 = 0.0f, qa1 = 0.0f;
    unsigned int rc_st_bits = 0u;
    bool search_dirty = false;
    bool qacc_dirty = false;
    bool jv_dirty = false;
    bool need_mul_m = true;

    if constexpr (kFuseInit) {{
        const bool is_done = (args.done[w] != 0);
        if (lane == 0) {{
            args.search_unchanged[w] = 0;
            if (w == 0) *args.nsolving = 0;
        }}
        if (is_done && nefc == 0) return;

        const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
        if constexpr (kCacheQaccReg) {{
            qa0 = has0 ? qacc_w[lane] : 0.0f;
            qa1 = has1 ? qacc_w[lane + 32] : 0.0f;
        }}
        if constexpr (!kNoLdsBuf) {{
            if (has0) lds_buf[wave][lane] = kCacheQaccReg ? qa0 : qacc_w[lane];
            if (has1) lds_buf[wave][lane + 32] = kCacheQaccReg ? qa1 : qacc_w[lane + 32];
            ps_wave_barrier();
        }}

        const float* __restrict__ aref_w = args.efc_aref + uw * static_cast<size_t>(args.s0_aref);
        const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
        const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
        float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
        float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
        wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
        float* __restrict__ H_tri = lds_H[wave];

        if constexpr (kIsSparse) {{
            if (!is_done) {{
                for (int e = lane; e < kTriNv; e += kSubWave) H_tri[e] = 0.0f;
                if (has0) lds_jv[wave][lane] = 0.0f;
                if (has1) lds_jv[wave][lane + 32] = 0.0f;
                ps_wave_barrier();
            }}

            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);

            for (int base = 0; base < nefc; base += 32) {{
                const int efcid = base + lane;
                bool need_outer = false;
                if (efcid < nefc) {{
                    const int rnnz = rownnz_w[efcid];
                    const int radr = rowadr_w[efcid];
                    float dp = 0.0f;
#pragma clang loop unroll_count(4)
                    for (int i = 0; i < rnnz; ++i) {{
                        const int sid = radr + i;
                        dp = fmaf(J_w[sid], lds_buf[wave][colind_w[sid]], dp);
                    }}
                    const float ja = dp - aref_w[efcid];
                    if (is_done) {{
                        Jaref_w[efcid] = ja;
                    }} else {{
                        const float d = D_w[efcid];
                        const bool is_eq = (efcid < ne);
                        const bool is_fr = (!is_eq && nf > 0 && efcid < ne + nf);
                        const float fl = is_fr ? fl_w[efcid] : 0.0f;
                        float f_val = 0.0f;
                        int st = kStSat;
                        ps_eval_constraint(is_eq, is_fr, ja, d, fl, f_val, st);
                        force_w[efcid] = f_val;
                        state_w[efcid] = st;
                        if (use_rc) {{
                            if constexpr (kCacheDInLds) lds_D[wave][efcid] = d;
                            lds_ja[wave][efcid] = ja;
                            rc_st_bits |= (static_cast<unsigned int>(st) & 3u) << ((base >> 5) * 2);
                        }} else {{
                            Jaref_w[efcid] = ja;
                        }}
                        if (f_val != 0.0f) {{
                            for (int i = 0; i < rnnz; ++i) {{
                                const int sid = radr + i;
                                const int col = colind_w[sid];
                                if (static_cast<unsigned int>(col) < static_cast<unsigned int>(kNv)) {{
                                    ::atomicAdd(&lds_jv[wave][col], J_w[sid] * f_val);
                                }}
                            }}
                        }}
                        if (st == kStQuad && d != 0.0f) {{
                            if (rnnz == 1) {{
                                const int col = colind_w[radr];
                                const float j0 = J_w[radr];
                                ::atomicAdd(&H_tri[((col * (col + 1)) >> 1) + col], d * j0 * j0);
                            }} else if (rnnz > 1) {{
                                need_outer = true;
                            }}
                        }}
                    }}
                }}
                if (!is_done) {{
                    unsigned int omask = __ballot(need_outer);
                    while (omask != 0u) {{
                        const int b0 = __ffs(omask) - 1;
                        omask &= ~(1u << b0);
                        const int e0 = base + b0;
                        const int rnnz0 = rownnz_w[e0];
                        const int radr0 = rowadr_w[e0];
                        const float d0 = D_w[e0];
                        if (rnnz0 <= 32) {{
                            const int c_lane = (lane < rnnz0) ? colind_w[radr0 + lane] : -1;
                            float d_k[4] = {{ d0, 0.0f, 0.0f, 0.0f }};
                            float j_k[4] = {{ (lane < rnnz0) ? J_w[radr0 + lane] : 0.0f, 0.0f, 0.0f, 0.0f }};
                            int bn = 1;
                            unsigned int scan = omask;
                            while (scan != 0u && bn < 4) {{
                                const int bk = __ffs(scan) - 1;
                                scan &= ~(1u << bk);
                                const int ek = base + bk;
                                if (rownnz_w[ek] != rnnz0) continue;
                                const int radrk = rowadr_w[ek];
                                const int ncol = (lane < rnnz0) ? colind_w[radrk + lane] : -1;
                                if (!__all(ncol == c_lane)) continue;
                                d_k[bn] = D_w[ek];
                                j_k[bn] = (lane < rnnz0) ? J_w[radrk + lane] : 0.0f;
                                omask &= ~(1u << bk);
                                ++bn;
                            }}
                            if (bn == 1) {{
                                ps_accum_outer_tri_lds(H_tri, lane, rnnz0, c_lane, j_k[0], d_k[0]);
                            }} else {{
                                const int n_entries = (rnnz0 * (rnnz0 + 1)) >> 1;
                                for (int ebase = 0; ebase < n_entries; ebase += 32) {{
                                    const int entry = ebase + lane;
                                    const int clamped = (entry < n_entries) ? entry : 0;
                                    const int ii = wp::hip_inc_tri_c(clamped);
                                    const int jj = clamped - ((ii * (ii + 1)) >> 1);
                                    const int ci = __shfl(c_lane, ii, 32);
                                    const int cj = __shfl(c_lane, jj, 32);
                                    float hval = d_k[0] * __shfl(j_k[0], ii, 32) * __shfl(j_k[0], jj, 32);
                                    if (bn > 1) hval += d_k[1] * __shfl(j_k[1], ii, 32) * __shfl(j_k[1], jj, 32);
                                    if (bn > 2) hval += d_k[2] * __shfl(j_k[2], ii, 32) * __shfl(j_k[2], jj, 32);
                                    if (bn > 3) hval += d_k[3] * __shfl(j_k[3], ii, 32) * __shfl(j_k[3], jj, 32);
                                    if (entry < n_entries && hval != 0.0f) {{
                                        const int lo = (ci <= cj) ? ci : cj;
                                        const int hi = (ci <= cj) ? cj : ci;
                                        H_tri[((hi * (hi + 1)) >> 1) + lo] += hval;
                                    }}
                                }}
                            }}
                        }} else {{
                            for (int a = 0; a < rnnz0; ++a) {{
                                const int sa = radr0 + a;
                                const int ca = colind_w[sa];
                                const float dja = d0 * J_w[sa];
                                if (dja == 0.0f) continue;
                                for (int b = a + lane; b < rnnz0; b += 32) {{
                                    const int sb = radr0 + b;
                                    const int cb = colind_w[sb];
                                    const int lo = (ca <= cb) ? ca : cb;
                                    const int hi = (ca <= cb) ? cb : ca;
                                    ::atomicAdd(&H_tri[((hi * (hi + 1)) >> 1) + lo], dja * J_w[sb]);
                                }}
                            }}
                        }}
                    }}
                }}
            }}
            if (is_done) return;
            ps_wave_barrier();

            const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
            if (has0) {{
                const int start = args.M_mulm_rowadr[lane];
                const int end = args.M_mulm_rowadr[lane + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_buf[wave][col], acc);
                    if (col >= lane) H_tri[((col * (col + 1)) >> 1) + lane] += mv;
                }}
                ma0 = acc;
            }}
            if (has1) {{
                const int dof = lane + 32;
                const int start = args.M_mulm_rowadr[dof];
                const int end = args.M_mulm_rowadr[dof + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_buf[wave][col], acc);
                    if (col >= dof) H_tri[((col * (col + 1)) >> 1) + dof] += mv;
                }}
                ma1 = acc;
            }}
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
            float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
            float loc_gdot = 0.0f;
            if (has0) {{
                const float qf0 = lds_jv[wave][lane];
                qfrc_w[lane] = qf0;
                g0 = (ma0 - qs_w[lane]) - qf0;
                grad_w[lane] = g0;
                loc_gdot += g0 * g0;
            }}
            if (has1) {{
                const float qf1 = lds_jv[wave][lane + 32];
                qfrc_w[lane + 32] = qf1;
                g1 = (ma1 - qs_w[lane + 32]) - qf1;
                grad_w[lane + 32] = g1;
                loc_gdot += g1 * g1;
            }}
            grad_dot = ps_wave_sum_f32(loc_gdot);
        }} else {{
        // Fused single-pass COALESCED Stage 0 for Dense: J @ qacc + qfrc_constraint + H_tri = M + J^T D_quad J
        const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
        const size_t s1_J = static_cast<size_t>(args.s1_J);
        const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
        const float qacc0 = has0 ? (kNoLdsBuf ? qacc_w[lane] : lds_buf[wave][lane]) : 0.0f;
        const float qacc1 = has1 ? lds_buf[wave][lane + 32] : 0.0f;

        if (!is_done) {{
            for (int e = lane; e < kTriNv; e += kSubWave) H_tri[e] = 0.0f;
            if constexpr (kNoLdsBuf) {{
                if (has0) lds_jv[wave][lane] = qacc0;
            }}
            ps_wave_barrier();
            for (int ec = lane; ec < args.nC; ec += kSubWave) {{
                const int r = args.M_colind[ec];
                const int c = args.M_hinit_i[ec];
                H_tri[((c * (c + 1)) >> 1) + r] = M_w[ec];
            }}
            // Init Ma = M @ qacc while lds_buf (or lds_jv when kNoLdsBuf) holds qacc
            if (has0) {{
                const int start = args.M_mulm_rowadr[lane];
                const int end = args.M_mulm_rowadr[lane + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float qv = kNoLdsBuf ? lds_jv[wave][col] : lds_buf[wave][col];
                    acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], qv, acc);
                }}
                ma0 = acc;
            }}
            if (has1) {{
                const int dof = lane + 32;
                const int start = args.M_mulm_rowadr[dof];
                const int end = args.M_mulm_rowadr[dof + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_buf[wave][static_cast<int>(ent)], acc);
                }}
                ma1 = acc;
            }}
            ps_wave_barrier();
        }}

        float qf0 = 0.0f, qf1 = 0.0f;
        int q_b = 0;
        unsigned int q_nz_mask = 0u;
        const unsigned int lower_mask_s0 = (1u << lane) - 1u;
        float q_d[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float q_j[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        auto flush_q = [&]() {{
            if (q_b == 0) return;
            const int n_nz = __popc(q_nz_mask);
            if (n_nz > 0) {{
                const int d_lane = (lane < n_nz) ? ps_select_nth_bit(q_nz_mask, lane) : 0;
                const int n_tri_nz = (n_nz * (n_nz + 1)) >> 1;
                for (int base = 0; base < n_tri_nz; base += kSubWave) {{
                    const int entry = base + lane;
                    const int clamped = (entry < n_tri_nz) ? entry : 0;
                    const int bc = wp::hip_inc_tri_c(clamped);
                    const int br = clamped - ((bc * (bc + 1)) >> 1);
                    const int row = __shfl(d_lane, br, kSubWave);
                    const int col = __shfl(d_lane, bc, kSubWave);
                    float delta = q_d[0] * __shfl(q_j[0], row, kSubWave) * __shfl(q_j[0], col, kSubWave);
                    if (q_b > 1) delta += q_d[1] * __shfl(q_j[1], row, kSubWave) * __shfl(q_j[1], col, kSubWave);
                    if (q_b > 2) delta += q_d[2] * __shfl(q_j[2], row, kSubWave) * __shfl(q_j[2], col, kSubWave);
                    if (q_b > 3) delta += q_d[3] * __shfl(q_j[3], row, kSubWave) * __shfl(q_j[3], col, kSubWave);
                    if (entry < n_tri_nz && delta != 0.0f) H_tri[((col * (col + 1)) >> 1) + row] += delta;
                }}
            }}
            q_b = 0;
            q_nz_mask = 0u;
        }};

        for (int efcid = 0; efcid < nefc; ++efcid) {{
            const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
            const float j0 = has0 ? J_row[lane] : 0.0f;
            const float j1 = has1 ? J_row[lane + 32] : 0.0f;
            const float ja = ps_wave_sum_f32(j0 * qacc0 + j1 * qacc1) - aref_w[efcid];
            if (is_done) {{
                if (lane == 0) Jaref_w[efcid] = ja;
            }} else {{
                const float d = D_w[efcid];
                float f_val = 0.0f;
                int st = kStSat;
                if (efcid < ne) {{
                    f_val = -d * ja; st = kStQuad;
                }} else if (nf > 0 && efcid < ne + nf) {{
                    const float fl = fl_w[efcid];
                    const float rf = ps_safe_div(fl, d);
                    if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                    else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                    else {{ f_val = -d * ja; st = kStQuad; }}
                }} else {{
                    if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                }}
                if (lane == 0) {{
                    force_w[efcid] = f_val;
                    state_w[efcid] = st;
                    if (use_rc) {{
                        if constexpr (kCacheDInLds) lds_D[wave][efcid] = d;
                        lds_ja[wave][efcid] = ja;
                    }} else {{
                        Jaref_w[efcid] = ja;
                    }}
                }}
                if (use_rc && ((efcid & (kSubWave - 1)) == lane)) {{
                    rc_st_bits |= (static_cast<unsigned int>(st) & 3u) << ((efcid >> kSubShift) * 2);
                }}
                if (f_val != 0.0f) {{
                    if (has0) qf0 = fmaf(j0, f_val, qf0);
                    if (has1) qf1 = fmaf(j1, f_val, qf1);
                }}
                if (st == kStQuad && d != 0.0f) {{
                    if constexpr (kNv <= 32) {{
                        const unsigned int rmask_raw = __ballot(j0 != 0.0f);
                        const unsigned int rmask = (kSubWave < 32)
                            ? ((rmask_raw >> (threadIdx.x & (32 - kSubWave))) & (0xffffffffu >> (32 - kSubWave)))
                            : rmask_raw;
                        const int rcnt = __popc(rmask);
                        if (rcnt == 1) {{
                            if (j0 != 0.0f) H_tri[((lane * (lane + 1)) >> 1) + lane] += d * j0 * j0;
                        }} else if (rcnt > 1) {{
                            q_d[q_b] = d;
                            q_j[q_b] = j0;
                            q_nz_mask |= rmask;
                            ++q_b;
                            if (q_b == 4) flush_q();
                        }}
                    }} else {{
                        if (has0) lds_buf[wave][lane] = j0;
                        if (has1) lds_buf[wave][lane + 32] = j1;
                        ps_wave_barrier();
                        for (int entry = lane; entry < kTriNv; entry += 32) {{
                            const int col = ps_tri_col_py(entry);
                            const int row = entry - ((col * (col + 1)) >> 1);
                            const float delta = d * lds_buf[wave][row] * lds_buf[wave][col];
                            if (delta != 0.0f) H_tri[entry] += delta;
                        }}
                        ps_wave_barrier();
                    }}
                }}
            }}
        }}
        if (is_done) return;
        if constexpr (kNv <= 32) flush_q();

        const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
        float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
        float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
        float loc_gdot = 0.0f;
        if (has0) {{
            qfrc_w[lane] = qf0;
            g0 = (ma0 - qs_w[lane]) - qf0;
            grad_w[lane] = g0;
            loc_gdot += g0 * g0;
        }}
        if (has1) {{
            qfrc_w[lane + 32] = qf1;
            g1 = (ma1 - qs_w[lane + 32]) - qf1;
            grad_w[lane + 32] = g1;
            loc_gdot += g1 * g1;
        }}
        grad_dot = ps_wave_sum_f32(loc_gdot);
        }}
        ps_wave_barrier();

        grad_scale = 1.0f;
        search_unchanged = false;
        search_dirty = true;
        jv_dirty = false;
        need_mul_m = true;
        niter = args.solver_niter[w];
    }} else {{
        if (args.done[w]) {{
            if (lane == 0) {{
                args.quad_changed_count[w] = 0;
                args.state_changed_count[w] = 0;
                args.search_unchanged[w] = 1;
            }}
            return;
        }}

        niter = args.solver_niter[w];
        search_dot = args.search_dot[w];
        grad_dot = args.grad_dot[w];
        ndec = args.newton_decrement[w];
        grad_scale = args.grad_scale[w];
        search_unchanged = (args.search_unchanged[w] != 0);

        s0 = has0 ? args.search[uw * static_cast<size_t>(args.s0_search) + lane] : 0.0f;
        s1 = has1 ? args.search[uw * static_cast<size_t>(args.s0_search) + lane + 32] : 0.0f;
        ma0 = has0 ? args.Ma[uw * static_cast<size_t>(args.s0_Ma) + lane] : 0.0f;
        ma1 = has1 ? args.Ma[uw * static_cast<size_t>(args.s0_Ma) + lane + 32] : 0.0f;
        mv0 = (search_unchanged && has0) ? args.mv[uw * static_cast<size_t>(args.s0_mv) + lane] : 0.0f;
        mv1 = (search_unchanged && has1) ? args.mv[uw * static_cast<size_t>(args.s0_mv) + lane + 32] : 0.0f;
        if constexpr (kCacheQaccReg) {{
            const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
            qa0 = has0 ? qacc_w[lane] : 0.0f;
            qa1 = has1 ? qacc_w[lane + 32] : 0.0f;
        }}

        if constexpr (!kNoLdsBuf) {{
            if (has0) lds_buf[wave][lane] = s0;
            if (has1) lds_buf[wave][lane + 32] = s1;
            ps_wave_barrier();
        }}

        if (use_rc) {{
            const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
            const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
            const wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
            const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
            for (int k = 0; k < kRcChunks; ++k) {{
                const int efcid = lane + (k << kSubShift);
                if (efcid < nefc) {{
                    if constexpr (kCacheDInLds) lds_D[wave][efcid] = D_w[efcid];
                    lds_ja[wave][efcid] = Jaref_w[efcid];
                    rc_st_bits |= (static_cast<unsigned int>(state_w[efcid]) & 3u) << (k * 2);
                    if (search_unchanged) lds_jv[wave][efcid] = jv_w[efcid];
                }}
            }}
            ps_wave_barrier();
        }}

        search_dirty = false;
        jv_dirty = false;
        need_mul_m = !search_unchanged;
    }}

    const float tol = args.opt_tol[w % args.opt_tol_len];
    const float ls_tol = args.opt_ls_tol[w % args.opt_ls_tol_len];
    const float scale = args.inertia_scale[w];
    bool init_pass = kFuseInit;

    while (true) {{
        float alpha = 0.0f;
        float imp = 0.0f;
        bool ls_exhausted = false;
        int qcnt = 0;
        int changed_sum = 1;

        if (!init_pass) {{
        // -------------------------------------------------------------------
        // Stage 1: mul_m (mv = M @ search)
        // -------------------------------------------------------------------
        if (need_mul_m) {{
            if constexpr (kNoLdsBuf) {{
                if (has0) lds_jv[wave][lane] = s0;
                ps_wave_barrier();
            }}
            const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
            if (has0) {{
                const int start = args.M_mulm_rowadr[lane];
                const int end = args.M_mulm_rowadr[lane + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const int madr = static_cast<int>(ent >> 32ull);
                    const float sv = kNoLdsBuf ? lds_jv[wave][col] : lds_buf[wave][col];
                    acc += M_w[madr] * sv;
                }}
                mv0 = acc;
            }}
            if constexpr (kNoLdsBuf) {{
                ps_wave_barrier();
            }}
            if (has1) {{
                const int dof = lane + 32;
                const int start = args.M_mulm_rowadr[dof];
                const int end = args.M_mulm_rowadr[dof + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const int madr = static_cast<int>(ent >> 32ull);
                    const float sv = kNoLdsBuf ? __shfl(s0, col, kSubWave) : lds_buf[wave][col];
                    acc += M_w[madr] * sv;
                }}
                mv1 = acc;
            }}
        }}

        // -------------------------------------------------------------------
        // Stage 2: linesearch (FUSE_JV=True, pyramidal, sparse or dense, incremental)
        // Fused J@search + alpha=0 evaluation when !search_unchanged.
        // -------------------------------------------------------------------
        float lg0 = 0.0f;
        float lg1 = 0.0f;
        {{
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            if (has0) {{
                lg0 += s0 * (ma0 - qs_w[lane]);
                lg1 += 0.5f * s0 * mv0;
            }}
            if (has1) {{
                lg0 += s1 * (ma1 - qs_w[lane + 32]);
                lg1 += 0.5f * s1 * mv1;
            }}
        }}
        const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
        const float* __restrict__ D_rc_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
        auto read_rc_D = [&](int idx) -> float {{
            if constexpr (kCacheDInLds) return lds_D[wave][idx];
            else return D_rc_w[idx];
        }};
        Vec3f local_p0(0.0f, 0.0f, 0.0f);
        if (!search_unchanged) {{
            if constexpr (kIsSparse) {{
                const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
                const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
                const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
                const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
                if (use_rc) {{
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        const int rnnz = rownnz_w[efcid];
                        const int radr = rowadr_w[efcid];
                        float jv = 0.0f;
#pragma clang loop unroll_count(4)
                        for (int i = 0; i < rnnz; ++i) {{
                            const int sid = radr + i;
                            jv += J_w[sid] * lds_buf[wave][colind_w[sid]];
                        }}
                        lds_jv[wave][efcid] = jv;
                        const float d_v = read_rc_D(efcid);
                        const float ja_v = lds_ja[wave][efcid];
                        if (efcid < ne) {{
                            const float jvD = jv * d_v;
                            lg0 += jvD * ja_v;
                            lg1 += 0.5f * jv * jvD;
                        }} else {{
                            const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                            local_p0 += ps_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv);
                        }}
                    }}
                    ps_wave_barrier();
                    jv_dirty = true;
                }} else {{
                    if constexpr (!kAlwaysRc) {{
                        float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                        const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                        for (int efcid = lane; efcid < nefc; efcid += 32) {{
                            const int rnnz = rownnz_w[efcid];
                            const int radr = rowadr_w[efcid];
                            float jv = 0.0f;
                            for (int i = 0; i < rnnz; ++i) {{
                                const int sid = radr + i;
                                jv += J_w[sid] * lds_buf[wave][colind_w[sid]];
                            }}
                            jv_w[efcid] = jv;
                            const float d_v = D_rc_w[efcid];
                            const float ja_v = Jaref_w[efcid];
                            if (efcid < ne) {{
                                const float jvD = jv * d_v;
                                lg0 += jvD * ja_v;
                                lg1 += 0.5f * jv * jvD;
                            }} else {{
                                const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                                local_p0 += ps_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv);
                            }}
                        }}
                    }}
                }}
            }} else {{
                const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
                const size_t s1_J = static_cast<size_t>(args.s1_J);
                if (use_rc) {{
                    for (int efcid = lane; efcid < nefc; efcid += kSubWave) {{
                        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                        float jv = 0.0f;
#pragma clang loop unroll_count(4)
                        for (int i = 0; i < kNv; ++i) {{
                            float sv;
                            if constexpr (kNoLdsBuf) {{
                                sv = (kSubWave == 32)
                                    ? __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, s0), i))
                                    : __shfl(s0, i, kSubWave);
                            }} else {{
                                sv = lds_buf[wave][i];
                            }}
                            jv += J_row[i] * sv;
                        }}
                        lds_jv[wave][efcid] = jv;
                        const float d_v = read_rc_D(efcid);
                        const float ja_v = lds_ja[wave][efcid];
                        if (efcid < ne) {{
                            const float jvD = jv * d_v;
                            lg0 += jvD * ja_v;
                            lg1 += 0.5f * jv * jvD;
                        }} else {{
                            const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                            local_p0 += ps_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv);
                        }}
                    }}
                    ps_wave_barrier();
                    jv_dirty = true;
                }} else {{
                    if constexpr (!kAlwaysRc) {{
                        float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                        const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                        for (int efcid = lane; efcid < nefc; efcid += kSubWave) {{
                            const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                            float jv = 0.0f;
#pragma clang loop unroll_count(4)
                            for (int i = 0; i < kNv; ++i) {{
                                float sv;
                                if constexpr (kNoLdsBuf) {{
                                    sv = (kSubWave == 32)
                                        ? __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, s0), i))
                                        : __shfl(s0, i, kSubWave);
                                }} else {{
                                    sv = lds_buf[wave][i];
                                }}
                                jv += J_row[i] * sv;
                            }}
                            jv_w[efcid] = jv;
                            const float d_v = D_rc_w[efcid];
                            const float ja_v = Jaref_w[efcid];
                            if (efcid < ne) {{
                                const float jvD = jv * d_v;
                                lg0 += jvD * ja_v;
                                lg1 += 0.5f * jv * jvD;
                            }} else {{
                                const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                                local_p0 += ps_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv);
                            }}
                        }}
                    }}
                }}
            }}
        }} else {{
            if (use_rc) {{
                for (int efcid = lane; efcid < nefc; efcid += kSubWave) {{
                    const float d_v = read_rc_D(efcid);
                    const float ja_v = lds_ja[wave][efcid];
                    const float jv_v = lds_jv[wave][efcid];
                    if (efcid < ne) {{
                        const float jvD = jv_v * d_v;
                        lg0 += jvD * ja_v;
                        lg1 += 0.5f * jv_v * jvD;
                    }} else {{
                        const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        local_p0 += ps_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv_v);
                    }}
                }}
            }} else {{
                if constexpr (!kAlwaysRc) {{
                    const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                    const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = lane; efcid < ne; efcid += 32) {{
                        const float jv = jv_w[efcid];
                        const float jvD = jv * D_rc_w[efcid];
                        lg0 += jvD * Jaref_w[efcid];
                        lg1 += 0.5f * jv * jvD;
                    }}
                    for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                        const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        local_p0 += ps_eval_efc_alpha0(efcid, ne, nf, D_rc_w[efcid], fl, Jaref_w[efcid], jv_w[efcid]);
                    }}
                }}
            }}
        }}

        const float snorm = sqrtf(search_dot);
        const float gtol = tol * ls_tol * snorm / scale;

        const float qg1 = ps_wave_sum_f32(lg0);
        const float qg2 = ps_wave_sum_f32(lg1);
        const float r0 = ps_wave_sum_f32(local_p0.x);
        const float r1 = ps_wave_sum_f32(local_p0.y);
        const float r2 = ps_wave_sum_f32(local_p0.z);

        const Vec3f p0(r0, qg1 + r1, 2.0f * qg2 + r2);
        const Vec3f p0_delta(0.0f, p0.y, p0.z);

        const float q1_abs = sqrtf(2.0f * fmaxf(r0, 0.0f) * fmaxf(r2, 0.0f)) + fabsf(qg1);
        const float gtol_accept = fmaxf(gtol, kAlphaNoiseEps * q1_abs);
        const float noise_floor = kAlphaNoiseEps * fmaxf(1.0f, ps_safe_div(q1_abs, p0.z));

        alpha = 0.0f;
        imp = 0.0f;
        bool ls_converged = (fabsf(p0.y) < kAlphaNoiseEps * q1_abs);
        const float lo_alpha_in = -ps_safe_div(p0.y, p0.z);
        Vec3f lo_in(0.0f, 0.0f, 0.0f);

        if (!ls_converged) {{
            Vec3f local_lo(0.0f, 0.0f, 0.0f);
            if (use_rc) {{
                for (int efcid = ne + lane; efcid < nefc; efcid += kSubWave) {{
                    const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_lo += ps_eval_efc_1alpha(efcid, lo_alpha_in, ne, nf, read_rc_D(efcid), fl, lds_ja[wave][efcid], lds_jv[wave][efcid]);
                }}
            }} else {{
                if constexpr (!kAlwaysRc) {{
                    const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
                    const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                    const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                        const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        local_lo += ps_eval_efc_1alpha(efcid, lo_alpha_in, ne, nf, D_w[efcid], fl, Jaref_w[efcid], jv_w[efcid]);
                    }}
                }}
            }}
            Vec3f sum_lo(ps_wave_sum_f32(local_lo.x), ps_wave_sum_f32(local_lo.y), ps_wave_sum_f32(local_lo.z));
            lo_in = ps_eval_pt(qg1, qg2, lo_alpha_in) + sum_lo;
            if (fabsf(lo_in.y) < gtol_accept && lo_in.x < 0.0f) {{
                ls_converged = true;
                alpha = lo_alpha_in;
                imp = -lo_in.x;
            }}
        }}

        if (!ls_converged) {{
            const bool lo_less = (lo_in.y < p0.y);
            Vec3f lo = lo_less ? lo_in : p0_delta;
            float lo_alpha = lo_less ? lo_alpha_in : 0.0f;
            Vec3f hi = lo_less ? p0_delta : lo_in;
            float hi_alpha = lo_less ? 0.0f : lo_alpha_in;

            for (int ls_it = 0; ls_it < kLsIters; ++ls_it) {{
                const float lo_next_alpha = lo_alpha - ps_safe_div(lo.y, lo.z);
                const float hi_next_alpha = hi_alpha - ps_safe_div(hi.y, hi.z);
                const float mid_alpha = 0.5f * (lo_alpha + hi_alpha);

                Vec3f loc_lo(0.0f, 0.0f, 0.0f);
                Vec3f loc_hi(0.0f, 0.0f, 0.0f);
                Vec3f loc_mid(0.0f, 0.0f, 0.0f);

                if (use_rc) {{
                    for (int efcid = ne + lane; efcid < nefc; efcid += kSubWave) {{
                        const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        ps_eval_efc_3alphas(
                            efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                            read_rc_D(efcid), fl, lds_ja[wave][efcid], lds_jv[wave][efcid], loc_lo, loc_hi, loc_mid);
                    }}
                }} else {{
                    if constexpr (!kAlwaysRc) {{
                        const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
                        const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                        const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                        for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                            const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                            ps_eval_efc_3alphas(
                                efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                                D_w[efcid], fl, Jaref_w[efcid], jv_w[efcid], loc_lo, loc_hi, loc_mid);
                        }}
                    }}
                }}

                Vec3f lo_next = ps_eval_pt(qg1, qg2, lo_next_alpha)
                    + Vec3f(ps_wave_sum_f32(loc_lo.x), ps_wave_sum_f32(loc_lo.y), ps_wave_sum_f32(loc_lo.z));
                Vec3f hi_next = ps_eval_pt(qg1, qg2, hi_next_alpha)
                    + Vec3f(ps_wave_sum_f32(loc_hi.x), ps_wave_sum_f32(loc_hi.y), ps_wave_sum_f32(loc_hi.z));
                Vec3f mid = ps_eval_pt(qg1, qg2, mid_alpha)
                    + Vec3f(ps_wave_sum_f32(loc_mid.x), ps_wave_sum_f32(loc_mid.y), ps_wave_sum_f32(loc_mid.z));

                const bool conv_lo = (fabsf(lo_next.y) < gtol_accept && lo_next.x < 0.0f);
                const bool conv_hi = (fabsf(hi_next.y) < gtol_accept && hi_next.x < 0.0f);
                const bool conv_mid = (fabsf(mid.y) < gtol_accept && mid.x < 0.0f);
                const bool converged = conv_lo || conv_hi || conv_mid;
                bool swap_lo = false;
                bool swap_hi = false;

                if (converged) {{
                    Vec3f conv_pt(kMjMaxval, 0.0f, 0.0f);
                    float conv_alpha = 0.0f;
                    if (conv_lo && lo_next.x < conv_pt.x) {{ conv_pt = lo_next; conv_alpha = lo_next_alpha; }}
                    if (conv_hi && hi_next.x < conv_pt.x) {{ conv_pt = hi_next; conv_alpha = hi_next_alpha; }}
                    if (conv_mid && mid.x < conv_pt.x) {{ conv_pt = mid; conv_alpha = mid_alpha; }}
                    lo = conv_pt; lo_alpha = conv_alpha;
                    hi = conv_pt; hi_alpha = conv_alpha;
                }} else {{
                    const bool s_lo_1 = ps_in_bracket(lo, lo_next);
                    if (s_lo_1) {{ lo = lo_next; lo_alpha = lo_next_alpha; }}
                    const bool s_lo_2 = ps_in_bracket(lo, mid);
                    if (s_lo_2) {{ lo = mid; lo_alpha = mid_alpha; }}
                    const bool s_lo_3 = ps_in_bracket(lo, hi_next);
                    if (s_lo_3) {{ lo = hi_next; lo_alpha = hi_next_alpha; }}
                    swap_lo = s_lo_1 || s_lo_2 || s_lo_3;

                    const bool s_hi_1 = ps_in_bracket(hi, hi_next) || (hi.y < 0.0f && hi_next.y > 0.0f);
                    if (s_hi_1) {{ hi = hi_next; hi_alpha = hi_next_alpha; }}
                    const bool s_hi_2 = ps_in_bracket(hi, mid);
                    if (s_hi_2) {{ hi = mid; hi_alpha = mid_alpha; }}
                    const bool s_hi_3 = ps_in_bracket(hi, lo_next);
                    if (s_hi_3) {{ hi = lo_next; hi_alpha = lo_next_alpha; }}
                    swap_hi = s_hi_1 || s_hi_2 || s_hi_3;
                }}

                const bool ls_done = converged || (!swap_lo && !swap_hi);
                const bool improved = (lo.x < 0.0f) || (hi.x < 0.0f);
                const bool lo_better = (lo.x < hi.x);
                const float best_alpha = lo_better ? lo_alpha : hi_alpha;
                const float best_delta = lo_better ? lo.x : hi.x;
                if (improved) {{
                    alpha = best_alpha;
                    imp = -best_delta;
                }}
                if (ls_done) {{
                    ls_converged = true;
                    break;
                }}
            }}
        }}

        // Update qacc, Ma, Jaref (skip when alpha == 0.0f)
        if (alpha != 0.0f) {{
            if constexpr (kCacheQaccReg) {{
                qa0 += alpha * s0;
                qa1 += alpha * s1;
                qacc_dirty = true;
            }} else {{
                float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
                if (has0) qacc_w[lane] += alpha * s0;
                if (has1) qacc_w[lane + 32] += alpha * s1;
            }}
            ma0 += alpha * mv0;
            ma1 += alpha * mv1;
            if (use_rc) {{
                for (int efcid = lane; efcid < nefc; efcid += kSubWave) {{
                    lds_ja[wave][efcid] += alpha * lds_jv[wave][efcid];
                }}
                ps_wave_barrier();
            }} else {{
                if constexpr (!kAlwaysRc) {{
                    float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                    const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        Jaref_w[efcid] += alpha * jv_w[efcid];
                    }}
                }}
            }}
        }}

        ls_exhausted = (fabsf(alpha) < noise_floor);
        if (!ls_converged && lane == 0) {{
            ::atomicOr(&args.overflow[w], args.overflow_ls_bit);
        }}

        if (kFuseInit && alpha == 0.0f) {{
            changed_sum = 0;
        }} else {{
        // -------------------------------------------------------------------
        // Stage 3: update_constraint_qfrc_gradient_sparse_tiled
        // -------------------------------------------------------------------
        int changed = (lane == 0 && ls_exhausted) ? 1 : 0;
        qcnt = 0;
        const unsigned int lower_mask = (1u << lane) - 1u;
        float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
        wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
        wp::int32* __restrict__ qids_w = args.quad_changed_ids + uw * static_cast<size_t>(args.s0_qids);

        if (use_rc) {{
            for (int k = 0; k < kRcChunks; ++k) {{
                const int efcid = lane + (k << kSubShift);
                bool quad_flipped = false;
                if (efcid < nefc) {{
                    const int old_st = static_cast<int>((rc_st_bits >> (k * 2)) & 3u);
                    const bool is_eq = (efcid < ne);
                    const bool is_fr = (!is_eq && efcid < ne + nf);
                    const float fl = is_fr ? fl_w[efcid] : 0.0f;
                    float f_val = 0.0f;
                    int new_st = kStSat;
                    ps_eval_constraint(is_eq, is_fr, lds_ja[wave][efcid], read_rc_D(efcid), fl, f_val, new_st);
                    force_w[efcid] = f_val;
                    if (old_st != new_st) {{
                        rc_st_bits = (rc_st_bits & ~(3u << (k * 2))) | ((static_cast<unsigned int>(new_st) & 3u) << (k * 2));
                        state_w[efcid] = new_st;
                        changed += 1;
                        quad_flipped = ((old_st == kStQuad) != (new_st == kStQuad));
                    }}
                }}
                const unsigned int qmask_raw = __ballot(quad_flipped);
                const unsigned int qmask = (kSubWave < 32)
                    ? ((qmask_raw >> (threadIdx.x & (32 - kSubWave))) & (0xffffffffu >> (32 - kSubWave)))
                    : qmask_raw;
                if (quad_flipped) {{
                    const int slot = qcnt + __popc(qmask & lower_mask);
                    if (slot < args.qids_cols) qids_w[slot] = efcid;
                }}
                qcnt += __popc(qmask);
            }}
        }} else {{
            if constexpr (!kAlwaysRc) {{
                const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
                const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                for (int base = 0; base < nefc; base += 32) {{
                    const int efcid = base + lane;
                    bool quad_flipped = false;
                    if (efcid < nefc) {{
                        const int old_st = state_w[efcid];
                        const bool is_eq = (efcid < ne);
                        const bool is_fr = (!is_eq && efcid < ne + nf);
                        const float fl = is_fr ? fl_w[efcid] : 0.0f;
                        float f_val = 0.0f;
                        int new_st = kStSat;
                        ps_eval_constraint(is_eq, is_fr, Jaref_w[efcid], D_w[efcid], fl, f_val, new_st);
                        force_w[efcid] = f_val;
                        if (old_st != new_st) {{
                            state_w[efcid] = new_st;
                            changed += 1;
                            quad_flipped = ((old_st == kStQuad) != (new_st == kStQuad));
                        }}
                    }}
                    const unsigned int qmask = __ballot(quad_flipped);
                    if (quad_flipped) {{
                        const int slot = qcnt + __popc(qmask & lower_mask);
                        if (slot < args.qids_cols) qids_w[slot] = efcid;
                    }}
                    qcnt += __popc(qmask);
                }}
            }}
        }}

        changed_sum = ps_wave_sum_i32(changed);
        search_unchanged = (changed_sum == 0);

        if (changed_sum == 0) {{
            const float new_sigma = grad_scale - alpha;
            const float ratio = (grad_scale != 0.0f) ? (new_sigma / grad_scale) : 0.0f;
            const float r2 = ratio * ratio;
            grad_dot *= r2;
            ndec *= r2;
            grad_scale = new_sigma;
            need_mul_m = false;
        }} else {{
            g0 = 0.0f;
            g1 = 0.0f;
            float qf0 = 0.0f;
            float qf1 = 0.0f;
            if constexpr (kIsSparse) {{
                if (has0) lds_buf[wave][lane] = 0.0f;
                if (has1) lds_buf[wave][lane + 32] = 0.0f;
                ps_wave_barrier();

                {{
                    const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
                    const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
                    const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
                    const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        const float f_val = force_w[efcid];
                        if (f_val == 0.0f) continue;
                        const int rnnz = rownnz_w[efcid];
                        const int radr = rowadr_w[efcid];
                        for (int i = 0; i < rnnz; ++i) {{
                            const int sid = radr + i;
                            const int col = colind_w[sid];
                            if (static_cast<unsigned int>(col) < static_cast<unsigned int>(kNv)) {{
                                ::atomicAdd(&lds_buf[wave][col], J_w[sid] * f_val);
                            }}
                        }}
                    }}
                }}
                ps_wave_barrier();
                if (has0) qf0 = lds_buf[wave][lane];
                if (has1) qf1 = lds_buf[wave][lane + 32];
            }} else {{
                const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
                const size_t s1_J = static_cast<size_t>(args.s1_J);
                for (int efcid = 0; efcid < nefc; ++efcid) {{
                    const float f_val = force_w[efcid];
                    if (f_val == 0.0f) continue;
                    const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                    if (has0) qf0 += J_row[lane] * f_val;
                    if (has1) qf1 += J_row[lane + 32] * f_val;
                }}
            }}

            float loc_gdot = 0.0f;
            {{
                const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
                float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
                float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                if (has0) {{
                    qfrc_w[lane] = qf0;
                    g0 = (ma0 - qs_w[lane]) - qf0;
                    grad_w[lane] = g0;
                    loc_gdot += g0 * g0;
                }}
                if (has1) {{
                    qfrc_w[lane + 32] = qf1;
                    g1 = (ma1 - qs_w[lane + 32]) - qf1;
                    grad_w[lane + 32] = g1;
                    loc_gdot += g1 * g1;
                }}
            }}
            grad_dot = ps_wave_sum_f32(loc_gdot);
            ndec = 0.0f;
            grad_scale = 1.0f;

            const bool conv_pre_s4 = (alpha == 0.0f)
                || (scale * imp > 0.0f && scale * imp < tol)
                || (scale * sqrtf(grad_dot) < tol);

            // ---------------------------------------------------------------
            // Stage 4: h_incremental (only when qcnt > 0 and not already converged)
            // ---------------------------------------------------------------
            if (qcnt > 0 && !conv_pre_s4) {{
                if constexpr (kIsSparse) {{
                    if constexpr (kFuseInit) {{
                        ps_inc_hessian_sparse_lds(
                            qids_w, qcnt,
                            args.efc_D + uw * static_cast<size_t>(args.s0_D),
                            state_w,
                            args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz),
                            args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr),
                            args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind),
                            args.efc_J + uw * static_cast<size_t>(args.s0_J),
                            lds_H[wave],
                            args.qids_cols, lane);
                        ps_wave_barrier();
                    }} else {{
                        ps_inc_hessian(
                            qids_w, qcnt,
                            args.efc_D + uw * static_cast<size_t>(args.s0_D),
                            state_w,
                            args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz),
                            args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr),
                            args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind),
                            args.efc_J + uw * static_cast<size_t>(args.s0_J),
                            args.H + uw * static_cast<size_t>(args.s0_H),
                            args.h_shape1, args.h_shape2, args.s1_H, args.j_flat_len, args.qids_cols, lane);
                    }}
                }} else {{
                    if constexpr (kFuseInit) {{
                        ps_inc_hessian_dense_lds(
                            qids_w, qcnt,
                            args.efc_D + uw * static_cast<size_t>(args.s0_D),
                            state_w,
                            args.efc_J + uw * static_cast<size_t>(args.s0_J),
                            static_cast<size_t>(args.s1_J),
                            lds_H[wave],
                            args.qids_cols, lds_buf[wave], lane);
                        ps_wave_barrier();
                    }} else {{
                        ps_inc_hessian_dense(
                            qids_w, qcnt,
                            args.efc_D + uw * static_cast<size_t>(args.s0_D),
                            state_w,
                            args.efc_J + uw * static_cast<size_t>(args.s0_J),
                            static_cast<size_t>(args.s1_J),
                            args.H + uw * static_cast<size_t>(args.s0_H),
                            args.s1_H, args.qids_cols, lds_buf[wave], lane);
                    }}
                }}
            }}
        }}
        }}  // if (!(kFuseInit && alpha == 0.0f))
        }}  // if (!init_pass)

        // -------------------------------------------------------------------
        // Stage 5: unblocked_chol_solve
        // -------------------------------------------------------------------
        const bool conv_pre_s5 = !init_pass && (
            (alpha == 0.0f)
            || (scale * imp > 0.0f && scale * imp < tol)
            || (scale * sqrtf(grad_dot) < tol));
        if (!conv_pre_s5 && (changed_sum > 0 || !kSkipNoflip)) {{
            if (changed_sum == 0) {{
                const float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                g0 = has0 ? grad_w[lane] : 0.0f;
                g1 = has1 ? grad_w[lane + 32] : 0.0f;
            }}
            float sol0 = g0;
            float sol1 = g1;
            const float* __restrict__ H_w = args.H + uw * static_cast<size_t>(args.s0_H);
            const int h_rows = args.h_shape1;
            const int h_cols = args.h_shape2;
            const int h_s1 = args.s1_H;
            auto load_tri = [&](int row, int col) -> float {{
                const int r_i = kUpper ? col : row;
                const int c_i = kUpper ? row : col;
                if constexpr (kFuseInit) {{
                    if constexpr (kNv >= 2 && kNv <= kTileSize) {{
                        const int lo = (r_i < c_i) ? r_i : c_i;
                        const int hi = (r_i < c_i) ? c_i : r_i;
                        return lds_H[wave][((hi * (hi + 1)) >> 1) + lo];
                    }} else {{
                        if (static_cast<unsigned int>(r_i) >= static_cast<unsigned int>(kNv)
                            || static_cast<unsigned int>(c_i) >= static_cast<unsigned int>(kNv)) {{
                            return (r_i == c_i && static_cast<unsigned int>(r_i) < static_cast<unsigned int>(kTileSize)) ? 1.0f : 0.0f;
                        }}
                        const int lo = (r_i < c_i) ? r_i : c_i;
                        const int hi = (r_i < c_i) ? c_i : r_i;
                        return lds_H[wave][((hi * (hi + 1)) >> 1) + lo];
                    }}
                }} else {{
                    if (static_cast<unsigned int>(r_i) >= static_cast<unsigned int>(h_rows)
                        || static_cast<unsigned int>(c_i) >= static_cast<unsigned int>(h_cols)) {{
                        return 0.0f;
                    }}
                    return H_w[r_i * h_s1 + c_i];
                }}
            }};
            auto noop_store = [](const float*, const float*, const float*) {{}};
            constexpr int kCholN = (kFuseInit && kNv >= 2 && kNv < kTileSize) ? kNv : kTileSize;
            if constexpr (kSubWave < 32) {{
                ps_subwave_cholesky_solve_reg_core<kCholN, kUpper>(sol0, load_tri);
            }} else {{
                wp::hip_wave32_cholesky_solve_reg_core<kCholN, kUpper>(sol0, sol1, load_tri, noop_store);
            }}

            // solve_search_sums: (sol*sol, grad*sol) reduced over 0..kCholN-1
            const float ss0 = (lane < kCholN) ? (sol0 * sol0) : 0.0f;
            const float gs0 = (lane < kCholN) ? (g0 * sol0) : 0.0f;
            const float ss1 = (kCholN > 32 && (lane + 32) < kCholN) ? (sol1 * sol1) : 0.0f;
            const float gs1 = (kCholN > 32 && (lane + 32) < kCholN) ? (g1 * sol1) : 0.0f;
            search_dot = ps_wave_sum_f32(ss0 + ss1);
            ndec = ps_wave_sum_f32(gs0 + gs1);

            s0 = -sol0;
            s1 = -sol1;
            search_dirty = true;
            need_mul_m = true;
        }}

        // -------------------------------------------------------------------
        // Stage 6: solve_done
        // -------------------------------------------------------------------
        if (init_pass) {{
            init_pass = false;
        }} else {{
        niter += 1;
        const float imp_scaled = scale * imp;
        const float grad_scaled = scale * sqrtf(grad_dot);
        const float model_imp = (scale * 0.5f) * ndec;
        const bool conv = (alpha == 0.0f)
            || (imp_scaled > 0.0f && imp_scaled < tol)
            || (grad_scaled < tol)
            || (model_imp < tol);

        if (conv || niter >= args.opt_iterations) {{
            // Flush modified register state back to global memory ONCE on exit.
            float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
            float* __restrict__ mv_w = args.mv + uw * static_cast<size_t>(args.s0_mv);
            float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
            if constexpr (kCacheQaccReg) {{
                if (qacc_dirty) {{
                    float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
                    if (has0) qacc_w[lane] = qa0;
                    if (has1) qacc_w[lane + 32] = qa1;
                }}
            }}
            if (has0) {{
                Ma_w[lane] = ma0;
                mv_w[lane] = mv0;
                if (search_dirty) search_w[lane] = s0;
            }}
            if (has1) {{
                Ma_w[lane + 32] = ma1;
                mv_w[lane + 32] = mv1;
                if (search_dirty) search_w[lane + 32] = s1;
            }}
            if (use_rc) {{
                float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                for (int efcid = lane; efcid < nefc; efcid += kSubWave) {{
                    Jaref_w[efcid] = lds_ja[wave][efcid];
                    if (jv_dirty) jv_w[efcid] = lds_jv[wave][efcid];
                }}
            }}
            if (lane == 0) {{
                args.improvement[w] = imp;
                args.alpha[w] = alpha;
                args.ls_exhausted[w] = ls_exhausted ? 1 : 0;
                args.search_unchanged[w] = search_unchanged ? 1 : 0;
                args.quad_changed_count[w] = qcnt;
                args.state_changed_count[w] = changed_sum;
                args.grad_dot[w] = grad_dot;
                args.search_dot[w] = search_dot;
                args.newton_decrement[w] = ndec;
                args.grad_scale[w] = grad_scale;
                args.solver_niter[w] = niter;
                if (!conv && niter >= args.opt_iterations) {{
                    ::atomicOr(&args.overflow[w], args.overflow_iter_bit);
                }}
                args.done[w] = 1;
                if constexpr (!kFuseInit) {{
                    ::atomicAdd(args.nsolving, -1);
                }}
            }}
            break;
        }}
        }}  // if (!init_pass)

        // Prepare LDS with updated search vector for next iteration's Stage 1 & Stage 2.
        if constexpr (!kNoLdsBuf) {{
            if (changed_sum > 0 || !kSkipNoflip) {{
                if (has0) lds_buf[wave][lane] = s0;
                if (has1) lds_buf[wave][lane + 32] = s1;
                ps_wave_barrier();
            }}
        }}
    }}
}}
"""
    return kernel_name, src


def get_or_compile_persistent_solver(
    device,
    runtime,
    *,
    tile_size: int,
    nv_const: int,
    ls_iterations: int,
    upper: bool,
    skip_noflip: bool,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    is_sparse: bool = True,
    rc_cap: int = 128,
    always_rc: bool = False,
    fuse_init: bool = False,
    subwave_size: int = 32,
) -> int | None:
    """Compile (or load from disk/memory cache) the persistent wave32 solver kernel and return hipFunction_t (int)."""
    key = (
        int(device.ordinal),
        int(tile_size),
        int(nv_const),
        int(ls_iterations),
        bool(upper),
        bool(skip_noflip),
        bool(is_sparse),
        int(rc_cap),
        bool(always_rc),
        int(st_sat),
        int(st_quad),
        int(st_lneg),
        int(st_lpos),
        bool(fuse_init),
        int(subwave_size),
    )
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[1]

    kernel_name, src = _emit_persistent_solver_cu(
        tile_size=tile_size,
        nv_const=nv_const,
        ls_iterations=ls_iterations,
        upper=upper,
        skip_noflip=skip_noflip,
        st_sat=st_sat,
        st_quad=st_quad,
        st_lneg=st_lneg,
        st_lpos=st_lpos,
        is_sparse=is_sparse,
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=fuse_init,
        subwave_size=subwave_size,
    )

    arch_str = device.arch_str
    h = hashlib.sha256((arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    cache_root = os.path.join(warp.config.kernel_cache_dir, f"hip_persistent_solver_{h}")
    os.makedirs(cache_root, exist_ok=True)
    cu_path = os.path.join(cache_root, f"{kernel_name}.cu")
    hsaco_path = os.path.join(cache_root, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = cu_path + f".tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = hsaco_path + f".tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        _wp_build.build_cuda(
            cu_path,
            arch_str,
            tmp_hsaco,
            pch_dir=None,
            config="release",
            optimization_level=3,
            verify_fp=False,
            fast_math=True,
            fuse_fp=True,
            use_precompiled_headers=False,
        )
        os.replace(tmp_hsaco, hsaco_path)

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _KERNEL_CACHE[key] = (mod_int, fn_int)
    return fn_int


# ---------------------------------------------------------------------------
# 4. Elliptic Cone Newton Structural Matchers (ZERO hardcoded kernel names)
# ---------------------------------------------------------------------------


def _is_vec_array(at: Any, ndim: int, vec_len: int, scalar_dtype: Any) -> bool:
    return (
        matches_array_class(at, array)
        and at.ndim == ndim
        and getattr(at.dtype, "_length_", None) == vec_len
        and getattr(at.dtype, "_wp_scalar_type_", None) == scalar_dtype
    )


def _match_1d_const0_sub(node: ast.AST, arg_map: dict[str, tuple[int, Any]], dtype) -> int | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in arg_map
        and _is_int_const(node.slice, 0)
    ):
        ai, at = arg_map[node.value.id]
        if matches_array_class(at, array) and at.ndim == 1 and at.dtype == dtype:
            return ai
    return None


def _match_2d_first_const_sub(node: ast.AST, i0_name: str, c1: int, arg_map: dict[str, tuple[int, Any]], dtype) -> int | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in arg_map
        and isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 2
        and isinstance(node.slice.elts[0], ast.Name)
        and node.slice.elts[0].id == i0_name
        and _is_int_const(node.slice.elts[1], c1)
    ):
        ai, at = arg_map[node.value.id]
        if matches_array_class(at, array) and at.ndim == 2 and at.dtype == dtype:
            return ai
    return None


def match_linesearch_elliptic(adj) -> dict[str, Any] | None:
    """Structurally match the elliptic, FUSE_JV=True, INCREMENTAL=False, IS_DISCRETE=False
    iterative linesearch kernel (both dense and sparse).
    """
    if (
        adj.kernel_dim != 2
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 12:
        return None

    printf_nodes = [
        n for n in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(n, ast.Call) and _is_wp_call(adj, n, "printf")
    ]
    if len(printf_nodes) > 1:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, tid_name = tid_names

    # 1. if done[w]: return
    done_idx = None
    if (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None:
        return None

    # 2. ne, nf, nefc = wp.min(njmax, nefc_in[w])
    ne_idx = nf_idx = nefc_idx = njmax_idx = None
    ne_var = nf_var = nefc_var = None
    if isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name):
        ne_var = body[2].targets[0].id
        ne_idx = _match_1d_sub(body[2].value, w_name, arg_map, int32)
    if isinstance(body[3], ast.Assign) and len(body[3].targets) == 1 and isinstance(body[3].targets[0], ast.Name):
        nf_var = body[3].targets[0].id
        nf_idx = _match_1d_sub(body[3].value, w_name, arg_map, int32)
    if (
        isinstance(body[4], ast.Assign)
        and len(body[4].targets) == 1
        and isinstance(body[4].targets[0], ast.Name)
        and isinstance(body[4].value, ast.Call)
        and _is_wp_call(adj, body[4].value, "min")
        and len(body[4].value.args) == 2
    ):
        nefc_var = body[4].targets[0].id
        a0, a1 = body[4].value.args
        c0 = _match_1d_sub(a0, w_name, arg_map, int32)
        c1 = _match_1d_sub(a1, w_name, arg_map, int32)
        if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
            nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
        elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
            nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    if any(x is None for x in (ne_idx, nf_idx, nefc_idx, njmax_idx)):
        return None

    # Reject INCREMENTAL=True (presence of `recompute_jv = not search_unchanged[w]`).
    for stmt in body[5:]:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.UnaryOp)
            and isinstance(stmt.value.op, ast.Not)
            and _match_1d_sub(stmt.value.operand, w_name, arg_map, wp_bool) is not None
        ):
            return None

    # 3. FUSE_JV block (sparse or dense)
    rownnz_idx = rowadr_idx = colind_idx = j_idx = search_idx = jv_out_idx = None
    is_sparse_jv: bool | None = None
    for stmt in body[5:]:
        if isinstance(stmt, ast.If) and not stmt.orelse:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name) and len(sub.body) == 2:
                    s_call, s_store = sub.body
                    if (
                        isinstance(s_call, ast.Assign)
                        and len(s_call.targets) == 1
                        and isinstance(s_call.value, ast.Call)
                        and len(s_call.value.args) == 7
                        and isinstance(s_store, ast.Assign)
                        and len(s_store.targets) == 1
                    ):
                        ca = s_call.value.args
                        if (
                            all(isinstance(ca[k], ast.Name) and ca[k].id in arg_map for k in (0, 1, 2, 3, 6))
                            and isinstance(ca[4], ast.Name)
                            and ca[4].id == w_name
                            and isinstance(ca[5], ast.Name)
                            and ca[5].id == sub.target.id
                        ):
                            r0, t0 = arg_map[ca[0].id]
                            r1, t1 = arg_map[ca[1].id]
                            r2, t2 = arg_map[ca[2].id]
                            r3, t3 = arg_map[ca[3].id]
                            r6, t6 = arg_map[ca[6].id]
                            jv_o = _match_2d_sub(s_store.targets[0], w_name, sub.target.id, arg_map, float32)
                            if (
                                jv_o is not None
                                and matches_array_class(t0, array) and t0.ndim == 2 and t0.dtype == int32
                                and matches_array_class(t1, array) and t1.ndim == 2 and t1.dtype == int32
                                and matches_array_class(t2, array) and t2.ndim == 3 and t2.dtype == int32
                                and matches_array_class(t3, array) and t3.ndim == 3 and t3.dtype == float32
                                and matches_array_class(t6, array) and t6.ndim == 2 and t6.dtype == float32
                            ):
                                rownnz_idx, rowadr_idx, colind_idx, j_idx, search_idx, jv_out_idx = (
                                    r0, r1, r2, r3, r6, jv_o
                                )
                                is_sparse_jv = True
                elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name) and len(sub.body) == 3:
                    s_init, s_inner, s_store = sub.body
                    if (
                        isinstance(s_init, ast.Assign)
                        and len(s_init.targets) == 1
                        and isinstance(s_init.targets[0], ast.Name)
                        and isinstance(s_inner, ast.For)
                        and isinstance(s_inner.target, ast.Name)
                        and len(s_inner.body) == 1
                        and isinstance(s_inner.body[0], ast.AugAssign)
                        and isinstance(s_inner.body[0].op, ast.Add)
                        and isinstance(s_inner.body[0].target, ast.Name)
                        and s_inner.body[0].target.id == s_init.targets[0].id
                        and isinstance(s_inner.body[0].value, ast.BinOp)
                        and isinstance(s_inner.body[0].value.op, ast.Mult)
                        and isinstance(s_store, ast.Assign)
                        and len(s_store.targets) == 1
                        and isinstance(s_store.value, ast.Name)
                        and s_store.value.id == s_init.targets[0].id
                    ):
                        efc_v = sub.target.id
                        dof_v = s_inner.target.id
                        mul_l, mul_r = s_inner.body[0].value.left, s_inner.body[0].value.right
                        jc = _match_3d_sub(mul_l, w_name, efc_v, dof_v, arg_map, float32)
                        sc = _match_2d_sub(mul_r, w_name, dof_v, arg_map, float32)
                        if jc is None or sc is None:
                            jc = _match_3d_sub(mul_r, w_name, efc_v, dof_v, arg_map, float32)
                            sc = _match_2d_sub(mul_l, w_name, dof_v, arg_map, float32)
                        jv_o = _match_2d_sub(s_store.targets[0], w_name, efc_v, arg_map, float32)
                        if jc is not None and sc is not None and jv_o is not None:
                            j_idx, search_idx, jv_out_idx = jc, sc, jv_o
                            is_sparse_jv = False
    if is_sparse_jv is not None:
        if j_idx is None or search_idx is None or jv_out_idx is None:
            return None
        if is_sparse_jv and any(x is None for x in (rownnz_idx, rowadr_idx, colind_idx)):
            return None

    # 4. Elliptic prepare block: impratio_invsqrt, nacon, efc_type == CT_ELLIPTIC, efc_id, contact_efc_address,
    #    contact_dim, contact_friction, Jaref, jv, D, quad_out. Reject IS_DISCRETE=True.
    impratio_idx = nacon_idx = efc_type_idx = ct_elliptic = efc_id_idx = None
    contact_efc_addr_idx = contact_dim_idx = contact_friction_idx = None
    jaref_in_idx = jv_in_idx = d_idx = quad_out_idx = None
    impratio_var = None

    for stmt in body[5:]:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if nacon_idx is None:
                nc = _match_1d_const0_sub(stmt.value, arg_map, int32)
                if nc is not None:
                    nacon_idx = nc
            if impratio_idx is None:
                im = _match_1d_world_or_mod(stmt.value, w_name, arg_map, float32)
                if im is not None:
                    # Defer check: tolerance & ls_tolerance also match _match_1d_world_or_mod;
                    # impratio_invsqrt appears BEFORE tolerance (right before nacon).
                    if nacon_idx is None:
                        impratio_idx = im
                        impratio_var = stmt.targets[0].id
        elif (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.iter, ast.Call)
            and len(stmt.iter.args) == 3
            and isinstance(stmt.iter.args[0], ast.Name)
            and stmt.iter.args[0].id == tid_name
            and isinstance(stmt.iter.args[1], ast.Name)
            and stmt.iter.args[1].id == nefc_var
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.If)
            and not stmt.body[0].orelse
            and isinstance(stmt.body[0].test, ast.Compare)
            and len(stmt.body[0].test.ops) == 1
            and isinstance(stmt.body[0].test.ops[0], ast.Eq)
        ):
            efc_v = stmt.target.id
            et = _match_2d_sub(stmt.body[0].test.left, w_name, efc_v, arg_map, int32)
            ct = _resolve_int_const(adj, stmt.body[0].test.comparators[0])
            if et is not None and ct is not None:
                efc_type_idx = et
                ct_elliptic = ct
                con_var = None
                for sub in ast.walk(stmt.body[0]):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                        if con_var is None:
                            ei = _match_2d_sub(sub.value, w_name, efc_v, arg_map, int32)
                            if ei is not None and ei != efc_type_idx:
                                efc_id_idx = ei
                                con_var = sub.targets[0].id
                        elif isinstance(sub.value, ast.Call) and len(sub.value.args) == 2:
                            # Reject IS_DISCRETE=True (_elliptic_mu_scale(D0, D1))
                            if _match_2d_sub(sub.value.args[0], w_name, efc_v, arg_map, float32) is not None:
                                return None
                        elif (
                            isinstance(sub.value, ast.Subscript)
                            and isinstance(sub.value.value, ast.Name)
                            and sub.value.value.id in arg_map
                            and isinstance(sub.value.slice, ast.Name)
                            and sub.value.slice.id == con_var
                        ):
                            ai, at = arg_map[sub.value.value.id]
                            if matches_array_class(at, array) and at.ndim == 1 and at.dtype == int32:
                                contact_dim_idx = ai
                            elif _is_vec_array(at, 1, 5, float32):
                                contact_friction_idx = ai
                        else:
                            cea = _match_2d_first_const_sub(sub.value, con_var, 0, arg_map, int32)
                            if cea is not None:
                                contact_efc_addr_idx = cea
                    elif (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Subscript)
                        and isinstance(sub.targets[0].value, ast.Name)
                        and sub.targets[0].value.id in arg_map
                    ):
                        ai, at = arg_map[sub.targets[0].value.id]
                        if _is_vec_array(at, 2, 3, float32):
                            quad_out_idx = ai
                # Also reject IS_DISCRETE=True if mu_scale is assigned a Call anywhere inside prepare loop
                for sub in ast.walk(stmt.body[0]):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and isinstance(sub.value, ast.Call)
                        and len(sub.value.args) == 2
                        and isinstance(sub.value.args[1], ast.Subscript)
                        and _match_2d_sub(sub.value.args[1], w_name, sub.value.args[1].slice.elts[1].id if isinstance(sub.value.args[1].slice, ast.Tuple) and len(sub.value.args[1].slice.elts) == 2 and isinstance(sub.value.args[1].slice.elts[1], ast.Name) else "", arg_map, float32) is not None
                    ):
                        return None
                # Extract Jaref, jv, D from `if efcid == efcid0:` body
                for sub in ast.walk(stmt.body[0]):
                    if isinstance(sub, ast.If) and not sub.orelse and len(sub.body) >= 12:
                        s0, s1, s2 = sub.body[0], sub.body[1], sub.body[2]
                        if all(isinstance(s, ast.Assign) and len(s.targets) == 1 for s in (s0, s1, s2)):
                            ja_c = _match_2d_sub(s0.value, w_name, efc_v, arg_map, float32)
                            jv_c = _match_2d_sub(s1.value, w_name, efc_v, arg_map, float32)
                            d_c = _match_2d_sub(s2.value, w_name, efc_v, arg_map, float32)
                            if all(x is not None for x in (ja_c, jv_c, d_c)):
                                jaref_in_idx, jv_in_idx, d_idx = ja_c, jv_c, d_c

    if any(
        x is None
        for x in (
            impratio_idx, nacon_idx, efc_type_idx, ct_elliptic, efc_id_idx,
            contact_efc_addr_idx, contact_dim_idx, contact_friction_idx,
            jaref_in_idx, jv_in_idx, d_idx, quad_out_idx,
        )
    ):
        return None

    # 5. tolerance, ls_tolerance, snorm, gtol
    tol_idx = ls_tol_idx = sdot_idx = scale_idx = None
    tol_var = ls_tol_var = snorm_var = None
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            val = stmt.value
            if isinstance(val, ast.Call) and _is_wp_call(adj, val, "sqrt") and len(val.args) == 1:
                sd = _match_1d_sub(val.args[0], w_name, arg_map, float32)
                if sd is not None:
                    sdot_idx = sd
                    snorm_var = vname
            elif (
                isinstance(val, ast.BinOp)
                and isinstance(val.op, ast.Div)
                and isinstance(val.left, ast.BinOp)
                and isinstance(val.left.op, ast.Mult)
                and isinstance(val.left.left, ast.BinOp)
                and isinstance(val.left.left.op, ast.Mult)
            ):
                sc = _match_1d_sub(val.right, w_name, arg_map, float32)
                if (
                    sc is not None
                    and isinstance(val.left.right, ast.Name)
                    and val.left.right.id == snorm_var
                    and isinstance(val.left.left.left, ast.Name)
                    and isinstance(val.left.left.right, ast.Name)
                ):
                    scale_idx = sc
                    tol_var = val.left.left.left.id
                    ls_tol_var = val.left.left.right.id
    if scale_idx is None or sdot_idx is None or tol_var is None or ls_tol_var is None:
        return None
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == tol_var:
                tol_idx = _match_1d_world_or_mod(stmt.value, w_name, arg_map, float32)
            elif stmt.targets[0].id == ls_tol_var:
                ls_tol_idx = _match_1d_world_or_mod(stmt.value, w_name, arg_map, float32)
    if tol_idx is None or ls_tol_idx is None:
        return None

    # 6. local_gauss, local_p0 (floss_idx, quad_in_idx), LS_ITERATIONS, qacc/Ma, Jaref
    nv_idx = ma_idx = qfrc_smooth_idx = mv_idx = None
    floss_idx = quad_in_idx = ls_iterations = None
    qacc_idx = jaref_out_idx = imp_idx = alpha_idx = overflow_idx = overflow_ls_bit = None

    for stmt in body:
        if isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call) and len(stmt.iter.args) == 3:
            a0, a1, _a2 = stmt.iter.args
            if (
                isinstance(a0, ast.Name)
                and a0.id == tid_name
                and isinstance(a1, ast.Name)
                and a1.id in arg_map
                and arg_map[a1.id][1] == int32
                and len(stmt.body) == 2
            ):
                dof_var = stmt.target.id if isinstance(stmt.target, ast.Name) else None
                if dof_var is not None:
                    s0, s1 = stmt.body
                    if (
                        isinstance(s0, ast.AugAssign)
                        and isinstance(s0.op, ast.Add)
                        and isinstance(s1, ast.AugAssign)
                        and isinstance(s1.op, ast.Add)
                    ):
                        qa = _match_2d_sub(s0.target, w_name, dof_var, arg_map, float32)
                        ma = _match_2d_sub(s1.target, w_name, dof_var, arg_map, float32)
                        if qa is not None and ma is not None:
                            qacc_idx, ma_idx, nv_idx = qa, ma, arg_map[a1.id][0]
                    elif isinstance(s0, ast.Assign) and isinstance(s1, ast.AugAssign) and isinstance(s1.op, ast.Add):
                        sc_cand = _match_2d_sub(s0.value, w_name, dof_var, arg_map, float32)
                        if sc_cand is not None and (search_idx is None or sc_cand == search_idx):
                            if search_idx is None:
                                search_idx = sc_cand
                            nv_idx = arg_map[a1.id][0]
                            if isinstance(s1.value, ast.Call) and len(s1.value.args) == 2:
                                e0, e1 = s1.value.args
                                if (
                                    isinstance(e0, ast.BinOp)
                                    and isinstance(e0.op, ast.Mult)
                                    and isinstance(e0.right, ast.BinOp)
                                    and isinstance(e0.right.op, ast.Sub)
                                ):
                                    ma_c = _match_2d_sub(e0.right.left, w_name, dof_var, arg_map, float32)
                                    qs_c = _match_2d_sub(e0.right.right, w_name, dof_var, arg_map, float32)
                                    if ma_c is not None and qs_c is not None:
                                        ma_idx, qfrc_smooth_idx = ma_c, qs_c
                                if isinstance(e1, ast.BinOp) and isinstance(e1.op, ast.Mult):
                                    mv_c = _match_2d_sub(e1.right, w_name, dof_var, arg_map, float32)
                                    if mv_c is not None:
                                        mv_idx = mv_c
            elif (
                isinstance(a0, ast.Name)
                and a0.id == tid_name
                and isinstance(a1, ast.Name)
                and a1.id == nefc_var
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.AugAssign)
                and isinstance(stmt.body[0].op, ast.Add)
            ):
                efc_var = stmt.target.id if isinstance(stmt.target, ast.Name) else None
                if efc_var is not None:
                    jo = _match_2d_sub(stmt.body[0].target, w_name, efc_var, arg_map, float32)
                    if jo is not None:
                        jaref_out_idx = jo
            elif isinstance(a0, ast.BinOp) and isinstance(a0.op, ast.Add) and isinstance(a1, ast.Name) and a1.id == nefc_var:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call) and len(sub.args) == 14:
                        # (efcid, ne, nf, mu_scale, efc_type, efc_D[w], efc_frictionloss[w], ...)
                        fl_arg = sub.args[6]
                        if isinstance(fl_arg, ast.Subscript) and isinstance(fl_arg.value, ast.Name) and fl_arg.value.id in arg_map:
                            ai, at = arg_map[fl_arg.value.id]
                            if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                                floss_idx = ai
                    elif isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in arg_map:
                        ai, at = arg_map[sub.value.id]
                        if _is_vec_array(at, 2, 3, float32):
                            quad_in_idx = ai
        if isinstance(stmt, ast.If) and not stmt.orelse:
            for sub in stmt.body:
                if (
                    isinstance(sub, ast.For)
                    and isinstance(sub.iter, ast.Call)
                    and isinstance(sub.iter.func, ast.Name)
                    and adj.resolve_path([sub.iter.func.id]) is builtins.range
                    and len(sub.iter.args) == 1
                ):
                    nit = _resolve_int_const(adj, sub.iter.args[0])
                    if nit is not None and nit > 0:
                        ls_iterations = nit

    # 7. tid == 0 epilogue (3 statements when INCREMENTAL=False)
    last_stmt = body[-1]
    if (
        isinstance(last_stmt, ast.If)
        and not last_stmt.orelse
        and isinstance(last_stmt.test, ast.Compare)
        and len(last_stmt.test.ops) == 1
        and isinstance(last_stmt.test.ops[0], ast.Eq)
        and isinstance(last_stmt.test.left, ast.Name)
        and last_stmt.test.left.id == tid_name
        and _is_int_const(last_stmt.test.comparators[0], 0)
        and len(last_stmt.body) == 3
    ):
        s_imp, s_alp, s_ov = last_stmt.body
        if isinstance(s_imp, ast.Assign) and len(s_imp.targets) == 1:
            imp_idx = _match_1d_sub(s_imp.targets[0], w_name, arg_map, float32)
        if isinstance(s_alp, ast.Assign) and len(s_alp.targets) == 1:
            alpha_idx = _match_1d_sub(s_alp.targets[0], w_name, arg_map, float32)
        if (
            isinstance(s_ov, ast.If)
            and not s_ov.orelse
            and len(s_ov.body) in (1, 2)
        ):
            ov_atomic_stmt = None
            if len(s_ov.body) == 1:
                if printf_nodes:
                    return None
                ov_atomic_stmt = s_ov.body[0]
            else:
                pf_s, ov_atomic_stmt = s_ov.body
                if not (
                    isinstance(pf_s, ast.Expr)
                    and isinstance(pf_s.value, ast.Call)
                    and _is_wp_call(adj, pf_s.value, "printf")
                    and pf_s.value in printf_nodes
                ):
                    return None
            if (
                isinstance(ov_atomic_stmt, ast.Expr)
                and isinstance(ov_atomic_stmt.value, ast.Call)
                and _is_wp_call(adj, ov_atomic_stmt.value, "atomic_or")
                and len(ov_atomic_stmt.value.args) == 3
            ):
                oa = ov_atomic_stmt.value.args
                if isinstance(oa[0], ast.Name) and oa[0].id in arg_map and isinstance(oa[1], ast.Name) and oa[1].id == w_name:
                    ai, at = arg_map[oa[0].id]
                    bit = _resolve_int_const(adj, oa[2])
                    if matches_array_class(at, array) and at.ndim == 1 and at.dtype == int32 and bit is not None:
                        overflow_idx = ai
                        overflow_ls_bit = bit

    if is_sparse_jv is None:
        if jv_in_idx is None:
            return None
        jv_out_idx = jv_in_idx
        j_idx = -1

    req = (
        nv_idx, tol_idx, ls_tol_idx, impratio_idx, ne_idx, nf_idx, nefc_idx, qfrc_smooth_idx,
        contact_friction_idx, contact_dim_idx, contact_efc_addr_idx, efc_type_idx, efc_id_idx,
        j_idx, d_idx, floss_idx, njmax_idx, nacon_idx, scale_idx, jaref_in_idx, search_idx,
        sdot_idx, mv_idx, jv_in_idx, quad_in_idx, done_idx, qacc_idx, ma_idx, overflow_idx,
        jaref_out_idx, jv_out_idx, quad_out_idx, imp_idx, alpha_idx,
        ls_iterations, overflow_ls_bit, ct_elliptic,
    )
    if any(x is None for x in req):
        return None

    return {
        "role": "linesearch_iter_elliptic",
        "nv_idx": int(nv_idx),
        "tol_idx": int(tol_idx),
        "ls_tol_idx": int(ls_tol_idx),
        "impratio_idx": int(impratio_idx),
        "ne_idx": int(ne_idx),
        "nf_idx": int(nf_idx),
        "nefc_idx": int(nefc_idx),
        "qfrc_smooth_idx": int(qfrc_smooth_idx),
        "contact_friction_idx": int(contact_friction_idx),
        "contact_dim_idx": int(contact_dim_idx),
        "contact_efc_addr_idx": int(contact_efc_addr_idx),
        "efc_type_idx": int(efc_type_idx),
        "efc_id_idx": int(efc_id_idx),
        "rownnz_idx": int(rownnz_idx) if rownnz_idx is not None else -1,
        "rowadr_idx": int(rowadr_idx) if rowadr_idx is not None else -1,
        "colind_idx": int(colind_idx) if colind_idx is not None else -1,
        "j_idx": int(j_idx),
        "d_idx": int(d_idx),
        "floss_idx": int(floss_idx),
        "njmax_idx": int(njmax_idx),
        "nacon_idx": int(nacon_idx),
        "scale_idx": int(scale_idx),
        "jaref_in_idx": int(jaref_in_idx),
        "search_idx": int(search_idx),
        "sdot_idx": int(sdot_idx),
        "mv_idx": int(mv_idx),
        "jv_in_idx": int(jv_in_idx),
        "quad_in_idx": int(quad_in_idx),
        "done_idx": int(done_idx),
        "qacc_idx": int(qacc_idx),
        "ma_idx": int(ma_idx),
        "overflow_idx": int(overflow_idx),
        "jaref_out_idx": int(jaref_out_idx),
        "jv_out_idx": int(jv_out_idx),
        "quad_out_idx": int(quad_out_idx),
        "imp_idx": int(imp_idx),
        "alpha_idx": int(alpha_idx),
        "ls_iterations": int(ls_iterations),
        "overflow_ls_bit": int(overflow_ls_bit),
        "ct_elliptic": int(ct_elliptic),
        "is_sparse": 2 if is_sparse_jv is None else (1 if is_sparse_jv else 0),
        "num_args": len(adj.args),
    }


def match_update_efc_elliptic(adj) -> dict[str, Any] | None:
    """Structurally match `_update_constraint_efc(track_changes=False, cone_rows=..., is_discrete=False, deterministic=False)`."""
    if (
        adj.kernel_dim != 2
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 6:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, tid_name = tid_names

    # body[1]: if done[w]: return
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None:
        return None

    # body[2], body[3]: ne = ne_in[w]; nf = nf_in[w]
    if not (
        isinstance(body[2], ast.Assign)
        and len(body[2].targets) == 1
        and isinstance(body[3], ast.Assign)
        and len(body[3].targets) == 1
    ):
        return None
    ne_idx = _match_1d_sub(body[2].value, w_name, arg_map, int32)
    nf_idx = _match_1d_sub(body[3].value, w_name, arg_map, int32)
    if ne_idx is None or nf_idx is None:
        return None

    # body[5]: for efcid in range(tid, wp.min(nefc_in[w], njmax_in), efc_stride):
    loop = body[5]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and len(loop.iter.args) == 3
        and isinstance(loop.iter.args[0], ast.Name)
        and loop.iter.args[0].id == tid_name
        and isinstance(loop.iter.args[1], ast.Call)
        and _is_wp_call(adj, loop.iter.args[1], "min")
        and len(loop.iter.args[1].args) == 2
        and isinstance(loop.iter.args[2], ast.Name)
        and loop.iter.args[2].id in arg_map
        and arg_map[loop.iter.args[2].id][1] == int32
    ):
        return None
    efc_v = loop.target.id
    a0, a1 = loop.iter.args[1].args
    c0 = _match_1d_sub(a0, w_name, arg_map, int32)
    c1 = _match_1d_sub(a1, w_name, arg_map, int32)
    if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
        nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
    elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
        nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    else:
        return None

    # Reject track_changes=True (presence of atomic_add in loop)
    for n in ast.walk(loop):
        if isinstance(n, ast.Call) and _is_wp_call(adj, n, "atomic_add"):
            return None

    impratio_idx = efc_type_idx = ct_elliptic = efc_id_idx = None
    contact_friction_idx = contact_dim_idx = contact_efc_addr_idx = nacon_idx = None
    jaref_idx = d_idx = floss_idx = force_idx = state_idx = None
    cone_rows = 0
    st_cone = 4

    for stmt in loop.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if (
                isinstance(stmt.value, ast.Compare)
                and len(stmt.value.ops) == 1
                and isinstance(stmt.value.ops[0], ast.Eq)
            ):
                et = _match_2d_sub(stmt.value.left, w_name, efc_v, arg_map, int32)
                ct = _resolve_int_const(adj, stmt.value.comparators[0])
                if et is not None and ct is not None:
                    efc_type_idx, ct_elliptic = et, ct
            elif isinstance(stmt.value, ast.IfExp) and floss_idx is None:
                fl = _match_2d_sub(stmt.value.body, w_name, efc_v, arg_map, float32)
                if fl is not None:
                    floss_idx = fl
            elif isinstance(stmt.value, ast.Call) and len(stmt.value.args) == 13:
                ja = _match_2d_sub(stmt.value.args[3], w_name, efc_v, arg_map, float32)
                di = _match_2d_sub(stmt.value.args[4], w_name, efc_v, arg_map, float32)
                if ja is not None and di is not None:
                    jaref_idx, d_idx = ja, di
            else:
                fo = _match_2d_sub(stmt.targets[0], w_name, efc_v, arg_map, float32)
                if fo is not None:
                    force_idx = fo
                st = _match_2d_sub(stmt.targets[0], w_name, efc_v, arg_map, int32)
                if st is not None:
                    state_idx = st
        elif isinstance(stmt, ast.If) and not stmt.orelse:
            # Either `if is_elliptic:` or `if new_state == CONE:` (CONE_ROWS=True)
            if isinstance(stmt.test, ast.Compare) and len(stmt.test.ops) == 1 and isinstance(stmt.test.ops[0], ast.Eq):
                sc = _resolve_int_const(adj, stmt.test.comparators[0])
                if sc is not None and len(stmt.body) == 4:
                    cone_rows = 1
                    st_cone = int(sc)
            elif isinstance(stmt.test, ast.Name):
                con_var = None
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                        if con_var is None:
                            ei = _match_2d_sub(sub.value, w_name, efc_v, arg_map, int32)
                            if ei is not None and ei != efc_type_idx:
                                efc_id_idx = ei
                                con_var = sub.targets[0].id
                        else:
                            im = _match_1d_world_or_mod(sub.value, w_name, arg_map, float32)
                            if im is not None:
                                impratio_idx = im
                            cea = _match_2d_first_const_sub(sub.value, con_var, 0, arg_map, int32)
                            if cea is not None:
                                contact_efc_addr_idx = cea
                            if (
                                isinstance(sub.value, ast.Subscript)
                                and isinstance(sub.value.value, ast.Name)
                                and sub.value.value.id in arg_map
                                and isinstance(sub.value.slice, ast.Name)
                                and sub.value.slice.id == con_var
                            ):
                                ai, at = arg_map[sub.value.value.id]
                                if matches_array_class(at, array) and at.ndim == 1 and at.dtype == int32:
                                    contact_dim_idx = ai
                                elif _is_vec_array(at, 1, 5, float32):
                                    contact_friction_idx = ai
                    elif isinstance(sub, ast.Subscript) and nacon_idx is None:
                        nc = _match_1d_const0_sub(sub, arg_map, int32)
                        if nc is not None:
                            nacon_idx = nc

    # If impratio_idx is None, IS_DISCRETE=True was folded in -> reject!
    req = (
        impratio_idx, ne_idx, nf_idx, nefc_idx, njmax_idx, nacon_idx,
        efc_type_idx, ct_elliptic, efc_id_idx, contact_friction_idx,
        contact_dim_idx, contact_efc_addr_idx, jaref_idx, d_idx, floss_idx,
        done_idx, force_idx, state_idx,
    )
    if any(x is None for x in req):
        return None

    return {
        "role": "update_efc_elliptic",
        "impratio_idx": int(impratio_idx),
        "ne_idx": int(ne_idx),
        "nf_idx": int(nf_idx),
        "nefc_idx": int(nefc_idx),
        "njmax_idx": int(njmax_idx),
        "nacon_idx": int(nacon_idx),
        "efc_type_idx": int(efc_type_idx),
        "ct_elliptic": int(ct_elliptic),
        "efc_id_idx": int(efc_id_idx),
        "contact_friction_idx": int(contact_friction_idx),
        "contact_dim_idx": int(contact_dim_idx),
        "contact_efc_addr_idx": int(contact_efc_addr_idx),
        "jaref_idx": int(jaref_idx),
        "d_idx": int(d_idx),
        "floss_idx": int(floss_idx),
        "done_idx": int(done_idx),
        "force_idx": int(force_idx),
        "state_idx": int(state_idx),
        "cone_rows": int(cone_rows),
        "st_cone": int(st_cone),
        "num_args": len(adj.args),
    }


def match_jtdaj_dense_tiled(adj) -> dict[str, Any] | None:
    """Structurally match `_update_gradient_JTDAJ_dense_tiled` (both elliptic=True and elliptic=False)."""
    if (
        adj.kernel_dim != 2
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 10:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    w_name, _rank_name = tid_names

    # body[1]: if done[w]: return
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None:
        return None

    # body[2]: nefc = wp.min(nefc_in[w], njmax)
    nefc_idx = njmax_const = None
    if (
        isinstance(body[2], ast.Assign)
        and len(body[2].targets) == 1
        and isinstance(body[2].value, ast.Call)
        and _is_wp_call(adj, body[2].value, "min")
        and len(body[2].value.args) == 2
    ):
        a0, a1 = body[2].value.args
        c0 = _match_1d_sub(a0, w_name, arg_map, int32)
        c1 = _match_1d_sub(a1, w_name, arg_map, int32)
        if c0 is not None:
            nefc_idx, njmax_const = c0, _resolve_int_const(adj, a1)
        elif c1 is not None:
            nefc_idx, njmax_const = c1, _resolve_int_const(adj, a0)
    if nefc_idx is None or njmax_const is None or njmax_const <= 0:
        return None

    nv_idx = m_colind_idx = m_hinit_i_idx = m_idx = j_idx = d_idx = state_idx = h_idx = None
    nv_pad_const = nC_const = None
    is_elliptic = 0

    for stmt in body[3:]:
        # tile_reshape(m_tile, (nv_pad, nv_pad))
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.Call)
            and _is_wp_call(adj, stmt.value, "tile_reshape")
            and len(stmt.value.args) == 2
            and isinstance(stmt.value.args[1], ast.Tuple)
            and len(stmt.value.args[1].elts) == 2
        ):
            r0 = _resolve_int_const(adj, stmt.value.args[1].elts[0])
            r1 = _resolve_int_const(adj, stmt.value.args[1].elts[1])
            if r0 is not None and r0 == r1 and 2 <= r0 <= 48:
                nv_pad_const = r0
        # CSR scatter loop: M_colind[ec] * nv_pad + M_hinit_i[ec], M_in[w, ec]
        elif isinstance(stmt, ast.For):
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.value, ast.BinOp)
                    and isinstance(sub.value.op, ast.Add)
                    and isinstance(sub.value.left, ast.BinOp)
                    and isinstance(sub.value.left.op, ast.Mult)
                    and isinstance(sub.value.left.left, ast.Subscript)
                    and isinstance(sub.value.right, ast.Subscript)
                ):
                    ll = sub.value.left.left
                    rr = sub.value.right
                    if (
                        isinstance(ll.value, ast.Name) and ll.value.id in arg_map
                        and isinstance(rr.value, ast.Name) and rr.value.id in arg_map
                    ):
                        i0, t0 = arg_map[ll.value.id]
                        i1, t1 = arg_map[rr.value.id]
                        if (
                            matches_array_class(t0, array) and t0.ndim == 1 and t0.dtype == int32
                            and matches_array_class(t1, array) and t1.ndim == 1 and t1.dtype == int32
                        ):
                            m_colind_idx, m_hinit_i_idx = i0, i1
                elif (
                    isinstance(sub, ast.Compare)
                    and len(sub.ops) == 1
                    and isinstance(sub.ops[0], ast.Lt)
                    and len(sub.comparators) == 1
                ):
                    comp = sub.comparators[0]
                    if nC_const is None:
                        nc = _resolve_int_const(adj, comp)
                        if nc is not None and nc > 0:
                            nC_const = nc
                    if isinstance(comp, ast.Name) and comp.id in arg_map and arg_map[comp.id][1] == int32:
                        nv_idx = arg_map[comp.id][0]
                elif isinstance(sub, ast.Call) and _is_wp_call(adj, sub, "tile_scatter_masked") and len(sub.args) == 4:
                    val_arg = sub.args[2]
                    if isinstance(val_arg, ast.Subscript) and isinstance(val_arg.value, ast.Name) and val_arg.value.id in arg_map:
                        ai, at = arg_map[val_arg.value.id]
                        if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                            m_idx = ai
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "tile_load"
                    and len(sub.args) >= 1
                ):
                    a0 = sub.args[0]
                    if isinstance(a0, ast.Subscript) and isinstance(a0.value, ast.Name) and a0.value.id in arg_map:
                        ai, at = arg_map[a0.value.id]
                        if matches_array_class(at, array) and at.ndim == 3 and at.dtype == float32:
                            j_idx = ai
                        elif matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32:
                            state_idx = ai
                        elif matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                            if d_idx is None:
                                d_idx = ai
                            elif ai != d_idx:
                                is_elliptic = 1
                elif isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in arg_map:
                    pass
                elif isinstance(sub, ast.Call) and len(sub.args) == 11:
                    # _rewrite_cone_rows(...)
                    is_elliptic = 1
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "tile_store"
            and len(stmt.value.args) >= 1
        ):
            a0 = stmt.value.args[0]
            if isinstance(a0, ast.Subscript) and isinstance(a0.value, ast.Name) and a0.value.id in arg_map:
                ai, at = arg_map[a0.value.id]
                if matches_array_class(at, array) and at.ndim == 3 and at.dtype == float32:
                    h_idx = ai

    # If nv_idx wasn't found via `< nv`, check `for it in range((nv_pad - nv + lanes - 1) // lanes):`
    if nv_idx is None:
        for arg_i, arg in enumerate(adj.args):
            if arg.type == int32:
                nv_idx = arg_i
                break

    req = (
        nv_idx, m_colind_idx, m_hinit_i_idx, nefc_idx, m_idx, j_idx, d_idx, state_idx,
        done_idx, h_idx, nv_pad_const, njmax_const, nC_const,
    )
    if any(x is None for x in req):
        return None

    return {
        "role": "jtdaj_dense_tiled",
        "nv_idx": int(nv_idx),
        "m_colind_idx": int(m_colind_idx),
        "m_hinit_i_idx": int(m_hinit_i_idx),
        "nefc_idx": int(nefc_idx),
        "m_idx": int(m_idx),
        "j_idx": int(j_idx),
        "d_idx": int(d_idx),
        "state_idx": int(state_idx),
        "done_idx": int(done_idx),
        "h_idx": int(h_idx),
        "nv_pad_const": int(nv_pad_const),
        "njmax_const": int(njmax_const),
        "nC_const": int(nC_const),
        "is_elliptic": int(is_elliptic),
        "num_args": len(adj.args),
    }


def match_jtdacj_sparse_elliptic(adj) -> dict[str, Any] | None:
    """Structurally match `_JTDACJ_sparse(compact=False, cone_type=ELLIPTIC, is_discrete=False, deterministic=False)`."""
    if (
        adj.kernel_dim != 3
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 5:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # body[0]: worldid, slot, lane = wp.tid()
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Tuple)
        and len(body[0].targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in body[0].targets[0].elts)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name, slot_name, lane_name = (e.id for e in body[0].targets[0].elts)

    done_idx = nblock_idx = None
    adr_idx = nrow_idx = rowadr_idx = rownnz_idx = colind_idx = j_idx = d_idx = state_idx = h_idx = None
    impratio_idx = contact_friction_idx = contact_dim_idx = efc_id_idx = jaref_idx = None
    st_cone = st_quad = max_condim = None

    for stmt in body[1:]:
        if (
            isinstance(stmt, ast.If)
            and not stmt.orelse
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.Return)
            and done_idx is None
        ):
            done_idx = _match_1d_sub(stmt.test, w_name, arg_map, wp_bool)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and nblock_idx is None:
            nb = _match_1d_sub(stmt.value, w_name, arg_map, int32)
            if nb is not None:
                nblock_idx = nb
        elif (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.iter, ast.Call)
            and len(stmt.iter.args) == 3
            and isinstance(stmt.iter.args[0], ast.Name)
            and stmt.iter.args[0].id == slot_name
        ):
            grp_v = stmt.target.id
            head_row_var = None
            for sub in stmt.body:
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    v = sub.targets[0].id
                    i_grp = _match_2d_sub(sub.value, w_name, grp_v, arg_map, int32)
                    if i_grp is not None:
                        if adr_idx is None:
                            adr_idx = i_grp
                            head_row_var = v
                        elif nrow_idx is None:
                            nrow_idx = i_grp
                    elif head_row_var is not None:
                        i_hr = _match_2d_sub(sub.value, w_name, head_row_var, arg_map, int32)
                        if i_hr is not None:
                            if rowadr_idx is None:
                                rowadr_idx = i_hr
                            elif rownnz_idx is None:
                                rownnz_idx = i_hr
                        elif (
                            isinstance(sub.value, ast.Compare)
                            and len(sub.value.ops) == 1
                            and isinstance(sub.value.ops[0], ast.Eq)
                        ):
                            st = _match_2d_sub(sub.value.left, w_name, head_row_var, arg_map, int32)
                            sc = _resolve_int_const(adj, sub.value.comparators[0])
                            if st is not None and sc is not None:
                                state_idx, st_cone = st, sc
                elif isinstance(sub, ast.If) and not sub.orelse and head_row_var is not None:
                    # `if is_cone:` block
                    con_var = None
                    for n in ast.walk(sub):
                        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                            if con_var is None:
                                ei = _match_2d_sub(n.value, w_name, head_row_var, arg_map, int32)
                                if ei is not None and ei not in (adr_idx, nrow_idx, rowadr_idx, rownnz_idx, state_idx):
                                    efc_id_idx = ei
                                    con_var = n.targets[0].id
                            elif con_var is not None and isinstance(n.value, ast.Subscript) and isinstance(n.value.value, ast.Name) and n.value.value.id in arg_map:
                                ai, at = arg_map[n.value.value.id]
                                if matches_array_class(at, array) and at.ndim == 1 and at.dtype == int32:
                                    contact_dim_idx = ai
                        elif isinstance(n, ast.For) and isinstance(n.iter, ast.Call) and len(n.iter.args) == 2 and _is_int_const(n.iter.args[0], 1):
                            mc = _resolve_int_const(adj, n.iter.args[1])
                            if mc is not None and mc in (3, 4, 6):
                                max_condim = mc
                        elif isinstance(n, ast.Call) and len(n.args) == 8:
                            # curvature_terms(opt_impratio_invsqrt, efc_D_in, contact_friction_in[conid], ctx_Jaref_in, ...)
                            ca = n.args
                            if isinstance(ca[0], ast.Name) and ca[0].id in arg_map:
                                ai, at = arg_map[ca[0].id]
                                if matches_array_class(at, array) and at.ndim == 1 and at.dtype == float32:
                                    impratio_idx = ai
                            if isinstance(ca[1], ast.Name) and ca[1].id in arg_map:
                                ai, at = arg_map[ca[1].id]
                                if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                                    d_idx = ai
                            if isinstance(ca[2], ast.Subscript) and isinstance(ca[2].value, ast.Name) and ca[2].value.id in arg_map:
                                ai, at = arg_map[ca[2].value.id]
                                if _is_vec_array(at, 1, 5, float32):
                                    contact_friction_idx = ai
                            if isinstance(ca[3], ast.Name) and ca[3].id in arg_map:
                                ai, at = arg_map[ca[3].id]
                                if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                                    jaref_idx = ai
                elif (
                    isinstance(sub, ast.For)
                    and isinstance(sub.iter, ast.Call)
                    and len(sub.iter.args) == 3
                    and isinstance(sub.iter.args[0], ast.Name)
                    and sub.iter.args[0].id == lane_name
                ):
                    for n in ast.walk(sub):
                        if isinstance(n, ast.Subscript):
                            ci = _match_3d_zero_sub(n, w_name, arg_map, int32)
                            if ci is not None:
                                colind_idx = ci
                            ji = _match_3d_zero_sub(n, w_name, arg_map, float32)
                            if ji is not None:
                                j_idx = ji
                        elif isinstance(n, ast.Call) and _is_wp_call(adj, n, "atomic_add") and len(n.args) == 3:
                            a0 = n.args[0]
                            if isinstance(a0, ast.Subscript) and isinstance(a0.value, ast.Name) and a0.value.id in arg_map:
                                ai, at = arg_map[a0.value.id]
                                if matches_array_class(at, array) and at.ndim == 3 and at.dtype == float32:
                                    h_idx = ai
                        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq):
                            if isinstance(n.left, ast.Subscript) and isinstance(n.left.value, ast.Name) and n.left.value.id in arg_map:
                                ai, _ = arg_map[n.left.value.id]
                                if ai == state_idx:
                                    sq = _resolve_int_const(adj, n.comparators[0])
                                    if sq is not None:
                                        st_quad = sq

    # Detect optional compact=True (dof_cdof_in indexed in the inner entry loop)
    dof_cdof_idx = -1
    for n in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in arg_map:
            ai, at = arg_map[n.value.id]
            if matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32:
                if ai not in (adr_idx, nrow_idx, rowadr_idx, rownnz_idx, state_idx, efc_id_idx):
                    if dof_cdof_idx == -1:
                        dof_cdof_idx = ai
                    elif dof_cdof_idx != ai:
                        return None

    # If max_condim == 3, contact_dim_idx wasn't indexed; find the 1D int32 array param that isn't nblock_idx
    if contact_dim_idx is None:
        for ai, arg in enumerate(adj.args):
            if ai != nblock_idx and matches_array_class(arg.type, array) and arg.type.ndim == 1 and arg.type.dtype == int32:
                contact_dim_idx = ai
                break

    req = (
        done_idx, nblock_idx, adr_idx, nrow_idx, rowadr_idx, rownnz_idx, colind_idx, j_idx,
        d_idx, state_idx, h_idx, impratio_idx, contact_friction_idx, contact_dim_idx,
        efc_id_idx, jaref_idx, st_cone, st_quad, max_condim,
    )
    if any(x is None for x in req):
        return None

    return {
        "role": "jtdacj_sparse_elliptic",
        "impratio_idx": int(impratio_idx),
        "contact_friction_idx": int(contact_friction_idx),
        "contact_dim_idx": int(contact_dim_idx),
        "efc_id_idx": int(efc_id_idx),
        "adr_idx": int(adr_idx),
        "nrow_idx": int(nrow_idx),
        "nblock_idx": int(nblock_idx),
        "rownnz_idx": int(rownnz_idx),
        "rowadr_idx": int(rowadr_idx),
        "colind_idx": int(colind_idx),
        "j_idx": int(j_idx),
        "d_idx": int(d_idx),
        "state_idx": int(state_idx),
        "jaref_idx": int(jaref_idx),
        "done_idx": int(done_idx),
        "h_idx": int(h_idx),
        "st_cone": int(st_cone),
        "st_quad": int(st_quad),
        "max_condim": int(max_condim),
        "dof_cdof_idx": int(dof_cdof_idx),
        "num_args": len(adj.args),
    }


def match_mul_jac_vec_sparse_compact(adj) -> dict[str, Any] | None:
    """Structurally match `_mul_jac_vec_kernel(is_sparse=True, compact=True, subtract_aref=False)`."""
    if adj.kernel_dim != 3 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 4:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Tuple)
        and len(body[0].targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in body[0].targets[0].elts)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name = body[0].targets[0].elts[0].id
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    skip_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if skip_idx is None:
        return None
    nefc_idx = njmax_idx = None
    if (
        isinstance(body[2], ast.Assign)
        and isinstance(body[2].value, ast.Call)
        and _is_wp_call(adj, body[2].value, "min")
        and len(body[2].value.args) == 2
    ):
        a0, a1 = body[2].value.args
        c0 = _match_1d_sub(a0, w_name, arg_map, int32)
        c1 = _match_1d_sub(a1, w_name, arg_map, int32)
        if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
            nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
        elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
            nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    if nefc_idx is None or njmax_idx is None:
        return None
    if not isinstance(body[3], ast.For) or not isinstance(body[3].target, ast.Name):
        return None
    efc_v = body[3].target.id
    rownnz_idx = rowadr_idx = colind_idx = j_idx = dof_cdof_idx = vec_idx = out_idx = None
    aref_idx = -1
    for sub in ast.walk(body[3]):
        if isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Sub):
            ar = _match_2d_sub(sub.value, w_name, efc_v, arg_map, float32)
            if ar is None:
                return None
            aref_idx = ar
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
            o = _match_2d_sub(sub.targets[0], w_name, efc_v, arg_map, float32)
            if o is not None:
                out_idx = o
            i2 = _match_2d_sub(sub.value, w_name, efc_v, arg_map, int32)
            if i2 is not None:
                if rownnz_idx is None:
                    rownnz_idx = i2
                elif rowadr_idx is None and i2 != rownnz_idx:
                    rowadr_idx = i2
            if isinstance(sub.value, ast.Subscript) and isinstance(sub.value.value, ast.Name) and sub.value.value.id in arg_map:
                ai, at = arg_map[sub.value.value.id]
                if matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32:
                    if isinstance(sub.value.slice, ast.Tuple) and len(sub.value.slice.elts) == 2:
                        ci = _match_3d_zero_sub(sub.value.slice.elts[1], w_name, arg_map, int32)
                        if ci is not None:
                            dof_cdof_idx = ai
                            colind_idx = ci
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Add) and isinstance(sub.value, ast.BinOp) and isinstance(sub.value.op, ast.Mult):
            for side in (sub.value.left, sub.value.right):
                ji = _match_3d_zero_sub(side, w_name, arg_map, float32)
                if ji is not None:
                    j_idx = ji
                elif isinstance(side, ast.Subscript) and isinstance(side.value, ast.Name) and side.value.id in arg_map:
                    ai, at = arg_map[side.value.id]
                    if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                        vec_idx = ai
    if any(x is None for x in (rownnz_idx, rowadr_idx, colind_idx, j_idx, dof_cdof_idx, vec_idx, out_idx)):
        return None
    return {
        "role": "mul_jac_vec_sparse_compact",
        "nefc_idx": int(nefc_idx),
        "rownnz_idx": int(rownnz_idx),
        "rowadr_idx": int(rowadr_idx),
        "colind_idx": int(colind_idx),
        "j_idx": int(j_idx),
        "dof_cdof_idx": int(dof_cdof_idx),
        "njmax_idx": int(njmax_idx),
        "vec_idx": int(vec_idx),
        "skip_idx": int(skip_idx),
        "out_idx": int(out_idx),
        "aref_idx": int(aref_idx),
        "num_args": len(adj.args),
    }


def match_mul_m_sparse_compact(adj) -> dict[str, Any] | None:
    """Structurally match `_mul_m_sparse_compact`."""
    if adj.kernel_dim != 2 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 8:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Tuple)
        and len(body[0].targets[0].elts) == 2
        and all(isinstance(e, ast.Name) for e in body[0].targets[0].elts)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name, ci_name = (e.id for e in body[0].targets[0].elts)
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    skip_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if skip_idx is None:
        return None
    if not (isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name)):
        return None
    dof_var = body[2].targets[0].id
    cdof_dof_idx = _match_2d_sub(body[2].value, w_name, ci_name, arg_map, int32)
    if cdof_dof_idx is None:
        return None
    rowadr_idx = entry_idx = m_idx = dof_cdof_idx = vec_idx = res_idx = None
    for stmt in body[3:]:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            r = _match_2d_sub(stmt.targets[0], w_name, ci_name, arg_map, float32)
            if r is not None:
                res_idx = r
            if rowadr_idx is None:
                ra = _match_1d_sub(stmt.value, dof_var, arg_map, int32)
                if ra is not None:
                    rowadr_idx = ra
        elif isinstance(stmt, ast.For):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in arg_map:
                    ai, at = arg_map[sub.value.id]
                    if matches_array_class(at, array) and at.ndim == 1 and at.dtype == uint64:
                        entry_idx = ai
                    elif matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32 and ai != cdof_dof_idx:
                        dof_cdof_idx = ai
                elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Add) and isinstance(sub.value, ast.BinOp) and isinstance(sub.value.op, ast.Mult):
                    for side in (sub.value.left, sub.value.right):
                        if isinstance(side, ast.Subscript) and isinstance(side.value, ast.Name) and side.value.id in arg_map:
                            ai, at = arg_map[side.value.id]
                            if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                                if m_idx is None:
                                    m_idx = ai
                                elif vec_idx is None and ai != m_idx:
                                    vec_idx = ai
    if any(x is None for x in (rowadr_idx, entry_idx, m_idx, dof_cdof_idx, cdof_dof_idx, vec_idx, skip_idx, res_idx)):
        return None
    return {
        "role": "mul_m_sparse_compact",
        "rowadr_idx": int(rowadr_idx),
        "entry_idx": int(entry_idx),
        "m_idx": int(m_idx),
        "dof_cdof_idx": int(dof_cdof_idx),
        "cdof_dof_idx": int(cdof_dof_idx),
        "vec_idx": int(vec_idx),
        "skip_idx": int(skip_idx),
        "res_idx": int(res_idx),
        "num_args": len(adj.args),
    }


def match_h_seed_compact(adj) -> dict[str, Any] | None:
    """Structurally match `_update_gradient_init_h_sparse(compact=True)`."""
    if adj.kernel_dim != 3 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 8:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Tuple)
        and len(body[0].targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in body[0].targets[0].elts)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name, i_name, _lane_name = (e.id for e in body[0].targets[0].elts)
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    done_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if done_idx is None:
        return None
    cdof_dof_idx = None
    for stmt in body[2:]:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            c = _match_2d_sub(stmt.value, w_name, i_name, arg_map, int32)
            if c is not None:
                cdof_dof_idx = c
                break
    if cdof_dof_idx is None:
        return None
    nv_idx = m_elemid_idx = nf_idx = m_idx = d_idx = state_idx = fricadr_idx = h_idx = None
    for ai, arg in enumerate(adj.args):
        if arg.type == int32 and nv_idx is None:
            nv_idx = ai
    for sub in ast.walk(ast.Module(body=body[2:], type_ignores=[])):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Subscript):
            if isinstance(sub.targets[0].value, ast.Name) and sub.targets[0].value.id in arg_map:
                ai, at = arg_map[sub.targets[0].value.id]
                if matches_array_class(at, array) and at.ndim == 3 and at.dtype == float32:
                    h_idx = ai
        elif isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.Gt):
            nf = _match_1d_sub(sub.left, w_name, arg_map, int32)
            if nf is not None:
                nf_idx = nf
        elif isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.Eq):
            if isinstance(sub.left, ast.Subscript) and isinstance(sub.left.value, ast.Name) and sub.left.value.id in arg_map:
                ai, at = arg_map[sub.left.value.id]
                if matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32 and ai != cdof_dof_idx:
                    state_idx = ai
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Add):
            if isinstance(sub.value, ast.Subscript) and isinstance(sub.value.value, ast.Name) and sub.value.value.id in arg_map:
                ai, at = arg_map[sub.value.value.id]
                if matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32:
                    d_idx = ai
    for sub in ast.walk(ast.Module(body=body[2:], type_ignores=[])):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in arg_map:
            ai, at = arg_map[sub.value.id]
            if matches_array_class(at, array) and at.ndim == 2 and at.dtype == int32:
                if isinstance(sub.slice, ast.Tuple) and len(sub.slice.elts) == 2:
                    if not (isinstance(sub.slice.elts[0], ast.Name) and sub.slice.elts[0].id == w_name):
                        m_elemid_idx = ai
                    elif ai not in (cdof_dof_idx, state_idx):
                        fricadr_idx = ai
            elif matches_array_class(at, array) and at.ndim == 2 and at.dtype == float32 and ai != d_idx:
                m_idx = ai
    if any(x is None for x in (nv_idx, m_elemid_idx, nf_idx, m_idx, d_idx, state_idx, fricadr_idx, cdof_dof_idx, done_idx, h_idx)):
        return None
    return {
        "role": "h_seed_compact",
        "nv_idx": int(nv_idx),
        "m_elemid_idx": int(m_elemid_idx),
        "nf_idx": int(nf_idx),
        "m_idx": int(m_idx),
        "d_idx": int(d_idx),
        "state_idx": int(state_idx),
        "fricadr_idx": int(fricadr_idx),
        "cdof_dof_idx": int(cdof_dof_idx),
        "done_idx": int(done_idx),
        "h_idx": int(h_idx),
        "num_args": len(adj.args),
    }


def match_cholesky_blocked_compact(adj) -> dict[str, Any] | None:
    """Structurally match `_update_gradient_cholesky_blocked(..., compact=True)`."""
    if adj.kernel_dim != 1 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 6 or len(adj.args) != 8:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name = body[0].targets[0].id
    done_idx = ncdof_idx = grad_idx = h_idx = hfactor_idx = search_idx = sdot_idx = ndec_idx = None
    for stmt in body[1:]:
        if (
            isinstance(stmt, ast.If)
            and not stmt.orelse
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.Return)
            and done_idx is None
        ):
            done_idx = _match_1d_sub(stmt.test, w_name, arg_map, wp_bool)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                nc = _match_1d_sub(stmt.value, w_name, arg_map, int32)
                if nc is not None and ncdof_idx is None:
                    ncdof_idx = nc
                elif isinstance(stmt.value, ast.Call) and len(stmt.value.args) == 5:
                    ca = stmt.value.args
                    def _m3(e):
                        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in arg_map:
                            ai, at = arg_map[e.value.id]
                            if matches_array_class(at, array) and at.ndim == 3 and at.dtype == float32:
                                return ai
                        return None
                    h_idx = _m3(ca[0])
                    grad_idx = _m3(ca[1])
                    hfactor_idx = _m3(ca[3])
                    search_idx = _m3(ca[4])
            else:
                out1 = _match_1d_sub(stmt.targets[0], w_name, arg_map, float32)
                if out1 is not None and isinstance(stmt.value, ast.Subscript):
                    if _is_int_const(stmt.value.slice, 0):
                        sdot_idx = out1
                    elif _is_int_const(stmt.value.slice, 1):
                        ndec_idx = out1
    if any(x is None for x in (done_idx, grad_idx, h_idx, hfactor_idx, search_idx, sdot_idx, ndec_idx)):
        return None
    return {
        "role": "cholesky_blocked_compact",
        "ncdof_idx": int(ncdof_idx) if ncdof_idx is not None else -1,
        "done_idx": int(done_idx),
        "grad_idx": int(grad_idx),
        "h_idx": int(h_idx),
        "hfactor_idx": int(hfactor_idx),
        "search_idx": int(search_idx),
        "sdot_idx": int(sdot_idx),
        "ndec_idx": int(ndec_idx),
        "num_args": len(adj.args),
    }


def match_cholesky_blocked_skip_unchanged(adj) -> dict[str, Any] | None:
    """Structurally match `_update_gradient_cholesky_blocked_skip_unchanged`."""
    if adj.kernel_dim != 1 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 5 or len(adj.args) != 10:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name = body[0].targets[0].id

    def _m3(e):
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in arg_map:
            ai, at = arg_map[e.value.id]
            if matches_array_class(at, array) and at.ndim == 3 and at.dtype == float32:
                return ai
        return None

    done_idx = scnt_idx = qcnt_idx = grad_idx = h_idx = hfactor_idx = search_idx = sdot_idx = ndec_idx = None
    skip_noflip = 0
    compact = 0
    for stmt in body[1:]:
        if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return):
            d = _match_1d_sub(stmt.test, w_name, arg_map, wp_bool)
            if d is not None and done_idx is None:
                done_idx = d
            elif (
                isinstance(stmt.test, ast.Compare)
                and len(stmt.test.ops) == 1
                and isinstance(stmt.test.ops[0], ast.Eq)
                and _is_int_const(stmt.test.comparators[0], 0)
            ):
                sc = _match_1d_sub(stmt.test.left, w_name, arg_map, int32)
                if sc is not None and scnt_idx is None:
                    scnt_idx = sc
                    skip_noflip = 1
        elif (
            isinstance(stmt, ast.If)
            and len(stmt.body) == 1
            and len(stmt.orelse) == 1
            and isinstance(stmt.test, ast.Compare)
            and len(stmt.test.ops) == 1
            and isinstance(stmt.test.ops[0], ast.Gt)
            and _is_int_const(stmt.test.comparators[0], 0)
        ):
            qc = _match_1d_sub(stmt.test.left, w_name, arg_map, int32)
            b0 = stmt.body[0]
            e0 = stmt.orelse[0]
            if (
                qc is not None
                and isinstance(b0, ast.Assign)
                and len(b0.targets) == 1
                and isinstance(b0.value, ast.Call)
                and len(b0.value.args) == 5
                and isinstance(e0, ast.Assign)
                and len(e0.targets) == 1
                and isinstance(e0.value, ast.Call)
                and len(e0.value.args) == 4
            ):
                ba = b0.value.args
                ea = e0.value.args
                hi = _m3(ba[0])
                gi = _m3(ba[1])
                hfi = _m3(ba[3])
                si = _m3(ba[4])
                if (
                    hi is not None
                    and gi is not None
                    and hfi is not None
                    and si is not None
                    and _m3(ea[0]) == hfi
                    and _m3(ea[1]) == gi
                    and _m3(ea[3]) == si
                ):
                    qcnt_idx = qc
                    h_idx, grad_idx, hfactor_idx, search_idx = hi, gi, hfi, si
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                nc = _match_1d_sub(stmt.value, w_name, arg_map, int32)
                if nc is not None:
                    compact = 1
            else:
                out1 = _match_1d_sub(stmt.targets[0], w_name, arg_map, float32)
                if out1 is not None and isinstance(stmt.value, ast.Subscript):
                    if _is_int_const(stmt.value.slice, 0):
                        sdot_idx = out1
                    elif _is_int_const(stmt.value.slice, 1):
                        ndec_idx = out1

    if any(x is None for x in (done_idx, qcnt_idx, grad_idx, h_idx, hfactor_idx, search_idx, sdot_idx, ndec_idx)):
        return None
    if skip_noflip and scnt_idx is None:
        return None
    return {
        "role": "cholesky_blocked_skip",
        "done_idx": int(done_idx),
        "grad_idx": int(grad_idx),
        "h_idx": int(h_idx),
        "qcnt_idx": int(qcnt_idx),
        "scnt_idx": int(scnt_idx) if scnt_idx is not None else -1,
        "hfactor_idx": int(hfactor_idx),
        "search_idx": int(search_idx),
        "sdot_idx": int(sdot_idx),
        "ndec_idx": int(ndec_idx),
        "skip_noflip": int(skip_noflip),
        "compact": int(compact),
        "num_args": len(adj.args),
    }


def match_cholesky_sparse_tiles(adj) -> dict[str, Any] | None:
    """Structurally match `_update_gradient_cholesky_blocked_sparse_tiles[_skip_unchanged]`."""
    if adj.kernel_dim != 1 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    if len(adj.args) not in (11, 13):
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 4:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name = body[0].targets[0].id

    def _m_arr(e, ndim: int, dt=None):
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in arg_map:
            ai, at = arg_map[e.value.id]
            if matches_array_class(at, array) and at.ndim == ndim and (dt is None or at.dtype == dt):
                return ai
        return None

    done_idx = scnt_idx = qcnt_idx = None
    h_idx = grad_idx = rhs_work_idx = row_mask_idx = col_mask_idx = tile_diag_idx = hfactor_idx = search_idx = None
    sdot_idx = ndec_idx = None
    is_skip = 1 if len(adj.args) == 13 else 0
    skip_noflip = 0

    for stmt in body[1:]:
        if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return):
            d = _match_1d_sub(stmt.test, w_name, arg_map, wp_bool)
            if d is not None and done_idx is None:
                done_idx = d
            elif (
                is_skip
                and isinstance(stmt.test, ast.Compare)
                and len(stmt.test.ops) == 1
                and isinstance(stmt.test.ops[0], ast.Eq)
                and _is_int_const(stmt.test.comparators[0], 0)
            ):
                sc = _match_1d_sub(stmt.test.left, w_name, arg_map, int32)
                if sc is not None and scnt_idx is None:
                    scnt_idx = sc
                    skip_noflip = 1
        elif (
            is_skip
            and isinstance(stmt, ast.If)
            and len(stmt.body) == 1
            and len(stmt.orelse) == 1
            and isinstance(stmt.test, ast.Compare)
            and len(stmt.test.ops) == 1
            and isinstance(stmt.test.ops[0], ast.Gt)
            and _is_int_const(stmt.test.comparators[0], 0)
        ):
            qc = _match_1d_sub(stmt.test.left, w_name, arg_map, int32)
            b0 = stmt.body[0]
            e0 = stmt.orelse[0]
            if (
                qc is not None
                and isinstance(b0, ast.Assign)
                and len(b0.targets) == 1
                and isinstance(b0.value, ast.Call)
                and len(b0.value.args) == 9
                and isinstance(e0, ast.Assign)
                and len(e0.targets) == 1
                and isinstance(e0.value, ast.Call)
                and len(e0.value.args) == 8
            ):
                ba = b0.value.args
                ea = e0.value.args
                hi = _m_arr(ba[0], 3, float32)
                gi = _m_arr(ba[1], 3, float32)
                rwi = _m_arr(ba[2], 3, float32)
                rmi = _m_arr(ba[3], 3)
                cmi = _m_arr(ba[4], 3)
                tdi = _m_arr(ba[5], 2, int32)
                hfi = _m_arr(ba[7], 3, float32)
                si = _m_arr(ba[8], 3, float32)
                if (
                    all(x is not None for x in (hi, gi, rwi, rmi, cmi, tdi, hfi, si))
                    and _m_arr(ea[0], 3, float32) == hfi
                    and _m_arr(ea[1], 3, float32) == gi
                    and _m_arr(ea[2], 3, float32) == rwi
                    and _m_arr(ea[3], 3) == rmi
                    and _m_arr(ea[4], 3) == cmi
                    and _m_arr(ea[5], 2, int32) == tdi
                    and _m_arr(ea[7], 3, float32) == si
                ):
                    qcnt_idx = qc
                    h_idx, grad_idx, rhs_work_idx = hi, gi, rwi
                    row_mask_idx, col_mask_idx, tile_diag_idx = rmi, cmi, tdi
                    hfactor_idx, search_idx = hfi, si
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if (
                not is_skip
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)
                and len(stmt.value.args) == 9
            ):
                ba = stmt.value.args
                h_idx = _m_arr(ba[0], 3, float32)
                grad_idx = _m_arr(ba[1], 3, float32)
                rhs_work_idx = _m_arr(ba[2], 3, float32)
                row_mask_idx = _m_arr(ba[3], 3)
                col_mask_idx = _m_arr(ba[4], 3)
                tile_diag_idx = _m_arr(ba[5], 2, int32)
                hfactor_idx = _m_arr(ba[7], 3, float32)
                search_idx = _m_arr(ba[8], 3, float32)
            else:
                out1 = _match_1d_sub(stmt.targets[0], w_name, arg_map, float32)
                if out1 is not None and isinstance(stmt.value, ast.Subscript):
                    if _is_int_const(stmt.value.slice, 0):
                        sdot_idx = out1
                    elif _is_int_const(stmt.value.slice, 1):
                        ndec_idx = out1

    req = (done_idx, h_idx, grad_idx, rhs_work_idx, row_mask_idx, col_mask_idx, tile_diag_idx, hfactor_idx, search_idx, sdot_idx, ndec_idx)
    if any(x is None for x in req):
        return None
    if is_skip and qcnt_idx is None:
        return None
    if skip_noflip and scnt_idx is None:
        return None
    return {
        "role": "cholesky_sparse_tiles",
        "done_idx": int(done_idx),
        "grad_idx": int(grad_idx),
        "rhs_work_idx": int(rhs_work_idx),
        "h_idx": int(h_idx),
        "row_mask_idx": int(row_mask_idx),
        "col_mask_idx": int(col_mask_idx),
        "tile_diag_idx": int(tile_diag_idx),
        "hfactor_idx": int(hfactor_idx),
        "search_idx": int(search_idx),
        "sdot_idx": int(sdot_idx),
        "ndec_idx": int(ndec_idx),
        "is_skip": int(is_skip),
        "qcnt_idx": int(qcnt_idx) if qcnt_idx is not None else -1,
        "scnt_idx": int(scnt_idx) if scnt_idx is not None else -1,
        "skip_noflip": int(skip_noflip),
        "num_args": len(adj.args),
    }


# ---------------------------------------------------------------------------
# 5. Elliptic Persistent Wave32-per-World HIP Kernel Codegen & Compiler
# ---------------------------------------------------------------------------


class PersistentEllipticSolveArgs(ctypes.Structure):
    _fields_ = [
        # Device pointers (8-byte aligned)
        ("M_mulm_rowadr", ctypes.c_uint64),
        ("M_mulm_entry", ctypes.c_uint64),
        ("M_in", ctypes.c_uint64),
        ("M_colind", ctypes.c_uint64),         # dense H init
        ("M_hinit_i", ctypes.c_uint64),        # dense H init
        ("M_elemid", ctypes.c_uint64),         # sparse H init
        ("dof_frictionadr", ctypes.c_uint64),  # sparse H init
        ("opt_tol", ctypes.c_uint64),
        ("opt_ls_tol", ctypes.c_uint64),
        ("opt_impratio_invsqrt", ctypes.c_uint64),
        ("ne_in", ctypes.c_uint64),
        ("nf_in", ctypes.c_uint64),
        ("nefc_in", ctypes.c_uint64),
        ("qfrc_smooth", ctypes.c_uint64),
        ("contact_friction", ctypes.c_uint64),
        ("contact_dim", ctypes.c_uint64),
        ("contact_efc_addr", ctypes.c_uint64),
        ("efc_type", ctypes.c_uint64),
        ("efc_id", ctypes.c_uint64),
        ("efc_jtdaj_adr", ctypes.c_uint64),
        ("efc_jtdaj_nrow", ctypes.c_uint64),
        ("efc_jtdaj_nblock", ctypes.c_uint64),
        ("efc_J_rownnz", ctypes.c_uint64),
        ("efc_J_rowadr", ctypes.c_uint64),
        ("efc_J_colind", ctypes.c_uint64),
        ("efc_J", ctypes.c_uint64),
        ("efc_D", ctypes.c_uint64),
        ("efc_frictionloss", ctypes.c_uint64),
        ("nacon_in", ctypes.c_uint64),
        ("inertia_scale", ctypes.c_uint64),
        ("search_unchanged", ctypes.c_uint64),
        ("Jaref", ctypes.c_uint64),
        ("search", ctypes.c_uint64),
        ("search_dot", ctypes.c_uint64),
        ("mv", ctypes.c_uint64),
        ("jv", ctypes.c_uint64),
        ("quad", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
        ("qacc", ctypes.c_uint64),
        ("Ma", ctypes.c_uint64),
        ("overflow", ctypes.c_uint64),
        ("improvement", ctypes.c_uint64),
        ("alpha", ctypes.c_uint64),
        ("qfrc_constraint", ctypes.c_uint64),
        ("efc_force", ctypes.c_uint64),
        ("efc_state", ctypes.c_uint64),
        ("grad", ctypes.c_uint64),
        ("grad_dot", ctypes.c_uint64),
        ("newton_decrement", ctypes.c_uint64),
        ("grad_scale", ctypes.c_uint64),
        ("H", ctypes.c_uint64),
        ("solver_niter", ctypes.c_uint64),
        ("nsolving", ctypes.c_uint64),
        ("efc_aref", ctypes.c_uint64),
        ("dof_cdof", ctypes.c_uint64),
        ("cdof_dof", ctypes.c_uint64),
        ("ncdof_in", ctypes.c_uint64),
        # int32 scalars & strides
        ("nworld", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("njmax", ctypes.c_int32),
        ("nC", ctypes.c_int32),
        ("opt_iterations", ctypes.c_int32),
        ("opt_tol_len", ctypes.c_int32),
        ("opt_ls_tol_len", ctypes.c_int32),
        ("opt_impratio_len", ctypes.c_int32),
        ("contact_dim_len", ctypes.c_int32),
        ("overflow_ls_bit", ctypes.c_int32),
        ("overflow_iter_bit", ctypes.c_int32),
        ("h_shape1", ctypes.c_int32),
        ("h_shape2", ctypes.c_int32),
        ("s0_M", ctypes.c_int32),
        ("s0_M_elemid", ctypes.c_int32),
        ("s0_dof_frictionadr", ctypes.c_int32),
        ("s0_qfrc_smooth", ctypes.c_int32),
        ("s0_contact_efc_addr", ctypes.c_int32),
        ("s0_efc_type", ctypes.c_int32),
        ("s0_efc_id", ctypes.c_int32),
        ("s0_jtdaj_adr", ctypes.c_int32),
        ("s0_jtdaj_nrow", ctypes.c_int32),
        ("s0_rownnz", ctypes.c_int32),
        ("s0_rowadr", ctypes.c_int32),
        ("s0_colind", ctypes.c_int32),
        ("s0_J", ctypes.c_int32),
        ("s1_J", ctypes.c_int32),
        ("s0_D", ctypes.c_int32),
        ("s0_floss", ctypes.c_int32),
        ("s0_Jaref", ctypes.c_int32),
        ("s0_search", ctypes.c_int32),
        ("s0_mv", ctypes.c_int32),
        ("s0_jv", ctypes.c_int32),
        ("s0_quad", ctypes.c_int32),
        ("s0_qacc", ctypes.c_int32),
        ("s0_Ma", ctypes.c_int32),
        ("s0_qfrc_constraint", ctypes.c_int32),
        ("s0_efc_force", ctypes.c_int32),
        ("s0_efc_state", ctypes.c_int32),
        ("s0_grad", ctypes.c_int32),
        ("s0_H", ctypes.c_int32),
        ("s1_H", ctypes.c_int32),
        ("s0_aref", ctypes.c_int32),
        ("s0_dof_cdof", ctypes.c_int32),
        ("s0_cdof_dof", ctypes.c_int32),
    ]


_ELLIPTIC_KERNEL_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}


def elliptic_rc_cap(njmax: int) -> int:
    if njmax <= 64:
        return 64
    if njmax <= 160:
        return ((njmax + 31) // 32) * 32
    return 128


def elliptic_worlds_per_wg(tile_size: int, is_compact: bool, rc_cap: int) -> int:
    return 1


def _emit_persistent_elliptic_solver_cu(
    tile_size: int,
    nv_const: int,
    ls_iterations: int,
    upper: bool,
    is_sparse: bool,
    ct_elliptic: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    st_cone: int,
    max_condim: int = 6,
    rc_cap: int = 128,
    always_rc: bool = False,
    fuse_init: bool = False,
    is_compact: bool = False,
) -> tuple[str, str]:
    upper_s = "true" if upper else "false"
    sparse_s = "true" if is_sparse else "false"
    always_rc_s = "true" if always_rc else "false"
    fuse_init_s = "true" if fuse_init else "false"
    compact_s = "true" if is_compact else "false"
    worlds_per_wg = elliptic_worlds_per_wg(tile_size, is_compact, rc_cap)
    block_dim = worlds_per_wg * 32
    tri_entries = (nv_const * (nv_const + 1)) >> 1
    # When not always_rc and compact, drop lds_D (read-only per world, L1-cached) and pick
    # the largest multiple-of-32 rc_cap that unlocks 7 WGs/CU (<= 9362 B) whenever >= 160 rows
    # fit; otherwise keep 6 WGs/CU (<= 10922 B) with rc_cap up to 288.
    cache_d_in_lds = True
    if is_compact and not always_rc:
        max_rc_7wg = ((9362 - tri_entries * 4 - 256 - 4) // 4) & ~31
        if max_rc_7wg >= 160:
            cache_d_in_lds = False
            rc_cap = min(288, max_rc_7wg)
        else:
            max_rc_6wg = ((10922 - tri_entries * 4 - 256) // 8) & ~31
            if max_rc_6wg >= 128:
                rc_cap = min(288, max(rc_cap, max_rc_6wg))
            elif rc_cap > 96:
                lds_cur = tri_entries * 4 + rc_cap * 8 + 256
                lds_96 = tri_entries * 4 + 96 * 8 + 256
                if (65536 // lds_96) > (65536 // lds_cur):
                    rc_cap = 96
    # Compact elliptic contact cache unions with lds_H_tri (11 floats per contact: +precomputed T0).
    max_lds_contacts = max(32, tri_entries // 11)
    stage_floats = max(tri_entries, max_lds_contacts * 11)
    union_jv = stage_floats >= rc_cap + 32 * 11
    union_buf = is_sparse and (stage_floats >= rc_cap + nv_const)
    lds_bytes_est = worlds_per_wg * (
        (1 if union_buf else nv_const)
        + (rc_cap if cache_d_in_lds else 1)
        + rc_cap
        + (1 if union_jv else rc_cap)
        + stage_floats
    ) * 4 + worlds_per_wg * (256 if is_compact else 1)
    max_wgs_cu = max(1, 65536 // max(1, lds_bytes_est))
    max_waves_simd = max(1, (max_wgs_cu * worlds_per_wg + 1) // 2)
    min_blocks = 20 if nv_const <= 24 else (16 if nv_const <= 48 else 4)
    if max_waves_simd <= 4:
        launch_attr = f"__attribute__((amdgpu_flat_work_group_size({block_dim}, {block_dim}), amdgpu_waves_per_eu(1, {max_waves_simd})))"
    else:
        launch_attr = f"__launch_bounds__({block_dim}, {min_blocks})"
    fi_suf = "_fi1" if fuse_init else ""
    cm_suf = "_cm1" if is_compact else ""
    kernel_name = (
        f"wp_hip_persistent_elliptic_wave32_t{tile_size}_nv{nv_const}_ls{ls_iterations}"
        f"_u{int(upper)}_sp{int(is_sparse)}_cd{max_condim}_rc{rc_cap}_ar{int(always_rc)}"
        f"_w{worlds_per_wg}{fi_suf}{cm_suf}"
    )
    chol_config = "#define WP_HIP_FUSE_CHOL_ROWS\n" if nv_const <= 48 else ""
    src = f"""{chol_config}#define WP_NO_BFLOAT16
#define WP_TILE_BLOCK_DIM 32
#define WP_NO_CRT
#include "builtin.h"

struct PersistentEllipticSolveArgs {{
    const wp::int32* M_mulm_rowadr;
    const wp::uint64* M_mulm_entry;
    const float* M_in;
    const wp::int32* M_colind;
    const wp::int32* M_hinit_i;
    const wp::int32* M_elemid;
    const wp::int32* dof_frictionadr;
    const float* opt_tol;
    const float* opt_ls_tol;
    const float* opt_impratio_invsqrt;
    const wp::int32* ne_in;
    const wp::int32* nf_in;
    const wp::int32* nefc_in;
    const float* qfrc_smooth;
    const float* contact_friction;
    const wp::int32* contact_dim;
    const wp::int32* contact_efc_addr;
    const wp::int32* efc_type;
    const wp::int32* efc_id;
    const wp::int32* efc_jtdaj_adr;
    const wp::int32* efc_jtdaj_nrow;
    const wp::int32* efc_jtdaj_nblock;
    const wp::int32* efc_J_rownnz;
    const wp::int32* efc_J_rowadr;
    const wp::int32* efc_J_colind;
    const float* efc_J;
    const float* efc_D;
    const float* efc_frictionloss;
    const wp::int32* nacon_in;
    const float* inertia_scale;
    unsigned char* search_unchanged;
    float* Jaref;
    float* search;
    float* search_dot;
    float* mv;
    float* jv;
    float* quad;
    unsigned char* done;
    float* qacc;
    float* Ma;
    wp::int32* overflow;
    float* improvement;
    float* alpha;
    float* qfrc_constraint;
    float* efc_force;
    wp::int32* efc_state;
    float* grad;
    float* grad_dot;
    float* newton_decrement;
    float* grad_scale;
    float* H;
    wp::int32* solver_niter;
    wp::int32* nsolving;
    const float* efc_aref;
    const wp::int32* dof_cdof;
    const wp::int32* cdof_dof;
    const wp::int32* ncdof_in;

    wp::int32 nworld;
    wp::int32 nv;
    wp::int32 njmax;
    wp::int32 nC;
    wp::int32 opt_iterations;
    wp::int32 opt_tol_len;
    wp::int32 opt_ls_tol_len;
    wp::int32 opt_impratio_len;
    wp::int32 contact_dim_len;
    wp::int32 overflow_ls_bit;
    wp::int32 overflow_iter_bit;
    wp::int32 h_shape1;
    wp::int32 h_shape2;
    wp::int32 s0_M;
    wp::int32 s0_M_elemid;
    wp::int32 s0_dof_frictionadr;
    wp::int32 s0_qfrc_smooth;
    wp::int32 s0_contact_efc_addr;
    wp::int32 s0_efc_type;
    wp::int32 s0_efc_id;
    wp::int32 s0_jtdaj_adr;
    wp::int32 s0_jtdaj_nrow;
    wp::int32 s0_rownnz;
    wp::int32 s0_rowadr;
    wp::int32 s0_colind;
    wp::int32 s0_J;
    wp::int32 s1_J;
    wp::int32 s0_D;
    wp::int32 s0_floss;
    wp::int32 s0_Jaref;
    wp::int32 s0_search;
    wp::int32 s0_mv;
    wp::int32 s0_jv;
    wp::int32 s0_quad;
    wp::int32 s0_qacc;
    wp::int32 s0_Ma;
    wp::int32 s0_qfrc_constraint;
    wp::int32 s0_efc_force;
    wp::int32 s0_efc_state;
    wp::int32 s0_grad;
    wp::int32 s0_H;
    wp::int32 s1_H;
    wp::int32 s0_aref;
    wp::int32 s0_dof_cdof;
    wp::int32 s0_cdof_dof;
}};

namespace {{

constexpr int kTileSize = {tile_size};
constexpr int kNv = {nv_const};
constexpr int kLsIters = {ls_iterations};
constexpr bool kUpper = {upper_s};
constexpr bool kIsSparse = {sparse_s};
constexpr bool kFuseInit = {fuse_init_s};
constexpr bool kIsCompact = {compact_s};
constexpr int kWorldsPerWg = {worlds_per_wg};
constexpr int kMaxCondim = {max_condim};
constexpr int kRcCap = {rc_cap};
constexpr int kRcSlots = {(rc_cap + 31) // 32};
constexpr bool kAlwaysRc = {always_rc_s};
constexpr bool kCacheDInLds = {"true" if cache_d_in_lds else "false"};
constexpr int kLdsDLen = kCacheDInLds ? kRcCap : 1;
constexpr int kTriEntries = {tri_entries};
constexpr int kTriNv = (kNv * (kNv + 1)) >> 1;
constexpr int kMaxLdsContacts = {max_lds_contacts};
constexpr int kStageFloats = {stage_floats};
constexpr bool kUnionJv = (kStageFloats >= kRcCap + 32 * 11);
constexpr bool kUnionBuf = kIsSparse && (kStageFloats >= kRcCap + kNv);
constexpr int kStageEcCap = kUnionJv ? ((kStageFloats - kRcCap) / 11) : kMaxLdsContacts;
constexpr int kJvOff = kUnionJv ? (kStageFloats - kRcCap) : 0;
constexpr int kJvArrLen = kUnionJv ? 1 : kRcCap;
constexpr int kBufArrLen = kUnionBuf ? 1 : kNv;
constexpr int kCtElliptic = {ct_elliptic};
constexpr int kStSat = {st_sat};
constexpr int kStQuad = {st_quad};
constexpr int kStLneg = {st_lneg};
constexpr int kStLpos = {st_lpos};
constexpr int kStCone = {st_cone};
constexpr float kMjMinval = 1.0e-15f;
constexpr float kMjMaxval = 1.0e10f;
constexpr float kAlphaNoiseEps = 8.0f * 1.1920929e-07f;

__device__ __forceinline__ float ps_safe_div(float x, float y) {{
    return x / ((y != 0.0f) ? y : kMjMinval);
}}

__device__ __forceinline__ float ps_wave_sum_f32(float v) {{
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
    const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    return lo + hi;
}}

__device__ __forceinline__ int ps_tri_col(int entry) {{
    if (entry < 528) return wp::hip_inc_tri_c(entry);
    int c = static_cast<int>((sqrtf(static_cast<float>(8 * entry + 1)) - 1.0f) * 0.5f);
    if (((c + 1) * (c + 2)) >> 1 <= entry) ++c;
    if ((c * (c + 1)) >> 1 > entry) --c;
    return c;
}}

__device__ __forceinline__ void ps_wave_barrier() {{
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}}

__device__ __forceinline__ float ps_readlane_f32(float v, int src) {{
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src));
}}

struct Vec3f {{
    float x, y, z;
    __device__ __forceinline__ Vec3f() : x(0.0f), y(0.0f), z(0.0f) {{}}
    __device__ __forceinline__ Vec3f(float a, float b, float c) : x(a), y(b), z(c) {{}}
    __device__ __forceinline__ Vec3f operator+(const Vec3f& o) const {{ return Vec3f(x + o.x, y + o.y, z + o.z); }}
    __device__ __forceinline__ Vec3f& operator+=(const Vec3f& o) {{ x += o.x; y += o.y; z += o.z; return *this; }}
}};

__device__ __forceinline__ bool ps_in_bracket(const Vec3f& x, const Vec3f& y) {{
    return (x.y < y.y && y.y < 0.0f) || (x.y > y.y && y.y > 0.0f);
}}

__device__ __forceinline__ Vec3f ps_eval_pt(float q1, float q2, float alpha) {{
    float aq2 = alpha * q2;
    return Vec3f(alpha * aq2 + alpha * q1, 2.0f * aq2 + q1, 2.0f * q2);
}}

__device__ __forceinline__ Vec3f ps_eval_direct_shifted(float jaref, float jv, float d, float alpha, float offset) {{
    float jvD = jv * d;
    float h = jv * jvD;
    float ah = alpha * h;
    return Vec3f(alpha * (jvD * jaref + 0.5f * ah) + offset, jvD * jaref + ah, h);
}}

__device__ __forceinline__ float ps_floss_cost_diff(float start, float dx, float f, float rf, float d) {{
    float x = start + dx;
    if (-rf < start && start < rf && -rf < x && x < rf) return 0.5f * d * dx * (x + start);
    if (start <= -rf && x <= -rf) return -f * dx;
    if (start >= rf && x >= rf) return f * dx;
    if (-rf < start && start < rf) {{
        float gap = (x >= rf) ? (rf - start) : (rf + start);
        return ((x >= rf) ? (f * dx) : (-f * dx)) - 0.5f * d * gap * gap;
    }}
    if (-rf < x && x < rf) {{
        float abs_x = fabsf(x);
        if (x * start >= 0.0f) {{
            float gap = rf - abs_x;
            return ((start >= rf) ? (f * dx) : (-f * dx)) + 0.5f * d * gap * gap;
        }}
        return -(f * (fabsf(start) - rf) + 0.5f * d * (rf - abs_x) * (rf + abs_x));
    }}
    return ((x >= rf) ? f : -f) * (x + start);
}}

__device__ __forceinline__ Vec3f ps_floss_shifted_one(
    float start, float dx, float f, float rf, float d, float jvD, float h, float f_jv)
{{
    float x = start + dx;
    float cost = ps_floss_cost_diff(start, dx, f, rf, d);
    if (-rf < x && x < rf) return Vec3f(cost, jvD * x, h);
    if (x <= -rf) return Vec3f(cost, -f_jv, 0.0f);
    return Vec3f(cost, f_jv, 0.0f);
}}

__device__ __forceinline__ void ps_eval_elliptic_ref_t0(
    float mu, const Vec3f& q, const Vec3f& q1, const Vec3f& q2, float T0_pre,
    float& cost0, float& T0, float& r0, int& state0)
{{
    const float u0 = q1.x;
    const float dm = q2.z;
    if (T0_pre <= 0.0f) {{
        if (u0 < 0.0f) {{ cost0 = q.x; T0 = 0.0f; r0 = 0.0f; state0 = kStQuad; return; }}
        cost0 = 0.0f; T0 = 0.0f; r0 = 0.0f; state0 = kStSat; return;
    }}
    T0 = T0_pre;
    if (u0 >= mu * T0) {{ cost0 = 0.0f; r0 = 0.0f; state0 = kStSat; return; }}
    if (mu * u0 + T0 <= 0.0f) {{ cost0 = q.x; r0 = 0.0f; state0 = kStQuad; return; }}
    r0 = u0 - mu * T0;
    cost0 = 0.5f * dm * r0 * r0;
    state0 = kStCone;
}}

__device__ __forceinline__ Vec3f ps_eval_elliptic_alpha0_t0(
    float mu, const Vec3f& q, const Vec3f& q1, const Vec3f& q2, float T0_pre)
{{
    float cost0, T0, r0;
    int state0;
    ps_eval_elliptic_ref_t0(mu, q, q1, q2, T0_pre, cost0, T0, r0, state0);
    if (state0 == kStQuad) return Vec3f(q.x, q.y, 2.0f * q.z);
    if (state0 == kStCone) {{
        const float u_perp_sq = q1.z;
        const float u_par = q2.x;
        const float v_norm = q2.y;
        const float dm = q2.z;
        const float T0_inv = 1.0f / T0;
        const float T1 = u_par * v_norm * T0_inv;
        const float T2 = (u_perp_sq * (T0_inv * T0_inv)) * (v_norm * v_norm * T0_inv);
        const float r1 = q1.y - mu * T1;
        return Vec3f(cost0, dm * r0 * r1, dm * (r1 * r1 - mu * r0 * T2));
    }}
    return Vec3f(0.0f, 0.0f, 0.0f);
}}

__device__ __forceinline__ void ps_eval_elliptic_ref(
    float mu, const Vec3f& q, const Vec3f& q1, const Vec3f& q2,
    float& cost0, float& T0, float& r0, int& state0)
{{
    const float u0 = q1.x;
    const float u_perp_sq = q1.z;
    const float u_par = q2.x;
    const float dm = q2.z;
    const float uu = u_par * u_par + u_perp_sq;
    if (uu <= 0.0f) {{
        if (u0 < 0.0f) {{ cost0 = q.x; T0 = 0.0f; r0 = 0.0f; state0 = kStQuad; return; }}
        cost0 = 0.0f; T0 = 0.0f; r0 = 0.0f; state0 = kStSat; return;
    }}
    T0 = sqrtf(uu);
    if (u0 >= mu * T0) {{ cost0 = 0.0f; r0 = 0.0f; state0 = kStSat; return; }}
    if (mu * u0 + T0 <= 0.0f) {{ cost0 = q.x; r0 = 0.0f; state0 = kStQuad; return; }}
    r0 = u0 - mu * T0;
    cost0 = 0.5f * dm * r0 * r0;
    state0 = kStCone;
}}

__device__ __forceinline__ Vec3f ps_eval_elliptic_alpha0(
    float mu, const Vec3f& q, const Vec3f& q1, const Vec3f& q2)
{{
    float cost0, T0, r0;
    int state0;
    ps_eval_elliptic_ref(mu, q, q1, q2, cost0, T0, r0, state0);
    if (state0 == kStQuad) return Vec3f(q.x, q.y, 2.0f * q.z);
    if (state0 == kStCone) {{
        const float u_perp_sq = q1.z;
        const float u_par = q2.x;
        const float v_norm = q2.y;
        const float dm = q2.z;
        const float T0_inv = 1.0f / T0;
        const float T1 = u_par * v_norm * T0_inv;
        const float T2 = (u_perp_sq * (T0_inv * T0_inv)) * (v_norm * v_norm * T0_inv);
        const float r1 = q1.y - mu * T1;
        return Vec3f(cost0, dm * r0 * r1, dm * (r1 * r1 - mu * r0 * T2));
    }}
    return Vec3f(0.0f, 0.0f, 0.0f);
}}

__device__ __forceinline__ Vec3f ps_eval_elliptic_quad_shifted(
    float mu, const Vec3f& q, float alpha, float N, float Tsqr, float u0, float T0, float dm, int state0)
{{
    const float aq2 = alpha * q.z;
    float cost = alpha * (aq2 + q.y);
    if (state0 == kStCone) {{
        const float b = mu * u0 + T0;
        cost += 0.5f * dm * b * b;
    }} else if (state0 == kStSat) {{
        cost = 0.5f * dm * (1.0f + mu * mu) * (N * N + fmaxf(Tsqr, 0.0f));
    }}
    return Vec3f(cost, 2.0f * aq2 + q.y, 2.0f * q.z);
}}

__device__ __forceinline__ Vec3f ps_eval_elliptic_shifted(
    float mu, const Vec3f& q, const Vec3f& q1, const Vec3f& q2,
    float alpha, float cost0, float T0, float r0, int state0)
{{
    const float u0 = q1.x;
    const float v0 = q1.y;
    const float u_perp_sq = q1.z;
    const float u_par = q2.x;
    const float v_norm = q2.y;
    const float dm = q2.z;

    const float N = u0 + alpha * v0;
    const float w_par = u_par + alpha * v_norm;
    const float Tsqr = w_par * w_par + u_perp_sq;

    if (Tsqr <= 0.0f) {{
        if (N < 0.0f) return ps_eval_elliptic_quad_shifted(mu, q, alpha, N, Tsqr, u0, T0, dm, state0);
        return Vec3f(-cost0, 0.0f, 0.0f);
    }}
    const float T_inv = rsqrtf(Tsqr);
    const float T = Tsqr * T_inv;
    if (N >= mu * T) return Vec3f(-cost0, 0.0f, 0.0f);
    if (mu * N + T <= 0.0f) return ps_eval_elliptic_quad_shifted(mu, q, alpha, N, Tsqr, u0, T0, dm, state0);

    const float T1 = w_par * v_norm * T_inv;
    const float T2 = (u_perp_sq * (T_inv * T_inv)) * (v_norm * v_norm * T_inv);
    const float r = N - mu * T;
    const float r1 = v0 - mu * T1;

    float cost;
    if (state0 == kStCone) {{
        const float Tsqr_delta = alpha * v_norm * (u_par + w_par);
        const float T_delta = Tsqr_delta / (T + T0);
        const float r_delta = alpha * v0 - mu * T_delta;
        cost = 0.5f * dm * r_delta * (2.0f * r0 + r_delta);
    }} else if (state0 == kStQuad) {{
        const float aq2 = alpha * q.z;
        const float b = mu * N + T;
        cost = alpha * (aq2 + q.y) - 0.5f * dm * b * b;
    }} else {{
        cost = 0.5f * dm * r * r;
    }}
    return Vec3f(cost, dm * r * r1, dm * (r1 * r1 + r * (-mu * T2)));
}}

__device__ __forceinline__ Vec3f ps_eval_non_elliptic_alpha0(
    int efcid, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        if (ja < 0.0f) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }}
        return Vec3f(0.0f, 0.0f, 0.0f);
    }}
    float rf = ps_safe_div(fl, d);
    if (-rf < ja && ja < rf) {{
        float jvD = jv * d;
        return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
    }} else if (ja <= -rf) {{
        return Vec3f(fl * (-0.5f * rf - ja), -fl * jv, 0.0f);
    }} else {{
        return Vec3f(fl * (-0.5f * rf + ja), fl * jv, 0.0f);
    }}
}}

__device__ __forceinline__ Vec3f ps_eval_non_elliptic_1alpha(
    int efcid, float alpha, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        float x = ja + alpha * jv;
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        if (x < 0.0f) return ps_eval_direct_shifted(ja, jv, d, alpha, offset);
        return Vec3f(-cost0, 0.0f, 0.0f);
    }}
    float rf = ps_safe_div(fl, d);
    float jvD = jv * d;
    return ps_floss_shifted_one(ja, alpha * jv, fl, rf, d, jvD, jv * jvD, fl * jv);
}}

__device__ __forceinline__ void ps_eval_non_elliptic_3alphas(
    int efcid, float a_lo, float a_hi, float a_mid, int ne, int nf,
    float d, float fl, float ja, float jv,
    Vec3f& out_lo, Vec3f& out_hi, Vec3f& out_mid)
{{
    if (efcid >= ne + nf) {{
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        float jvD = jv * d;
        float g0 = jvD * ja;
        float h = jv * jvD;
        if (ja + a_lo * jv < 0.0f) {{ float ah = a_lo * h; out_lo += Vec3f(a_lo * (g0 + 0.5f * ah) + offset, g0 + ah, h); }}
        else {{ out_lo.x -= cost0; }}
        if (ja + a_hi * jv < 0.0f) {{ float ah = a_hi * h; out_hi += Vec3f(a_hi * (g0 + 0.5f * ah) + offset, g0 + ah, h); }}
        else {{ out_hi.x -= cost0; }}
        if (ja + a_mid * jv < 0.0f) {{ float ah = a_mid * h; out_mid += Vec3f(a_mid * (g0 + 0.5f * ah) + offset, g0 + ah, h); }}
        else {{ out_mid.x -= cost0; }}
        return;
    }}
    float rf = ps_safe_div(fl, d);
    float jvD = jv * d;
    float h = jv * jvD;
    float f_jv = fl * jv;
    out_lo += ps_floss_shifted_one(ja, a_lo * jv, fl, rf, d, jvD, h, f_jv);
    out_hi += ps_floss_shifted_one(ja, a_hi * jv, fl, rf, d, jvD, h, f_jv);
    out_mid += ps_floss_shifted_one(ja, a_mid * jv, fl, rf, d, jvD, h, f_jv);
}}

}}  // namespace

extern "C" {launch_attr} __global__ void {kernel_name}(PersistentEllipticSolveArgs args) {{
    __shared__ float lds_buf_arr[kWorldsPerWg][kBufArrLen];
    __shared__ float lds_D[kWorldsPerWg][kLdsDLen];
    __shared__ float lds_ja[kWorldsPerWg][kRcCap];
    __shared__ float lds_jv[kWorldsPerWg][kJvArrLen];
    // Unioned per-stage scratch: Stage 1/3 lds_buf (sparse), Stage 2 jv + compact elliptic contacts,
    // Stage 4/5 upper-triangle Hessian H_tri (kTriEntries floats).
    __shared__ float lds_stage[kWorldsPerWg][kStageFloats];
    __shared__ signed char lds_cdof[kWorldsPerWg][kIsCompact ? 256 : 1];

    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int w = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x) * kWorldsPerWg + wave);
    if (w >= args.nworld) return;
    float* __restrict__ lds_buf_w = kUnionBuf ? lds_stage[wave] : lds_buf_arr[wave];

    const size_t uw = static_cast<size_t>(w);
    const bool has0 = (lane < kNv);
    const bool has1 = (kNv > 32) && ((lane + 32) < kNv);

    const int ne = args.ne_in[w];
    const int nf = args.nf_in[w];
    const int nefc_raw = args.nefc_in[w];
    const int nefc = (nefc_raw < args.njmax) ? nefc_raw : args.njmax;
    const int nacon = args.nacon_in[0];
    const int nacon_clamped = (nacon < args.contact_dim_len) ? nacon : args.contact_dim_len;
    const float impratio_invsqrt = args.opt_impratio_invsqrt[w % args.opt_impratio_len];
    const bool use_rc = kAlwaysRc || (nefc <= kRcCap);

    const wp::int32* __restrict__ etype_w = args.efc_type + uw * static_cast<size_t>(args.s0_efc_type);
    const wp::int32* __restrict__ eid_w = args.efc_id + uw * static_cast<size_t>(args.s0_efc_id);
    const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
    const size_t s0_cea = static_cast<size_t>(args.s0_contact_efc_addr);
    const unsigned int lower_mask = (1u << lane) - 1u;

    auto read_D = [&](int idx) -> float {{
        if constexpr (kCacheDInLds) return use_rc ? lds_D[wave][idx] : args.efc_D[uw * static_cast<size_t>(args.s0_D) + idx];
        else return args.efc_D[uw * static_cast<size_t>(args.s0_D) + idx];
    }};
    auto read_ja = [&](int idx) -> float {{
        return use_rc ? lds_ja[wave][idx] : args.Jaref[uw * static_cast<size_t>(args.s0_Jaref) + idx];
    }};
    auto read_jv = [&](int idx) -> float {{
        if constexpr (kUnionJv) return use_rc ? lds_stage[wave][kJvOff + idx] : args.jv[uw * static_cast<size_t>(args.s0_jv) + idx];
        else return use_rc ? lds_jv[wave][idx] : args.jv[uw * static_cast<size_t>(args.s0_jv) + idx];
    }};

    int niter = 0;
    float search_dot = 0.0f;
    float grad_dot = 0.0f;
    float ndec = 0.0f;
    float s0 = 0.0f, s1 = 0.0f;
    float ma0 = 0.0f, ma1 = 0.0f;
    float mv0 = 0.0f, mv1 = 0.0f;
    float qa0 = 0.0f, qa1 = 0.0f;
    bool qa_dirty = false;

    int ncdof = kNv;
    int my_dof0 = lane;
    int my_dof1 = lane + 32;
    const wp::int32* __restrict__ dof_cdof_w = nullptr;
    bool cdof_in_lds = false;
    if constexpr (kIsCompact) {{
        dof_cdof_w = args.dof_cdof + uw * static_cast<size_t>(args.s0_dof_cdof);
        const wp::int32* __restrict__ cdof_dof_w = args.cdof_dof + uw * static_cast<size_t>(args.s0_cdof_dof);
        ncdof = args.ncdof_in[w];
        if (ncdof > kNv) ncdof = kNv;
        if (ncdof < 0) ncdof = 0;
        my_dof0 = has0 ? cdof_dof_w[lane] : -1;
        my_dof1 = has1 ? cdof_dof_w[lane + 32] : -1;
        cdof_in_lds = (args.s0_dof_cdof <= 256);
        if (cdof_in_lds) {{
            for (int d = lane; d < args.s0_dof_cdof; d += 32) {{
                lds_cdof[wave][d] = static_cast<signed char>(dof_cdof_w[d]);
            }}
        }}
        ps_wave_barrier();
    }}
    auto read_dof_cdof = [&](int dof) -> int {{
        return cdof_in_lds ? static_cast<int>(lds_cdof[wave][dof]) : dof_cdof_w[dof];
    }};

    auto mul_m_from_lds = [&](float& out0, float& out1) {{
        const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
        if constexpr (kIsCompact) {{
            if (has0) {{
                float acc = 0.0f;
                if (my_dof0 >= 0) {{
                    const int start = args.M_mulm_rowadr[my_dof0];
                    const int end = args.M_mulm_rowadr[my_dof0 + 1];
#pragma clang loop unroll_count(4)
                    for (int k = start; k < end; ++k) {{
                        const wp::uint64 ent = args.M_mulm_entry[k];
                        const int cj = read_dof_cdof(static_cast<int>(ent));
                        if (cj >= 0) acc += M_w[static_cast<int>(ent >> 32ull)] * lds_buf_w[cj];
                    }}
                }}
                out0 = acc;
            }}
            if (has1) {{
                float acc = 0.0f;
                if (my_dof1 >= 0) {{
                    const int start = args.M_mulm_rowadr[my_dof1];
                    const int end = args.M_mulm_rowadr[my_dof1 + 1];
#pragma clang loop unroll_count(4)
                    for (int k = start; k < end; ++k) {{
                        const wp::uint64 ent = args.M_mulm_entry[k];
                        const int cj = read_dof_cdof(static_cast<int>(ent));
                        if (cj >= 0) acc += M_w[static_cast<int>(ent >> 32ull)] * lds_buf_w[cj];
                    }}
                }}
                out1 = acc;
            }}
        }} else {{
            if (has0) {{
                const int start = args.M_mulm_rowadr[lane];
                const int end = args.M_mulm_rowadr[lane + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    acc += M_w[static_cast<int>(ent >> 32ull)] * lds_buf_w[static_cast<int>(ent)];
                }}
                out0 = acc;
            }}
            if (has1) {{
                const int dof = lane + 32;
                const int start = args.M_mulm_rowadr[dof];
                const int end = args.M_mulm_rowadr[dof + 1];
                float acc = 0.0f;
#pragma clang loop unroll_count(4)
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    acc += M_w[static_cast<int>(ent >> 32ull)] * lds_buf_w[static_cast<int>(ent)];
                }}
                out1 = acc;
            }}
        }}
    }};

    if constexpr (kFuseInit) {{
        const bool is_done = (args.done[w] != 0);
        if (lane == 0) {{
            args.search_unchanged[w] = 0;
            if (w == 0) *args.nsolving = 0;
        }}
        if (is_done && nefc == 0) return;

        const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
        qa0 = has0 ? qacc_w[lane] : 0.0f;
        qa1 = has1 ? qacc_w[lane + 32] : 0.0f;
        if (has0) lds_buf_w[lane] = qa0;
        if (has1) lds_buf_w[lane + 32] = qa1;
        ps_wave_barrier();

        const float* __restrict__ aref_w = args.efc_aref + uw * static_cast<size_t>(args.s0_aref);
        const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
        float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);

        if constexpr (kIsSparse) {{
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            for (int efcid = lane; efcid < nefc; efcid += 32) {{
                const int rnnz = rownnz_w[efcid];
                const int radr = rowadr_w[efcid];
                float ja = 0.0f;
                for (int i = 0; i < rnnz; ++i) {{
                    const int sid = radr + i;
                    const int col = kIsCompact ? read_dof_cdof(colind_w[sid]) : colind_w[sid];
                    if (!kIsCompact || col >= 0) ja += J_w[sid] * lds_buf_w[col];
                }}
                ja -= aref_w[efcid];
                if (is_done || !use_rc) {{
                    Jaref_w[efcid] = ja;
                }} else {{
                    if constexpr (kCacheDInLds) lds_D[wave][efcid] = D_w[efcid];
                    lds_ja[wave][efcid] = ja;
                }}
            }}
        }} else {{
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const size_t s1_J = static_cast<size_t>(args.s1_J);
            for (int efcid = lane; efcid < nefc; efcid += 32) {{
                const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                float ja = 0.0f;
#pragma clang loop unroll_count(4)
                for (int i = 0; i < kNv; ++i) ja += J_row[i] * lds_buf_w[i];
                ja -= aref_w[efcid];
                if (is_done || !use_rc) {{
                    Jaref_w[efcid] = ja;
                }} else {{
                    if constexpr (kCacheDInLds) lds_D[wave][efcid] = D_w[efcid];
                    lds_ja[wave][efcid] = ja;
                }}
            }}
        }}
        if (is_done) return;
        ps_wave_barrier();

        // Init Ma = M @ qacc (kept hot in ma0/ma1 registers)
        mul_m_from_lds(ma0, ma1);
        niter = args.solver_niter[w];
    }} else {{
        if (args.done[w]) return;

        niter = args.solver_niter[w];
        search_dot = args.search_dot[w];

        s0 = has0 ? args.search[uw * static_cast<size_t>(args.s0_search) + lane] : 0.0f;
        s1 = has1 ? args.search[uw * static_cast<size_t>(args.s0_search) + lane + 32] : 0.0f;
        ma0 = has0 ? args.Ma[uw * static_cast<size_t>(args.s0_Ma) + lane] : 0.0f;
        ma1 = has1 ? args.Ma[uw * static_cast<size_t>(args.s0_Ma) + lane + 32] : 0.0f;

        if (has0) lds_buf_w[lane] = s0;
        if (has1) lds_buf_w[lane + 32] = s1;
        ps_wave_barrier();

        if (use_rc) {{
            const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
            const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
            for (int efcid = lane; efcid < nefc; efcid += 32) {{
                if constexpr (kCacheDInLds) lds_D[wave][efcid] = D_w[efcid];
                lds_ja[wave][efcid] = Jaref_w[efcid];
            }}
            ps_wave_barrier();
        }}
    }}

    const float tol = args.opt_tol[w % args.opt_tol_len];
    const float ls_tol = args.opt_ls_tol[w % args.opt_ls_tol_len];
    const float scale = args.inertia_scale[w];
    bool init_pass = kFuseInit;

    while (true) {{
        float alpha = 0.0f;
        float imp = 0.0f;

        if (!init_pass) {{
        // -------------------------------------------------------------------
        // Stage 1: mul_m (mv = M @ search)
        // -------------------------------------------------------------------
        mul_m_from_lds(mv0, mv1);

        // -------------------------------------------------------------------
        // Stage 2: Elliptic Linesearch (FUSE_JV=True, INCREMENTAL=False)
        // -------------------------------------------------------------------
        if constexpr (kIsSparse) {{
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            if (use_rc) {{
                float* __restrict__ jv_w = kUnionJv ? (args.jv + uw * static_cast<size_t>(args.s0_jv)) : nullptr;
                for (int efcid = lane; efcid < nefc; efcid += 32) {{
                    const int rnnz = rownnz_w[efcid];
                    const int radr = rowadr_w[efcid];
                    float jv = 0.0f;
                    for (int i = 0; i < rnnz; ++i) {{
                        const int sid = radr + i;
                        if constexpr (kIsCompact) {{
                            const int col = read_dof_cdof(colind_w[sid]);
                            if (col >= 0) jv += J_w[sid] * lds_buf_w[col];
                        }} else {{
                            jv += J_w[sid] * lds_buf_w[colind_w[sid]];
                        }}
                    }}
                    if constexpr (kUnionJv) {{
                        lds_stage[wave][kJvOff + efcid] = jv;
                        if constexpr (!kFuseInit) jv_w[efcid] = jv;
                    }} else {{
                        lds_jv[wave][efcid] = jv;
                    }}
                }}
                ps_wave_barrier();
            }} else {{
                if constexpr (!kAlwaysRc) {{
                    float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        const int rnnz = rownnz_w[efcid];
                        const int radr = rowadr_w[efcid];
                        float jv = 0.0f;
                        for (int i = 0; i < rnnz; ++i) {{
                            const int sid = radr + i;
                            if constexpr (kIsCompact) {{
                                const int col = read_dof_cdof(colind_w[sid]);
                                if (col >= 0) jv += J_w[sid] * lds_buf_w[col];
                            }} else {{
                                jv += J_w[sid] * lds_buf_w[colind_w[sid]];
                            }}
                        }}
                        jv_w[efcid] = jv;
                    }}
                    ps_wave_barrier();
                }}
            }}
        }} else {{
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const size_t s1_J = static_cast<size_t>(args.s1_J);
            if (use_rc) {{
                float* __restrict__ jv_w = kUnionJv ? (args.jv + uw * static_cast<size_t>(args.s0_jv)) : nullptr;
                for (int efcid = lane; efcid < nefc; efcid += 32) {{
                    const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                    float jv = 0.0f;
#pragma clang loop unroll_count(4)
                    for (int i = 0; i < kNv; ++i) jv += J_row[i] * lds_buf_w[i];
                    if constexpr (kUnionJv) {{
                        lds_stage[wave][kJvOff + efcid] = jv;
                        if constexpr (!kFuseInit) jv_w[efcid] = jv;
                    }} else {{
                        lds_jv[wave][efcid] = jv;
                    }}
                }}
                ps_wave_barrier();
            }} else {{
                if constexpr (!kAlwaysRc) {{
                    float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                        float jv = 0.0f;
#pragma clang loop unroll_count(4)
                        for (int i = 0; i < kNv; ++i) jv += J_row[i] * lds_buf_w[i];
                        jv_w[efcid] = jv;
                    }}
                    ps_wave_barrier();
                }}
            }}
        }}

        // Prepare elliptic contact quad coefficients into compact lds_stage[wave] (fallback to args.quad if > kStageEcCap).
        // Pass 1: compact primary elliptic contact (efcid, conid) pairs into lds_stage slots so Pass 2
        // runs at 100% wave utilization (32 contacts/iter instead of 5-10).
        int n_ec = 0;
        bool has_non_ell = (nf > 0);
        Vec3f local_p0(0.0f, 0.0f, 0.0f);
        float* __restrict__ quad_w = args.quad + uw * static_cast<size_t>(args.s0_quad);
        for (int base = 0; base < nefc; base += 32) {{
            const int efcid = base + lane;
            bool is_primary_ec = false;
            int conid = -1;
            if (efcid < nefc) {{
                const int et = etype_w[efcid];
                if (et == kCtElliptic) {{
                    conid = eid_w[efcid];
                    if (conid >= 0 && conid < nacon) {{
                        const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                        if (efcid == efcid0) is_primary_ec = true;
                    }}
                }} else if (efcid >= ne + nf) {{
                    has_non_ell = true;
                }}
            }}
            const unsigned int ecmask = __ballot(is_primary_ec);
            const int slot = n_ec + __popc(ecmask & lower_mask);
            n_ec += __popc(ecmask);
            if (is_primary_ec && slot < kStageEcCap) {{
                lds_stage[wave][slot * 11 + 0] = __int_as_float(efcid);
                lds_stage[wave][slot * 11 + 1] = __int_as_float(conid);
            }}
        }}
        has_non_ell = (__ballot(has_non_ell) != 0u);
        const bool ec_in_lds = (n_ec <= kStageEcCap);
        ps_wave_barrier();
        if (ec_in_lds) {{
            for (int c = lane; c < n_ec; c += 32) {{
                float* __restrict__ dst = &lds_stage[wave][c * 11];
                const int efcid = __float_as_int(dst[0]);
                const int conid = __float_as_int(dst[1]);
                const float ja0 = read_ja(efcid);
                const float jv0 = read_jv(efcid);
                const float d0 = read_D(efcid);
                const float jvD0 = jv0 * d0;
                float qx = 0.5f * ja0 * ja0 * d0;
                float qy = jvD0 * ja0;
                float qz = 0.5f * jv0 * jvD0;
                const int dim = (kMaxCondim == 3) ? 3 : args.contact_dim[conid];
                const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                const float mu = fric[0] * impratio_invsqrt;
                const float u0 = ja0 * mu;
                const float v0 = jv0 * mu;

                float u_tan[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                float v_tan[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                float uu = 0.0f, uv = 0.0f, vv = 0.0f, det = 0.0f;
#pragma unroll
                for (int j = 1; j < kMaxCondim; ++j) {{
                    if (j < dim) {{
                        const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                        if (efcidj >= 0) {{
                            const float jvj = read_jv(efcidj);
                            const float jaj = read_ja(efcidj);
                            const float dj = read_D(efcidj);
                            const float DJj = dj * jaj;
                            qx += 0.5f * jaj * DJj;
                            qy += jvj * DJj;
                            qz += 0.5f * jvj * dj * jvj;
                            const float fj = fric[j - 1];
                            const float uj = jaj * fj;
                            const float vj = jvj * fj;
#pragma unroll
                            for (int k = 0; k < j - 1; ++k) {{
                                const float djk = uj * v_tan[k] - u_tan[k] * vj;
                                det += djk * djk;
                            }}
                            u_tan[j - 1] = uj;
                            v_tan[j - 1] = vj;
                            uu += uj * uj;
                            uv += uj * vj;
                            vv += vj * vj;
                        }}
                    }}
                }}
                float v_norm = 0.0f, u_par = 0.0f, u_perp_sq = uu;
                if (vv > 0.0f) {{
                    const float inv_v = rsqrtf(vv);
                    v_norm = vv * inv_v;
                    u_par = uv * inv_v;
                    u_perp_sq = det * (inv_v * inv_v);
                }}
                const float mu2 = mu * mu;
                const float dm = d0 / (mu2 * (1.0f + mu2));
                const float uu0 = u_par * u_par + u_perp_sq;
                const float T0_pre = (uu0 > 0.0f) ? sqrtf(uu0) : 0.0f;
                dst[0] = mu;
                dst[1] = qx; dst[2] = qy; dst[3] = qz;
                dst[4] = u0; dst[5] = v0; dst[6] = u_perp_sq;
                dst[7] = u_par; dst[8] = v_norm; dst[9] = dm;
                dst[10] = T0_pre;
                local_p0 += ps_eval_elliptic_alpha0_t0(
                    mu, Vec3f(qx, qy, qz), Vec3f(u0, v0, u_perp_sq), Vec3f(u_par, v_norm, dm), T0_pre);
            }}
        }} else {{
            // Spill LDS contacts into quad_w only on rare overflow (> kMaxLdsContacts contacts/world).
            for (int efcid = lane; efcid < nefc; efcid += 32) {{
                if (etype_w[efcid] == kCtElliptic) {{
                    const int conid = eid_w[efcid];
                    if (conid >= 0 && conid < nacon) {{
                        const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                        if (efcid == efcid0) {{
                            // Recompute and store to quad_w
                            const float ja0 = read_ja(efcid);
                            const float jv0 = read_jv(efcid);
                            const float d0 = read_D(efcid);
                            const float jvD0 = jv0 * d0;
                            float qx = 0.5f * ja0 * ja0 * d0, qy = jvD0 * ja0, qz = 0.5f * jv0 * jvD0;
                            const int dim = args.contact_dim[conid];
                            const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                            const float mu = fric[0] * impratio_invsqrt;
                            const float u0 = ja0 * mu, v0 = jv0 * mu;
                            float u_tan[5] = {{0}}, v_tan[5] = {{0}}, uu = 0.0f, uv = 0.0f, vv = 0.0f, det = 0.0f;
#pragma unroll
                            for (int j = 1; j < kMaxCondim; ++j) {{
                                if (j < dim) {{
                                    const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                                    if (efcidj >= 0) {{
                                        const float jvj = read_jv(efcidj), jaj = read_ja(efcidj), dj = read_D(efcidj);
                                        const float DJj = dj * jaj;
                                        qx += 0.5f * jaj * DJj; qy += jvj * DJj; qz += 0.5f * jvj * dj * jvj;
                                        const float fj = fric[j - 1], uj = jaj * fj, vj = jvj * fj;
#pragma unroll
                                        for (int k = 0; k < j - 1; ++k) {{ float djk = uj * v_tan[k] - u_tan[k] * vj; det += djk * djk; }}
                                        u_tan[j - 1] = uj; v_tan[j - 1] = vj;
                                        uu += uj * uj; uv += uj * vj; vv += vj * vj;
                                    }}
                                }}
                            }}
                            float v_norm = 0.0f, u_par = 0.0f, u_perp_sq = uu;
                            if (vv > 0.0f) {{ const float inv_v = rsqrtf(vv); v_norm = vv * inv_v; u_par = uv * inv_v; u_perp_sq = det * (inv_v * inv_v); }}
                            const float mu2 = mu * mu;
                            const int efcid1 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 1];
                            const int efcid2 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 2];
                            quad_w[efcid * 3 + 0] = qx; quad_w[efcid * 3 + 1] = qy; quad_w[efcid * 3 + 2] = qz;
                            quad_w[efcid1 * 3 + 0] = u0; quad_w[efcid1 * 3 + 1] = v0; quad_w[efcid1 * 3 + 2] = u_perp_sq;
                            quad_w[efcid2 * 3 + 0] = u_par; quad_w[efcid2 * 3 + 1] = v_norm; quad_w[efcid2 * 3 + 2] = d0 / (mu2 * (1.0f + mu2));
                        }}
                    }}
                }}
            }}
        }}
        ps_wave_barrier();

        const float snorm = sqrtf(search_dot);
        const float gtol = tol * ls_tol * snorm / scale;

        float lg0 = 0.0f, lg1 = 0.0f;
        {{
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            if (has0) {{ lg0 += s0 * (ma0 - qs_w[lane]); lg1 += 0.5f * s0 * mv0; }}
            if (has1) {{ lg0 += s1 * (ma1 - qs_w[lane + 32]); lg1 += 0.5f * s1 * mv1; }}
        }}
        for (int efcid = lane; efcid < ne; efcid += 32) {{
            const float jv = read_jv(efcid);
            const float jvD = jv * read_D(efcid);
            lg0 += jvD * read_ja(efcid);
            lg1 += 0.5f * jv * jvD;
        }}

        if (ec_in_lds) {{
            if (has_non_ell) {{
                for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                    if (efcid >= ne + nf && etype_w[efcid] == kCtElliptic) continue;
                    const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_p0 += ps_eval_non_elliptic_alpha0(efcid, ne, nf, read_D(efcid), fl, read_ja(efcid), read_jv(efcid));
                }}
            }}
        }} else {{
            for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                if (efcid >= ne + nf && etype_w[efcid] == kCtElliptic) {{
                    const int conid = eid_w[efcid];
                    const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                    if (efcid == efcid0) {{
                        const int efcid1 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 1];
                        const int efcid2 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 2];
                        const float mu = args.contact_friction[static_cast<size_t>(conid) * 5] * impratio_invsqrt;
                        local_p0 += ps_eval_elliptic_alpha0(
                            mu,
                            Vec3f(quad_w[efcid * 3], quad_w[efcid * 3 + 1], quad_w[efcid * 3 + 2]),
                            Vec3f(quad_w[efcid1 * 3], quad_w[efcid1 * 3 + 1], quad_w[efcid1 * 3 + 2]),
                            Vec3f(quad_w[efcid2 * 3], quad_w[efcid2 * 3 + 1], quad_w[efcid2 * 3 + 2]));
                    }}
                }} else {{
                    const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_p0 += ps_eval_non_elliptic_alpha0(efcid, ne, nf, read_D(efcid), fl, read_ja(efcid), read_jv(efcid));
                }}
            }}
        }}

        const float qg1 = ps_wave_sum_f32(lg0);
        const float qg2 = ps_wave_sum_f32(lg1);
        const float r0 = ps_wave_sum_f32(local_p0.x);
        const float r1 = ps_wave_sum_f32(local_p0.y);
        const float r2 = ps_wave_sum_f32(local_p0.z);

        const Vec3f p0(r0, qg1 + r1, 2.0f * qg2 + r2);
        const Vec3f p0_delta(0.0f, p0.y, p0.z);

        const float q1_abs = sqrtf(2.0f * fmaxf(r0, 0.0f) * fmaxf(r2, 0.0f)) + fabsf(qg1);
        const float gtol_accept = fmaxf(gtol, kAlphaNoiseEps * q1_abs);

        alpha = 0.0f;
        imp = 0.0f;
        bool ls_converged = (fabsf(p0.y) < kAlphaNoiseEps * q1_abs);
        const float lo_alpha_in = -ps_safe_div(p0.y, p0.z);
        Vec3f lo_in(0.0f, 0.0f, 0.0f);

        if (!ls_converged) {{
            Vec3f local_lo(0.0f, 0.0f, 0.0f);
            if (ec_in_lds) {{
                for (int c = lane; c < n_ec; c += 32) {{
                    const float* __restrict__ p = &lds_stage[wave][c * 11];
                    const Vec3f q(p[1], p[2], p[3]), q1(p[4], p[5], p[6]), q2(p[7], p[8], p[9]);
                    float c0, T0, rr0; int st0;
                    ps_eval_elliptic_ref_t0(p[0], q, q1, q2, p[10], c0, T0, rr0, st0);
                    local_lo += ps_eval_elliptic_shifted(p[0], q, q1, q2, lo_alpha_in, c0, T0, rr0, st0);
                }}
                if (has_non_ell) {{
                    for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                        if (efcid >= ne + nf && etype_w[efcid] == kCtElliptic) continue;
                        const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        local_lo += ps_eval_non_elliptic_1alpha(efcid, lo_alpha_in, ne, nf, read_D(efcid), fl, read_ja(efcid), read_jv(efcid));
                    }}
                }}
            }} else {{
                for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                    if (efcid >= ne + nf && etype_w[efcid] == kCtElliptic) {{
                        const int conid = eid_w[efcid];
                        const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                        if (efcid == efcid0) {{
                            const int efcid1 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 1];
                            const int efcid2 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 2];
                            const float mu = args.contact_friction[static_cast<size_t>(conid) * 5] * impratio_invsqrt;
                            const Vec3f q(quad_w[efcid * 3], quad_w[efcid * 3 + 1], quad_w[efcid * 3 + 2]);
                            const Vec3f q1(quad_w[efcid1 * 3], quad_w[efcid1 * 3 + 1], quad_w[efcid1 * 3 + 2]);
                            const Vec3f q2(quad_w[efcid2 * 3], quad_w[efcid2 * 3 + 1], quad_w[efcid2 * 3 + 2]);
                            float c0, T0, rr0; int st0;
                            ps_eval_elliptic_ref(mu, q, q1, q2, c0, T0, rr0, st0);
                            local_lo += ps_eval_elliptic_shifted(mu, q, q1, q2, lo_alpha_in, c0, T0, rr0, st0);
                        }}
                    }} else {{
                        const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        local_lo += ps_eval_non_elliptic_1alpha(efcid, lo_alpha_in, ne, nf, read_D(efcid), fl, read_ja(efcid), read_jv(efcid));
                    }}
                }}
            }}
            lo_in = ps_eval_pt(qg1, qg2, lo_alpha_in)
                + Vec3f(ps_wave_sum_f32(local_lo.x), ps_wave_sum_f32(local_lo.y), ps_wave_sum_f32(local_lo.z));
            if (fabsf(lo_in.y) < gtol_accept && lo_in.x < 0.0f) {{
                ls_converged = true;
                alpha = lo_alpha_in;
                imp = -lo_in.x;
            }}
        }}

        if (!ls_converged) {{
            const bool lo_less = (lo_in.y < p0.y);
            Vec3f lo = lo_less ? lo_in : p0_delta;
            float lo_alpha = lo_less ? lo_alpha_in : 0.0f;
            Vec3f hi = lo_less ? p0_delta : lo_in;
            float hi_alpha = lo_less ? 0.0f : lo_alpha_in;

            const bool ec_reg_licm = ec_in_lds && (n_ec <= 32);
            float mu_c = 0.0f, c0_c = 0.0f, T0_c = 0.0f, rr0_c = 0.0f;
            Vec3f q_c(0.0f, 0.0f, 0.0f), q1_c(0.0f, 0.0f, 0.0f), q2_c(0.0f, 0.0f, 0.0f);
            int st0_c = kStSat;
            if (ec_reg_licm && lane < n_ec) {{
                const float* __restrict__ p = &lds_stage[wave][lane * 11];
                mu_c = p[0];
                q_c = Vec3f(p[1], p[2], p[3]);
                q1_c = Vec3f(p[4], p[5], p[6]);
                q2_c = Vec3f(p[7], p[8], p[9]);
                ps_eval_elliptic_ref_t0(mu_c, q_c, q1_c, q2_c, p[10], c0_c, T0_c, rr0_c, st0_c);
            }}

            for (int ls_it = 0; ls_it < kLsIters; ++ls_it) {{
                const float lo_next_alpha = lo_alpha - ps_safe_div(lo.y, lo.z);
                const float hi_next_alpha = hi_alpha - ps_safe_div(hi.y, hi.z);
                const float mid_alpha = 0.5f * (lo_alpha + hi_alpha);

                Vec3f loc_lo(0.0f, 0.0f, 0.0f);
                Vec3f loc_hi(0.0f, 0.0f, 0.0f);
                Vec3f loc_mid(0.0f, 0.0f, 0.0f);

                if (ec_in_lds) {{
                    if (ec_reg_licm) {{
                        if (lane < n_ec) {{
                            loc_lo += ps_eval_elliptic_shifted(mu_c, q_c, q1_c, q2_c, lo_next_alpha, c0_c, T0_c, rr0_c, st0_c);
                            loc_hi += ps_eval_elliptic_shifted(mu_c, q_c, q1_c, q2_c, hi_next_alpha, c0_c, T0_c, rr0_c, st0_c);
                            loc_mid += ps_eval_elliptic_shifted(mu_c, q_c, q1_c, q2_c, mid_alpha, c0_c, T0_c, rr0_c, st0_c);
                        }}
                    }} else {{
                        for (int c = lane; c < n_ec; c += 32) {{
                            const float* __restrict__ p = &lds_stage[wave][c * 11];
                            const Vec3f q(p[1], p[2], p[3]), q1(p[4], p[5], p[6]), q2(p[7], p[8], p[9]);
                            float c0, T0, rr0; int st0;
                            ps_eval_elliptic_ref_t0(p[0], q, q1, q2, p[10], c0, T0, rr0, st0);
                            loc_lo += ps_eval_elliptic_shifted(p[0], q, q1, q2, lo_next_alpha, c0, T0, rr0, st0);
                            loc_hi += ps_eval_elliptic_shifted(p[0], q, q1, q2, hi_next_alpha, c0, T0, rr0, st0);
                            loc_mid += ps_eval_elliptic_shifted(p[0], q, q1, q2, mid_alpha, c0, T0, rr0, st0);
                        }}
                    }}
                    if (has_non_ell) {{
                        for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                            if (efcid >= ne + nf && etype_w[efcid] == kCtElliptic) continue;
                            const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                            ps_eval_non_elliptic_3alphas(
                                efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                                read_D(efcid), fl, read_ja(efcid), read_jv(efcid), loc_lo, loc_hi, loc_mid);
                        }}
                    }}
                }} else {{
                    for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                        if (efcid >= ne + nf && etype_w[efcid] == kCtElliptic) {{
                            const int conid = eid_w[efcid];
                            const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                            if (efcid == efcid0) {{
                                const int efcid1 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 1];
                                const int efcid2 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 2];
                                const float mu = args.contact_friction[static_cast<size_t>(conid) * 5] * impratio_invsqrt;
                                const Vec3f q(quad_w[efcid * 3], quad_w[efcid * 3 + 1], quad_w[efcid * 3 + 2]);
                                const Vec3f q1(quad_w[efcid1 * 3], quad_w[efcid1 * 3 + 1], quad_w[efcid1 * 3 + 2]);
                                const Vec3f q2(quad_w[efcid2 * 3], quad_w[efcid2 * 3 + 1], quad_w[efcid2 * 3 + 2]);
                                float c0, T0, rr0; int st0;
                                ps_eval_elliptic_ref(mu, q, q1, q2, c0, T0, rr0, st0);
                                loc_lo += ps_eval_elliptic_shifted(mu, q, q1, q2, lo_next_alpha, c0, T0, rr0, st0);
                                loc_hi += ps_eval_elliptic_shifted(mu, q, q1, q2, hi_next_alpha, c0, T0, rr0, st0);
                                loc_mid += ps_eval_elliptic_shifted(mu, q, q1, q2, mid_alpha, c0, T0, rr0, st0);
                            }}
                        }} else {{
                            const float fl = (efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                            ps_eval_non_elliptic_3alphas(
                                efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                                read_D(efcid), fl, read_ja(efcid), read_jv(efcid), loc_lo, loc_hi, loc_mid);
                        }}
                    }}
                }}

                Vec3f lo_next = ps_eval_pt(qg1, qg2, lo_next_alpha)
                    + Vec3f(ps_wave_sum_f32(loc_lo.x), ps_wave_sum_f32(loc_lo.y), ps_wave_sum_f32(loc_lo.z));
                Vec3f hi_next = ps_eval_pt(qg1, qg2, hi_next_alpha)
                    + Vec3f(ps_wave_sum_f32(loc_hi.x), ps_wave_sum_f32(loc_hi.y), ps_wave_sum_f32(loc_hi.z));
                Vec3f mid = ps_eval_pt(qg1, qg2, mid_alpha)
                    + Vec3f(ps_wave_sum_f32(loc_mid.x), ps_wave_sum_f32(loc_mid.y), ps_wave_sum_f32(loc_mid.z));

                const bool conv_lo = (fabsf(lo_next.y) < gtol_accept && lo_next.x < 0.0f);
                const bool conv_hi = (fabsf(hi_next.y) < gtol_accept && hi_next.x < 0.0f);
                const bool conv_mid = (fabsf(mid.y) < gtol_accept && mid.x < 0.0f);
                const bool converged = conv_lo || conv_hi || conv_mid;
                bool swap_lo = false, swap_hi = false;

                if (converged) {{
                    Vec3f conv_pt(kMjMaxval, 0.0f, 0.0f);
                    float conv_alpha = 0.0f;
                    if (conv_lo && lo_next.x < conv_pt.x) {{ conv_pt = lo_next; conv_alpha = lo_next_alpha; }}
                    if (conv_hi && hi_next.x < conv_pt.x) {{ conv_pt = hi_next; conv_alpha = hi_next_alpha; }}
                    if (conv_mid && mid.x < conv_pt.x) {{ conv_pt = mid; conv_alpha = mid_alpha; }}
                    lo = conv_pt; lo_alpha = conv_alpha;
                    hi = conv_pt; hi_alpha = conv_alpha;
                }} else {{
                    const bool s_lo_1 = ps_in_bracket(lo, lo_next);
                    if (s_lo_1) {{ lo = lo_next; lo_alpha = lo_next_alpha; }}
                    const bool s_lo_2 = ps_in_bracket(lo, mid);
                    if (s_lo_2) {{ lo = mid; lo_alpha = mid_alpha; }}
                    const bool s_lo_3 = ps_in_bracket(lo, hi_next);
                    if (s_lo_3) {{ lo = hi_next; lo_alpha = hi_next_alpha; }}
                    swap_lo = s_lo_1 || s_lo_2 || s_lo_3;

                    const bool s_hi_1 = ps_in_bracket(hi, hi_next) || (hi.y < 0.0f && hi_next.y > 0.0f);
                    if (s_hi_1) {{ hi = hi_next; hi_alpha = hi_next_alpha; }}
                    const bool s_hi_2 = ps_in_bracket(hi, mid);
                    if (s_hi_2) {{ hi = mid; hi_alpha = mid_alpha; }}
                    const bool s_hi_3 = ps_in_bracket(hi, lo_next);
                    if (s_hi_3) {{ hi = lo_next; hi_alpha = lo_next_alpha; }}
                    swap_hi = s_hi_1 || s_hi_2 || s_hi_3;
                }}

                const bool ls_done = converged || (!swap_lo && !swap_hi);
                const bool improved = (lo.x < 0.0f) || (hi.x < 0.0f);
                const bool lo_better = (lo.x < hi.x);
                if (improved) {{
                    alpha = lo_better ? lo_alpha : hi_alpha;
                    imp = -(lo_better ? lo.x : hi.x);
                }}
                if (ls_done) {{
                    ls_converged = true;
                    break;
                }}
            }}
        }}

        // Update qacc, Ma, Jaref (skip when alpha == 0.0f)
        if (alpha != 0.0f) {{
            if constexpr (kFuseInit) {{
                qa0 += alpha * s0;
                qa1 += alpha * s1;
                qa_dirty = true;
            }} else {{
                float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
                if (has0) qacc_w[lane] += alpha * s0;
                if (has1) qacc_w[lane + 32] += alpha * s1;
            }}
            ma0 += alpha * mv0;
            ma1 += alpha * mv1;
            if (use_rc) {{
                for (int efcid = lane; efcid < nefc; efcid += 32) {{
                    lds_ja[wave][efcid] += alpha * read_jv(efcid);
                }}
                ps_wave_barrier();
            }} else {{
                if constexpr (!kAlwaysRc) {{
                    float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                    const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        Jaref_w[efcid] += alpha * jv_w[efcid];
                    }}
                    ps_wave_barrier();
                }}
            }}
        }}

        if (!ls_converged && lane == 0) {{
            ::atomicOr(&args.overflow[w], args.overflow_ls_bit);
        }}
        }}  // if (!init_pass)

        const bool skip_alpha0 = kFuseInit && !init_pass && (alpha == 0.0f);
        float qf0 = 0.0f, qf1 = 0.0f;
        float g0 = 0.0f, g1 = 0.0f;
        constexpr bool kFuseDenseQfH = (!kIsSparse && kNv <= 32);

        if (!skip_alpha0) {{
        // -------------------------------------------------------------------
        // Stage 3: update_efc_elliptic + qfrc_constraint + grad + grad_dot
        // -------------------------------------------------------------------
        float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
        wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
        if constexpr (kIsSparse) {{
            if (init_pass) ps_wave_barrier();
            if (has0) lds_buf_w[lane] = 0.0f;
            if (has1) lds_buf_w[lane + 32] = 0.0f;
            ps_wave_barrier();
        }}
        const wp::int32* __restrict__ rownnz_s3 = kIsSparse ? (args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz)) : nullptr;
        const wp::int32* __restrict__ rowadr_s3 = kIsSparse ? (args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr)) : nullptr;
        const wp::int32* __restrict__ colind_s3 = kIsSparse ? (args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind)) : nullptr;
        const float* __restrict__ J_s3 = kIsSparse ? (args.efc_J + uw * static_cast<size_t>(args.s0_J)) : nullptr;
        constexpr bool kCompactStage3Ec = kIsSparse && (kStageFloats >= kNv + 256);
        constexpr int kStage3EcCap = kCompactStage3Ec ? ((kStageFloats - kNv) >> 1) : 0;
        int n_ec3 = 0;
        for (int base = 0; base < nefc; base += 32) {{
            const int efcid = base + lane;
            bool is_primary_ec3 = false;
            int conid3 = -1;
            if (efcid < nefc) {{
                const bool is_eq = (efcid < ne);
                const bool is_fr = (!is_eq && efcid < ne + nf);
                const bool is_ell = (etype_w[efcid] == kCtElliptic);
                if (is_ell && kCompactStage3Ec) {{
                    conid3 = eid_w[efcid];
                    if (conid3 >= 0 && conid3 < nacon_clamped) {{
                        const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid3) * s0_cea + 0];
                        if (efcid0 >= 0) {{
                            if (efcid == efcid0) is_primary_ec3 = true;
                        }} else {{
                            force_w[efcid] = 0.0f;
                            state_w[efcid] = kStSat;
                        }}
                    }} else {{
                        force_w[efcid] = 0.0f;
                        state_w[efcid] = kStSat;
                    }}
                }} else {{
                    const float ja = read_ja(efcid);
                    const float d = read_D(efcid);
                    float f_val = 0.0f;
                    int st = kStSat;
                    if (is_ell) {{
                        const int conid = eid_w[efcid];
                        if (conid >= 0 && conid < nacon_clamped) {{
                            const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                            if (efcid0 >= 0) {{
                                const int dim = (kMaxCondim == 3) ? 3 : args.contact_dim[conid];
                                const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                                const float ja0 = read_ja(efcid0);
                                const float d0 = read_D(efcid0);
                                const float mu = fric[0] * impratio_invsqrt;
                                float TT = 0.0f, ufricj = 0.0f;
                                bool valid = true;
#pragma unroll
                                for (int j = 1; j < kMaxCondim; ++j) {{
                                    if (j < dim && valid) {{
                                        const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                                        if (efcidj < 0) {{ valid = false; }}
                                        else {{
                                            const float fj = fric[j - 1];
                                            const float uj = read_ja(efcidj) * fj;
                                            TT += uj * uj;
                                            if (efcid == efcidj) ufricj = uj * fj;
                                        }}
                                    }}
                                }}
                                if (valid) {{
                                    const float N = ja0 * mu;
                                    const float inv_T = (TT <= 0.0f) ? 0.0f : rsqrtf(TT);
                                    const float T = (TT <= 0.0f) ? 0.0f : (TT * inv_T);
                                    if (N >= mu * T || (T <= 0.0f && N >= 0.0f)) {{
                                        f_val = 0.0f; st = kStSat;
                                    }} else if (mu * N + T <= 0.0f || (T <= 0.0f && N < 0.0f)) {{
                                        f_val = -d * ja; st = kStQuad;
                                    }} else {{
                                        const float dm = ps_safe_div(d0, mu * mu * (1.0f + mu * mu));
                                        const float fn = -dm * (N - mu * T) * mu;
                                        f_val = (efcid == efcid0) ? fn : (-(fn * inv_T) * ufricj);
                                        st = kStCone;
                                    }}
                                }}
                            }}
                        }}
                    }} else if (is_eq) {{
                        f_val = -d * ja; st = kStQuad;
                    }} else if (is_fr) {{
                        const float fl = fl_w[efcid];
                        const float rf = ps_safe_div(fl, d);
                        if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                        else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                        else {{ f_val = -d * ja; st = kStQuad; }}
                    }} else {{
                        if (ja >= 0.0f) {{ f_val = 0.0f; st = kStSat; }}
                        else {{ f_val = -d * ja; st = kStQuad; }}
                    }}
                    force_w[efcid] = f_val;
                    state_w[efcid] = st;
                    if constexpr (kIsSparse) {{
                        if (f_val != 0.0f) {{
                            const int rnnz = rownnz_s3[efcid];
                            const int radr = rowadr_s3[efcid];
                            for (int i = 0; i < rnnz; ++i) {{
                                const int sid = radr + i;
                                const int col = kIsCompact ? read_dof_cdof(colind_s3[sid]) : colind_s3[sid];
                                if (static_cast<unsigned int>(col) < static_cast<unsigned int>(kNv)) {{
                                    ::atomicAdd(&lds_buf_w[col], J_s3[sid] * f_val);
                                }}
                            }}
                        }}
                    }}
                }}
            }}
            if constexpr (kCompactStage3Ec) {{
                const unsigned int ec3mask = __ballot(is_primary_ec3);
                const int slot = n_ec3 + __popc(ec3mask & lower_mask);
                n_ec3 += __popc(ec3mask);
                if (is_primary_ec3 && slot < kStage3EcCap) {{
                    lds_stage[wave][kNv + slot * 2 + 0] = __int_as_float(efcid);
                    lds_stage[wave][kNv + slot * 2 + 1] = __int_as_float(conid3);
                }}
            }}
        }}
        if constexpr (kCompactStage3Ec) {{
            ps_wave_barrier();
            const int n_ec3_cap = (n_ec3 < kStage3EcCap) ? n_ec3 : kStage3EcCap;
            auto eval_ec3_contact = [&](int efcid0, int conid) {{
                const int dim = (kMaxCondim == 3) ? 3 : args.contact_dim[conid];
                const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                const float ja0 = read_ja(efcid0);
                const float d0 = read_D(efcid0);
                const float mu = fric[0] * impratio_invsqrt;
                float TT = 0.0f;
                bool valid = true;
#pragma unroll
                for (int j = 1; j < kMaxCondim; ++j) {{
                    if (j < dim && valid) {{
                        const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                        if (efcidj < 0) {{ valid = false; }}
                        else {{
                            const float uj = read_ja(efcidj) * fric[j - 1];
                            TT += uj * uj;
                        }}
                    }}
                }}
                int st = kStSat;
                float fn = 0.0f;
                float neg_fn_invT = 0.0f;
                if (valid) {{
                    const float N = ja0 * mu;
                    const float inv_T = (TT <= 0.0f) ? 0.0f : rsqrtf(TT);
                    const float T = (TT <= 0.0f) ? 0.0f : (TT * inv_T);
                    if (N >= mu * T || (T <= 0.0f && N >= 0.0f)) {{
                        st = kStSat;
                    }} else if (mu * N + T <= 0.0f || (T <= 0.0f && N < 0.0f)) {{
                        st = kStQuad;
                    }} else {{
                        st = kStCone;
                        const float dm = ps_safe_div(d0, mu * mu * (1.0f + mu * mu));
                        fn = -dm * (N - mu * T) * mu;
                        neg_fn_invT = -(fn * inv_T);
                    }}
                }}
                const float f0 = (st == kStQuad) ? (-d0 * ja0) : ((st == kStCone) ? fn : 0.0f);
                force_w[efcid0] = f0;
                state_w[efcid0] = st;
                const int rnnz0 = rownnz_s3[efcid0];
                const int radr0 = rowadr_s3[efcid0];
                float f_tan[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                bool contig = (st != kStSat);
#pragma unroll
                for (int j = 1; j < kMaxCondim; ++j) {{
                    if (j < dim) {{
                        const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                        if (efcidj >= 0) {{
                            float fj_val = 0.0f;
                            if (st == kStQuad) {{
                                fj_val = -read_D(efcidj) * read_ja(efcidj);
                            }} else if (st == kStCone) {{
                                const float fr = fric[j - 1];
                                fj_val = neg_fn_invT * (read_ja(efcidj) * fr * fr);
                            }}
                            f_tan[j - 1] = fj_val;
                            force_w[efcidj] = fj_val;
                            state_w[efcidj] = st;
                            if (contig && (rownnz_s3[efcidj] != rnnz0 || rowadr_s3[efcidj] != radr0 + j * rnnz0)) {{
                                contig = false;
                            }}
                        }} else {{
                            contig = false;
                        }}
                    }}
                }}
                if (st != kStSat) {{
                    if (contig) {{
                        for (int i = 0; i < rnnz0; ++i) {{
                            const int col = kIsCompact ? read_dof_cdof(colind_s3[radr0 + i]) : colind_s3[radr0 + i];
                            if (static_cast<unsigned int>(col) < static_cast<unsigned int>(kNv)) {{
                                float contrib = J_s3[radr0 + i] * f0;
#pragma unroll
                                for (int j = 1; j < kMaxCondim; ++j) {{
                                    if (j < dim) contrib = fmaf(J_s3[radr0 + j * rnnz0 + i], f_tan[j - 1], contrib);
                                }}
                                if (contrib != 0.0f) ::atomicAdd(&lds_buf_w[col], contrib);
                            }}
                        }}
                    }} else {{
                        if (f0 != 0.0f) {{
                            for (int i = 0; i < rnnz0; ++i) {{
                                const int sid = radr0 + i;
                                const int col = kIsCompact ? read_dof_cdof(colind_s3[sid]) : colind_s3[sid];
                                if (static_cast<unsigned int>(col) < static_cast<unsigned int>(kNv)) {{
                                    ::atomicAdd(&lds_buf_w[col], J_s3[sid] * f0);
                                }}
                            }}
                        }}
#pragma unroll
                        for (int j = 1; j < kMaxCondim; ++j) {{
                            if (j < dim && f_tan[j - 1] != 0.0f) {{
                                const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                                if (efcidj >= 0) {{
                                    const int rnnz = rownnz_s3[efcidj];
                                    const int radr = rowadr_s3[efcidj];
                                    for (int i = 0; i < rnnz; ++i) {{
                                        const int sid = radr + i;
                                        const int col = kIsCompact ? read_dof_cdof(colind_s3[sid]) : colind_s3[sid];
                                        if (static_cast<unsigned int>(col) < static_cast<unsigned int>(kNv)) {{
                                            ::atomicAdd(&lds_buf_w[col], J_s3[sid] * f_tan[j - 1]);
                                        }}
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
            }};
            for (int c = lane; c < n_ec3_cap; c += 32) {{
                const int efcid0 = __float_as_int(lds_stage[wave][kNv + c * 2 + 0]);
                const int conid = __float_as_int(lds_stage[wave][kNv + c * 2 + 1]);
                eval_ec3_contact(efcid0, conid);
            }}
            if (n_ec3 > kStage3EcCap) {{
                int seen_ec3 = 0;
                for (int base = 0; base < nefc; base += 32) {{
                    const int efcid = base + lane;
                    bool is_ovf = false;
                    int conid = -1;
                    if (efcid < nefc && etype_w[efcid] == kCtElliptic) {{
                        conid = eid_w[efcid];
                        if (conid >= 0 && conid < nacon_clamped) {{
                            const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                            if (efcid0 >= 0 && efcid == efcid0) is_ovf = true;
                        }}
                    }}
                    const unsigned int om = __ballot(is_ovf);
                    const int slot = seen_ec3 + __popc(om & lower_mask);
                    seen_ec3 += __popc(om);
                    if (is_ovf && slot >= kStage3EcCap) {{
                        eval_ec3_contact(efcid, conid);
                    }}
                }}
            }}
        }}
        ps_wave_barrier();

        if constexpr (kIsSparse) {{
            if (has0) qf0 = lds_buf_w[lane];
            if (has1) qf1 = lds_buf_w[lane + 32];
        }} else if constexpr (!kFuseDenseQfH) {{
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const size_t s1_J = static_cast<size_t>(args.s1_J);
            for (int efcid = 0; efcid < nefc; ++efcid) {{
                const float f_val = force_w[efcid];
                if (f_val == 0.0f) continue;
                const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                if (has0) qf0 += J_row[lane] * f_val;
                if (has1) qf1 += J_row[lane + 32] * f_val;
            }}
        }}

        if constexpr (!kFuseDenseQfH) {{
            float loc_gdot = 0.0f;
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
            float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
            if (has0) {{
                qfrc_w[lane] = qf0;
                g0 = (ma0 - qs_w[lane]) - qf0;
                grad_w[lane] = g0;
                loc_gdot += g0 * g0;
            }}
            if (has1) {{
                qfrc_w[lane + 32] = qf1;
                g1 = (ma1 - qs_w[lane + 32]) - qf1;
                grad_w[lane + 32] = g1;
                loc_gdot += g1 * g1;
            }}
            grad_dot = ps_wave_sum_f32(loc_gdot);
        }}
        }}  // if (!skip_alpha0)

        const bool skip_h_chol = skip_alpha0 || (!init_pass && !kFuseDenseQfH && (
            (scale * imp > 0.0f && scale * imp < tol)
            || (scale * sqrtf(grad_dot) < tol)));

        // -------------------------------------------------------------------
        // Stage 4: Rebuild upper-triangle H = M + J^T D_eff J directly in lds_stage[wave]
        // -------------------------------------------------------------------
        float* __restrict__ H_tri = lds_stage[wave];
        if (!skip_h_chol) {{
        ndec = 0.0f;
        wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
        float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
        if constexpr (kIsSparse) {{
            const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
            const wp::int32* __restrict__ fric_w = args.dof_frictionadr + uw * static_cast<size_t>(args.s0_dof_frictionadr);
            const int tri_len = kIsCompact ? ((ncdof * (ncdof + 1)) >> 1) : kTriEntries;
            for (int e = lane; e < tri_len; e += 32) H_tri[e] = 0.0f;
            ps_wave_barrier();

            auto scatter_m_row = [&](int c_idx, int dof) {{
                const int base_c = (c_idx * (c_idx + 1)) >> 1;
                const int start = args.M_mulm_rowadr[dof];
                const int end = args.M_mulm_rowadr[dof + 1];
                for (int k = start; k < end; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int cj = kIsCompact ? read_dof_cdof(static_cast<int>(ent)) : static_cast<int>(ent);
                    if (cj >= 0 && cj <= c_idx) {{
                        H_tri[base_c + cj] = M_w[static_cast<int>(ent >> 32ull)];
                    }}
                }}
                if (nf > 0) {{
                    const int fefc = fric_w[dof];
                    if (fefc >= 0 && state_w[fefc] == kStQuad) {{
                        H_tri[base_c + c_idx] += read_D(fefc);
                    }}
                }}
            }};
            if constexpr (kIsCompact) {{
                if (lane < ncdof && my_dof0 >= 0) scatter_m_row(lane, my_dof0);
                if ((lane + 32) < ncdof && my_dof1 >= 0) scatter_m_row(lane + 32, my_dof1);
            }} else {{
                if (has0) scatter_m_row(lane, lane);
                if (has1) scatter_m_row(lane + 32, lane + 32);
            }}
            ps_wave_barrier();

            // Sparse elliptic JTDACJ into H_tri
            const wp::int32* __restrict__ adr_w = args.efc_jtdaj_adr + uw * static_cast<size_t>(args.s0_jtdaj_adr);
            const wp::int32* __restrict__ nrow_w = args.efc_jtdaj_nrow + uw * static_cast<size_t>(args.s0_jtdaj_nrow);
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const int nblock = args.efc_jtdaj_nblock[w];

            for (int grp = 0; grp < nblock; ++grp) {{
                const int head_row = adr_w[grp];
                const int block_rows = nrow_w[grp];
                const int head_adr = rowadr_w[head_row];
                const int support = rownnz_w[head_row];
                const int n_entries = (support * (support + 1)) >> 1;
                const bool is_cone = (state_w[head_row] == kStCone);

                if (is_cone) {{
                    const int conid = eid_w[head_row];
                    const int condim = (kMaxCondim == 3) ? 3 : args.contact_dim[conid];
                    const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                    const float d0 = read_D(head_row);
                    const float mu = fric[0] * impratio_invsqrt;
                    const float mu2 = mu * mu;
                    const float dm = ps_safe_div(d0, mu2 * (1.0f + mu2));
                    if (dm != 0.0f) {{
                        const float n_val = read_ja(head_row) * mu;
                        float uhat[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                        float sc[6] = {{mu, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                        int radr[6] = {{head_adr, head_adr, head_adr, head_adr, head_adr, head_adr}};
                        float tt = 0.0f;
#pragma unroll
                        for (int d = 1; d < kMaxCondim; ++d) {{
                            if (d < condim && d < block_rows) {{
                                const float fsc = fric[d - 1];
                                const float uj = read_ja(head_row + d) * fsc;
                                uhat[d] = uj;
                                sc[d] = fsc;
                                radr[d] = head_adr + d * support;
                                tt += uj * uj;
                            }}
                        }}
                        const float inv_t = (tt > (kMjMinval * kMjMinval)) ? rsqrtf(tt) : (1.0f / kMjMinval);
#pragma unroll
                        for (int d = 1; d < kMaxCondim; ++d) {{
                            if (d < condim) uhat[d] *= inv_t;
                        }}
                        const float mu_n_over_t = mu * n_val * inv_t;
                        const float tangent_diag = mu2 - mu_n_over_t;

                        if (support <= 32) {{
                            const int d_lane = (lane < support)
                                ? (kIsCompact ? read_dof_cdof(colind_w[head_adr + lane]) : colind_w[head_adr + lane])
                                : -1;
                            const float z0_l = (lane < support) ? (sc[0] * J_w[radr[0] + lane]) : 0.0f;
                            if (condim == 3) {{
                                const float z1_l = (lane < support) ? (sc[1] * J_w[radr[1] + lane]) : 0.0f;
                                const float z2_l = (lane < support) ? (sc[2] * J_w[radr[2] + lane]) : 0.0f;
                                const float p_l = uhat[1] * z1_l + uhat[2] * z2_l;
                                const float a_l = z0_l - mu * p_l;
                                const float q_l = -uhat[2] * z1_l + uhat[1] * z2_l;
                                for (int base = 0; base < n_entries; base += 32) {{
                                    const int entry = base + lane;
                                    const int clamped = (entry < n_entries) ? entry : 0;
                                    const int bc = wp::hip_inc_tri_c(clamped);
                                    const int br = clamped - ((bc * (bc + 1)) >> 1);
                                    const float a1 = __shfl(a_l, br, 32);
                                    const float a2 = __shfl(a_l, bc, 32);
                                    const float q1 = __shfl(q_l, br, 32);
                                    const float q2 = __shfl(q_l, bc, 32);
                                    const int dr = __shfl(d_lane, br, 32);
                                    const int dc = __shfl(d_lane, bc, 32);
                                    const float hval = dm * (a1 * a2 + tangent_diag * (q1 * q2));
                                    if (entry < n_entries && hval != 0.0f) {{
                                        if (!kIsCompact || (dr >= 0 && dc >= 0 && dr < ncdof && dc < ncdof)) {{
                                            const int r = (dr < dc) ? dr : dc;
                                            const int c = (dr < dc) ? dc : dr;
                                            H_tri[((c * (c + 1)) >> 1) + r] += hval;
                                        }}
                                    }}
                                }}
                            }} else {{
                                float zd_l[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                                float p_l = 0.0f;
#pragma unroll
                                for (int d = 1; d < kMaxCondim; ++d) {{
                                    if (d < condim) {{
                                        const float zv = (lane < support) ? (sc[d] * J_w[radr[d] + lane]) : 0.0f;
                                        zd_l[d - 1] = zv;
                                        p_l += uhat[d] * zv;
                                    }}
                                }}
                                for (int base = 0; base < n_entries; base += 32) {{
                                    const int entry = base + lane;
                                    const int clamped = (entry < n_entries) ? entry : 0;
                                    const int bc = wp::hip_inc_tri_c(clamped);
                                    const int br = clamped - ((bc * (bc + 1)) >> 1);
                                    const float z01 = __shfl(z0_l, br, 32);
                                    const float z02 = __shfl(z0_l, bc, 32);
                                    const float p1 = __shfl(p_l, br, 32);
                                    const float p2 = __shfl(p_l, bc, 32);
                                    float tdot = 0.0f;
#pragma unroll
                                    for (int d = 1; d < kMaxCondim; ++d) {{
                                        if (d < condim) {{
                                            tdot += __shfl(zd_l[d - 1], br, 32) * __shfl(zd_l[d - 1], bc, 32);
                                        }}
                                    }}
                                    const int dr = __shfl(d_lane, br, 32);
                                    const int dc = __shfl(d_lane, bc, 32);
                                    const float hval = dm * (
                                        z01 * z02 - mu * (z01 * p2 + z02 * p1)
                                        + mu_n_over_t * p1 * p2 + tangent_diag * tdot);
                                    if (entry < n_entries && hval != 0.0f) {{
                                        if (!kIsCompact || (dr >= 0 && dc >= 0 && dr < ncdof && dc < ncdof)) {{
                                            const int r = (dr < dc) ? dr : dc;
                                            const int c = (dr < dc) ? dc : dr;
                                            H_tri[((c * (c + 1)) >> 1) + r] += hval;
                                        }}
                                    }}
                                }}
                            }}
                        }} else {{
                            for (int entry = lane; entry < n_entries; entry += 32) {{
                                const int bc = ps_tri_col(entry);
                                const int br = entry - ((bc * (bc + 1)) >> 1);
                                const float z01 = sc[0] * J_w[radr[0] + br];
                                const float z02 = sc[0] * J_w[radr[0] + bc];
                                float p1 = 0.0f, p2 = 0.0f, tdot = 0.0f;
#pragma unroll
                                for (int d = 1; d < kMaxCondim; ++d) {{
                                    if (d < condim) {{
                                        const float z1 = sc[d] * J_w[radr[d] + br];
                                        const float z2 = sc[d] * J_w[radr[d] + bc];
                                        p1 += uhat[d] * z1;
                                        p2 += uhat[d] * z2;
                                        tdot += z1 * z2;
                                    }}
                                }}
                                const float hval = dm * (
                                    z01 * z02 - mu * (z01 * p2 + z02 * p1)
                                    + mu_n_over_t * p1 * p2 + tangent_diag * tdot);
                                if (hval != 0.0f) {{
                                    const int dr = kIsCompact ? read_dof_cdof(colind_w[head_adr + br]) : colind_w[head_adr + br];
                                    const int dc = kIsCompact ? read_dof_cdof(colind_w[head_adr + bc]) : colind_w[head_adr + bc];
                                    if (!kIsCompact || (dr >= 0 && dc >= 0 && dr < ncdof && dc < ncdof)) {{
                                        const int r = (dr < dc) ? dr : dc;
                                        const int c = (dr < dc) ? dc : dr;
                                        H_tri[((c * (c + 1)) >> 1) + r] += hval;
                                    }}
                                }}
                            }}
                        }}
                    }}
                }} else {{
                    int qr0 = 0, qr1 = 0, qr2 = 0, qr3 = 0, qr4 = 0, qr5 = 0;
                    float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f, qd4 = 0.0f, qd5 = 0.0f;
                    int n_q = 0;
                    bool overflow_q = false;
                    for (int m = 0; m < block_rows; ++m) {{
                        const int mrow = head_row + m;
                        if (state_w[mrow] == kStQuad) {{
                            const float dm_v = read_D(mrow);
                            if (dm_v != 0.0f) {{
                                if (n_q == 0) {{ qr0 = rowadr_w[mrow]; qd0 = dm_v; ++n_q; }}
                                else if (n_q == 1) {{ qr1 = rowadr_w[mrow]; qd1 = dm_v; ++n_q; }}
                                else if (n_q == 2) {{ qr2 = rowadr_w[mrow]; qd2 = dm_v; ++n_q; }}
                                else if (n_q == 3) {{ qr3 = rowadr_w[mrow]; qd3 = dm_v; ++n_q; }}
                                else if (n_q == 4) {{ qr4 = rowadr_w[mrow]; qd4 = dm_v; ++n_q; }}
                                else if (n_q == 5) {{ qr5 = rowadr_w[mrow]; qd5 = dm_v; ++n_q; }}
                                else {{ overflow_q = true; }}
                            }}
                        }}
                    }}
                    if (n_q == 0) continue;
                    if (support == 1 && !overflow_q) {{
                        if (lane == 0) {{
                            const int d0_c = kIsCompact ? read_dof_cdof(colind_w[head_adr]) : colind_w[head_adr];
                            if (!kIsCompact || (d0_c >= 0 && d0_c < ncdof)) {{
                                float j0 = J_w[qr0];
                                float hval = qd0 * j0 * j0;
                                if (n_q > 1) {{ float j1 = J_w[qr1]; hval += qd1 * j1 * j1; }}
                                if (n_q > 2) {{ float j2 = J_w[qr2]; hval += qd2 * j2 * j2; }}
                                if (n_q > 3) {{ float j3 = J_w[qr3]; hval += qd3 * j3 * j3; }}
                                if (n_q > 4) {{ float j4 = J_w[qr4]; hval += qd4 * j4 * j4; }}
                                if (n_q > 5) {{ float j5 = J_w[qr5]; hval += qd5 * j5 * j5; }}
                                if (hval != 0.0f) H_tri[((d0_c * (d0_c + 1)) >> 1) + d0_c] += hval;
                            }}
                        }}
                    }} else if (support <= 32 && !overflow_q) {{
                        const int d_lane = (lane < support)
                            ? (kIsCompact ? read_dof_cdof(colind_w[head_adr + lane]) : colind_w[head_adr + lane])
                            : -1;
                        const float qj0 = (lane < support) ? J_w[qr0 + lane] : 0.0f;
                        const float qj1 = (n_q > 1 && lane < support) ? J_w[qr1 + lane] : 0.0f;
                        const float qj2 = (n_q > 2 && lane < support) ? J_w[qr2 + lane] : 0.0f;
                        const float qj3 = (n_q > 3 && lane < support) ? J_w[qr3 + lane] : 0.0f;
                        const float qj4 = (n_q > 4 && lane < support) ? J_w[qr4 + lane] : 0.0f;
                        const float qj5 = (n_q > 5 && lane < support) ? J_w[qr5 + lane] : 0.0f;
                        for (int base = 0; base < n_entries; base += 32) {{
                            const int entry = base + lane;
                            const int clamped = (entry < n_entries) ? entry : 0;
                            const int bc = wp::hip_inc_tri_c(clamped);
                            const int br = clamped - ((bc * (bc + 1)) >> 1);
                            float hval = qd0 * __shfl(qj0, br, 32) * __shfl(qj0, bc, 32);
                            if (n_q > 1) hval += qd1 * __shfl(qj1, br, 32) * __shfl(qj1, bc, 32);
                            if (n_q > 2) hval += qd2 * __shfl(qj2, br, 32) * __shfl(qj2, bc, 32);
                            if (n_q > 3) hval += qd3 * __shfl(qj3, br, 32) * __shfl(qj3, bc, 32);
                            if (n_q > 4) hval += qd4 * __shfl(qj4, br, 32) * __shfl(qj4, bc, 32);
                            if (n_q > 5) hval += qd5 * __shfl(qj5, br, 32) * __shfl(qj5, bc, 32);
                            const int dr = __shfl(d_lane, br, 32);
                            const int dc = __shfl(d_lane, bc, 32);
                            if (entry < n_entries && hval != 0.0f) {{
                                if (!kIsCompact || (dr >= 0 && dc >= 0 && dr < ncdof && dc < ncdof)) {{
                                    const int r = (dr < dc) ? dr : dc;
                                    const int c = (dr < dc) ? dc : dr;
                                    H_tri[((c * (c + 1)) >> 1) + r] += hval;
                                }}
                            }}
                        }}
                    }} else {{
                        for (int entry = lane; entry < n_entries; entry += 32) {{
                            const int bc = ps_tri_col(entry);
                            const int br = entry - ((bc * (bc + 1)) >> 1);
                            float hval = 0.0f;
                            for (int m = 0; m < block_rows; ++m) {{
                                const int mrow = head_row + m;
                                if (state_w[mrow] == kStQuad) {{
                                    const int madr = rowadr_w[mrow];
                                    hval += J_w[madr + br] * read_D(mrow) * J_w[madr + bc];
                                }}
                            }}
                            if (hval != 0.0f) {{
                                const int dr = kIsCompact ? read_dof_cdof(colind_w[head_adr + br]) : colind_w[head_adr + br];
                                const int dc = kIsCompact ? read_dof_cdof(colind_w[head_adr + bc]) : colind_w[head_adr + bc];
                                if (!kIsCompact || (dr >= 0 && dc >= 0 && dr < ncdof && dc < ncdof)) {{
                                    const int r = (dr < dc) ? dr : dc;
                                    const int c = (dr < dc) ? dc : dr;
                                    H_tri[((c * (c + 1)) >> 1) + r] += hval;
                                }}
                            }}
                        }}
                    }}
                }}
            }}
            ps_wave_barrier();
        }} else {{
            // Dense H init: zero H_tri, scatter CSR M upper triangle + padded identity.
            for (int e = lane; e < kTriEntries; e += 32) H_tri[e] = 0.0f;
            ps_wave_barrier();
            const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
            for (int ec = lane; ec < args.nC; ec += 32) {{
                const int r = args.M_colind[ec];
                const int c = args.M_hinit_i[ec];
                H_tri[((c * (c + 1)) >> 1) + r] = M_w[ec];
            }}
            ps_wave_barrier();

            // Dense elliptic J^T D_eff J directly into H_tri!
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const size_t s1_J = static_cast<size_t>(args.s1_J);

            if constexpr (kNv <= 32) {{
                int q_b = 0;
                unsigned int q_nz_mask = 0u;
                float q_d[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                float q_j[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                auto flush_quad_batch = [&]() {{
                    if (q_b == 0) return;
                    const int n_nz = __popc(q_nz_mask);
                    if (n_nz > 0) {{
                        int* __restrict__ lds_dofs = reinterpret_cast<int*>(lds_buf_w);
                        if ((q_nz_mask >> lane) & 1u) lds_dofs[__popc(q_nz_mask & lower_mask)] = lane;
                        ps_wave_barrier();
                        const int d_lane = (lane < n_nz) ? lds_dofs[lane] : 0;
                        const int n_tri_nz = (n_nz * (n_nz + 1)) >> 1;
                        for (int base = 0; base < n_tri_nz; base += 32) {{
                            const int entry = base + lane;
                            const int clamped = (entry < n_tri_nz) ? entry : 0;
                            const int bc = wp::hip_inc_tri_c(clamped);
                            const int br = clamped - ((bc * (bc + 1)) >> 1);
                            const int row = __shfl(d_lane, br, 32);
                            const int col = __shfl(d_lane, bc, 32);
                            float delta = q_d[0] * __shfl(q_j[0], row, 32) * __shfl(q_j[0], col, 32);
                            if (q_b > 1) delta += q_d[1] * __shfl(q_j[1], row, 32) * __shfl(q_j[1], col, 32);
                            if (q_b > 2) delta += q_d[2] * __shfl(q_j[2], row, 32) * __shfl(q_j[2], col, 32);
                            if (q_b > 3) delta += q_d[3] * __shfl(q_j[3], row, 32) * __shfl(q_j[3], col, 32);
                            if (q_b > 4) delta += q_d[4] * __shfl(q_j[4], row, 32) * __shfl(q_j[4], col, 32);
                            if (q_b > 5) delta += q_d[5] * __shfl(q_j[5], row, 32) * __shfl(q_j[5], col, 32);
                            if (q_b > 6) delta += q_d[6] * __shfl(q_j[6], row, 32) * __shfl(q_j[6], col, 32);
                            if (q_b > 7) delta += q_d[7] * __shfl(q_j[7], row, 32) * __shfl(q_j[7], col, 32);
                            if (entry < n_tri_nz && delta != 0.0f) {{
                                H_tri[((col * (col + 1)) >> 1) + row] += delta;
                            }}
                        }}
                    }}
                    q_b = 0;
                    q_nz_mask = 0u;
                }};

                for (int base = 0; base < nefc; base += 32) {{
                    const int chunk = (nefc - base < 32) ? (nefc - base) : 32;
                    const int my_st = (lane < chunk) ? state_w[base + lane] : kStSat;
                    unsigned int act = static_cast<unsigned int>(__ballot(my_st != kStSat));
                    while (act != 0u) {{
                        const int off = __ffs(act) - 1;
                        act &= (act - 1u);
                        const int efcid = base + off;
                        const int st = __builtin_amdgcn_readlane(my_st, off);
                        if (st == kStQuad) {{
                            const float j_l = has0 ? J_w[static_cast<size_t>(efcid) * s1_J + lane] : 0.0f;
                            const float f_val = force_w[efcid];
                            if (has0) qf0 += j_l * f_val;
                            const float d = read_D(efcid);
                            if (d != 0.0f) {{
                                const unsigned int rmask = __ballot(j_l != 0.0f);
                                const int rcnt = __popc(rmask);
                                if (rcnt == 1) {{
                                    if (j_l != 0.0f) H_tri[((lane * (lane + 1)) >> 1) + lane] += d * j_l * j_l;
                                }} else if (rcnt > 1) {{
                                    q_d[q_b] = d;
                                    q_j[q_b] = j_l;
                                    q_nz_mask |= rmask;
                                    ++q_b;
                                    if (q_b == 8) flush_quad_batch();
                                }}
                            }}
                        }} else if (st == kStCone) {{
                            const int conid = eid_w[efcid];
                            const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                            if (efcid != efcid0) continue;
                            const int dim = args.contact_dim[conid];
                            const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                            const float d0 = read_D(efcid0);
                            const float mu = fric[0] * impratio_invsqrt;
                            const float mu2 = mu * mu;
                            const float dm = ps_safe_div(d0, mu2 * (1.0f + mu2));
                            if (dm == 0.0f) continue;

                            const float n_val = read_ja(efcid0) * mu;
                            float uhat[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                            int rows[6] = {{efcid0, efcid0, efcid0, efcid0, efcid0, efcid0}};
                            float tt = 0.0f;
#pragma unroll
                            for (int d = 1; d < kMaxCondim; ++d) {{
                                if (d < dim) {{
                                    const int r_d = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + d];
                                    rows[d] = r_d;
                                    if (r_d >= 0 && r_d < nefc) {{
                                        const float uj = read_ja(r_d) * fric[d - 1];
                                        uhat[d] = uj;
                                        tt += uj * uj;
                                    }}
                                }}
                            }}
                            const float inv_t = (tt > (kMjMinval * kMjMinval)) ? rsqrtf(tt) : (1.0f / kMjMinval);
#pragma unroll
                            for (int d = 1; d < kMaxCondim; ++d) {{
                                if (d < dim) uhat[d] *= inv_t;
                            }}
                            const float mu_n_over_t = mu * n_val * inv_t;
                            const float tangent_diag = mu2 - mu_n_over_t;

                            const float j0_l = has0 ? J_w[static_cast<size_t>(efcid0) * s1_J + lane] : 0.0f;
                            if (has0) qf0 += j0_l * force_w[efcid0];
                            const float z0 = mu * j0_l;
                            bool any_nz = (z0 != 0.0f);
                            float zd[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                            float proj = 0.0f;
#pragma unroll
                            for (int d = 1; d < kMaxCondim; ++d) {{
                                if (d < dim && rows[d] >= 0 && rows[d] < nefc) {{
                                    const float jd_l = has0 ? J_w[static_cast<size_t>(rows[d]) * s1_J + lane] : 0.0f;
                                    if (has0) qf0 += jd_l * force_w[rows[d]];
                                    const float v = fric[d - 1] * jd_l;
                                    zd[d - 1] = v;
                                    proj += uhat[d] * v;
                                    if (v != 0.0f) any_nz = true;
                                }}
                            }}
                            const unsigned int nz_mask = __ballot(any_nz);
                            const int n_nz = __popc(nz_mask);
                            if (n_nz > 0) {{
                                int* __restrict__ lds_dofs = reinterpret_cast<int*>(lds_buf_w);
                                if (any_nz) lds_dofs[__popc(nz_mask & lower_mask)] = lane;
                                ps_wave_barrier();
                                const int d_lane = (lane < n_nz) ? lds_dofs[lane] : 0;
                                const int n_tri_nz = (n_nz * (n_nz + 1)) >> 1;
                                for (int b2 = 0; b2 < n_tri_nz; b2 += 32) {{
                                    const int entry = b2 + lane;
                                    const int clamped = (entry < n_tri_nz) ? entry : 0;
                                    const int bc = wp::hip_inc_tri_c(clamped);
                                    const int br = clamped - ((bc * (bc + 1)) >> 1);
                                    const int row = __shfl(d_lane, br, 32);
                                    const int col = __shfl(d_lane, bc, 32);
                                    const float z0_r = __shfl(z0, row, 32);
                                    const float z0_c = __shfl(z0, col, 32);
                                    const float p_r = __shfl(proj, row, 32);
                                    const float p_c = __shfl(proj, col, 32);
                                    float tdot = 0.0f;
#pragma unroll
                                    for (int d = 1; d < kMaxCondim; ++d) {{
                                        if (d < dim) {{
                                            tdot += __shfl(zd[d - 1], row, 32) * __shfl(zd[d - 1], col, 32);
                                        }}
                                    }}
                                    const float hval = dm * (
                                        z0_r * z0_c - mu * (z0_r * p_c + z0_c * p_r)
                                        + mu_n_over_t * p_r * p_c + tangent_diag * tdot);
                                    if (entry < n_tri_nz && hval != 0.0f) {{
                                        H_tri[((col * (col + 1)) >> 1) + row] += hval;
                                    }}
                                }}
                            }}
                        }} else {{
                            const float f_val = force_w[efcid];
                            if (f_val != 0.0f && has0) qf0 += J_w[static_cast<size_t>(efcid) * s1_J + lane] * f_val;
                        }}
                    }}
                }}
                flush_quad_batch();
                {{
                    const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
                    float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
                    float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                    if (has0) {{
                        qfrc_w[lane] = qf0;
                        g0 = (ma0 - qs_w[lane]) - qf0;
                        grad_w[lane] = g0;
                    }}
                    grad_dot = ps_wave_sum_f32(has0 ? (g0 * g0) : 0.0f);
                }}
            }} else {{
                for (int efcid = 0; efcid < nefc; ++efcid) {{
                    const int st = state_w[efcid];
                    if (st == kStQuad) {{
                        const float d = read_D(efcid);
                        if (d == 0.0f) continue;
                        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                        if (has0) lds_buf_w[lane] = J_row[lane];
                        if (has1) lds_buf_w[lane + 32] = J_row[lane + 32];
                        ps_wave_barrier();
                        for (int entry = lane; entry < kTriNv; entry += 32) {{
                            const int col = ps_tri_col(entry);
                            const int row = entry - ((col * (col + 1)) >> 1);
                            const float delta = d * lds_buf_w[row] * lds_buf_w[col];
                            if (delta != 0.0f) H_tri[entry] += delta;
                        }}
                        ps_wave_barrier();
                    }} else if (st == kStCone) {{
                        const int conid = eid_w[efcid];
                        const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                        if (efcid != efcid0) continue;
                        const int dim = args.contact_dim[conid];
                        const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                        const float d0 = read_D(efcid0);
                        const float mu = fric[0] * impratio_invsqrt;
                        const float mu2 = mu * mu;
                        const float dm = ps_safe_div(d0, mu2 * (1.0f + mu2));
                        if (dm == 0.0f) continue;
                        const float n_val = read_ja(efcid0) * mu;
                        float uhat[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                        int rows[6] = {{efcid0, efcid0, efcid0, efcid0, efcid0, efcid0}};
                        float tt = 0.0f;
                        for (int d = 1; d < dim; ++d) {{
                            const int r_d = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + d];
                            rows[d] = r_d;
                            if (r_d >= 0 && r_d < nefc) {{
                                const float uj = read_ja(r_d) * fric[d - 1];
                                uhat[d] = uj;
                                tt += uj * uj;
                            }}
                        }}
                        const float inv_t = (tt > (kMjMinval * kMjMinval)) ? rsqrtf(tt) : (1.0f / kMjMinval);
                        for (int d = 1; d < dim; ++d) uhat[d] *= inv_t;
                        const float mu_n_over_t = mu * n_val * inv_t;
                        const float tangent_diag = mu2 - mu_n_over_t;
                        for (int entry = lane; entry < kTriNv; entry += 32) {{
                            const int col = ps_tri_col(entry);
                            const int row = entry - ((col * (col + 1)) >> 1);
                            const float z0_r = mu * J_w[static_cast<size_t>(efcid0) * s1_J + row];
                            const float z0_c = mu * J_w[static_cast<size_t>(efcid0) * s1_J + col];
                            float p_r = 0.0f, p_c = 0.0f, tdot = 0.0f;
                            for (int d = 1; d < dim; ++d) {{
                                if (rows[d] >= 0 && rows[d] < nefc) {{
                                    const float z_r = fric[d - 1] * J_w[static_cast<size_t>(rows[d]) * s1_J + row];
                                    const float z_c = fric[d - 1] * J_w[static_cast<size_t>(rows[d]) * s1_J + col];
                                    p_r += uhat[d] * z_r;
                                    p_c += uhat[d] * z_c;
                                    tdot += z_r * z_c;
                                }}
                            }}
                            const float hval = dm * (
                                z0_r * z0_c - mu * (z0_r * p_c + z0_c * p_r)
                                + mu_n_over_t * p_r * p_c + tangent_diag * tdot);
                            if (hval != 0.0f) H_tri[entry] += hval;
                        }}
                    }}
                }}
            }}
            ps_wave_barrier();
        }}

        // -------------------------------------------------------------------
        // Stage 5: Cholesky solve directly from H_tri in LDS!
        // -------------------------------------------------------------------
        float sol0 = g0;
        float sol1 = g1;
        if constexpr (kNv > 48 || kIsCompact) {{
            const int n_act = kIsCompact ? ncdof : kNv;
            const int base0 = (lane * (lane + 1)) >> 1;
            if (n_act <= 32) {{
                sol0 = (lane < n_act) ? g0 : 0.0f;
                sol1 = 0.0f;
                float inv_d0 = 1.0f;
                auto factor_col_32 = [&](int k, float vk0, float& lik0) {{
                    const float diag_val = ps_readlane_f32(vk0, k);
                    const float inv_d = (diag_val > 0.0f) ? rsqrtf(diag_val) : 0.0f;
                    const float solve_inv_d = (diag_val > 0.0f) ? inv_d : 1.0f;
                    // Only subdiagonal elements are read back from H_tri.
                    const float piv = ps_readlane_f32(sol0, k) * solve_inv_d;
                    if (lane == k) {{
                        inv_d0 = solve_inv_d;
                        sol0 = piv;
                    }}
                    lik0 = 0.0f;
                    if (lane > k && lane < n_act) {{
                        lik0 = vk0 * inv_d;
                        H_tri[base0 + k] = lik0;
                        sol0 -= lik0 * piv;
                    }}
                }};
                int k0 = 0;
                for (; k0 + 4 <= n_act; k0 += 4) {{
                    const int base_k0 = (k0 * (k0 + 1)) >> 1;
                    const int base_k1 = base_k0 + k0 + 1;
                    const int base_k2 = base_k1 + k0 + 2;
                    const int base_k3 = base_k2 + k0 + 3;
                    float v0_0 = (lane >= k0 && lane < n_act) ? H_tri[base0 + k0] : 0.0f;
                    float v0_1 = (lane >= k0 + 1 && lane < n_act) ? H_tri[base0 + k0 + 1] : 0.0f;
                    float v0_2 = (lane >= k0 + 2 && lane < n_act) ? H_tri[base0 + k0 + 2] : 0.0f;
                    float v0_3 = (lane >= k0 + 3 && lane < n_act) ? H_tri[base0 + k0 + 3] : 0.0f;
                    const bool active0 = (lane >= k0 && lane < n_act);
                    for (int p = 0; p < k0; ++p) {{
                        const float lk0 = H_tri[base_k0 + p];
                        const float lk1 = H_tri[base_k1 + p];
                        const float lk2 = H_tri[base_k2 + p];
                        const float lk3 = H_tri[base_k3 + p];
                        if (lk0 == 0.0f && lk1 == 0.0f && lk2 == 0.0f && lk3 == 0.0f) continue;
                        if (active0) {{
                            const float h0 = H_tri[base0 + p];
                            v0_0 -= h0 * lk0;
                            v0_1 -= h0 * lk1;
                            v0_2 -= h0 * lk2;
                            v0_3 -= h0 * lk3;
                        }}
                    }}
                    float l0, l1, l2, l3;
                    factor_col_32(k0, v0_0, l0);
                    v0_1 -= l0 * ps_readlane_f32(l0, k0 + 1);
                    v0_2 -= l0 * ps_readlane_f32(l0, k0 + 2);
                    v0_3 -= l0 * ps_readlane_f32(l0, k0 + 3);
                    factor_col_32(k0 + 1, v0_1, l1);
                    v0_2 -= l1 * ps_readlane_f32(l1, k0 + 2);
                    v0_3 -= l1 * ps_readlane_f32(l1, k0 + 3);
                    factor_col_32(k0 + 2, v0_2, l2);
                    v0_3 -= l2 * ps_readlane_f32(l2, k0 + 3);
                    factor_col_32(k0 + 3, v0_3, l3);
                    ps_wave_barrier();
                }}
                for (int k = k0; k < n_act; ++k) {{
                    const int base_k = (k * (k + 1)) >> 1;
                    float v0 = (lane >= k && lane < n_act) ? H_tri[base0 + k] : 0.0f;
                    for (int p = 0; p < k; ++p) {{
                        const float l_kp = H_tri[base_k + p];
                        if (l_kp == 0.0f) continue;
                        if (lane >= k && lane < n_act) v0 -= H_tri[base0 + p] * l_kp;
                    }}
                    float lk0;
                    factor_col_32(k, v0, lk0);
                    ps_wave_barrier();
                }}
                for (int i = n_act - 1; i >= 0; --i) {{
                    if (lane == i) sol0 *= inv_d0;
                    const float xi = ps_readlane_f32(sol0, i);
                    if (xi == 0.0f) continue;
                    const int base_i = (i * (i + 1)) >> 1;
                    if (lane < i) sol0 -= H_tri[base_i + lane] * xi;
                }}
                const float ss0 = (lane < n_act) ? (sol0 * sol0) : 0.0f;
                const float gs0 = (lane < n_act) ? (g0 * sol0) : 0.0f;
                search_dot = ps_wave_sum_f32(ss0);
                ndec = ps_wave_sum_f32(gs0);
            }} else {{
                sol0 = g0;
                sol1 = ((lane + 32) < n_act) ? g1 : 0.0f;
                const int base1 = ((lane + 32) * (lane + 33)) >> 1;
                float inv_d0 = 1.0f;
                float inv_d1 = 1.0f;
                auto shfl_64 = [&](float a0, float a1, int idx) -> float {{
                    return (idx < 32) ? ps_readlane_f32(a0, idx) : ps_readlane_f32(a1, idx - 32);
                }};
                auto factor_col_64 = [&](int k, float vk0, float vk1, float& lik0, float& lik1) {{
                    const float diag_val = shfl_64(vk0, vk1, k);
                    const float inv_d = (diag_val > 0.0f) ? rsqrtf(diag_val) : 0.0f;
                    const float solve_inv_d = (diag_val > 0.0f) ? inv_d : 1.0f;
                    // Only subdiagonal elements are read back from H_tri.
                    const float piv = shfl_64(sol0, sol1, k) * solve_inv_d;
                    if (k < 32) {{
                        if (lane == k) {{
                            inv_d0 = solve_inv_d;
                            sol0 = piv;
                        }}
                    }} else {{
                        if (lane == k - 32) {{
                            inv_d1 = solve_inv_d;
                            sol1 = piv;
                        }}
                    }}
                    lik0 = 0.0f;
                    if (lane > k) {{
                        lik0 = vk0 * inv_d;
                        H_tri[base0 + k] = lik0;
                        sol0 -= lik0 * piv;
                    }}
                    lik1 = 0.0f;
                    if ((lane + 32) > k && (lane + 32) < n_act) {{
                        lik1 = vk1 * inv_d;
                        H_tri[base1 + k] = lik1;
                        sol1 -= lik1 * piv;
                    }}
                }};
                int k0 = 0;
                for (; k0 + 4 <= n_act; k0 += 4) {{
                    const int base_k0 = (k0 * (k0 + 1)) >> 1;
                    const int base_k1 = base_k0 + k0 + 1;
                    const int base_k2 = base_k1 + k0 + 2;
                    const int base_k3 = base_k2 + k0 + 3;
                    float v0_0 = (lane >= k0) ? H_tri[base0 + k0] : 0.0f;
                    float v0_1 = (lane >= k0 + 1) ? H_tri[base0 + k0 + 1] : 0.0f;
                    float v0_2 = (lane >= k0 + 2) ? H_tri[base0 + k0 + 2] : 0.0f;
                    float v0_3 = (lane >= k0 + 3) ? H_tri[base0 + k0 + 3] : 0.0f;
                    float v1_0 = ((lane + 32) >= k0 && (lane + 32) < n_act) ? H_tri[base1 + k0] : 0.0f;
                    float v1_1 = ((lane + 32) >= k0 + 1 && (lane + 32) < n_act) ? H_tri[base1 + k0 + 1] : 0.0f;
                    float v1_2 = ((lane + 32) >= k0 + 2 && (lane + 32) < n_act) ? H_tri[base1 + k0 + 2] : 0.0f;
                    float v1_3 = ((lane + 32) >= k0 + 3 && (lane + 32) < n_act) ? H_tri[base1 + k0 + 3] : 0.0f;
                    const bool active0 = (k0 < 32) && (lane >= k0);
                    const bool active1 = ((lane + 32) >= k0 && (lane + 32) < n_act);
                    for (int p = 0; p < k0; ++p) {{
                        const float lk0 = H_tri[base_k0 + p];
                        const float lk1 = H_tri[base_k1 + p];
                        const float lk2 = H_tri[base_k2 + p];
                        const float lk3 = H_tri[base_k3 + p];
                        if (lk0 == 0.0f && lk1 == 0.0f && lk2 == 0.0f && lk3 == 0.0f) continue;
                        if (active0) {{
                            const float h0 = H_tri[base0 + p];
                            v0_0 -= h0 * lk0;
                            v0_1 -= h0 * lk1;
                            v0_2 -= h0 * lk2;
                            v0_3 -= h0 * lk3;
                        }}
                        if (active1) {{
                            const float h1 = H_tri[base1 + p];
                            v1_0 -= h1 * lk0;
                            v1_1 -= h1 * lk1;
                            v1_2 -= h1 * lk2;
                            v1_3 -= h1 * lk3;
                        }}
                    }}
                    float l0_0, l0_1, l1_0, l1_1, l2_0, l2_1, l3_0, l3_1;
                    factor_col_64(k0, v0_0, v1_0, l0_0, l0_1);
                    const float l0_k1 = shfl_64(l0_0, l0_1, k0 + 1);
                    const float l0_k2 = shfl_64(l0_0, l0_1, k0 + 2);
                    const float l0_k3 = shfl_64(l0_0, l0_1, k0 + 3);
                    v0_1 -= l0_0 * l0_k1; v0_2 -= l0_0 * l0_k2; v0_3 -= l0_0 * l0_k3;
                    v1_1 -= l0_1 * l0_k1; v1_2 -= l0_1 * l0_k2; v1_3 -= l0_1 * l0_k3;
                    factor_col_64(k0 + 1, v0_1, v1_1, l1_0, l1_1);
                    const float l1_k2 = shfl_64(l1_0, l1_1, k0 + 2);
                    const float l1_k3 = shfl_64(l1_0, l1_1, k0 + 3);
                    v0_2 -= l1_0 * l1_k2; v0_3 -= l1_0 * l1_k3;
                    v1_2 -= l1_1 * l1_k2; v1_3 -= l1_1 * l1_k3;
                    factor_col_64(k0 + 2, v0_2, v1_2, l2_0, l2_1);
                    const float l2_k3 = shfl_64(l2_0, l2_1, k0 + 3);
                    v0_3 -= l2_0 * l2_k3;
                    v1_3 -= l2_1 * l2_k3;
                    factor_col_64(k0 + 3, v0_3, v1_3, l3_0, l3_1);
                    ps_wave_barrier();
                }}
                for (int k = k0; k < n_act; ++k) {{
                    const int base_k = (k * (k + 1)) >> 1;
                    float v0 = (lane >= k) ? H_tri[base0 + k] : 0.0f;
                    float v1 = ((lane + 32) >= k && (lane + 32) < n_act) ? H_tri[base1 + k] : 0.0f;
                    for (int p = 0; p < k; ++p) {{
                        const float l_kp = H_tri[base_k + p];
                        if (l_kp == 0.0f) continue;
                        if (lane >= k) v0 -= H_tri[base0 + p] * l_kp;
                        if ((lane + 32) >= k && (lane + 32) < n_act) v1 -= H_tri[base1 + p] * l_kp;
                    }}
                    float lk0, lk1;
                    factor_col_64(k, v0, v1, lk0, lk1);
                    ps_wave_barrier();
                }}
                for (int i = n_act - 1; i >= 32; --i) {{
                    if (lane == i - 32) sol1 *= inv_d1;
                    const float xi = ps_readlane_f32(sol1, i - 32);
                    if (xi == 0.0f) continue;
                    const int base_i = (i * (i + 1)) >> 1;
                    sol0 -= H_tri[base_i + lane] * xi;
                    if ((lane + 32) < i) sol1 -= H_tri[base_i + lane + 32] * xi;
                }}
                for (int i = 31; i >= 0; --i) {{
                    if (lane == i) sol0 *= inv_d0;
                    const float xi = ps_readlane_f32(sol0, i);
                    if (xi == 0.0f) continue;
                    const int base_i = (i * (i + 1)) >> 1;
                    if (lane < i) sol0 -= H_tri[base_i + lane] * xi;
                }}
                const float ss0 = sol0 * sol0;
                const float gs0 = g0 * sol0;
                const float ss1 = ((lane + 32) < n_act) ? (sol1 * sol1) : 0.0f;
                const float gs1 = ((lane + 32) < n_act) ? (g1 * sol1) : 0.0f;
                search_dot = ps_wave_sum_f32(ss0 + ss1);
                ndec = ps_wave_sum_f32(gs0 + gs1);
            }}
        }} else {{
            auto load_tri = [&](int row, int col) -> float {{
                const int r_i = kUpper ? col : row;
                const int c_i = kUpper ? row : col;
                if (static_cast<unsigned int>(r_i) >= static_cast<unsigned int>(kNv)
                    || static_cast<unsigned int>(c_i) >= static_cast<unsigned int>(kNv)) {{
                    return (r_i == c_i) ? 1.0f : 0.0f;
                }}
                const int lo = (r_i < c_i) ? r_i : c_i;
                const int hi = (r_i < c_i) ? c_i : r_i;
                return H_tri[((hi * (hi + 1)) >> 1) + lo];
            }};
            auto noop_store = [](const float*, const float*, const float*) {{}};
            wp::hip_wave32_cholesky_solve_reg_core<kNv, kUpper>(sol0, sol1, load_tri, noop_store);

            const float ss0 = has0 ? (sol0 * sol0) : 0.0f;
            const float gs0 = has0 ? (g0 * sol0) : 0.0f;
            const float ss1 = has1 ? (sol1 * sol1) : 0.0f;
            const float gs1 = has1 ? (g1 * sol1) : 0.0f;
            search_dot = ps_wave_sum_f32(ss0 + ss1);
            ndec = ps_wave_sum_f32(gs0 + gs1);
        }}

        s0 = -sol0;
        s1 = -sol1;
        }}  // if (!skip_h_chol)

        // -------------------------------------------------------------------
        // Stage 6: solve_done
        // -------------------------------------------------------------------
        if (init_pass) {{
            init_pass = false;
        }} else {{
            niter += 1;
            const float imp_scaled = scale * imp;
            const float grad_scaled = scale * sqrtf(grad_dot);
            const float model_imp = (scale * 0.5f) * ndec;
            const bool conv = skip_h_chol
                || (alpha == 0.0f)
                || (imp_scaled > 0.0f && imp_scaled < tol)
                || (grad_scaled < tol)
                || (model_imp < tol);

            if (conv || niter >= args.opt_iterations) {{
                float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
                float* __restrict__ mv_w = args.mv + uw * static_cast<size_t>(args.s0_mv);
                float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
                float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
                if (has0) {{
                    if constexpr (kFuseInit) {{ if (qa_dirty) qacc_w[lane] = qa0; }}
                    Ma_w[lane] = ma0; mv_w[lane] = mv0; search_w[lane] = s0;
                }}
                if (has1) {{
                    if constexpr (kFuseInit) {{ if (qa_dirty) qacc_w[lane + 32] = qa1; }}
                    Ma_w[lane + 32] = ma1; mv_w[lane + 32] = mv1; search_w[lane + 32] = s1;
                }}
                if (use_rc) {{
                    float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
                    float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
                    for (int efcid = lane; efcid < nefc; efcid += 32) {{
                        Jaref_w[efcid] = lds_ja[wave][efcid];
                        if constexpr (!kUnionJv) jv_w[efcid] = lds_jv[wave][efcid];
                    }}
                }}
                if (lane == 0) {{
                    args.improvement[w] = imp;
                    args.alpha[w] = alpha;
                    args.search_unchanged[w] = 0;
                    args.grad_dot[w] = grad_dot;
                    args.search_dot[w] = search_dot;
                    args.newton_decrement[w] = ndec;
                    args.grad_scale[w] = 1.0f;
                    args.solver_niter[w] = niter;
                    if (!conv && niter >= args.opt_iterations) {{
                        ::atomicOr(&args.overflow[w], args.overflow_iter_bit);
                    }}
                    args.done[w] = 1;
                    if constexpr (!kFuseInit) {{
                        ::atomicAdd(args.nsolving, -1);
                    }}
                }}
                break;
            }}
        }}

        if (has0) lds_buf_w[lane] = s0;
        if (has1) lds_buf_w[lane + 32] = s1;
        ps_wave_barrier();
    }}
}}
"""
    return kernel_name, src


def get_or_compile_persistent_elliptic_solver(
    device,
    runtime,
    *,
    tile_size: int,
    nv_const: int,
    ls_iterations: int,
    upper: bool,
    is_sparse: bool,
    ct_elliptic: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    st_cone: int,
    max_condim: int = 6,
    rc_cap: int = 128,
    always_rc: bool = False,
    fuse_init: bool = False,
    is_compact: bool = False,
) -> int | None:
    """Compile (or load from disk/memory cache) the elliptic persistent wave32 solver kernel."""
    key = (
        int(device.ordinal),
        int(tile_size),
        int(nv_const),
        int(ls_iterations),
        bool(upper),
        bool(is_sparse),
        int(ct_elliptic),
        int(st_sat),
        int(st_quad),
        int(st_lneg),
        int(st_lpos),
        int(st_cone),
        int(max_condim),
        int(rc_cap),
        bool(always_rc),
        bool(fuse_init),
        bool(is_compact),
    )
    cached = _ELLIPTIC_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[1]

    kernel_name, src = _emit_persistent_elliptic_solver_cu(
        tile_size=tile_size,
        nv_const=nv_const,
        ls_iterations=ls_iterations,
        upper=upper,
        is_sparse=is_sparse,
        ct_elliptic=ct_elliptic,
        st_sat=st_sat,
        st_quad=st_quad,
        st_lneg=st_lneg,
        st_lpos=st_lpos,
        st_cone=st_cone,
        max_condim=max_condim,
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=fuse_init,
        is_compact=is_compact,
    )

    arch_str = device.arch_str
    h = hashlib.sha256((arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    cache_root = os.path.join(warp.config.kernel_cache_dir, f"hip_persistent_elliptic_{h}")
    os.makedirs(cache_root, exist_ok=True)
    cu_path = os.path.join(cache_root, f"{kernel_name}.cu")
    hsaco_path = os.path.join(cache_root, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = cu_path + f".tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = hsaco_path + f".tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        _wp_build.build_cuda(
            cu_path,
            arch_str,
            tmp_hsaco,
            pch_dir=None,
            config="release",
            optimization_level=3,
            verify_fp=False,
            fast_math=True,
            fuse_fp=True,
            use_precompiled_headers=False,
        )
        os.replace(tmp_hsaco, hsaco_path)

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _ELLIPTIC_KERNEL_CACHE[key] = (mod_int, fn_int)
    return fn_int


# ---------------------------------------------------------------------------
# 6. Pass 14b: Dense Pyramidal Solver-Init Fusion (parent_graph, nv <= 48)
# ---------------------------------------------------------------------------


def match_mul_jac_vec_dense(adj) -> dict[str, Any] | None:
    """Structurally match `_mul_jac_vec_kernel(is_sparse=False, dofs_per_thread >= nv, subtract_aref=True)`."""
    if (
        adj.kernel_dim != 3
        or adj.called_user_functions
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 8:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # body[0]: worldid, efcid, dofstart = wp.tid()
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Tuple)
        and len(body[0].targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in body[0].targets[0].elts)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name, efc_name, _dofstart_name = (e.id for e in body[0].targets[0].elts)

    # body[1]: if skip_in[w]: return
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    skip_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if skip_idx is None:
        return None

    # body[2]: nefc = wp.min(nefc_in[w], njmax_in)
    if not (
        isinstance(body[2], ast.Assign)
        and len(body[2].targets) == 1
        and isinstance(body[2].targets[0], ast.Name)
        and isinstance(body[2].value, ast.Call)
        and _is_wp_call(adj, body[2].value, "min")
        and len(body[2].value.args) == 2
    ):
        return None
    nefc_var = body[2].targets[0].id
    a0, a1 = body[2].value.args
    c0 = _match_1d_sub(a0, w_name, arg_map, int32)
    c1 = _match_1d_sub(a1, w_name, arg_map, int32)
    if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
        nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
    elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
        nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    else:
        return None

    # body[3]: if efcid >= nefc: return
    if not (
        isinstance(body[3], ast.If)
        and not body[3].orelse
        and len(body[3].body) == 1
        and isinstance(body[3].body[0], ast.Return)
        and isinstance(body[3].test, ast.Compare)
        and len(body[3].test.ops) == 1
        and isinstance(body[3].test.ops[0], ast.GtE)
        and isinstance(body[3].test.left, ast.Name)
        and body[3].test.left.id == efc_name
        and isinstance(body[3].test.comparators[0], ast.Name)
        and body[3].test.comparators[0].id == nefc_var
    ):
        return None

    # body[4]: val = float(0.0)
    if not (
        isinstance(body[4], ast.Assign)
        and len(body[4].targets) == 1
        and isinstance(body[4].targets[0], ast.Name)
        and _is_zero_float_expr(body[4].value)
    ):
        return None
    val_var = body[4].targets[0].id

    # body[5]: for i in range(nv_const): val += efc_J_in[w, efcid, i] * vec_in[w, i]
    loop = body[5]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and adj.resolve_path([loop.iter.func.id]) is builtins.range
        and len(loop.iter.args) == 1
        and len(loop.body) == 1
        and isinstance(loop.body[0], ast.AugAssign)
        and isinstance(loop.body[0].op, ast.Add)
        and isinstance(loop.body[0].target, ast.Name)
        and loop.body[0].target.id == val_var
        and isinstance(loop.body[0].value, ast.BinOp)
        and isinstance(loop.body[0].value.op, ast.Mult)
    ):
        return None
    nv_const = _resolve_int_const(adj, loop.iter.args[0])
    if nv_const is None or not (0 < nv_const <= 48):
        return None
    i_var = loop.target.id
    ml, mr = loop.body[0].value.left, loop.body[0].value.right
    j_idx = _match_3d_sub(ml, w_name, efc_name, i_var, arg_map, float32)
    vec_idx = _match_2d_sub(mr, w_name, i_var, arg_map, float32)
    if j_idx is None or vec_idx is None:
        j_idx = _match_3d_sub(mr, w_name, efc_name, i_var, arg_map, float32)
        vec_idx = _match_2d_sub(ml, w_name, i_var, arg_map, float32)
    if j_idx is None or vec_idx is None:
        return None

    # body[6]: val -= efc_aref_in[w, efcid]
    if not (
        isinstance(body[6], ast.AugAssign)
        and isinstance(body[6].op, ast.Sub)
        and isinstance(body[6].target, ast.Name)
        and body[6].target.id == val_var
    ):
        return None
    aref_idx = _match_2d_sub(body[6].value, w_name, efc_name, arg_map, float32)
    if aref_idx is None:
        return None

    # body[7]: out[w, efcid] = val
    if not (
        isinstance(body[7], ast.Assign)
        and len(body[7].targets) == 1
        and isinstance(body[7].value, ast.Name)
        and body[7].value.id == val_var
    ):
        return None
    out_idx = _match_2d_sub(body[7].targets[0], w_name, efc_name, arg_map, float32)
    if out_idx is None:
        return None

    return {
        "role": "mul_jac_vec_dense",
        "nefc_idx": int(nefc_idx),
        "njmax_idx": int(njmax_idx),
        "j_idx": int(j_idx),
        "aref_idx": int(aref_idx),
        "vec_idx": int(vec_idx),
        "skip_idx": int(skip_idx),
        "out_idx": int(out_idx),
        "nv_const": int(nv_const),
        "num_args": len(adj.args),
    }


class DenseSolveInitArgs(ctypes.Structure):
    _fields_ = [
        ("M_mulm_rowadr", ctypes.c_uint64),
        ("M_mulm_entry", ctypes.c_uint64),
        ("M_in", ctypes.c_uint64),
        ("M_colind", ctypes.c_uint64),
        ("M_hinit_i", ctypes.c_uint64),
        ("ne_in", ctypes.c_uint64),
        ("nf_in", ctypes.c_uint64),
        ("nefc_in", ctypes.c_uint64),
        ("qfrc_smooth", ctypes.c_uint64),
        ("efc_J", ctypes.c_uint64),
        ("efc_D", ctypes.c_uint64),
        ("efc_aref", ctypes.c_uint64),
        ("efc_frictionloss", ctypes.c_uint64),
        ("qacc", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
        ("Jaref", ctypes.c_uint64),
        ("Ma", ctypes.c_uint64),
        ("efc_force", ctypes.c_uint64),
        ("efc_state", ctypes.c_uint64),
        ("qfrc_constraint", ctypes.c_uint64),
        ("grad", ctypes.c_uint64),
        ("grad_dot", ctypes.c_uint64),
        ("newton_decrement", ctypes.c_uint64),
        ("grad_scale", ctypes.c_uint64),
        ("search_unchanged", ctypes.c_uint64),
        ("H", ctypes.c_uint64),
        ("search", ctypes.c_uint64),
        ("search_dot", ctypes.c_uint64),
        # int32 scalars & strides
        ("nworld", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("njmax", ctypes.c_int32),
        ("nC", ctypes.c_int32),
        ("s0_M", ctypes.c_int32),
        ("s0_qfrc_smooth", ctypes.c_int32),
        ("s0_J", ctypes.c_int32),
        ("s1_J", ctypes.c_int32),
        ("s0_D", ctypes.c_int32),
        ("s0_aref", ctypes.c_int32),
        ("s0_floss", ctypes.c_int32),
        ("s0_qacc", ctypes.c_int32),
        ("s0_Jaref", ctypes.c_int32),
        ("s0_Ma", ctypes.c_int32),
        ("s0_efc_force", ctypes.c_int32),
        ("s0_efc_state", ctypes.c_int32),
        ("s0_qfrc_constraint", ctypes.c_int32),
        ("s0_grad", ctypes.c_int32),
        ("s0_H", ctypes.c_int32),
        ("s1_H", ctypes.c_int32),
        ("s0_search", ctypes.c_int32),
    ]


_DENSE_INIT_KERNEL_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}


def _emit_dense_solve_init_cu(
    tile_size: int,
    nv_const: int,
    upper: bool,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
) -> tuple[str, str]:
    upper_s = "true" if upper else "false"
    tri_entries = (tile_size * (tile_size + 1)) >> 1
    kernel_name = f"wp_hip_dense_solve_init_wave32_t{tile_size}_nv{nv_const}_u{int(upper)}"
    chol_config = "#define WP_HIP_FUSE_CHOL_ROWS\n" if nv_const <= 48 else ""
    src = f"""{chol_config}#define WP_NO_BFLOAT16
#define WP_TILE_BLOCK_DIM 32
#define WP_NO_CRT
#include "builtin.h"

struct DenseSolveInitArgs {{
    const wp::int32* M_mulm_rowadr;
    const wp::uint64* M_mulm_entry;
    const float* M_in;
    const wp::int32* M_colind;
    const wp::int32* M_hinit_i;
    const wp::int32* ne_in;
    const wp::int32* nf_in;
    const wp::int32* nefc_in;
    const float* qfrc_smooth;
    const float* efc_J;
    const float* efc_D;
    const float* efc_aref;
    const float* efc_frictionloss;
    const float* qacc;
    const unsigned char* done;
    float* Jaref;
    float* Ma;
    float* efc_force;
    wp::int32* efc_state;
    float* qfrc_constraint;
    float* grad;
    float* grad_dot;
    float* newton_decrement;
    float* grad_scale;
    unsigned char* search_unchanged;
    float* H;
    float* search;
    float* search_dot;

    wp::int32 nworld;
    wp::int32 nv;
    wp::int32 njmax;
    wp::int32 nC;
    wp::int32 s0_M;
    wp::int32 s0_qfrc_smooth;
    wp::int32 s0_J;
    wp::int32 s1_J;
    wp::int32 s0_D;
    wp::int32 s0_aref;
    wp::int32 s0_floss;
    wp::int32 s0_qacc;
    wp::int32 s0_Jaref;
    wp::int32 s0_Ma;
    wp::int32 s0_efc_force;
    wp::int32 s0_efc_state;
    wp::int32 s0_qfrc_constraint;
    wp::int32 s0_grad;
    wp::int32 s0_H;
    wp::int32 s1_H;
    wp::int32 s0_search;
}};

namespace {{
constexpr int kTileSize = {tile_size};
constexpr int kNv = {nv_const};
constexpr bool kUpper = {upper_s};
constexpr int kTriEntries = {tri_entries};
constexpr int kTriNv = (kNv * (kNv + 1)) >> 1;
constexpr int kStSat = {st_sat};
constexpr int kStQuad = {st_quad};
constexpr int kStLneg = {st_lneg};
constexpr int kStLpos = {st_lpos};
constexpr float kMjMinval = 1.0e-15f;

__device__ __forceinline__ float dsi_safe_div(float x, float y) {{
    return x / ((y != 0.0f) ? y : kMjMinval);
}}

__device__ __forceinline__ float dsi_wave_sum(float v) {{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}}

__device__ __forceinline__ int dsi_tri_col(int entry) {{
    if (entry < 528) return wp::hip_inc_tri_c(entry);
    int c = static_cast<int>((sqrtf(static_cast<float>(8 * entry + 1)) - 1.0f) * 0.5f);
    if (((c + 1) * (c + 2)) >> 1 <= entry) ++c;
    if ((c * (c + 1)) >> 1 > entry) --c;
    return c;
}}

__device__ __forceinline__ void dsi_wave_barrier() {{
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}}
}}  // namespace

extern "C" __launch_bounds__(128, 8) __global__ void {kernel_name}(DenseSolveInitArgs args) {{
    __shared__ float lds_vec[4][64];
    __shared__ float lds_H[4][kTriEntries];

    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int w = static_cast<int>(blockIdx.x) * 4 + wave;
    if (w >= args.nworld) return;

    const size_t uw = static_cast<size_t>(w);
    const bool is_done = (args.done[w] != 0);
    if (lane == 0) args.search_unchanged[w] = 0;

    const bool has0 = (lane < kNv);
    const bool has1 = (kNv > 32) && ((lane + 32) < kNv);
    const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
    if (has0) lds_vec[wave][lane] = qacc_w[lane];
    if (has1) lds_vec[wave][lane + 32] = qacc_w[lane + 32];
    dsi_wave_barrier();

    const int ne = args.ne_in[w];
    const int nf = args.nf_in[w];
    const int nefc_raw = args.nefc_in[w];
    const int nefc = (nefc_raw < args.njmax) ? nefc_raw : args.njmax;

    // 1. Jaref = J @ qacc - aref (unconditional since _init_jaref passes skip=zeros),
    //    and if !is_done also compute efc_force & efc_state in the same pass!
    const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
    const size_t s1_J = static_cast<size_t>(args.s1_J);
    const float* __restrict__ aref_w = args.efc_aref + uw * static_cast<size_t>(args.s0_aref);
    const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
    const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
    float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
    float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
    wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);

    for (int efcid = lane; efcid < nefc; efcid += 32) {{
        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
        float ja = 0.0f;
#pragma clang loop unroll_count(4)
        for (int i = 0; i < kNv; ++i) ja += J_row[i] * lds_vec[wave][i];
        ja -= aref_w[efcid];
        Jaref_w[efcid] = ja;

        if (!is_done) {{
            const float d = D_w[efcid];
            float f_val = 0.0f;
            int st = kStSat;
            if (efcid < ne) {{
                f_val = -d * ja; st = kStQuad;
            }} else if (efcid < ne + nf) {{
                const float fl = fl_w[efcid];
                const float rf = dsi_safe_div(fl, d);
                if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                else {{ f_val = -d * ja; st = kStQuad; }}
            }} else {{
                if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
            }}
            force_w[efcid] = f_val;
            state_w[efcid] = st;
        }}
    }}
    if (is_done) return;

    // 2. Ma = M @ qacc
    float ma0 = 0.0f, ma1 = 0.0f;
    const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
    float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
    if (has0) {{
        const int start = args.M_mulm_rowadr[lane];
        const int end = args.M_mulm_rowadr[lane + 1];
        float acc = 0.0f;
#pragma clang loop unroll_count(4)
        for (int k = start; k < end; ++k) {{
            const wp::uint64 ent = args.M_mulm_entry[k];
            acc += M_w[static_cast<int>(ent >> 32ull)] * lds_vec[wave][static_cast<int>(ent)];
        }}
        ma0 = acc;
        Ma_w[lane] = ma0;
    }}
    if (has1) {{
        const int dof = lane + 32;
        const int start = args.M_mulm_rowadr[dof];
        const int end = args.M_mulm_rowadr[dof + 1];
        float acc = 0.0f;
#pragma clang loop unroll_count(4)
        for (int k = start; k < end; ++k) {{
            const wp::uint64 ent = args.M_mulm_entry[k];
            acc += M_w[static_cast<int>(ent >> 32ull)] * lds_vec[wave][static_cast<int>(ent)];
        }}
        ma1 = acc;
        Ma_w[lane + 32] = ma1;
    }}
    dsi_wave_barrier();

    // 3. qfrc_constraint = J^T @ force, grad = Ma - qfrc_smooth - qfrc_constraint, grad_dot
    float qf0 = 0.0f, qf1 = 0.0f;
    for (int efcid = 0; efcid < nefc; ++efcid) {{
        const float f_val = force_w[efcid];
        if (f_val == 0.0f) continue;
        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
        if (has0) qf0 += J_row[lane] * f_val;
        if (has1) qf1 += J_row[lane + 32] * f_val;
    }}
    const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
    float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
    float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
    float g0 = 0.0f, g1 = 0.0f, loc_gdot = 0.0f;
    if (has0) {{
        qfrc_w[lane] = qf0;
        g0 = (ma0 - qs_w[lane]) - qf0;
        grad_w[lane] = g0;
        loc_gdot += g0 * g0;
    }}
    if (has1) {{
        qfrc_w[lane + 32] = qf1;
        g1 = (ma1 - qs_w[lane + 32]) - qf1;
        grad_w[lane + 32] = g1;
        loc_gdot += g1 * g1;
    }}
    const float grad_dot = dsi_wave_sum(loc_gdot);

    // 4. H = M + J^T D_quad J in lds_H[wave], and flush upper triangle to args.H for incremental updates!
    float* __restrict__ H_tri = lds_H[wave];
    for (int e = lane; e < kTriEntries; e += 32) H_tri[e] = 0.0f;
    dsi_wave_barrier();
    for (int ec = lane; ec < args.nC; ec += 32) {{
        const int r = args.M_colind[ec];
        const int c = args.M_hinit_i[ec];
        H_tri[((c * (c + 1)) >> 1) + r] = M_w[ec];
    }}
    for (int dof = kNv + lane; dof < kTileSize; dof += 32) {{
        H_tri[((dof * (dof + 1)) >> 1) + dof] = 1.0f;
    }}
    dsi_wave_barrier();

    if constexpr (kNv <= 32) {{
        int q_b = 0;
        float q_d[2] = {{0.0f, 0.0f}};
        float q_j[2] = {{0.0f, 0.0f}};
        auto flush_q = [&]() {{
            if (q_b == 0) return;
            for (int base = 0; base < kTriNv; base += 32) {{
                const int entry = base + lane;
                const int clamped = (entry < kTriNv) ? entry : 0;
                const int col = wp::hip_inc_tri_c(clamped);
                const int row = clamped - ((col * (col + 1)) >> 1);
                float delta = q_d[0] * __shfl(q_j[0], row, 32) * __shfl(q_j[0], col, 32);
                if (q_b > 1) delta += q_d[1] * __shfl(q_j[1], row, 32) * __shfl(q_j[1], col, 32);
                if (entry < kTriNv && delta != 0.0f) H_tri[entry] += delta;
            }}
            q_b = 0;
        }};
        for (int efcid = 0; efcid < nefc; ++efcid) {{
            if (state_w[efcid] == kStQuad) {{
                const float d = D_w[efcid];
                if (d != 0.0f) {{
                    q_d[q_b] = d;
                    q_j[q_b] = has0 ? J_w[static_cast<size_t>(efcid) * s1_J + lane] : 0.0f;
                    ++q_b;
                    if (q_b == 2) flush_q();
                }}
            }}
        }}
        flush_q();
    }} else {{
        for (int efcid = 0; efcid < nefc; ++efcid) {{
            if (state_w[efcid] == kStQuad) {{
                const float d = D_w[efcid];
                if (d == 0.0f) continue;
                const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                if (has0) lds_vec[wave][lane] = J_row[lane];
                if (has1) lds_vec[wave][lane + 32] = J_row[lane + 32];
                dsi_wave_barrier();
                for (int entry = lane; entry < kTriNv; entry += 32) {{
                    const int col = dsi_tri_col(entry);
                    const int row = entry - ((col * (col + 1)) >> 1);
                    const float delta = d * lds_vec[wave][row] * lds_vec[wave][col];
                    if (delta != 0.0f) H_tri[entry] += delta;
                }}
                dsi_wave_barrier();
            }}
        }}
    }}
    dsi_wave_barrier();

    // Store upper triangle of H to global memory (required by subsequent incremental H updates!)
    float* __restrict__ H_w = args.H + uw * static_cast<size_t>(args.s0_H);
    const int h_s1 = args.s1_H;
    for (int entry = lane; entry < kTriEntries; entry += 32) {{
        const int col = dsi_tri_col(entry);
        const int row = entry - ((col * (col + 1)) >> 1);
        H_w[row * h_s1 + col] = H_tri[entry];
    }}

    // 5. Cholesky solve directly from H_tri in LDS!
    float sol0 = g0, sol1 = g1;
    auto load_tri = [&](int row, int col) -> float {{
        const int r_i = kUpper ? col : row;
        const int c_i = kUpper ? row : col;
        if (static_cast<unsigned int>(r_i) >= static_cast<unsigned int>(kTileSize)
            || static_cast<unsigned int>(c_i) >= static_cast<unsigned int>(kTileSize)) {{
            return 0.0f;
        }}
        const int lo = (r_i < c_i) ? r_i : c_i;
        const int hi = (r_i < c_i) ? c_i : r_i;
        return H_tri[((hi * (hi + 1)) >> 1) + lo];
    }};
    auto noop_store = [](const float*, const float*, const float*) {{}};
    wp::hip_wave32_cholesky_solve_reg_core<kTileSize, kUpper>(sol0, sol1, load_tri, noop_store);

    const float ss0 = (lane < kTileSize) ? (sol0 * sol0) : 0.0f;
    const float gs0 = (lane < kTileSize) ? (g0 * sol0) : 0.0f;
    const float ss1 = (kTileSize > 32 && (lane + 32) < kTileSize) ? (sol1 * sol1) : 0.0f;
    const float gs1 = (kTileSize > 32 && (lane + 32) < kTileSize) ? (g1 * sol1) : 0.0f;
    const float sdot = dsi_wave_sum(ss0 + ss1);
    const float ndec = dsi_wave_sum(gs0 + gs1);

    float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
    if (has0) search_w[lane] = -sol0;
    if (has1) search_w[lane + 32] = -sol1;
    if (lane == 0) {{
        args.grad_dot[w] = grad_dot;
        args.search_dot[w] = sdot;
        args.newton_decrement[w] = ndec;
        args.grad_scale[w] = 1.0f;
    }}
}}
"""
    return kernel_name, src


def get_or_compile_dense_solve_init(
    device,
    runtime,
    *,
    tile_size: int,
    nv_const: int,
    upper: bool,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
) -> int | None:
    """Compile (or load from disk/memory cache) the dense pyramidal solver-init wave32 kernel."""
    key = (int(device.ordinal), int(tile_size), int(nv_const), bool(upper), int(st_sat), int(st_quad), int(st_lneg), int(st_lpos))
    cached = _DENSE_INIT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[1]

    kernel_name, src = _emit_dense_solve_init_cu(
        tile_size=tile_size,
        nv_const=nv_const,
        upper=upper,
        st_sat=st_sat,
        st_quad=st_quad,
        st_lneg=st_lneg,
        st_lpos=st_lpos,
    )

    arch_str = device.arch_str
    h = hashlib.sha256((arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    cache_root = os.path.join(warp.config.kernel_cache_dir, f"hip_dense_solve_init_{h}")
    os.makedirs(cache_root, exist_ok=True)
    cu_path = os.path.join(cache_root, f"{kernel_name}.cu")
    hsaco_path = os.path.join(cache_root, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = cu_path + f".tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = hsaco_path + f".tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        _wp_build.build_cuda(
            cu_path,
            arch_str,
            tmp_hsaco,
            pch_dir=None,
            config="release",
            optimization_level=3,
            verify_fp=False,
            fast_math=True,
            fuse_fp=True,
            use_precompiled_headers=False,
        )
        os.replace(tmp_hsaco, hsaco_path)

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _DENSE_INIT_KERNEL_CACHE[key] = (mod_int, fn_int)
    return fn_int


# ---------------------------------------------------------------------------
# 7. Pass 14c: Dense Elliptic Solver-Init Fusion (parent_graph, nv <= 48)
# ---------------------------------------------------------------------------


class DenseEllipticSolveInitArgs(ctypes.Structure):
    _fields_ = [
        ("M_mulm_rowadr", ctypes.c_uint64),
        ("M_mulm_entry", ctypes.c_uint64),
        ("M_in", ctypes.c_uint64),
        ("M_colind", ctypes.c_uint64),
        ("M_hinit_i", ctypes.c_uint64),
        ("opt_impratio_invsqrt", ctypes.c_uint64),
        ("ne_in", ctypes.c_uint64),
        ("nf_in", ctypes.c_uint64),
        ("nefc_in", ctypes.c_uint64),
        ("nacon_in", ctypes.c_uint64),
        ("qfrc_smooth", ctypes.c_uint64),
        ("contact_friction", ctypes.c_uint64),
        ("contact_dim", ctypes.c_uint64),
        ("contact_efc_addr", ctypes.c_uint64),
        ("efc_type", ctypes.c_uint64),
        ("efc_id", ctypes.c_uint64),
        ("efc_J", ctypes.c_uint64),
        ("efc_D", ctypes.c_uint64),
        ("efc_aref", ctypes.c_uint64),
        ("efc_frictionloss", ctypes.c_uint64),
        ("qacc", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
        ("Jaref", ctypes.c_uint64),
        ("Ma", ctypes.c_uint64),
        ("efc_force", ctypes.c_uint64),
        ("efc_state", ctypes.c_uint64),
        ("qfrc_constraint", ctypes.c_uint64),
        ("grad", ctypes.c_uint64),
        ("grad_dot", ctypes.c_uint64),
        ("newton_decrement", ctypes.c_uint64),
        ("grad_scale", ctypes.c_uint64),
        ("search_unchanged", ctypes.c_uint64),
        ("H", ctypes.c_uint64),
        ("search", ctypes.c_uint64),
        ("search_dot", ctypes.c_uint64),
        # int32 scalars & strides
        ("nworld", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("njmax", ctypes.c_int32),
        ("nC", ctypes.c_int32),
        ("opt_impratio_len", ctypes.c_int32),
        ("contact_dim_len", ctypes.c_int32),
        ("s0_M", ctypes.c_int32),
        ("s0_qfrc_smooth", ctypes.c_int32),
        ("s0_contact_efc_addr", ctypes.c_int32),
        ("s0_efc_type", ctypes.c_int32),
        ("s0_efc_id", ctypes.c_int32),
        ("s0_J", ctypes.c_int32),
        ("s1_J", ctypes.c_int32),
        ("s0_D", ctypes.c_int32),
        ("s0_aref", ctypes.c_int32),
        ("s0_floss", ctypes.c_int32),
        ("s0_qacc", ctypes.c_int32),
        ("s0_Jaref", ctypes.c_int32),
        ("s0_Ma", ctypes.c_int32),
        ("s0_efc_force", ctypes.c_int32),
        ("s0_efc_state", ctypes.c_int32),
        ("s0_qfrc_constraint", ctypes.c_int32),
        ("s0_grad", ctypes.c_int32),
        ("s0_H", ctypes.c_int32),
        ("s1_H", ctypes.c_int32),
        ("s0_search", ctypes.c_int32),
    ]


_DENSE_ELLIPTIC_INIT_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}


def _emit_dense_elliptic_solve_init_cu(
    tile_size: int,
    nv_const: int,
    upper: bool,
    ct_elliptic: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    st_cone: int,
) -> tuple[str, str]:
    upper_s = "true" if upper else "false"
    tri_entries = (tile_size * (tile_size + 1)) >> 1
    kernel_name = f"wp_hip_dense_elliptic_solve_init_wave32_t{tile_size}_nv{nv_const}_u{int(upper)}"
    chol_config = "#define WP_HIP_FUSE_CHOL_ROWS\n" if nv_const <= 48 else ""
    src = f"""{chol_config}#define WP_NO_BFLOAT16
#define WP_TILE_BLOCK_DIM 32
#define WP_NO_CRT
#include "builtin.h"

struct DenseEllipticSolveInitArgs {{
    const wp::int32* M_mulm_rowadr;
    const wp::uint64* M_mulm_entry;
    const float* M_in;
    const wp::int32* M_colind;
    const wp::int32* M_hinit_i;
    const float* opt_impratio_invsqrt;
    const wp::int32* ne_in;
    const wp::int32* nf_in;
    const wp::int32* nefc_in;
    const wp::int32* nacon_in;
    const float* qfrc_smooth;
    const float* contact_friction;
    const wp::int32* contact_dim;
    const wp::int32* contact_efc_addr;
    const wp::int32* efc_type;
    const wp::int32* efc_id;
    const float* efc_J;
    const float* efc_D;
    const float* efc_aref;
    const float* efc_frictionloss;
    const float* qacc;
    const unsigned char* done;
    float* Jaref;
    float* Ma;
    float* efc_force;
    wp::int32* efc_state;
    float* qfrc_constraint;
    float* grad;
    float* grad_dot;
    float* newton_decrement;
    float* grad_scale;
    unsigned char* search_unchanged;
    float* H;
    float* search;
    float* search_dot;

    wp::int32 nworld;
    wp::int32 nv;
    wp::int32 njmax;
    wp::int32 nC;
    wp::int32 opt_impratio_len;
    wp::int32 contact_dim_len;
    wp::int32 s0_M;
    wp::int32 s0_qfrc_smooth;
    wp::int32 s0_contact_efc_addr;
    wp::int32 s0_efc_type;
    wp::int32 s0_efc_id;
    wp::int32 s0_J;
    wp::int32 s1_J;
    wp::int32 s0_D;
    wp::int32 s0_aref;
    wp::int32 s0_floss;
    wp::int32 s0_qacc;
    wp::int32 s0_Jaref;
    wp::int32 s0_Ma;
    wp::int32 s0_efc_force;
    wp::int32 s0_efc_state;
    wp::int32 s0_qfrc_constraint;
    wp::int32 s0_grad;
    wp::int32 s0_H;
    wp::int32 s1_H;
    wp::int32 s0_search;
}};

namespace {{
constexpr int kTileSize = {tile_size};
constexpr int kNv = {nv_const};
constexpr bool kUpper = {upper_s};
constexpr int kTriEntries = {tri_entries};
constexpr int kTriNv = (kNv * (kNv + 1)) >> 1;
constexpr int kCtElliptic = {ct_elliptic};
constexpr int kStSat = {st_sat};
constexpr int kStQuad = {st_quad};
constexpr int kStLneg = {st_lneg};
constexpr int kStLpos = {st_lpos};
constexpr int kStCone = {st_cone};
constexpr float kMjMinval = 1.0e-15f;

__device__ __forceinline__ float desi_safe_div(float x, float y) {{
    return x / ((y != 0.0f) ? y : kMjMinval);
}}

__device__ __forceinline__ float desi_wave_sum(float v) {{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}}

__device__ __forceinline__ int desi_tri_col(int entry) {{
    if (entry < 528) return wp::hip_inc_tri_c(entry);
    int c = static_cast<int>((sqrtf(static_cast<float>(8 * entry + 1)) - 1.0f) * 0.5f);
    if (((c + 1) * (c + 2)) >> 1 <= entry) ++c;
    if ((c * (c + 1)) >> 1 > entry) --c;
    return c;
}}

__device__ __forceinline__ void desi_wave_barrier() {{
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}}
}}  // namespace

extern "C" __launch_bounds__(128, 6) __global__ void {kernel_name}(DenseEllipticSolveInitArgs args) {{
    __shared__ float lds_vec[4][64];
    __shared__ float lds_H[4][kTriEntries];

    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int w = static_cast<int>(blockIdx.x) * 4 + wave;
    if (w >= args.nworld) return;

    const size_t uw = static_cast<size_t>(w);
    const bool is_done = (args.done[w] != 0);
    if (lane == 0) args.search_unchanged[w] = 0;

    const bool has0 = (lane < kNv);
    const bool has1 = (kNv > 32) && ((lane + 32) < kNv);
    const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
    if (has0) lds_vec[wave][lane] = qacc_w[lane];
    if (has1) lds_vec[wave][lane + 32] = qacc_w[lane + 32];
    desi_wave_barrier();

    const int ne = args.ne_in[w];
    const int nf = args.nf_in[w];
    const int nefc_raw = args.nefc_in[w];
    const int nefc = (nefc_raw < args.njmax) ? nefc_raw : args.njmax;
    const int nacon = args.nacon_in[0];
    const int nacon_clamped = (nacon < args.contact_dim_len) ? nacon : args.contact_dim_len;
    const float impratio_invsqrt = args.opt_impratio_invsqrt[w % args.opt_impratio_len];

    // 1. Jaref = J @ qacc - aref (unconditional since _init_jaref passes skip=zeros)
    const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
    const size_t s1_J = static_cast<size_t>(args.s1_J);
    const float* __restrict__ aref_w = args.efc_aref + uw * static_cast<size_t>(args.s0_aref);
    float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
    for (int efcid = lane; efcid < nefc; efcid += 32) {{
        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
        float ja = 0.0f;
#pragma clang loop unroll_count(4)
        for (int i = 0; i < kNv; ++i) ja += J_row[i] * lds_vec[wave][i];
        Jaref_w[efcid] = ja - aref_w[efcid];
    }}
    if (is_done) return;

    // 2. Ma = M @ qacc
    float ma0 = 0.0f, ma1 = 0.0f;
    const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
    float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
    if (has0) {{
        const int start = args.M_mulm_rowadr[lane];
        const int end = args.M_mulm_rowadr[lane + 1];
        float acc = 0.0f;
#pragma clang loop unroll_count(4)
        for (int k = start; k < end; ++k) {{
            const wp::uint64 ent = args.M_mulm_entry[k];
            acc += M_w[static_cast<int>(ent >> 32ull)] * lds_vec[wave][static_cast<int>(ent)];
        }}
        ma0 = acc;
        Ma_w[lane] = ma0;
    }}
    if (has1) {{
        const int dof = lane + 32;
        const int start = args.M_mulm_rowadr[dof];
        const int end = args.M_mulm_rowadr[dof + 1];
        float acc = 0.0f;
#pragma clang loop unroll_count(4)
        for (int k = start; k < end; ++k) {{
            const wp::uint64 ent = args.M_mulm_entry[k];
            acc += M_w[static_cast<int>(ent >> 32ull)] * lds_vec[wave][static_cast<int>(ent)];
        }}
        ma1 = acc;
        Ma_w[lane + 32] = ma1;
    }}
    desi_wave_barrier();

    // 3. Elliptic constraint update (force & state)
    const wp::int32* __restrict__ etype_w = args.efc_type + uw * static_cast<size_t>(args.s0_efc_type);
    const wp::int32* __restrict__ eid_w = args.efc_id + uw * static_cast<size_t>(args.s0_efc_id);
    const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
    const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
    float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
    wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
    const size_t s0_cea = static_cast<size_t>(args.s0_contact_efc_addr);

    for (int efcid = lane; efcid < nefc; efcid += 32) {{
        const bool is_eq = (efcid < ne);
        const bool is_fr = (!is_eq && efcid < ne + nf);
        const bool is_ell = (etype_w[efcid] == kCtElliptic);
        const float ja = Jaref_w[efcid];
        const float d = D_w[efcid];
        float f_val = 0.0f;
        int st = kStSat;

        if (is_ell) {{
            const int conid = eid_w[efcid];
            if (conid >= 0 && conid < nacon_clamped) {{
                const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                if (efcid0 >= 0) {{
                    const int dim = args.contact_dim[conid];
                    const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                    const float ja0 = Jaref_w[efcid0];
                    const float d0 = D_w[efcid0];
                    const float mu = fric[0] * impratio_invsqrt;
                    float TT = 0.0f, ufricj = 0.0f;
                    bool valid = true;
                    for (int j = 1; j < dim; ++j) {{
                        const int efcidj = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + j];
                        if (efcidj < 0) {{ valid = false; break; }}
                        const float fj = fric[j - 1];
                        const float uj = Jaref_w[efcidj] * fj;
                        TT += uj * uj;
                        if (efcid == efcidj) ufricj = uj * fj;
                    }}
                    if (valid) {{
                        const float N = ja0 * mu;
                        const float T = (TT <= 0.0f) ? 0.0f : sqrtf(TT);
                        if (N >= mu * T || (T <= 0.0f && N >= 0.0f)) {{
                            f_val = 0.0f; st = kStSat;
                        }} else if (mu * N + T <= 0.0f || (T <= 0.0f && N < 0.0f)) {{
                            f_val = -d * ja; st = kStQuad;
                        }} else {{
                            const float dm = desi_safe_div(d0, mu * mu * (1.0f + mu * mu));
                            const float fn = -dm * (N - mu * T) * mu;
                            f_val = (efcid == efcid0) ? fn : (-desi_safe_div(fn, T) * ufricj);
                            st = kStCone;
                        }}
                    }}
                }}
            }}
        }} else if (is_eq) {{
            f_val = -d * ja; st = kStQuad;
        }} else if (is_fr) {{
            const float fl = fl_w[efcid];
            const float rf = desi_safe_div(fl, d);
            if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
            else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
            else {{ f_val = -d * ja; st = kStQuad; }}
        }} else {{
            if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
        }}
        force_w[efcid] = f_val;
        state_w[efcid] = st;
    }}
    desi_wave_barrier();

    // 4. qfrc_constraint, grad, grad_dot
    float qf0 = 0.0f, qf1 = 0.0f;
    for (int efcid = 0; efcid < nefc; ++efcid) {{
        const float f_val = force_w[efcid];
        if (f_val == 0.0f) continue;
        const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
        if (has0) qf0 += J_row[lane] * f_val;
        if (has1) qf1 += J_row[lane + 32] * f_val;
    }}
    const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
    float* __restrict__ qfrc_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
    float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
    float g0 = 0.0f, g1 = 0.0f, loc_gdot = 0.0f;
    if (has0) {{
        qfrc_w[lane] = qf0;
        g0 = (ma0 - qs_w[lane]) - qf0;
        grad_w[lane] = g0;
        loc_gdot += g0 * g0;
    }}
    if (has1) {{
        qfrc_w[lane + 32] = qf1;
        g1 = (ma1 - qs_w[lane + 32]) - qf1;
        grad_w[lane + 32] = g1;
        loc_gdot += g1 * g1;
    }}
    const float grad_dot = desi_wave_sum(loc_gdot);

    // 5. Dense elliptic H = M + J^T D_eff J directly in lds_H[wave]
    float* __restrict__ H_tri = lds_H[wave];
    for (int e = lane; e < kTriEntries; e += 32) H_tri[e] = 0.0f;
    desi_wave_barrier();
    for (int ec = lane; ec < args.nC; ec += 32) {{
        const int r = args.M_colind[ec];
        const int c = args.M_hinit_i[ec];
        H_tri[((c * (c + 1)) >> 1) + r] = M_w[ec];
    }}
    for (int dof = kNv + lane; dof < kTileSize; dof += 32) {{
        H_tri[((dof * (dof + 1)) >> 1) + dof] = 1.0f;
    }}
    desi_wave_barrier();

    if constexpr (kNv <= 32) {{
        int q_b = 0;
        float q_d[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float q_j[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        auto flush_q = [&]() {{
            if (q_b == 0) return;
            for (int base = 0; base < kTriNv; base += 32) {{
                const int entry = base + lane;
                const int clamped = (entry < kTriNv) ? entry : 0;
                const int col = wp::hip_inc_tri_c(clamped);
                const int row = clamped - ((col * (col + 1)) >> 1);
                float delta = q_d[0] * __shfl(q_j[0], row, 32) * __shfl(q_j[0], col, 32);
                if (q_b > 1) delta += q_d[1] * __shfl(q_j[1], row, 32) * __shfl(q_j[1], col, 32);
                if (q_b > 2) delta += q_d[2] * __shfl(q_j[2], row, 32) * __shfl(q_j[2], col, 32);
                if (q_b > 3) delta += q_d[3] * __shfl(q_j[3], row, 32) * __shfl(q_j[3], col, 32);
                if (entry < kTriNv && delta != 0.0f) H_tri[entry] += delta;
            }}
            q_b = 0;
        }};
        for (int efcid = 0; efcid < nefc; ++efcid) {{
            const int st = state_w[efcid];
            if (st == kStQuad) {{
                const float d = D_w[efcid];
                if (d != 0.0f) {{
                    q_d[q_b] = d;
                    q_j[q_b] = has0 ? J_w[static_cast<size_t>(efcid) * s1_J + lane] : 0.0f;
                    ++q_b;
                    if (q_b == 4) flush_q();
                }}
            }} else if (st == kStCone) {{
                const int conid = eid_w[efcid];
                const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                if (efcid != efcid0) continue;
                flush_q();
                const int dim = args.contact_dim[conid];
                const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                const float d0 = D_w[efcid0];
                const float mu = fric[0] * impratio_invsqrt;
                const float mu2 = mu * mu;
                const float dm = desi_safe_div(d0, mu2 * (1.0f + mu2));
                if (dm == 0.0f) continue;
                const float n_val = Jaref_w[efcid0] * mu;
                float uhat[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                int rows[6] = {{efcid0, efcid0, efcid0, efcid0, efcid0, efcid0}};
                float tt = 0.0f;
                for (int d = 1; d < dim; ++d) {{
                    const int r_d = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + d];
                    rows[d] = r_d;
                    if (r_d >= 0 && r_d < nefc) {{
                        const float uj = Jaref_w[r_d] * fric[d - 1];
                        uhat[d] = uj;
                        tt += uj * uj;
                    }}
                }}
                const float t = fmaxf(sqrtf(tt), kMjMinval);
                const float inv_t = desi_safe_div(1.0f, t);
                for (int d = 1; d < dim; ++d) uhat[d] *= inv_t;
                const float mu_n_over_t = mu * n_val * inv_t;
                const float tangent_diag = mu2 - mu_n_over_t;
                const float z0 = has0 ? (mu * J_w[static_cast<size_t>(efcid0) * s1_J + lane]) : 0.0f;
                float zd[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                float proj = 0.0f;
                for (int d = 1; d < dim; ++d) {{
                    if (rows[d] >= 0 && rows[d] < nefc) {{
                        const float v = has0 ? (fric[d - 1] * J_w[static_cast<size_t>(rows[d]) * s1_J + lane]) : 0.0f;
                        zd[d - 1] = v;
                        proj += uhat[d] * v;
                    }}
                }}
                for (int base = 0; base < kTriNv; base += 32) {{
                    const int entry = base + lane;
                    const int clamped = (entry < kTriNv) ? entry : 0;
                    const int col = wp::hip_inc_tri_c(clamped);
                    const int row = clamped - ((col * (col + 1)) >> 1);
                    const float z0_r = __shfl(z0, row, 32);
                    const float z0_c = __shfl(z0, col, 32);
                    const float p_r = __shfl(proj, row, 32);
                    const float p_c = __shfl(proj, col, 32);
                    float tdot = 0.0f;
                    for (int d = 1; d < dim; ++d) tdot += __shfl(zd[d - 1], row, 32) * __shfl(zd[d - 1], col, 32);
                    const float hval = dm * (
                        z0_r * z0_c - mu * (z0_r * p_c + z0_c * p_r)
                        + mu_n_over_t * p_r * p_c + tangent_diag * tdot);
                    if (entry < kTriNv && hval != 0.0f) H_tri[entry] += hval;
                }}
            }}
        }}
        flush_q();
    }} else {{
        for (int efcid = 0; efcid < nefc; ++efcid) {{
            const int st = state_w[efcid];
            if (st == kStQuad) {{
                const float d = D_w[efcid];
                if (d == 0.0f) continue;
                const float* __restrict__ J_row = J_w + static_cast<size_t>(efcid) * s1_J;
                if (has0) lds_vec[wave][lane] = J_row[lane];
                if (has1) lds_vec[wave][lane + 32] = J_row[lane + 32];
                desi_wave_barrier();
                for (int entry = lane; entry < kTriNv; entry += 32) {{
                    const int col = desi_tri_col(entry);
                    const int row = entry - ((col * (col + 1)) >> 1);
                    const float delta = d * lds_vec[wave][row] * lds_vec[wave][col];
                    if (delta != 0.0f) H_tri[entry] += delta;
                }}
                desi_wave_barrier();
            }} else if (st == kStCone) {{
                const int conid = eid_w[efcid];
                const int efcid0 = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + 0];
                if (efcid != efcid0) continue;
                const int dim = args.contact_dim[conid];
                const float* __restrict__ fric = args.contact_friction + static_cast<size_t>(conid) * 5;
                const float d0 = D_w[efcid0];
                const float mu = fric[0] * impratio_invsqrt;
                const float mu2 = mu * mu;
                const float dm = desi_safe_div(d0, mu2 * (1.0f + mu2));
                if (dm == 0.0f) continue;
                const float n_val = Jaref_w[efcid0] * mu;
                float uhat[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                int rows[6] = {{efcid0, efcid0, efcid0, efcid0, efcid0, efcid0}};
                float tt = 0.0f;
                for (int d = 1; d < dim; ++d) {{
                    const int r_d = args.contact_efc_addr[static_cast<size_t>(conid) * s0_cea + d];
                    rows[d] = r_d;
                    if (r_d >= 0 && r_d < nefc) {{
                        const float uj = Jaref_w[r_d] * fric[d - 1];
                        uhat[d] = uj;
                        tt += uj * uj;
                    }}
                }}
                const float t = fmaxf(sqrtf(tt), kMjMinval);
                const float inv_t = desi_safe_div(1.0f, t);
                for (int d = 1; d < dim; ++d) uhat[d] *= inv_t;
                const float mu_n_over_t = mu * n_val * inv_t;
                const float tangent_diag = mu2 - mu_n_over_t;
                for (int entry = lane; entry < kTriNv; entry += 32) {{
                    const int col = desi_tri_col(entry);
                    const int row = entry - ((col * (col + 1)) >> 1);
                    const float z0_r = mu * J_w[static_cast<size_t>(efcid0) * s1_J + row];
                    const float z0_c = mu * J_w[static_cast<size_t>(efcid0) * s1_J + col];
                    float p_r = 0.0f, p_c = 0.0f, tdot = 0.0f;
                    for (int d = 1; d < dim; ++d) {{
                        if (rows[d] >= 0 && rows[d] < nefc) {{
                            const float z_r = fric[d - 1] * J_w[static_cast<size_t>(rows[d]) * s1_J + row];
                            const float z_c = fric[d - 1] * J_w[static_cast<size_t>(rows[d]) * s1_J + col];
                            p_r += uhat[d] * z_r;
                            p_c += uhat[d] * z_c;
                            tdot += z_r * z_c;
                        }}
                    }}
                    const float hval = dm * (
                        z0_r * z0_c - mu * (z0_r * p_c + z0_c * p_r)
                        + mu_n_over_t * p_r * p_c + tangent_diag * tdot);
                    if (hval != 0.0f) H_tri[entry] += hval;
                }}
            }}
        }}
    }}
    desi_wave_barrier();

    // 6. Cholesky solve directly from H_tri in LDS (no global H write needed for elliptic!)
    float sol0 = g0, sol1 = g1;
    auto load_tri = [&](int row, int col) -> float {{
        const int r_i = kUpper ? col : row;
        const int c_i = kUpper ? row : col;
        if (static_cast<unsigned int>(r_i) >= static_cast<unsigned int>(kTileSize)
            || static_cast<unsigned int>(c_i) >= static_cast<unsigned int>(kTileSize)) {{
            return 0.0f;
        }}
        const int lo = (r_i < c_i) ? r_i : c_i;
        const int hi = (r_i < c_i) ? c_i : r_i;
        return H_tri[((hi * (hi + 1)) >> 1) + lo];
    }};
    auto noop_store = [](const float*, const float*, const float*) {{}};
    wp::hip_wave32_cholesky_solve_reg_core<kTileSize, kUpper>(sol0, sol1, load_tri, noop_store);

    const float ss0 = (lane < kTileSize) ? (sol0 * sol0) : 0.0f;
    const float gs0 = (lane < kTileSize) ? (g0 * sol0) : 0.0f;
    const float ss1 = (kTileSize > 32 && (lane + 32) < kTileSize) ? (sol1 * sol1) : 0.0f;
    const float gs1 = (kTileSize > 32 && (lane + 32) < kTileSize) ? (g1 * sol1) : 0.0f;
    const float sdot = desi_wave_sum(ss0 + ss1);
    const float ndec = desi_wave_sum(gs0 + gs1);

    float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
    if (has0) search_w[lane] = -sol0;
    if (has1) search_w[lane + 32] = -sol1;
    if (lane == 0) {{
        args.grad_dot[w] = grad_dot;
        args.search_dot[w] = sdot;
        args.newton_decrement[w] = ndec;
        args.grad_scale[w] = 1.0f;
    }}
}}
"""
    return kernel_name, src


def get_or_compile_dense_elliptic_solve_init(
    device,
    runtime,
    *,
    tile_size: int,
    nv_const: int,
    upper: bool,
    ct_elliptic: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    st_cone: int,
) -> int | None:
    """Compile (or load from disk/memory cache) the dense elliptic solver-init wave32 kernel."""
    key = (
        int(device.ordinal), int(tile_size), int(nv_const), bool(upper),
        int(ct_elliptic), int(st_sat), int(st_quad), int(st_lneg), int(st_lpos), int(st_cone),
    )
    cached = _DENSE_ELLIPTIC_INIT_CACHE.get(key)
    if cached is not None:
        return cached[1]

    kernel_name, src = _emit_dense_elliptic_solve_init_cu(
        tile_size=tile_size,
        nv_const=nv_const,
        upper=upper,
        ct_elliptic=ct_elliptic,
        st_sat=st_sat,
        st_quad=st_quad,
        st_lneg=st_lneg,
        st_lpos=st_lpos,
        st_cone=st_cone,
    )

    arch_str = device.arch_str
    h = hashlib.sha256((arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    cache_root = os.path.join(warp.config.kernel_cache_dir, f"hip_dense_elliptic_init_{h}")
    os.makedirs(cache_root, exist_ok=True)
    cu_path = os.path.join(cache_root, f"{kernel_name}.cu")
    hsaco_path = os.path.join(cache_root, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = cu_path + f".tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = hsaco_path + f".tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        _wp_build.build_cuda(
            cu_path,
            arch_str,
            tmp_hsaco,
            pch_dir=None,
            config="release",
            optimization_level=3,
            verify_fp=False,
            fast_math=True,
            fuse_fp=True,
            use_precompiled_headers=False,
        )
        os.replace(tmp_hsaco, hsaco_path)

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _DENSE_ELLIPTIC_INIT_CACHE[key] = (mod_int, fn_int)
    return fn_int


# ---------------------------------------------------------------------------
# 6. High-DOF Multi-Wave Persistent Sparse Pyramidal Solver (48 < nv <= 96)
# ---------------------------------------------------------------------------


def match_mul_jac_vec_sparse_noncompact(adj) -> dict[str, Any] | None:
    """Structurally match `_mul_jac_vec_kernel(is_sparse=True, compact=False, subtract_aref=True/False)`."""
    if adj.kernel_dim != 3 or adj.uses_grad_call or adj.deterministic.enabled or adj.tree is None or not adj.tree.body:
        return None
    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 4:
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    if not (
        isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Tuple)
        and len(body[0].targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in body[0].targets[0].elts)
        and _is_wp_call(adj, body[0].value, "tid")
    ):
        return None
    w_name = body[0].targets[0].elts[0].id
    if not (
        isinstance(body[1], ast.If)
        and not body[1].orelse
        and len(body[1].body) == 1
        and isinstance(body[1].body[0], ast.Return)
    ):
        return None
    skip_idx = _match_1d_sub(body[1].test, w_name, arg_map, wp_bool)
    if skip_idx is None:
        return None
    nefc_idx = njmax_idx = None
    if (
        isinstance(body[2], ast.Assign)
        and isinstance(body[2].value, ast.Call)
        and _is_wp_call(adj, body[2].value, "min")
        and len(body[2].value.args) == 2
    ):
        a0, a1 = body[2].value.args
        c0 = _match_1d_sub(a0, w_name, arg_map, int32)
        c1 = _match_1d_sub(a1, w_name, arg_map, int32)
        if c0 is not None and isinstance(a1, ast.Name) and a1.id in arg_map and arg_map[a1.id][1] == int32:
            nefc_idx, njmax_idx = c0, arg_map[a1.id][0]
        elif c1 is not None and isinstance(a0, ast.Name) and a0.id in arg_map and arg_map[a0.id][1] == int32:
            nefc_idx, njmax_idx = c1, arg_map[a0.id][0]
    if nefc_idx is None or njmax_idx is None:
        return None
    if not isinstance(body[3], ast.For) or not isinstance(body[3].target, ast.Name):
        return None
    efc_v = body[3].target.id
    rownnz_idx = rowadr_idx = colind_idx = j_idx = vec_idx = out_idx = None
    aref_idx = -1
    for stmt in body[3].body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.Call)
            and len(stmt.value.args) == 7
        ):
            ca = stmt.value.args
            if (
                all(isinstance(ca[k], ast.Name) and ca[k].id in arg_map for k in (0, 1, 2, 3, 6))
                and isinstance(ca[4], ast.Name)
                and ca[4].id == w_name
                and isinstance(ca[5], ast.Name)
                and ca[5].id == efc_v
            ):
                r0, t0 = arg_map[ca[0].id]
                r1, t1 = arg_map[ca[1].id]
                r2, t2 = arg_map[ca[2].id]
                r3, t3 = arg_map[ca[3].id]
                r6, t6 = arg_map[ca[6].id]
                if (
                    matches_array_class(t0, array) and t0.ndim == 2 and t0.dtype == int32
                    and matches_array_class(t1, array) and t1.ndim == 2 and t1.dtype == int32
                    and matches_array_class(t2, array) and t2.ndim == 3 and t2.dtype == int32
                    and matches_array_class(t3, array) and t3.ndim == 3 and t3.dtype == float32
                    and matches_array_class(t6, array) and t6.ndim == 2 and t6.dtype == float32
                ):
                    rownnz_idx, rowadr_idx, colind_idx, j_idx, vec_idx = r0, r1, r2, r3, r6
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Sub):
            ar = _match_2d_sub(stmt.value, w_name, efc_v, arg_map, float32)
            if ar is None:
                return None
            aref_idx = ar
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            o = _match_2d_sub(stmt.targets[0], w_name, efc_v, arg_map, float32)
            if o is not None:
                out_idx = o
    if any(x is None for x in (rownnz_idx, rowadr_idx, colind_idx, j_idx, vec_idx, out_idx)):
        return None
    return {
        "role": "mul_jac_vec_sparse_noncompact",
        "nefc_idx": int(nefc_idx),
        "rownnz_idx": int(rownnz_idx),
        "rowadr_idx": int(rowadr_idx),
        "colind_idx": int(colind_idx),
        "j_idx": int(j_idx),
        "njmax_idx": int(njmax_idx),
        "vec_idx": int(vec_idx),
        "skip_idx": int(skip_idx),
        "out_idx": int(out_idx),
        "aref_idx": int(aref_idx),
        "num_args": len(adj.args),
    }


_MW_SPARSE_PYR_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}


def _emit_persistent_sparse_pyramidal_mw_cu(
    nv_const: int,
    ls_iterations: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    rc_cap: int = 192,
    always_rc: bool = False,
    fuse_init: bool = False,
    fallback_queue: bool = False,
    lds_hl: bool = False,
) -> tuple[str, str]:
    always_rc_s = "true" if always_rc else "false"
    fuse_init_s = "true" if fuse_init else "false"
    fbq_s = "true" if fallback_queue else "false"
    lds_hl_s = "true" if lds_hl else "false"
    # The direct 128-column factorization needs more registers. Relax the
    # occupancy bound for that path to reduce scratch spills.
    min_blocks = 4 if nv_const > 96 else 8
    fi_suf = "_fi1" if fuse_init else ""
    fbq_suf = "_fbq1" if fallback_queue else ""
    lds_suf = "_lds1" if lds_hl else ""
    tri_nv = (nv_const * (nv_const + 1)) >> 1
    kernel_name = (
        f"wp_hip_persistent_bchol96_sp_pyr_nv{nv_const}_ls{ls_iterations}"
        f"_rc{rc_cap}_ar{int(always_rc)}{fi_suf}{fbq_suf}{lds_suf}"
    )
    column_calls = "\n    ".join(f"column(wp_chol_column<{i}>{{}});" for i in range(32))
    src = f"""#define WP_NO_BFLOAT16
#define WP_TILE_BLOCK_DIM 32
#define WP_NO_CRT
#include "builtin.h"

struct PersistentSolveArgs {{
    const wp::int32* M_mulm_rowadr;
    const wp::uint64* M_mulm_entry;
    const float* M_in;
    const float* opt_tol;
    const float* opt_ls_tol;
    const wp::int32* ne_in;
    const wp::int32* nf_in;
    const wp::int32* nefc_in;
    const float* qfrc_smooth;
    const wp::int32* efc_J_rownnz;
    const wp::int32* efc_J_rowadr;
    const wp::int32* efc_J_colind;
    const float* efc_J;
    const float* efc_D;
    const float* efc_frictionloss;
    const float* inertia_scale;
    unsigned char* search_unchanged;
    float* Jaref;
    float* search;
    float* search_dot;
    float* mv;
    float* jv;
    unsigned char* done;
    float* qacc;
    float* Ma;
    wp::int32* overflow;
    float* improvement;
    float* alpha;
    unsigned char* ls_exhausted;
    float* qfrc_constraint;
    float* efc_force;
    wp::int32* efc_state;
    wp::int32* quad_changed_ids;
    wp::int32* quad_changed_count;
    wp::int32* state_changed_count;
    float* grad;
    float* grad_dot;
    float* newton_decrement;
    float* grad_scale;
    float* H;
    wp::int32* solver_niter;
    wp::int32* nsolving;
    float* Hfactor;           // reuses M_colind slot
    wp::int32* fb_buf;        // reuses M_hinit_i slot
    const float* efc_aref;

    wp::int32 nworld;
    wp::int32 nv;
    wp::int32 njmax;
    wp::int32 opt_iterations;
    wp::int32 opt_tol_len;
    wp::int32 opt_ls_tol_len;
    wp::int32 overflow_ls_bit;
    wp::int32 overflow_iter_bit;
    wp::int32 h_shape1;       // matrix_size (e.g. 96)
    wp::int32 h_shape2;
    wp::int32 j_flat_len;
    wp::int32 qids_cols;
    wp::int32 s0_M;
    wp::int32 s0_qfrc_smooth;
    wp::int32 s0_rownnz;
    wp::int32 s0_rowadr;
    wp::int32 s0_colind;
    wp::int32 s0_J;
    wp::int32 s0_D;
    wp::int32 s0_floss;
    wp::int32 s0_Jaref;
    wp::int32 s0_search;
    wp::int32 s0_mv;
    wp::int32 s0_jv;
    wp::int32 s0_qacc;
    wp::int32 s0_Ma;
    wp::int32 s0_qfrc_constraint;
    wp::int32 s0_efc_force;
    wp::int32 s0_efc_state;
    wp::int32 s0_qids;
    wp::int32 s0_grad;
    wp::int32 s0_H;
    wp::int32 s1_H;
    wp::int32 s1_Hfactor;     // reuses s1_J slot
    wp::int32 s0_Hfactor;     // reuses nC slot
    wp::int32 s0_aref;
}};

namespace {{

constexpr int kNv = {nv_const};
constexpr int kTriNv = {tri_nv};
constexpr int kLsIters = {ls_iterations};
constexpr int kRcCap = {rc_cap};
constexpr int kRcSlots = {(rc_cap + 31) // 32};
constexpr bool kAlwaysRc = {always_rc_s};
constexpr bool kCacheDInLds = true;
constexpr int kLdsDLen = kCacheDInLds ? kRcCap : 1;
constexpr bool kFuseInit = {fuse_init_s};
constexpr bool kFallbackQueue = {fbq_s};
constexpr bool kLdsHL = {lds_hl_s};
constexpr bool kLdsRegChol = kLdsHL && (kNv > 32) && (kNv <= 56);
constexpr bool kRegRhs64 = (kNv <= 64) && !kLdsHL;
constexpr bool kUseDirectBchol = (kNv > 96) || kRegRhs64;
constexpr int kStSat = {st_sat};
constexpr int kStQuad = {st_quad};
constexpr int kStLneg = {st_lneg};
constexpr int kStLpos = {st_lpos};
constexpr float kMjMinval = 1.0e-15f;
constexpr float kMjMaxval = 1.0e10f;
constexpr float kAlphaNoiseEps = 8.0f * 1.1920929e-07f;

__device__ __forceinline__ float mw_safe_div(float x, float y) {{
    return x / ((y != 0.0f) ? y : kMjMinval);
}}

__device__ __forceinline__ void mw_wave_barrier() {{
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}}

__device__ __forceinline__ float mw_wave_sum_f32(float v) {{
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
    const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    return lo + hi;
}}

struct Vec3f {{
    float x, y, z;
    __device__ __forceinline__ Vec3f() : x(0.0f), y(0.0f), z(0.0f) {{}}
    __device__ __forceinline__ Vec3f(float a, float b, float c) : x(a), y(b), z(c) {{}}
    __device__ __forceinline__ Vec3f operator+(const Vec3f& o) const {{ return Vec3f(x + o.x, y + o.y, z + o.z); }}
    __device__ __forceinline__ Vec3f& operator+=(const Vec3f& o) {{ x += o.x; y += o.y; z += o.z; return *this; }}
}};

__device__ __forceinline__ bool mw_in_bracket(const Vec3f& x, const Vec3f& y) {{
    return (x.y < y.y && y.y < 0.0f) || (x.y > y.y && y.y > 0.0f);
}}

__device__ __forceinline__ Vec3f mw_eval_pt(float q1, float q2, float alpha) {{
    float aq2 = alpha * q2;
    return Vec3f(alpha * aq2 + alpha * q1, 2.0f * aq2 + q1, 2.0f * q2);
}}

__device__ __forceinline__ Vec3f mw_eval_direct_shifted(float jaref, float jv, float d, float alpha, float offset) {{
    float jvD = jv * d;
    float h = jv * jvD;
    float ah = alpha * h;
    return Vec3f(alpha * (jvD * jaref + 0.5f * ah) + offset, jvD * jaref + ah, h);
}}

__device__ __forceinline__ float mw_floss_cost_diff(float start, float dx, float f, float rf, float d) {{
    float x = start + dx;
    if (-rf < start && start < rf && -rf < x && x < rf) {{
        return 0.5f * d * dx * (x + start);
    }}
    if (start <= -rf && x <= -rf) return -f * dx;
    if (start >= rf && x >= rf) return f * dx;
    if (-rf < start && start < rf) {{
        float gap = (x >= rf) ? (rf - start) : (rf + start);
        return ((x >= rf) ? (f * dx) : (-f * dx)) - 0.5f * d * gap * gap;
    }}
    if (-rf < x && x < rf) {{
        float abs_x = fabsf(x);
        if (x * start >= 0.0f) {{
            float gap = rf - abs_x;
            return ((start >= rf) ? (f * dx) : (-f * dx)) + 0.5f * d * gap * gap;
        }}
        return -(f * (fabsf(start) - rf) + 0.5f * d * (rf - abs_x) * (rf + abs_x));
    }}
    return ((x >= rf) ? f : -f) * (x + start);
}}

__device__ __forceinline__ Vec3f mw_floss_shifted_one(
    float start, float dx, float f, float rf, float d, float jvD, float h, float f_jv)
{{
    float x = start + dx;
    float cost = mw_floss_cost_diff(start, dx, f, rf, d);
    if (-rf < x && x < rf) return Vec3f(cost, jvD * x, h);
    if (x <= -rf) return Vec3f(cost, -f_jv, 0.0f);
    return Vec3f(cost, f_jv, 0.0f);
}}

__device__ __forceinline__ Vec3f mw_eval_efc_alpha0(
    int efcid, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        if (ja < 0.0f) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }}
        return Vec3f(0.0f, 0.0f, 0.0f);
    }}
    if (efcid >= ne) {{
        float rf = mw_safe_div(fl, d);
        if (-rf < ja && ja < rf) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }} else if (ja <= -rf) {{
            return Vec3f(fl * (-0.5f * rf - ja), -fl * jv, 0.0f);
        }} else {{
            return Vec3f(fl * (-0.5f * rf + ja), fl * jv, 0.0f);
        }}
    }}
    float jvD = jv * d;
    return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
}}

__device__ __forceinline__ Vec3f mw_eval_efc_1alpha(
    int efcid, float alpha, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        float x = ja + alpha * jv;
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        if (x < 0.0f) return mw_eval_direct_shifted(ja, jv, d, alpha, offset);
        return Vec3f(-cost0, 0.0f, 0.0f);
    }}
    if (efcid >= ne) {{
        float rf = mw_safe_div(fl, d);
        float jvD = jv * d;
        return mw_floss_shifted_one(ja, alpha * jv, fl, rf, d, jvD, jv * jvD, fl * jv);
    }}
    return mw_eval_direct_shifted(ja, jv, d, alpha, 0.0f);
}}

__device__ __forceinline__ void mw_eval_efc_3alphas(
    int efcid, float a_lo, float a_hi, float a_mid, int ne, int nf,
    float d, float fl, float ja, float jv,
    Vec3f& out_lo, Vec3f& out_hi, Vec3f& out_mid)
{{
    if (efcid >= ne + nf) {{
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        float jvD = jv * d;
        float g0 = jvD * ja;
        float h = jv * jvD;
        if (ja + a_lo * jv < 0.0f) {{
            float ah = a_lo * h;
            out_lo += Vec3f(a_lo * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_lo.x -= cost0;
        }}
        if (ja + a_hi * jv < 0.0f) {{
            float ah = a_hi * h;
            out_hi += Vec3f(a_hi * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_hi.x -= cost0;
        }}
        if (ja + a_mid * jv < 0.0f) {{
            float ah = a_mid * h;
            out_mid += Vec3f(a_mid * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_mid.x -= cost0;
        }}
        return;
    }}
    if (efcid >= ne) {{
        float rf = mw_safe_div(fl, d);
        float jvD = jv * d;
        float h = jv * jvD;
        float f_jv = fl * jv;
        out_lo += mw_floss_shifted_one(ja, a_lo * jv, fl, rf, d, jvD, h, f_jv);
        out_hi += mw_floss_shifted_one(ja, a_hi * jv, fl, rf, d, jvD, h, f_jv);
        out_mid += mw_floss_shifted_one(ja, a_mid * jv, fl, rf, d, jvD, h, f_jv);
        return;
    }}
    out_lo += mw_eval_direct_shifted(ja, jv, d, a_lo, 0.0f);
    out_hi += mw_eval_direct_shifted(ja, jv, d, a_hi, 0.0f);
    out_mid += mw_eval_direct_shifted(ja, jv, d, a_mid, 0.0f);
}}

__device__ __forceinline__ int mw_off_idx(int tr, int tc) {{
    if constexpr (kNv > 96) {{
        // Store all predecessors of a column in consecutive bits.
        return ((tc * (tc - 1)) >> 1) + tr;
    }} else {{
        return ((tr * (9 - tr)) >> 1) + (tc - 1);
    }}
}}

__device__ __forceinline__ wp::uint32 mw_wave_or_u32(wp::uint32 v) {{
#if defined(__gfx1201__)
    if constexpr (kNv > 96) {{
        asm("v_or_b32_dpp %0, %0, %0 quad_perm:[1,0,3,2]" : "+v"(v));
        asm("v_or_b32_dpp %0, %0, %0 quad_perm:[2,3,0,1]" : "+v"(v));
        asm("v_or_b32_dpp %0, %0, %0 row_xmask:4" : "+v"(v));
        asm("v_or_b32_dpp %0, %0, %0 row_xmask:8" : "+v"(v));
        return __builtin_amdgcn_readlane(v, 0) | __builtin_amdgcn_readlane(v, 16);
    }}
#endif
    v |= __shfl_xor(v, 16, 32);
    v |= __shfl_xor(v, 8, 32);
    v |= __shfl_xor(v, 4, 32);
    v |= __shfl_xor(v, 2, 32);
    v |= __shfl_xor(v, 1, 32);
    return v;
}}

__device__ __forceinline__ wp::vec_t<2, float> mw_bchol_mode0(
    float* H_w, float* U_w, float* grad_w, float* search_w, wp::uint32* sb_ptr,
    int mat_n, int h_shape2, int s1_H, int s1_U)
{{
    wp::array_t<float> arr_H;
    arr_H.data = H_w; arr_H.grad = nullptr;
    arr_H.shape[0] = mat_n; arr_H.shape[1] = h_shape2;
    arr_H.strides[0] = s1_H * 4; arr_H.strides[1] = 4; arr_H.ndim = 2;

    wp::array_t<float> arr_U;
    arr_U.data = U_w; arr_U.grad = nullptr;
    arr_U.shape[0] = mat_n; arr_U.shape[1] = h_shape2;
    arr_U.strides[0] = s1_U * 4; arr_U.strides[1] = 4; arr_U.ndim = 2;

    wp::array_t<float> arr_b;
    arr_b.data = grad_w; arr_b.grad = nullptr;
    arr_b.shape[0] = mat_n; arr_b.shape[1] = 1;
    arr_b.strides[0] = 4; arr_b.strides[1] = 4; arr_b.ndim = 2;

    wp::array_t<float> arr_x;
    arr_x.data = search_w; arr_x.grad = nullptr;
    arr_x.shape[0] = mat_n; arr_x.shape[1] = 1;
    arr_x.strides[0] = 4; arr_x.strides[1] = 4; arr_x.ndim = 2;

    wp::array_t<wp::uint32> arr_sb;
    arr_sb.data = sb_ptr; arr_sb.grad = nullptr;
    arr_sb.shape[0] = 1; arr_sb.shape[1] = 5;
    arr_sb.strides[0] = 20; arr_sb.strides[1] = 4; arr_sb.ndim = 2;

    wp::vec_t<2, float> sums(0.0f, 0.0f);
    wp::hip_blocked_cholesky_augmented_factorize_solve_96_sideband<true, kNv, 0, true>(
        arr_H, arr_b, mat_n, arr_U, arr_x, arr_sb, 0, &sums);
    return sums;
}}

__device__ __forceinline__ wp::vec_t<2, float> mw_bchol_mode1(
    float* H_w, float* U_w, float* grad_w, float* search_w, wp::uint32* sb_ptr,
    int mat_n, int h_shape2, int s1_H, int s1_U)
{{
    wp::array_t<float> arr_H;
    arr_H.data = H_w; arr_H.grad = nullptr;
    arr_H.shape[0] = mat_n; arr_H.shape[1] = h_shape2;
    arr_H.strides[0] = s1_H * 4; arr_H.strides[1] = 4; arr_H.ndim = 2;

    wp::array_t<float> arr_U;
    arr_U.data = U_w; arr_U.grad = nullptr;
    arr_U.shape[0] = mat_n; arr_U.shape[1] = h_shape2;
    arr_U.strides[0] = s1_U * 4; arr_U.strides[1] = 4; arr_U.ndim = 2;

    wp::array_t<float> arr_b;
    arr_b.data = grad_w; arr_b.grad = nullptr;
    arr_b.shape[0] = mat_n; arr_b.shape[1] = 1;
    arr_b.strides[0] = 4; arr_b.strides[1] = 4; arr_b.ndim = 2;

    wp::array_t<float> arr_x;
    arr_x.data = search_w; arr_x.grad = nullptr;
    arr_x.shape[0] = mat_n; arr_x.shape[1] = 1;
    arr_x.strides[0] = 4; arr_x.strides[1] = 4; arr_x.ndim = 2;

    wp::array_t<wp::uint32> arr_sb;
    arr_sb.data = sb_ptr; arr_sb.grad = nullptr;
    arr_sb.shape[0] = 1; arr_sb.shape[1] = 5;
    arr_sb.strides[0] = 20; arr_sb.strides[1] = 4; arr_sb.ndim = 2;

    wp::vec_t<2, float> sums(0.0f, 0.0f);
    wp::hip_blocked_cholesky_augmented_factorize_solve_96_sideband<true, kNv, 1, true>(
        arr_H, arr_b, mat_n, arr_U, arr_x, arr_sb, 0, &sums);
    return sums;
}}

__device__ __forceinline__ wp::vec_t<2, float> mw_bchol_mode2(
    float* U_w, float* grad_w, float* search_w,
    int mat_n, int h_shape2, int s1_U, wp::uint32 known_nz_mask)
{{
    wp::array_t<float> arr_U;
    arr_U.data = U_w; arr_U.grad = nullptr;
    arr_U.shape[0] = mat_n; arr_U.shape[1] = h_shape2;
    arr_U.strides[0] = s1_U * 4; arr_U.strides[1] = 4; arr_U.ndim = 2;

    wp::array_t<float> arr_b;
    arr_b.data = grad_w; arr_b.grad = nullptr;
    arr_b.shape[0] = mat_n; arr_b.shape[1] = 1;
    arr_b.strides[0] = 4; arr_b.strides[1] = 4; arr_b.ndim = 2;

    wp::array_t<float> arr_x;
    arr_x.data = search_w; arr_x.grad = nullptr;
    arr_x.shape[0] = mat_n; arr_x.shape[1] = 1;
    arr_x.strides[0] = 4; arr_x.strides[1] = 4; arr_x.ndim = 2;

    wp::vec_t<2, float> sums(0.0f, 0.0f);
    wp::hip_blocked_cholesky_solve_96<true, kNv>(
        arr_U, arr_b, mat_n, arr_x, &sums, known_nz_mask);
    return sums;
}}

__device__ __forceinline__ wp::vec_t<2, float> mw_bchol128_factorize_solve(
    const float* __restrict__ a_ptr,
    float* __restrict__ u_ptr,
    const float* __restrict__ b_ptr,
    float* __restrict__ r_ptr,
    int mat_n,
    int a_s0,
    int u_s0,
    wp::uint32 h_nz_mask,
    bool h_nz_valid,
    wp::uint32& u_nz_mask,
    bool& u_valid,
    wp::uint32 dirty0,
    wp::uint32 dirty1,
    wp::uint32 dirty2,
    wp::uint32 dirty3,
    float g0_reg,
    float g1_reg,
    float& s0_reg,
    float& s1_reg)
{{
    using namespace wp::hip_blocked_cholesky_detail;
    const int lane = static_cast<int>(threadIdx.x);
    const int ntiles = kRegRhs64 ? ((kNv + 15) >> 4) : (mat_n >> 4);
    constexpr int kRhsCap = kRegRhs64 ? 64 : 128;
    constexpr int kWs128Bytes = (3 * kTileElems + kRhsCap) * 4;
    float* ws = reinterpret_cast<float*>(wp::tile_shared_storage_t::alloc(kWs128Bytes));
    float* diag_tile = ws;
    float* u_tile_a = ws + kTileElems;
    float* u_tile_b = ws + 2 * kTileElems;
    float* work_tile = u_tile_b;
    float* smem_rhs = ws + 3 * kTileElems;

    auto get_dirty16 = [&](int t) -> unsigned int {{
        // The direct large-system solver needs only one dirty bit per 16-DOF tile.
        if constexpr (kNv > 96) return dirty0 & (1u << t);
        else if constexpr (kRegRhs64) {{
            const unsigned int w = (t < 2) ? dirty0 : dirty1;
            return (w >> ((t & 1) * 16)) & 0xffffu;
        }} else {{
            const unsigned int w = (t < 2) ? dirty0 : ((t < 4) ? dirty1 : ((t < 6) ? dirty2 : dirty3));
            return (w >> ((t & 1) * 16)) & 0xffffu;
        }}
    }};
    auto or_dirty16 = [&](int t, unsigned int bits) {{
        const unsigned int shifted = bits << ((t & 1) * 16);
        if constexpr (kNv > 96) {{
            if (bits) dirty0 |= 1u << t;
        }} else if constexpr (kRegRhs64) {{
            if (t < 2) dirty0 |= shifted;
            else dirty1 |= shifted;
        }} else {{
            if (t < 2) dirty0 |= shifted;
            else if (t < 4) dirty1 |= shifted;
            else if (t < 6) dirty2 |= shifted;
            else dirty3 |= shifted;
        }}
    }};

    const int bi = (lane >> 3) << 2;
    const int bj = (lane & 7) << 1;
    const int v_row = lane & 15;
    const int v_half = lane >> 4;
    const int v_kbase = v_half * 8;

    bool can_reuse = u_valid;
    wp::uint32 prev_nz = u_nz_mask;
    wp::uint32 nz_mask = 0u;
    bool pivot_bad = false;

    while (true) {{
        if constexpr (kRegRhs64) {{
            smem_rhs[lane] = g0_reg;
            smem_rhs[lane + 32] = (lane + 32 < kNv) ? g1_reg : 0.0f;
        }} else {{
            for (int i = lane; i < 128; i += 32) {{
                smem_rhs[i] = (i < kNv) ? b_ptr[i] : 0.0f;
            }}
        }}
        wave32_sync();

        nz_mask = 0u;
        pivot_bad = false;

        for (int tk = 0; tk < ntiles; ++tk) {{
            const int base_k = tk << 4;

            if (can_reuse && (get_dirty16(tk) == 0u)) {{
                load_tile_16x16(diag_tile, u_ptr + base_k * u_s0 + base_k, u_s0, lane);
                wave32_sync();
                const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
                const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
                float val = (lane < 16) ? smem_rhs[base_k + lane] : 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {{
                    if (lane == j && diag != 0.0f) val *= inv_diag;
                    const float pivot = readlane_f32(val, j);
                    if (lane > j && lane < 16) val = fmaf(-diag_tile[j * 16 + lane], pivot, val);
                }}
                if (lane < 16) smem_rhs[base_k + lane] = val;
                wave32_sync();

                for (int ti = tk + 1; ti < ntiles; ++ti) {{
                    const wp::uint32 bit = 1u << mw_off_idx(tk, ti);
                    if (!(prev_nz & bit)) continue;
                    nz_mask |= bit;
                    const int base_i = ti << 4;
                    load_tile_16x16(u_tile_a, u_ptr + base_k * u_s0 + base_i, u_s0, lane);
                    wave32_sync();
                    float acc = 0.0f;
                    const float* y_k = smem_rhs + base_k;
                    #pragma unroll
                    for (int kk = 0; kk < 8; ++kk)
                        acc = fmaf(u_tile_a[(v_kbase + kk) * 16 + v_row], y_k[v_kbase + kk], acc);
                    const float sum_ki = acc + __shfl_xor(acc, 16, 32);
                    if (lane < 16) smem_rhs[base_i + lane] -= sum_ki;
                    wave32_sync();
                }}
                continue;
            }}

            load_tile_16x16(diag_tile, a_ptr + base_k * a_s0 + base_k, a_s0, lane);
            wave32_sync();

            wp::uint32 prior = 0;
            bool has_syrk = false;
            if constexpr (kNv > 96) {{
                prior = (nz_mask >> ((tk * (tk - 1)) >> 1)) & ((1u << tk) - 1u);
                has_syrk = prior != 0;
            }} else {{
                for (int tj = 0; tj < tk; ++tj)
                    has_syrk |= ((nz_mask & (1u << mw_off_idx(tj, tk))) != 0u);
            }}
            if (has_syrk) {{
                float acc[4][2];
                if (bi <= bj + 1) {{
                    #pragma unroll
                    for (int si = 0; si < 4; ++si)
                        #pragma unroll
                        for (int sj = 0; sj < 2; ++sj)
                            acc[si][sj] = diag_tile[(bi + si) * 16 + (bj + sj)];
                }}
                wp::uint32 todo = prior;
                for (int i = 0; (kNv > 96) ? todo != 0u : i < tk; ++i) {{
                    int tj = i;
                    if constexpr (kNv > 96) {{
                        tj = __builtin_ctz(todo);
                        todo &= todo - 1;
                    }} else {{
                        if (!(nz_mask & (1u << mw_off_idx(tj, tk)))) continue;
                    }}
                    const int base_j = tj << 4;
                    load_tile_16x16(u_tile_a, u_ptr + base_j * u_s0 + base_k, u_s0, lane);
                    wave32_sync();
                    if (bi <= bj + 1) {{
                        #pragma unroll 2
                        for (int m = 0; m < 16; ++m) {{
                            const float* row_m = u_tile_a + m * 16;
                            const float4 av = *reinterpret_cast<const float4*>(row_m + bi);
                            const float2 bv = *reinterpret_cast<const float2*>(row_m + bj);
                            acc[0][0] = fmaf(-av.x, bv.x, acc[0][0]);
                            acc[0][1] = fmaf(-av.x, bv.y, acc[0][1]);
                            acc[1][0] = fmaf(-av.y, bv.x, acc[1][0]);
                            acc[1][1] = fmaf(-av.y, bv.y, acc[1][1]);
                            acc[2][0] = fmaf(-av.z, bv.x, acc[2][0]);
                            acc[2][1] = fmaf(-av.z, bv.y, acc[2][1]);
                            acc[3][0] = fmaf(-av.w, bv.x, acc[3][0]);
                            acc[3][1] = fmaf(-av.w, bv.y, acc[3][1]);
                        }}
                    }}
                    wave32_sync();
                }}
                if (bi <= bj + 1) {{
                    #pragma unroll
                    for (int si = 0; si < 4; ++si)
                        #pragma unroll
                        for (int sj = 0; sj < 2; ++sj) {{
                            const int r = bi + si;
                            const int c = bj + sj;
                            if (r <= c) diag_tile[r * 16 + c] = acc[si][sj];
                        }}
                }}
                wave32_sync();
            }}

            {{
                for (int j = 0; j < 16; ++j) {{
                    float val = (lane >= j && lane < 16) ? diag_tile[j * 16 + lane] : 0.0f;
                    if (lane >= j && lane < 16) {{
                        for (int m = 0; m < j; ++m) {{
                            val = fmaf(-diag_tile[m * 16 + lane], diag_tile[m * 16 + j], val);
                        }}
                    }}
                    const float val_jj = readlane_f32(val, j);
                    if (base_k + j < kNv) {{
                        if (!(val_jj > 0.0f) || ((__builtin_bit_cast(unsigned int, val_jj) & 0x7f800000u) == 0x7f800000u))
                            pivot_bad = true;
                    }}
                    const float safe_jj = (base_k + j < kNv) ? fmaxf(val_jj, 1.0e-30f) : 1.0f;
                    const float inv_diag = rsqrtf(safe_jj);
                    const float diag = safe_jj * inv_diag;
                    if (lane < 16) {{
                        diag_tile[j * 16 + lane] = (lane < j) ? 0.0f : ((lane == j) ? diag : ((base_k + j < kNv) ? (val * inv_diag) : 0.0f));
                    }}
                    wave32_sync();
                }}
                if (can_reuse && pivot_bad) break;
                store_tile_16x16(u_ptr + base_k * u_s0 + base_k, diag_tile, u_s0, lane);
            }}

            float inv_diag_k = 1.0f;
            {{
                const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
                inv_diag_k = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
                float val = (lane < 16) ? smem_rhs[base_k + lane] : 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {{
                    if (lane == j && diag != 0.0f) val *= inv_diag_k;
                    const float pivot = readlane_f32(val, j);
                    if (lane > j && lane < 16) val = fmaf(-diag_tile[j * 16 + lane], pivot, val);
                }}
                if (lane < 16) smem_rhs[base_k + lane] = val;
                wave32_sync();
            }}

            for (int ti = tk + 1; ti < ntiles; ++ti) {{
                const int base_i = ti << 4;
                const wp::uint32 tile_bit = 1u << mw_off_idx(tk, ti);
                bool nz = false;
                if (!(h_nz_valid && ((h_nz_mask & tile_bit) == 0u))) {{
                    const unsigned int val_nz = load_tile_16x16_nz(work_tile, a_ptr + base_k * a_s0 + base_i, a_s0, false, lane);
                    nz = (__ballot(val_nz != 0u) != 0ULL);
                }}

                wp::uint32 common = 0;
                bool has_gemm = false;
                if constexpr (kNv > 96) {{
                    common = prior & (nz_mask >> ((ti * (ti - 1)) >> 1));
                    has_gemm = common != 0;
                }} else {{
                    for (int tj = 0; tj < tk; ++tj) {{
                        if ((nz_mask & (1u << mw_off_idx(tj, tk))) && (nz_mask & (1u << mw_off_idx(tj, ti)))) {{
                            has_gemm = true;
                            break;
                        }}
                    }}
                }}

                if (has_gemm) {{
                    wave32_sync();
                    float acc[4][2];
                    #pragma unroll
                    for (int si = 0; si < 4; ++si)
                        #pragma unroll
                        for (int sj = 0; sj < 2; ++sj)
                            acc[si][sj] = nz ? work_tile[(bi + si) * 16 + (bj + sj)] : 0.0f;
                    wave32_sync();
                    for (int i = 0; (kNv > 96) ? common != 0u : i < tk; ++i) {{
                        int tj = i;
                        if constexpr (kNv > 96) {{
                            tj = __builtin_ctz(common);
                            common &= common - 1;
                        }} else {{
                            if (!(nz_mask & (1u << mw_off_idx(tj, tk))) || !(nz_mask & (1u << mw_off_idx(tj, ti))))
                                continue;
                        }}
                        const int base_j = tj << 4;
                        load_tile_16x16(u_tile_a, u_ptr + base_j * u_s0 + base_k, u_s0, lane);
                        load_tile_16x16(u_tile_b, u_ptr + base_j * u_s0 + base_i, u_s0, lane);
                        wave32_sync();
                        #pragma unroll 2
                        for (int m = 0; m < 16; ++m) {{
                            const float* row_k = u_tile_a + m * 16;
                            const float* row_i = u_tile_b + m * 16;
                            const float4 av = *reinterpret_cast<const float4*>(row_k + bi);
                            const float2 bv = *reinterpret_cast<const float2*>(row_i + bj);
                            acc[0][0] = fmaf(-av.x, bv.x, acc[0][0]);
                            acc[0][1] = fmaf(-av.x, bv.y, acc[0][1]);
                            acc[1][0] = fmaf(-av.y, bv.x, acc[1][0]);
                            acc[1][1] = fmaf(-av.y, bv.y, acc[1][1]);
                            acc[2][0] = fmaf(-av.z, bv.x, acc[2][0]);
                            acc[2][1] = fmaf(-av.z, bv.y, acc[2][1]);
                            acc[3][0] = fmaf(-av.w, bv.x, acc[3][0]);
                            acc[3][1] = fmaf(-av.w, bv.y, acc[3][1]);
                        }}
                        wave32_sync();
                    }}
                    #pragma unroll
                    for (int si = 0; si < 4; ++si)
                        #pragma unroll
                        for (int sj = 0; sj < 2; ++sj)
                            work_tile[(bi + si) * 16 + (bj + sj)] = acc[si][sj];
                    nz = true;
                }}

                if (!nz) {{
                    if (can_reuse && ((prev_nz & tile_bit) != 0u)) {{
                        or_dirty16(ti, 0xffffu);
                    }}
                    continue;
                }}

                wave32_sync();
                {{
                    for (int i = 0; i < 16; ++i) {{
                        const float inv_d = readlane_f32(inv_diag_k, i);
                        if (lane < 16) {{
                            float val = work_tile[i * 16 + lane];
                            for (int j = 0; j < i; ++j)
                                val = fmaf(-diag_tile[j * 16 + i], work_tile[j * 16 + lane], val);
                            work_tile[i * 16 + lane] = val * inv_d;
                        }}
                    }}
                }}
                nz_mask |= tile_bit;
                wave32_sync();

                if (can_reuse) {{
                    or_dirty16(ti, 0xffffu);
                }}
                store_tile_16x16(u_ptr + base_k * u_s0 + base_i, work_tile, u_s0, lane);
                {{
                    float acc = 0.0f;
                    const float* y_k = smem_rhs + base_k;
                    #pragma unroll
                    for (int kk = 0; kk < 8; ++kk)
                        acc = fmaf(work_tile[(v_kbase + kk) * 16 + v_row], y_k[v_kbase + kk], acc);
                    const float sum_ki = acc + __shfl_xor(acc, 16, 32);
                    if (lane < 16) smem_rhs[base_i + lane] -= sum_ki;
                }}
                wave32_sync();
            }}
        }}

        if (can_reuse && pivot_bad) {{
            can_reuse = false;
            dirty0 = 0xffffffffu; dirty1 = 0xffffffffu; dirty2 = 0xffffffffu; dirty3 = 0xffffffffu;
            continue;
        }}
        break;
    }}

    for (int ti = ntiles - 1; ti >= 0; --ti) {{
        const int base_i = ti << 4;
        float acc = 0.0f;
        for (int tj = ti + 1; tj < ntiles; ++tj) {{
            if (!(nz_mask & (1u << mw_off_idx(ti, tj)))) continue;
            const int base_j = tj << 4;
            load_tile_16x16(u_tile_a, u_ptr + base_i * u_s0 + base_j, u_s0, lane);
            wave32_sync();
            const float* u_row = u_tile_a + v_row * 16;
            const float* x_j = smem_rhs + base_j;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_row[v_kbase + kk], x_j[v_kbase + kk], acc);
            wave32_sync();
        }}
        const float sum_ij = acc + __shfl_xor(acc, 16, 32);
        if (ti < ntiles - 1) {{
            load_tile_16x16(diag_tile, u_ptr + base_i * u_s0 + base_i, u_s0, lane);
            wave32_sync();
        }}
        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
        float val = (lane < 16) ? (smem_rhs[base_i + lane] - sum_ij) : 0.0f;
        #pragma unroll
        for (int j = 15; j >= 0; --j) {{
            if (lane == j && diag != 0.0f) val *= inv_diag;
            const float pivot = readlane_f32(val, j);
            if (lane < j) val = fmaf(-diag_tile[lane * 16 + j], pivot, val);
        }}
        if (lane < 16) smem_rhs[base_i + lane] = val;
        wave32_sync();
    }}

    float ss = 0.0f;
    float gs = 0.0f;
    if constexpr (kRegRhs64) {{
        const float sol0 = smem_rhs[lane];
        const bool has1_s = (lane + 32 < kNv);
        const float sol1 = has1_s ? smem_rhs[lane + 32] : 0.0f;
        s0_reg = -sol0;
        s1_reg = -sol1;
        ss = sol0 * sol0 + sol1 * sol1;
        gs = g0_reg * sol0 + (has1_s ? (g1_reg * sol1) : 0.0f);
    }} else {{
        for (int i = lane; i < kNv; i += 32) {{
            const float sol = smem_rhs[i];
            const float g = b_ptr[i];
            ss = fmaf(sol, sol, ss);
            gs = fmaf(g, sol, gs);
            r_ptr[i] = -sol;
        }}
    }}
    u_nz_mask = nz_mask;
    u_valid = !pivot_bad;
    wave32_sync();
    wp::tile_shared_storage_t::alloc(-kWs128Bytes);
    return wp::vec_t<2, float>(mw_wave_sum_f32(ss), mw_wave_sum_f32(gs));
}}

__device__ __forceinline__ wp::vec_t<2, float> mw_bchol128_solve(
    const float* __restrict__ u_ptr,
    const float* __restrict__ b_ptr,
    float* __restrict__ r_ptr,
    int mat_n,
    int u_s0,
    wp::uint32 known_nz_mask,
    float g0_reg,
    float g1_reg,
    float& s0_reg,
    float& s1_reg)
{{
    using namespace wp::hip_blocked_cholesky_detail;
    const int lane = static_cast<int>(threadIdx.x);
    const int ntiles = kRegRhs64 ? ((kNv + 15) >> 4) : (mat_n >> 4);
    constexpr int kRhsCap = kRegRhs64 ? 64 : 128;
    constexpr int kWs128Bytes = (3 * kTileElems + kRhsCap) * 4;
    float* ws = reinterpret_cast<float*>(wp::tile_shared_storage_t::alloc(kWs128Bytes));
    float* diag_tile = ws;
    float* u_tile_a = ws + kTileElems;
    float* smem_rhs = ws + 3 * kTileElems;

    if constexpr (kRegRhs64) {{
        smem_rhs[lane] = g0_reg;
        smem_rhs[lane + 32] = (lane + 32 < kNv) ? g1_reg : 0.0f;
    }} else {{
        for (int i = lane; i < 128; i += 32) {{
            smem_rhs[i] = (i < kNv) ? b_ptr[i] : 0.0f;
        }}
    }}
    wave32_sync();

    const int v_row = lane & 15;
    const int v_half = lane >> 4;
    const int v_kbase = v_half * 8;

    for (int tk = 0; tk < ntiles; ++tk) {{
        const int base_k = tk << 4;
        load_tile_16x16(diag_tile, u_ptr + base_k * u_s0 + base_k, u_s0, lane);
        wave32_sync();
        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
        float val = (lane < 16) ? smem_rhs[base_k + lane] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {{
            if (lane == j && diag != 0.0f) val *= inv_diag;
            const float pivot = readlane_f32(val, j);
            if (lane > j && lane < 16) val = fmaf(-diag_tile[j * 16 + lane], pivot, val);
        }}
        if (lane < 16) smem_rhs[base_k + lane] = val;
        wave32_sync();

        for (int ti = tk + 1; ti < ntiles; ++ti) {{
            if (!(known_nz_mask & (1u << mw_off_idx(tk, ti)))) continue;
            const int base_i = ti << 4;
            load_tile_16x16(u_tile_a, u_ptr + base_k * u_s0 + base_i, u_s0, lane);
            wave32_sync();
            float acc = 0.0f;
            const float* y_k = smem_rhs + base_k;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_tile_a[(v_kbase + kk) * 16 + v_row], y_k[v_kbase + kk], acc);
            const float sum_ki = acc + __shfl_xor(acc, 16, 32);
            if (lane < 16) smem_rhs[base_i + lane] -= sum_ki;
            wave32_sync();
        }}
    }}

    for (int ti = ntiles - 1; ti >= 0; --ti) {{
        const int base_i = ti << 4;
        float acc = 0.0f;
        for (int tj = ti + 1; tj < ntiles; ++tj) {{
            if (!(known_nz_mask & (1u << mw_off_idx(ti, tj)))) continue;
            const int base_j = tj << 4;
            load_tile_16x16(u_tile_a, u_ptr + base_i * u_s0 + base_j, u_s0, lane);
            wave32_sync();
            const float* u_row = u_tile_a + v_row * 16;
            const float* x_j = smem_rhs + base_j;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_row[v_kbase + kk], x_j[v_kbase + kk], acc);
            wave32_sync();
        }}
        const float sum_ij = acc + __shfl_xor(acc, 16, 32);
        if (ti < ntiles - 1) {{
            load_tile_16x16(diag_tile, u_ptr + base_i * u_s0 + base_i, u_s0, lane);
            wave32_sync();
        }}
        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
        float val = (lane < 16) ? (smem_rhs[base_i + lane] - sum_ij) : 0.0f;
        #pragma unroll
        for (int j = 15; j >= 0; --j) {{
            if (lane == j && diag != 0.0f) val *= inv_diag;
            const float pivot = readlane_f32(val, j);
            if (lane < j) val = fmaf(-diag_tile[lane * 16 + j], pivot, val);
        }}
        if (lane < 16) smem_rhs[base_i + lane] = val;
        wave32_sync();
    }}

    float ss = 0.0f;
    float gs = 0.0f;
    if constexpr (kRegRhs64) {{
        const float sol0 = smem_rhs[lane];
        const bool has1_s = (lane + 32 < kNv);
        const float sol1 = has1_s ? smem_rhs[lane + 32] : 0.0f;
        s0_reg = -sol0;
        s1_reg = -sol1;
        ss = sol0 * sol0 + sol1 * sol1;
        gs = g0_reg * sol0 + (has1_s ? (g1_reg * sol1) : 0.0f);
    }} else {{
        for (int i = lane; i < kNv; i += 32) {{
            const float sol = smem_rhs[i];
            const float g = b_ptr[i];
            ss = fmaf(sol, sol, ss);
            gs = fmaf(g, sol, gs);
            r_ptr[i] = -sol;
        }}
    }}
    wave32_sync();
    wp::tile_shared_storage_t::alloc(-kWs128Bytes);
    return wp::vec_t<2, float>(mw_wave_sum_f32(ss), mw_wave_sum_f32(gs));
}}

__device__ __forceinline__ float mw_compute_force(const float* fl_w, int efcid, int st, float d_v, float ja_v) {{
    if (st == kStQuad) return -d_v * ja_v;
    if (st == kStSat) return 0.0f;
    const float fl = fl_w[efcid];
    return (st == kStLneg) ? fl : -fl;
}}

__device__ __forceinline__ int lds64_tri_idx(int r, int c) {{
    return r * kNv - ((r * (r - 1)) >> 1) + (c - r);
}}

template <int J> struct wp_chol_column {{ static constexpr int index = J; }};

__device__ __attribute__((noinline)) wp::vec_t<4, float> lds56_reg_chol_solve(
    const float* __restrict__ H_tri,
    float g0,
    float g1,
    int lane)
{{
    constexpr int r = (kNv > 32) ? (kNv - 32) : 1;
    auto readlane = [](float value, int source) {{
        return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
    }};
    auto dpp_sum32 = [](float v) {{
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
        const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
        const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
        return lo + hi;
    }};

    const bool has1 = (lane + 32) < kNv;
    float val0 = g0;
    float val1 = has1 ? g1 : 0.0f;

    float factors[32];
    float my_inv_diag0 = 0.0f;
    float my_solve_inv_diag0 = 1.0f;
    auto column = [&](auto tag) {{
        constexpr int j = decltype(tag)::index;
        const float h_val = (lane >= j) ? H_tri[lds64_tri_idx(j, lane)] : 0.0f;
        auto dot_term = [&](float x, float acc) {{
            // From column 16 onward, every live factor and diagonal is in the
            // upper 16 lanes. DPP broadcasts within this half directly into the FMA.
#if defined(__gfx1201__)
            if constexpr (j >= 16) {{
                asm("v_fmac_f32_dpp %0, %1, %1 row_share:%2" : "+v"(acc) : "v"(x), "n"(j & 15));
                return acc;
            }}
#endif
            return fmaf(x, readlane(x, j), acc);
        }};
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int k = 0;
        #pragma unroll
        for (; k + 3 < j; k += 4) {{
            acc0 = dot_term(factors[k], acc0);
            acc1 = dot_term(factors[k + 1], acc1);
            acc0 = dot_term(factors[k + 2], acc0);
            acc1 = dot_term(factors[k + 3], acc1);
        }}
        #pragma unroll
        for (; k < j; ++k) {{
            acc0 = dot_term(factors[k], acc0);
        }}
        const float value = h_val - (acc0 + acc1);
        const float diag_sq = readlane(value, j);
        const float inv_diag = (diag_sq > 0.0f) ? rsqrtf(diag_sq) : 0.0f;
        const float diag = diag_sq * inv_diag;
        const float solve_inv_diag = (diag_sq > 0.0f) ? inv_diag : 1.0f;
        if (lane == j) {{
            my_inv_diag0 = inv_diag;
            my_solve_inv_diag0 = solve_inv_diag;
            val0 *= solve_inv_diag;
        }}
        factors[j] = (lane == j) ? diag : value * inv_diag;
        const float pivot = readlane(val0, j);
        if (lane > j) val0 = fmaf(-factors[j], pivot, val0);
        __builtin_amdgcn_sched_barrier(0);
    }};
    {column_calls}

    float u01[r];
    wp::uint32 u01_init_bits = 0u;
    #pragma unroll
    for (int c = 0; c < r; ++c) {{
        u01[c] = H_tri[lds64_tri_idx(lane, 32 + c)];
        u01_init_bits |= __builtin_bit_cast(wp::uint32, u01[c]);
    }}
    unsigned int u01_nz = static_cast<unsigned int>(__ballot(u01_init_bits != 0u));
    wp::hip_chol_columns<32>([&](auto tag) {{
        constexpr int j = decltype(tag)::value;
        if ((u01_nz & (1u << j)) != 0u) {{
            if (lane == j) {{
                #pragma unroll
                for (int c = 0; c < r; ++c) u01[c] *= my_inv_diag0;
            }}
            if constexpr (j < 31) {{
                const float neg_lj = (lane > j) ? -factors[j] : 0.0f;
#if defined(__gfx1201__)
                if constexpr (j >= 16) {{
                    #pragma unroll
                    for (int c = 0; c < r; ++c) {{
                        asm("v_fmac_f32_dpp %0, %0, %1 row_share:%2" : "+v"(u01[c]) : "v"(neg_lj), "n"(j & 15));
                    }}
                }} else
#endif
                {{
                    int c = 0;
                    #pragma unroll
                    for (; c + 3 < r; c += 4) {{
                        const float p0 = readlane(u01[c], j);
                        const float p1 = readlane(u01[c + 1], j);
                        const float p2 = readlane(u01[c + 2], j);
                        const float p3 = readlane(u01[c + 3], j);
                        u01[c] = fmaf(neg_lj, p0, u01[c]);
                        u01[c + 1] = fmaf(neg_lj, p1, u01[c + 1]);
                        u01[c + 2] = fmaf(neg_lj, p2, u01[c + 2]);
                        u01[c + 3] = fmaf(neg_lj, p3, u01[c + 3]);
                    }}
                    #pragma unroll
                    for (; c < r; ++c) {{
                        const float piv = readlane(u01[c], j);
                        u01[c] = fmaf(neg_lj, piv, u01[c]);
                    }}
                }}
                u01_nz |= static_cast<unsigned int>(__ballot(lane > j && factors[j] != 0.0f));
            }}
        }}
    }});

    float tail[r];
    #pragma unroll
    for (int j = 0; j < r; ++j) {{
        tail[j] = (lane >= j && lane < r) ? H_tri[lds64_tri_idx(32 + j, 32 + lane)] : 0.0f;
    }}
    wp::uint32 row_bits = 0u;
    #pragma unroll
    for (int c = 0; c < r; ++c) {{
        row_bits |= __builtin_bit_cast(wp::uint32, u01[c]);
    }}
    unsigned int nz_rows = static_cast<unsigned int>(__ballot(row_bits != 0u));
    while (nz_rows != 0u) {{
        const int k = __ffs(nz_rows) - 1;
        nz_rows &= (nz_rows - 1u);
        float uk_arr[r];
        #pragma unroll
        for (int c = 0; c < r; ++c) {{
            uk_arr[c] = readlane(u01[c], k);
        }}
        float uk_lane = 0.0f;
        #pragma unroll
        for (int c = 0; c < r; ++c) {{
            if (lane == c) uk_lane = uk_arr[c];
        }}
        const float y0_k = readlane(val0, k);
        if (lane < r) val1 = fmaf(-uk_lane, y0_k, val1);
        #pragma unroll
        for (int j = 0; j < r; ++j) {{
            tail[j] = fmaf(-uk_arr[j], uk_lane, tail[j]);
        }}
    }}

    float my_solve_inv_diag1 = 1.0f;
    wp::hip_chol_columns<r>([&](auto tag) {{
        constexpr int j = decltype(tag)::value;
        float value = (lane >= j && lane < r) ? tail[j] : 0.0f;
        float acc1 = 0.0f;
#if defined(__gfx1201__)
        if constexpr (r <= 16) {{
            int k = 0;
            #pragma unroll
            for (; k + 1 < j; k += 2) {{
                asm("v_fmac_f32_dpp %0, -%1, %1 row_share:%2" : "+v"(value) : "v"(tail[k]), "n"(j));
                asm("v_fmac_f32_dpp %0, -%1, %1 row_share:%2" : "+v"(acc1) : "v"(tail[k + 1]), "n"(j));
            }}
            value += acc1;
            if constexpr (j & 1) {{
                asm("v_fmac_f32_dpp %0, -%1, %1 row_share:%2" : "+v"(value) : "v"(tail[j - 1]), "n"(j));
            }}
        }} else
#endif
        {{
            int k = 0;
            #pragma unroll
            for (; k + 3 < j; k += 4) {{
                const float f0 = readlane(tail[k], j);
                const float f1 = readlane(tail[k + 1], j);
                const float f2 = readlane(tail[k + 2], j);
                const float f3 = readlane(tail[k + 3], j);
                value = fmaf(-tail[k], f0, value);
                acc1 = fmaf(-tail[k + 1], f1, acc1);
                value = fmaf(-tail[k + 2], f2, value);
                acc1 = fmaf(-tail[k + 3], f3, acc1);
            }}
            value += acc1;
            #pragma unroll
            for (; k < j; ++k) {{
                value = fmaf(-tail[k], readlane(tail[k], j), value);
            }}
        }}
        const float diag_sq = readlane(value, j);
        const float inv_diag = (diag_sq > 0.0f) ? rsqrtf(diag_sq) : 0.0f;
        const float diag = diag_sq * inv_diag;
        const float solve_inv_diag = (diag_sq > 0.0f) ? inv_diag : 1.0f;
        if (lane == j) my_solve_inv_diag1 = solve_inv_diag;
        tail[j] = (lane == j) ? diag : value * inv_diag;
        if (lane == j) val1 *= solve_inv_diag;
        const float pivot = readlane(val1, j);
        if (lane > j && lane < r) val1 = fmaf(-tail[j], pivot, val1);
    }});

    if (lane == r - 1) val1 *= my_solve_inv_diag1;
    #pragma unroll
    for (int i = r - 2; i >= 0; --i) {{
        float dot;
        if (i == r - 2) {{
            dot = readlane(tail[i] * val1, r - 1);
        }} else if constexpr (r <= 16) {{
            float v = (lane > i && lane < r) ? (tail[i] * val1) : 0.0f;
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
            dot = readlane(v, 0);
        }} else {{
            const float prod = (lane > i && lane < r) ? (tail[i] * val1) : 0.0f;
            dot = dpp_sum32(prod);
        }}
        if (lane == i) val1 = (val1 - dot) * my_solve_inv_diag1;
    }}

    {{
        int c = 0;
        #pragma unroll
        for (; c + 3 < r; c += 4) {{
            const float x0 = readlane(val1, c);
            const float x1 = readlane(val1, c + 1);
            const float x2 = readlane(val1, c + 2);
            const float x3 = readlane(val1, c + 3);
            val0 = fmaf(-u01[c], x0, val0);
            val0 = fmaf(-u01[c + 1], x1, val0);
            val0 = fmaf(-u01[c + 2], x2, val0);
            val0 = fmaf(-u01[c + 3], x3, val0);
        }}
        #pragma unroll
        for (; c < r; ++c) {{
            const float xc = readlane(val1, c);
            val0 = fmaf(-u01[c], xc, val0);
        }}
    }}

    if (lane == 31) val0 *= my_solve_inv_diag0;
    #pragma unroll
    for (int i = 30; i >= 0; --i) {{
        float dot;
        if (i == 30) {{
            dot = readlane(factors[30] * val0, 31);
        }} else if (i >= 15) {{
            float v = (lane > i) ? (factors[i] * val0) : 0.0f;
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
            v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
            dot = readlane(v, 16);
        }} else {{
            const float prod = (lane > i) ? (factors[i] * val0) : 0.0f;
            dot = dpp_sum32(prod);
        }}
        if (lane == i) val0 = (val0 - dot) * my_solve_inv_diag0;
    }}

    const float s0_out = -val0;
    const float s1_out = has1 ? -val1 : 0.0f;
    const float sdot = mw_wave_sum_f32(s0_out * s0_out + s1_out * s1_out);
    const float nd = mw_wave_sum_f32(g0 * val0 + (has1 ? g1 * val1 : 0.0f));
    return wp::vec_t<4, float>(sdot, nd, s0_out, s1_out);
}}

__device__ __forceinline__ wp::vec_t<2, float> lds64_chol_factorize_solve(
    const float* __restrict__ H_tri,
    float* __restrict__ L_tri,
    float* __restrict__ inv_d_arr,
    float g0,
    float g1,
    float& s0,
    float& s1,
    int lane,
    bool do_factorize)
{{
    if (do_factorize) {{
        for (int i = lane; i < kTriNv; i += 32) {{
            L_tri[i] = H_tri[i];
        }}
        mw_wave_barrier();
        for (int k = 0; k < kNv; ++k) {{
            const int k_off = k * kNv - ((k * (k - 1)) >> 1);
            const float inv_d = rsqrtf(fmaxf(L_tri[k_off], 1.0e-30f));
            if (lane == 0) {{
                inv_d_arr[k] = inv_d;
            }}
            const int rem = kNv - 1 - k;
            if (lane < rem) L_tri[k_off + 1 + lane] *= inv_d;
            if (lane + 32 < rem) L_tri[k_off + 33 + lane] *= inv_d;
            mw_wave_barrier();
            for (int c = k + 1; c < kNv; ++c) {{
                const float lck = L_tri[k_off + (c - k)];
                if (lck == 0.0f) continue;
                const int c_off = c * kNv - ((c * (c - 1)) >> 1);
                const int clen = kNv - c;
                const int k_base = k_off + (c - k);
                if (lane < clen) L_tri[c_off + lane] = fmaf(-lck, L_tri[k_base + lane], L_tri[c_off + lane]);
                if (lane + 32 < clen) L_tri[c_off + 32 + lane] = fmaf(-lck, L_tri[k_base + 32 + lane], L_tri[c_off + 32 + lane]);
            }}
            mw_wave_barrier();
        }}
    }}
    const int r0 = lane;
    const int r1 = lane + 32;
    const bool has1 = (r1 < kNv);
    float x0 = g0;
    float x1 = has1 ? g1 : 0.0f;
    for (int k = 0; k < kNv; ++k) {{
        const int k_off = k * kNv - ((k * (k - 1)) >> 1);
        const float inv_d = inv_d_arr[k];
        float zk;
        if (k < 32) {{
            if (lane == k) x0 *= inv_d;
            zk = __shfl(x0, k, 32);
        }} else {{
            if (lane == (k - 32)) x1 *= inv_d;
            zk = __shfl(x1, k - 32, 32);
        }}
        if (r0 > k) x0 = fmaf(-L_tri[k_off + (r0 - k)], zk, x0);
        if (has1 && r1 > k) x1 = fmaf(-L_tri[k_off + (r1 - k)], zk, x1);
    }}
    for (int k = kNv - 1; k >= 0; --k) {{
        const int k_off = k * kNv - ((k * (k - 1)) >> 1);
        float prod = (r0 > k) ? (L_tri[k_off + (r0 - k)] * x0) : 0.0f;
        if (has1 && r1 > k) prod = fmaf(L_tri[k_off + (r1 - k)], x1, prod);
        const float sum = mw_wave_sum_f32(prod);
        const float inv_d = inv_d_arr[k];
        if (k < 32) {{
            if (lane == k) x0 = (x0 - sum) * inv_d;
        }} else {{
            if (lane == (k - 32)) x1 = (x1 - sum) * inv_d;
        }}
    }}
    s0 = -x0;
    s1 = has1 ? -x1 : 0.0f;
    const float sdot = mw_wave_sum_f32(s0 * s0 + s1 * s1);
    const float nd = mw_wave_sum_f32(g0 * x0 + (has1 ? g1 * x1 : 0.0f));
    return wp::vec_t<2, float>(sdot, nd);
}}

__device__ __forceinline__ void mw_accum_outer_upper(
    float* __restrict__ H_w, size_t s1_H, int lane, int rnnz, int c_lane, float j_lane, float d,
    wp::uint32& h_tile_nz)
{{
    if (rnnz <= 15) {{
        const int half = (rnnz + 1) >> 1;
        const int slot_half = lane >> 4;
        const int pos = lane & 15;
        for (int t = 0; (t << 1) < half; ++t) {{
            const int k = (t << 1) + slot_half;
            int ia = 0;
            int ib = 0;
            bool valid = false;
            if (k < half && pos <= rnnz) {{
                const int len_first = rnnz - k;
                if (pos < len_first) {{
                    ia = k;
                    ib = k + pos;
                    valid = true;
                }} else {{
                    const int b = rnnz - 1 - k;
                    if (b > k) {{
                        ia = b;
                        ib = b + (pos - len_first);
                        valid = (ib < rnnz);
                    }}
                }}
            }}
            const int ca = __shfl(c_lane, ia, 32);
            const int cb = __shfl(c_lane, ib, 32);
            const float ja = __shfl(j_lane, ia, 32);
            const float jb = __shfl(j_lane, ib, 32);
            if (valid) {{
                const float prod = (d * ja) * jb;
                if (prod != 0.0f) {{
                    const int r = (ca <= cb) ? ca : cb;
                    const int c = (ca <= cb) ? cb : ca;
                    if constexpr (kLdsHL) {{
                        H_w[lds64_tri_idx(r, c)] += prod;
                    }} else {{
                        H_w[static_cast<size_t>(r) * s1_H + c] += prod;
                        const int tr = r >> 4;
                        const int tc = c >> 4;
                        if (tr < tc) h_tile_nz |= (1u << mw_off_idx(tr, tc));
                    }}
                }}
            }}
        }}
    }} else {{
        for (int a = 0; a < rnnz; ++a) {{
            const int ca = __shfl(c_lane, a, 32);
            const float dja = d * __shfl(j_lane, a, 32);
            if (lane >= a && lane < rnnz && dja != 0.0f) {{
                const float prod = dja * j_lane;
                if (prod != 0.0f) {{
                    const int r = (ca <= c_lane) ? ca : c_lane;
                    const int c = (ca <= c_lane) ? c_lane : ca;
                    if constexpr (kLdsHL) {{
                        H_w[lds64_tri_idx(r, c)] += prod;
                    }} else {{
                        H_w[static_cast<size_t>(r) * s1_H + c] += prod;
                        const int tr = r >> 4;
                        const int tc = c >> 4;
                        if (tr < tc) h_tile_nz |= (1u << mw_off_idx(tr, tc));
                    }}
                }}
            }}
        }}
    }}
}}

}}  // namespace

extern "C" __launch_bounds__(32, {min_blocks}) __global__ void {kernel_name}(PersistentSolveArgs args) {{
    __shared__ wp::uint32 lds_sb[5];
    __shared__ float lds_H[kLdsHL ? kTriNv : 1];
    __shared__ float lds_L[(kLdsHL && !kLdsRegChol) ? kTriNv : 1];
    __shared__ float lds_inv_d[(kLdsHL && !kLdsRegChol) ? kNv : 1];

    int w;
    int n_fb = 0;
    if constexpr (kFallbackQueue) {{
        n_fb = args.fb_buf[0];
        if (static_cast<int>(blockIdx.x) >= n_fb) return;
        w = args.fb_buf[2 + static_cast<int>(blockIdx.x)];
    }} else {{
        w = static_cast<int>(blockIdx.x);
        if (w >= args.nworld) return;
    }}
    const int lane = static_cast<int>(threadIdx.x);
    auto fb_finish = [&]() {{
        if constexpr (kFallbackQueue) {{
            __threadfence();
            if (lane == 0) {{
                if (::atomicAdd(&args.fb_buf[1], 1) + 1 == n_fb) {{
                    args.fb_buf[0] = 0;
                    args.fb_buf[1] = 0;
                }}
            }}
        }}
    }};
    wp::tile_shared_storage_t::init();
    float* lds_vec = reinterpret_cast<float*>(wp::tile_shared_storage_t::alloc(0));
    float* lds_jv = lds_vec + kNv;
    float* lds_force = kLdsRegChol ? lds_jv : (lds_jv + kRcCap);
    unsigned short* lds_qids = reinterpret_cast<unsigned short*>(kLdsRegChol ? (lds_jv + kRcCap) : (lds_force + kRcCap));
    float r_ja[kRcSlots];
    float r_d[kRcSlots];
    float r_fl[kRcSlots];
    float r_jv[kRcSlots];
    wp::uint32 r_st = 0u;
    auto get_r_st = [&](int s) -> int {{ return static_cast<int>((r_st >> (s << 1)) & 3u); }};
    auto set_r_st = [&](int s, int v) {{ r_st = (r_st & ~(3u << (s << 1))) | (static_cast<wp::uint32>(v & 3) << (s << 1)); }};
    auto set_r_ja = [&](int slot_s, float v) {{
        #pragma unroll
        for (int _s = 0; _s < kRcSlots; ++_s) {{
            if (_s == slot_s) r_ja[_s] = v;
        }}
    }};
    if (lane < 5) lds_sb[lane] = 0u;
    wp::uint32 h_nz_mask = 0u;
    bool h_nz_valid = false;
    wp::uint32 u128_nz_mask = 0x0fffffffu;
    bool u128_valid = false;
    wp::uint32 cur_d0 = 0xffffffffu, cur_d1 = 0xffffffffu, cur_d2 = 0xffffffffu, cur_d3 = 0xffffffffu;
    const unsigned int lower_mask = (1u << lane) - 1u;

    const int r0 = lane;
    const int r1 = lane + 32;
    const int r2 = lane + 64;
    const int r3 = lane + 96;
    const bool has1 = (kNv > 32) && (r1 < kNv);
    const bool has2 = (kNv > 64) && (r2 < kNv);
    const bool has3 = (kNv > 96) && (r3 < kNv);

    const size_t uw = static_cast<size_t>(w);
    const int ne = args.ne_in[w];
    const int nf = args.nf_in[w];
    const int nefc_raw = args.nefc_in[w];
    const int nefc = (nefc_raw < args.njmax) ? nefc_raw : args.njmax;
    const bool use_rc = kAlwaysRc || (nefc <= kRcCap);

    float ma0 = 0.0f, ma1 = 0.0f, ma2 = 0.0f, ma3 = 0.0f;
    float mv0 = 0.0f, mv1 = 0.0f, mv2 = 0.0f, mv3 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float qa0 = 0.0f, qa1 = 0.0f;
    float qs0 = 0.0f, qs1 = 0.0f;
    float qf0_reg = 0.0f, qf1_reg = 0.0f;
    bool qf_dirty = false;
    float cur_g0 = 0.0f, cur_g1 = 0.0f;
    {{
        const float* __restrict__ qs_w0 = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
        qs0 = qs_w0[r0];
        if (has1) qs1 = qs_w0[r1];
    }}

    int niter = 0;
    float search_dot = 0.0f;
    float grad_dot = 0.0f;
    float ndec = 0.0f;
    float grad_scale = 1.0f;
    bool search_unchanged = false;
    bool jv_dirty = false;

    auto mul_m_from_lds_vec = [&](float& out0, float& out1, float& out2, float& out3) {{
        const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
        {{
            const int st = args.M_mulm_rowadr[r0];
            const int en = args.M_mulm_rowadr[r0 + 1];
            float acc = 0.0f;
            #pragma clang loop unroll_count(4)
            for (int k = st; k < en; ++k) {{
                const wp::uint64 ent = args.M_mulm_entry[k];
                acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
            }}
            out0 = acc;
        }}
        if (has1) {{
            const int st = args.M_mulm_rowadr[r1];
            const int en = args.M_mulm_rowadr[r1 + 1];
            float acc = 0.0f;
            #pragma clang loop unroll_count(4)
            for (int k = st; k < en; ++k) {{
                const wp::uint64 ent = args.M_mulm_entry[k];
                acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
            }}
            out1 = acc;
        }}
        if constexpr (kNv > 64) {{
            if (has2) {{
                const int st = args.M_mulm_rowadr[r2];
                const int en = args.M_mulm_rowadr[r2 + 1];
                float acc = 0.0f;
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
                }}
                out2 = acc;
            }}
        }}
        if constexpr (kNv > 96) {{
            if (has3) {{
                const int st = args.M_mulm_rowadr[r3];
                const int en = args.M_mulm_rowadr[r3 + 1];
                float acc = 0.0f;
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
                }}
                out3 = acc;
            }}
        }}
    }};

    if constexpr (kFuseInit) {{
        const bool is_done = (args.done[w] != 0);
        if (lane == 0) {{
            args.search_unchanged[w] = 0;
            if (w == 0) *args.nsolving = 0;
        }}
        if (is_done && nefc == 0) {{ fb_finish(); return; }}

        {{
            const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
            qa0 = qacc_w[r0];
            lds_vec[r0] = qa0;
            if (has1) {{ qa1 = qacc_w[r1]; lds_vec[r1] = qa1; }}
            if (has2) lds_vec[r2] = qacc_w[r2];
            if (has3) lds_vec[r3] = qacc_w[r3];
            lds_jv[r0] = 0.0f;
            if (has1) lds_jv[r1] = 0.0f;
            if (has2) lds_jv[r2] = 0.0f;
            if (has3) lds_jv[r3] = 0.0f;
        }}
        mw_wave_barrier();

        float* __restrict__ H_w = kLdsHL ? lds_H : (args.H + uw * static_cast<size_t>(args.s0_H));
        const size_t s1_H = static_cast<size_t>(args.s1_H);
        const int mat_n = args.h_shape1;
        if (!is_done) {{
            if constexpr (kLdsHL) {{
                for (int i = lane; i < kTriNv; i += 32) {{
                    lds_H[i] = 0.0f;
                }}
            }} else {{
            const int ntiles = mat_n >> 4;
            if (((reinterpret_cast<unsigned long long>(H_w) & 15ull) == 0ull) && ((s1_H & 3u) == 0u)) {{
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int c4 = (lane & 3) << 2;
                const int r_base = lane >> 2;
                for (int tr = 0; tr < ntiles; ++tr) {{
                    const int br = tr << 4;
                    for (int tc = tr; tc < ntiles; ++tc) {{
                        float* __restrict__ tile_p = H_w + static_cast<size_t>(br) * s1_H + (tc << 4);
                        *reinterpret_cast<float4*>(tile_p + static_cast<size_t>(r_base) * s1_H + c4) = z4;
                        *reinterpret_cast<float4*>(tile_p + static_cast<size_t>(r_base + 8) * s1_H + c4) = z4;
                    }}
                }}
                for (int r = kNv + lane; r < mat_n; r += 32) {{
                    H_w[static_cast<size_t>(r) * s1_H + r] = 1.0f;
                }}
            }} else {{
                for (int r = 0; r < mat_n; ++r) {{
                    float* __restrict__ H_row = H_w + static_cast<size_t>(r) * s1_H;
                    for (int c = r + lane; c < mat_n; c += 32) {{
                        H_row[c] = (r >= kNv && c == r) ? 1.0f : 0.0f;
                    }}
                }}
            }}
            }}
        }}
        h_nz_valid = true;
        wp::uint32 init_tile_nz = 0u;

        {{
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
            const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
            if (use_rc) {{
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int efcid = (s << 5) + lane;
                    if (efcid < nefc) {{
                        r_d[s] = D_w[efcid];
                        r_fl[s] = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    }} else {{
                        r_d[s] = 0.0f;
                        r_fl[s] = 0.0f;
                    }}
                }}
            }}
            const float* __restrict__ aref_w = args.efc_aref + uw * static_cast<size_t>(args.s0_aref);
            float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
            float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
            wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);

            for (int efcid = 0; efcid < nefc; ) {{
                // 32-row-parallel fast path for consecutive rnnz == 1 rows (e.g. DOF friction/limits)
                const int rnnz0 = rownnz_w[efcid];
                if (rnnz0 == 1) {{
                    const int chunk = (nefc - efcid < 32) ? (nefc - efcid) : 32;
                    const int my_e32 = efcid + lane;
                    const int my_r32 = (lane < chunk) ? rownnz_w[my_e32] : 1;
                    const unsigned int non1_mask = static_cast<unsigned int>(__ballot(my_r32 != 1));
                    const int lead1 = (non1_mask == 0u) ? chunk : (__ffs(non1_mask) - 1);
                    if (lead1 >= 4 && (!use_rc || (efcid & 31) == 0)) {{
                        if (lane < lead1) {{
                            const int sid = rowadr_w[my_e32];
                            const int c_v = colind_w[sid];
                            const float j_v = J_w[sid];
                            const float ja = j_v * lds_vec[c_v] - aref_w[my_e32];
                            if (is_done) {{
                                Jaref_w[my_e32] = ja;
                            }} else {{
                                const float d = D_w[my_e32];
                                float f_val = 0.0f;
                                int st = kStSat;
                                if (my_e32 < ne) {{
                                    f_val = -d * ja; st = kStQuad;
                                }} else if (nf > 0 && my_e32 < ne + nf) {{
                                    const float fl = fl_w[my_e32];
                                    const float rf = mw_safe_div(fl, d);
                                    if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                                    else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                                    else {{ f_val = -d * ja; st = kStQuad; }}
                                }} else {{
                                    if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                                }}
                                if (use_rc) {{
                                    const int slot_s = efcid >> 5;
                                    set_r_ja(slot_s, ja);
                                    set_r_st(slot_s, st);
                                }} else {{
                                    Jaref_w[my_e32] = ja;
                                    force_w[my_e32] = f_val;
                                    state_w[my_e32] = st;
                                }}
                                if (f_val != 0.0f) {{
                                    ::atomicAdd(&lds_jv[c_v], j_v * f_val);
                                }}
                                if (st == kStQuad && d != 0.0f) {{
                                    const float prod = (d * j_v) * j_v;
                                    if constexpr (kLdsHL) {{
                                        ::atomicAdd(&H_w[lds64_tri_idx(c_v, c_v)], prod);
                                    }} else {{
                                        ::atomicAdd(&H_w[static_cast<size_t>(c_v) * s1_H + c_v], prod);
                                    }}
                                }}
                            }}
                        }}
                        efcid += lead1;
                        continue;
                    }}
                }}
                const int rnnz1 = (efcid + 1 < nefc) ? rownnz_w[efcid + 1] : 99;
                if (rnnz0 <= 16 && rnnz1 <= 16) {{
                    const int half = lane >> 4;
                    const int sub = lane & 15;
                    const int my_efc = efcid + half;
                    const int my_rnnz = half ? rnnz1 : rnnz0;
                    const int radr = rowadr_w[my_efc];
                    int c_sub = 0;
                    float j_sub = 0.0f;
                    float dp = 0.0f;
                    if (sub < my_rnnz) {{
                        const int sid = radr + sub;
                        c_sub = colind_w[sid];
                        j_sub = J_w[sid];
                        dp = j_sub * lds_vec[c_sub];
                    }}
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x168, 0xf, 0xf, true));
                    const float ja = dp - aref_w[my_efc];
                    if (is_done) {{
                        if (sub == 0) Jaref_w[my_efc] = ja;
                    }} else {{
                        const float d = D_w[my_efc];
                        float f_val = 0.0f;
                        int st = kStSat;
                        if (my_efc < ne) {{
                            f_val = -d * ja; st = kStQuad;
                        }} else if (nf > 0 && my_efc < ne + nf) {{
                            const float fl = fl_w[my_efc];
                            const float rf = mw_safe_div(fl, d);
                            if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                            else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                            else {{ f_val = -d * ja; st = kStQuad; }}
                        }} else {{
                            if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                        }}
                        const float ja0_b = __shfl(ja, 0, 32);
                        const float ja1_b = __shfl(ja, 16, 32);
                        const int st0_b = __builtin_amdgcn_readlane(st, 0);
                        const int st1_b = __builtin_amdgcn_readlane(st, 16);
                        if (use_rc) {{
                            if ((efcid & 31) == lane) {{
                                const int slot_s = efcid >> 5;
                                set_r_ja(slot_s, ja0_b);
                                set_r_st(slot_s, st0_b);
                            }}
                            if (((efcid + 1) & 31) == lane) {{
                                const int slot_s = (efcid + 1) >> 5;
                                set_r_ja(slot_s, ja1_b);
                                set_r_st(slot_s, st1_b);
                            }}
                        }} else if (sub == 0) {{
                            Jaref_w[my_efc] = ja;
                            force_w[my_efc] = f_val;
                            state_w[my_efc] = st;
                        }}
                        if (f_val != 0.0f && sub < my_rnnz) {{
                            ::atomicAdd(&lds_jv[c_sub], j_sub * f_val);
                        }}
                        const float d0_b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, d), 0));
                        const float d1_b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, d), 16));
                        if (st0_b == kStQuad && d0_b != 0.0f) {{
                            mw_accum_outer_upper(H_w, s1_H, lane, rnnz0, c_sub, j_sub, d0_b, init_tile_nz);
                        }}
                        if (st1_b == kStQuad && d1_b != 0.0f) {{
                            const int c1_lane = __shfl(c_sub, (lane & 15) + 16, 32);
                            const float j1_lane = __shfl(j_sub, (lane & 15) + 16, 32);
                            mw_accum_outer_upper(H_w, s1_H, lane, rnnz1, c1_lane, j1_lane, d1_b, init_tile_nz);
                        }}
                    }}
                    efcid += 2;
                    continue;
                }}
                const int rnnz = rnnz0;
                const int radr = rowadr_w[efcid];
                if (rnnz <= 32) {{
                    int c_lane = 0;
                    float j_lane = 0.0f;
                    float dot_part = 0.0f;
                    if (lane < rnnz) {{
                        const int sid = radr + lane;
                        c_lane = colind_w[sid];
                        j_lane = J_w[sid];
                        dot_part = j_lane * lds_vec[c_lane];
                    }}
                    const float ja = mw_wave_sum_f32(dot_part) - aref_w[efcid];
                    if (is_done) {{
                        if (lane == 0) Jaref_w[efcid] = ja;
                    }} else {{
                        const float d = D_w[efcid];
                        float f_val = 0.0f;
                        int st = kStSat;
                        if (efcid < ne) {{
                            f_val = -d * ja; st = kStQuad;
                        }} else if (nf > 0 && efcid < ne + nf) {{
                            const float fl = fl_w[efcid];
                            const float rf = mw_safe_div(fl, d);
                            if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                            else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                            else {{ f_val = -d * ja; st = kStQuad; }}
                        }} else {{
                            if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                        }}
                        if (use_rc) {{
                            if ((efcid & 31) == lane) {{
                                const int slot_s = efcid >> 5;
                                r_ja[slot_s] = ja;
                                set_r_st(slot_s, st);
                            }}
                        }} else if (lane == 0) {{
                            Jaref_w[efcid] = ja;
                            force_w[efcid] = f_val;
                            state_w[efcid] = st;
                        }}
                        if (f_val != 0.0f && lane < rnnz) {{
                            lds_jv[c_lane] += j_lane * f_val;
                        }}
                        if (st == kStQuad && d != 0.0f) {{
                            mw_accum_outer_upper(H_w, s1_H, lane, rnnz, c_lane, j_lane, d, init_tile_nz);
                        }}
                    }}
                }} else {{
                    float dot_part = 0.0f;
                    for (int k = lane; k < rnnz; k += 32) {{
                        const int sid = radr + k;
                        dot_part += J_w[sid] * lds_vec[colind_w[sid]];
                    }}
                    const float ja = mw_wave_sum_f32(dot_part) - aref_w[efcid];
                    if (is_done) {{
                        if (lane == 0) Jaref_w[efcid] = ja;
                    }} else {{
                        const float d = D_w[efcid];
                        float f_val = 0.0f;
                        int st = kStSat;
                        if (efcid < ne) {{
                            f_val = -d * ja; st = kStQuad;
                        }} else if (nf > 0 && efcid < ne + nf) {{
                            const float fl = fl_w[efcid];
                            const float rf = mw_safe_div(fl, d);
                            if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                            else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                            else {{ f_val = -d * ja; st = kStQuad; }}
                        }} else {{
                            if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                        }}
                        if (use_rc) {{
                            if ((efcid & 31) == lane) {{
                                const int slot_s = efcid >> 5;
                                r_ja[slot_s] = ja;
                                set_r_st(slot_s, st);
                            }}
                        }} else if (lane == 0) {{
                            Jaref_w[efcid] = ja;
                            force_w[efcid] = f_val;
                            state_w[efcid] = st;
                        }}
                        if (f_val != 0.0f) {{
                            for (int k = lane; k < rnnz; k += 32) {{
                                const int sid = radr + k;
                                ::atomicAdd(&lds_jv[colind_w[sid]], J_w[sid] * f_val);
                            }}
                        }}
                        if (st == kStQuad && d != 0.0f) {{
                            h_nz_valid = false;
                            for (int a = 0; a < rnnz; ++a) {{
                                const int sa = radr + a;
                                const int ca = colind_w[sa];
                                const float dja = d * J_w[sa];
                                if (dja == 0.0f) continue;
                                for (int b = a + lane; b < rnnz; b += 32) {{
                                    const int sb = radr + b;
                                    const int cb = colind_w[sb];
                                    const int r = (ca <= cb) ? ca : cb;
                                    const int c = (ca <= cb) ? cb : ca;
                                    if constexpr (kLdsHL) {{
                                        ::atomicAdd(&H_w[lds64_tri_idx(r, c)], dja * J_w[sb]);
                                    }} else {{
                                        ::atomicAdd(&H_w[static_cast<size_t>(r) * s1_H + c], dja * J_w[sb]);
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
                efcid += 1;
            }}
        }}
        if (is_done) {{ fb_finish(); return; }}
        mw_wave_barrier();

        {{
            const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
            {{
                const int st = args.M_mulm_rowadr[r0];
                const int en = args.M_mulm_rowadr[r0 + 1];
                const int base_r0 = kLdsHL ? (r0 * kNv - ((r0 * (r0 - 1)) >> 1) - r0) : 0;
                float acc = 0.0f;
                #pragma clang loop unroll_count(4)
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_vec[col], acc);
                    if (col >= r0) {{
                        if constexpr (kLdsHL) {{
                            H_w[base_r0 + col] += mv;
                        }} else {{
                            H_w[static_cast<size_t>(r0) * s1_H + col] += mv;
                            const int tr = r0 >> 4;
                            const int tc = col >> 4;
                            if (tr < tc && mv != 0.0f) init_tile_nz |= (1u << mw_off_idx(tr, tc));
                        }}
                    }}
                }}
                ma0 = acc;
            }}
            if (has1) {{
                const int st = args.M_mulm_rowadr[r1];
                const int en = args.M_mulm_rowadr[r1 + 1];
                const int base_r1 = kLdsHL ? (r1 * kNv - ((r1 * (r1 - 1)) >> 1) - r1) : 0;
                float acc = 0.0f;
                #pragma clang loop unroll_count(4)
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_vec[col], acc);
                    if (col >= r1) {{
                        if constexpr (kLdsHL) {{
                            H_w[base_r1 + col] += mv;
                        }} else {{
                            H_w[static_cast<size_t>(r1) * s1_H + col] += mv;
                            const int tr = r1 >> 4;
                            const int tc = col >> 4;
                            if (tr < tc && mv != 0.0f) init_tile_nz |= (1u << mw_off_idx(tr, tc));
                        }}
                    }}
                }}
                ma1 = acc;
            }}
            if constexpr (kNv > 64) {{
                if (has2) {{
                    const int st = args.M_mulm_rowadr[r2];
                    const int en = args.M_mulm_rowadr[r2 + 1];
                    float acc = 0.0f;
                    for (int k = st; k < en; ++k) {{
                        const wp::uint64 ent = args.M_mulm_entry[k];
                        const int col = static_cast<int>(ent);
                        const float mv = M_w[static_cast<int>(ent >> 32ull)];
                        acc = fmaf(mv, lds_vec[col], acc);
                        if (col >= r2) {{
                            H_w[static_cast<size_t>(r2) * s1_H + col] += mv;
                            const int tr = r2 >> 4;
                            const int tc = col >> 4;
                            if (tr < tc && mv != 0.0f) init_tile_nz |= (1u << mw_off_idx(tr, tc));
                        }}
                    }}
                    ma2 = acc;
                }}
            }}
            if constexpr (kNv > 96) {{
                if (has3) {{
                    const int st = args.M_mulm_rowadr[r3];
                    const int en = args.M_mulm_rowadr[r3 + 1];
                    float acc = 0.0f;
                    for (int k = st; k < en; ++k) {{
                        const wp::uint64 ent = args.M_mulm_entry[k];
                        const int col = static_cast<int>(ent);
                        const float mv = M_w[static_cast<int>(ent >> 32ull)];
                        acc = fmaf(mv, lds_vec[col], acc);
                        if (col >= r3) {{
                            H_w[static_cast<size_t>(r3) * s1_H + col] += mv;
                            const int tr = r3 >> 4;
                            const int tc = col >> 4;
                            if (tr < tc && mv != 0.0f) init_tile_nz |= (1u << mw_off_idx(tr, tc));
                        }}
                    }}
                    ma3 = acc;
                }}
            }}
        }}
        {{
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            float* __restrict__ qf_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
            float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
            const float qf0 = lds_jv[r0];
            const float qf1 = has1 ? lds_jv[r1] : 0.0f;
            const float qf2 = has2 ? lds_jv[r2] : 0.0f;
            const float qf3 = has3 ? lds_jv[r3] : 0.0f;
            const float g0 = (ma0 - qs_w[r0]) - qf0;
            const float g1 = has1 ? ((ma1 - qs_w[r1]) - qf1) : 0.0f;
            const float g2 = has2 ? ((ma2 - qs_w[r2]) - qf2) : 0.0f;
            const float g3 = has3 ? ((ma3 - qs_w[r3]) - qf3) : 0.0f;
            if constexpr (kFuseInit && kNv <= 64) {{
                qf0_reg = qf0;
                qf1_reg = qf1;
                qf_dirty = true;
            }} else {{
                qf_w[r0] = qf0;
                if (has1) qf_w[r1] = qf1;
                if (has2) qf_w[r2] = qf2;
                if (has3) qf_w[r3] = qf3;
            }}
            if constexpr (kLdsHL || kRegRhs64) {{
                cur_g0 = g0;
                cur_g1 = g1;
            }} else {{
                grad_w[r0] = g0;
                if (has1) grad_w[r1] = g1;
                if (has2) grad_w[r2] = g2;
                if (has3) grad_w[r3] = g3;
                if (r2 >= kNv && r2 < mat_n) grad_w[r2] = 0.0f;
                if (r3 >= kNv && r3 < mat_n) grad_w[r3] = 0.0f;
            }}
            grad_dot = mw_wave_sum_f32(g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3);
        }}
        h_nz_mask = mw_wave_or_u32(init_tile_nz);
        if (lane == 0) {{
            lds_sb[1] = h_nz_valid ? (h_nz_mask | (1u << 15)) : 0u;
            lds_sb[4] = lds_sb[1];
        }}
        mw_wave_barrier();

        grad_scale = 1.0f;
        search_unchanged = false;
        niter = args.solver_niter[w];
    }} else {{
        if (args.done[w]) {{
            if (lane == 0) {{
                args.quad_changed_count[w] = 0;
                args.state_changed_count[w] = 0;
                args.search_unchanged[w] = 1;
            }}
            fb_finish();
            return;
        }}
        niter = args.solver_niter[w];
        search_dot = args.search_dot[w];
        grad_dot = args.grad_dot[w];
        ndec = args.newton_decrement[w];
        grad_scale = args.grad_scale[w];
        search_unchanged = (args.search_unchanged[w] != 0);
        {{
            const float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
            const float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
            const float* __restrict__ mv_w = args.mv + uw * static_cast<size_t>(args.s0_mv);
            s0 = search_w[r0]; ma0 = Ma_w[r0]; mv0 = search_unchanged ? mv_w[r0] : 0.0f;
            lds_vec[r0] = s0;
            if (has1) {{ s1 = search_w[r1]; ma1 = Ma_w[r1]; mv1 = search_unchanged ? mv_w[r1] : 0.0f; lds_vec[r1] = s1; }}
            if (has2) {{ s2 = search_w[r2]; ma2 = Ma_w[r2]; mv2 = search_unchanged ? mv_w[r2] : 0.0f; lds_vec[r2] = s2; }}
            if (has3) {{ s3 = search_w[r3]; ma3 = Ma_w[r3]; mv3 = search_unchanged ? mv_w[r3] : 0.0f; lds_vec[r3] = s3; }}
            if constexpr (kLdsHL || kRegRhs64) {{
                const float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                cur_g0 = grad_w[r0];
                cur_g1 = has1 ? grad_w[r1] : 0.0f;
            }}
        }}
        if (use_rc) {{
            const float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
            const float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
            const wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
            const float* __restrict__ D_w0 = args.efc_D + uw * static_cast<size_t>(args.s0_D);
            const float* __restrict__ fl_w0 = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
            #pragma unroll
            for (int s = 0; s < kRcSlots; ++s) {{
                const int efcid = (s << 5) + lane;
                if (efcid < nefc) {{
                    r_ja[s] = Jaref_w[efcid];
                    r_d[s] = D_w0[efcid];
                    r_fl[s] = (nf > 0 && efcid < ne + nf) ? fl_w0[efcid] : 0.0f;
                    set_r_st(s, state_w[efcid]);
                    if (search_unchanged) r_jv[s] = jv_w[efcid];
                }} else {{
                    r_d[s] = 0.0f;
                    r_fl[s] = 0.0f;
                    r_jv[s] = 0.0f;
                }}
            }}
        }}
        mw_wave_barrier();
    }}

    const float tol = args.opt_tol[w % args.opt_tol_len];
    const float ls_tol = args.opt_ls_tol[w % args.opt_ls_tol_len];
    const float scale = args.inertia_scale[w];
    bool need_mul_m = !search_unchanged;
    bool init_pass = kFuseInit;

    while (true) {{
        float alpha = 0.0f;
        float imp = 0.0f;
        bool ls_exhausted = false;
        int qcnt = 0;
        int changed_sum = 0;
        const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
        const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
        float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
        float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);

        if (!init_pass) {{
        // Stage 1 + 2a: mv = M @ search and jv = J @ search
        if (need_mul_m) {{
            mul_m_from_lds_vec(mv0, mv1, mv2, mv3);
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);
            for (int efcid = 0; efcid < nefc; ) {{
                const int chunk = (nefc - efcid < 32) ? (nefc - efcid) : 32;
                const int my_e32 = efcid + lane;
                const int my_r32 = (lane < chunk) ? rownnz_w[my_e32] : 0;
                const int my_a32 = (lane < chunk) ? rowadr_w[my_e32] : 0;
                const unsigned int non1_mask = static_cast<unsigned int>(__ballot(lane < chunk && my_r32 != 1));
                const int lead1 = (non1_mask == 0u) ? chunk : (__ffs(non1_mask) - 1);
                if (lead1 >= 4) {{
                    if (lane < lead1) {{
                        const float dp = J_w[my_a32] * lds_vec[colind_w[my_a32]];
                        if (use_rc) lds_jv[my_e32] = dp;
                        else if constexpr (!kAlwaysRc) jv_w[my_e32] = dp;
                    }}
                    efcid += lead1;
                    continue;
                }}
                if (__ballot(my_r32 > 16) == 0ULL) {{
                    const int half = lane >> 4;
                    const int sub = lane & 15;
                    int i = 0;
                    for (; i + 3 < chunk; i += 4) {{
                        const int n0 = __builtin_amdgcn_readlane(my_r32, i);
                        const int n1 = __builtin_amdgcn_readlane(my_r32, i + 1);
                        const int a0 = __builtin_amdgcn_readlane(my_a32, i);
                        const int a1 = __builtin_amdgcn_readlane(my_a32, i + 1);
                        const int n2 = __builtin_amdgcn_readlane(my_r32, i + 2);
                        const int n3 = __builtin_amdgcn_readlane(my_r32, i + 3);
                        const int a2 = __builtin_amdgcn_readlane(my_a32, i + 2);
                        const int a3 = __builtin_amdgcn_readlane(my_a32, i + 3);
                        const int my_nA = half ? n1 : n0;
                        const int my_aA = half ? a1 : a0;
                        const int my_nB = half ? n3 : n2;
                        const int my_aB = half ? a3 : a2;
                        int cA = 0, cB = 0;
                        float jA = 0.0f, jB = 0.0f;
                        if (sub < my_nA) {{
                            const int sid = my_aA + sub;
                            cA = colind_w[sid];
                            jA = J_w[sid];
                        }}
                        if (sub < my_nB) {{
                            const int sid = my_aB + sub;
                            cB = colind_w[sid];
                            jB = J_w[sid];
                        }}
                        float dpA = (sub < my_nA) ? (jA * lds_vec[cA]) : 0.0f;
                        float dpB = (sub < my_nB) ? (jB * lds_vec[cB]) : 0.0f;
                        dpA += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpA), 0xb1, 0xf, 0xf, true));
                        dpB += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpB), 0xb1, 0xf, 0xf, true));
                        dpA += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpA), 0x4e, 0xf, 0xf, true));
                        dpB += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpB), 0x4e, 0xf, 0xf, true));
                        dpA += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpA), 0x164, 0xf, 0xf, true));
                        dpB += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpB), 0x164, 0xf, 0xf, true));
                        dpA += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpA), 0x168, 0xf, 0xf, true));
                        dpB += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dpB), 0x168, 0xf, 0xf, true));
                        if (sub == 0) {{
                            const int eA = efcid + i + half;
                            const int eB = efcid + i + 2 + half;
                            if (use_rc) {{ lds_jv[eA] = dpA; lds_jv[eB] = dpB; }}
                            else if constexpr (!kAlwaysRc) {{ jv_w[eA] = dpA; jv_w[eB] = dpB; }}
                        }}
                    }}
                    for (; i < chunk; i += 2) {{
                        const int n0 = __builtin_amdgcn_readlane(my_r32, i);
                        const int n1 = (i + 1 < chunk) ? __builtin_amdgcn_readlane(my_r32, i + 1) : 0;
                        const int a0 = __builtin_amdgcn_readlane(my_a32, i);
                        const int a1 = (i + 1 < chunk) ? __builtin_amdgcn_readlane(my_a32, i + 1) : 0;
                        const int my_n = half ? n1 : n0;
                        const int my_a = half ? a1 : a0;
                        float dp = 0.0f;
                        if (sub < my_n) {{
                            const int sid = my_a + sub;
                            dp = J_w[sid] * lds_vec[colind_w[sid]];
                        }}
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x168, 0xf, 0xf, true));
                        if (sub == 0 && (i + half) < chunk) {{
                            const int my_efc = efcid + i + half;
                            if (use_rc) lds_jv[my_efc] = dp;
                            else if constexpr (!kAlwaysRc) jv_w[my_efc] = dp;
                        }}
                    }}
                    efcid += chunk;
                    continue;
                }}
                const int rnnz0 = __builtin_amdgcn_readlane(my_r32, 0);
                const int rnnz1 = (chunk > 1) ? __builtin_amdgcn_readlane(my_r32, 1) : 99;
                if (efcid + 3 < nefc && rnnz0 <= 8 && rnnz1 <= 8 && rownnz_w[efcid + 2] <= 8 && rownnz_w[efcid + 3] <= 8) {{
                    const int qtr = lane >> 3;
                    const int sub = lane & 7;
                    const int my_efc = efcid + qtr;
                    const int rnnz = rownnz_w[my_efc];
                    const int radr = rowadr_w[my_efc];
                    float dp = 0.0f;
                    if (sub < rnnz) {{
                        const int sid = radr + sub;
                        dp = J_w[sid] * lds_vec[colind_w[sid]];
                    }}
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                    if (sub == 0) {{
                        if (use_rc) lds_jv[my_efc] = dp;
                        else if constexpr (!kAlwaysRc) jv_w[my_efc] = dp;
                    }}
                    efcid += 4;
                }} else if (rnnz0 <= 16 && rnnz1 <= 16) {{
                    const int half = lane >> 4;
                    const int sub = lane & 15;
                    const int my_efc = efcid + half;
                    const int rnnz = half ? rnnz1 : rnnz0;
                    const int radr = rowadr_w[my_efc];
                    float dp = 0.0f;
                    if (sub < rnnz) {{
                        const int sid = radr + sub;
                        dp = J_w[sid] * lds_vec[colind_w[sid]];
                    }}
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x168, 0xf, 0xf, true));
                    if (sub == 0) {{
                        if (use_rc) lds_jv[my_efc] = dp;
                        else if constexpr (!kAlwaysRc) jv_w[my_efc] = dp;
                    }}
                    efcid += 2;
                }} else {{
                    const int radr = rowadr_w[efcid];
                    float dot_part = 0.0f;
                    for (int k = lane; k < rnnz0; k += 32) {{
                        const int sid = radr + k;
                        dot_part = fmaf(J_w[sid], lds_vec[colind_w[sid]], dot_part);
                    }}
                    const float jv = mw_wave_sum_f32(dot_part);
                    if (lane == 0) {{
                        if (use_rc) lds_jv[efcid] = jv;
                        else if constexpr (!kAlwaysRc) jv_w[efcid] = jv;
                    }}
                    efcid += 1;
                }}
            }}
            jv_dirty = true;
            mw_wave_barrier();
            if (use_rc) {{
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int efcid = (s << 5) + lane;
                    r_jv[s] = (efcid < nefc) ? lds_jv[efcid] : 0.0f;
                }}
            }}
        }}

        // Stage 2b: Pyramidal iterative linesearch
        const float snorm = sqrtf(search_dot);
        const float gtol = tol * ls_tol * snorm / scale;

        float lg0, lg1;
        {{
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            lg0 = s0 * (ma0 - qs0) + (has1 ? s1 * (ma1 - qs1) : 0.0f) + (has2 ? s2 * (ma2 - qs_w[r2]) : 0.0f) + (has3 ? s3 * (ma3 - qs_w[r3]) : 0.0f);
            lg1 = 0.5f * (s0 * mv0 + (has1 ? s1 * mv1 : 0.0f) + (has2 ? s2 * mv2 : 0.0f) + (has3 ? s3 * mv3 : 0.0f));
        }}

        Vec3f local_p0(0.0f, 0.0f, 0.0f);
        if (use_rc) {{
            #pragma unroll
            for (int s = 0; s < kRcSlots; ++s) {{
                const int efcid = (s << 5) + lane;
                if (efcid >= nefc) break;
                const float d_v = r_d[s];
                const float ja_v = r_ja[s];
                const float jv_v = r_jv[s];
                if (efcid < ne) {{
                    const float jvD = jv_v * d_v;
                    lg0 = fmaf(jvD, ja_v, lg0);
                    lg1 = fmaf(0.5f * jv_v, jvD, lg1);
                }} else {{
                    const float fl = r_fl[s];
                    local_p0 += mw_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }}
        }} else {{
            for (int efcid = lane; efcid < nefc; efcid += 32) {{
                const float d_v = D_w[efcid];
                const float ja_v = Jaref_w[efcid];
                const float jv_v = jv_w[efcid];
                if (efcid < ne) {{
                    const float jvD = jv_v * d_v;
                    lg0 = fmaf(jvD, ja_v, lg0);
                    lg1 = fmaf(0.5f * jv_v, jvD, lg1);
                }} else {{
                    const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_p0 += mw_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }}
        }}

        const float qg1 = mw_wave_sum_f32(lg0);
        const float qg2 = mw_wave_sum_f32(lg1);
        const float r0_s = mw_wave_sum_f32(local_p0.x);
        const float r1_s = mw_wave_sum_f32(local_p0.y);
        const float r2_s = mw_wave_sum_f32(local_p0.z);

        const Vec3f p0(r0_s, qg1 + r1_s, 2.0f * qg2 + r2_s);
        const Vec3f p0_delta(0.0f, p0.y, p0.z);

        const float q1_abs = sqrtf(2.0f * fmaxf(r0_s, 0.0f) * fmaxf(r2_s, 0.0f)) + fabsf(qg1);
        const float gtol_accept = fmaxf(gtol, kAlphaNoiseEps * q1_abs);
        const float noise_floor = kAlphaNoiseEps * fmaxf(1.0f, mw_safe_div(q1_abs, p0.z));

        alpha = 0.0f;
        imp = 0.0f;
        bool ls_converged = (fabsf(p0.y) < kAlphaNoiseEps * q1_abs);
        const float lo_alpha_in = -mw_safe_div(p0.y, p0.z);
        Vec3f lo_in(0.0f, 0.0f, 0.0f);

        if (!ls_converged) {{
            Vec3f local_lo(0.0f, 0.0f, 0.0f);
            if (use_rc) {{
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int efcid = (s << 5) + lane;
                    if (efcid >= nefc) break;
                    if (efcid < ne) continue;
                    const float d_v = r_d[s];
                    const float ja_v = r_ja[s];
                    const float jv_v = r_jv[s];
                    const float fl = r_fl[s];
                    local_lo += mw_eval_efc_1alpha(efcid, lo_alpha_in, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }} else {{
                for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                    const float d_v = D_w[efcid];
                    const float ja_v = Jaref_w[efcid];
                    const float jv_v = jv_w[efcid];
                    const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_lo += mw_eval_efc_1alpha(efcid, lo_alpha_in, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }}
            Vec3f sum_lo(mw_wave_sum_f32(local_lo.x), mw_wave_sum_f32(local_lo.y), mw_wave_sum_f32(local_lo.z));
            lo_in = mw_eval_pt(qg1, qg2, lo_alpha_in) + sum_lo;
            if (fabsf(lo_in.y) < gtol_accept && lo_in.x < 0.0f) {{
                ls_converged = true;
                alpha = lo_alpha_in;
                imp = -lo_in.x;
            }}
        }}

        if (!ls_converged) {{
            const bool lo_less = (lo_in.y < p0.y);
            Vec3f lo = lo_less ? lo_in : p0_delta;
            float lo_alpha = lo_less ? lo_alpha_in : 0.0f;
            Vec3f hi = lo_less ? p0_delta : lo_in;
            float hi_alpha = lo_less ? 0.0f : lo_alpha_in;

            for (int ls_it = 0; ls_it < kLsIters; ++ls_it) {{
                const float lo_next_alpha = lo_alpha - mw_safe_div(lo.y, lo.z);
                const float hi_next_alpha = hi_alpha - mw_safe_div(hi.y, hi.z);
                const float mid_alpha = 0.5f * (lo_alpha + hi_alpha);

                Vec3f loc_lo(0.0f, 0.0f, 0.0f);
                Vec3f loc_hi(0.0f, 0.0f, 0.0f);
                Vec3f loc_mid(0.0f, 0.0f, 0.0f);

                if (use_rc) {{
                    #pragma unroll
                    for (int s = 0; s < kRcSlots; ++s) {{
                        const int efcid = (s << 5) + lane;
                        if (efcid >= nefc) break;
                        if (efcid < ne) continue;
                        const float d_v = r_d[s];
                        const float ja_v = r_ja[s];
                        const float jv_v = r_jv[s];
                        const float fl = r_fl[s];
                        mw_eval_efc_3alphas(
                            efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                            d_v, fl, ja_v, jv_v, loc_lo, loc_hi, loc_mid);
                    }}
                }} else {{
                    for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                        const float d_v = D_w[efcid];
                        const float ja_v = Jaref_w[efcid];
                        const float jv_v = jv_w[efcid];
                        const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        mw_eval_efc_3alphas(
                            efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                            d_v, fl, ja_v, jv_v, loc_lo, loc_hi, loc_mid);
                    }}
                }}

                Vec3f lo_next = mw_eval_pt(qg1, qg2, lo_next_alpha)
                    + Vec3f(mw_wave_sum_f32(loc_lo.x), mw_wave_sum_f32(loc_lo.y), mw_wave_sum_f32(loc_lo.z));
                Vec3f hi_next = mw_eval_pt(qg1, qg2, hi_next_alpha)
                    + Vec3f(mw_wave_sum_f32(loc_hi.x), mw_wave_sum_f32(loc_hi.y), mw_wave_sum_f32(loc_hi.z));
                Vec3f mid = mw_eval_pt(qg1, qg2, mid_alpha)
                    + Vec3f(mw_wave_sum_f32(loc_mid.x), mw_wave_sum_f32(loc_mid.y), mw_wave_sum_f32(loc_mid.z));

                const bool conv_lo = (fabsf(lo_next.y) < gtol_accept && lo_next.x < 0.0f);
                const bool conv_hi = (fabsf(hi_next.y) < gtol_accept && hi_next.x < 0.0f);
                const bool conv_mid = (fabsf(mid.y) < gtol_accept && mid.x < 0.0f);
                const bool converged = conv_lo || conv_hi || conv_mid;
                bool swap_lo = false;
                bool swap_hi = false;

                if (converged) {{
                    Vec3f conv_pt(kMjMaxval, 0.0f, 0.0f);
                    float conv_alpha = 0.0f;
                    if (conv_lo && lo_next.x < conv_pt.x) {{ conv_pt = lo_next; conv_alpha = lo_next_alpha; }}
                    if (conv_hi && hi_next.x < conv_pt.x) {{ conv_pt = hi_next; conv_alpha = hi_next_alpha; }}
                    if (conv_mid && mid.x < conv_pt.x) {{ conv_pt = mid; conv_alpha = mid_alpha; }}
                    lo = conv_pt; lo_alpha = conv_alpha;
                    hi = conv_pt; hi_alpha = conv_alpha;
                }} else {{
                    const bool s_lo_1 = mw_in_bracket(lo, lo_next);
                    if (s_lo_1) {{ lo = lo_next; lo_alpha = lo_next_alpha; }}
                    const bool s_lo_2 = mw_in_bracket(lo, mid);
                    if (s_lo_2) {{ lo = mid; lo_alpha = mid_alpha; }}
                    const bool s_lo_3 = mw_in_bracket(lo, hi_next);
                    if (s_lo_3) {{ lo = hi_next; lo_alpha = hi_next_alpha; }}
                    swap_lo = s_lo_1 || s_lo_2 || s_lo_3;

                    const bool s_hi_1 = mw_in_bracket(hi, hi_next) || (hi.y < 0.0f && hi_next.y > 0.0f);
                    if (s_hi_1) {{ hi = hi_next; hi_alpha = hi_next_alpha; }}
                    const bool s_hi_2 = mw_in_bracket(hi, mid);
                    if (s_hi_2) {{ hi = mid; hi_alpha = mid_alpha; }}
                    const bool s_hi_3 = mw_in_bracket(hi, lo_next);
                    if (s_hi_3) {{ hi = lo_next; hi_alpha = lo_next_alpha; }}
                    swap_hi = s_hi_1 || s_hi_2 || s_hi_3;
                }}

                const bool ls_done = converged || (!swap_lo && !swap_hi);
                const bool improved = (lo.x < 0.0f) || (hi.x < 0.0f);
                const bool lo_better = (lo.x < hi.x);
                const float best_alpha = lo_better ? lo_alpha : hi_alpha;
                const float best_delta = lo_better ? lo.x : hi.x;
                if (improved) {{
                    alpha = best_alpha;
                    imp = -best_delta;
                }}
                if (ls_done) {{
                    ls_converged = true;
                    break;
                }}
            }}
        }}

        if constexpr (kFuseInit && kNv <= 64) {{
            qa0 = fmaf(alpha, s0, qa0);
            if (has1) qa1 = fmaf(alpha, s1, qa1);
        }} else {{
            float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
            qacc_w[r0] += alpha * s0;
            if (has1) qacc_w[r1] += alpha * s1;
            if (has2) qacc_w[r2] += alpha * s2;
            if (has3) qacc_w[r3] += alpha * s3;
        }}
        ma0 = fmaf(alpha, mv0, ma0);
        ma1 = fmaf(alpha, mv1, ma1);
        ma2 = fmaf(alpha, mv2, ma2);
        ma3 = fmaf(alpha, mv3, ma3);

        ls_exhausted = (fabsf(alpha) < noise_floor);
        if (!ls_converged && lane == 0) {{
            ::atomicOr(&args.overflow[w], args.overflow_ls_bit);
        }}

        // Stage 3: update_efc_pyramidal + wave-ballot compaction
        qcnt = 0;
        changed_sum = ls_exhausted ? 1 : 0;
        {{
            wp::int32* __restrict__ qids_w = args.quad_changed_ids + uw * static_cast<size_t>(args.s0_qids);
            float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
            wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
            for (int base = 0, s = 0; base < nefc; base += 32, ++s) {{
                const int efcid = base + lane;
                bool st_chg = false;
                bool quad_flip = false;
                int st = kStSat;
                if (efcid < nefc) {{
                    float ja_v, d_v;
                    int old_st;
                    if (use_rc) {{
                        ja_v = fmaf(alpha, r_jv[s], r_ja[s]);
                        r_ja[s] = ja_v;
                        d_v = r_d[s];
                        old_st = get_r_st(s);
                    }} else {{
                        ja_v = fmaf(alpha, jv_w[efcid], Jaref_w[efcid]);
                        Jaref_w[efcid] = ja_v;
                        d_v = D_w[efcid];
                        old_st = state_w[efcid];
                    }}
                    float fl_loc = 0.0f;
                    if (efcid < ne) {{
                        st = kStQuad;
                    }} else if (nf > 0 && efcid < ne + nf) {{
                        fl_loc = use_rc ? r_fl[s] : fl_w[efcid];
                        const float rf = mw_safe_div(fl_loc, d_v);
                        if (ja_v <= -rf) st = kStLneg;
                        else if (ja_v >= rf) st = kStLpos;
                        else st = kStQuad;
                    }} else {{
                        if (ja_v < 0.0f) st = kStQuad;
                    }}
                    const float f_val = (st == kStQuad) ? (-d_v * ja_v) : ((st == kStSat) ? 0.0f : ((st == kStLneg) ? fl_loc : -fl_loc));
                    if (use_rc) {{
                        set_r_st(s, st);
                        lds_force[efcid] = f_val;
                    }} else {{
                        force_w[efcid] = f_val;
                        state_w[efcid] = st;
                    }}
                    st_chg = (st != old_st);
                    quad_flip = st_chg && ((st == kStQuad) != (old_st == kStQuad));
                }}
                const unsigned int s_mask = __ballot(st_chg);
                const unsigned int q_mask = __ballot(quad_flip);
                changed_sum += __popc(s_mask);
                if (quad_flip) {{
                    const int slot = qcnt + __popc(q_mask & lower_mask);
                    if (use_rc) lds_qids[slot] = static_cast<unsigned short>(efcid | ((st == kStQuad) ? 0x8000 : 0));
                    else if (slot < args.qids_cols) qids_w[slot] = efcid;
                }}
                qcnt += __popc(q_mask);
            }}
        }}
        mw_wave_barrier();

        search_unchanged = (changed_sum == 0);
        if (search_unchanged) {{
            const float new_sigma = grad_scale - alpha;
            const float ratio = (grad_scale != 0.0f) ? (new_sigma / grad_scale) : 0.0f;
            const float ratio_sq = ratio * ratio;
            grad_dot *= ratio_sq;
            ndec *= ratio_sq;
            grad_scale = new_sigma;
            need_mul_m = false;
        }} else {{
            grad_scale = 1.0f;
            lds_vec[r0] = 0.0f;
            if (has1) lds_vec[r1] = 0.0f;
            if (has2) lds_vec[r2] = 0.0f;
            if (has3) lds_vec[r3] = 0.0f;
            mw_wave_barrier();

            {{
                const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
                const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
                const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
                const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
                const float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
                const wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);

                for (int efcid = 0; efcid < nefc; ) {{
                    const int chunk = (nefc - efcid < 32) ? (nefc - efcid) : 32;
                    const int my_e32 = efcid + lane;
                    const float my_f32 = (lane < chunk) ? (use_rc ? lds_force[my_e32] : force_w[my_e32]) : 0.0f;
                    unsigned int nz_f = static_cast<unsigned int>(__ballot(my_f32 != 0.0f));
                    if (nz_f == 0u) {{
                        efcid += chunk;
                        continue;
                    }}
                    const int my_r32 = (lane < chunk) ? rownnz_w[my_e32] : 0;
                    const int my_a32 = (lane < chunk) ? rowadr_w[my_e32] : 0;
                    const unsigned int non1_mask = static_cast<unsigned int>(__ballot(lane < chunk && my_r32 != 1));
                    const int lead1 = (non1_mask == 0u) ? chunk : (__ffs(non1_mask) - 1);
                    if (lead1 >= 4) {{
                        if (lane < lead1 && my_f32 != 0.0f) {{
                            ::atomicAdd(&lds_vec[colind_w[my_a32]], J_w[my_a32] * my_f32);
                        }}
                        efcid += lead1;
                        continue;
                    }}
                    if (__ballot((my_f32 != 0.0f) && (my_r32 > 16)) == 0ULL) {{
                        const int half = lane >> 4;
                        const int sub = lane & 15;
                        while (nz_f != 0u) {{
                            const int i0 = __ffs(nz_f) - 1;
                            nz_f &= (nz_f - 1u);
                            const int n0 = __builtin_amdgcn_readlane(my_r32, i0);
                            const int a0 = __builtin_amdgcn_readlane(my_a32, i0);
                            const float f0_b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_f32), i0));
                            int n1 = 0, a1 = 0;
                            float f1_b = 0.0f;
                            if (nz_f != 0u) {{
                                const int i1 = __ffs(nz_f) - 1;
                                nz_f &= (nz_f - 1u);
                                n1 = __builtin_amdgcn_readlane(my_r32, i1);
                                a1 = __builtin_amdgcn_readlane(my_a32, i1);
                                f1_b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_f32), i1));
                            }}
                            const int my_n = half ? n1 : n0;
                            const int my_a = half ? a1 : a0;
                            const float my_f = half ? f1_b : f0_b;
                            if (sub < my_n) {{
                                const int sid = my_a + sub;
                                ::atomicAdd(&lds_vec[colind_w[sid]], J_w[sid] * my_f);
                            }}
                        }}
                        efcid += chunk;
                        continue;
                    }}
                    const float f0 = use_rc ? lds_force[efcid] : force_w[efcid];
                    if (f0 == 0.0f) {{ ++efcid; continue; }}
                    const int rnnz0 = __builtin_amdgcn_readlane(my_r32, 0);
                    if (efcid + 1 < nefc && rnnz0 <= 16) {{
                        const float f1 = use_rc ? lds_force[efcid + 1] : force_w[efcid + 1];
                        const int rnnz1 = (f1 != 0.0f) ? rownnz_w[efcid + 1] : 99;
                        if (f1 != 0.0f && rnnz1 <= 16) {{
                            const int half = lane >> 4;
                            const int sub = lane & 15;
                            const int my_efc = efcid + half;
                            const int my_rnnz = half ? rnnz1 : rnnz0;
                            const float f_val = half ? f1 : f0;
                            if (sub < my_rnnz) {{
                                const int sid = rowadr_w[my_efc] + sub;
                                ::atomicAdd(&lds_vec[colind_w[sid]], J_w[sid] * f_val);
                            }}
                            efcid += 2;
                            continue;
                        }}
                    }}
                    const int radr = rowadr_w[efcid];
                    if (rnnz0 <= 32) {{
                        if (lane < rnnz0) {{
                            const int sid = radr + lane;
                            lds_vec[colind_w[sid]] += J_w[sid] * f0;
                        }}
                    }} else {{
                        for (int k = lane; k < rnnz0; k += 32) {{
                            const int sid = radr + k;
                            ::atomicAdd(&lds_vec[colind_w[sid]], J_w[sid] * f0);
                        }}
                    }}
                    efcid += 1;
                }}
                mw_wave_barrier();

                // Compute qfrc_constraint + grad + grad_dot BEFORE Stage 4 so conv_pre_s4 can skip h_incremental too!
                {{
                    const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
                    float* __restrict__ qf_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
                    float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                    const float qf0 = lds_vec[r0];
                    const float qf1 = has1 ? lds_vec[r1] : 0.0f;
                    const float qf2 = has2 ? lds_vec[r2] : 0.0f;
                    const float qf3 = has3 ? lds_vec[r3] : 0.0f;
                    const float g0 = (ma0 - qs0) - qf0;
                    const float g1 = has1 ? ((ma1 - qs1) - qf1) : 0.0f;
                    const float g2 = has2 ? ((ma2 - qs_w[r2]) - qf2) : 0.0f;
                    const float g3 = has3 ? ((ma3 - qs_w[r3]) - qf3) : 0.0f;
                    if constexpr (kFuseInit && kNv <= 64) {{
                        qf0_reg = qf0;
                        qf1_reg = qf1;
                        qf_dirty = true;
                    }} else {{
                        qf_w[r0] = qf0;
                        if (has1) qf_w[r1] = qf1;
                        if (has2) qf_w[r2] = qf2;
                        if (has3) qf_w[r3] = qf3;
                    }}
                    if constexpr (kLdsHL || kRegRhs64) {{
                        cur_g0 = g0;
                        cur_g1 = g1;
                    }} else {{
                        grad_w[r0] = g0;
                        if (has1) grad_w[r1] = g1;
                        if (has2) grad_w[r2] = g2;
                        if (has3) grad_w[r3] = g3;
                        if (r2 >= kNv && r2 < args.h_shape1) grad_w[r2] = 0.0f;
                        if (r3 >= kNv && r3 < args.h_shape1) grad_w[r3] = 0.0f;
                    }}
                    grad_dot = mw_wave_sum_f32(g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3);
                }}

                // Stage 4: h_incremental into upper triangle of H_w (only qcnt rows!) + dirty-row sideband
                const bool skip_s4 = kLdsHL && (!init_pass) && (
                    (niter + 1 >= args.opt_iterations)
                    || (alpha == 0.0f)
                    || (scale * imp > 0.0f && scale * imp < tol)
                    || (scale * sqrtf(grad_dot) < tol));
                if (qcnt > 0 && !skip_s4) {{
                    float* __restrict__ H_w = kLdsHL ? lds_H : (args.H + uw * static_cast<size_t>(args.s0_H));
                    const size_t s1_H = static_cast<size_t>(args.s1_H);
                    const wp::int32* __restrict__ qids_w = args.quad_changed_ids + uw * static_cast<size_t>(args.s0_qids);
                    wp::uint32 d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                    wp::uint32 inc_tile_nz = 0u;
                    for (int qidx = 0; qidx < qcnt; ++qidx) {{
                        int efcid;
                        bool is_quad;
                        if (use_rc) {{
                            const unsigned short qv = lds_qids[qidx];
                            efcid = static_cast<int>(qv & 0x7fffu);
                            is_quad = ((qv & 0x8000u) != 0u);
                        }} else {{
                            efcid = qids_w[qidx];
                            is_quad = (state_w[efcid] == kStQuad);
                        }}
                        const float d = (is_quad ? 1.0f : -1.0f) * D_w[efcid];
                        if (d == 0.0f) continue;
                        const int rnnz = rownnz_w[efcid];
                        const int radr = rowadr_w[efcid];
                        if (rnnz == 1) {{
                            if (lane == 0) {{
                                const int c0 = colind_w[radr];
                                const float j0 = J_w[radr];
                                const float prod = (d * j0) * j0;
                                if constexpr (kLdsHL) {{
                                    H_w[lds64_tri_idx(c0, c0)] += prod;
                                }} else {{
                                    H_w[static_cast<size_t>(c0) * s1_H + c0] += prod;
                                    if constexpr (kNv > 96) {{
                                        if (static_cast<unsigned int>(c0) < 128) d0 |= 1u << (c0 >> 4);
                                    }} else {{
                                        if (c0 < 32) d0 |= (1u << c0);
                                        else if (c0 < 64) d1 |= (1u << (c0 - 32));
                                        else if (c0 < 96) d2 |= (1u << (c0 - 64));
                                        else if (c0 < 128) d3 |= (1u << (c0 - 96));
                                    }}
                                }}
                            }}
                        }} else if (rnnz <= 32) {{
                            int c_lane = 0;
                            float j_lane = 0.0f;
                            if (lane < rnnz) {{
                                const int sid = radr + lane;
                                c_lane = colind_w[sid];
                                j_lane = J_w[sid];
                                if constexpr (kNv > 96) {{
                                    if (static_cast<unsigned int>(c_lane) < 128) d0 |= 1u << (c_lane >> 4);
                                }} else {{
                                    if (c_lane < 32) d0 |= (1u << c_lane);
                                    else if (c_lane < 64) d1 |= (1u << (c_lane - 32));
                                    else if (c_lane < 96) d2 |= (1u << (c_lane - 64));
                                    else if (c_lane < 128) d3 |= (1u << (c_lane - 96));
                                }}
                            }}
                            mw_accum_outer_upper(H_w, s1_H, lane, rnnz, c_lane, j_lane, d, inc_tile_nz);
                        }} else {{
                            h_nz_valid = false;
                            d0 = 0xffffffffu; d1 = 0xffffffffu; d2 = 0xffffffffu; d3 = 0xffffffffu;
                            for (int a = 0; a < rnnz; ++a) {{
                                const int sa = radr + a;
                                const int ca = colind_w[sa];
                                const float dja = d * J_w[sa];
                                if (dja == 0.0f) continue;
                                for (int b = a + lane; b < rnnz; b += 32) {{
                                    const int sb = radr + b;
                                    const int cb = colind_w[sb];
                                    const int r = (ca <= cb) ? ca : cb;
                                    const int c = (ca <= cb) ? cb : ca;
                                    if constexpr (kLdsHL) {{
                                        ::atomicAdd(&H_w[lds64_tri_idx(r, c)], dja * J_w[sb]);
                                    }} else {{
                                        ::atomicAdd(&H_w[static_cast<size_t>(r) * s1_H + c], dja * J_w[sb]);
                                    }}
                                }}
                            }}
                        }}
                    }}
                    if constexpr (!kLdsHL) {{
                        d0 = mw_wave_or_u32(d0);
                        if constexpr (kNv <= 96) {{
                            d1 = mw_wave_or_u32(d1);
                            if constexpr (kNv > 64) d2 = mw_wave_or_u32(d2);
                        }}
                        if constexpr (kUseDirectBchol) {{
                            cur_d0 = d0;
                            if constexpr (kNv <= 96) cur_d1 = d1;
                        }}
                        h_nz_mask |= mw_wave_or_u32(inc_tile_nz);
                        if constexpr (!kUseDirectBchol) {{
                            if (lane == 0) {{
                                const wp::uint32 hnz_w = h_nz_valid ? (h_nz_mask | (1u << 15)) : 0u;
                                lds_sb[4] = hnz_w;
                                if (lds_sb[0] & (1u << 29)) {{
                                    lds_sb[0] |= (1u << 30);
                                    lds_sb[1] = d0;
                                    lds_sb[2] = d1;
                                    lds_sb[3] = d2;
                                }} else {{
                                    lds_sb[1] = hnz_w;
                                    lds_sb[2] = 0u;
                                    lds_sb[3] = 0u;
                                }}
                            }}
                        }}
                    }}
                }}
            }}
            mw_wave_barrier();
        }}
        }} else {{
            search_unchanged = false;
            qcnt = 1;
        }}

        const bool conv_pre_s5 = (!init_pass) && (
            (niter + 1 >= args.opt_iterations)
            || (alpha == 0.0f)
            || (scale * imp > 0.0f && scale * imp < tol)
            || (scale * sqrtf(grad_dot) < tol));
        if (!search_unchanged && !conv_pre_s5) {{
            if constexpr (kLdsRegChol) {{
                const wp::vec_t<4, float> sums = lds56_reg_chol_solve(
                    lds_H, cur_g0, cur_g1, lane);
                search_dot = sums[0];
                ndec = sums[1];
                s0 = sums[2];
                s1 = sums[3];
            }} else if constexpr (kLdsHL) {{
                const wp::vec_t<2, float> sums = lds64_chol_factorize_solve(
                    lds_H, lds_L, lds_inv_d, cur_g0, cur_g1, s0, s1, lane, (qcnt > 0));
                search_dot = sums[0];
                ndec = sums[1];
            }} else {{
                float* __restrict__ H_w = args.H + uw * static_cast<size_t>(args.s0_H);
                float* __restrict__ U_w = args.Hfactor + uw * static_cast<size_t>(args.s0_Hfactor);
                float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
                wp::vec_t<2, float> sums;
                if constexpr (kUseDirectBchol) {{
                    if (qcnt > 0) {{
                        sums = mw_bchol128_factorize_solve(
                            H_w, U_w, grad_w, search_w, args.h_shape1, args.s1_H, args.s1_Hfactor,
                            h_nz_mask, h_nz_valid, u128_nz_mask, u128_valid, cur_d0, cur_d1, cur_d2, cur_d3,
                            cur_g0, cur_g1, s0, s1);
                    }} else {{
                        sums = mw_bchol128_solve(
                            U_w, grad_w, search_w, args.h_shape1, args.s1_Hfactor,
                            u128_valid ? u128_nz_mask : 0x0fffffffu,
                            cur_g0, cur_g1, s0, s1);
                    }}
                }} else {{
                    if (qcnt > 0) {{
                        sums = mw_bchol_mode1(
                            H_w, U_w, grad_w, search_w, lds_sb, args.h_shape1, args.h_shape2, args.s1_H, args.s1_Hfactor);
                    }} else {{
                        const wp::uint32 knz = (lds_sb[0] & (1u << 29)) ? (lds_sb[0] & 0x7fffu) : 0x7fffu;
                        sums = mw_bchol_mode2(
                            U_w, grad_w, search_w, args.h_shape1, args.h_shape2, args.s1_Hfactor, knz);
                    }}
                }}
                search_dot = sums[0];
                ndec = sums[1];
                if constexpr (!kRegRhs64) {{
                    s0 = search_w[r0];
                    s1 = has1 ? search_w[r1] : 0.0f;
                    if constexpr (kNv > 64) s2 = has2 ? search_w[r2] : 0.0f;
                    if constexpr (kNv > 96) s3 = has3 ? search_w[r3] : 0.0f;
                }}
            }}
            need_mul_m = true;
        }}

        // Stage 6: solve_done
        if (init_pass) {{
            init_pass = false;
        }} else {{
        niter += 1;
        const float imp_scaled = scale * imp;
        const float grad_scaled = scale * sqrtf(grad_dot);
        const float model_imp = (scale * 0.5f) * ndec;
        const bool conv = (alpha == 0.0f)
            || (imp_scaled > 0.0f && imp_scaled < tol)
            || (grad_scaled < tol)
            || (model_imp < tol);

        if (conv || niter >= args.opt_iterations) {{
            if constexpr (kFuseInit && kNv <= 64) {{
                float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
                qacc_w[r0] = qa0;
                if (has1) qacc_w[r1] = qa1;
                if (qf_dirty) {{
                    float* __restrict__ qf_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
                    qf_w[r0] = qf0_reg;
                    if (has1) qf_w[r1] = qf1_reg;
                }}
            }}
            float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
            float* __restrict__ mv_w = args.mv + uw * static_cast<size_t>(args.s0_mv);
            Ma_w[r0] = ma0; mv_w[r0] = mv0;
            if (has1) {{ Ma_w[r1] = ma1; mv_w[r1] = mv1; }}
            if (has2) {{ Ma_w[r2] = ma2; mv_w[r2] = mv2; }}
            if (has3) {{ Ma_w[r3] = ma3; mv_w[r3] = mv3; }}
            if constexpr (kLdsHL || kRegRhs64) {{
                float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
                float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
                grad_w[r0] = cur_g0; search_w[r0] = s0;
                if (has1) {{ grad_w[r1] = cur_g1; search_w[r1] = s1; }}
            }}
            if (use_rc) {{
                float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
                wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int efcid = (s << 5) + lane;
                    if (efcid >= nefc) break;
                    const float ja_v = r_ja[s];
                    const int st = get_r_st(s);
                    Jaref_w[efcid] = ja_v;
                    if constexpr (!kFuseInit) {{
                        if (jv_dirty && search_unchanged) jv_w[efcid] = r_jv[s];
                    }}
                    force_w[efcid] = (st == kStQuad) ? (-r_d[s] * ja_v) : ((st == kStSat) ? 0.0f : ((st == kStLneg) ? r_fl[s] : -r_fl[s]));
                    state_w[efcid] = st;
                }}
            }}
            if (lane == 0) {{
                args.improvement[w] = imp;
                args.alpha[w] = alpha;
                args.ls_exhausted[w] = ls_exhausted ? 1 : 0;
                args.search_unchanged[w] = search_unchanged ? 1 : 0;
                args.quad_changed_count[w] = qcnt;
                args.state_changed_count[w] = changed_sum;
                args.grad_dot[w] = grad_dot;
                args.search_dot[w] = search_dot;
                args.newton_decrement[w] = ndec;
                args.grad_scale[w] = grad_scale;
                args.solver_niter[w] = niter;
                if (!conv && niter >= args.opt_iterations) {{
                    ::atomicOr(&args.overflow[w], args.overflow_iter_bit);
                }}
                args.done[w] = 1;
                if constexpr (!kFuseInit) {{
                    ::atomicAdd(args.nsolving, -1);
                }}
            }}
            break;
        }}
        }}

        if (need_mul_m) {{
            lds_vec[r0] = s0;
            if (has1) lds_vec[r1] = s1;
            if (has2) lds_vec[r2] = s2;
            if (has3) lds_vec[r3] = s3;
            mw_wave_barrier();
        }}
    }}
    fb_finish();
}}
"""
    return kernel_name, src

def get_or_compile_persistent_sparse_pyramidal_mw(
    device,
    runtime,
    *,
    nv_const: int,
    ls_iterations: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    rc_cap: int = 192,
    always_rc: bool = False,
    fuse_init: bool = False,
    fallback_queue: bool = False,
    lds_hl: bool = False,
) -> int | None:
    """Compile (or load from disk/memory cache) the multi-wave sparse pyramidal persistent solver."""
    if max(int(st_sat), int(st_quad), int(st_lneg), int(st_lpos)) > 3:
        return None
    arch_str = device.arch_str.partition(":")[0]
    key = (
        int(device.ordinal),
        arch_str,
        int(nv_const),
        int(ls_iterations),
        int(st_sat),
        int(st_quad),
        int(st_lneg),
        int(st_lpos),
        int(rc_cap),
        bool(always_rc),
        bool(fuse_init),
        bool(fallback_queue),
        bool(lds_hl),
    )
    cached = _MW_SPARSE_PYR_CACHE.get(key)
    if cached is not None:
        return cached[1]

    kernel_name, src = _emit_persistent_sparse_pyramidal_mw_cu(
        nv_const=nv_const,
        ls_iterations=ls_iterations,
        st_sat=st_sat,
        st_quad=st_quad,
        st_lneg=st_lneg,
        st_lpos=st_lpos,
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=fuse_init,
        fallback_queue=fallback_queue,
        lds_hl=lds_hl,
    )

    import warp as wp  # noqa: PLC0415

    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    cache_root = os.path.join(wp.config.kernel_cache_dir, "hip_persistent_solver", f"{arch_str}_{src_hash}")
    os.makedirs(cache_root, exist_ok=True)
    cu_path = os.path.join(cache_root, f"{kernel_name}.cu")
    hsaco_path = os.path.join(cache_root, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = cu_path + f".tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = hsaco_path + f".tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        _wp_build.build_cuda(
            cu_path,
            arch_str,
            tmp_hsaco,
            pch_dir=None,
            config="release",
            optimization_level=3,
            verify_fp=False,
            fast_math=True,
            fuse_fp=True,
            use_precompiled_headers=False,
        )
        os.replace(tmp_hsaco, hsaco_path)

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _MW_SPARSE_PYR_CACHE[key] = (mod_int, fn_int)
    return fn_int


_BLKDIAG_SPARSE_PYR_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}


def _emit_persistent_sparse_pyramidal_blkdiag_cu(
    nv_const: int,
    blk_sizes: tuple[int, ...],
    ls_iterations: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    rc_cap: int = 192,
    always_rc: bool = False,
) -> tuple[str, str]:
    n_blocks = len(blk_sizes)
    blk_starts = []
    blk_ends = []
    blk_tri_offs = []
    cur = 0
    tri_cur = 0
    for sz in blk_sizes:
        blk_starts.append(cur)
        cur += sz
        blk_ends.append(cur)
        blk_tri_offs.append(tri_cur)
        tri_cur += (sz * (sz + 1)) >> 1
    total_tri = tri_cur
    blk_max = max(blk_sizes)
    uniform_blk = len(set(blk_sizes)) == 1
    always_rc_s = "true" if always_rc else "false"
    uniform_s = "true" if uniform_blk else "false"
    jv_cap = max(rc_cap, nv_const)
    blk_tag = "_".join(str(x) for x in blk_sizes)
    kernel_name = (
        f"wp_hip_persistent_blkdiag_sp_pyr_nv{nv_const}_b{blk_tag}_ls{ls_iterations}"
        f"_rc{rc_cap}_ar{int(always_rc)}"
    )

    def _pad4(vals: list[int]) -> str:
        p = list(vals) + [0] * (4 - len(vals))
        return ", ".join(str(x) for x in p[:4])

    e0 = blk_ends[0]
    e1 = blk_ends[1] if n_blocks > 1 else nv_const
    e2 = blk_ends[2] if n_blocks > 2 else nv_const

    chol_config = "#define WP_HIP_FUSE_CHOL_ROWS\n" if blk_max <= 48 else ""
    src = f"""{chol_config}#define WP_NO_BFLOAT16
#define WP_TILE_BLOCK_DIM 32
#define WP_NO_CRT
#include "builtin.h"

struct PersistentSolveArgs {{
    const wp::int32* M_mulm_rowadr;
    const wp::uint64* M_mulm_entry;
    const float* M_in;
    const float* opt_tol;
    const float* opt_ls_tol;
    const wp::int32* ne_in;
    const wp::int32* nf_in;
    const wp::int32* nefc_in;
    const float* qfrc_smooth;
    const wp::int32* efc_J_rownnz;
    const wp::int32* efc_J_rowadr;
    const wp::int32* efc_J_colind;
    const float* efc_J;
    const float* efc_D;
    const float* efc_frictionloss;
    const float* inertia_scale;
    unsigned char* search_unchanged;
    float* Jaref;
    float* search;
    float* search_dot;
    float* mv;
    float* jv;
    unsigned char* done;
    float* qacc;
    float* Ma;
    wp::int32* overflow;
    float* improvement;
    float* alpha;
    unsigned char* ls_exhausted;
    float* qfrc_constraint;
    float* efc_force;
    wp::int32* efc_state;
    wp::int32* quad_changed_ids;
    wp::int32* quad_changed_count;
    wp::int32* state_changed_count;
    float* grad;
    float* grad_dot;
    float* newton_decrement;
    float* grad_scale;
    float* H;
    wp::int32* solver_niter;
    wp::int32* nsolving;
    float* Hfactor;           // reuses M_colind slot
    wp::int32* fb_buf;        // reuses M_hinit_i slot
    const float* efc_aref;

    wp::int32 nworld;
    wp::int32 nv;
    wp::int32 njmax;
    wp::int32 opt_iterations;
    wp::int32 opt_tol_len;
    wp::int32 opt_ls_tol_len;
    wp::int32 overflow_ls_bit;
    wp::int32 overflow_iter_bit;
    wp::int32 h_shape1;
    wp::int32 h_shape2;
    wp::int32 j_flat_len;
    wp::int32 qids_cols;
    wp::int32 s0_M;
    wp::int32 s0_qfrc_smooth;
    wp::int32 s0_rownnz;
    wp::int32 s0_rowadr;
    wp::int32 s0_colind;
    wp::int32 s0_J;
    wp::int32 s0_D;
    wp::int32 s0_floss;
    wp::int32 s0_Jaref;
    wp::int32 s0_search;
    wp::int32 s0_mv;
    wp::int32 s0_jv;
    wp::int32 s0_qacc;
    wp::int32 s0_Ma;
    wp::int32 s0_qfrc_constraint;
    wp::int32 s0_efc_force;
    wp::int32 s0_efc_state;
    wp::int32 s0_qids;
    wp::int32 s0_grad;
    wp::int32 s0_H;
    wp::int32 s1_H;
    wp::int32 s1_Hfactor;
    wp::int32 s0_Hfactor;
    wp::int32 s0_aref;
}};

namespace {{

constexpr int kNv = {nv_const};
constexpr int kNBlocks = {n_blocks};
constexpr int kBlkMax = {blk_max};
constexpr bool kUniformBlk = {uniform_s};
constexpr int kTotalTri = {total_tri};
constexpr int kBlkEnd0 = {e0};
constexpr int kBlkEnd1 = {e1};
constexpr int kBlkEnd2 = {e2};
constexpr int kBlkStart[4] = {{{_pad4(blk_starts)}}};
constexpr int kBlkSize[4] = {{{_pad4(list(blk_sizes))}}};
constexpr int kBlkTriOff[4] = {{{_pad4(blk_tri_offs)}}};

constexpr int kLsIters = {ls_iterations};
constexpr int kRcCap = {rc_cap};
constexpr int kJvCap = {jv_cap};
constexpr int kRcSlots = {(rc_cap + 31) // 32};
constexpr bool kAlwaysRc = {always_rc_s};
constexpr bool kCacheDInLds = true;
constexpr int kLdsDLen = kCacheDInLds ? kRcCap : 1;
constexpr int kStSat = {st_sat};
constexpr int kStQuad = {st_quad};
constexpr int kStLneg = {st_lneg};
constexpr int kStLpos = {st_lpos};
constexpr float kMjMinval = 1.0e-15f;
constexpr float kMjMaxval = 1.0e10f;
constexpr float kAlphaNoiseEps = 8.0f * 1.1920929e-07f;

__device__ __forceinline__ int bd_blk_of(int c) {{
    if constexpr (kNBlocks == 2) {{
        return (c < kBlkEnd0) ? 0 : 1;
    }} else if constexpr (kNBlocks == 3) {{
        return (c < kBlkEnd0) ? 0 : ((c < kBlkEnd1) ? 1 : 2);
    }} else {{
        return (c < kBlkEnd1) ? ((c < kBlkEnd0) ? 0 : 1) : ((c < kBlkEnd2) ? 2 : 3);
    }}
}}

__device__ __forceinline__ float bd_safe_div(float x, float y) {{
    return x / ((y != 0.0f) ? y : kMjMinval);
}}

__device__ __forceinline__ void bd_wave_barrier() {{
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}}

__device__ __forceinline__ float bd_wave_sum_f32(float v) {{
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
    const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    return lo + hi;
}}

struct Vec3f {{
    float x, y, z;
    __device__ __forceinline__ Vec3f() : x(0.0f), y(0.0f), z(0.0f) {{}}
    __device__ __forceinline__ Vec3f(float a, float b, float c) : x(a), y(b), z(c) {{}}
    __device__ __forceinline__ Vec3f operator+(const Vec3f& o) const {{ return Vec3f(x + o.x, y + o.y, z + o.z); }}
    __device__ __forceinline__ Vec3f& operator+=(const Vec3f& o) {{ x += o.x; y += o.y; z += o.z; return *this; }}
}};

__device__ __forceinline__ bool bd_in_bracket(const Vec3f& x, const Vec3f& y) {{
    return (x.y < y.y && y.y < 0.0f) || (x.y > y.y && y.y > 0.0f);
}}

__device__ __forceinline__ Vec3f bd_eval_pt(float q1, float q2, float alpha) {{
    float aq2 = alpha * q2;
    return Vec3f(alpha * aq2 + alpha * q1, 2.0f * aq2 + q1, 2.0f * q2);
}}

__device__ __forceinline__ Vec3f bd_eval_direct_shifted(float jaref, float jv, float d, float alpha, float offset) {{
    float jvD = jv * d;
    float h = jv * jvD;
    float ah = alpha * h;
    return Vec3f(alpha * (jvD * jaref + 0.5f * ah) + offset, jvD * jaref + ah, h);
}}

__device__ __forceinline__ float bd_floss_cost_diff(float start, float dx, float f, float rf, float d) {{
    float x = start + dx;
    if (-rf < start && start < rf && -rf < x && x < rf) {{
        return 0.5f * d * dx * (x + start);
    }}
    if (start <= -rf && x <= -rf) return -f * dx;
    if (start >= rf && x >= rf) return f * dx;
    if (-rf < start && start < rf) {{
        float gap = (x >= rf) ? (rf - start) : (rf + start);
        return ((x >= rf) ? (f * dx) : (-f * dx)) - 0.5f * d * gap * gap;
    }}
    if (-rf < x && x < rf) {{
        float abs_x = fabsf(x);
        if (x * start >= 0.0f) {{
            float gap = rf - abs_x;
            return ((start >= rf) ? (f * dx) : (-f * dx)) + 0.5f * d * gap * gap;
        }}
        return -(f * (fabsf(start) - rf) + 0.5f * d * (rf - abs_x) * (rf + abs_x));
    }}
    return ((x >= rf) ? f : -f) * (x + start);
}}

__device__ __forceinline__ Vec3f bd_floss_shifted_one(
    float start, float dx, float f, float rf, float d, float jvD, float h, float f_jv)
{{
    float x = start + dx;
    float cost = bd_floss_cost_diff(start, dx, f, rf, d);
    if (-rf < x && x < rf) return Vec3f(cost, jvD * x, h);
    if (x <= -rf) return Vec3f(cost, -f_jv, 0.0f);
    return Vec3f(cost, f_jv, 0.0f);
}}

__device__ __forceinline__ Vec3f bd_eval_efc_alpha0(
    int efcid, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        if (ja < 0.0f) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }}
        return Vec3f(0.0f, 0.0f, 0.0f);
    }}
    if (efcid >= ne) {{
        float rf = bd_safe_div(fl, d);
        if (-rf < ja && ja < rf) {{
            float jvD = jv * d;
            return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
        }} else if (ja <= -rf) {{
            return Vec3f(fl * (-0.5f * rf - ja), -fl * jv, 0.0f);
        }} else {{
            return Vec3f(fl * (-0.5f * rf + ja), fl * jv, 0.0f);
        }}
    }}
    float jvD = jv * d;
    return Vec3f(0.5f * d * ja * ja, jvD * ja, jv * jvD);
}}

__device__ __forceinline__ Vec3f bd_eval_efc_1alpha(
    int efcid, float alpha, int ne, int nf, float d, float fl, float ja, float jv)
{{
    if (efcid >= ne + nf) {{
        float x = ja + alpha * jv;
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        if (x < 0.0f) return bd_eval_direct_shifted(ja, jv, d, alpha, offset);
        return Vec3f(-cost0, 0.0f, 0.0f);
    }}
    if (efcid >= ne) {{
        float rf = bd_safe_div(fl, d);
        float jvD = jv * d;
        return bd_floss_shifted_one(ja, alpha * jv, fl, rf, d, jvD, jv * jvD, fl * jv);
    }}
    return bd_eval_direct_shifted(ja, jv, d, alpha, 0.0f);
}}

__device__ __forceinline__ void bd_eval_efc_3alphas(
    int efcid, float a_lo, float a_hi, float a_mid, int ne, int nf,
    float d, float fl, float ja, float jv,
    Vec3f& out_lo, Vec3f& out_hi, Vec3f& out_mid)
{{
    if (efcid >= ne + nf) {{
        float quad0 = 0.5f * d * ja * ja;
        float cost0 = (ja < 0.0f) ? quad0 : 0.0f;
        float offset = quad0 - cost0;
        float jvD = jv * d;
        float g0 = jvD * ja;
        float h = jv * jvD;
        if (ja + a_lo * jv < 0.0f) {{
            float ah = a_lo * h;
            out_lo += Vec3f(a_lo * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_lo.x -= cost0;
        }}
        if (ja + a_hi * jv < 0.0f) {{
            float ah = a_hi * h;
            out_hi += Vec3f(a_hi * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_hi.x -= cost0;
        }}
        if (ja + a_mid * jv < 0.0f) {{
            float ah = a_mid * h;
            out_mid += Vec3f(a_mid * (g0 + 0.5f * ah) + offset, g0 + ah, h);
        }} else {{
            out_mid.x -= cost0;
        }}
        return;
    }}
    if (efcid >= ne) {{
        float rf = bd_safe_div(fl, d);
        float jvD = jv * d;
        float h = jv * jvD;
        float f_jv = fl * jv;
        out_lo += bd_floss_shifted_one(ja, a_lo * jv, fl, rf, d, jvD, h, f_jv);
        out_hi += bd_floss_shifted_one(ja, a_hi * jv, fl, rf, d, jvD, h, f_jv);
        out_mid += bd_floss_shifted_one(ja, a_mid * jv, fl, rf, d, jvD, h, f_jv);
        return;
    }}
    out_lo += bd_eval_direct_shifted(ja, jv, d, a_lo, 0.0f);
    out_hi += bd_eval_direct_shifted(ja, jv, d, a_hi, 0.0f);
    out_mid += bd_eval_direct_shifted(ja, jv, d, a_mid, 0.0f);
}}

__device__ __forceinline__ float bd_compute_force(const float* fl_w, int efcid, int st, float d_v, float ja_v) {{
    if (st == kStQuad) return -d_v * ja_v;
    if (st == kStSat) return 0.0f;
    const float fl = fl_w[efcid];
    return (st == kStLneg) ? fl : -fl;
}}

__device__ __forceinline__ void bd_accum_outer_lds(
    float* __restrict__ lds_H_b, int b_start, int lane, int rnnz, int c_lane, float j_lane, float d)
{{
    const int l_lane = c_lane - b_start;
    if (rnnz <= 15) {{
        const int half = (rnnz + 1) >> 1;
        const int slot_half = lane >> 4;
        const int pos = lane & 15;
        for (int t = 0; (t << 1) < half; ++t) {{
            const int k = (t << 1) + slot_half;
            int ia = 0;
            int ib = 0;
            bool valid = false;
            if (k < half && pos <= rnnz) {{
                const int len_first = rnnz - k;
                if (pos < len_first) {{
                    ia = k;
                    ib = k + pos;
                    valid = true;
                }} else {{
                    const int b = rnnz - 1 - k;
                    if (b > k) {{
                        ia = b;
                        ib = b + (pos - len_first);
                        valid = (ib < rnnz);
                    }}
                }}
            }}
            const int la = __shfl(l_lane, ia, 32);
            const int lb = __shfl(l_lane, ib, 32);
            const float ja = __shfl(j_lane, ia, 32);
            const float jb = __shfl(j_lane, ib, 32);
            if (valid) {{
                const float prod = (d * ja) * jb;
                if (prod != 0.0f) {{
                    const int hi = (la >= lb) ? la : lb;
                    const int lo = (la >= lb) ? lb : la;
                    lds_H_b[((hi * (hi + 1)) >> 1) + lo] += prod;
                }}
            }}
        }}
    }} else {{
        for (int a = 0; a < rnnz; ++a) {{
            const int la = __shfl(l_lane, a, 32);
            const float dja = d * __shfl(j_lane, a, 32);
            if (lane >= a && lane < rnnz && dja != 0.0f) {{
                const float prod = dja * j_lane;
                if (prod != 0.0f) {{
                    const int hi = (la >= l_lane) ? la : l_lane;
                    const int lo = (la >= l_lane) ? l_lane : la;
                    lds_H_b[((hi * (hi + 1)) >> 1) + lo] += prod;
                }}
            }}
        }}
    }}
}}

}}  // namespace

extern "C" __launch_bounds__(32, 13) __global__ void {kernel_name}(PersistentSolveArgs args) {{
    __shared__ float lds_H_blk[kTotalTri];
    __shared__ float lds_vec[kNv];

    const int w = static_cast<int>(blockIdx.x);
    if (w >= args.nworld) return;
    const int lane = static_cast<int>(threadIdx.x);
    const unsigned int lower_mask = (1u << lane) - 1u;

    const int r0 = lane;
    const int r1 = lane + 32;
    const int r2 = lane + 64;
    const bool has1 = (r1 < kNv);
    const bool has2 = (r2 < kNv);

    const size_t uw = static_cast<size_t>(w);
    const int ne = args.ne_in[w];
    const int nf = args.nf_in[w];
    const int nefc_raw = args.nefc_in[w];
    const int nefc = (nefc_raw < args.njmax) ? nefc_raw : args.njmax;
    const bool use_rc = kAlwaysRc || (nefc <= kRcCap);

    float r_ja[kRcSlots];
    float r_jv[kRcSlots];
    float r_D[kRcSlots];
    unsigned int qflip_masks[kRcSlots];
    wp::uint32 r_st = 0u;
    auto get_r_st = [&](int s) -> int {{ return static_cast<int>((r_st >> (s << 1)) & 3u); }};
    auto set_r_st = [&](int s, int v) {{ r_st = (r_st & ~(3u << (s << 1))) | (static_cast<wp::uint32>(v & 3) << (s << 1)); }};

    float qacc0 = 0.0f, qacc1 = 0.0f, qacc2 = 0.0f;
    float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f;
    float qf0 = 0.0f, qf1 = 0.0f, qf2 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    float ma0 = 0.0f, ma1 = 0.0f, ma2 = 0.0f;
    float mv0 = 0.0f, mv1 = 0.0f, mv2 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;

    int niter = 0;
    float search_dot = 0.0f;
    float grad_dot = 0.0f;
    float ndec = 0.0f;
    float grad_scale = 1.0f;
    bool search_unchanged = false;

    auto mul_m_from_lds_vec = [&](float& out0, float& out1, float& out2) {{
        const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
        {{
            const int st = args.M_mulm_rowadr[r0];
            const int en = args.M_mulm_rowadr[r0 + 1];
            float acc = 0.0f;
            #pragma clang loop unroll_count(4)
            for (int k = st; k < en; ++k) {{
                const wp::uint64 ent = args.M_mulm_entry[k];
                acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
            }}
            out0 = acc;
        }}
        if (has1) {{
            const int st = args.M_mulm_rowadr[r1];
            const int en = args.M_mulm_rowadr[r1 + 1];
            float acc = 0.0f;
            #pragma clang loop unroll_count(4)
            for (int k = st; k < en; ++k) {{
                const wp::uint64 ent = args.M_mulm_entry[k];
                acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
            }}
            out1 = acc;
        }}
        if (has2) {{
            const int st = args.M_mulm_rowadr[r2];
            const int en = args.M_mulm_rowadr[r2 + 1];
            float acc = 0.0f;
            for (int k = st; k < en; ++k) {{
                const wp::uint64 ent = args.M_mulm_entry[k];
                acc = fmaf(M_w[static_cast<int>(ent >> 32ull)], lds_vec[static_cast<int>(ent)], acc);
            }}
            out2 = acc;
        }}
    }};

    // Stage 0: Fused init + cross-block detection + packed LDS H_blk build
    {{
        const bool is_done = (args.done[w] != 0);
        if (lane == 0) {{
            args.search_unchanged[w] = 0;
            if (w == 0) *args.nsolving = 0;
        }}
        if (is_done && nefc == 0) return;

        const float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
        {{
            qacc0 = qacc_w[r0];
            if (has1) qacc1 = qacc_w[r1];
            if (has2) qacc2 = qacc_w[r2];
            lds_vec[r0] = 0.0f;
            if (has1) lds_vec[r1] = 0.0f;
            if (has2) lds_vec[r2] = 0.0f;
        }}
        if (!is_done) {{
            for (int idx = lane; idx < kTotalTri; idx += 32) {{
                lds_H_blk[idx] = 0.0f;
            }}
        }}
        bd_wave_barrier();

        bool cross_block = false;
        {{
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
            const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
            const float* __restrict__ aref_w = args.efc_aref + uw * static_cast<size_t>(args.s0_aref);
            float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
            float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
            wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);

            for (int efcid = 0; efcid < nefc; ) {{
                const int rnnz0 = rownnz_w[efcid];
                const int rnnz1 = (efcid + 1 < nefc) ? rownnz_w[efcid + 1] : 99;
                if (rnnz0 <= 16 && rnnz1 <= 16) {{
                    const int half = lane >> 4;
                    const int sub = lane & 15;
                    const int my_efc = efcid + half;
                    const int my_rnnz = half ? rnnz1 : rnnz0;
                    const int radr = rowadr_w[my_efc];
                    int c_sub = 0;
                    float j_sub = 0.0f;
                    float dp = 0.0f;
                    if (sub < my_rnnz) {{
                        const int sid = radr + sub;
                        c_sub = colind_w[sid];
                        j_sub = J_w[sid];
                        dp = j_sub * qacc_w[c_sub];
                    }}
                    if (!is_done) {{
                        const int b_sub = (sub < my_rnnz) ? bd_blk_of(c_sub) : 0;
                        const int b_ref = __shfl(b_sub, half << 4, 32);
                        if (__any(sub < my_rnnz && b_sub != b_ref)) {{
                            cross_block = true;
                            break;
                        }}
                    }}
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                    dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x168, 0xf, 0xf, true));
                    const float ja = dp - aref_w[my_efc];
                    if (is_done) {{
                        if (sub == 0) Jaref_w[my_efc] = ja;
                    }} else {{
                        const float d = D_w[my_efc];
                        float f_val = 0.0f;
                        int st = kStSat;
                        if (my_efc < ne) {{
                            f_val = -d * ja; st = kStQuad;
                        }} else if (nf > 0 && my_efc < ne + nf) {{
                            const float fl = fl_w[my_efc];
                            const float rf = bd_safe_div(fl, d);
                            if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                            else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                            else {{ f_val = -d * ja; st = kStQuad; }}
                        }} else {{
                            if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                        }}
                        const float ja0_b = __shfl(ja, 0, 32);
                        const float ja1_b = __shfl(ja, 16, 32);
                        const int st0_b = __builtin_amdgcn_readlane(st, 0);
                        const int st1_b = __builtin_amdgcn_readlane(st, 16);
                        const float d0_b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, d), 0));
                        const float d1_b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, d), 16));
                        if (use_rc) {{
                            if ((efcid & 31) == lane) {{
                                const int slot_s = efcid >> 5;
                                r_ja[slot_s] = ja0_b;
                                r_D[slot_s] = d0_b;
                                set_r_st(slot_s, st0_b);
                            }}
                            if (((efcid + 1) & 31) == lane) {{
                                const int slot_s = (efcid + 1) >> 5;
                                r_ja[slot_s] = ja1_b;
                                r_D[slot_s] = d1_b;
                                set_r_st(slot_s, st1_b);
                            }}
                        }} else if (sub == 0) {{
                            Jaref_w[my_efc] = ja;
                            force_w[my_efc] = f_val;
                            state_w[my_efc] = st;
                        }}
                        if (f_val != 0.0f && sub < my_rnnz) {{
                            ::atomicAdd(&lds_vec[c_sub], j_sub * f_val);
                        }}
                        if (st0_b == kStQuad && d0_b != 0.0f && rnnz0 > 0) {{
                            const int b0 = bd_blk_of(__shfl(c_sub, 0, 32));
                            bd_accum_outer_lds(lds_H_blk + kBlkTriOff[b0], kBlkStart[b0], lane, rnnz0, c_sub, j_sub, d0_b);
                        }}
                        if (st1_b == kStQuad && d1_b != 0.0f && rnnz1 > 0) {{
                            const int c1_lane = __shfl(c_sub, (lane & 15) + 16, 32);
                            const float j1_lane = __shfl(j_sub, (lane & 15) + 16, 32);
                            const int b1 = bd_blk_of(__shfl(c1_lane, 0, 32));
                            bd_accum_outer_lds(lds_H_blk + kBlkTriOff[b1], kBlkStart[b1], lane, rnnz1, c1_lane, j1_lane, d1_b);
                        }}
                    }}
                    efcid += 2;
                    continue;
                }}
                const int rnnz = rnnz0;
                const int radr = rowadr_w[efcid];
                if (rnnz <= 32) {{
                    int c_lane = 0;
                    float j_lane = 0.0f;
                    float dot_part = 0.0f;
                    if (lane < rnnz) {{
                        const int sid = radr + lane;
                        c_lane = colind_w[sid];
                        j_lane = J_w[sid];
                        dot_part = j_lane * qacc_w[c_lane];
                    }}
                    if (!is_done) {{
                        const int b_lane = (lane < rnnz) ? bd_blk_of(c_lane) : 0;
                        const int b_ref = __shfl(b_lane, 0, 32);
                        if (__any(lane < rnnz && b_lane != b_ref)) {{
                            cross_block = true;
                            break;
                        }}
                    }}
                    const float ja = bd_wave_sum_f32(dot_part) - aref_w[efcid];
                    if (is_done) {{
                        if (lane == 0) Jaref_w[efcid] = ja;
                    }} else {{
                        const float d = D_w[efcid];
                        float f_val = 0.0f;
                        int st = kStSat;
                        if (efcid < ne) {{
                            f_val = -d * ja; st = kStQuad;
                        }} else if (nf > 0 && efcid < ne + nf) {{
                            const float fl = fl_w[efcid];
                            const float rf = bd_safe_div(fl, d);
                            if (ja <= -rf) {{ f_val = fl; st = kStLneg; }}
                            else if (ja >= rf) {{ f_val = -fl; st = kStLpos; }}
                            else {{ f_val = -d * ja; st = kStQuad; }}
                        }} else {{
                            if (ja < 0.0f) {{ f_val = -d * ja; st = kStQuad; }}
                        }}
                        if (use_rc) {{
                            if ((efcid & 31) == lane) {{
                                const int slot_s = efcid >> 5;
                                r_ja[slot_s] = ja;
                                r_D[slot_s] = d;
                                set_r_st(slot_s, st);
                            }}
                        }} else if (lane == 0) {{
                            Jaref_w[efcid] = ja;
                            force_w[efcid] = f_val;
                            state_w[efcid] = st;
                        }}
                        if (f_val != 0.0f && lane < rnnz) {{
                            lds_vec[c_lane] += j_lane * f_val;
                        }}
                        if (st == kStQuad && d != 0.0f && rnnz > 0) {{
                            const int b0 = bd_blk_of(__builtin_amdgcn_readlane(c_lane, 0));
                            bd_accum_outer_lds(lds_H_blk + kBlkTriOff[b0], kBlkStart[b0], lane, rnnz, c_lane, j_lane, d);
                        }}
                    }}
                }} else {{
                    // rnnz > 32 > kBlkMax: must span multiple blocks -> fallback to bchol96
                    cross_block = true;
                    break;
                }}
                efcid += 1;
            }}
        }}
        if (cross_block) {{
            if (lane == 0) {{
                const int idx = ::atomicAdd(&args.fb_buf[0], 1);
                args.fb_buf[2 + idx] = w;
            }}
            return;
        }}
        if (is_done) return;
        bd_wave_barrier();

        qf0 = lds_vec[r0];
        qf1 = has1 ? lds_vec[r1] : 0.0f;
        qf2 = has2 ? lds_vec[r2] : 0.0f;
        bd_wave_barrier();
        lds_vec[r0] = qacc0;
        if (has1) lds_vec[r1] = qacc1;
        if (has2) lds_vec[r2] = qacc2;
        bd_wave_barrier();

        // Add M to lds_H_blk (lower triangle col <= r) and compute Ma = M @ qacc
        {{
            const float* __restrict__ M_w = args.M_in + uw * static_cast<size_t>(args.s0_M);
            {{
                const int b = bd_blk_of(r0);
                const int bs = kBlkStart[b];
                const int lr = r0 - bs;
                float* __restrict__ H_row = lds_H_blk + kBlkTriOff[b] + ((lr * (lr + 1)) >> 1);
                const int st = args.M_mulm_rowadr[r0];
                const int en = args.M_mulm_rowadr[r0 + 1];
                float acc = 0.0f;
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_vec[col], acc);
                    if (col <= r0) H_row[col - bs] += mv;
                }}
                ma0 = acc;
            }}
            if (has1) {{
                const int b = bd_blk_of(r1);
                const int bs = kBlkStart[b];
                const int lr = r1 - bs;
                float* __restrict__ H_row = lds_H_blk + kBlkTriOff[b] + ((lr * (lr + 1)) >> 1);
                const int st = args.M_mulm_rowadr[r1];
                const int en = args.M_mulm_rowadr[r1 + 1];
                float acc = 0.0f;
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_vec[col], acc);
                    if (col <= r1) H_row[col - bs] += mv;
                }}
                ma1 = acc;
            }}
            if (has2) {{
                const int b = bd_blk_of(r2);
                const int bs = kBlkStart[b];
                const int lr = r2 - bs;
                float* __restrict__ H_row = lds_H_blk + kBlkTriOff[b] + ((lr * (lr + 1)) >> 1);
                const int st = args.M_mulm_rowadr[r2];
                const int en = args.M_mulm_rowadr[r2 + 1];
                float acc = 0.0f;
                for (int k = st; k < en; ++k) {{
                    const wp::uint64 ent = args.M_mulm_entry[k];
                    const int col = static_cast<int>(ent);
                    const float mv = M_w[static_cast<int>(ent >> 32ull)];
                    acc = fmaf(mv, lds_vec[col], acc);
                    if (col <= r2) H_row[col - bs] += mv;
                }}
                ma2 = acc;
            }}
        }}
        {{
            const float* __restrict__ qs_w = args.qfrc_smooth + uw * static_cast<size_t>(args.s0_qfrc_smooth);
            qs0 = qs_w[r0];
            if (has1) qs1 = qs_w[r1];
            if (has2) qs2 = qs_w[r2];
            g0 = (ma0 - qs0) - qf0;
            g1 = has1 ? ((ma1 - qs1) - qf1) : 0.0f;
            g2 = has2 ? ((ma2 - qs2) - qf2) : 0.0f;
            lds_vec[r0] = g0;
            if (has1) lds_vec[r1] = g1;
            if (has2) lds_vec[r2] = g2;
            grad_dot = bd_wave_sum_f32(g0 * g0 + g1 * g1 + g2 * g2);
        }}
        bd_wave_barrier();

        grad_scale = 1.0f;
        search_unchanged = false;
        niter = args.solver_niter[w];
    }}

    const float tol = args.opt_tol[w % args.opt_tol_len];
    const float ls_tol = args.opt_ls_tol[w % args.opt_ls_tol_len];
    const float scale = args.inertia_scale[w];
    bool need_mul_m = true;
    bool init_pass = true;

    while (true) {{
        float alpha = 0.0f;
        float imp = 0.0f;
        bool ls_exhausted = false;
        int qcnt = 0;
        int changed_sum = 0;
        const float* __restrict__ fl_w = args.efc_frictionloss + uw * static_cast<size_t>(args.s0_floss);
        const float* __restrict__ D_w = args.efc_D + uw * static_cast<size_t>(args.s0_D);
        float* __restrict__ Jaref_w = args.Jaref + uw * static_cast<size_t>(args.s0_Jaref);
        float* __restrict__ jv_w = args.jv + uw * static_cast<size_t>(args.s0_jv);

        if (!init_pass) {{
        // Stage 1 + 2a: mv = M @ search and jv = J @ search
        if (need_mul_m) {{
            mul_m_from_lds_vec(mv0, mv1, mv2);
            const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
            const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
            const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
            const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
            if (use_rc) {{
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int c_base = s << 5;
                    if (c_base >= nefc) break;
                    const int c_end = (c_base + 32 < nefc) ? (c_base + 32) : nefc;
                    float my_jv = 0.0f;
                    for (int efcid = c_base; efcid < c_end; ) {{
                        const int rnnz0 = rownnz_w[efcid];
                        const int rnnz1 = (efcid + 1 < c_end) ? rownnz_w[efcid + 1] : 99;
                        if (rnnz0 <= 16 && rnnz1 <= 16) {{
                            const int half = lane >> 4;
                            const int sub = lane & 15;
                            const int my_efc = efcid + half;
                            const int rnnz = half ? rnnz1 : rnnz0;
                            const int radr = rowadr_w[my_efc];
                            float dp = 0.0f;
                            if (sub < rnnz) {{
                                const int sid = radr + sub;
                                dp = J_w[sid] * lds_vec[colind_w[sid]];
                            }}
                            dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                            dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                            dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                            dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x168, 0xf, 0xf, true));
                            const float jv0_b = __shfl(dp, 0, 32);
                            const float jv1_b = __shfl(dp, 16, 32);
                            if ((efcid & 31) == lane) my_jv = jv0_b;
                            if (((efcid + 1) & 31) == lane) my_jv = jv1_b;
                            efcid += 2;
                        }} else {{
                            const int radr = rowadr_w[efcid];
                            float dot_part = 0.0f;
                            if (lane < rnnz0) {{
                                const int sid = radr + lane;
                                dot_part = J_w[sid] * lds_vec[colind_w[sid]];
                            }}
                            const float jv = bd_wave_sum_f32(dot_part);
                            if ((efcid & 31) == lane) my_jv = jv;
                            efcid += 1;
                        }}
                    }}
                    r_jv[s] = my_jv;
                }}
            }} else if constexpr (!kAlwaysRc) {{
                for (int efcid = 0; efcid < nefc; ) {{
                    const int rnnz0 = rownnz_w[efcid];
                    const int rnnz1 = (efcid + 1 < nefc) ? rownnz_w[efcid + 1] : 99;
                    if (rnnz0 <= 16 && rnnz1 <= 16) {{
                        const int half = lane >> 4;
                        const int sub = lane & 15;
                        const int my_efc = efcid + half;
                        const int rnnz = half ? rnnz1 : rnnz0;
                        const int radr = rowadr_w[my_efc];
                        float dp = 0.0f;
                        if (sub < rnnz) {{
                            const int sid = radr + sub;
                            dp = J_w[sid] * lds_vec[colind_w[sid]];
                        }}
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0xb1, 0xf, 0xf, true));
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x4e, 0xf, 0xf, true));
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x164, 0xf, 0xf, true));
                        dp += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, dp), 0x168, 0xf, 0xf, true));
                        if (sub == 0) jv_w[my_efc] = dp;
                        efcid += 2;
                    }} else {{
                        const int radr = rowadr_w[efcid];
                        float dot_part = 0.0f;
                        if (lane < rnnz0) {{
                            const int sid = radr + lane;
                            dot_part = J_w[sid] * lds_vec[colind_w[sid]];
                        }}
                        const float jv = bd_wave_sum_f32(dot_part);
                        if (lane == 0) jv_w[efcid] = jv;
                        efcid += 1;
                    }}
                }}
                bd_wave_barrier();
            }}
        }}

        // Stage 2b: Pyramidal iterative linesearch
        const float snorm = sqrtf(search_dot);
        const float gtol = tol * ls_tol * snorm / scale;

        float lg0, lg1;
        {{
            lg0 = s0 * (ma0 - qs0) + (has1 ? s1 * (ma1 - qs1) : 0.0f) + (has2 ? s2 * (ma2 - qs2) : 0.0f);
            lg1 = 0.5f * (s0 * mv0 + (has1 ? s1 * mv1 : 0.0f) + (has2 ? s2 * mv2 : 0.0f));
        }}

        Vec3f local_p0(0.0f, 0.0f, 0.0f);
        if (use_rc) {{
            #pragma unroll
            for (int s = 0; s < kRcSlots; ++s) {{
                const int efcid = (s << 5) + lane;
                if (efcid >= nefc) break;
                const float d_v = r_D[s];
                const float ja_v = r_ja[s];
                const float jv_v = r_jv[s];
                if (efcid < ne) {{
                    const float jvD = jv_v * d_v;
                    lg0 = fmaf(jvD, ja_v, lg0);
                    lg1 = fmaf(0.5f * jv_v, jvD, lg1);
                }} else {{
                    const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_p0 += bd_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }}
        }} else {{
            for (int efcid = lane; efcid < nefc; efcid += 32) {{
                const float d_v = D_w[efcid];
                const float ja_v = Jaref_w[efcid];
                const float jv_v = jv_w[efcid];
                if (efcid < ne) {{
                    const float jvD = jv_v * d_v;
                    lg0 = fmaf(jvD, ja_v, lg0);
                    lg1 = fmaf(0.5f * jv_v, jvD, lg1);
                }} else {{
                    const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_p0 += bd_eval_efc_alpha0(efcid, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }}
        }}

        const float qg1 = bd_wave_sum_f32(lg0);
        const float qg2 = bd_wave_sum_f32(lg1);
        const float r0_s = bd_wave_sum_f32(local_p0.x);
        const float r1_s = bd_wave_sum_f32(local_p0.y);
        const float r2_s = bd_wave_sum_f32(local_p0.z);

        const Vec3f p0(r0_s, qg1 + r1_s, 2.0f * qg2 + r2_s);
        const Vec3f p0_delta(0.0f, p0.y, p0.z);

        const float q1_abs = sqrtf(2.0f * fmaxf(r0_s, 0.0f) * fmaxf(r2_s, 0.0f)) + fabsf(qg1);
        const float gtol_accept = fmaxf(gtol, kAlphaNoiseEps * q1_abs);
        const float noise_floor = kAlphaNoiseEps * fmaxf(1.0f, bd_safe_div(q1_abs, p0.z));

        alpha = 0.0f;
        imp = 0.0f;
        bool ls_converged = (fabsf(p0.y) < kAlphaNoiseEps * q1_abs);
        const float lo_alpha_in = -bd_safe_div(p0.y, p0.z);
        Vec3f lo_in(0.0f, 0.0f, 0.0f);

        if (!ls_converged) {{
            Vec3f local_lo(0.0f, 0.0f, 0.0f);
            if (use_rc) {{
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int efcid = (s << 5) + lane;
                    if (efcid >= nefc) break;
                    if (efcid < ne) continue;
                    const float d_v = r_D[s];
                    const float ja_v = r_ja[s];
                    const float jv_v = r_jv[s];
                    const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_lo += bd_eval_efc_1alpha(efcid, lo_alpha_in, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }} else {{
                for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                    const float d_v = D_w[efcid];
                    const float ja_v = Jaref_w[efcid];
                    const float jv_v = jv_w[efcid];
                    const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                    local_lo += bd_eval_efc_1alpha(efcid, lo_alpha_in, ne, nf, d_v, fl, ja_v, jv_v);
                }}
            }}
            Vec3f sum_lo(bd_wave_sum_f32(local_lo.x), bd_wave_sum_f32(local_lo.y), bd_wave_sum_f32(local_lo.z));
            lo_in = bd_eval_pt(qg1, qg2, lo_alpha_in) + sum_lo;
            if (fabsf(lo_in.y) < gtol_accept && lo_in.x < 0.0f) {{
                ls_converged = true;
                alpha = lo_alpha_in;
                imp = -lo_in.x;
            }}
        }}

        if (!ls_converged) {{
            const bool lo_less = (lo_in.y < p0.y);
            Vec3f lo = lo_less ? lo_in : p0_delta;
            float lo_alpha = lo_less ? lo_alpha_in : 0.0f;
            Vec3f hi = lo_less ? p0_delta : lo_in;
            float hi_alpha = lo_less ? 0.0f : lo_alpha_in;

            for (int ls_it = 0; ls_it < kLsIters; ++ls_it) {{
                const float lo_next_alpha = lo_alpha - bd_safe_div(lo.y, lo.z);
                const float hi_next_alpha = hi_alpha - bd_safe_div(hi.y, hi.z);
                const float mid_alpha = 0.5f * (lo_alpha + hi_alpha);

                Vec3f loc_lo(0.0f, 0.0f, 0.0f);
                Vec3f loc_hi(0.0f, 0.0f, 0.0f);
                Vec3f loc_mid(0.0f, 0.0f, 0.0f);

                if (use_rc) {{
                    #pragma unroll
                    for (int s = 0; s < kRcSlots; ++s) {{
                        const int efcid = (s << 5) + lane;
                        if (efcid >= nefc) break;
                        if (efcid < ne) continue;
                        const float d_v = r_D[s];
                        const float ja_v = r_ja[s];
                        const float jv_v = r_jv[s];
                        const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        bd_eval_efc_3alphas(
                            efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                            d_v, fl, ja_v, jv_v, loc_lo, loc_hi, loc_mid);
                    }}
                }} else {{
                    for (int efcid = ne + lane; efcid < nefc; efcid += 32) {{
                        const float d_v = D_w[efcid];
                        const float ja_v = Jaref_w[efcid];
                        const float jv_v = jv_w[efcid];
                        const float fl = (nf > 0 && efcid < ne + nf) ? fl_w[efcid] : 0.0f;
                        bd_eval_efc_3alphas(
                            efcid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf,
                            d_v, fl, ja_v, jv_v, loc_lo, loc_hi, loc_mid);
                    }}
                }}

                Vec3f lo_next = bd_eval_pt(qg1, qg2, lo_next_alpha)
                    + Vec3f(bd_wave_sum_f32(loc_lo.x), bd_wave_sum_f32(loc_lo.y), bd_wave_sum_f32(loc_lo.z));
                Vec3f hi_next = bd_eval_pt(qg1, qg2, hi_next_alpha)
                    + Vec3f(bd_wave_sum_f32(loc_hi.x), bd_wave_sum_f32(loc_hi.y), bd_wave_sum_f32(loc_hi.z));
                Vec3f mid = bd_eval_pt(qg1, qg2, mid_alpha)
                    + Vec3f(bd_wave_sum_f32(loc_mid.x), bd_wave_sum_f32(loc_mid.y), bd_wave_sum_f32(loc_mid.z));

                const bool conv_lo = (fabsf(lo_next.y) < gtol_accept && lo_next.x < 0.0f);
                const bool conv_hi = (fabsf(hi_next.y) < gtol_accept && hi_next.x < 0.0f);
                const bool conv_mid = (fabsf(mid.y) < gtol_accept && mid.x < 0.0f);
                const bool converged = conv_lo || conv_hi || conv_mid;
                bool swap_lo = false;
                bool swap_hi = false;

                if (converged) {{
                    Vec3f conv_pt(kMjMaxval, 0.0f, 0.0f);
                    float conv_alpha = 0.0f;
                    if (conv_lo && lo_next.x < conv_pt.x) {{ conv_pt = lo_next; conv_alpha = lo_next_alpha; }}
                    if (conv_hi && hi_next.x < conv_pt.x) {{ conv_pt = hi_next; conv_alpha = hi_next_alpha; }}
                    if (conv_mid && mid.x < conv_pt.x) {{ conv_pt = mid; conv_alpha = mid_alpha; }}
                    lo = conv_pt; lo_alpha = conv_alpha;
                    hi = conv_pt; hi_alpha = conv_alpha;
                }} else {{
                    const bool s_lo_1 = bd_in_bracket(lo, lo_next);
                    if (s_lo_1) {{ lo = lo_next; lo_alpha = lo_next_alpha; }}
                    const bool s_lo_2 = bd_in_bracket(lo, mid);
                    if (s_lo_2) {{ lo = mid; lo_alpha = mid_alpha; }}
                    const bool s_lo_3 = bd_in_bracket(lo, hi_next);
                    if (s_lo_3) {{ lo = hi_next; lo_alpha = hi_next_alpha; }}
                    swap_lo = s_lo_1 || s_lo_2 || s_lo_3;

                    const bool s_hi_1 = bd_in_bracket(hi, hi_next) || (hi.y < 0.0f && hi_next.y > 0.0f);
                    if (s_hi_1) {{ hi = hi_next; hi_alpha = hi_next_alpha; }}
                    const bool s_hi_2 = bd_in_bracket(hi, mid);
                    if (s_hi_2) {{ hi = mid; hi_alpha = mid_alpha; }}
                    const bool s_hi_3 = bd_in_bracket(hi, lo_next);
                    if (s_hi_3) {{ hi = lo_next; hi_alpha = lo_next_alpha; }}
                    swap_hi = s_hi_1 || s_hi_2 || s_hi_3;
                }}

                const bool ls_done = converged || (!swap_lo && !swap_hi);
                const bool improved = (lo.x < 0.0f) || (hi.x < 0.0f);
                const bool lo_better = (lo.x < hi.x);
                const float best_alpha = lo_better ? lo_alpha : hi_alpha;
                const float best_delta = lo_better ? lo.x : hi.x;
                if (improved) {{
                    alpha = best_alpha;
                    imp = -best_delta;
                }}
                if (ls_done) {{
                    ls_converged = true;
                    break;
                }}
            }}
        }}

        qacc0 = fmaf(alpha, s0, qacc0);
        qacc1 = fmaf(alpha, s1, qacc1);
        qacc2 = fmaf(alpha, s2, qacc2);
        ma0 = fmaf(alpha, mv0, ma0);
        ma1 = fmaf(alpha, mv1, ma1);
        ma2 = fmaf(alpha, mv2, ma2);

        ls_exhausted = (fabsf(alpha) < noise_floor);
        if (!ls_converged && lane == 0) {{
            ::atomicOr(&args.overflow[w], args.overflow_ls_bit);
        }}

        // Stage 3: update_efc_pyramidal + wave-ballot compaction
        qcnt = 0;
        changed_sum = ls_exhausted ? 1 : 0;
        if (use_rc) {{
            #pragma unroll
            for (int s = 0; s < kRcSlots; ++s) {{
                const int efcid = (s << 5) + lane;
                bool st_chg = false;
                bool quad_flip = false;
                int st = kStSat;
                if (efcid < nefc) {{
                    const float ja_v = fmaf(alpha, r_jv[s], r_ja[s]);
                    r_ja[s] = ja_v;
                    const float d_v = r_D[s];
                    const int old_st = get_r_st(s);
                    if (efcid < ne) {{
                        st = kStQuad;
                    }} else if (nf > 0 && efcid < ne + nf) {{
                        const float fl = fl_w[efcid];
                        const float rf = bd_safe_div(fl, d_v);
                        if (ja_v <= -rf) st = kStLneg;
                        else if (ja_v >= rf) st = kStLpos;
                        else st = kStQuad;
                    }} else {{
                        if (ja_v < 0.0f) st = kStQuad;
                    }}
                    set_r_st(s, st);
                    st_chg = (st != old_st);
                    quad_flip = st_chg && ((st == kStQuad) != (old_st == kStQuad));
                }}
                const unsigned int s_mask = __ballot(st_chg);
                const unsigned int q_mask = __ballot(quad_flip);
                changed_sum += __popc(s_mask);
                qflip_masks[s] = q_mask;
                qcnt += __popc(q_mask);
            }}
        }} else if constexpr (!kAlwaysRc) {{
            wp::int32* __restrict__ qids_w = args.quad_changed_ids + uw * static_cast<size_t>(args.s0_qids);
            float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
            wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
            for (int base = 0; base < nefc; base += 32) {{
                const int efcid = base + lane;
                bool st_chg = false;
                bool quad_flip = false;
                int st = kStSat;
                if (efcid < nefc) {{
                    const float ja_v = fmaf(alpha, jv_w[efcid], Jaref_w[efcid]);
                    Jaref_w[efcid] = ja_v;
                    const float d_v = D_w[efcid];
                    const int old_st = state_w[efcid];
                    if (efcid < ne) {{
                        st = kStQuad;
                    }} else if (nf > 0 && efcid < ne + nf) {{
                        const float fl = fl_w[efcid];
                        const float rf = bd_safe_div(fl, d_v);
                        if (ja_v <= -rf) st = kStLneg;
                        else if (ja_v >= rf) st = kStLpos;
                        else st = kStQuad;
                    }} else {{
                        if (ja_v < 0.0f) st = kStQuad;
                    }}
                    force_w[efcid] = bd_compute_force(fl_w, efcid, st, d_v, ja_v);
                    state_w[efcid] = st;
                    st_chg = (st != old_st);
                    quad_flip = st_chg && ((st == kStQuad) != (old_st == kStQuad));
                }}
                const unsigned int s_mask = __ballot(st_chg);
                const unsigned int q_mask = __ballot(quad_flip);
                changed_sum += __popc(s_mask);
                if (quad_flip) {{
                    const int slot = qcnt + __popc(q_mask & lower_mask);
                    if (slot < args.qids_cols) qids_w[slot] = efcid;
                }}
                qcnt += __popc(q_mask);
            }}
        }}

        search_unchanged = (changed_sum == 0);
        if (search_unchanged) {{
            const float new_sigma = grad_scale - alpha;
            const float ratio = (grad_scale != 0.0f) ? (new_sigma / grad_scale) : 0.0f;
            const float ratio_sq = ratio * ratio;
            grad_dot *= ratio_sq;
            ndec *= ratio_sq;
            grad_scale = new_sigma;
            need_mul_m = false;
        }} else {{
            grad_scale = 1.0f;
            lds_vec[r0] = 0.0f;
            if (has1) lds_vec[r1] = 0.0f;
            if (has2) lds_vec[r2] = 0.0f;
            bd_wave_barrier();

            {{
                const wp::int32* __restrict__ rownnz_w = args.efc_J_rownnz + uw * static_cast<size_t>(args.s0_rownnz);
                const wp::int32* __restrict__ rowadr_w = args.efc_J_rowadr + uw * static_cast<size_t>(args.s0_rowadr);
                const wp::int32* __restrict__ colind_w = args.efc_J_colind + uw * static_cast<size_t>(args.s0_colind);
                const float* __restrict__ J_w = args.efc_J + uw * static_cast<size_t>(args.s0_J);
                const float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
                const wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);

                if (use_rc) {{
                    #pragma unroll
                    for (int s = 0; s < kRcSlots; ++s) {{
                        const int c_base = s << 5;
                        if (c_base >= nefc) break;
                        const int efc_me = c_base + lane;
                        const float f_me = (efc_me < nefc) ? bd_compute_force(fl_w, efc_me, get_r_st(s), r_D[s], r_ja[s]) : 0.0f;
                        unsigned int nz_mask = __ballot(f_me != 0.0f);
                        while (nz_mask != 0u) {{
                            const int bit0 = __ffs(nz_mask) - 1;
                            nz_mask &= (nz_mask - 1u);
                            const int efc0 = c_base + bit0;
                            const int rnnz0 = rownnz_w[efc0];
                            const float f0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, f_me), bit0));
                            if (nz_mask != 0u && rnnz0 <= 16) {{
                                const int bit1 = __ffs(nz_mask) - 1;
                                const int efc1 = c_base + bit1;
                                const int rnnz1 = rownnz_w[efc1];
                                if (rnnz1 <= 16) {{
                                    nz_mask &= (nz_mask - 1u);
                                    const float f1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, f_me), bit1));
                                    const int half = lane >> 4;
                                    const int sub = lane & 15;
                                    const int my_efc = half ? efc1 : efc0;
                                    const int my_rnnz = half ? rnnz1 : rnnz0;
                                    const float f_val = half ? f1 : f0;
                                    if (sub < my_rnnz) {{
                                        const int sid = rowadr_w[my_efc] + sub;
                                        ::atomicAdd(&lds_vec[colind_w[sid]], J_w[sid] * f_val);
                                    }}
                                    continue;
                                }}
                            }}
                            const int radr = rowadr_w[efc0];
                            if (lane < rnnz0) {{
                                const int sid = radr + lane;
                                lds_vec[colind_w[sid]] += J_w[sid] * f0;
                            }}
                        }}
                    }}
                }} else if constexpr (!kAlwaysRc) {{
                    for (int efcid = 0; efcid < nefc; ) {{
                        const float f0 = force_w[efcid];
                        if (f0 == 0.0f) {{ ++efcid; continue; }}
                        const int rnnz0 = rownnz_w[efcid];
                        if (efcid + 1 < nefc && rnnz0 <= 16) {{
                            const float f1 = force_w[efcid + 1];
                            const int rnnz1 = (f1 != 0.0f) ? rownnz_w[efcid + 1] : 99;
                            if (f1 != 0.0f && rnnz1 <= 16) {{
                                const int half = lane >> 4;
                                const int sub = lane & 15;
                                const int my_efc = efcid + half;
                                const int my_rnnz = half ? rnnz1 : rnnz0;
                                const float f_val = half ? f1 : f0;
                                if (sub < my_rnnz) {{
                                    const int sid = rowadr_w[my_efc] + sub;
                                    ::atomicAdd(&lds_vec[colind_w[sid]], J_w[sid] * f_val);
                                }}
                                efcid += 2;
                                continue;
                            }}
                        }}
                        const int radr = rowadr_w[efcid];
                        if (lane < rnnz0) {{
                            const int sid = radr + lane;
                            lds_vec[colind_w[sid]] += J_w[sid] * f0;
                        }}
                        efcid += 1;
                    }}
                }}
                bd_wave_barrier();

                // Stage 4: h_incremental into packed lds_H_blk (only qcnt rows!)
                if (qcnt > 0) {{
                    if (use_rc) {{
                        #pragma unroll
                        for (int s = 0; s < kRcSlots; ++s) {{
                            unsigned int qm = qflip_masks[s];
                            while (qm != 0u) {{
                                const int bit = __ffs(qm) - 1;
                                qm &= (qm - 1u);
                                const int efcid = (s << 5) + bit;
                                const int st = __builtin_amdgcn_readlane(get_r_st(s), bit);
                                const float d_raw = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, r_D[s]), bit));
                                const float d = ((st == kStQuad) ? 1.0f : -1.0f) * d_raw;
                                if (d == 0.0f) continue;
                                const int rnnz = rownnz_w[efcid];
                                if (rnnz <= 0) continue;
                                const int radr = rowadr_w[efcid];
                                int c_lane = 0;
                                float j_lane = 0.0f;
                                if (lane < rnnz) {{
                                    const int sid = radr + lane;
                                    c_lane = colind_w[sid];
                                    j_lane = J_w[sid];
                                }}
                                const int b0 = bd_blk_of(__builtin_amdgcn_readlane(c_lane, 0));
                                bd_accum_outer_lds(lds_H_blk + kBlkTriOff[b0], kBlkStart[b0], lane, rnnz, c_lane, j_lane, d);
                            }}
                        }}
                    }} else if constexpr (!kAlwaysRc) {{
                        const wp::int32* __restrict__ qids_w = args.quad_changed_ids + uw * static_cast<size_t>(args.s0_qids);
                        for (int qidx = 0; qidx < qcnt; ++qidx) {{
                            const int efcid = qids_w[qidx];
                            const bool is_quad = (state_w[efcid] == kStQuad);
                            const float d = (is_quad ? 1.0f : -1.0f) * D_w[efcid];
                            if (d == 0.0f) continue;
                            const int rnnz = rownnz_w[efcid];
                            if (rnnz <= 0) continue;
                            const int radr = rowadr_w[efcid];
                            int c_lane = 0;
                            float j_lane = 0.0f;
                            if (lane < rnnz) {{
                                const int sid = radr + lane;
                                c_lane = colind_w[sid];
                                j_lane = J_w[sid];
                            }}
                            const int b0 = bd_blk_of(__builtin_amdgcn_readlane(c_lane, 0));
                            bd_accum_outer_lds(lds_H_blk + kBlkTriOff[b0], kBlkStart[b0], lane, rnnz, c_lane, j_lane, d);
                        }}
                    }}
                }}
            }}

            {{
                qf0 = lds_vec[r0];
                qf1 = has1 ? lds_vec[r1] : 0.0f;
                qf2 = has2 ? lds_vec[r2] : 0.0f;
                g0 = (ma0 - qs0) - qf0;
                g1 = has1 ? ((ma1 - qs1) - qf1) : 0.0f;
                g2 = has2 ? ((ma2 - qs2) - qf2) : 0.0f;
                lds_vec[r0] = g0;
                if (has1) lds_vec[r1] = g1;
                if (has2) lds_vec[r2] = g2;
                grad_dot = bd_wave_sum_f32(g0 * g0 + g1 * g1 + g2 * g2);
            }}
            bd_wave_barrier();
        }}
        }} else {{
            search_unchanged = false;
            qcnt = 1;
        }}

        // Stage 5: Register-only block-diagonal Cholesky solve over kNBlocks
        const bool conv_pre_s5 = (!init_pass) && (
            (niter + 1 >= args.opt_iterations)
            || (alpha == 0.0f)
            || (scale * imp > 0.0f && scale * imp < tol)
            || (scale * sqrtf(grad_dot) < tol));
        if (!search_unchanged && !conv_pre_s5) {{
            float ss_acc = 0.0f;
            float gs_acc = 0.0f;
            #pragma nounroll
            for (int b = 0; b < kNBlocks; ++b) {{
                const int bs = kBlkStart[b];
                const int bsz = kBlkSize[b];
                const float* __restrict__ lds_H_b = lds_H_blk + kBlkTriOff[b];
                const float g_b = (lane < bsz) ? lds_vec[bs + lane] : 0.0f;
                float sol0 = g_b;
                float sol1 = 0.0f;
                auto load_tri = [&](int row, int col) -> float {{
                    if constexpr (!kUniformBlk) {{
                        if (row >= bsz || col >= bsz) return (row == col) ? 1.0f : 0.0f;
                    }}
                    return lds_H_b[((row * (row + 1)) >> 1) + col];
                }};
                auto noop_store = [](const float*, const float*, const float*) {{}};
                wp::hip_wave32_cholesky_solve_reg_core<kBlkMax, false>(sol0, sol1, load_tri, noop_store);
                if (lane < bsz) {{
                    ss_acc += sol0 * sol0;
                    gs_acc += g_b * sol0;
                    lds_vec[bs + lane] = -sol0;
                }}
            }}
            bd_wave_barrier();
            search_dot = bd_wave_sum_f32(ss_acc);
            ndec = bd_wave_sum_f32(gs_acc);
            s0 = lds_vec[r0];
            s1 = has1 ? lds_vec[r1] : 0.0f;
            s2 = has2 ? lds_vec[r2] : 0.0f;
            need_mul_m = true;
        }}

        // Stage 6: solve_done
        if (init_pass) {{
            init_pass = false;
        }} else {{
        niter += 1;
        const float imp_scaled = scale * imp;
        const float grad_scaled = scale * sqrtf(grad_dot);
        const float model_imp = (scale * 0.5f) * ndec;
        const bool conv = (alpha == 0.0f)
            || (imp_scaled > 0.0f && imp_scaled < tol)
            || (grad_scaled < tol)
            || (model_imp < tol);

        if (conv || niter >= args.opt_iterations) {{
            float* __restrict__ qacc_w = args.qacc + uw * static_cast<size_t>(args.s0_qacc);
            float* __restrict__ qf_w = args.qfrc_constraint + uw * static_cast<size_t>(args.s0_qfrc_constraint);
            float* __restrict__ grad_w = args.grad + uw * static_cast<size_t>(args.s0_grad);
            float* __restrict__ Ma_w = args.Ma + uw * static_cast<size_t>(args.s0_Ma);
            float* __restrict__ mv_w = args.mv + uw * static_cast<size_t>(args.s0_mv);
            float* __restrict__ search_w = args.search + uw * static_cast<size_t>(args.s0_search);
            qacc_w[r0] = qacc0; qf_w[r0] = qf0; grad_w[r0] = g0;
            Ma_w[r0] = ma0; mv_w[r0] = mv0; search_w[r0] = s0;
            if (has1) {{ qacc_w[r1] = qacc1; qf_w[r1] = qf1; grad_w[r1] = g1; Ma_w[r1] = ma1; mv_w[r1] = mv1; search_w[r1] = s1; }}
            if (has2) {{ qacc_w[r2] = qacc2; qf_w[r2] = qf2; grad_w[r2] = g2; Ma_w[r2] = ma2; mv_w[r2] = mv2; search_w[r2] = s2; }}
            if (use_rc) {{
                float* __restrict__ force_w = args.efc_force + uw * static_cast<size_t>(args.s0_efc_force);
                wp::int32* __restrict__ state_w = args.efc_state + uw * static_cast<size_t>(args.s0_efc_state);
                #pragma unroll
                for (int s = 0; s < kRcSlots; ++s) {{
                    const int efcid = (s << 5) + lane;
                    if (efcid >= nefc) break;
                    const float ja_v = r_ja[s];
                    const int st = get_r_st(s);
                    Jaref_w[efcid] = ja_v;
                    force_w[efcid] = bd_compute_force(fl_w, efcid, st, r_D[s], ja_v);
                    state_w[efcid] = st;
                }}
            }}
            if (lane == 0) {{
                args.improvement[w] = imp;
                args.alpha[w] = alpha;
                args.ls_exhausted[w] = ls_exhausted ? 1 : 0;
                args.search_unchanged[w] = search_unchanged ? 1 : 0;
                args.quad_changed_count[w] = qcnt;
                args.state_changed_count[w] = changed_sum;
                args.grad_dot[w] = grad_dot;
                args.search_dot[w] = search_dot;
                args.newton_decrement[w] = ndec;
                args.grad_scale[w] = grad_scale;
                args.solver_niter[w] = niter;
                if (!conv && niter >= args.opt_iterations) {{
                    ::atomicOr(&args.overflow[w], args.overflow_iter_bit);
                }}
                args.done[w] = 1;
            }}
            break;
        }}
        }}
    }}
}}
"""
    return kernel_name, src


def get_or_compile_persistent_sparse_pyramidal_blkdiag(
    device,
    runtime,
    *,
    nv_const: int,
    blk_sizes: tuple[int, ...],
    ls_iterations: int,
    st_sat: int,
    st_quad: int,
    st_lneg: int,
    st_lpos: int,
    rc_cap: int = 192,
    always_rc: bool = False,
) -> int | None:
    """Compile (or load from disk/memory cache) the dedicated block-diagonal sparse pyramidal persistent solver."""
    if max(int(st_sat), int(st_quad), int(st_lneg), int(st_lpos)) > 3:
        return None
    arch_str = device.arch_str.partition(":")[0]
    key = (
        int(device.ordinal),
        arch_str,
        int(nv_const),
        tuple(int(x) for x in blk_sizes),
        int(ls_iterations),
        int(st_sat),
        int(st_quad),
        int(st_lneg),
        int(st_lpos),
        int(rc_cap),
        bool(always_rc),
    )
    cached = _BLKDIAG_SPARSE_PYR_CACHE.get(key)
    if cached is not None:
        return cached[1]

    kernel_name, src = _emit_persistent_sparse_pyramidal_blkdiag_cu(
        nv_const=nv_const,
        blk_sizes=tuple(int(x) for x in blk_sizes),
        ls_iterations=ls_iterations,
        st_sat=st_sat,
        st_quad=st_quad,
        st_lneg=st_lneg,
        st_lpos=st_lpos,
        rc_cap=rc_cap,
        always_rc=always_rc,
    )

    import warp as wp  # noqa: PLC0415

    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    cache_root = os.path.join(wp.config.kernel_cache_dir, "hip_persistent_solver", f"{arch_str}_{src_hash}")
    os.makedirs(cache_root, exist_ok=True)
    cu_path = os.path.join(cache_root, f"{kernel_name}.cu")
    hsaco_path = os.path.join(cache_root, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = cu_path + f".tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = hsaco_path + f".tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        _wp_build.build_cuda(
            cu_path,
            arch_str,
            tmp_hsaco,
            pch_dir=None,
            config="release",
            optimization_level=3,
            verify_fp=False,
            fast_math=True,
            fuse_fp=True,
            use_precompiled_headers=False,
        )
        os.replace(tmp_hsaco, hsaco_path)

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _BLKDIAG_SPARSE_PYR_CACHE[key] = (mod_int, fn_int)
    return fn_int
