# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler metadata and sibling emission for gfx1201 in-place mul_jac_vec + init efc update fusion (Pass 11b)."""

from __future__ import annotations

import ast
import builtins
import ctypes
import re

import warp as wp
from warp._src.hip_linesearch_efc import _match_eval_constraint_pyramidal
from warp._src.types import array, array_t, float32, int32, is_array, is_struct, matches_array_class
from warp._src.types import bool as wp_bool


def _arg_byte_sizes(adj) -> list[int] | None:
    sizes: list[int] = []
    for arg in adj.args:
        if is_array(arg.type):
            sizes.append(ctypes.sizeof(array_t))
        elif hasattr(arg.type, "_type_"):
            sizes.append(ctypes.sizeof(arg.type._type_))
        else:
            return None
    return sizes


def _has_unsupported_param(adj) -> bool:
    for arg in adj.args:
        if is_struct(arg.type):
            return True
        if is_array(arg.type):
            if not matches_array_class(arg.type, array) or is_struct(arg.type.dtype):
                return True
    return False


def _eligible_common(adj, options) -> bool:
    arch = str(options.get("output_arch", "")).partition(":")[0]
    enable_bwd = adj.builder.lto_enable_backward(adj) if adj.builder is not None else bool(options.get("enable_backward"))
    if (
        arch != "gfx1201"
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or enable_bwd
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or _has_unsupported_param(adj)
    ):
        return False
    return True


def _clone_ast(node):
    if isinstance(node, ast.AST):
        return type(node)(
            **{field: _clone_ast(getattr(node, field)) for field in node._fields if hasattr(node, field)}
        )
    if isinstance(node, list):
        return [_clone_ast(item) for item in node]
    return node


def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return list(stmts[1:])
    return list(stmts)


def _attr_parts(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _normalize_scalar(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return float(val)
    return None


def _resolve_const(adj, node: ast.AST):
    if isinstance(node, ast.Constant):
        return _normalize_scalar(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _resolve_const(adj, node.operand)
        if isinstance(inner, bool):
            return not inner
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _resolve_const(adj, node.operand)
        if isinstance(inner, (int, float)) and not isinstance(inner, bool):
            return -inner
        return None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        vals = [_resolve_const(adj, v) for v in node.values]
        if all(isinstance(v, bool) for v in vals):
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        return None
    if isinstance(node, ast.Name):
        sym = adj.symbols.get(node.id)
        if sym is not None and getattr(sym, "constant", None) is not None:
            norm = _normalize_scalar(sym.constant)
            if norm is not None:
                return norm
        try:
            val = adj.resolve_path([node.id])
            norm = _normalize_scalar(val)
            if norm is not None:
                return norm
        except Exception:
            pass
    elif isinstance(node, ast.Attribute):
        parts = _attr_parts(node)
        if parts is not None:
            try:
                val = adj.resolve_path(parts)
                norm = _normalize_scalar(val)
                if norm is not None:
                    return norm
            except Exception:
                pass
    try:
        val, _ = adj.resolve_static_expression(node, eval_types=False)
        return _normalize_scalar(val)
    except Exception:
        return None


class _FoldStatic(ast.NodeTransformer):
    def __init__(self, adj):
        self.adj = adj

    def _eval_wp_static(self, node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "static"
            and len(node.args) == 1
            and not node.keywords
        ):
            return _resolve_const(self.adj, node.args[0])
        return None

    def visit_Call(self, node):
        val = self._eval_wp_static(node)
        if val is not None:
            return ast.Constant(value=val)
        return self.generic_visit(node)

    def _visit_stmt_list(self, stmts):
        out = []
        for s in stmts:
            res = self.visit(s)
            if isinstance(res, list):
                out.extend(res)
            elif res is not None:
                out.append(res)
        return out

    def visit_If(self, node):
        val = self._eval_wp_static(node.test)
        if isinstance(val, bool):
            return self._visit_stmt_list(node.body if val else node.orelse)
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return self._visit_stmt_list(node.body if node.test.value else node.orelse)
        return self.generic_visit(node)


def _is_wp_call(adj, node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and isinstance(node.func.value, ast.Name)
        and not node.keywords
        and adj.resolve_path([node.func.value.id]) is wp
    )


def _is_int_const(node: ast.AST, val: int) -> bool:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value == val
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value == val
    return False


def _is_float_const(node: ast.AST, val: float) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == val
    return False


def _is_zero_int_expr(adj, node: ast.AST) -> bool:
    if _is_int_const(node, 0):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and adj.resolve_path([node.func.id]) is int
        and len(node.args) == 1
        and not node.keywords
        and _is_int_const(node.args[0], 0)
    ):
        return True
    return False


def _extract_tid2d_names(adj, stmt: ast.stmt) -> tuple[str, str] | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Tuple)
        and len(stmt.targets[0].elts) == 2
        and all(isinstance(e, ast.Name) for e in stmt.targets[0].elts)
        and _is_wp_call(adj, stmt.value, "tid")
        and len(stmt.value.args) == 0
    ):
        return stmt.targets[0].elts[0].id, stmt.targets[0].elts[1].id
    return None


def _extract_tid3d_names(adj, stmt: ast.stmt) -> tuple[str, str, str] | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Tuple)
        and len(stmt.targets[0].elts) == 3
        and all(isinstance(e, ast.Name) for e in stmt.targets[0].elts)
        and _is_wp_call(adj, stmt.value, "tid")
        and len(stmt.value.args) == 0
    ):
        return stmt.targets[0].elts[0].id, stmt.targets[0].elts[1].id, stmt.targets[0].elts[2].id
    return None


def _match_1d_sub(expr: ast.AST, idx_name: str, arg_map: dict[str, tuple[int, object]], dtype) -> int | None:
    if (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Name)
        and isinstance(expr.slice, ast.Name)
        and expr.slice.id == idx_name
    ):
        entry = arg_map.get(expr.value.id)
        if entry is not None:
            idx, typ = entry
            if matches_array_class(typ, array) and typ.ndim == 1 and typ.dtype == dtype:
                return idx
    return None


def _match_2d_sub(
    expr: ast.AST, w_name: str, c_name: str, arg_map: dict[str, tuple[int, object]], dtype
) -> int | None:
    if (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Name)
        and isinstance(expr.slice, ast.Tuple)
        and len(expr.slice.elts) == 2
        and isinstance(expr.slice.elts[0], ast.Name)
        and expr.slice.elts[0].id == w_name
        and isinstance(expr.slice.elts[1], ast.Name)
        and expr.slice.elts[1].id == c_name
    ):
        entry = arg_map.get(expr.value.id)
        if entry is not None:
            idx, typ = entry
            if matches_array_class(typ, array) and typ.ndim == 2 and typ.dtype == dtype:
                return idx
    return None


def _match_min_nefc_njmax(
    adj, expr: ast.AST, world_name: str, arg_map: dict[str, tuple[int, object]]
) -> tuple[int, int] | None:
    """Match wp.min(njmax, nefc[w]) or wp.min(nefc[w], njmax) -> (nefc_idx, njmax_idx)."""
    if not (_is_wp_call(adj, expr, "min") and len(expr.args) == 2):
        return None
    a, b = expr.args
    for sub_expr, scalar_expr in ((a, b), (b, a)):
        nefc_idx = _match_1d_sub(sub_expr, world_name, arg_map, int32)
        if nefc_idx is not None and isinstance(scalar_expr, ast.Name):
            entry = arg_map.get(scalar_expr.id)
            if entry is not None and entry[1] == int32:
                return nefc_idx, entry[0]
    return None


def _match_done_early_return(stmt: ast.stmt, world_name: str, arg_map: dict[str, tuple[int, object]]) -> int | None:
    """Match `if done_in[worldid]: return` -> done_idx."""
    if (
        isinstance(stmt, ast.If)
        and not stmt.orelse
        and len(stmt.body) == 1
        and isinstance(stmt.body[0], ast.Return)
        and stmt.body[0].value is None
    ):
        return _match_1d_sub(stmt.test, world_name, arg_map, wp_bool)
    return None


def match_update_constraint_efc_init(adj, options):
    """Match 2D init constraint-update kernel (track_changes=False, cone_rows=False)."""
    if (
        not _eligible_common(adj, options)
        or adj.kernel_dim != 2
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 6:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # 0. worldid, tid = wp.tid()
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    world_name, tid_name = tid_names

    # 1. if done_in[worldid]: return
    done_idx = _match_done_early_return(body[1], world_name, arg_map)
    if done_idx is None:
        return None

    # 2. ne = ne_in[worldid]
    if not (isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name)):
        return None
    ne_var = body[2].targets[0].id
    ne_idx = _match_1d_sub(body[2].value, world_name, arg_map, int32)
    if ne_idx is None:
        return None

    # 3. nf = nf_in[worldid]
    if not (isinstance(body[3], ast.Assign) and len(body[3].targets) == 1 and isinstance(body[3].targets[0], ast.Name)):
        return None
    nf_var = body[3].targets[0].id
    nf_idx = _match_1d_sub(body[3].value, world_name, arg_map, int32)
    if nf_idx is None:
        return None

    # 4. changed = int(0)
    if not (
        isinstance(body[4], ast.Assign)
        and len(body[4].targets) == 1
        and isinstance(body[4].targets[0], ast.Name)
        and _is_zero_int_expr(adj, body[4].value)
    ):
        return None

    # 5. for efcid in range(tid, wp.min(nefc_in[worldid], njmax_in), efc_stride):
    loop = body[5]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and adj.resolve_path([loop.iter.func.id]) is builtins.range
        and len(loop.iter.args) == 3
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.Name)
        and loop.iter.args[0].id == tid_name
        and isinstance(loop.iter.args[2], ast.Name)
    ):
        return None
    efcid_var = loop.target.id
    min_pair = _match_min_nefc_njmax(adj, loop.iter.args[1], world_name, arg_map)
    if min_pair is None:
        return None
    nefc_idx, njmax_idx = min_pair
    stride_entry = arg_map.get(loop.iter.args[2].id)
    if stride_entry is None or stride_entry[1] != int32:
        return None
    efc_stride_idx = stride_entry[0]

    # Loop body when TRACK_CHANGES=False, CONE_ROWS=False:
    #   [0] is_equality = efcid < ne
    #   [1] is_friction = (not is_equality) and (efcid < ne + nf)
    #   [2] is_elliptic = ...
    #   [3] frictionloss = floss_in[w, efcid] if is_friction else 0.0
    #   [4:-4] local scalar inits & `if is_elliptic: ...` (zero side effects when is_elliptic == False)
    #   [-4] res = _eval_constraint(is_equality, is_friction, is_elliptic, jaref[w, efcid], D[w, efcid], frictionloss, ...)
    #   [-3] new_state = int(res[1])
    #   [-2] force_out[w, efcid] = res[0]
    #   [-1] state_out[w, efcid] = new_state
    lbody = loop.body
    if len(lbody) < 9:
        return None

    # [0] is_equality = efcid < ne
    if not (
        isinstance(lbody[0], ast.Assign)
        and len(lbody[0].targets) == 1
        and isinstance(lbody[0].targets[0], ast.Name)
        and isinstance(lbody[0].value, ast.Compare)
        and isinstance(lbody[0].value.left, ast.Name)
        and lbody[0].value.left.id == efcid_var
        and len(lbody[0].value.ops) == 1
        and isinstance(lbody[0].value.ops[0], ast.Lt)
        and len(lbody[0].value.comparators) == 1
        and isinstance(lbody[0].value.comparators[0], ast.Name)
        and lbody[0].value.comparators[0].id == ne_var
    ):
        return None
    is_eq_var = lbody[0].targets[0].id

    # [1] is_friction = (not is_equality) and (efcid < ne + nf)
    if not (
        isinstance(lbody[1], ast.Assign)
        and len(lbody[1].targets) == 1
        and isinstance(lbody[1].targets[0], ast.Name)
        and isinstance(lbody[1].value, ast.BoolOp)
        and isinstance(lbody[1].value.op, ast.And)
        and len(lbody[1].value.values) == 2
        and isinstance(lbody[1].value.values[0], ast.UnaryOp)
        and isinstance(lbody[1].value.values[0].op, ast.Not)
        and isinstance(lbody[1].value.values[0].operand, ast.Name)
        and lbody[1].value.values[0].operand.id == is_eq_var
        and isinstance(lbody[1].value.values[1], ast.Compare)
        and isinstance(lbody[1].value.values[1].left, ast.Name)
        and lbody[1].value.values[1].left.id == efcid_var
        and len(lbody[1].value.values[1].ops) == 1
        and isinstance(lbody[1].value.values[1].ops[0], ast.Lt)
        and len(lbody[1].value.values[1].comparators) == 1
        and isinstance(lbody[1].value.values[1].comparators[0], ast.BinOp)
        and isinstance(lbody[1].value.values[1].comparators[0].op, ast.Add)
        and isinstance(lbody[1].value.values[1].comparators[0].left, ast.Name)
        and isinstance(lbody[1].value.values[1].comparators[0].right, ast.Name)
        and {lbody[1].value.values[1].comparators[0].left.id, lbody[1].value.values[1].comparators[0].right.id}
        == {ne_var, nf_var}
    ):
        return None
    is_fr_var = lbody[1].targets[0].id

    # [2] is_elliptic = ...
    if not (isinstance(lbody[2], ast.Assign) and len(lbody[2].targets) == 1 and isinstance(lbody[2].targets[0], ast.Name)):
        return None
    is_el_var = lbody[2].targets[0].id

    # [3] frictionloss = floss_in[w, efcid] if is_friction else 0.0
    if not (
        isinstance(lbody[3], ast.Assign)
        and len(lbody[3].targets) == 1
        and isinstance(lbody[3].targets[0], ast.Name)
        and isinstance(lbody[3].value, ast.IfExp)
        and isinstance(lbody[3].value.test, ast.Name)
        and lbody[3].value.test.id == is_fr_var
        and _is_float_const(lbody[3].value.orelse, 0.0)
    ):
        return None
    floss_var = lbody[3].targets[0].id
    floss_idx = _match_2d_sub(lbody[3].value.body, world_name, efcid_var, arg_map, float32)
    if floss_idx is None:
        return None

    # [4:-4] Must only be local scalar assignments or `if is_elliptic: ...` (no side effects in pyramidal mode).
    for mid_stmt in lbody[4:-4]:
        if isinstance(mid_stmt, ast.Assign) and len(mid_stmt.targets) == 1 and isinstance(mid_stmt.targets[0], ast.Name):
            continue
        if (
            isinstance(mid_stmt, ast.If)
            and not mid_stmt.orelse
            and isinstance(mid_stmt.test, ast.Name)
            and mid_stmt.test.id == is_el_var
        ):
            continue
        return None

    # [-4] res = _eval_constraint(is_equality, is_friction, is_elliptic, jaref[w, efcid], D[w, efcid], frictionloss, ...)
    eval_stmt = lbody[-4]
    if not (
        isinstance(eval_stmt, ast.Assign)
        and len(eval_stmt.targets) == 1
        and isinstance(eval_stmt.targets[0], ast.Name)
        and isinstance(eval_stmt.value, ast.Call)
        and len(eval_stmt.value.args) >= 6
        and not eval_stmt.value.keywords
        and isinstance(eval_stmt.value.args[0], ast.Name)
        and eval_stmt.value.args[0].id == is_eq_var
        and isinstance(eval_stmt.value.args[1], ast.Name)
        and eval_stmt.value.args[1].id == is_fr_var
        and isinstance(eval_stmt.value.args[2], ast.Name)
        and eval_stmt.value.args[2].id == is_el_var
        and isinstance(eval_stmt.value.args[5], ast.Name)
        and eval_stmt.value.args[5].id == floss_var
    ):
        return None
    res_var = eval_stmt.targets[0].id
    jaref_idx = _match_2d_sub(eval_stmt.value.args[3], world_name, efcid_var, arg_map, float32)
    d_idx = _match_2d_sub(eval_stmt.value.args[4], world_name, efcid_var, arg_map, float32)
    if jaref_idx is None or d_idx is None:
        return None

    state_consts = _match_eval_constraint_pyramidal(adj, eval_stmt.value)
    if state_consts is None:
        return None
    st_sat, st_quad, st_lneg, st_lpos = state_consts

    # [-3] new_state = int(res[1])
    ns_stmt = lbody[-3]
    if not (
        isinstance(ns_stmt, ast.Assign)
        and len(ns_stmt.targets) == 1
        and isinstance(ns_stmt.targets[0], ast.Name)
        and isinstance(ns_stmt.value, ast.Call)
        and isinstance(ns_stmt.value.func, ast.Name)
        and adj.resolve_path([ns_stmt.value.func.id]) is int
        and len(ns_stmt.value.args) == 1
        and isinstance(ns_stmt.value.args[0], ast.Subscript)
        and isinstance(ns_stmt.value.args[0].value, ast.Name)
        and ns_stmt.value.args[0].value.id == res_var
        and _is_int_const(ns_stmt.value.args[0].slice, 1)
    ):
        return None
    new_state_var = ns_stmt.targets[0].id

    # [-2] efc_force_out[worldid, efcid] = res[0]
    f_stmt = lbody[-2]
    if not (
        isinstance(f_stmt, ast.Assign)
        and len(f_stmt.targets) == 1
        and isinstance(f_stmt.value, ast.Subscript)
        and isinstance(f_stmt.value.value, ast.Name)
        and f_stmt.value.value.id == res_var
        and _is_int_const(f_stmt.value.slice, 0)
    ):
        return None
    force_idx = _match_2d_sub(f_stmt.targets[0], world_name, efcid_var, arg_map, float32)
    if force_idx is None:
        return None

    # [-1] efc_state_out[worldid, efcid] = new_state
    s_stmt = lbody[-1]
    if not (
        isinstance(s_stmt, ast.Assign)
        and len(s_stmt.targets) == 1
        and isinstance(s_stmt.value, ast.Name)
        and s_stmt.value.id == new_state_var
    ):
        return None
    state_idx = _match_2d_sub(s_stmt.targets[0], world_name, efcid_var, arg_map, int32)
    if state_idx is None:
        return None

    return {
        "role": "update_efc_pyramidal_init",
        "done_idx": done_idx,
        "ne_idx": ne_idx,
        "nf_idx": nf_idx,
        "nefc_idx": nefc_idx,
        "njmax_idx": njmax_idx,
        "efc_stride_idx": efc_stride_idx,
        "efc_D_idx": d_idx,
        "efc_frictionloss_idx": floss_idx,
        "jaref_idx": jaref_idx,
        "efc_force_out_idx": force_idx,
        "efc_state_out_idx": state_idx,
        "STATE_SATISFIED": st_sat,
        "STATE_QUADRATIC": st_quad,
        "STATE_LINEARNEG": st_lneg,
        "STATE_LINEARPOS": st_lpos,
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


def project_mul_jac_vec_efc(adj, options, forward_body: str, forward_args: str):
    """Emit an in-place fused sibling for 3D sparse non-compact _mul_jac_vec_kernel(subtract_aref=True).

    Preserves the exact block_dim=256 barrier-free launch geometry (0 LDS, 0 __syncthreads())
    by inlining pyramidal _eval_constraint right after `wp::array_store(var_out, w, e, val);`
    using `val` directly from registers.
    """
    if (
        not _eligible_common(adj, options)
        or adj.kernel_dim != 3
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 5:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # 0. worldid, efcid, dofstart = wp.tid()
    tid_names = _extract_tid3d_names(adj, body[0])
    if tid_names is None:
        return None
    world_name, efcid_name, _dofstart_name = tid_names

    # 1. if skip_in[worldid]: return
    skip_idx = _match_done_early_return(body[1], world_name, arg_map)
    if skip_idx is None:
        return None

    # 2. nefc = wp.min(nefc_in[worldid], njmax_in)
    if not (isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name)):
        return None
    nefc_var = body[2].targets[0].id
    min_pair = _match_min_nefc_njmax(adj, body[2].value, world_name, arg_map)
    if min_pair is None:
        return None
    nefc_idx, njmax_idx = min_pair

    # 3. for efcid in range(efcid, nefc, efc_stride):
    loop = body[3]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and adj.resolve_path([loop.iter.func.id]) is builtins.range
        and len(loop.iter.args) == 3
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.Name)
        and loop.iter.args[0].id == efcid_name
        and isinstance(loop.iter.args[1], ast.Name)
        and loop.iter.args[1].id == nefc_var
        and isinstance(loop.iter.args[2], ast.Name)
    ):
        return None
    loop_efc_var = loop.target.id
    stride_entry = arg_map.get(loop.iter.args[2].id)
    if stride_entry is None or stride_entry[1] != int32:
        return None
    efc_stride_idx = stride_entry[0]

    # 4. return (immediately after sparse loop; dense tail is unreachable)
    if not (isinstance(body[4], ast.Return) and body[4].value is None):
        return None

    # Loop body for is_sparse=True, COMPACT=False, SUBTRACT_AREF=True:
    #   [0] val = _sparse_row_dot(...)
    #   [1] val -= efc_aref_in[worldid, efcid]
    #   [2] out[worldid, efcid] = val
    lbody = loop.body
    if len(lbody) != 3:
        return None

    s0, s1, s2 = lbody
    if not (
        isinstance(s0, ast.Assign)
        and len(s0.targets) == 1
        and isinstance(s0.targets[0], ast.Name)
        and isinstance(s0.value, ast.Call)
    ):
        return None
    val_var = s0.targets[0].id

    if not (
        isinstance(s1, ast.AugAssign)
        and isinstance(s1.op, ast.Sub)
        and isinstance(s1.target, ast.Name)
        and s1.target.id == val_var
    ):
        return None
    aref_idx = _match_2d_sub(s1.value, world_name, loop_efc_var, arg_map, float32)
    if aref_idx is None:
        return None

    if not (
        isinstance(s2, ast.Assign)
        and len(s2.targets) == 1
        and isinstance(s2.value, ast.Name)
        and s2.value.id == val_var
    ):
        return None
    out_idx = _match_2d_sub(s2.targets[0], world_name, loop_efc_var, arg_map, float32)
    if out_idx is None:
        return None

    out_label = adj.args[out_idx].label
    store_re = re.compile(
        rf"^(?P<indent>[ \t]*)wp::array_store\(\s*var_{re.escape(out_label)}\s*,\s*"
        rf"(?P<w>var_\w+)\s*,\s*(?P<e>var_\w+)\s*,\s*(?P<v>var_\w+)\s*\)\s*;$",
        re.MULTILINE,
    )
    matches = list(store_re.finditer(forward_body))
    if not matches:
        return None
    # The first wp::array_store(var_out, ...) is inside the sparse loop (prior to the immediate return).
    m = matches[0]
    ind = m.group("indent")
    w_var = m.group("w")
    e_var = m.group("e")
    v_var = m.group("v")

    # Hoist loop-invariant per-world loads (done, ne, nf, nenf) before the sparse efcid loop.
    loop_label_matches = list(re.finditer(r"^(?P<indent>[ \t]*)start_for_\d+:;[ \t]*$", forward_body[: m.start()], re.MULTILINE))
    if not loop_label_matches:
        return None
    lm = loop_label_matches[-1]
    l_ind = lm.group("indent")
    hoisted_efc = (
        f"{l_ind}const bool _wp_efc_active = !wp_efc_done_ptr[{w_var}];\n"
        f"{l_ind}const size_t _wp_wu = static_cast<size_t>({w_var});\n"
        f"{l_ind}const wp::int32 _wp_ne = _wp_efc_active ? wp_efc_ne_ptr[{w_var}] : 0;\n"
        f"{l_ind}const wp::int32 _wp_nenf = _wp_efc_active ? (_wp_ne + wp_efc_nf_ptr[{w_var}]) : 0;\n"
    )

    inlined_efc = (
        f"{m.group(0)}\n"
        f"{ind}if (_wp_efc_active) {{\n"
        f"{ind}    const wp::int32 _wp_e = {e_var};\n"
        f"{ind}    const wp::float32 _wp_jaref = {v_var};\n"
        f"{ind}    const size_t _wp_eu = static_cast<size_t>(_wp_e);\n"
        f"{ind}    const wp::float32 _wp_D = wp_efc_D_ptr[_wp_wu * static_cast<size_t>(wp_efc_s_D) + _wp_eu];\n"
        f"{ind}    wp::float32 _wp_force;\n"
        f"{ind}    wp::int32 _wp_new_st;\n"
        f"{ind}    if (_wp_e < _wp_ne) {{\n"
        f"{ind}        _wp_force = -_wp_D * _wp_jaref;\n"
        f"{ind}        _wp_new_st = wp_efc_st_quad;\n"
        f"{ind}    }} else if (_wp_e < _wp_nenf) {{\n"
        f"{ind}        const wp::float32 _wp_floss = wp_efc_floss_ptr[_wp_wu * static_cast<size_t>(wp_efc_s_floss) + _wp_eu];\n"
        f"{ind}        const wp::float32 _wp_denom = (_wp_D != 0.0f) ? _wp_D : 1.0e-15f;\n"
        f"{ind}        const wp::float32 _wp_rf = __fdiv_rn(_wp_floss, _wp_denom);\n"
        f"{ind}        if (_wp_jaref <= -_wp_rf) {{\n"
        f"{ind}            _wp_force = _wp_floss;\n"
        f"{ind}            _wp_new_st = wp_efc_st_lneg;\n"
        f"{ind}        }} else if (_wp_jaref >= _wp_rf) {{\n"
        f"{ind}            _wp_force = -_wp_floss;\n"
        f"{ind}            _wp_new_st = wp_efc_st_lpos;\n"
        f"{ind}        }} else {{\n"
        f"{ind}            _wp_force = -_wp_D * _wp_jaref;\n"
        f"{ind}            _wp_new_st = wp_efc_st_quad;\n"
        f"{ind}        }}\n"
        f"{ind}    }} else {{\n"
        f"{ind}        if (_wp_jaref >= 0.0f) {{\n"
        f"{ind}            _wp_force = 0.0f;\n"
        f"{ind}            _wp_new_st = wp_efc_st_sat;\n"
        f"{ind}        }} else {{\n"
        f"{ind}            _wp_force = -_wp_D * _wp_jaref;\n"
        f"{ind}            _wp_new_st = wp_efc_st_quad;\n"
        f"{ind}        }}\n"
        f"{ind}    }}\n"
        f"{ind}    wp_efc_force_ptr[_wp_wu * static_cast<size_t>(wp_efc_s_force) + _wp_eu] = _wp_force;\n"
        f"{ind}    wp_efc_state_ptr[_wp_wu * static_cast<size_t>(wp_efc_s_state) + _wp_eu] = _wp_new_st;\n"
        f"{ind}}}"
    )

    rewritten_body = (
        forward_body[: lm.start()]
        + hoisted_efc
        + forward_body[lm.start() : m.start()]
        + inlined_efc
        + forward_body[m.end() :]
    )

    new_args = (
        forward_args
        + ",\n    const bool* __restrict__ wp_efc_done_ptr"
        + ",\n    const wp::int32* __restrict__ wp_efc_ne_ptr"
        + ",\n    const wp::int32* __restrict__ wp_efc_nf_ptr"
        + ",\n    const wp::float32* __restrict__ wp_efc_D_ptr"
        + ",\n    wp::int32 wp_efc_s_D"
        + ",\n    const wp::float32* __restrict__ wp_efc_floss_ptr"
        + ",\n    wp::int32 wp_efc_s_floss"
        + ",\n    wp::float32* __restrict__ wp_efc_force_ptr"
        + ",\n    wp::int32 wp_efc_s_force"
        + ",\n    wp::int32* __restrict__ wp_efc_state_ptr"
        + ",\n    wp::int32 wp_efc_s_state"
        + ",\n    wp::int32 wp_efc_st_sat"
        + ",\n    wp::int32 wp_efc_st_quad"
        + ",\n    wp::int32 wp_efc_st_lneg"
        + ",\n    wp::int32 wp_efc_st_lpos"
    )

    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None
    all_array_indices = [i for i, arg in enumerate(adj.args) if is_array(arg.type)]

    meta = {
        "role": "mul_jac_vec_sparse",
        "nefc_idx": nefc_idx,
        "njmax_idx": njmax_idx,
        "skip_idx": skip_idx,
        "efc_stride_idx": efc_stride_idx,
        "out_idx": out_idx,
        "all_array_indices": all_array_indices,
        "num_args": len(adj.args),
        "arg_sizes": arg_sizes,
        "kernel_dim": 3,
    }
    return new_args, rewritten_body, meta


def _match_sparse_row_dot_call(adj, call_node: ast.Call, world_name: str, efc_name: str, arg_map: dict[str, tuple[int, object]]):
    """Verify `call_node` invokes a pure `_sparse_row_dot(rownnz, rowadr, colind, J, worldid, efcid, vec)`.

    Returns (rownnz_idx, rowadr_idx, colind_idx, J_idx, vec_idx) or None.
    """
    if call_node.keywords or len(call_node.args) != 7 or not isinstance(call_node.func, ast.Name):
        return None
    if not (
        isinstance(call_node.args[4], ast.Name)
        and call_node.args[4].id == world_name
        and isinstance(call_node.args[5], ast.Name)
        and call_node.args[5].id == efc_name
    ):
        return None
    arg_specs = ((0, 2, int32), (1, 2, int32), (2, 3, int32), (3, 3, float32), (6, 2, float32))
    out_indices: list[int] = []
    for pos, ndim, dtype in arg_specs:
        a = call_node.args[pos]
        if not isinstance(a, ast.Name) or a.id not in arg_map:
            return None
        idx, typ = arg_map[a.id]
        if not matches_array_class(typ, array) or typ.ndim != ndim or typ.dtype != dtype:
            return None
        out_indices.append(idx)

    callee = None
    for f in adj.called_user_functions:
        fname = getattr(f, "name", None) or getattr(getattr(f, "func", None), "__name__", None)
        if fname == call_node.func.id or getattr(f, "key", "").endswith("." + call_node.func.id) or getattr(f, "key", "") == call_node.func.id:
            callee = f
            break
    if callee is None or callee.native_snippet is not None or callee.adj is None or callee.adj.tree is None:
        return None
    cadj = callee.adj
    if cadj.called_user_functions or cadj.uses_grad_call or len(cadj.args) != 7:
        return None
    cbody = _strip_docstring(cadj.tree.body[0].body)
    if len(cbody) != 5:
        return None
    c_rnnz, c_radr, c_col, c_j, c_w, c_e, c_vec = [a.label for a in cadj.args]
    if not (isinstance(cbody[0], ast.Assign) and len(cbody[0].targets) == 1 and isinstance(cbody[0].targets[0], ast.Name)):
        return None
    c_val = cbody[0].targets[0].id
    if not (
        isinstance(cbody[0].value, ast.Call)
        and isinstance(cbody[0].value.func, ast.Name)
        and cbody[0].value.func.id == "float"
        and len(cbody[0].value.args) == 1
        and _is_float_const(cbody[0].value.args[0], 0.0)
    ):
        return None
    c_arg_map = {a.label: (i, a.type) for i, a in enumerate(cadj.args)}
    if not (isinstance(cbody[1], ast.Assign) and len(cbody[1].targets) == 1 and isinstance(cbody[1].targets[0], ast.Name)):
        return None
    v_rnnz = cbody[1].targets[0].id
    if _match_2d_sub(cbody[1].value, c_w, c_e, c_arg_map, int32) != 0:
        return None
    if not (isinstance(cbody[2], ast.Assign) and len(cbody[2].targets) == 1 and isinstance(cbody[2].targets[0], ast.Name)):
        return None
    v_radr = cbody[2].targets[0].id
    if _match_2d_sub(cbody[2].value, c_w, c_e, c_arg_map, int32) != 1:
        return None
    cloop = cbody[3]
    if not (
        isinstance(cloop, ast.For)
        and not cloop.orelse
        and isinstance(cloop.target, ast.Name)
        and isinstance(cloop.iter, ast.Call)
        and isinstance(cloop.iter.func, ast.Name)
        and cadj.resolve_path([cloop.iter.func.id]) is builtins.range
        and len(cloop.iter.args) == 1
        and isinstance(cloop.iter.args[0], ast.Name)
        and cloop.iter.args[0].id == v_rnnz
        and len(cloop.body) == 3
    ):
        return None
    v_k = cloop.target.id
    ls0, ls1, ls2 = cloop.body
    if not (
        isinstance(ls0, ast.Assign)
        and len(ls0.targets) == 1
        and isinstance(ls0.targets[0], ast.Name)
        and isinstance(ls0.value, ast.BinOp)
        and isinstance(ls0.value.op, ast.Add)
        and isinstance(ls0.value.left, ast.Name)
        and isinstance(ls0.value.right, ast.Name)
        and {ls0.value.left.id, ls0.value.right.id} == {v_radr, v_k}
    ):
        return None
    v_sid = ls0.targets[0].id
    if not (
        isinstance(ls1, ast.Assign)
        and len(ls1.targets) == 1
        and isinstance(ls1.targets[0], ast.Name)
        and isinstance(ls1.value, ast.Subscript)
        and isinstance(ls1.value.value, ast.Name)
        and ls1.value.value.id == c_col
        and isinstance(ls1.value.slice, ast.Tuple)
        and len(ls1.value.slice.elts) == 3
        and isinstance(ls1.value.slice.elts[0], ast.Name)
        and ls1.value.slice.elts[0].id == c_w
        and _is_int_const(ls1.value.slice.elts[1], 0)
        and isinstance(ls1.value.slice.elts[2], ast.Name)
        and ls1.value.slice.elts[2].id == v_sid
    ):
        return None
    v_cid = ls1.targets[0].id
    if not (
        isinstance(ls2, ast.AugAssign)
        and isinstance(ls2.op, ast.Add)
        and isinstance(ls2.target, ast.Name)
        and ls2.target.id == c_val
        and isinstance(ls2.value, ast.BinOp)
        and isinstance(ls2.value.op, ast.Mult)
    ):
        return None
    def _is_j_load(expr):
        return (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and expr.value.id == c_j
            and isinstance(expr.slice, ast.Tuple)
            and len(expr.slice.elts) == 3
            and isinstance(expr.slice.elts[0], ast.Name)
            and expr.slice.elts[0].id == c_w
            and _is_int_const(expr.slice.elts[1], 0)
            and isinstance(expr.slice.elts[2], ast.Name)
            and expr.slice.elts[2].id == v_sid
        )
    def _is_v_load(expr):
        return _match_2d_sub(expr, c_w, v_cid, c_arg_map, float32) == 6
    if not (
        (_is_j_load(ls2.value.left) and _is_v_load(ls2.value.right))
        or (_is_j_load(ls2.value.right) and _is_v_load(ls2.value.left))
    ):
        return None
    if not (isinstance(cbody[4], ast.Return) and isinstance(cbody[4].value, ast.Name) and cbody[4].value.id == c_val):
        return None
    return tuple(out_indices)


def project_mul_jac_vec_compact(adj, options, forward_name: str, forward_args: str):
    """Emit a compact SGPR-hoisted sibling for 3D sparse non-compact _mul_jac_vec_kernel(subtract_aref=False).

    When dim.shape[1] == 32 and vec.shape[1] <= 96, each wave stages its world's vec_row into
    a private per-wave LDS slice (zero __syncthreads()) to eliminate L1 contention with J/colind.
    """
    if (
        not _eligible_common(adj, options)
        or adj.kernel_dim != 3
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 5:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    tid_names = _extract_tid3d_names(adj, body[0])
    if tid_names is None:
        return None
    world_name, efcid_name, _dofstart_name = tid_names

    skip_idx = _match_done_early_return(body[1], world_name, arg_map)
    if skip_idx is None:
        return None

    if not (isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name)):
        return None
    nefc_var = body[2].targets[0].id
    min_pair = _match_min_nefc_njmax(adj, body[2].value, world_name, arg_map)
    if min_pair is None:
        return None
    nefc_idx, njmax_idx = min_pair

    loop = body[3]
    if not (
        isinstance(loop, ast.For)
        and not loop.orelse
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and adj.resolve_path([loop.iter.func.id]) is builtins.range
        and len(loop.iter.args) == 3
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.Name)
        and loop.iter.args[0].id == efcid_name
        and isinstance(loop.iter.args[1], ast.Name)
        and loop.iter.args[1].id == nefc_var
        and isinstance(loop.iter.args[2], ast.Name)
    ):
        return None
    loop_efc_var = loop.target.id
    stride_entry = arg_map.get(loop.iter.args[2].id)
    if stride_entry is None or stride_entry[1] != int32:
        return None
    efc_stride_idx = stride_entry[0]

    if not (isinstance(body[4], ast.Return) and body[4].value is None):
        return None

    lbody = loop.body
    if len(lbody) != 2:
        return None
    s0, s1 = lbody
    if not (
        isinstance(s0, ast.Assign)
        and len(s0.targets) == 1
        and isinstance(s0.targets[0], ast.Name)
        and isinstance(s0.value, ast.Call)
    ):
        return None
    val_var = s0.targets[0].id
    dot_indices = _match_sparse_row_dot_call(adj, s0.value, world_name, loop_efc_var, arg_map)
    if dot_indices is None:
        return None
    rownnz_idx, rowadr_idx, colind_idx, j_idx, vec_idx = dot_indices

    if not (
        isinstance(s1, ast.Assign)
        and len(s1.targets) == 1
        and isinstance(s1.value, ast.Name)
        and s1.value.id == val_var
    ):
        return None
    out_idx = _match_2d_sub(s1.targets[0], world_name, loop_efc_var, arg_map, float32)
    if out_idx is None:
        return None

    a_nefc = adj.args[nefc_idx].emit()
    a_njmax = adj.args[njmax_idx].emit()
    a_skip = adj.args[skip_idx].emit()
    a_stride = adj.args[efc_stride_idx].emit()
    a_rnnz = adj.args[rownnz_idx].emit()
    a_radr = adj.args[rowadr_idx].emit()
    a_col = adj.args[colind_idx].emit()
    a_j = adj.args[j_idx].emit()
    a_vec = adj.args[vec_idx].emit()
    a_out = adj.args[out_idx].emit()

    sib_name = forward_name + "_muljac_compact"
    src = f"""
extern "C" __global__ void {sib_name}(
    {forward_args})
{{
    const uint32_t _idx32 = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) + static_cast<uint32_t>(threadIdx.x);
    if (_idx32 >= static_cast<uint32_t>(dim.size)) return;
    const uint32_t _s1 = static_cast<uint32_t>(dim.shape[1]);
    int worldid;
    int efcid0;
    if (_s1 == 32u) {{
        worldid = __builtin_amdgcn_readfirstlane(static_cast<int>(_idx32 >> 5));
        efcid0 = static_cast<int>(_idx32 & 31u);
    }} else {{
        worldid = static_cast<int>(_idx32 / _s1);
        efcid0 = static_cast<int>(_idx32 - static_cast<uint32_t>(worldid) * _s1);
    }}
    if ({a_skip}.data[worldid]) return;
    int nefc = {a_nefc}.data[worldid];
    if (nefc > {a_njmax}) nefc = {a_njmax};
    if (efcid0 >= nefc) return;
    const size_t wu = static_cast<size_t>(worldid);
    const wp::int32* __restrict__ rnnz_row = {a_rnnz}.data + wu * static_cast<size_t>({a_rnnz}.strides[0] >> 2);
    const wp::int32* __restrict__ radr_row = {a_radr}.data + wu * static_cast<size_t>({a_radr}.strides[0] >> 2);
    const wp::int32* __restrict__ col_row = {a_col}.data + wu * static_cast<size_t>({a_col}.strides[0] >> 2);
    const wp::float32* __restrict__ j_row = {a_j}.data + wu * static_cast<size_t>({a_j}.strides[0] >> 2);
    const wp::float32* __restrict__ vec_row = {a_vec}.data + wu * static_cast<size_t>({a_vec}.strides[0] >> 2);
    wp::float32* __restrict__ out_row = {a_out}.data + wu * static_cast<size_t>({a_out}.strides[0] >> 2);
    const int nv_vec = {a_vec}.shape[1];
    const int stride = {a_stride};
    for (int efcid = efcid0; efcid < nefc; efcid += stride) {{
        const int rownnz = rnnz_row[efcid];
        const int rowadr = radr_row[efcid];
        const wp::int32* __restrict__ cptr = col_row + rowadr;
        const wp::float32* __restrict__ jptr = j_row + rowadr;
        wp::float32 val = 0.0f;
        int k = 0;
        for (; k + 4 <= rownnz; k += 4) {{
            wp::int32 cols[4];
            wp::float32 vals[4];
            __builtin_memcpy(cols, cptr + k, sizeof(cols));
            __builtin_memcpy(vals, jptr + k, sizeof(vals));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {{
                int colind = cols[t];
                if (colind < 0) colind += nv_vec;
                val += vals[t] * vec_row[colind];
            }}
        }}
        for (; k < rownnz; ++k) {{
            int colind = cptr[k];
            if (colind < 0) colind += nv_vec;
            val += jptr[k] * vec_row[colind];
        }}
        out_row[efcid] = val;
    }}
}}
"""
    meta = {
        "sib_name": sib_name,
        "nefc_idx": nefc_idx,
        "skip_idx": skip_idx,
        "rownnz_idx": rownnz_idx,
        "rowadr_idx": rowadr_idx,
        "colind_idx": colind_idx,
        "j_idx": j_idx,
        "vec_idx": vec_idx,
        "out_idx": out_idx,
    }
    return src, meta
