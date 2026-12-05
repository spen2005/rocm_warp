# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wave32 conid-deduplicated gfx1201 sibling for contact constraint row updates."""

from __future__ import annotations

import ast
import inspect

import warp as wp
from warp._src.types import array, float32, int32, is_array, is_struct, matches_array_class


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
        or adj.kernel_dim != 2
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
            val = _resolve_const(self.adj, node.args[0])
            if val is not None:
                return val
        return None

    def visit_Call(self, node):
        val = self._eval_wp_static(node)
        if val is not None:
            return ast.Constant(value=val)
        return self.generic_visit(node)

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is bool:
            return ast.Constant(value=not node.operand.value)
        return node

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Or):
            for v in node.values:
                if isinstance(v, ast.Constant) and v.value is True:
                    return ast.Constant(value=True)
            rem = [v for v in node.values if not (isinstance(v, ast.Constant) and v.value is False)]
            if not rem:
                return ast.Constant(value=False)
            if len(rem) == 1:
                return rem[0]
            node.values = rem
        elif isinstance(node.op, ast.And):
            for v in node.values:
                if isinstance(v, ast.Constant) and v.value is False:
                    return ast.Constant(value=False)
            rem = [v for v in node.values if not (isinstance(v, ast.Constant) and v.value is True)]
            if not rem:
                return ast.Constant(value=True)
            if len(rem) == 1:
                return rem[0]
            node.values = rem
        return node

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
        node.test = self.visit(node.test)
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return self._visit_stmt_list(node.body if node.test.value else node.orelse)
        node.body = self._visit_stmt_list(node.body)
        node.orelse = self._visit_stmt_list(node.orelse)
        return node


def _is_wp_call(adj, node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and isinstance(node.func.value, ast.Name)
        and not node.keywords
        and adj.resolve_path([node.func.value.id]) is wp
    )


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _is_int_const(node: ast.AST, val: int) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == val


def _is_float_const(node: ast.AST, val: float) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == val
    )


def _is_subscript_1d(node: ast.AST, arr_name: str, idx_name: str) -> bool:
    return isinstance(node, ast.Subscript) and _is_name(node.value, arr_name) and _is_name(node.slice, idx_name)


def _is_subscript_2d(node: ast.AST, arr_name: str, idx0_name: str, idx1_name: str) -> bool:
    return (
        isinstance(node, ast.Subscript)
        and _is_name(node.value, arr_name)
        and isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 2
        and _is_name(node.slice.elts[0], idx0_name)
        and _is_name(node.slice.elts[1], idx1_name)
    )


def _is_shape0_mod(node: ast.AST, w_name: str, arr_name: str) -> bool:
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mod)
        and _is_name(node.left, w_name)
        and isinstance(node.right, ast.Subscript)
        and isinstance(node.right.value, ast.Attribute)
        and node.right.value.attr == "shape"
        and _is_name(node.right.value.value, arr_name)
        and _is_int_const(node.right.slice, 0)
    )


def _is_vec_type(t, scalar_type, length: int) -> bool:
    return getattr(t, "_wp_scalar_type_", None) is scalar_type and getattr(t, "_length_", None) == length


def _is_arr_scalar(t, ndim: int, scalar_type) -> bool:
    return matches_array_class(t, array) and t.ndim == ndim and t.dtype is scalar_type


def _is_arr_vec(t, ndim: int, scalar_type, length: int) -> bool:
    return matches_array_class(t, array) and t.ndim == ndim and _is_vec_type(t.dtype, scalar_type, length)


def _check_arg_types(args) -> bool:
    if len(args) != 30:
        return False
    checks = (
        _is_arr_scalar(args[0].type, 1, float32),       # opt_timestep
        args[1].type is int32,                          # opt_disableflags
        _is_arr_scalar(args[2].type, 1, float32),       # opt_impratio_invsqrt
        _is_arr_vec(args[3].type, 2, float32, 2),       # body_invweight0
        _is_arr_scalar(args[4].type, 1, int32),         # geom_bodyid
        _is_arr_scalar(args[5].type, 1, int32),         # ne_in
        _is_arr_scalar(args[6].type, 1, int32),         # nf_in
        _is_arr_scalar(args[7].type, 1, int32),         # nl_in
        _is_arr_scalar(args[8].type, 1, int32),         # nefc_in
        _is_arr_scalar(args[9].type, 2, int32),         # contact_efc_address_in
        _is_arr_scalar(args[10].type, 2, float32),      # efc_Jqvel_in
        args[11].type is int32,                         # njmax_in
        _is_arr_scalar(args[12].type, 1, float32),      # dist_in
        _is_arr_scalar(args[13].type, 1, int32),        # condim_in
        _is_arr_scalar(args[14].type, 1, float32),      # includemargin_in
        _is_arr_vec(args[15].type, 1, int32, 2),        # geom_in
        _is_arr_vec(args[16].type, 1, float32, 5),      # friction_in
        _is_arr_vec(args[17].type, 1, float32, 2),      # solref_in
        _is_arr_vec(args[18].type, 1, float32, 2),      # solreffriction_in
        _is_arr_vec(args[19].type, 1, float32, 5),      # solimp_in
        _is_arr_scalar(args[20].type, 1, float32),      # adhesion_in
        args[21].type is int32,                         # efc_stride_in
        _is_arr_scalar(args[22].type, 2, int32),        # efc_type_out
        _is_arr_scalar(args[23].type, 2, int32),        # efc_id_out
        _is_arr_scalar(args[24].type, 2, float32),      # efc_pos_out
        _is_arr_scalar(args[25].type, 2, float32),      # efc_margin_out
        _is_arr_scalar(args[26].type, 2, float32),      # efc_D_out
        _is_arr_scalar(args[27].type, 2, float32),      # efc_vel_out
        _is_arr_scalar(args[28].type, 2, float32),      # efc_aref_out
        _is_arr_scalar(args[29].type, 2, float32),      # efc_frictionloss_out
    )
    return all(checks)


def _match_assign_name(stmt: ast.stmt) -> tuple[str, ast.AST] | None:
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id, stmt.value
    return None


def _verify_efc_row_helper(efc_row_fn) -> dict | None:
    """Verify _efc_row and _contact_kbimp helpers and extract MuJoCo scalar constants."""
    py_fn = getattr(efc_row_fn, "func", None)
    if py_fn is None or getattr(efc_row_fn, "key", None) != "_efc_row":
        return None
    globs = getattr(py_fn, "__globals__", None)
    if not isinstance(globs, dict):
        return None
    types_mod = globs.get("types")
    disable_bit = globs.get("DisableBit")
    kbimp_fn = globs.get("_contact_kbimp")
    efc_d_fn = globs.get("_efc_D")
    if types_mod is None or disable_bit is None or kbimp_fn is None or efc_d_fn is None:
        return None
    try:
        mj_minval = float(types_mod.MJ_MINVAL)
        mj_minimp = float(types_mod.MJ_MINIMP)
        mj_maximp = float(types_mod.MJ_MAXIMP)
        refsafe = int(disable_bit.REFSAFE)
    except Exception:
        return None
    # Verify _efc_row and _contact_kbimp signatures haven't changed.
    try:
        row_sig = inspect.signature(py_fn)
        kbimp_py = getattr(kbimp_fn, "func", None)
        if kbimp_py is None or len(row_sig.parameters) != 24:
            return None
        kbimp_sig = inspect.signature(kbimp_py)
        if len(kbimp_sig.parameters) != 6:
            return None
    except Exception:
        return None
    return {
        "mj_minval": mj_minval,
        "mj_minimp": mj_minimp,
        "mj_maximp": mj_maximp,
        "refsafe": refsafe,
    }


def _match_contact_update(adj, options) -> dict | None:
    if not _eligible_common(adj, options):
        return None
    if not _check_arg_types(adj.args):
        return None

    tree = getattr(adj, "tree", None)
    if tree is None or not getattr(tree, "body", None) or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    fn = _FoldStatic(adj).visit(_clone_ast(tree.body[0]))
    if not isinstance(fn, ast.FunctionDef):
        return None
    body = _strip_docstring(fn.body)
    if len(body) != 7:
        return None

    p = [a.label for a in adj.args]
    # 0: worldid, tid = wp.tid()
    s0 = body[0]
    if not (
        isinstance(s0, ast.Assign)
        and len(s0.targets) == 1
        and isinstance(s0.targets[0], ast.Tuple)
        and len(s0.targets[0].elts) == 2
        and isinstance(s0.targets[0].elts[0], ast.Name)
        and isinstance(s0.targets[0].elts[1], ast.Name)
        and _is_wp_call(adj, s0.value, "tid")
        and not s0.value.args
    ):
        return None
    w_var, t_var = s0.targets[0].elts[0].id, s0.targets[0].elts[1].id

    # 1: efcid_start = ne_in[w] + nf_in[w] + nl_in[w] + tid
    m1 = _match_assign_name(body[1])
    if m1 is None:
        return None
    efcid_start_var, v1 = m1
    if not (
        isinstance(v1, ast.BinOp)
        and isinstance(v1.op, ast.Add)
        and _is_name(v1.right, t_var)
        and isinstance(v1.left, ast.BinOp)
        and isinstance(v1.left.op, ast.Add)
        and _is_subscript_1d(v1.left.right, p[7], w_var)
        and isinstance(v1.left.left, ast.BinOp)
        and isinstance(v1.left.left.op, ast.Add)
        and _is_subscript_1d(v1.left.left.left, p[5], w_var)
        and _is_subscript_1d(v1.left.left.right, p[6], w_var)
    ):
        return None

    # 2: efcid_end = wp.min(nefc_in[w], njmax_in)
    m2 = _match_assign_name(body[2])
    if m2 is None:
        return None
    efcid_end_var, v2 = m2
    if not (
        _is_wp_call(adj, v2, "min")
        and len(v2.args) == 2
        and _is_subscript_1d(v2.args[0], p[8], w_var)
        and _is_name(v2.args[1], p[11])
    ):
        return None

    # 3: timestep = opt_timestep[w % opt_timestep.shape[0]]
    m3 = _match_assign_name(body[3])
    if m3 is None:
        return None
    timestep_var, v3 = m3
    if not (isinstance(v3, ast.Subscript) and _is_name(v3.value, p[0]) and _is_shape0_mod(v3.slice, w_var, p[0])):
        return None

    # 4: impratio_invsqrt = opt_impratio_invsqrt[w % opt_impratio_invsqrt.shape[0]]
    m4 = _match_assign_name(body[4])
    if m4 is None:
        return None
    impratio_var, v4 = m4
    if not (isinstance(v4, ast.Subscript) and _is_name(v4.value, p[2]) and _is_shape0_mod(v4.slice, w_var, p[2])):
        return None

    # 5: body_invweight0_id = w % body_invweight0.shape[0]
    m5 = _match_assign_name(body[5])
    if m5 is None:
        return None
    bw_id_var, v5 = m5
    if not _is_shape0_mod(v5, w_var, p[3]):
        return None

    # 6: for efcid in range(efcid_start, efcid_end, efc_stride_in):
    s6 = body[6]
    if not (
        isinstance(s6, ast.For)
        and not s6.orelse
        and isinstance(s6.target, ast.Name)
        and isinstance(s6.iter, ast.Call)
        and isinstance(s6.iter.func, ast.Name)
        and s6.iter.func.id == "range"
        and not s6.iter.keywords
        and len(s6.iter.args) == 3
        and _is_name(s6.iter.args[0], efcid_start_var)
        and _is_name(s6.iter.args[1], efcid_end_var)
        and _is_name(s6.iter.args[2], p[21])
    ):
        return None
    efcid_var = s6.target.id
    lbody = s6.body
    if len(lbody) < 19:
        return None

    # Prefix assignments inside the loop (indices 0..14):
    # 0: conid = efc_id_out[w, efcid]
    lm0 = _match_assign_name(lbody[0])
    if lm0 is None or not _is_subscript_2d(lm0[1], p[23], w_var, efcid_var):
        return None
    conid_var = lm0[0]

    # 1: dimid = efcid - contact_efc_address_in[conid, 0]
    lm1 = _match_assign_name(lbody[1])
    if lm1 is None or not (
        isinstance(lm1[1], ast.BinOp)
        and isinstance(lm1[1].op, ast.Sub)
        and _is_name(lm1[1].left, efcid_var)
        and isinstance(lm1[1].right, ast.Subscript)
        and _is_name(lm1[1].right.value, p[9])
        and isinstance(lm1[1].right.slice, ast.Tuple)
        and len(lm1[1].right.slice.elts) == 2
        and _is_name(lm1[1].right.slice.elts[0], conid_var)
        and _is_int_const(lm1[1].right.slice.elts[1], 0)
    ):
        return None
    dimid_var = lm1[0]

    # 2: condim = condim_in[conid]
    lm2 = _match_assign_name(lbody[2])
    if lm2 is None or not _is_subscript_1d(lm2[1], p[13], conid_var):
        return None
    condim_var = lm2[0]

    # 3: includemargin = includemargin_in[conid]
    lm3 = _match_assign_name(lbody[3])
    if lm3 is None or not _is_subscript_1d(lm3[1], p[14], conid_var):
        return None
    margin_var = lm3[0]

    # 4: pos = dist_in[conid] - includemargin
    lm4 = _match_assign_name(lbody[4])
    if lm4 is None or not (
        isinstance(lm4[1], ast.BinOp)
        and isinstance(lm4[1].op, ast.Sub)
        and _is_subscript_1d(lm4[1].left, p[12], conid_var)
        and _is_name(lm4[1].right, margin_var)
    ):
        return None
    pos_var = lm4[0]

    # 5: geom = geom_in[conid]
    lm5 = _match_assign_name(lbody[5])
    if lm5 is None or not _is_subscript_1d(lm5[1], p[15], conid_var):
        return None
    geom_var = lm5[0]

    # 6: Jqvel = efc_Jqvel_in[w, efcid]
    lm6 = _match_assign_name(lbody[6])
    if lm6 is None or not _is_subscript_2d(lm6[1], p[10], w_var, efcid_var):
        return None
    jqvel_var = lm6[0]

    # 7-8: body1 = geom_bodyid[geom[0]], body2 = geom_bodyid[geom[1]]
    lm7 = _match_assign_name(lbody[7])
    lm8 = _match_assign_name(lbody[8])
    if lm7 is None or lm8 is None:
        return None
    body1_var, body2_var = lm7[0], lm8[0]
    if not (
        isinstance(lm7[1], ast.Subscript)
        and _is_name(lm7[1].value, p[4])
        and isinstance(lm7[1].slice, ast.Subscript)
        and _is_name(lm7[1].slice.value, geom_var)
        and _is_int_const(lm7[1].slice.slice, 0)
        and isinstance(lm8[1], ast.Subscript)
        and _is_name(lm8[1].value, p[4])
        and isinstance(lm8[1].slice, ast.Subscript)
        and _is_name(lm8[1].slice.value, geom_var)
        and _is_int_const(lm8[1].slice.slice, 1)
    ):
        return None

    # 9: invweight = body_invweight0[body_invweight0_id, body1][0] + body_invweight0[body_invweight0_id, body2][0]
    lm9 = _match_assign_name(lbody[9])
    if lm9 is None or not (
        isinstance(lm9[1], ast.BinOp)
        and isinstance(lm9[1].op, ast.Add)
        and isinstance(lm9[1].left, ast.Subscript)
        and _is_int_const(lm9[1].left.slice, 0)
        and _is_subscript_2d(lm9[1].left.value, p[3], bw_id_var, body1_var)
        and isinstance(lm9[1].right, ast.Subscript)
        and _is_int_const(lm9[1].right.slice, 0)
        and _is_subscript_2d(lm9[1].right.value, p[3], bw_id_var, body2_var)
    ):
        return None
    invweight_var = lm9[0]

    # 10: invweight_scale = 1.0
    lm10 = _match_assign_name(lbody[10])
    if lm10 is None or not _is_float_const(lm10[1], 1.0):
        return None
    invweight_scale_var = lm10[0]

    # 11: solref = solref_in[conid]
    lm11 = _match_assign_name(lbody[11])
    if lm11 is None or not _is_subscript_1d(lm11[1], p[17], conid_var):
        return None
    solref_var = lm11[0]

    # 12: solimp = solimp_in[conid]
    lm12 = _match_assign_name(lbody[12])
    if lm12 is None or not _is_subscript_1d(lm12[1], p[19], conid_var):
        return None
    solimp_var = lm12[0]

    # 13: ref = solref
    lm13 = _match_assign_name(lbody[13])
    if lm13 is None or not _is_name(lm13[1], solref_var):
        return None
    ref_var = lm13[0]

    # 14: pos_aref = pos
    lm14 = _match_assign_name(lbody[14])
    if lm14 is None or not _is_name(lm14[1], pos_var):
        return None
    pos_aref_var = lm14[0]

    # 15: cone-type specific branch (after _FoldStatic):
    #   elliptic: `if dimid > 0:`
    #   pyramidal: `if condim > 1:`
    s_cone = lbody[15]
    if not (
        isinstance(s_cone, ast.If)
        and not s_cone.orelse
        and isinstance(s_cone.test, ast.Compare)
        and len(s_cone.test.ops) == 1
        and isinstance(s_cone.test.ops[0], ast.Gt)
        and len(s_cone.test.comparators) == 1
    ):
        return None
    if _is_name(s_cone.test.left, dimid_var) and _is_int_const(s_cone.test.comparators[0], 0):
        is_elliptic = True
        if len(s_cone.body) != 5:
            return None
    elif _is_name(s_cone.test.left, condim_var) and _is_int_const(s_cone.test.comparators[0], 1):
        is_elliptic = False
        if len(s_cone.body) != 4:
            return None
    else:
        return None

    # 16: if condim == 1: efc_type = CONTACT_FRICTIONLESS else: efc_type = CONTACT_ELLIPTIC/PYRAMIDAL
    s_type = lbody[16]
    if not (
        isinstance(s_type, ast.If)
        and isinstance(s_type.test, ast.Compare)
        and len(s_type.test.ops) == 1
        and isinstance(s_type.test.ops[0], ast.Eq)
        and _is_name(s_type.test.left, condim_var)
        and len(s_type.test.comparators) == 1
        and _is_int_const(s_type.test.comparators[0], 1)
        and len(s_type.body) == 1
        and len(s_type.orelse) == 1
    ):
        return None
    mt0 = _match_assign_name(s_type.body[0])
    mt1 = _match_assign_name(s_type.orelse[0])
    if mt0 is None or mt1 is None or mt0[0] != mt1[0]:
        return None
    efc_type_var = mt0[0]
    c_frictionless = _resolve_const(adj, mt0[1])
    c_contact = _resolve_const(adj, mt1[1])
    if not (type(c_frictionless) is int and type(c_contact) is int):
        return None

    # 17: row_disableflags = opt_disableflags
    lm17 = _match_assign_name(lbody[17])
    if lm17 is None or not _is_name(lm17[1], p[1]):
        return None
    row_flags_var = lm17[0]

    idx = 18
    has_elliptic_discrete_refsafe = False
    if idx < len(lbody) and isinstance(lbody[idx], ast.If) and not lbody[idx].orelse:
        # Optional `if dimid > 0: row_disableflags = opt_disableflags | DisableBit.REFSAFE`
        s_rd = lbody[idx]
        if (
            is_elliptic
            and isinstance(s_rd.test, ast.Compare)
            and len(s_rd.test.ops) == 1
            and isinstance(s_rd.test.ops[0], ast.Gt)
            and _is_name(s_rd.test.left, dimid_var)
            and len(s_rd.test.comparators) == 1
            and _is_int_const(s_rd.test.comparators[0], 0)
            and len(s_rd.body) == 1
        ):
            mrd = _match_assign_name(s_rd.body[0])
            if (
                mrd is not None
                and mrd[0] == row_flags_var
                and isinstance(mrd[1], ast.BinOp)
                and isinstance(mrd[1].op, ast.BitOr)
                and _is_name(mrd[1].left, p[1])
            ):
                has_elliptic_discrete_refsafe = True
                idx += 1

    # _efc_row(...) call
    if idx >= len(lbody) or not (isinstance(lbody[idx], ast.Expr) and isinstance(lbody[idx].value, ast.Call)):
        return None
    row_call = lbody[idx].value
    if not (isinstance(row_call.func, ast.Name) and not row_call.keywords and len(row_call.args) == 24):
        return None
    efc_row_fn = adj.resolve_path([row_call.func.id])
    helper_consts = _verify_efc_row_helper(efc_row_fn)
    if helper_consts is None:
        return None

    # Verify all 24 arguments to _efc_row(...)
    rargs = row_call.args
    is_discrete = _resolve_const(adj, rargs[14])
    if type(is_discrete) is not bool:
        return None
    if is_elliptic and is_discrete and not has_elliptic_discrete_refsafe:
        return None
    if not (
        _is_name(rargs[0], row_flags_var)
        and _is_name(rargs[1], w_var)
        and _is_name(rargs[2], timestep_var)
        and _is_name(rargs[3], efcid_var)
        and _is_name(rargs[4], pos_aref_var)
        and _is_name(rargs[5], pos_var)
        and _is_name(rargs[6], invweight_var)
        and _is_name(rargs[7], solref_var)
        and _is_name(rargs[8], solimp_var)
        and _is_name(rargs[9], margin_var)
        and _is_name(rargs[10], jqvel_var)
        and _is_float_const(rargs[11], 0.0)
        and _is_name(rargs[12], efc_type_var)
        and _is_name(rargs[13], conid_var)
        and _is_float_const(rargs[15], 0.0)
        and _is_name(rargs[16], p[22])
        and _is_name(rargs[17], p[23])
        and _is_name(rargs[18], p[24])
        and _is_name(rargs[19], p[25])
        and _is_name(rargs[20], p[26])
        and _is_name(rargs[21], p[27])
        and _is_name(rargs[22], p[28])
        and _is_name(rargs[23], p[29])
    ):
        return None
    idx += 1

    # If elliptic, verify trailing `if dimid > 0:` block
    if is_elliptic:
        if idx >= len(lbody) or not (
            isinstance(lbody[idx], ast.If)
            and not lbody[idx].orelse
            and isinstance(lbody[idx].test, ast.Compare)
            and len(lbody[idx].test.ops) == 1
            and isinstance(lbody[idx].test.ops[0], ast.Gt)
            and _is_name(lbody[idx].test.left, dimid_var)
            and len(lbody[idx].test.comparators) == 1
            and _is_int_const(lbody[idx].test.comparators[0], 0)
            and len(lbody[idx].body) == 4
        ):
            return None
        idx += 1

    # Optional adhesion block (2 statements: `adhesion = adhesion_in[conid]` + `if adhesion != 0.0 ...:`)
    flg_adhesion = False
    if idx < len(lbody):
        if idx + 2 != len(lbody):
            return None
        madh = _match_assign_name(lbody[idx])
        if madh is None or not _is_subscript_1d(madh[1], p[20], conid_var):
            return None
        if not (isinstance(lbody[idx + 1], ast.If) and not lbody[idx + 1].orelse):
            return None
        flg_adhesion = True
        idx += 2

    if idx != len(lbody):
        return None

    return {
        "is_elliptic": is_elliptic,
        "flg_adhesion": flg_adhesion,
        "is_discrete": is_discrete,
        "c_frictionless": c_frictionless,
        "c_contact": c_contact,
        **helper_consts,
    }


def _fmt_f32(val: float) -> str:
    return f"{float(val):.9e}f"


def _emit_contact_update_body(adj, info: dict) -> str:
    a = [arg.emit() for arg in adj.args]
    (
        opt_timestep,
        opt_disableflags,
        opt_impratio_invsqrt,
        body_invweight0,
        geom_bodyid,
        ne_in,
        nf_in,
        nl_in,
        nefc_in,
        contact_efc_address_in,
        efc_Jqvel_in,
        njmax_in,
        dist_in,
        condim_in,
        includemargin_in,
        geom_in,
        friction_in,
        solref_in,
        solreffriction_in,
        solimp_in,
        adhesion_in,
        efc_stride_in,
        efc_type_out,
        efc_id_out,
        efc_pos_out,
        efc_margin_out,
        efc_D_out,
        efc_vel_out,
        efc_aref_out,
        efc_frictionloss_out,
    ) = a

    is_elliptic = bool(info["is_elliptic"])
    flg_adhesion = bool(info["flg_adhesion"])
    is_discrete = bool(info["is_discrete"])
    c_frictionless = int(info["c_frictionless"])
    c_contact = int(info["c_contact"])
    mj_minval = _fmt_f32(info["mj_minval"])
    mj_minimp = _fmt_f32(info["mj_minimp"])
    mj_maximp = _fmt_f32(info["mj_maximp"])
    refsafe = int(info["refsafe"])

    lines: list[str] = []
    lines.append("    const int wp_ntid = static_cast<int>(dim.shape[1]);")
    lines.append("    int wp_worldid;")
    lines.append("    int wp_tid;")
    lines.append("    if ((wp_ntid & (wp_ntid - 1)) == 0) {")
    lines.append("        const int wp_shift = __ffs(wp_ntid) - 1;")
    lines.append("        wp_worldid = static_cast<int>(_idx >> wp_shift);")
    lines.append("        wp_tid = static_cast<int>(_idx & static_cast<size_t>(wp_ntid - 1));")
    lines.append("    } else {")
    lines.append("        wp_worldid = static_cast<int>(_idx / static_cast<size_t>(wp_ntid));")
    lines.append("        wp_tid = static_cast<int>(_idx - static_cast<size_t>(wp_worldid) * static_cast<size_t>(wp_ntid));")
    lines.append("    }")
    lines.append(
        f"    const int wp_efcid_start = *wp::address({ne_in}, wp_worldid)"
        f" + *wp::address({nf_in}, wp_worldid)"
        f" + *wp::address({nl_in}, wp_worldid) + wp_tid;"
    )
    lines.append(f"    const int wp_efcid_end = wp::min(*wp::address({nefc_in}, wp_worldid), {njmax_in});")
    lines.append(f"    const int wp_ts_n = {opt_timestep}.shape[0];")
    lines.append(f"    const float wp_timestep = *wp::address({opt_timestep}, (wp_ts_n == 1) ? 0 : (wp_worldid % wp_ts_n));")
    lines.append(f"    const int wp_ir_n = {opt_impratio_invsqrt}.shape[0];")
    lines.append(
        f"    const float wp_impratio_invsqrt = *wp::address({opt_impratio_invsqrt}, (wp_ir_n == 1) ? 0 : (wp_worldid % wp_ir_n));"
    )
    lines.append(f"    const int wp_bw_n = {body_invweight0}.shape[0];")
    lines.append("    const int wp_bw_id = (wp_bw_n == 1) ? 0 : (wp_worldid % wp_bw_n);")
    lines.append("    const int wp_lane = static_cast<int>(__lane_id());")
    lines.append("    const unsigned int wp_mask_le = (~0u) >> (31 - wp_lane);")
    lines.append("")
    lines.append("    int wp_efcid = wp_efcid_start;")
    lines.append("    while (__any(wp_efcid < wp_efcid_end)) {")
    lines.append("        const bool wp_active = (wp_efcid < wp_efcid_end);")
    lines.append("        int wp_conid = -1;")
    lines.append("        float wp_Jqvel = 0.0f;")
    lines.append("        if (wp_active) {")
    lines.append(f"            wp_conid = *wp::address({efc_id_out}, wp_worldid, wp_efcid);")
    lines.append(f"            wp_Jqvel = *wp::address({efc_Jqvel_in}, wp_worldid, wp_efcid);")
    lines.append("        }")
    lines.append("        const int wp_active_i = wp_active ? 1 : 0;")
    lines.append("        const int wp_prev_active = __shfl_up(wp_active_i, 1);")
    lines.append("        const int wp_prev_world = __shfl_up(wp_worldid, 1);")
    lines.append("        const int wp_prev_conid = __shfl_up(wp_conid, 1);")
    lines.append(
        "        const bool wp_same_prev = (wp_lane > 0) && wp_active && (wp_prev_active != 0)"
        " && (wp_prev_world == wp_worldid) && (wp_prev_conid == wp_conid);"
    )
    lines.append("        const bool wp_is_leader = wp_active && !wp_same_prev;")
    lines.append("        const unsigned int wp_leader_mask = static_cast<unsigned int>(__ballot(wp_is_leader));")
    lines.append("        const unsigned int wp_lower_leaders = wp_leader_mask & wp_mask_le;")
    lines.append("        const int wp_leader_lane = wp_active ? (31 - __clz(wp_lower_leaders)) : wp_lane;")
    lines.append("")

    # Leader-computed shared outputs
    if is_elliptic:
        lines.append("        int wp_c_addr0 = 0;")
    lines.append("        int wp_c_efc_type = 0;")
    lines.append("        float wp_c_pos = 0.0f;")
    lines.append("        float wp_c_margin = 0.0f;")
    lines.append("        float wp_c_D = 0.0f;")
    if is_elliptic and is_discrete:
        lines.append("        float wp_c_D_fri_base = 0.0f;")
    lines.append("        float wp_c_k_imp_pos = 0.0f;")
    lines.append("        float wp_c_b = 0.0f;")
    if is_discrete:
        lines.append("        float wp_c_f = 1.0f;")
    if is_elliptic:
        lines.append("        float wp_c_b_fri = 0.0f;")
    if flg_adhesion:
        lines.append("        float wp_c_adh_delta = 0.0f;")
    lines.append("")
    lines.append("        if (wp_is_leader) {")
    if is_elliptic:
        lines.append(f"            wp_c_addr0 = *wp::address({contact_efc_address_in}, wp_conid, 0);")
    lines.append(f"            const int wp_condim = *wp::address({condim_in}, wp_conid);")
    lines.append(f"            const float wp_margin = *wp::address({includemargin_in}, wp_conid);")
    lines.append(f"            const float wp_dist = *wp::address({dist_in}, wp_conid);")
    lines.append("            const float wp_pos = wp_dist - wp_margin;")
    lines.append(f"            const auto wp_geom = *wp::address({geom_in}, wp_conid);")
    lines.append(f"            const int wp_body1 = *wp::address({geom_bodyid}, wp_geom[0]);")
    lines.append(f"            const int wp_body2 = *wp::address({geom_bodyid}, wp_geom[1]);")
    lines.append(
        f"            float wp_invweight = (*wp::address({body_invweight0}, wp_bw_id, wp_body1))[0]"
        f" + (*wp::address({body_invweight0}, wp_bw_id, wp_body2))[0];"
    )
    lines.append(f"            const auto wp_solref = *wp::address({solref_in}, wp_conid);")
    lines.append(f"            const auto wp_solimp = *wp::address({solimp_in}, wp_conid);")
    if not is_elliptic:
        lines.append("            if (wp_condim > 1) {")
        lines.append(f"                const float wp_fri0 = (*wp::address({friction_in}, wp_conid))[0];")
        lines.append("                wp_invweight = wp_invweight + wp_fri0 * wp_fri0 * wp_invweight;")
        lines.append(
            "                wp_invweight = wp_invweight * 2.0f * wp_fri0 * wp_fri0 * wp_impratio_invsqrt * wp_impratio_invsqrt;"
        )
        lines.append("            }")
    lines.append(f"            wp_c_efc_type = (wp_condim == 1) ? {c_frictionless} : {c_contact};")
    lines.append("            float wp_timeconst = wp_solref[0];")
    lines.append("            const float wp_dampratio = wp_solref[1];")
    lines.append("            float wp_dmin = wp_solimp[0];")
    lines.append("            float wp_dmax = wp_solimp[1];")
    lines.append("            const float wp_width_raw = wp_solimp[2];")
    lines.append("            float wp_width = wp_width_raw;")
    lines.append("            float wp_mid = wp_solimp[3];")
    lines.append("            float wp_power = wp_solimp[4];")
    if not is_discrete:
        lines.append(f"            if (({opt_disableflags} & {refsafe}) == 0) {{")
        lines.append("                wp_timeconst = wp::max(wp_timeconst, 2.0f * wp_timestep);")
        lines.append("            }")
    lines.append(f"            wp_dmin = wp::clamp(wp_dmin, {mj_minimp}, {mj_maximp});")
    lines.append(f"            wp_dmax = wp::clamp(wp_dmax, {mj_minimp}, {mj_maximp});")
    lines.append(f"            wp_width = wp::max({mj_minval}, wp_width);")
    lines.append(f"            wp_mid = wp::clamp(wp_mid, {mj_minimp}, {mj_maximp});")
    lines.append("            wp_power = wp::max(1.0f, wp_power);")
    lines.append("            const float wp_dmax_sq = wp_dmax * wp_dmax;")
    lines.append(
        f"            float wp_k = (wp_solref[0] <= 0.0f)"
        f" ? (-wp_solref[0] / wp::max({mj_minval}, wp_dmax_sq))"
        f" : (1.0f / wp::max({mj_minval}, wp_dmax_sq * wp_timeconst * wp_timeconst * wp_dampratio * wp_dampratio));"
    )
    lines.append(
        f"            float wp_b = (wp_solref[1] <= 0.0f)"
        f" ? (-wp_solref[1] / wp::max({mj_minval}, wp_dmax))"
        f" : (2.0f / wp::max({mj_minval}, wp_dmax * wp_timeconst));"
    )
    lines.append("            const float wp_imp_x = wp::abs(wp_pos) / wp_width;")
    lines.append("            float wp_imp;")
    lines.append(f"            if (wp_dmin == wp_dmax || wp_width_raw <= {mj_minval}) {{")
    lines.append("                wp_imp = 0.5f * (wp_dmin + wp_dmax);")
    lines.append("            } else if (wp_imp_x <= 0.0f) {")
    lines.append("                wp_imp = wp_dmin;")
    lines.append("            } else if (wp_imp_x >= 1.0f) {")
    lines.append("                wp_imp = wp_dmax;")
    lines.append("            } else if (wp_power == 1.0f) {")
    lines.append("                wp_imp = wp_dmin + wp_imp_x * (wp_dmax - wp_dmin);")
    lines.append("            } else if (wp_imp_x <= wp_mid) {")
    lines.append("                const float wp_imp_y = (1.0f / wp::pow(wp_mid, wp_power - 1.0f)) * wp::pow(wp_imp_x, wp_power);")
    lines.append("                wp_imp = wp::clamp(wp_dmin + wp_imp_y * (wp_dmax - wp_dmin), wp_dmin, wp_dmax);")
    lines.append("            } else {")
    lines.append(
        "                const float wp_imp_y = 1.0f - (1.0f / wp::pow(1.0f - wp_mid, wp_power - 1.0f)) * wp::pow(1.0f - wp_imp_x, wp_power);"
    )
    lines.append("                wp_imp = wp::clamp(wp_dmin + wp_imp_y * (wp_dmax - wp_dmin), wp_dmin, wp_dmax);")
    lines.append("            }")

    if is_discrete:
        lines.append("            const float wp_ts_sq = wp_timestep * wp_timestep;")
        lines.append(f"            const float wp_R0 = wp::max({mj_minval}, (1.0f - wp_imp) * wp_invweight / wp_imp);")
        lines.append(f"            const float wp_Rmin = wp::max({mj_minval}, (1.0f - {mj_maximp}) * wp_invweight / {mj_maximp});")
        if is_elliptic:
            lines.append("            const float wp_f_raw = 1.0f + wp_timestep * wp_b + wp_ts_sq * wp_k * wp_imp;")
            lines.append("            wp_c_D_fri_base = 1.0f / wp::max(wp_R0 / wp_f_raw, wp_Rmin);")
        lines.append(f"            if (({opt_disableflags} & {refsafe}) == 0 && wp_solref[0] > 0.0f && wp_k > 0.0f) {{")
        lines.append("                const float wp_excess = wp_ts_sq * wp_k * wp_imp;")
        lines.append("                if (wp_excess > 1.0f) {")
        lines.append(f"                    const float wp_denom = wp_imp * (1.0f - {mj_maximp});")
        lines.append(
            f"                    const float wp_fmax = ({mj_maximp} * (1.0f - wp_imp)) / ((wp_denom != 0.0f) ? wp_denom : {mj_minval});"
        )
        lines.append("                    wp_k = 1.0f / (wp_ts_sq * wp_imp);")
        lines.append("                    wp_b = wp::min(wp_b / wp::sqrt(wp_excess), wp::max(0.0f, wp_fmax - 2.0f) / wp_timestep);")
        lines.append("                }")
        lines.append("            }")
        lines.append("            wp_c_f = 1.0f + wp_timestep * wp_b + wp_ts_sq * wp_k * wp_imp;")
        lines.append("            wp_c_D = 1.0f / wp::max(wp_R0 / wp_c_f, wp_Rmin);")
        lines.append("            wp_c_k_imp_pos = -wp_k * wp_imp * wp_pos;")
        lines.append("            wp_c_b = wp_b + wp_timestep * wp_k * wp_imp;")
    else:
        lines.append(f"            wp_c_D = wp_imp / wp::max(wp_invweight * (1.0f - wp_imp), wp_imp * {mj_minval});")
        lines.append("            wp_c_k_imp_pos = -wp_k * wp_imp * wp_pos;")
        lines.append("            wp_c_b = wp_b;")

    lines.append("            wp_c_pos = wp_dist;")
    if is_elliptic:
        lines.append("            if (wp_condim > 1) {")
        lines.append(f"                const auto wp_srf = *wp::address({solreffriction_in}, wp_conid);")
        lines.append("                float wp_ref0 = wp_solref[0];")
        lines.append("                float wp_ref1 = wp_solref[1];")
        lines.append("                if (wp_srf[0] != 0.0f || wp_srf[1] != 0.0f) {")
        lines.append("                    wp_ref0 = wp_srf[0];")
        lines.append("                    wp_ref1 = wp_srf[1];")
        lines.append("                }")
        lines.append("                float wp_tc_f = wp_ref0;")
        if not is_discrete:
            lines.append(f"                if (({opt_disableflags} & {refsafe}) == 0) {{")
            lines.append("                    wp_tc_f = wp::max(wp_tc_f, 2.0f * wp_timestep);")
            lines.append("                }")
        lines.append(
            f"                wp_c_b_fri = (wp_ref1 <= 0.0f)"
            f" ? (-wp_ref1 / wp::max({mj_minval}, wp_dmax))"
            f" : (2.0f / wp::max({mj_minval}, wp_dmax * wp_tc_f));"
        )
        lines.append("            }")
    lines.append("            wp_c_margin = wp_margin;")

    if flg_adhesion:
        lines.append(f"            float wp_adh = *wp::address({adhesion_in}, wp_conid);")
        lines.append("            if (wp_adh != 0.0f && wp_c_D > 0.0f) {")
        if not is_elliptic:
            lines.append("                if (wp_condim > 1) {")
            lines.append("                    wp_adh = wp_adh / static_cast<float>(2 * (wp_condim - 1));")
            lines.append("                }")
        lines.append("                wp_c_adh_delta = (1.0f / wp_c_D) * wp_adh;")
        lines.append("            }")

    lines.append("        }")
    lines.append("")

    # Wave32 broadcast from leader lane
    if is_elliptic:
        lines.append("        wp_c_addr0 = __shfl(wp_c_addr0, wp_leader_lane);")
    lines.append("        wp_c_efc_type = __shfl(wp_c_efc_type, wp_leader_lane);")
    lines.append("        wp_c_pos = __shfl(wp_c_pos, wp_leader_lane);")
    lines.append("        wp_c_margin = __shfl(wp_c_margin, wp_leader_lane);")
    lines.append("        wp_c_D = __shfl(wp_c_D, wp_leader_lane);")
    if is_elliptic and is_discrete:
        lines.append("        wp_c_D_fri_base = __shfl(wp_c_D_fri_base, wp_leader_lane);")
    lines.append("        wp_c_k_imp_pos = __shfl(wp_c_k_imp_pos, wp_leader_lane);")
    lines.append("        wp_c_b = __shfl(wp_c_b, wp_leader_lane);")
    if is_discrete:
        lines.append("        wp_c_f = __shfl(wp_c_f, wp_leader_lane);")
    if is_elliptic:
        lines.append("        wp_c_b_fri = __shfl(wp_c_b_fri, wp_leader_lane);")
    if flg_adhesion:
        lines.append("        wp_c_adh_delta = __shfl(wp_c_adh_delta, wp_leader_lane);")
    lines.append("")

    # Per-lane writeback
    lines.append("        if (wp_active) {")
    if is_elliptic:
        lines.append("            const int wp_dimid = wp_efcid - wp_c_addr0;")
        lines.append("            float wp_D_out;")
        lines.append("            float wp_aref_out;")
        lines.append("            float wp_pos_out;")
        lines.append("            if (wp_dimid <= 0) {")
        lines.append("                wp_D_out = wp_c_D;")
        if is_discrete:
            lines.append("                wp_aref_out = (wp_c_k_imp_pos - wp_c_b * wp_Jqvel) / wp_c_f;")
        else:
            lines.append("                wp_aref_out = wp_c_k_imp_pos - wp_c_b * wp_Jqvel;")
        if flg_adhesion:
            lines.append("                if (wp_dimid == 0 && wp_c_adh_delta != 0.0f) {")
            lines.append("                    wp_aref_out += wp_c_adh_delta;")
            lines.append("                }")
        lines.append("                wp_pos_out = wp_c_pos;")
        lines.append("            } else {")
        lines.append("                float wp_scale = wp_impratio_invsqrt * wp_impratio_invsqrt;")
        lines.append("                if (wp_dimid > 1) {")
        lines.append(f"                    const auto wp_fri = *wp::address({friction_in}, wp_conid);")
        lines.append("                    const float wp_fri0 = wp_fri[0];")
        lines.append("                    const float wp_frii = wp_fri[wp_dimid - 1];")
        lines.append("                    wp_scale *= (wp_fri0 * wp_fri0 / (wp_frii * wp_frii));")
        lines.append("                }")
        d_base = "wp_c_D_fri_base" if is_discrete else "wp_c_D"
        lines.append(f"                wp_D_out = {d_base} / wp_scale;")
        if is_discrete:
            lines.append("                const float wp_f_fri = 1.0f + wp_timestep * wp_c_b_fri;")
            lines.append("                wp_aref_out = -wp_c_b_fri * wp_Jqvel / wp_f_fri;")
        else:
            lines.append("                wp_aref_out = -wp_c_b_fri * wp_Jqvel;")
        lines.append("                wp_pos_out = wp_c_margin;")
        lines.append("            }")
        lines.append(f"            *wp::address({efc_D_out}, wp_worldid, wp_efcid) = wp_D_out;")
        lines.append(f"            *wp::address({efc_aref_out}, wp_worldid, wp_efcid) = wp_aref_out;")
        lines.append(f"            *wp::address({efc_vel_out}, wp_worldid, wp_efcid) = wp_Jqvel;")
        lines.append(f"            *wp::address({efc_pos_out}, wp_worldid, wp_efcid) = wp_pos_out;")
        lines.append(f"            *wp::address({efc_margin_out}, wp_worldid, wp_efcid) = wp_c_margin;")
        lines.append(f"            *wp::address({efc_frictionloss_out}, wp_worldid, wp_efcid) = 0.0f;")
        lines.append(f"            *wp::address({efc_type_out}, wp_worldid, wp_efcid) = wp_c_efc_type;")
    else:
        if is_discrete:
            lines.append("            float wp_aref_out = (wp_c_k_imp_pos - wp_c_b * wp_Jqvel) / wp_c_f;")
        else:
            lines.append("            float wp_aref_out = wp_c_k_imp_pos - wp_c_b * wp_Jqvel;")
        if flg_adhesion:
            lines.append("            if (wp_c_adh_delta != 0.0f) {")
            lines.append("                wp_aref_out += wp_c_adh_delta;")
            lines.append("            }")
        lines.append(f"            *wp::address({efc_D_out}, wp_worldid, wp_efcid) = wp_c_D;")
        lines.append(f"            *wp::address({efc_aref_out}, wp_worldid, wp_efcid) = wp_aref_out;")
        lines.append(f"            *wp::address({efc_vel_out}, wp_worldid, wp_efcid) = wp_Jqvel;")
        lines.append(f"            *wp::address({efc_pos_out}, wp_worldid, wp_efcid) = wp_c_pos;")
        lines.append(f"            *wp::address({efc_margin_out}, wp_worldid, wp_efcid) = wp_c_margin;")
        lines.append(f"            *wp::address({efc_frictionloss_out}, wp_worldid, wp_efcid) = 0.0f;")
        lines.append(f"            *wp::address({efc_type_out}, wp_worldid, wp_efcid) = wp_c_efc_type;")
    lines.append("        }")
    lines.append(f"        wp_efcid += {efc_stride_in};")
    lines.append("    }")
    return "\n".join(lines) + "\n"


def project_contact_update_wave(adj, options) -> tuple[str, dict] | None:
    """Emit a gfx1201 wave32 conid-deduplicated sibling body for _efc_contact_update."""
    info = _match_contact_update(adj, options)
    if info is None:
        return None
    body_cpp = _emit_contact_update_body(adj, info)
    meta = {
        "stride_idx": 21,
        "output_indices": [22, 23, 24, 25, 26, 27, 28, 29],
        "input_array_indices": [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "is_elliptic": bool(info["is_elliptic"]),
        "flg_adhesion": bool(info["flg_adhesion"]),
        "is_discrete": bool(info["is_discrete"]),
    }
    return body_cpp, meta
