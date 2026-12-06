# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-place forward_body LICM + CSE peephole for 1D _efc_contact_jac_sparse (pyramidal nmaxdim=4 and elliptic nmaxdim=3) on gfx1201."""

from __future__ import annotations

import ast
import re

import warp.config
from warp._src.types import (
    array,
    float32,
    int32,
    matches_array_class,
    type_is_vector,
    type_length,
    type_scalar_type,
)

_FORBIDDEN_CALLEE_TOKENS = ("array_store(", "atomic_", "__syncthreads", "tile_", "wp::store(")

_START_FOR_RE = re.compile(r"start_for_(\d+):;")
_END_FOR_RE = re.compile(r"end_for_(\d+):;")
_ITER_NEXT_RE = re.compile(r"(var_\d+) = wp::iter_next\((var_\d+)\);")
_RANGE_3_RE = re.compile(r"(var_\d+) = wp::range\((var_\w+), (var_\w+), (var_\w+)\);")
_ADDR_1D_RE = re.compile(r"(var_\d+) = wp::address\((var_\w+), (var_\w+)\);")
_ADDR_2D_RE = re.compile(r"(var_\d+) = wp::address\((var_\w+), (var_\w+), (var_\w+)\);")
_LOAD_RE = re.compile(r"(var_\d+) = wp::load\((var_\d+), (var_\w+), (var_\d+)\);")
_COPY_RE = re.compile(r"(var_\d+) = wp::copy\((var_\d+)\);")
_VEC_INIT_RE = re.compile(r"(var_\d+) = wp::vec_t<(\d+), wp::float32>\(\);")
_MAX_RE = re.compile(r"(var_\d+) = wp::max\((var_\w+), (var_\w+)\);")
_EXTRACT_RE = re.compile(r"(var_\d+) = wp::extract\((var_\w+), (var_\w+)\);")
_ADD_RE = re.compile(r"(var_\d+) = wp::add\((var_\w+), (var_\w+)\);")
_LT_RE = re.compile(r"(var_\d+) = \((var_\w+) < (var_\w+)\);")
_GE_RE = re.compile(r"(var_\d+) = \((var_\w+) >= (var_\w+)\);")
_ATOMIC_ADD_2D_RE = re.compile(r"(var_\d+) = wp::atomic_add\((var_\w+), (var_\w+), (var_\w+), (var_\w+)\);")
_LHS_DEF_RE = re.compile(r"^(var_\d+)\s*=")
_VAR_TOKEN_RE = re.compile(r"\b(var_\d+)\b")


def _is_comment_or_blank(line: str) -> bool:
    s = line.strip()
    return not s or s.startswith("//") or s.startswith("#line")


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

    def visit_Call(self, node: ast.Call):
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "static"
            and len(node.args) == 1
            and not node.keywords
        ):
            val = _resolve_const(self.adj, node.args[0])
            if val is not None:
                return ast.Constant(value=val)
        return self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is bool:
            return ast.Constant(value=not node.operand.value)
        return node


def _is_name(node: ast.AST, name: str | None = None) -> str | None:
    if isinstance(node, ast.Name):
        if name is None or node.id == name:
            return node.id
    return None


def _is_int_const(adj, node: ast.AST, expected: int) -> bool:
    val = _resolve_const(adj, node)
    return type(val) is int and val == expected


def _is_float_const(adj, node: ast.AST, expected: float) -> bool:
    val = _resolve_const(adj, node)
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == expected


def _match_wp_call(node: ast.AST, attr: str, nargs: int) -> list[ast.expr] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and len(node.args) == nargs
        and not node.keywords
    ):
        return node.args
    return None


def _match_sub_2d(node: ast.AST) -> tuple[str, ast.expr, ast.expr] | None:
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Tuple):
        if len(node.slice.elts) == 2:
            return node.value.id, node.slice.elts[0], node.slice.elts[1]
    return None


def _match_sub_1d(node: ast.AST) -> tuple[str, ast.expr] | None:
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and not isinstance(node.slice, ast.Tuple):
        return node.value.id, node.slice
    return None


def _match_sub_3d(node: ast.AST) -> tuple[str, ast.expr, ast.expr, ast.expr] | None:
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Tuple):
        if len(node.slice.elts) == 3:
            return node.value.id, node.slice.elts[0], node.slice.elts[1], node.slice.elts[2]
    return None


def _callee_is_pure(func, seen=None) -> bool:
    if func.native_snippet is not None:
        return False
    if seen is None:
        seen = set()
    if func in seen:
        return True
    seen.add(func)
    adj = getattr(func, "adj", None)
    if adj is None or adj.uses_grad_call or adj.unvalidated_ref_calls:
        return False
    for line in adj.blocks[0].body_forward:
        if _is_comment_or_blank(line):
            continue
        if any(tok in line for tok in _FORBIDDEN_CALLEE_TOKENS):
            return False
    return all(_callee_is_pure(c, seen) for c in adj.called_user_functions)


def _eligible_kernel(adj, options) -> bool:
    arch = str(options.get("output_arch", "")).partition(":")[0]
    enable_bwd = (
        adj.builder.lto_enable_backward(adj)
        if getattr(adj, "builder", None) is not None
        else bool(options.get("enable_backward"))
    )
    if (
        arch != "gfx1201"
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or warp.config.verify_fp
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or adj.deterministic.enabled
        or enable_bwd
        or adj.uses_grad_call
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.kernel_dim != 1
        or getattr(adj, "total_required_shared_forward", 0) != 0
    ):
        return False
    return all(_callee_is_pure(f) for f in adj.called_user_functions)


def _match_elliptic_dimid_branch(adj, stmts: list[ast.stmt], conid_name: str, dimid_name: str, j_name: str, is_rot: bool) -> tuple[str, str] | None:
    """Match `[frame_row = frame_in[conid, dimid (or dimid - 3)], for xyz in range(3): J += frame_row[xyz] * jac_dif[xyz]]`.

    Returns `(frame_param, jac_dif_name)` or None.
    """
    if len(stmts) != 2:
        return None
    s_fr, s_xyz = stmts
    if not (isinstance(s_fr, ast.Assign) and len(s_fr.targets) == 1):
        return None
    fr_name = _is_name(s_fr.targets[0])
    fsub = _match_sub_2d(s_fr.value)
    if not (fr_name and fsub and _is_name(fsub[1], conid_name)):
        return None
    if is_rot:
        if not (
            isinstance(fsub[2], ast.BinOp)
            and isinstance(fsub[2].op, ast.Sub)
            and _is_name(fsub[2].left, dimid_name)
            and _is_int_const(adj, fsub[2].right, 3)
        ):
            return None
    else:
        if not _is_name(fsub[2], dimid_name):
            return None

    if not (
        isinstance(s_xyz, ast.For)
        and not s_xyz.orelse
        and isinstance(s_xyz.iter, ast.Call)
        and _is_name(s_xyz.iter.func, "range")
        and len(s_xyz.iter.args) == 1
        and _is_int_const(adj, s_xyz.iter.args[0], 3)
        and len(s_xyz.body) == 1
    ):
        return None
    xyz_name = _is_name(s_xyz.target)
    if xyz_name is None:
        return None
    xb = s_xyz.body[0]
    if not (
        isinstance(xb, ast.AugAssign)
        and isinstance(xb.op, ast.Add)
        and _is_name(xb.target, j_name)
        and isinstance(xb.value, ast.BinOp)
        and isinstance(xb.value.op, ast.Mult)
    ):
        return None
    lsub = _match_sub_1d(xb.value.left)
    rsub = _match_sub_1d(xb.value.right)
    if not (lsub and rsub and lsub[0] == fr_name and _is_name(lsub[1], xyz_name) and _is_name(rsub[1], xyz_name)):
        return None
    return fsub[0], rsub[0]


def _match_cjac_ast(adj) -> tuple[str, int, dict[str, str]] | None:
    """Structurally verify `adj` is the 1D `_efc_contact_jac_sparse` kernel (pyramidal nmaxdim=4 or elliptic nmaxdim=3).

    Returns `(mode, nmaxdim, roles)` where `mode` is `"pyramidal"` or `"elliptic"`, or None if not matched.
    """
    tree = getattr(adj, "tree", None)
    if tree is None or not getattr(tree, "body", None) or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    fn = _FoldStatic(adj).visit(_clone_ast(tree.body[0]))
    if not isinstance(fn, ast.FunctionDef):
        return None

    stmts = _strip_docstring(fn.body)
    if len(stmts) != 3:
        return None

    # 1. tid = wp.tid()
    s0 = stmts[0]
    if not (isinstance(s0, ast.Assign) and len(s0.targets) == 1 and _match_wp_call(s0.value, "tid", 0) is not None):
        return None
    tid_name = _is_name(s0.targets[0])
    if tid_name is None:
        return None

    # 2. lane = tid % _CONTACT_JAC_LANES
    s1 = stmts[1]
    if not (
        isinstance(s1, ast.Assign)
        and len(s1.targets) == 1
        and isinstance(s1.value, ast.BinOp)
        and isinstance(s1.value.op, ast.Mod)
        and _is_name(s1.value.left, tid_name)
    ):
        return None
    lane_name = _is_name(s1.targets[0])
    lanes_val = _resolve_const(adj, s1.value.right)
    if lane_name is None or type(lanes_val) is not int or lanes_val <= 0:
        return None

    # 3. for conid in range(tid / lanes, wp.min(nacon[0], naconmax), ncontact_per_pass):
    outer_for = stmts[2]
    if not isinstance(outer_for, ast.For) or outer_for.orelse:
        return None
    conid_name = _is_name(outer_for.target)
    if conid_name is None:
        return None
    if not (
        isinstance(outer_for.iter, ast.Call)
        and _is_name(outer_for.iter.func, "range")
        and len(outer_for.iter.args) == 3
    ):
        return None

    # Scan outer_for body for required structural components.
    outer_body = outer_for.body
    if len(outer_body) < 10:
        return None

    # Last two statements of outer_for must be: `for nnz in range(lane, rownnz, lanes):` and `for dimid in range(4):`
    nnz_for = outer_body[-2]
    post_for = outer_body[-1]
    if not (isinstance(nnz_for, ast.For) and not nnz_for.orelse and isinstance(post_for, ast.For) and not post_for.orelse):
        return None

    nnz_name = _is_name(nnz_for.target)
    if nnz_name is None or not (
        isinstance(nnz_for.iter, ast.Call)
        and _is_name(nnz_for.iter.func, "range")
        and len(nnz_for.iter.args) == 3
        and _is_name(nnz_for.iter.args[0], lane_name)
        and _is_int_const(adj, nnz_for.iter.args[2], lanes_val)
    ):
        return None
    rownnz_name = _is_name(nnz_for.iter.args[1])
    if rownnz_name is None:
        return None

    # Verify `if lane >= rownnz: continue`, `efcid0`, `worldid`, `condim`, `frame_0`, `Jqvel`.
    contact_efc_addr_param = None
    worldid_param = None
    rownnz_param = None
    condim_param = None
    frame_param = None

    efcid0_name = None
    worldid_name = None
    condim_name = None
    frame0_name = None
    jqvel_name = None
    has_efcid0_guard = False
    has_lane_guard = False

    for st in outer_body[:-2]:
        if isinstance(st, ast.Assign) and len(st.targets) == 1:
            tname = _is_name(st.targets[0])
            if tname is None:
                continue
            m2 = _match_sub_2d(st.value)
            m1 = _match_sub_1d(st.value)
            if m2 and efcid0_name is None and _is_name(m2[1], conid_name) and _is_int_const(adj, m2[2], 0):
                contact_efc_addr_param = m2[0]
                efcid0_name = tname
            elif m2 and tname == rownnz_name and worldid_name and _is_name(m2[1], worldid_name) and _is_name(m2[2], efcid0_name):
                rownnz_param = m2[0]
            elif m1 and _is_name(m1[1], conid_name):
                if worldid_name is None and efcid0_name is not None:
                    worldid_param = m1[0]
                    worldid_name = tname
                elif condim_name is None and has_lane_guard:
                    condim_param = m1[0]
                    condim_name = tname
            elif isinstance(st.value, ast.Call) and not st.value.args and not st.value.keywords:
                jqvel_name = tname
        elif isinstance(st, ast.If) and not st.orelse and len(st.body) == 1:
            if isinstance(st.body[0], ast.Continue) and isinstance(st.test, ast.Compare) and len(st.test.ops) == 1:
                op = st.test.ops[0]
                cmp = st.test.comparators[0]
                if efcid0_name and _is_name(st.test.left, efcid0_name) and isinstance(op, ast.Lt) and _is_int_const(adj, cmp, 0):
                    has_efcid0_guard = True
                elif _is_name(st.test.left, lane_name) and isinstance(op, ast.GtE) and _is_name(cmp, rownnz_name):
                    has_lane_guard = True
            elif isinstance(st.test, ast.Constant) and st.test.value is True:
                # `if not wp.static(IS_ELLIPTIC): frame_0 = frame_in[conid, 0]`
                inner = st.body[0]
                if isinstance(inner, ast.Assign) and len(inner.targets) == 1:
                    m2 = _match_sub_2d(inner.value)
                    if m2 and _is_name(m2[1], conid_name) and _is_int_const(adj, m2[2], 0):
                        frame0_name = _is_name(inner.targets[0])
                        frame_param = m2[0]

    if not (
        contact_efc_addr_param
        and worldid_param
        and rownnz_param
        and condim_param
        and efcid0_name
        and worldid_name
        and condim_name
        and jqvel_name
        and has_efcid0_guard
        and has_lane_guard
    ):
        return None

    # Verify `for nnz` body: ends with `for dimid in range(4):` and `if nnz + lanes < rownnz: da1, da2 = ...`
    nnz_body = nnz_for.body
    if len(nnz_body) < 4:
        return None
    dimid_for = nnz_body[-2]
    adv_if = nnz_body[-1]
    if not (isinstance(dimid_for, ast.For) and not dimid_for.orelse and isinstance(adv_if, ast.If) and not adv_if.orelse):
        return None

    # Find `dofid = wp.max(da1, da2)` and `qvel = qvel_in[worldid, dofid]`
    dofid_name = None
    qvel_name = None
    qvel_param = None
    for st in nnz_body[:-2]:
        if isinstance(st, ast.Assign) and len(st.targets) == 1:
            tname = _is_name(st.targets[0])
            if tname is None:
                continue
            if dofid_name is None and _match_wp_call(st.value, "max", 2) is not None:
                dofid_name = tname
            else:
                m2 = _match_sub_2d(st.value)
                if m2 and dofid_name and _is_name(m2[1], worldid_name) and _is_name(m2[2], dofid_name):
                    qvel_param = m2[0]
                    qvel_name = tname
    if not (dofid_name and qvel_name and qvel_param):
        return None

    # Verify `adv_if`: `if nnz + lanes < rownnz:`
    if not (
        isinstance(adv_if.test, ast.Compare)
        and len(adv_if.test.ops) == 1
        and isinstance(adv_if.test.ops[0], ast.Lt)
        and isinstance(adv_if.test.left, ast.BinOp)
        and isinstance(adv_if.test.left.op, ast.Add)
        and _is_name(adv_if.test.left.left, nnz_name)
        and _is_int_const(adj, adv_if.test.left.right, lanes_val)
        and _is_name(adv_if.test.comparators[0], rownnz_name)
    ):
        return None

    # Verify `for dimid in range(nmaxdim):` (4 for pyramidal, 3 for elliptic)
    dimid_name = _is_name(dimid_for.target)
    if dimid_name is None or not (
        isinstance(dimid_for.iter, ast.Call)
        and _is_name(dimid_for.iter.func, "range")
        and len(dimid_for.iter.args) == 1
    ):
        return None
    nmaxdim = _resolve_const(adj, dimid_for.iter.args[0])
    if type(nmaxdim) is not int or nmaxdim not in (3, 4):
        return None

    dbody = dimid_for.body
    if len(dbody) != 7:
        return None

    # dbody[0]: efcid = contact_efc_address_in[conid, dimid]
    if not (isinstance(dbody[0], ast.Assign) and len(dbody[0].targets) == 1):
        return None
    efcid_name = _is_name(dbody[0].targets[0])
    m2 = _match_sub_2d(dbody[0].value)
    if not (efcid_name and m2 and m2[0] == contact_efc_addr_param and _is_name(m2[1], conid_name) and _is_name(m2[2], dimid_name)):
        return None

    # dbody[1]: if efcid < 0: continue
    if not (
        isinstance(dbody[1], ast.If)
        and not dbody[1].orelse
        and len(dbody[1].body) == 1
        and isinstance(dbody[1].body[0], ast.Continue)
        and isinstance(dbody[1].test, ast.Compare)
        and len(dbody[1].test.ops) == 1
        and isinstance(dbody[1].test.ops[0], ast.Lt)
        and _is_name(dbody[1].test.left, efcid_name)
        and _is_int_const(adj, dbody[1].test.comparators[0], 0)
    ):
        return None

    # dbody[2]: `if wp.static(IS_ELLIPTIC): ... else: ...`
    cone_if = dbody[2]
    if not (isinstance(cone_if, ast.If) and isinstance(cone_if.test, ast.Constant) and type(cone_if.test.value) is bool):
        return None

    friction_param = None
    if cone_if.test.value is True:
        # Elliptic branch: nmaxdim == 3 (nmaxdim == 6 increases VGPR/SGPR pressure on gfx1201)
        if nmaxdim != 3:
            return None
        mode = "elliptic"
        ebody = cone_if.body
        if len(ebody) != 2:
            return None
        if not (isinstance(ebody[0], ast.Assign) and len(ebody[0].targets) == 1):
            return None
        j_name = _is_name(ebody[0].targets[0])
        if not (
            j_name
            and isinstance(ebody[0].value, ast.Call)
            and _is_name(ebody[0].value.func, "float")
            and len(ebody[0].value.args) == 1
            and _is_float_const(adj, ebody[0].value.args[0], 0.0)
        ):
            return None
        dim3_if = ebody[1]
        if not (
            isinstance(dim3_if, ast.If)
            and isinstance(dim3_if.test, ast.Compare)
            and len(dim3_if.test.ops) == 1
            and isinstance(dim3_if.test.ops[0], ast.Lt)
            and _is_name(dim3_if.test.left, dimid_name)
            and _is_int_const(adj, dim3_if.test.comparators[0], 3)
        ):
            return None
        m_lin = _match_elliptic_dimid_branch(adj, dim3_if.body, conid_name, dimid_name, j_name, is_rot=False)
        m_rot = _match_elliptic_dimid_branch(adj, dim3_if.orelse, conid_name, dimid_name, j_name, is_rot=True)
        if not (m_lin and m_rot and m_lin[0] == m_rot[0]):
            return None
        frame_param = m_lin[0]
    else:
        # Pyramidal branch: nmaxdim == 4
        if nmaxdim != 4 or not (frame_param and frame0_name):
            return None
        mode = "pyramidal"
        pbody = cone_if.orelse
        if len(pbody) != 5:
            return None

        # pbody[0]: J = float(0.0), pbody[1]: Ji = float(0.0)
        if not (isinstance(pbody[0], ast.Assign) and len(pbody[0].targets) == 1 and isinstance(pbody[1], ast.Assign) and len(pbody[1].targets) == 1):
            return None
        j_name = _is_name(pbody[0].targets[0])
        ji_name = _is_name(pbody[1].targets[0])
        if not (
            j_name
            and ji_name
            and isinstance(pbody[0].value, ast.Call)
            and _is_name(pbody[0].value.func, "float")
            and len(pbody[0].value.args) == 1
            and _is_float_const(adj, pbody[0].value.args[0], 0.0)
            and isinstance(pbody[1].value, ast.Call)
            and _is_name(pbody[1].value.func, "float")
            and len(pbody[1].value.args) == 1
            and _is_float_const(adj, pbody[1].value.args[0], 0.0)
        ):
            return None

        # pbody[2]: dimid2 = dimid / 2 + 1
        if not (isinstance(pbody[2], ast.Assign) and len(pbody[2].targets) == 1):
            return None
        dimid2_name = _is_name(pbody[2].targets[0])
        if not (
            dimid2_name
            and isinstance(pbody[2].value, ast.BinOp)
            and isinstance(pbody[2].value.op, ast.Add)
            and _is_int_const(adj, pbody[2].value.right, 1)
            and isinstance(pbody[2].value.left, ast.BinOp)
            and isinstance(pbody[2].value.left.op, ast.Div)
            and _is_name(pbody[2].value.left.left, dimid_name)
            and _is_int_const(adj, pbody[2].value.left.right, 2)
        ):
            return None

        # pbody[3]: for xyz in range(3):
        xyz_for = pbody[3]
        if not (
            isinstance(xyz_for, ast.For)
            and not xyz_for.orelse
            and isinstance(xyz_for.iter, ast.Call)
            and _is_name(xyz_for.iter.func, "range")
            and len(xyz_for.iter.args) == 1
            and _is_int_const(adj, xyz_for.iter.args[0], 3)
            and len(xyz_for.body) == 2
        ):
            return None
        xyz_name = _is_name(xyz_for.target)
        if xyz_name is None:
            return None

        # xyz_for.body[0]: J += frame_0[xyz] * jacp_dif[xyz]
        xb0 = xyz_for.body[0]
        if not (
            isinstance(xb0, ast.AugAssign)
            and isinstance(xb0.op, ast.Add)
            and _is_name(xb0.target, j_name)
            and isinstance(xb0.value, ast.BinOp)
            and isinstance(xb0.value.op, ast.Mult)
        ):
            return None
        lsub = _match_sub_1d(xb0.value.left)
        rsub = _match_sub_1d(xb0.value.right)
        if not (lsub and rsub and lsub[0] == frame0_name and _is_name(lsub[1], xyz_name) and _is_name(rsub[1], xyz_name)):
            return None
        jacp_dif_name = rsub[0]

        # xyz_for.body[1]: if condim > 1: if dimid2 < 3: Ji += frame_in[conid, dimid2][xyz] * jacp_dif[xyz] else: ...
        xb1 = xyz_for.body[1]
        if not (
            isinstance(xb1, ast.If)
            and not xb1.orelse
            and len(xb1.body) == 1
            and isinstance(xb1.test, ast.Compare)
            and len(xb1.test.ops) == 1
            and isinstance(xb1.test.ops[0], ast.Gt)
            and _is_name(xb1.test.left, condim_name)
            and _is_int_const(adj, xb1.test.comparators[0], 1)
        ):
            return None
        d2_if = xb1.body[0]
        if not (
            isinstance(d2_if, ast.If)
            and len(d2_if.body) == 1
            and isinstance(d2_if.test, ast.Compare)
            and len(d2_if.test.ops) == 1
            and isinstance(d2_if.test.ops[0], ast.Lt)
            and _is_name(d2_if.test.left, dimid2_name)
            and _is_int_const(adj, d2_if.test.comparators[0], 3)
        ):
            return None
        ji_aug = d2_if.body[0]
        if not (
            isinstance(ji_aug, ast.AugAssign)
            and isinstance(ji_aug.op, ast.Add)
            and _is_name(ji_aug.target, ji_name)
            and isinstance(ji_aug.value, ast.BinOp)
            and isinstance(ji_aug.value.op, ast.Mult)
            and isinstance(ji_aug.value.left, ast.Subscript)
            and _is_name(ji_aug.value.left.slice, xyz_name)
        ):
            return None
        fsub = _match_sub_2d(ji_aug.value.left.value)
        rsub2 = _match_sub_1d(ji_aug.value.right)
        if not (
            fsub
            and rsub2
            and fsub[0] == frame_param
            and _is_name(fsub[1], conid_name)
            and _is_name(fsub[2], dimid2_name)
            and rsub2[0] == jacp_dif_name
            and _is_name(rsub2[1], xyz_name)
        ):
            return None

        # pbody[4]: if condim > 1: frii = friction_in[conid, dimid2 - 1]; if dimid % 2 == 0: J += Ji * frii else: J -= Ji * frii
        fri_if = pbody[4]
        if not (
            isinstance(fri_if, ast.If)
            and not fri_if.orelse
            and len(fri_if.body) == 2
            and isinstance(fri_if.test, ast.Compare)
            and len(fri_if.test.ops) == 1
            and isinstance(fri_if.test.ops[0], ast.Gt)
            and _is_name(fri_if.test.left, condim_name)
            and _is_int_const(adj, fri_if.test.comparators[0], 1)
        ):
            return None
        f_ass = fri_if.body[0]
        if not (isinstance(f_ass, ast.Assign) and len(f_ass.targets) == 1):
            return None
        frii_name = _is_name(f_ass.targets[0])
        frisub = _match_sub_2d(f_ass.value)
        if not (
            frii_name
            and frisub
            and _is_name(frisub[1], conid_name)
            and isinstance(frisub[2], ast.BinOp)
            and isinstance(frisub[2].op, ast.Sub)
            and _is_name(frisub[2].left, dimid2_name)
            and _is_int_const(adj, frisub[2].right, 1)
        ):
            return None
        friction_param = frisub[0]

        sign_if = fri_if.body[1]
        if not (
            isinstance(sign_if, ast.If)
            and len(sign_if.body) == 1
            and len(sign_if.orelse) == 1
            and isinstance(sign_if.test, ast.Compare)
            and len(sign_if.test.ops) == 1
            and isinstance(sign_if.test.ops[0], ast.Eq)
            and isinstance(sign_if.test.left, ast.BinOp)
            and isinstance(sign_if.test.left.op, ast.Mod)
            and _is_name(sign_if.test.left.left, dimid_name)
            and _is_int_const(adj, sign_if.test.left.right, 2)
            and _is_int_const(adj, sign_if.test.comparators[0], 0)
        ):
            return None
        s_pos, s_neg = sign_if.body[0], sign_if.orelse[0]
        if not (
            isinstance(s_pos, ast.AugAssign)
            and isinstance(s_pos.op, ast.Add)
            and _is_name(s_pos.target, j_name)
            and isinstance(s_pos.value, ast.BinOp)
            and isinstance(s_pos.value.op, ast.Mult)
            and _is_name(s_pos.value.left, ji_name)
            and _is_name(s_pos.value.right, frii_name)
            and isinstance(s_neg, ast.AugAssign)
            and isinstance(s_neg.op, ast.Sub)
            and _is_name(s_neg.target, j_name)
            and isinstance(s_neg.value, ast.BinOp)
            and isinstance(s_neg.value.op, ast.Mult)
            and _is_name(s_neg.value.left, ji_name)
            and _is_name(s_neg.value.right, frii_name)
        ):
            return None

    # dbody[3]: sparseid = efc_J_rowadr_in[worldid, efcid] + nnz
    if not (isinstance(dbody[3], ast.Assign) and len(dbody[3].targets) == 1):
        return None
    sparseid_name = _is_name(dbody[3].targets[0])
    if not (
        sparseid_name
        and isinstance(dbody[3].value, ast.BinOp)
        and isinstance(dbody[3].value.op, ast.Add)
        and _is_name(dbody[3].value.right, nnz_name)
    ):
        return None
    radsub = _match_sub_2d(dbody[3].value.left)
    if not (radsub and _is_name(radsub[1], worldid_name) and _is_name(radsub[2], efcid_name)):
        return None
    rowadr_param = radsub[0]

    # dbody[4]: efc_J_colind_out[worldid, 0, sparseid] = dofid
    if not (isinstance(dbody[4], ast.Assign) and len(dbody[4].targets) == 1 and _is_name(dbody[4].value, dofid_name)):
        return None
    csub = _match_sub_3d(dbody[4].targets[0])
    if not (csub and _is_name(csub[1], worldid_name) and _is_int_const(adj, csub[2], 0) and _is_name(csub[3], sparseid_name)):
        return None
    colind_out_param = csub[0]

    # dbody[5]: efc_J_out[worldid, 0, sparseid] = J
    if not (isinstance(dbody[5], ast.Assign) and len(dbody[5].targets) == 1 and _is_name(dbody[5].value, j_name)):
        return None
    jsub = _match_sub_3d(dbody[5].targets[0])
    if not (jsub and _is_name(jsub[1], worldid_name) and _is_int_const(adj, jsub[2], 0) and _is_name(jsub[3], sparseid_name)):
        return None
    j_out_param = jsub[0]

    # dbody[6]: Jqvel[dimid] += J * qvel
    if not (
        isinstance(dbody[6], ast.AugAssign)
        and isinstance(dbody[6].op, ast.Add)
        and isinstance(dbody[6].value, ast.BinOp)
        and isinstance(dbody[6].value.op, ast.Mult)
        and _is_name(dbody[6].value.left, j_name)
        and _is_name(dbody[6].value.right, qvel_name)
    ):
        return None
    jqsub = _match_sub_1d(dbody[6].target)
    if not (jqsub and jqsub[0] == jqvel_name and _is_name(jqsub[1], dimid_name)):
        return None

    # Verify post_for: `for dimid in range(nmaxdim): efcid = contact_efc_address_in[conid, dimid]; if efcid >= 0: wp.atomic_add(efc_Jqvel_out, worldid, efcid, Jqvel[dimid])`
    pdim_name = _is_name(post_for.target)
    if pdim_name is None or not (
        isinstance(post_for.iter, ast.Call)
        and _is_name(post_for.iter.func, "range")
        and len(post_for.iter.args) == 1
        and _is_int_const(adj, post_for.iter.args[0], nmaxdim)
        and len(post_for.body) == 2
    ):
        return None
    pf0, pf1 = post_for.body
    if not (isinstance(pf0, ast.Assign) and len(pf0.targets) == 1):
        return None
    pefc_name = _is_name(pf0.targets[0])
    pm2 = _match_sub_2d(pf0.value)
    if not (pefc_name and pm2 and pm2[0] == contact_efc_addr_param and _is_name(pm2[1], conid_name) and _is_name(pm2[2], pdim_name)):
        return None
    if not (
        isinstance(pf1, ast.If)
        and not pf1.orelse
        and len(pf1.body) == 1
        and isinstance(pf1.test, ast.Compare)
        and len(pf1.test.ops) == 1
        and isinstance(pf1.test.ops[0], ast.GtE)
        and _is_name(pf1.test.left, pefc_name)
        and _is_int_const(adj, pf1.test.comparators[0], 0)
        and isinstance(pf1.body[0], ast.Expr)
    ):
        return None
    at_args = _match_wp_call(pf1.body[0].value, "atomic_add", 4)
    if at_args is None:
        return None
    jqvel_out_param = _is_name(at_args[0])
    at_jq = _match_sub_1d(at_args[3])
    if not (
        jqvel_out_param
        and _is_name(at_args[1], worldid_name)
        and _is_name(at_args[2], pefc_name)
        and at_jq
        and at_jq[0] == jqvel_name
        and _is_name(at_jq[1], pdim_name)
    ):
        return None

    roles = {
        "contact_efc_address": contact_efc_addr_param,
        "efc_J_rownnz": rownnz_param,
        "efc_J_rowadr": rowadr_param,
        "condim": condim_param,
        "frame": frame_param,
        "worldid": worldid_param,
        "qvel": qvel_param,
        "efc_J_colind_out": colind_out_param,
        "efc_J_out": j_out_param,
        "efc_Jqvel_out": jqvel_out_param,
    }
    if friction_param is not None:
        roles["friction"] = friction_param
    return mode, nmaxdim, roles


def _verify_arg_types(adj, roles: dict[str, str], mode: str) -> dict[str, str] | None:
    """Verify argument Warp types and return role -> emitted C++ param name (`var_*`)."""
    args_by_label = {a.label: a for a in adj.args}
    specs = {
        "contact_efc_address": (2, lambda d: d is int32),
        "efc_J_rownnz": (2, lambda d: d is int32),
        "efc_J_rowadr": (2, lambda d: d is int32),
        "condim": (1, lambda d: d is int32),
        "frame": (2, lambda d: type_is_vector(d) and type_length(d) == 3 and type_scalar_type(d) is float32),
        "worldid": (1, lambda d: d is int32),
        "qvel": (2, lambda d: d is float32),
        "efc_J_colind_out": (3, lambda d: d is int32),
        "efc_J_out": (3, lambda d: d is float32),
        "efc_Jqvel_out": (2, lambda d: d is float32),
    }
    if mode == "pyramidal":
        specs["friction"] = (2, lambda d: d is float32)
    emitted: dict[str, str] = {}
    for role, (ndim, dtype_ok) in specs.items():
        arg = args_by_label.get(roles.get(role, ""))
        if arg is None or not matches_array_class(arg.type, array) or arg.type.ndim != ndim or not dtype_ok(arg.type.dtype):
            return None
        emitted[role] = arg.emit()
    return emitted


def _is_array_written_in_body(body: list[str], arr_names: set[str]) -> bool:
    for line in body:
        s = line.strip()
        if _is_comment_or_blank(s):
            continue
        if "wp::store(" in s:
            return True
        for name in arr_names:
            if (
                f"wp::array_store({name}," in s
                or f"wp::view({name}" in s
                or (f"atomic_" in s and f"({name}," in s)
            ):
                return True
    return False


def _find_load_copy_1d(body: list[str], start: int, end: int, arr_name: str, idx_var: str) -> tuple[str, int] | None:
    """Find `addr = wp::address(arr, idx); tmp = wp::load(addr, arr, _); dst = wp::copy(tmp);`."""
    for i in range(start, end):
        m_addr = _ADDR_1D_RE.fullmatch(body[i].strip())
        if not m_addr or m_addr[2] != arr_name or m_addr[3] != idx_var:
            continue
        addr_var = m_addr[1]
        # Next two non-comment lines must be load and copy.
        j = i + 1
        while j < end and _is_comment_or_blank(body[j]):
            j += 1
        if j >= end:
            continue
        m_load = _LOAD_RE.fullmatch(body[j].strip())
        if not m_load or m_load[2] != addr_var or m_load[3] != arr_name:
            continue
        k = j + 1
        while k < end and _is_comment_or_blank(body[k]):
            k += 1
        if k >= end:
            continue
        m_copy = _COPY_RE.fullmatch(body[k].strip())
        if m_copy and m_copy[2] == m_load[1]:
            return m_copy[1], k
    return None


def _find_load_copy_2d(
    body: list[str], start: int, end: int, arr_name: str, idx0_var: str, idx1_var: str | None = None
) -> tuple[str, int] | None:
    """Find `addr = wp::address(arr, idx0, idx1); tmp = wp::load(addr, arr, _); dst = wp::copy(tmp);`."""
    for i in range(start, end):
        m_addr = _ADDR_2D_RE.fullmatch(body[i].strip())
        if not m_addr or m_addr[2] != arr_name or m_addr[3] != idx0_var:
            continue
        if idx1_var is not None and m_addr[4] != idx1_var:
            continue
        addr_var = m_addr[1]
        j = i + 1
        while j < end and _is_comment_or_blank(body[j]):
            j += 1
        if j >= end:
            continue
        m_load = _LOAD_RE.fullmatch(body[j].strip())
        if not m_load or m_load[2] != addr_var or m_load[3] != arr_name:
            continue
        k = j + 1
        while k < end and _is_comment_or_blank(body[k]):
            k += 1
        if k >= end:
            continue
        m_copy = _COPY_RE.fullmatch(body[k].strip())
        if m_copy and m_copy[2] == m_load[1]:
            return m_copy[1], k
    return None


def _region_defs_are_dead_outside(body: list[str], region_start: int, region_end: int) -> bool:
    """Return True iff no `var_N` defined inside `[region_start, region_end)` is referenced outside it."""
    defined: set[str] = set()
    for i in range(region_start, region_end):
        s = body[i].strip()
        if _is_comment_or_blank(s):
            continue
        m = _LHS_DEF_RE.match(s)
        if m:
            defined.add(m[1])
    if not defined:
        return True
    for i, line in enumerate(body):
        if region_start <= i < region_end or _is_comment_or_blank(line):
            continue
        for tok in _VAR_TOKEN_RE.findall(line):
            if tok in defined:
                return False
    return True


def apply_cjac_licm(adj, body: list[str], options: dict) -> list[str]:
    """In-place LICM + CSE on 1D `_efc_contact_jac_sparse` (pyramidal nmaxdim=4, elliptic nmaxdim=3,6) forward_body."""
    if not _eligible_kernel(adj, options):
        return body

    matched = _match_cjac_ast(adj)
    if matched is None:
        return body
    mode, nmaxdim, roles = matched

    p = _verify_arg_types(adj, roles, mode)
    if p is None:
        return body

    hoist_ro_arrays = {p["contact_efc_address"], p["efc_J_rowadr"], p["frame"]}
    if mode == "pyramidal":
        hoist_ro_arrays.add(p["friction"])
    if _is_array_written_in_body(body, hoist_ro_arrays):
        return body

    # Locate outer `start_for_0:;` / `end_for_0:;` and the unique inner `start_for_<k>:;` / `end_for_<k>:;`.
    outer_start = None
    outer_end = None
    inner_starts: list[tuple[int, str]] = []
    inner_ends: list[tuple[int, str]] = []
    for i, line in enumerate(body):
        s = line.strip()
        ms = _START_FOR_RE.fullmatch(s)
        me = _END_FOR_RE.fullmatch(s)
        if ms:
            if outer_start is None:
                outer_start = i
                outer_id = ms[1]
            else:
                inner_starts.append((i, ms[1]))
        elif me:
            if outer_start is not None and outer_end is None and me[1] == outer_id:
                outer_end = i
            else:
                inner_ends.append((i, me[1]))

    if outer_start is None or outer_end is None or len(inner_starts) != 1 or len(inner_ends) != 1:
        return body
    inner_start, inner_id = inner_starts[0]
    inner_end, inner_end_id = inner_ends[0]
    if inner_id != inner_end_id or not (outer_start < inner_start < inner_end < outer_end):
        return body

    # Extract `var_conid` from first `iter_next` after `outer_start`.
    var_conid = None
    for i in range(outer_start + 1, inner_start):
        m = _ITER_NEXT_RE.fullmatch(body[i].strip())
        if m:
            var_conid = m[1]
            break
    if var_conid is None:
        return body

    # Extract `var_lane`, `var_rownnz`, `var_step` from `wp::range(lane, rownnz, step)` right before `inner_start`.
    var_lane = var_rownnz = var_step = None
    inner_range_var = None
    for i in range(inner_start - 1, outer_start, -1):
        s = body[i].strip()
        if _is_comment_or_blank(s):
            continue
        m = _RANGE_3_RE.fullmatch(s)
        if m:
            inner_range_var, var_lane, var_rownnz, var_step = m[1], m[2], m[3], m[4]
        break
    if not (inner_range_var and var_lane and var_rownnz and var_step):
        return body

    # Cross-check `lane >= rownnz` guard exists before `inner_start`.
    if not any(
        (m := _GE_RE.fullmatch(body[i].strip())) and m[2] == var_lane and m[3] == var_rownnz
        for i in range(outer_start + 1, inner_start)
    ):
        return body

    # Extract `var_efcid0`, `var_worldid`, `var_condim`, `var_frame_0` (pyramidal), `var_Jqvel` between `outer_start` and `inner_start`.
    efc0_res = _find_load_copy_2d(body, outer_start + 1, inner_start, p["contact_efc_address"], var_conid)
    wid_res = _find_load_copy_1d(body, outer_start + 1, inner_start, p["worldid"], var_conid)
    condim_res = _find_load_copy_1d(body, outer_start + 1, inner_start, p["condim"], var_conid)
    if not (efc0_res and wid_res and condim_res):
        return body
    var_efcid0 = efc0_res[0]
    var_worldid = wid_res[0]
    var_condim = condim_res[0]

    var_frame_0 = None
    if mode == "pyramidal":
        f0_res = _find_load_copy_2d(body, outer_start + 1, inner_start, p["frame"], var_conid)
        if f0_res is None:
            return body
        var_frame_0 = f0_res[0]

    var_Jqvel = None
    for i in range(inner_start - 1, outer_start, -1):
        m = _VEC_INIT_RE.fullmatch(body[i].strip())
        if m and int(m[2]) == nmaxdim:
            var_Jqvel = m[1]
            break
    if var_Jqvel is None:
        return body

    # Inside `inner_start..inner_end`, extract `var_nnz`, `var_dofid`, `var_qvel`, `dimid_start_idx`, `var_jacp_dif`, `advance_start_idx`.
    var_nnz = None
    nnz_line = None
    for i in range(inner_start + 1, inner_end):
        m = _ITER_NEXT_RE.fullmatch(body[i].strip())
        if m and m[2] == inner_range_var:
            var_nnz = m[1]
            nnz_line = i
            break
    if var_nnz is None or nnz_line is None:
        return body

    var_dofid = None
    dofid_line = None
    for i in range(nnz_line + 1, inner_end):
        m = _MAX_RE.fullmatch(body[i].strip())
        if m:
            var_dofid = m[1]
            dofid_line = i
            break
    if var_dofid is None or dofid_line is None:
        return body

    qvel_res = _find_load_copy_2d(body, dofid_line + 1, inner_end, p["qvel"], var_worldid, var_dofid)
    if qvel_res is None:
        return body
    var_qvel, qvel_copy_line = qvel_res
    dimid_start_idx = qvel_copy_line + 1

    # Confirm the first non-comment line at `dimid_start_idx` is `wp::address(contact_efc_address, conid, ...)`.
    first_dimid_code = dimid_start_idx
    while first_dimid_code < inner_end and _is_comment_or_blank(body[first_dimid_code]):
        first_dimid_code += 1
    m_first = _ADDR_2D_RE.fullmatch(body[first_dimid_code].strip()) if first_dimid_code < inner_end else None
    if not m_first or m_first[2] != p["contact_efc_address"] or m_first[3] != var_conid:
        return body

    # Extract `var_jacp_dif` (and `var_jacr_dif` for elliptic) from the `wp::extract` pairs inside dimid loop.
    var_jacp_dif = None
    var_jacr_dif = None
    if mode == "pyramidal":
        for i in range(first_dimid_code, inner_end - 1):
            m1 = _EXTRACT_RE.fullmatch(body[i].strip())
            if m1 and m1[2] == var_frame_0:
                j = i + 1
                while j < inner_end and _is_comment_or_blank(body[j]):
                    j += 1
                if j < inner_end:
                    m2 = _EXTRACT_RE.fullmatch(body[j].strip())
                    if m2 and m2[3] == m1[3]:
                        var_jacp_dif = m2[2]
                        break
        if var_jacp_dif is None:
            return body
    else:
        fr_lin = _find_load_copy_2d(body, first_dimid_code, inner_end, p["frame"], var_conid)
        if fr_lin is None:
            return body
        fr_lin_var, fr_lin_line = fr_lin
        for i in range(fr_lin_line + 1, inner_end - 1):
            m1 = _EXTRACT_RE.fullmatch(body[i].strip())
            if m1 and m1[2] == fr_lin_var:
                j = i + 1
                while j < inner_end and _is_comment_or_blank(body[j]):
                    j += 1
                if j < inner_end:
                    m2 = _EXTRACT_RE.fullmatch(body[j].strip())
                    if m2 and m2[3] == m1[3]:
                        var_jacp_dif = m2[2]
                        break
        fr_rot = _find_load_copy_2d(body, fr_lin_line + 1, inner_end, p["frame"], var_conid)
        if fr_rot is None:
            return body
        fr_rot_var, fr_rot_line = fr_rot
        for i in range(fr_rot_line + 1, inner_end - 1):
            m1 = _EXTRACT_RE.fullmatch(body[i].strip())
            if m1 and m1[2] == fr_rot_var:
                j = i + 1
                while j < inner_end and _is_comment_or_blank(body[j]):
                    j += 1
                if j < inner_end:
                    m2 = _EXTRACT_RE.fullmatch(body[j].strip())
                    if m2 and m2[3] == m1[3]:
                        var_jacr_dif = m2[2]
                        break
        if var_jacp_dif is None or var_jacr_dif is None:
            return body

    # Locate `advance_start_idx`: `var_X = wp::add(var_nnz, var_step_const); var_Y = (var_X < var_rownnz);` near `inner_end`.
    const_int_vals = {v.emit(): v.constant for v in adj.variables if type(v.constant) is int}
    step_val = const_int_vals.get(var_step)
    advance_start_idx = None
    for i in range(inner_end - 1, first_dimid_code, -1):
        m_add = _ADD_RE.fullmatch(body[i].strip())
        if m_add and m_add[2] == var_nnz and (
            m_add[3] == var_step or (step_val is not None and const_int_vals.get(m_add[3]) == step_val)
        ):
            j = i + 1
            while j < inner_end and _is_comment_or_blank(body[j]):
                j += 1
            if j < inner_end:
                m_lt = _LT_RE.fullmatch(body[j].strip())
                if m_lt and m_lt[2] == m_add[1] and m_lt[3] == var_rownnz:
                    advance_start_idx = i
                    break
    if advance_start_idx is None or advance_start_idx <= first_dimid_code:
        return body

    # Locate `final_goto_idx` (`goto start_for_0;`) between `inner_end` and `outer_end`.
    final_goto_idx = None
    for i in range(outer_end - 1, inner_end, -1):
        s = body[i].strip()
        if _is_comment_or_blank(s):
            continue
        if s == f"goto start_for_{outer_id};":
            final_goto_idx = i
        break
    if final_goto_idx is None:
        return body

    # Verify post-loop block `[inner_end + 1, final_goto_idx)` has exactly `nmaxdim` `wp::atomic_add(efc_Jqvel_out, worldid, ...)`.
    post_atomics = [
        i
        for i in range(inner_end + 1, final_goto_idx)
        if (m := _ATOMIC_ADD_2D_RE.fullmatch(body[i].strip()))
        and m[2] == p["efc_Jqvel_out"]
        and m[3] == var_worldid
    ]
    if len(post_atomics) != nmaxdim:
        return body

    # Ensure no replaced SSA variable is referenced outside its replaced region.
    if not _region_defs_are_dead_outside(body, dimid_start_idx, advance_start_idx):
        return body
    if not _region_defs_are_dead_outside(body, inner_end + 1, final_goto_idx):
        return body

    # Build runtime disjointness predicate once before `start_for_0:;` (uniform SGPR check).
    ro_list = (
        (p["contact_efc_address"], p["efc_J_rowadr"], p["frame"], p["friction"])
        if mode == "pyramidal"
        else (p["contact_efc_address"], p["efc_J_rowadr"], p["frame"])
    )
    wo_list = (p["efc_J_colind_out"], p["efc_J_out"], p["efc_Jqvel_out"])
    disjoint_expr = " && ".join(
        [f"wp::hip_arrays_disjoint({ro}, {wo})" for ro in ro_list for wo in wo_list]
        + [
            f"({p['efc_J_colind_out']}.strides[2] == sizeof(wp::int32))",
            f"({p['efc_J_out']}.strides[2] == sizeof(wp::float32))",
        ]
    )

    outer_pad = body[outer_start][: len(body[outer_start]) - len(body[outer_start].lstrip())]
    inner_pad = body[inner_start][: len(body[inner_start]) - len(body[inner_start].lstrip())]
    dimid_pad = body[first_dimid_code][: len(body[first_dimid_code]) - len(body[first_dimid_code].lstrip())]
    post_pad = inner_pad

    p_efc_addr = p["contact_efc_address"]
    p_rowadr = p["efc_J_rowadr"]
    p_frame = p["frame"]
    p_colind_out = p["efc_J_colind_out"]
    p_j_out = p["efc_J_out"]
    p_jqvel_out = p["efc_Jqvel_out"]

    if mode == "elliptic":
        pre_outer_decls = [
            f"{outer_pad}const bool wp_cjac_disjoint = ({disjoint_expr});",
            *[f"{outer_pad}wp::int32 wp_hoist_rowadr_{d};" for d in range(nmaxdim)],
            f"{outer_pad}wp::vec_t<3, wp::float32> wp_hoist_f0;",
            f"{outer_pad}wp::vec_t<3, wp::float32> wp_hoist_f1;",
            f"{outer_pad}wp::vec_t<3, wp::float32> wp_hoist_f2;",
            f"{outer_pad}wp::int32* wp_cjac_col_base;",
            f"{outer_pad}wp::float32* wp_cjac_j_base;",
        ]

        hoist_block = [
            f"{inner_pad}if (wp_cjac_disjoint && ({var_lane} < {var_rownnz})) {{",
            f"{inner_pad}    wp_cjac_col_base = reinterpret_cast<wp::int32*>(reinterpret_cast<char*>({p_colind_out}.data) + static_cast<long long>({var_worldid}) * {p_colind_out}.strides[0]);",
            f"{inner_pad}    wp_cjac_j_base = reinterpret_cast<wp::float32*>(reinterpret_cast<char*>({p_j_out}.data) + static_cast<long long>({var_worldid}) * {p_j_out}.strides[0]);",
            f"{inner_pad}    const wp::int32 wp_e0 = {var_efcid0};",
            f"{inner_pad}    const wp::int32 wp_e1 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(1));",
            f"{inner_pad}    const wp::int32 wp_e2 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(2));",
            f"{inner_pad}    wp_hoist_rowadr_0 = (wp_e0 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_e0) : static_cast<wp::int32>(-1);",
            f"{inner_pad}    wp_hoist_rowadr_1 = (wp_e1 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_e1) : static_cast<wp::int32>(-1);",
            f"{inner_pad}    wp_hoist_rowadr_2 = (wp_e2 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_e2) : static_cast<wp::int32>(-1);",
        ]
        if nmaxdim == 6:
            hoist_block.extend([
                f"{inner_pad}    wp_hoist_rowadr_3 = static_cast<wp::int32>(-1);",
                f"{inner_pad}    wp_hoist_rowadr_4 = static_cast<wp::int32>(-1);",
                f"{inner_pad}    wp_hoist_rowadr_5 = static_cast<wp::int32>(-1);",
                f"{inner_pad}    if ({var_condim} > static_cast<wp::int32>(3)) {{",
                f"{inner_pad}        const wp::int32 wp_e3 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(3));",
                f"{inner_pad}        const wp::int32 wp_e4 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(4));",
                f"{inner_pad}        const wp::int32 wp_e5 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(5));",
                f"{inner_pad}        wp_hoist_rowadr_3 = (wp_e3 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_e3) : static_cast<wp::int32>(-1);",
                f"{inner_pad}        wp_hoist_rowadr_4 = (wp_e4 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_e4) : static_cast<wp::int32>(-1);",
                f"{inner_pad}        wp_hoist_rowadr_5 = (wp_e5 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_e5) : static_cast<wp::int32>(-1);",
                f"{inner_pad}    }}",
            ])
        hoist_block.extend([
            f"{inner_pad}    wp_hoist_f0 = wp::vec_t<3, wp::float32>();",
            f"{inner_pad}    wp_hoist_f1 = wp::vec_t<3, wp::float32>();",
            f"{inner_pad}    wp_hoist_f2 = wp::vec_t<3, wp::float32>();",
            *[
                (
                    f"{inner_pad}    if (wp_hoist_rowadr_{k} >= static_cast<wp::int32>(0)"
                    + (f" || wp_hoist_rowadr_{k + 3} >= static_cast<wp::int32>(0)" if nmaxdim == 6 else "")
                    + f") {{ wp_hoist_f{k} = *wp::address({p_frame}, {var_conid}, static_cast<wp::int32>({k})); }}"
                )
                for k in range(3)
            ],
            f"{inner_pad}}}",
        ])

        inner_cse_block = [f"{dimid_pad}if (wp_cjac_disjoint) {{"]
        for d in range(3):
            inner_cse_block.extend([
                f"{dimid_pad}    if (wp_hoist_rowadr_{d} >= static_cast<wp::int32>(0)) {{",
                f"{dimid_pad}        const wp::float32 wp_cjac_J{d} = wp::dot(wp_hoist_f{d}, {var_jacp_dif});",
                f"{dimid_pad}        const wp::int32 wp_cjac_sp{d} = wp_hoist_rowadr_{d} + {var_nnz};",
                f"{dimid_pad}        wp_cjac_col_base[wp_cjac_sp{d}] = {var_dofid};",
                f"{dimid_pad}        wp_cjac_j_base[wp_cjac_sp{d}] = wp_cjac_J{d};",
                f"{dimid_pad}        wp::add_inplace({var_Jqvel}, static_cast<wp::int32>({d}), wp_cjac_J{d} * {var_qvel});",
                f"{dimid_pad}    }}",
            ])
        if nmaxdim == 6:
            inner_cse_block.append(f"{dimid_pad}    if ({var_condim} > static_cast<wp::int32>(3)) {{")
            for d in range(3, 6):
                inner_cse_block.extend([
                    f"{dimid_pad}        if (wp_hoist_rowadr_{d} >= static_cast<wp::int32>(0)) {{",
                    f"{dimid_pad}            const wp::float32 wp_cjac_J{d} = wp::dot(wp_hoist_f{d - 3}, {var_jacr_dif});",
                    f"{dimid_pad}            const wp::int32 wp_cjac_sp{d} = wp_hoist_rowadr_{d} + {var_nnz};",
                    f"{dimid_pad}            wp_cjac_col_base[wp_cjac_sp{d}] = {var_dofid};",
                    f"{dimid_pad}            wp_cjac_j_base[wp_cjac_sp{d}] = wp_cjac_J{d};",
                    f"{dimid_pad}            wp::add_inplace({var_Jqvel}, static_cast<wp::int32>({d}), wp_cjac_J{d} * {var_qvel});",
                    f"{dimid_pad}        }}",
                ])
            inner_cse_block.append(f"{dimid_pad}    }}")
        inner_cse_block.extend([
            f"{dimid_pad}}} else {{",
            f"{dimid_pad}    #pragma unroll 1",
            f"{dimid_pad}    for (wp::int32 wp_cjac_d = static_cast<wp::int32>(0); wp_cjac_d < static_cast<wp::int32>({nmaxdim}); ++wp_cjac_d) {{",
            f"{dimid_pad}        const wp::int32 wp_cjac_efcid = *wp::address({p_efc_addr}, {var_conid}, wp_cjac_d);",
            f"{dimid_pad}        if (wp_cjac_efcid < static_cast<wp::int32>(0)) {{ continue; }}",
            f"{dimid_pad}        const wp::int32 wp_cjac_fidx = (wp_cjac_d < static_cast<wp::int32>(3)) ? wp_cjac_d : (wp_cjac_d - static_cast<wp::int32>(3));",
            f"{dimid_pad}        const wp::vec_t<3, wp::float32> wp_cjac_fr = *wp::address({p_frame}, {var_conid}, wp_cjac_fidx);",
            f"{dimid_pad}        const wp::float32 wp_cjac_J = wp::dot(wp_cjac_fr, (wp_cjac_d < static_cast<wp::int32>(3)) ? {var_jacp_dif} : {var_jacr_dif});",
            f"{dimid_pad}        const wp::int32 wp_cjac_sp = *wp::address({p_rowadr}, {var_worldid}, wp_cjac_efcid) + {var_nnz};",
            f"{dimid_pad}        wp::array_store({p_colind_out}, {var_worldid}, static_cast<wp::int32>(0), wp_cjac_sp, {var_dofid});",
            f"{dimid_pad}        wp::array_store({p_j_out}, {var_worldid}, static_cast<wp::int32>(0), wp_cjac_sp, wp_cjac_J);",
            f"{dimid_pad}        wp::add_inplace({var_Jqvel}, wp_cjac_d, wp_cjac_J * {var_qvel});",
            f"{dimid_pad}    }}",
            f"{dimid_pad}}}",
        ])

        post_atomic_block = [
            f"{post_pad}if (wp_cjac_disjoint) {{",
            f"{post_pad}    if (wp_hoist_rowadr_0 >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, {var_efcid0}, wp::extract({var_Jqvel}, static_cast<wp::int32>(0))); }}",
            *[
                f"{post_pad}    if (wp_hoist_rowadr_{d} >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>({d})), wp::extract({var_Jqvel}, static_cast<wp::int32>({d}))); }}"
                for d in range(1, 3)
            ],
        ]
        if nmaxdim == 6:
            post_atomic_block.append(f"{post_pad}    if ({var_condim} > static_cast<wp::int32>(3)) {{")
            for d in range(3, 6):
                post_atomic_block.append(
                    f"{post_pad}        if (wp_hoist_rowadr_{d} >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>({d})), wp::extract({var_Jqvel}, static_cast<wp::int32>({d}))); }}"
                )
            post_atomic_block.append(f"{post_pad}    }}")
        post_atomic_block.extend([
            f"{post_pad}}} else {{",
            f"{post_pad}    #pragma unroll 1",
            f"{post_pad}    for (wp::int32 wp_cjac_d = static_cast<wp::int32>(0); wp_cjac_d < static_cast<wp::int32>({nmaxdim}); ++wp_cjac_d) {{",
            f"{post_pad}        const wp::int32 wp_cjac_efcid = *wp::address({p_efc_addr}, {var_conid}, wp_cjac_d);",
            f"{post_pad}        if (wp_cjac_efcid >= static_cast<wp::int32>(0)) {{",
            f"{post_pad}            wp::atomic_add({p_jqvel_out}, {var_worldid}, wp_cjac_efcid, wp::extract({var_Jqvel}, wp_cjac_d));",
            f"{post_pad}        }}",
            f"{post_pad}    }}",
            f"{post_pad}}}",
        ])

        return (
            body[:outer_start]
            + pre_outer_decls
            + body[outer_start:inner_start]
            + hoist_block
            + body[inner_start:dimid_start_idx]
            + inner_cse_block
            + body[advance_start_idx : inner_end + 1]
            + post_atomic_block
            + body[final_goto_idx:]
        )

    # Pyramidal (nmaxdim == 4) path
    p_friction = p["friction"]

    # Declare hoisted variables BEFORE `start_for_0:;` so `goto end_for_0;` never crosses initialization.
    pre_outer_decls = [
        f"{outer_pad}const bool wp_cjac_disjoint = ({disjoint_expr});",
        f"{outer_pad}wp::int32 wp_hoist_efcid_0;",
        f"{outer_pad}wp::int32 wp_hoist_efcid_1;",
        f"{outer_pad}wp::int32 wp_hoist_efcid_2;",
        f"{outer_pad}wp::int32 wp_hoist_efcid_3;",
        f"{outer_pad}wp::int32 wp_hoist_rowadr_0;",
        f"{outer_pad}wp::int32 wp_hoist_rowadr_1;",
        f"{outer_pad}wp::int32 wp_hoist_rowadr_2;",
        f"{outer_pad}wp::int32 wp_hoist_rowadr_3;",
        f"{outer_pad}wp::vec_t<3, wp::float32> wp_hoist_f1;",
        f"{outer_pad}wp::vec_t<3, wp::float32> wp_hoist_f2;",
        f"{outer_pad}wp::float32 wp_hoist_fri0;",
        f"{outer_pad}wp::float32 wp_hoist_fri1;",
        f"{outer_pad}wp::int32* wp_cjac_col_base;",
        f"{outer_pad}wp::float32* wp_cjac_j_base;",
    ]

    hoist_block = [
        f"{inner_pad}if (wp_cjac_disjoint && ({var_lane} < {var_rownnz})) {{",
        f"{inner_pad}    wp_cjac_col_base = reinterpret_cast<wp::int32*>(reinterpret_cast<char*>({p_colind_out}.data) + static_cast<long long>({var_worldid}) * {p_colind_out}.strides[0]);",
        f"{inner_pad}    wp_cjac_j_base = reinterpret_cast<wp::float32*>(reinterpret_cast<char*>({p_j_out}.data) + static_cast<long long>({var_worldid}) * {p_j_out}.strides[0]);",
        f"{inner_pad}    wp_hoist_efcid_0 = {var_efcid0};",
        f"{inner_pad}    wp_hoist_efcid_1 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(1));",
        f"{inner_pad}    wp_hoist_efcid_2 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(2));",
        f"{inner_pad}    wp_hoist_efcid_3 = *wp::address({p_efc_addr}, {var_conid}, static_cast<wp::int32>(3));",
        f"{inner_pad}    wp_hoist_rowadr_0 = (wp_hoist_efcid_0 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_hoist_efcid_0) : static_cast<wp::int32>(0);",
        f"{inner_pad}    wp_hoist_rowadr_1 = (wp_hoist_efcid_1 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_hoist_efcid_1) : static_cast<wp::int32>(0);",
        f"{inner_pad}    wp_hoist_rowadr_2 = (wp_hoist_efcid_2 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_hoist_efcid_2) : static_cast<wp::int32>(0);",
        f"{inner_pad}    wp_hoist_rowadr_3 = (wp_hoist_efcid_3 >= static_cast<wp::int32>(0)) ? *wp::address({p_rowadr}, {var_worldid}, wp_hoist_efcid_3) : static_cast<wp::int32>(0);",
        f"{inner_pad}    wp_hoist_f1 = wp::vec_t<3, wp::float32>();",
        f"{inner_pad}    wp_hoist_f2 = wp::vec_t<3, wp::float32>();",
        f"{inner_pad}    wp_hoist_fri0 = 0.0f;",
        f"{inner_pad}    wp_hoist_fri1 = 0.0f;",
        f"{inner_pad}    if ({var_condim} > static_cast<wp::int32>(1)) {{",
        f"{inner_pad}        if (wp_hoist_efcid_0 >= static_cast<wp::int32>(0) || wp_hoist_efcid_1 >= static_cast<wp::int32>(0)) {{",
        f"{inner_pad}            wp_hoist_f1 = *wp::address({p_frame}, {var_conid}, static_cast<wp::int32>(1));",
        f"{inner_pad}            wp_hoist_fri0 = *wp::address({p_friction}, {var_conid}, static_cast<wp::int32>(0));",
        f"{inner_pad}        }}",
        f"{inner_pad}        if (wp_hoist_efcid_2 >= static_cast<wp::int32>(0) || wp_hoist_efcid_3 >= static_cast<wp::int32>(0)) {{",
        f"{inner_pad}            wp_hoist_f2 = *wp::address({p_frame}, {var_conid}, static_cast<wp::int32>(2));",
        f"{inner_pad}            wp_hoist_fri1 = *wp::address({p_friction}, {var_conid}, static_cast<wp::int32>(1));",
        f"{inner_pad}        }}",
        f"{inner_pad}    }}",
        f"{inner_pad}}}",
    ]

    # Hoisted pyramidal CSE inner block (plus compact non-unrolled alias fallback).
    inner_cse_block = [
        f"{dimid_pad}if (wp_cjac_disjoint) {{",
        f"{dimid_pad}    const wp::float32 wp_cjac_Jn = wp::dot({var_frame_0}, {var_jacp_dif});",
        f"{dimid_pad}    const bool wp_cjac_fric = ({var_condim} > static_cast<wp::int32>(1));",
        f"{dimid_pad}    if (wp_hoist_efcid_0 >= static_cast<wp::int32>(0) || wp_hoist_efcid_1 >= static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}        const wp::float32 wp_cjac_jt0 = wp_cjac_fric ? (wp::dot(wp_hoist_f1, {var_jacp_dif}) * wp_hoist_fri0) : 0.0f;",
        f"{dimid_pad}        if (wp_hoist_efcid_0 >= static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}            const wp::float32 wp_cjac_J0 = wp_cjac_fric ? (wp_cjac_Jn + wp_cjac_jt0) : wp_cjac_Jn;",
        f"{dimid_pad}            const wp::int32 wp_cjac_sp0 = wp_hoist_rowadr_0 + {var_nnz};",
        f"{dimid_pad}            wp_cjac_col_base[wp_cjac_sp0] = {var_dofid};",
        f"{dimid_pad}            wp_cjac_j_base[wp_cjac_sp0] = wp_cjac_J0;",
        f"{dimid_pad}            wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(0), wp_cjac_J0 * {var_qvel});",
        f"{dimid_pad}        }}",
        f"{dimid_pad}        if (wp_hoist_efcid_1 >= static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}            const wp::float32 wp_cjac_J1 = wp_cjac_fric ? (wp_cjac_Jn - wp_cjac_jt0) : wp_cjac_Jn;",
        f"{dimid_pad}            const wp::int32 wp_cjac_sp1 = wp_hoist_rowadr_1 + {var_nnz};",
        f"{dimid_pad}            wp_cjac_col_base[wp_cjac_sp1] = {var_dofid};",
        f"{dimid_pad}            wp_cjac_j_base[wp_cjac_sp1] = wp_cjac_J1;",
        f"{dimid_pad}            wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(1), wp_cjac_J1 * {var_qvel});",
        f"{dimid_pad}        }}",
        f"{dimid_pad}    }}",
        f"{dimid_pad}    if (wp_hoist_efcid_2 >= static_cast<wp::int32>(0) || wp_hoist_efcid_3 >= static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}        const wp::float32 wp_cjac_jt1 = wp_cjac_fric ? (wp::dot(wp_hoist_f2, {var_jacp_dif}) * wp_hoist_fri1) : 0.0f;",
        f"{dimid_pad}        if (wp_hoist_efcid_2 >= static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}            const wp::float32 wp_cjac_J2 = wp_cjac_fric ? (wp_cjac_Jn + wp_cjac_jt1) : wp_cjac_Jn;",
        f"{dimid_pad}            const wp::int32 wp_cjac_sp2 = wp_hoist_rowadr_2 + {var_nnz};",
        f"{dimid_pad}            wp_cjac_col_base[wp_cjac_sp2] = {var_dofid};",
        f"{dimid_pad}            wp_cjac_j_base[wp_cjac_sp2] = wp_cjac_J2;",
        f"{dimid_pad}            wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(2), wp_cjac_J2 * {var_qvel});",
        f"{dimid_pad}        }}",
        f"{dimid_pad}        if (wp_hoist_efcid_3 >= static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}            const wp::float32 wp_cjac_J3 = wp_cjac_fric ? (wp_cjac_Jn - wp_cjac_jt1) : wp_cjac_Jn;",
        f"{dimid_pad}            const wp::int32 wp_cjac_sp3 = wp_hoist_rowadr_3 + {var_nnz};",
        f"{dimid_pad}            wp_cjac_col_base[wp_cjac_sp3] = {var_dofid};",
        f"{dimid_pad}            wp_cjac_j_base[wp_cjac_sp3] = wp_cjac_J3;",
        f"{dimid_pad}            wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(3), wp_cjac_J3 * {var_qvel});",
        f"{dimid_pad}        }}",
        f"{dimid_pad}    }}",
        f"{dimid_pad}}} else {{",
        f"{dimid_pad}    #pragma unroll 1",
        f"{dimid_pad}    for (wp::int32 wp_cjac_d = static_cast<wp::int32>(0); wp_cjac_d < static_cast<wp::int32>(4); ++wp_cjac_d) {{",
        f"{dimid_pad}        const wp::int32 wp_cjac_efcid = *wp::address({p_efc_addr}, {var_conid}, wp_cjac_d);",
        f"{dimid_pad}        if (wp_cjac_efcid < static_cast<wp::int32>(0)) {{ continue; }}",
        f"{dimid_pad}        wp::float32 wp_cjac_J = wp::dot({var_frame_0}, {var_jacp_dif});",
        f"{dimid_pad}        if ({var_condim} > static_cast<wp::int32>(1)) {{",
        f"{dimid_pad}            const wp::int32 wp_cjac_d2 = wp_cjac_d / static_cast<wp::int32>(2) + static_cast<wp::int32>(1);",
        f"{dimid_pad}            const wp::vec_t<3, wp::float32> wp_cjac_fr = *wp::address({p_frame}, {var_conid}, wp_cjac_d2);",
        f"{dimid_pad}            const wp::float32 wp_cjac_Ji = wp::dot(wp_cjac_fr, {var_jacp_dif});",
        f"{dimid_pad}            const wp::float32 wp_cjac_fri = *wp::address({p_friction}, {var_conid}, wp_cjac_d2 - static_cast<wp::int32>(1));",
        f"{dimid_pad}            if ((wp_cjac_d % static_cast<wp::int32>(2)) == static_cast<wp::int32>(0)) {{",
        f"{dimid_pad}                wp_cjac_J += wp_cjac_Ji * wp_cjac_fri;",
        f"{dimid_pad}            }} else {{",
        f"{dimid_pad}                wp_cjac_J -= wp_cjac_Ji * wp_cjac_fri;",
        f"{dimid_pad}            }}",
        f"{dimid_pad}        }}",
        f"{dimid_pad}        const wp::int32 wp_cjac_sp = *wp::address({p_rowadr}, {var_worldid}, wp_cjac_efcid) + {var_nnz};",
        f"{dimid_pad}        wp::array_store({p_colind_out}, {var_worldid}, static_cast<wp::int32>(0), wp_cjac_sp, {var_dofid});",
        f"{dimid_pad}        wp::array_store({p_j_out}, {var_worldid}, static_cast<wp::int32>(0), wp_cjac_sp, wp_cjac_J);",
        f"{dimid_pad}        const wp::float32 wp_cjac_jq = wp_cjac_J * {var_qvel};",
        f"{dimid_pad}        if (wp_cjac_d == static_cast<wp::int32>(0)) {{ wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(0), wp_cjac_jq); }}",
        f"{dimid_pad}        else if (wp_cjac_d == static_cast<wp::int32>(1)) {{ wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(1), wp_cjac_jq); }}",
        f"{dimid_pad}        else if (wp_cjac_d == static_cast<wp::int32>(2)) {{ wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(2), wp_cjac_jq); }}",
        f"{dimid_pad}        else {{ wp::add_inplace({var_Jqvel}, static_cast<wp::int32>(3), wp_cjac_jq); }}",
        f"{dimid_pad}    }}",
        f"{dimid_pad}}}",
    ]

    # Post-loop atomic_add block reusing `wp_hoist_efcid_0..3`.
    post_atomic_block = [
        f"{post_pad}if (wp_cjac_disjoint) {{",
        f"{post_pad}    if (wp_hoist_efcid_0 >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, wp_hoist_efcid_0, wp::extract({var_Jqvel}, static_cast<wp::int32>(0))); }}",
        f"{post_pad}    if (wp_hoist_efcid_1 >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, wp_hoist_efcid_1, wp::extract({var_Jqvel}, static_cast<wp::int32>(1))); }}",
        f"{post_pad}    if (wp_hoist_efcid_2 >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, wp_hoist_efcid_2, wp::extract({var_Jqvel}, static_cast<wp::int32>(2))); }}",
        f"{post_pad}    if (wp_hoist_efcid_3 >= static_cast<wp::int32>(0)) {{ wp::atomic_add({p_jqvel_out}, {var_worldid}, wp_hoist_efcid_3, wp::extract({var_Jqvel}, static_cast<wp::int32>(3))); }}",
        f"{post_pad}}} else {{",
        f"{post_pad}    #pragma unroll 1",
        f"{post_pad}    for (wp::int32 wp_cjac_d = static_cast<wp::int32>(0); wp_cjac_d < static_cast<wp::int32>(4); ++wp_cjac_d) {{",
        f"{post_pad}        const wp::int32 wp_cjac_efcid = *wp::address({p_efc_addr}, {var_conid}, wp_cjac_d);",
        f"{post_pad}        if (wp_cjac_efcid >= static_cast<wp::int32>(0)) {{",
        f"{post_pad}            const wp::float32 wp_cjac_jv = (wp_cjac_d == static_cast<wp::int32>(0)) ? wp::extract({var_Jqvel}, static_cast<wp::int32>(0)) : ((wp_cjac_d == static_cast<wp::int32>(1)) ? wp::extract({var_Jqvel}, static_cast<wp::int32>(1)) : ((wp_cjac_d == static_cast<wp::int32>(2)) ? wp::extract({var_Jqvel}, static_cast<wp::int32>(2)) : wp::extract({var_Jqvel}, static_cast<wp::int32>(3))));",
        f"{post_pad}            wp::atomic_add({p_jqvel_out}, {var_worldid}, wp_cjac_efcid, wp_cjac_jv);",
        f"{post_pad}        }}",
        f"{post_pad}    }}",
        f"{post_pad}}}",
    ]

    return (
        body[:outer_start]
        + pre_outer_decls
        + body[outer_start:inner_start]
        + hoist_block
        + body[inner_start:dimid_start_idx]
        + inner_cse_block
        + body[advance_start_idx : inner_end + 1]
        + post_atomic_block
        + body[final_goto_idx:]
    )
