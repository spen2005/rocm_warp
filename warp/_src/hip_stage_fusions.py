# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler metadata and sibling emission for gfx1201 stage fusions (Pass 8: RNE, Pass 9: Passive)."""

from __future__ import annotations

import ast
import builtins
import copy
import ctypes
import re

import warp as wp
from warp._src.types import (
    array,
    array_t,
    float32,
    int32,
    is_array,
    is_reference,
    is_struct,
    matches_array_class,
    type_is_vector,
    type_length,
    type_scalar_type,
)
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


def _eligible_forward_sibling(adj, options, allow_structs: bool = False) -> bool:
    """Eligibility check for forward-only gfx1201 general sibling kernels.

    Unlike graph-planner fusions, forward-only siblings are only dispatched on forward
    launches (adjoint=False) and leave backward kernels untouched, so enable_backward
    does not need to block them.
    """
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.force_adjoint_codegen
        or (options.get("mode") or wp.config.mode or "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or (not allow_structs and _has_unsupported_param(adj))
    ):
        return False
    return True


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
        or (options.get("mode") or wp.config.mode or "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or _has_unsupported_param(adj)
    ):
        return False
    return True


def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return list(stmts[1:])
    return list(stmts)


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
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, (bool, int, float)):
                return arg.value
            try:
                val, _ = self.adj.resolve_static_expression(arg, eval_types=False)
                if isinstance(val, (bool, int, float)):
                    return val
            except Exception:
                return None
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


def _clone_ast(node):
    if isinstance(node, ast.AST):
        return type(node)(
            **{field: _clone_ast(getattr(node, field)) for field in node._fields if hasattr(node, field)}
        )
    if isinstance(node, list):
        return [_clone_ast(item) for item in node]
    return node


def _folded_body(adj) -> list[ast.stmt] | None:
    tree = getattr(adj, "tree", None)
    if tree is None or not getattr(tree, "body", None) or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    fn = _clone_ast(tree.body[0])
    fn = _FoldStatic(adj).visit(fn)
    if not isinstance(fn, ast.FunctionDef):
        return None
    return _strip_docstring(fn.body)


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


def _is_int_const_or_cast(adj, node: ast.AST, val: int) -> bool:
    if _is_int_const(node, val):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and adj.resolve_path([node.func.id]) is builtins.int
        and len(node.args) == 1
        and not node.keywords
        and _is_int_const(node.args[0], val)
    ):
        return True
    return False


def _is_float_const(node: ast.AST, val: float) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == val
    return False


def _is_float_const_or_cast(adj, node: ast.AST, val: float) -> bool:
    if _is_float_const(node, val):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and adj.resolve_path([node.func.id]) is builtins.float
        and len(node.args) == 1
        and not node.keywords
        and _is_float_const(node.args[0], val)
    ):
        return True
    return False


def _is_vec_f32(dtype, length: int) -> bool:
    return bool(type_is_vector(dtype) and type_length(dtype) == length and type_scalar_type(dtype) == float32)


def _is_1d_array_of(arg_type, pred) -> bool:
    return bool(is_array(arg_type) and arg_type.ndim == 1 and pred(arg_type.dtype))


def _is_2d_array_of(arg_type, pred) -> bool:
    return bool(is_array(arg_type) and arg_type.ndim == 2 and pred(arg_type.dtype))


def _is_bool_scalar(arg_type) -> bool:
    return arg_type in (wp_bool, builtins.bool)


def _is_int32_scalar(arg_type) -> bool:
    return arg_type in (int32, builtins.int)


def _is_float32_scalar(arg_type) -> bool:
    return arg_type in (float32, builtins.float)


def _parse_tid2d(adj, stmt: ast.stmt) -> tuple[str, str] | None:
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


def _parse_tid1d(adj, stmt: ast.stmt) -> str | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and _is_wp_call(adj, stmt.value, "tid")
        and len(stmt.value.args) == 0
    ):
        return stmt.targets[0].id
    return None


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _match_sub2d(node: ast.AST, allowed_arrs: set[str], idx0_pred, idx1_pred) -> str | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in allowed_arrs
        and isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 2
        and idx0_pred(node.slice.elts[0])
        and idx1_pred(node.slice.elts[1])
    ):
        return node.value.id
    return None


def _match_sub1d(node: ast.AST, allowed_arrs: set[str], idx0_pred) -> str | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in allowed_arrs
        and idx0_pred(node.slice)
    ):
        return node.value.id
    return None


def _is_cmp_eq_zero(node: ast.AST, var_name: str) -> bool:
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and len(node.comparators) == 1
    ):
        return (_is_name(node.left, var_name) and _is_int_const(node.comparators[0], 0)) or (
            _is_int_const(node.left, 0) and _is_name(node.comparators[0], var_name)
        )
    return False


def _is_range_call(adj, node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
        and adj.resolve_path([node.func.id]) is builtins.range
    )


def _is_add_pair(node: ast.AST, pred_a, pred_b) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return (pred_a(node.left) and pred_b(node.right)) or (pred_b(node.left) and pred_a(node.right))
    return False


# ---------------------------------------------------------------------------
# Pass 8: RNE (_cfrc + _cfrc_subtree + _cfrc_world)
# ---------------------------------------------------------------------------


def match_cfrc(adj, options) -> dict | None:
    """Match 2D per-body spatial force kernel (`_cfrc`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 2 or len(adj.args) != 6:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    vec10_names: set[str] = set()
    vec6_names: set[str] = set()
    bool_names: set[str] = set()
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 10)):
            vec10_names.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 6)):
            vec6_names.add(arg.label)
        elif _is_bool_scalar(arg.type):
            bool_names.add(arg.label)
        else:
            return None
    if len(vec10_names) != 1 or len(vec6_names) != 4 or len(bool_names) != 1:
        return None

    body = _folded_body(adj)
    if body is None or len(body) < 4:
        return None

    tid = _parse_tid2d(adj, body[0])
    if tid is None:
        return None
    w_var, b_var = tid

    # Stmt 1: if bodyid == 0: out[w, 0] = wp.spatial_vector(0..0); return
    if_zero = body[1]
    if (
        not isinstance(if_zero, ast.If)
        or not _is_cmp_eq_zero(if_zero.test, b_var)
        or if_zero.orelse
        or len(if_zero.body) != 2
        or not isinstance(if_zero.body[1], ast.Return)
        or if_zero.body[1].value is not None
    ):
        return None
    z_assign = if_zero.body[0]
    if not isinstance(z_assign, ast.Assign) or len(z_assign.targets) != 1:
        return None
    out_name = _match_sub2d(z_assign.targets[0], vec6_names, lambda n: _is_name(n, w_var), lambda n: _is_int_const(n, 0))
    if out_name is None or not _is_wp_call(adj, z_assign.value, "spatial_vector"):
        return None
    if not (len(z_assign.value.args) == 0 or (len(z_assign.value.args) == 6 and all(_is_float_const(a, 0.0) for a in z_assign.value.args))):
        return None

    # Final stmt: out[w, b] = frc
    last = body[-1]
    if not isinstance(last, ast.Assign) or len(last.targets) != 1 or not isinstance(last.value, ast.Name):
        return None
    if _match_sub2d(last.targets[0], {out_name}, lambda n: _is_name(n, w_var), lambda n: _is_name(n, b_var)) != out_name:
        return None
    frc_var = last.value.id

    # Inspect middle statements: no extra returns, no extra array writes, reads all inputs at [w, b], has if flg: frc -= ext[w, b].
    flg_name = next(iter(bool_names))
    in_vec6 = vec6_names - {out_name}
    in_all = vec10_names | in_vec6
    read_arrs: set[str] = set()
    ext_name: str | None = None
    for stmt in body[2:-1]:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Return):
                return None
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                return None
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                arr = _match_sub2d(node, in_all, lambda n: _is_name(n, w_var), lambda n: _is_name(n, b_var))
                if arr is None:
                    return None
                read_arrs.add(arr)
        if isinstance(stmt, ast.If) and _is_name(stmt.test, flg_name) and not stmt.orelse and len(stmt.body) == 1:
            sub_stmt = stmt.body[0]
            if (
                isinstance(sub_stmt, ast.AugAssign)
                and _is_name(sub_stmt.target, frc_var)
                and isinstance(sub_stmt.op, ast.Sub)
            ):
                ext_cand = _match_sub2d(sub_stmt.value, in_vec6, lambda n: _is_name(n, w_var), lambda n: _is_name(n, b_var))
                if ext_cand is not None:
                    ext_name = ext_cand

    if ext_name is None or read_arrs != in_all:
        return None

    out_idx = name_to_idx[out_name]
    in_indices = sorted(i for i in range(6) if i != out_idx and is_array(adj.args[i].type))
    return {
        "role": "rne_cfrc",
        "num_args": 6,
        "kernel_dim": 2,
        "arg_sizes": arg_sizes,
        "out_idx": out_idx,
        "out_label": out_name,
        "in_indices": in_indices,
        "packed_small": True,
    }


def project_rne_cfrc(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a block-per-world LDS sibling kernel fusing `_cfrc` + `_cfrc_subtree` + `_cfrc_world`."""
    meta = match_cfrc(adj, options)
    if meta is None:
        return _project_general_hip_siblings(adj, options, forward_body, forward_args)

    out_var = f"var_{meta['out_label']}"
    tid_re = re.compile(r"\bbuiltin_tid2d\(\s*(var_\w+)\s*,\s*(var_\w+)\s*\);")
    tid_matches = list(tid_re.finditer(forward_body))
    if len(tid_matches) != 1:
        return None
    v_w, v_b = tid_matches[0].group(1), tid_matches[0].group(2)

    store_re = re.compile(
        rf"wp::array_store\(\s*{re.escape(out_var)}\s*,\s*{re.escape(v_w)}\s*,\s*(var_\w+)\s*,\s*(var_\w+)\s*\);"
    )
    store_matches = list(store_re.finditer(forward_body))
    if len(store_matches) != 2:
        return None
    # Verify the two stores are (b == 0 store, b > 0 store).
    s0_idx, s0_val = store_matches[0].group(1), store_matches[0].group(2)
    s1_idx, s1_val = store_matches[1].group(1), store_matches[1].group(2)
    if s1_idx != v_b or s0_idx == v_b:
        return None

    ret_re = re.compile(r"\b(?:return|continue);")
    ret_matches = list(ret_re.finditer(forward_body))
    if len(ret_matches) != 1:
        return None

    # Transform forward_body: bind worldid/bodyid, redirect both stores to LDS, replace early exit with goto.
    transformed = forward_body
    transformed = tid_re.sub(f"{v_w} = wp_worldid;\n        {v_b} = wp_bodyid;", transformed, count=1)
    zero_store_repl = (
        f"wp_s_frc[0] = {s0_val}[0]; wp_s_frc[1] = {s0_val}[1]; wp_s_frc[2] = {s0_val}[2];\n"
        f"            wp_s_frc[3] = {s0_val}[3]; wp_s_frc[4] = {s0_val}[4]; wp_s_frc[5] = {s0_val}[5];"
    )
    body_store_repl = (
        f"wp_s_frc[wp_bodyid * 6 + 0] = {s1_val}[0]; wp_s_frc[wp_bodyid * 6 + 1] = {s1_val}[1];\n"
        f"        wp_s_frc[wp_bodyid * 6 + 2] = {s1_val}[2]; wp_s_frc[wp_bodyid * 6 + 3] = {s1_val}[3];\n"
        f"        wp_s_frc[wp_bodyid * 6 + 4] = {s1_val}[4]; wp_s_frc[wp_bodyid * 6 + 5] = {s1_val}[5];"
    )
    transformed = transformed.replace(store_matches[0].group(0), zero_store_repl, 1)
    transformed = transformed.replace(store_matches[1].group(0), body_store_repl, 1)
    transformed = ret_re.sub("goto wp_rne_after_body;", transformed, count=1)

    extra_args = (
        f"{forward_args},\n"
        "    wp::array_t<wp::int32> wp_rne_body_subtreenum,\n"
        "    wp::array_t<wp::vec_t<6, wp::float32>> wp_rne_cfrc_int_out,\n"
        "    wp::int32 wp_qfrc_nv,\n"
        "    wp::array_t<wp::int32> wp_qfrc_dof_bodyid,\n"
        "    wp::array_t<wp::vec_t<6, wp::float32>> wp_qfrc_cdof_in,\n"
        "    wp::array_t<wp::float32> wp_qfrc_bias_out"
    )

    kernel_code = f"""
extern "C" __launch_bounds__(128) __global__ void __WP_RNE_FUSED_NAME__(
    {extra_args})
{{
    const wp::int32 wp_nworld = dim.shape[0];
    const wp::int32 wp_nbody = dim.shape[1];
    const wp::int32 wp_lanes = (wp_nbody <= 16) ? 16 : ((wp_nbody <= 32) ? 32 : 64);
    const wp::int32 wp_wpb = (wp_nbody <= 16) ? 8 : ((wp_nbody <= 32) ? 4 : 1);
    const wp::int32 wp_sub = (wp_nbody <= 16) ? (static_cast<wp::int32>(threadIdx.x) >> 4)
                           : ((wp_nbody <= 32) ? (static_cast<wp::int32>(threadIdx.x) >> 5) : 0);
    const wp::int32 wp_bodyid = static_cast<wp::int32>(threadIdx.x) & (wp_lanes - 1);
    const wp::int32 wp_worldid = static_cast<wp::int32>(blockIdx.x) * wp_wpb + wp_sub;
    const bool wp_valid_w = (wp_worldid < wp_nworld);
    __shared__ wp::float32 wp_s_frc_all[128 * 6];
    __shared__ wp::float32 wp_s_int_all[128 * 6];
    wp::float32* wp_s_frc = wp_s_frc_all + wp_sub * wp_lanes * 6;
    wp::float32* wp_s_int = wp_s_int_all + wp_sub * wp_lanes * 6;
    if (wp_valid_w && wp_bodyid < wp_nbody) {{
{transformed}
    wp_rne_after_body:;
    }}
    __syncthreads();
    if (wp_valid_w && wp_bodyid > 0 && wp_bodyid < wp_nbody) {{
        const wp::int32 wp_subnum = *wp::address(wp_rne_body_subtreenum, wp_bodyid);
        wp::int32 wp_end = wp_bodyid + wp_subnum;
        if (wp_end > wp_nbody) wp_end = wp_nbody;
        wp::float32 wp_f0 = wp_s_frc[wp_bodyid * 6 + 0];
        wp::float32 wp_f1 = wp_s_frc[wp_bodyid * 6 + 1];
        wp::float32 wp_f2 = wp_s_frc[wp_bodyid * 6 + 2];
        wp::float32 wp_f3 = wp_s_frc[wp_bodyid * 6 + 3];
        wp::float32 wp_f4 = wp_s_frc[wp_bodyid * 6 + 4];
        wp::float32 wp_f5 = wp_s_frc[wp_bodyid * 6 + 5];
        for (wp::int32 wp_j = wp_bodyid + 1; wp_j < wp_end; ++wp_j) {{
            wp_f0 += wp_s_frc[wp_j * 6 + 0];
            wp_f1 += wp_s_frc[wp_j * 6 + 1];
            wp_f2 += wp_s_frc[wp_j * 6 + 2];
            wp_f3 += wp_s_frc[wp_j * 6 + 3];
            wp_f4 += wp_s_frc[wp_j * 6 + 4];
            wp_f5 += wp_s_frc[wp_j * 6 + 5];
        }}
        wp_s_int[wp_bodyid * 6 + 0] = wp_f0;
        wp_s_int[wp_bodyid * 6 + 1] = wp_f1;
        wp_s_int[wp_bodyid * 6 + 2] = wp_f2;
        wp_s_int[wp_bodyid * 6 + 3] = wp_f3;
        wp_s_int[wp_bodyid * 6 + 4] = wp_f4;
        wp_s_int[wp_bodyid * 6 + 5] = wp_f5;
        wp::vec_t<6, wp::float32> wp_out_frc({{wp_f0, wp_f1, wp_f2, wp_f3, wp_f4, wp_f5}});
        wp::array_store(wp_rne_cfrc_int_out, wp_worldid, wp_bodyid, wp_out_frc);
    }}
    __syncthreads();
    if (wp_valid_w && wp_bodyid == 0 && wp_nbody > 0) {{
        wp::float32 wp_w0 = 0.0f;
        wp::float32 wp_w1 = 0.0f;
        wp::float32 wp_w2 = 0.0f;
        wp::float32 wp_w3 = 0.0f;
        wp::float32 wp_w4 = 0.0f;
        wp::float32 wp_w5 = 0.0f;
        wp::int32 wp_rootid = 1;
        while (wp_rootid < wp_nbody) {{
            wp_w0 += wp_s_int[wp_rootid * 6 + 0];
            wp_w1 += wp_s_int[wp_rootid * 6 + 1];
            wp_w2 += wp_s_int[wp_rootid * 6 + 2];
            wp_w3 += wp_s_int[wp_rootid * 6 + 3];
            wp_w4 += wp_s_int[wp_rootid * 6 + 4];
            wp_w5 += wp_s_int[wp_rootid * 6 + 5];
            const wp::int32 wp_rsub = *wp::address(wp_rne_body_subtreenum, wp_rootid);
            if (wp_rsub <= 0) break;
            wp_rootid += wp_rsub;
        }}
        wp_s_int[0] = wp_w0;
        wp_s_int[1] = wp_w1;
        wp_s_int[2] = wp_w2;
        wp_s_int[3] = wp_w3;
        wp_s_int[4] = wp_w4;
        wp_s_int[5] = wp_w5;
        wp::vec_t<6, wp::float32> wp_world_frc({{wp_w0, wp_w1, wp_w2, wp_w3, wp_w4, wp_w5}});
        wp::array_store(wp_rne_cfrc_int_out, wp_worldid, 0, wp_world_frc);
    }}
    if (wp_qfrc_nv > 0) {{
        __syncthreads();
        if (wp_valid_w) {{
            for (wp::int32 wp_d = wp_bodyid; wp_d < wp_qfrc_nv; wp_d += wp_lanes) {{
                const wp::int32 wp_b = *wp::address(wp_qfrc_dof_bodyid, wp_d);
                const wp::vec_t<6, wp::float32> wp_cd = *wp::address(wp_qfrc_cdof_in, wp_worldid, wp_d);
                const wp::float32 wp_dot =
                    wp_cd[0] * wp_s_int[wp_b * 6 + 0] + wp_cd[1] * wp_s_int[wp_b * 6 + 1] +
                    wp_cd[2] * wp_s_int[wp_b * 6 + 2] + wp_cd[3] * wp_s_int[wp_b * 6 + 3] +
                    wp_cd[4] * wp_s_int[wp_b * 6 + 4] + wp_cd[5] * wp_s_int[wp_b * 6 + 5];
                wp::array_store(wp_qfrc_bias_out, wp_worldid, wp_d, wp_dot);
            }}
        }}
    }}
}}
"""
    return kernel_code, meta


def match_cfrc_subtree(adj, options) -> dict | None:
    """Match 2D subtree spatial force reduction kernel (`_cfrc_subtree`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 2 or len(adj.args) != 3 or adj.called_user_functions:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    i32_1d: set[str] = set()
    vec6_2d: set[str] = set()
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_1d_array_of(arg.type, lambda dt: dt == int32):
            i32_1d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 6)):
            vec6_2d.add(arg.label)
        else:
            return None
    if len(i32_1d) != 1 or len(vec6_2d) != 2:
        return None

    body = _folded_body(adj)
    if body is None or len(body) != 5:
        return None

    tid = _parse_tid2d(adj, body[0])
    if tid is None:
        return None
    w_var, b_var = tid

    # Stmt 1: if bodyid == 0: return
    if_zero = body[1]
    if (
        not isinstance(if_zero, ast.If)
        or not _is_cmp_eq_zero(if_zero.test, b_var)
        or if_zero.orelse
        or len(if_zero.body) != 1
        or not isinstance(if_zero.body[0], ast.Return)
        or if_zero.body[0].value is not None
    ):
        return None

    # Stmt 2: frc = in[w, b]
    s2 = body[2]
    if not isinstance(s2, ast.Assign) or len(s2.targets) != 1 or not isinstance(s2.targets[0], ast.Name):
        return None
    frc_var = s2.targets[0].id
    in_name = _match_sub2d(s2.value, vec6_2d, lambda n: _is_name(n, w_var), lambda n: _is_name(n, b_var))
    if in_name is None:
        return None

    # Stmt 3: for j in range(b + 1, b + subtreenum[b]): frc += in[w, j]
    sub_name = next(iter(i32_1d))
    s3 = body[3]
    if (
        not isinstance(s3, ast.For)
        or not isinstance(s3.target, ast.Name)
        or s3.orelse
        or len(s3.body) != 1
        or not _is_range_call(adj, s3.iter)
        or len(s3.iter.args) != 2
    ):
        return None
    j_var = s3.target.id
    if not _is_add_pair(s3.iter.args[0], lambda n: _is_name(n, b_var), lambda n: _is_int_const(n, 1)):
        return None
    if not _is_add_pair(
        s3.iter.args[1],
        lambda n: _is_name(n, b_var),
        lambda n: _match_sub1d(n, {sub_name}, lambda x: _is_name(x, b_var)) == sub_name,
    ):
        return None
    loop_stmt = s3.body[0]
    if (
        not isinstance(loop_stmt, ast.AugAssign)
        or not _is_name(loop_stmt.target, frc_var)
        or not isinstance(loop_stmt.op, ast.Add)
        or _match_sub2d(loop_stmt.value, {in_name}, lambda n: _is_name(n, w_var), lambda n: _is_name(n, j_var)) != in_name
    ):
        return None

    # Stmt 4: out[w, b] = frc
    s4 = body[4]
    if not isinstance(s4, ast.Assign) or len(s4.targets) != 1 or not _is_name(s4.value, frc_var):
        return None
    out_name = _match_sub2d(s4.targets[0], vec6_2d - {in_name}, lambda n: _is_name(n, w_var), lambda n: _is_name(n, b_var))
    if out_name is None:
        return None

    return {
        "role": "rne_cfrc_subtree",
        "num_args": 3,
        "kernel_dim": 2,
        "arg_sizes": arg_sizes,
        "subtreenum_idx": name_to_idx[sub_name],
        "in_idx": name_to_idx[in_name],
        "out_idx": name_to_idx[out_name],
    }


def match_cfrc_world(adj, options) -> dict | None:
    """Match 1D world root subtree force sum kernel (`_cfrc_world`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 1 or len(adj.args) != 4 or adj.called_user_functions:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    i32_scalars: set[str] = set()
    i32_1d: set[str] = set()
    vec6_2d: set[str] = set()
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_int32_scalar(arg.type):
            i32_scalars.add(arg.label)
        elif _is_1d_array_of(arg.type, lambda dt: dt == int32):
            i32_1d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 6)):
            vec6_2d.add(arg.label)
        else:
            return None
    if len(i32_scalars) != 1 or len(i32_1d) != 1 or len(vec6_2d) != 2:
        return None

    body = _folded_body(adj)
    if body is None or len(body) != 5:
        return None

    w_var = _parse_tid1d(adj, body[0])
    if w_var is None:
        return None

    # Stmt 1: frc = wp.spatial_vector()
    s1 = body[1]
    if (
        not isinstance(s1, ast.Assign)
        or len(s1.targets) != 1
        or not isinstance(s1.targets[0], ast.Name)
        or not _is_wp_call(adj, s1.value, "spatial_vector")
        or not (len(s1.value.args) == 0 or (len(s1.value.args) == 6 and all(_is_float_const(a, 0.0) for a in s1.value.args)))
    ):
        return None
    frc_var = s1.targets[0].id

    # Stmt 2: rootid = int(1)
    s2 = body[2]
    if (
        not isinstance(s2, ast.Assign)
        or len(s2.targets) != 1
        or not isinstance(s2.targets[0], ast.Name)
        or not _is_int_const_or_cast(adj, s2.value, 1)
    ):
        return None
    root_var = s2.targets[0].id

    # Stmt 3: while rootid < nbody: frc += in[w, rootid]; rootid += subtreenum[rootid]
    nbody_name = next(iter(i32_scalars))
    sub_name = next(iter(i32_1d))
    s3 = body[3]
    if (
        not isinstance(s3, ast.While)
        or s3.orelse
        or len(s3.body) != 2
        or not isinstance(s3.test, ast.Compare)
        or len(s3.test.ops) != 1
        or not isinstance(s3.test.ops[0], ast.Lt)
        or len(s3.test.comparators) != 1
        or not _is_name(s3.test.left, root_var)
        or not _is_name(s3.test.comparators[0], nbody_name)
    ):
        return None
    w0, w1 = s3.body
    if not isinstance(w0, ast.AugAssign) or not _is_name(w0.target, frc_var) or not isinstance(w0.op, ast.Add):
        return None
    in_name = _match_sub2d(w0.value, vec6_2d, lambda n: _is_name(n, w_var), lambda n: _is_name(n, root_var))
    if in_name is None:
        return None
    if (
        not isinstance(w1, ast.AugAssign)
        or not _is_name(w1.target, root_var)
        or not isinstance(w1.op, ast.Add)
        or _match_sub1d(w1.value, {sub_name}, lambda n: _is_name(n, root_var)) != sub_name
    ):
        return None

    # Stmt 4: out[w, 0] = frc
    s4 = body[4]
    if not isinstance(s4, ast.Assign) or len(s4.targets) != 1 or not _is_name(s4.value, frc_var):
        return None
    out_name = _match_sub2d(s4.targets[0], vec6_2d - {in_name}, lambda n: _is_name(n, w_var), lambda n: _is_int_const(n, 0))
    if out_name is None:
        return None

    return {
        "role": "rne_cfrc_world",
        "num_args": 4,
        "kernel_dim": 1,
        "arg_sizes": arg_sizes,
        "nbody_idx": name_to_idx[nbody_name],
        "subtreenum_idx": name_to_idx[sub_name],
        "in_idx": name_to_idx[in_name],
        "out_idx": name_to_idx[out_name],
    }


# ---------------------------------------------------------------------------
# Pass 9: Passive (_gravity_force + _qfrc_passive_kernel)
# ---------------------------------------------------------------------------


def match_gravity_force(adj, options) -> dict | None:
    """Match 2D per-(world, dof) gravity compensation kernel (`_gravity_force`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 2 or len(adj.args) != 12:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    vec3_1d: set[str] = set()
    i32_1d: set[str] = set()
    f32_2d: set[str] = set()
    i32_2d: set[str] = set()
    vec3_2d: set[str] = set()
    vec6_2d: set[str] = set()
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_1d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 3)):
            vec3_1d.add(arg.label)
        elif _is_1d_array_of(arg.type, lambda dt: dt == int32):
            i32_1d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: dt == float32):
            f32_2d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: dt == int32):
            i32_2d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 3)):
            vec3_2d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 6)):
            vec6_2d.add(arg.label)
        else:
            return None
    if (
        len(vec3_1d) != 1
        or len(i32_1d) != 4
        or len(f32_2d) != 3
        or len(i32_2d) != 1
        or len(vec3_2d) != 2
        or len(vec6_2d) != 1
    ):
        return None

    body = _folded_body(adj)
    if body is None or len(body) != 6:
        return None

    tid = _parse_tid2d(adj, body[0])
    if tid is None:
        return None
    w_var, d_var = tid

    # Stmt 1: gravity = opt_gravity[w % opt_gravity.shape[0]]
    grav_name = next(iter(vec3_1d))
    s1 = body[1]
    if not isinstance(s1, ast.Assign) or len(s1.targets) != 1 or not isinstance(s1.targets[0], ast.Name):
        return None
    if not (
        isinstance(s1.value, ast.Subscript)
        and _is_name(s1.value.value, grav_name)
        and isinstance(s1.value.slice, ast.BinOp)
        and isinstance(s1.value.slice.op, ast.Mod)
        and _is_name(s1.value.slice.left, w_var)
    ):
        return None

    # Stmt 2: dofbodyid = dof_bodyid[d]
    s2 = body[2]
    if not isinstance(s2, ast.Assign) or len(s2.targets) != 1 or not isinstance(s2.targets[0], ast.Name):
        return None
    dofbody_var = s2.targets[0].id
    dof_bodyid_name = _match_sub1d(s2.value, i32_1d, lambda n: _is_name(n, d_var))
    if dof_bodyid_name is None:
        return None

    # Stmt 3: qfrc = float(0.0)
    s3 = body[3]
    if (
        not isinstance(s3, ast.Assign)
        or len(s3.targets) != 1
        or not isinstance(s3.targets[0], ast.Name)
        or not _is_float_const_or_cast(adj, s3.value, 0.0)
    ):
        return None
    qfrc_var = s3.targets[0].id

    # Stmt 4: for bodyid in range(dofbodyid, dofbodyid + subtreenum[dofbodyid]): ...
    s4 = body[4]
    if (
        not isinstance(s4, ast.For)
        or not isinstance(s4.target, ast.Name)
        or s4.orelse
        or not _is_range_call(adj, s4.iter)
        or len(s4.iter.args) != 2
        or not _is_name(s4.iter.args[0], dofbody_var)
    ):
        return None
    if not _is_add_pair(
        s4.iter.args[1],
        lambda n: _is_name(n, dofbody_var),
        lambda n: _match_sub1d(n, i32_1d - {dof_bodyid_name}, lambda x: _is_name(x, dofbody_var)) is not None,
    ):
        return None
    # Verify no returns, no array stores, no atomics inside the loop.
    has_dot_accum = False
    for node in ast.walk(s4):
        if isinstance(node, ast.Return):
            return None
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            return None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("atomic"):
            return None
        if (
            isinstance(node, ast.AugAssign)
            and _is_name(node.target, qfrc_var)
            and isinstance(node.op, ast.Add)
            and _is_wp_call(adj, node.value, "dot")
        ):
            has_dot_accum = True
    if not has_dot_accum:
        return None

    # Stmt 5: out[w, d] = qfrc
    s5 = body[5]
    if not isinstance(s5, ast.Assign) or len(s5.targets) != 1 or not _is_name(s5.value, qfrc_var):
        return None
    out_name = _match_sub2d(s5.targets[0], f32_2d, lambda n: _is_name(n, w_var), lambda n: _is_name(n, d_var))
    if out_name is None:
        return None

    out_idx = name_to_idx[out_name]
    return {
        "role": "passive_grav",
        "num_args": 12,
        "kernel_dim": 2,
        "arg_sizes": arg_sizes,
        "out_idx": out_idx,
        "out_label": out_name,
        "all_array_indices": list(range(12)),
    }


def project_passive_grav(adj, options, forward_body: str, forward_args: str) -> tuple[str, str, dict] | None:
    """Emit sibling kernel fusing `_gravity_force` + `_qfrc_passive_kernel` (gravity_enabled, no fluid/adhesion)."""
    meta = match_gravity_force(adj, options)
    if meta is None:
        return None

    if re.search(r"\b(?:return|continue);", forward_body):
        return None

    out_var = f"var_{meta['out_label']}"
    store_re = re.compile(
        rf"wp::array_store\(\s*{re.escape(out_var)}\s*,\s*(var_\w+)\s*,\s*(var_\w+)\s*,\s*(var_\w+)\s*\);"
    )
    store_matches = list(store_re.finditer(forward_body))
    if len(store_matches) != 1:
        return None
    m = store_matches[0]
    v_w, v_d, v_qfrc = m.group(1), m.group(2), m.group(3)

    fused_tail = (
        f"{m.group(0)}\n"
        "        {\n"
        f"            wp::float32 wp_qp = *wp::address(wp_pas_qfrc_spring_in, {v_w}, {v_d});\n"
        f"            wp_qp += *wp::address(wp_pas_qfrc_damper_in, {v_w}, {v_d});\n"
        f"            const wp::int32 wp_jntid = *wp::address(wp_pas_dof_jntid, {v_d});\n"
        "            if (*wp::address(wp_pas_jnt_actgravcomp, wp_jntid) == 0) {\n"
        f"                wp_qp += {v_qfrc};\n"
        "            }\n"
        f"            wp::array_store(wp_pas_qfrc_passive_out, {v_w}, {v_d}, wp_qp);\n"
        "        }"
    )
    new_body = forward_body[: m.start()] + fused_tail + forward_body[m.end() :]
    new_args = (
        f"{forward_args},\n"
        "    wp::array_t<wp::int32> wp_pas_jnt_actgravcomp,\n"
        "    wp::array_t<wp::int32> wp_pas_dof_jntid,\n"
        "    wp::array_t<wp::float32> wp_pas_qfrc_spring_in,\n"
        "    wp::array_t<wp::float32> wp_pas_qfrc_damper_in,\n"
        "    wp::array_t<wp::float32> wp_pas_qfrc_passive_out"
    )
    return new_args, new_body, meta


def match_qfrc_passive(adj, options) -> dict | None:
    """Match 2D passive force sum kernel (`_qfrc_passive_kernel(False, False, True)`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 2 or len(adj.args) != 8 or adj.called_user_functions:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    i32_1d: set[str] = set()
    f32_2d: set[str] = set()
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_1d_array_of(arg.type, lambda dt: dt == int32):
            i32_1d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: dt == float32):
            f32_2d.add(arg.label)
        else:
            return None
    if len(i32_1d) != 2 or len(f32_2d) != 6:
        return None

    body = _folded_body(adj)
    # Only matches gravity_enabled=True, has_fluid=False, flg_adhesion=False (5 folded statements).
    if body is None or len(body) != 5:
        return None

    tid = _parse_tid2d(adj, body[0])
    if tid is None:
        return None
    w_var, d_var = tid

    # Stmt 1: acc = spring[w, d]
    s1 = body[1]
    if not isinstance(s1, ast.Assign) or len(s1.targets) != 1 or not isinstance(s1.targets[0], ast.Name):
        return None
    acc_var = s1.targets[0].id
    spring_name = _match_sub2d(s1.value, f32_2d, lambda n: _is_name(n, w_var), lambda n: _is_name(n, d_var))
    if spring_name is None:
        return None

    # Stmt 2: acc += damper[w, d]
    s2 = body[2]
    if not isinstance(s2, ast.AugAssign) or not _is_name(s2.target, acc_var) or not isinstance(s2.op, ast.Add):
        return None
    damper_name = _match_sub2d(s2.value, f32_2d - {spring_name}, lambda n: _is_name(n, w_var), lambda n: _is_name(n, d_var))
    if damper_name is None:
        return None

    # Stmt 3: if not actgravcomp[dof_jntid[d]]: acc += gravcomp[w, d]
    s3 = body[3]
    if (
        not isinstance(s3, ast.If)
        or s3.orelse
        or len(s3.body) != 1
        or not isinstance(s3.test, ast.UnaryOp)
        or not isinstance(s3.test.op, ast.Not)
        or not isinstance(s3.test.operand, ast.Subscript)
        or not isinstance(s3.test.operand.value, ast.Name)
        or s3.test.operand.value.id not in i32_1d
    ):
        return None
    actgravcomp_name = s3.test.operand.value.id
    dof_jntid_name = _match_sub1d(s3.test.operand.slice, i32_1d - {actgravcomp_name}, lambda n: _is_name(n, d_var))
    if dof_jntid_name is None:
        return None
    g_stmt = s3.body[0]
    if not isinstance(g_stmt, ast.AugAssign) or not _is_name(g_stmt.target, acc_var) or not isinstance(g_stmt.op, ast.Add):
        return None
    gravcomp_name = _match_sub2d(
        g_stmt.value, f32_2d - {spring_name, damper_name}, lambda n: _is_name(n, w_var), lambda n: _is_name(n, d_var)
    )
    if gravcomp_name is None:
        return None

    # Stmt 4: out[w, d] = acc
    s4 = body[4]
    if not isinstance(s4, ast.Assign) or len(s4.targets) != 1 or not _is_name(s4.value, acc_var):
        return None
    out_name = _match_sub2d(
        s4.targets[0],
        f32_2d - {spring_name, damper_name, gravcomp_name},
        lambda n: _is_name(n, w_var),
        lambda n: _is_name(n, d_var),
    )
    if out_name is None:
        return None

    return {
        "role": "passive_sum",
        "num_args": 8,
        "kernel_dim": 2,
        "arg_sizes": arg_sizes,
        "actgravcomp_idx": name_to_idx[actgravcomp_name],
        "dof_jntid_idx": name_to_idx[dof_jntid_name],
        "spring_idx": name_to_idx[spring_name],
        "damper_idx": name_to_idx[damper_name],
        "gravcomp_idx": name_to_idx[gravcomp_name],
        "out_idx": name_to_idx[out_name],
    }


# ---------------------------------------------------------------------------
# Pass 12: RNE cacc (_cacc_world + _cacc_branch)
# ---------------------------------------------------------------------------


def _eligible_ik_pair_fuse(adj, options) -> bool:
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or (options.get("mode") or wp.config.mode or "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or _has_unsupported_param(adj)
    ):
        return False
    return True


def match_cacc_world(adj, options) -> dict | None:
    """Match 1D world-body acceleration init kernel (`_cacc_world`) structurally."""
    if adj.called_user_functions:
        return None
    if adj.kernel_dim != 1 or len(adj.args) != 2:
        if _eligible_ik_pair_fuse(adj, options):
            return _match_ik_pair_fuse_role(adj, options)
        return None
    if not _eligible_common(adj, options):
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    grav_name: str | None = None
    out_name: str | None = None
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_1d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 3)):
            if grav_name is not None:
                return None
            grav_name = arg.label
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 6)):
            if out_name is not None:
                return None
            out_name = arg.label
        else:
            return None
    if grav_name is None or out_name is None:
        return None

    body = _folded_body(adj)
    if body is None or len(body) != 2:
        return None

    w_var = _parse_tid1d(adj, body[0])
    if w_var is None:
        return None

    # Stmt 1: cacc_out[worldid, 0] = wp.spatial_vector(wp.vec3(0.0), -gravity[worldid % gravity.shape[0]])
    s1 = body[1]
    if not isinstance(s1, ast.Assign) or len(s1.targets) != 1:
        return None
    if _match_sub2d(s1.targets[0], {out_name}, lambda n: _is_name(n, w_var), lambda n: _is_int_const(n, 0)) != out_name:
        return None
    if not _is_wp_call(adj, s1.value, "spatial_vector") or len(s1.value.args) != 2:
        return None

    top_arg, bot_arg = s1.value.args
    if not _is_wp_call(adj, top_arg, "vec3"):
        return None
    if not (
        len(top_arg.args) == 0
        or (len(top_arg.args) == 1 and _is_float_const(top_arg.args[0], 0.0))
        or (len(top_arg.args) == 3 and all(_is_float_const(a, 0.0) for a in top_arg.args))
    ):
        return None

    if not (isinstance(bot_arg, ast.UnaryOp) and isinstance(bot_arg.op, ast.USub)):
        return None
    g_sub = bot_arg.operand
    if not (
        isinstance(g_sub, ast.Subscript)
        and _is_name(g_sub.value, grav_name)
        and isinstance(g_sub.slice, ast.BinOp)
        and isinstance(g_sub.slice.op, ast.Mod)
        and _is_name(g_sub.slice.left, w_var)
        and isinstance(g_sub.slice.right, ast.Subscript)
        and isinstance(g_sub.slice.right.value, ast.Attribute)
        and g_sub.slice.right.value.attr == "shape"
        and _is_name(g_sub.slice.right.value.value, grav_name)
        and _is_int_const(g_sub.slice.right.slice, 0)
    ):
        return None

    return {
        "role": "cacc_world",
        "num_args": 2,
        "kernel_dim": 1,
        "arg_sizes": arg_sizes,
        "gravity_idx": name_to_idx[grav_name],
        "out_idx": name_to_idx[out_name],
    }


def match_cacc_branch(adj, options) -> dict | None:
    """Match 2D branch acceleration sweep kernel (`_cacc_branch`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 2 or len(adj.args) != 11 or adj.called_user_functions:
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    name_to_idx: dict[str, int] = {}
    i32_1d: set[str] = set()
    f32_2d: set[str] = set()
    vec6_2d: set[str] = set()
    bool_names: set[str] = set()
    for i, arg in enumerate(adj.args):
        name_to_idx[arg.label] = i
        if _is_1d_array_of(arg.type, lambda dt: dt == int32):
            i32_1d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: dt == float32):
            f32_2d.add(arg.label)
        elif _is_2d_array_of(arg.type, lambda dt: _is_vec_f32(dt, 6)):
            vec6_2d.add(arg.label)
        elif _is_bool_scalar(arg.type):
            bool_names.add(arg.label)
        else:
            return None
    if len(i32_1d) != 5 or len(f32_2d) != 2 or len(vec6_2d) != 3 or len(bool_names) != 1:
        return None

    body = _folded_body(adj)
    if body is None or len(body) != 7:
        return None

    tid = _parse_tid2d(adj, body[0])
    if tid is None:
        return None
    w_var, br_var = tid

    # Stmt 1: start = body_branch_start[branchid]
    s1 = body[1]
    if not isinstance(s1, ast.Assign) or len(s1.targets) != 1 or not isinstance(s1.targets[0], ast.Name):
        return None
    start_var = s1.targets[0].id
    starts_name = _match_sub1d(s1.value, i32_1d, lambda n: _is_name(n, br_var))
    if starts_name is None:
        return None

    # Stmt 2: end = body_branch_start[branchid + 1]
    s2 = body[2]
    if not isinstance(s2, ast.Assign) or len(s2.targets) != 1 or not isinstance(s2.targets[0], ast.Name):
        return None
    end_var = s2.targets[0].id
    if (
        _match_sub1d(
            s2.value,
            {starts_name},
            lambda n: _is_add_pair(n, lambda x: _is_name(x, br_var), lambda x: _is_int_const(x, 1)),
        )
        != starts_name
    ):
        return None

    # Stmt 3: bodyid = body_branches[start]
    s3 = body[3]
    if not isinstance(s3, ast.Assign) or len(s3.targets) != 1 or not isinstance(s3.targets[0], ast.Name):
        return None
    b_var = s3.targets[0].id
    bodies_name = _match_sub1d(s3.value, i32_1d - {starts_name}, lambda n: _is_name(n, start_var))
    if bodies_name is None:
        return None

    # Stmt 4: pid = body_parentid[bodyid]
    s4 = body[4]
    if not isinstance(s4, ast.Assign) or len(s4.targets) != 1 or not isinstance(s4.targets[0], ast.Name):
        return None
    pid_var = s4.targets[0].id
    parents_name = _match_sub1d(s4.value, i32_1d - {starts_name, bodies_name}, lambda n: _is_name(n, b_var))
    if parents_name is None:
        return None

    # Stmt 5: local_cacc = cacc_out[worldid, pid]
    s5 = body[5]
    if not isinstance(s5, ast.Assign) or len(s5.targets) != 1 or not isinstance(s5.targets[0], ast.Name):
        return None
    acc_var = s5.targets[0].id
    out_name = _match_sub2d(s5.value, vec6_2d, lambda n: _is_name(n, w_var), lambda n: _is_name(n, pid_var))
    if out_name is None:
        return None

    # Stmt 6: for i in range(start, end): ... cacc_out[worldid, bodyid] = local_cacc
    s6 = body[6]
    if (
        not isinstance(s6, ast.For)
        or not isinstance(s6.target, ast.Name)
        or s6.orelse
        or not _is_range_call(adj, s6.iter)
        or len(s6.iter.args) != 2
        or not _is_name(s6.iter.args[0], start_var)
        or not _is_name(s6.iter.args[1], end_var)
        or len(s6.body) != 5
    ):
        return None

    # Verify the final statement of the loop stores local_cacc into cacc_out[worldid, bodyid],
    # and no other statement in the loop reads cacc_out, writes any array, returns, or uses atomics.
    last_loop = s6.body[-1]
    if not isinstance(last_loop, ast.Assign) or len(last_loop.targets) != 1 or not _is_name(last_loop.value, acc_var):
        return None
    if (
        _match_sub2d(last_loop.targets[0], {out_name}, lambda n: _is_name(n, w_var), lambda n: _is_name(n, b_var))
        != out_name
    ):
        return None

    for stmt in s6.body[:-1]:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Return):
                return None
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                return None
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and _is_name(node.value, out_name):
                return None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("atomic"):
                return None

    return {
        "role": "cacc_branch",
        "num_args": 11,
        "kernel_dim": 2,
        "arg_sizes": arg_sizes,
        "out_idx": name_to_idx[out_name],
        "out_label": out_name,
    }


def project_cacc_branch_world(adj, options, forward_body: str, forward_args: str) -> tuple[str, str, dict] | None:
    """Emit sibling kernel fusing `_cacc_world` into `_cacc_branch` (preserving exact body / spatial_rows)."""
    meta = match_cacc_branch(adj, options)
    if meta is None:
        return None

    tid_re = re.compile(r"\bbuiltin_tid2d\(\s*(var_\w+)\s*,\s*(var_\w+)\s*\);")
    tid_matches = list(tid_re.finditer(forward_body))
    if len(tid_matches) != 1:
        return None
    tid_m = tid_matches[0]
    v_w, v_br = tid_m.group(1), tid_m.group(2)

    out_arg = adj.args[meta["out_idx"]]
    out_var = out_arg.emit()
    reads = [
        var
        for var in adj.variables
        if is_reference(var.type)
        and var.ref_origin
        and var.ref_origin.root is out_arg
        and len(var.ref_origin.steps) == 1
        and var.ref_origin.steps[0].kind == "array"
    ]
    if len(reads) != 1:
        return None
    ptr = reads[0]
    row_var, col_var = ptr.ref_origin.steps[0].payload
    v_pid = col_var.emit()
    if row_var.emit() != v_w:
        return None

    load_re = re.compile(rf"([ \t]*)(var_\w+)\s*=\s*(wp::load\(\s*{re.escape(ptr.emit())}(?:\s*,[^;\n]*)?\));")
    load_matches = list(load_re.finditer(forward_body))
    if len(load_matches) != 1:
        return None
    load_m = load_matches[0]
    if load_m.start() <= tid_m.end():
        return None

    indent_str, v_dst, load_expr = load_m.group(1), load_m.group(2), load_m.group(3)
    world_init = (
        f"{tid_m.group(0)}\n"
        f"{indent_str}const wp::vec_t<3, wp::float32> wp_cacc_g = "
        f"wp_cacc_gravity[(wp_cacc_grav_n == 1) ? 0 : ({v_w} % wp_cacc_grav_n)];\n"
        f"{indent_str}const wp::vec_t<6, wp::float32> wp_cacc_w0("
        "wp::vec_t<3, wp::float32>(0.0f, 0.0f, 0.0f), -wp_cacc_g);\n"
        f"{indent_str}if ({v_br} == 0) {{\n"
        f"{indent_str}    wp::array_store({out_var}, {v_w}, 0, wp_cacc_w0);\n"
        f"{indent_str}}}"
    )
    load_repl = (
        f"{indent_str}if ({v_pid} == 0) {{\n"
        f"{indent_str}    {v_dst} = wp_cacc_w0;\n"
        f"{indent_str}}} else {{\n"
        f"{indent_str}    {v_dst} = {load_expr};\n"
        f"{indent_str}}}"
    )
    new_body = (
        forward_body[: tid_m.start()]
        + world_init
        + forward_body[tid_m.end() : load_m.start()]
        + load_repl
        + forward_body[load_m.end() :]
    )
    new_args = (
        f"{forward_args},\n"
        "    const wp::vec_t<3, wp::float32>* __restrict__ wp_cacc_gravity,\n"
        "    wp::int32 wp_cacc_grav_n"
    )
    return new_args, new_body, meta


# ---------------------------------------------------------------------------
# General gfx1201 Sibling Projections (O(N) Tree Accum, Wave32 Contact Scatter)
# ---------------------------------------------------------------------------


def _eligible_hip_no_struct_check(adj, options) -> bool:
    arch = str(options.get("output_arch", "")).partition(":")[0]
    enable_bwd = adj.builder.lto_enable_backward(adj) if adj.builder is not None else bool(options.get("enable_backward"))
    return not (
        arch != "gfx1201"
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or enable_bwd
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or (options.get("mode") or wp.config.mode or "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
    )


def _project_fk_accum_on(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit an O(N) wave32 LDS-coalesced sibling for 2D (batch, n_nodes) transform tree accumulation."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 2 or len(adj.args) != 6:
        return None
    for i in range(4):
        if not _is_1d_array_of(adj.args[i].type, lambda dt: dt == int32):
            return None
    for i in (4, 5):
        a_type = adj.args[i].type
        if not (
            is_array(a_type)
            and a_type.ndim == 2
            and getattr(a_type.dtype, "__name__", "") == "transformf"
        ):
            return None

    body = _folded_body(adj)
    if body is None or len(body) != 9:
        return None
    tid = _parse_tid2d(adj, body[0])
    if tid is None:
        return None
    p_var, j_var = tid

    a0, a1, a2, a3, a4, a5 = [arg.label for arg in adj.args]
    s1 = body[1]
    if not (
        isinstance(s1, ast.If)
        and not s1.orelse
        and len(s1.body) == 1
        and isinstance(s1.body[0], ast.Return)
        and isinstance(s1.test, ast.Compare)
        and len(s1.test.ops) == 1
        and isinstance(s1.test.ops[0], ast.Lt)
        and _is_int_const(s1.test.comparators[0], 0)
        and _match_sub1d(s1.test.left, {a3}, lambda n: _is_name(n, j_var)) == a3
    ):
        return None
    s2 = body[2]
    if not (isinstance(s2, ast.Assign) and len(s2.targets) == 1 and isinstance(s2.targets[0], ast.Name)):
        return None
    xw_var = s2.targets[0].id
    if _match_sub2d(s2.value, {a4}, lambda n: _is_name(n, p_var), lambda n: _is_name(n, j_var)) != a4:
        return None
    s3 = body[3]
    if not (isinstance(s3, ast.Assign) and len(s3.targets) == 1 and isinstance(s3.targets[0], ast.Name) and _is_name(s3.value, j_var)):
        return None
    root_var = s3.targets[0].id
    s4 = body[4]
    if not (isinstance(s4, ast.Assign) and len(s4.targets) == 1 and isinstance(s4.targets[0], ast.Name)):
        return None
    anc_var = s4.targets[0].id
    if _match_sub1d(s4.value, {a2}, lambda n: _is_name(n, root_var)) != a2:
        return None
    s5 = body[5]
    if not (
        isinstance(s5, ast.While)
        and not s5.orelse
        and len(s5.body) == 3
        and isinstance(s5.test, ast.Compare)
        and len(s5.test.ops) == 1
        and isinstance(s5.test.ops[0], ast.GtE)
        and _is_name(s5.test.left, anc_var)
        and _is_int_const(s5.test.comparators[0], 0)
    ):
        return None
    w0, w1, w2 = s5.body
    if not (
        isinstance(w0, ast.Assign)
        and len(w0.targets) == 1
        and _is_name(w0.targets[0], xw_var)
        and isinstance(w0.value, ast.BinOp)
        and isinstance(w0.value.op, ast.Mult)
        and _match_sub2d(w0.value.left, {a4}, lambda n: _is_name(n, p_var), lambda n: _is_name(n, anc_var)) == a4
        and _is_name(w0.value.right, xw_var)
        and isinstance(w1, ast.Assign)
        and len(w1.targets) == 1
        and _is_name(w1.targets[0], root_var)
        and _is_name(w1.value, anc_var)
        and isinstance(w2, ast.Assign)
        and len(w2.targets) == 1
        and _is_name(w2.targets[0], anc_var)
        and _match_sub1d(w2.value, {a2}, lambda n: _is_name(n, anc_var)) == a2
    ):
        return None
    s6 = body[6]
    if not (isinstance(s6, ast.Assign) and len(s6.targets) == 1 and isinstance(s6.targets[0], ast.Name)):
        return None
    par_var = s6.targets[0].id
    if _match_sub1d(s6.value, {a0}, lambda n: _is_name(n, root_var)) != a0:
        return None
    s7 = body[7]
    if not (
        isinstance(s7, ast.If)
        and not s7.orelse
        and len(s7.body) == 1
        and isinstance(s7.test, ast.Compare)
        and len(s7.test.ops) == 1
        and isinstance(s7.test.ops[0], ast.GtE)
        and _is_name(s7.test.left, par_var)
        and _is_int_const(s7.test.comparators[0], 0)
    ):
        return None
    s7b = s7.body[0]
    if not (
        isinstance(s7b, ast.Assign)
        and len(s7b.targets) == 1
        and _is_name(s7b.targets[0], xw_var)
        and isinstance(s7b.value, ast.BinOp)
        and isinstance(s7b.value.op, ast.Mult)
        and _match_sub2d(s7b.value.left, {a5}, lambda n: _is_name(n, p_var), lambda n: _is_name(n, par_var)) == a5
        and _is_name(s7b.value.right, xw_var)
    ):
        return None
    s8 = body[8]
    if not (
        isinstance(s8, ast.Assign)
        and len(s8.targets) == 1
        and _is_name(s8.value, xw_var)
        and _match_sub2d(
            s8.targets[0],
            {a5},
            lambda n: _is_name(n, p_var),
            lambda n: _match_sub1d(n, {a1}, lambda m: _is_name(m, j_var)) == a1,
        )
        == a5
    ):
        return None

    v_par, v_child, v_anc, v_art, v_xloc, v_bq = [f"var_{arg.label}" for arg in adj.args]
    code = f"""
extern "C" __launch_bounds__(32) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
    extern __shared__ float wp_fk_lds[];
    const int wp_n_batch = static_cast<int>(dim.shape[0]);
    const int wp_n_joints = static_cast<int>(dim.shape[1]);
    const int wp_lane = static_cast<int>(threadIdx.x & 31);
    const int wp_base_p = static_cast<int>(blockIdx.x) * 32;
    if (wp_base_p >= wp_n_batch)
        return;
    const int wp_p = wp_base_p + wp_lane;
    const bool wp_full_wave = (wp_base_p + 32 <= wp_n_batch);
    const bool wp_valid = (wp_p < wp_n_batch);

    const int wp_row_f = wp_n_joints * 7;
    const int wp_wave_f = 32 * wp_row_f;
    const float* __restrict__ wp_x_base = reinterpret_cast<const float*>(
        {v_xloc}.data + static_cast<size_t>(wp_base_p) * static_cast<size_t>(wp_n_joints)
    );
    if (wp_full_wave) {{
        if ((reinterpret_cast<size_t>(wp_x_base) & 15u) == 0u) {{
            const float4* __restrict__ wp_x4 = reinterpret_cast<const float4*>(wp_x_base);
            float4* __restrict__ wp_l4 = reinterpret_cast<float4*>(wp_fk_lds);
            const int wp_wave_v4 = wp_wave_f >> 2;
            #pragma unroll 4
            for (int idx = wp_lane; idx < wp_wave_v4; idx += 32)
                wp_l4[idx] = wp_x4[idx];
        }} else {{
            #pragma unroll 4
            for (int idx = wp_lane; idx < wp_wave_f; idx += 32)
                wp_fk_lds[idx] = wp_x_base[idx];
        }}
    }} else {{
        const int wp_rem_f = (wp_n_batch - wp_base_p) * wp_row_f;
        for (int idx = wp_lane; idx < wp_wave_f; idx += 32)
            wp_fk_lds[idx] = (idx < wp_rem_f) ? wp_x_base[idx] : 0.0f;
    }}
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");

    // Launch selects this sibling for <= 16 joints. All 32 lanes vote,
    // including lanes without an output world in the last block.
    const int wp_child0 = (wp_n_joints > 0) ? {v_child}.data[0] : 0;
    int wp_lane_ancestor = -2;  // -2 marks an inactive joint; -1 marks a root.
    int wp_lane_child = 0;
    bool wp_joint_topo = true;
    bool wp_joint_contig = true;
    if (wp_lane < wp_n_joints) {{
        if ({v_art}.data[wp_lane] < 0) {{
            wp_joint_contig = false;
        }} else {{
            const int anc = {v_anc}.data[wp_lane];
            wp_joint_topo = anc < wp_lane && (anc < 0 || {v_art}.data[anc] >= 0);
            wp_lane_ancestor = anc < 0 ? -1 : anc;
            wp_lane_child = {v_child}.data[wp_lane];
            wp_joint_contig = wp_lane_child == static_cast<long long>(wp_child0) + wp_lane;
        }}
    }}
    const bool wp_is_topo = __all(wp_joint_topo);
    const bool wp_all_contig = __all(wp_joint_contig);
    const bool wp_contig_child = wp_all_contig && wp_n_joints > 0 && wp_child0 >= 0
        && static_cast<long long>(wp_child0) + wp_n_joints <= {v_bq}.shape[1];
    const bool wp_contig_2d = (wp_contig_child && wp_child0 == 0 && {v_bq}.shape[1] == wp_n_joints);

    if (wp_is_topo) {{
        if (wp_valid) {{
            const int wp_off = wp_lane * wp_row_f;
            wp::transform_t<wp::float32> wp_prev;
            int wp_prev_j = -2;
            for (int j = 0; j < wp_n_joints; ++j) {{
                // A partial batch can mask the lane owning joint j. Use the
                // original metadata loads for that final wave.
                int anc;
                if (wp_full_wave) {{
                    anc = __builtin_amdgcn_readlane(wp_lane_ancestor, j);
                    if (anc == -2)
                        continue;
                }} else {{
                    if ({v_art}.data[j] < 0)
                        continue;
                    anc = {v_anc}.data[j];
                }}
                const float* __restrict__ xp = &wp_fk_lds[wp_off + j * 7];
                wp::transform_t<wp::float32> Xw(
                    wp::vec_t<3, wp::float32>(xp[0], xp[1], xp[2]),
                    wp::quat_t<wp::float32>(xp[3], xp[4], xp[5], xp[6])
                );
                if (anc >= 0) {{
                    if (anc == wp_prev_j) {{
                        Xw = wp::mul(wp_prev, Xw);
                    }} else {{
                        const float* __restrict__ ap = &wp_fk_lds[wp_off + anc * 7];
                        wp::transform_t<wp::float32> Xa(
                            wp::vec_t<3, wp::float32>(ap[0], ap[1], ap[2]),
                            wp::quat_t<wp::float32>(ap[3], ap[4], ap[5], ap[6])
                        );
                        Xw = wp::mul(Xa, Xw);
                    }}
                }} else {{
                    const int par = {v_par}.data[j];
                    if (par >= 0) {{
                        Xw = wp::mul(*wp::address({v_bq}, wp_p, par), Xw);
                    }}
                }}
                wp_prev = Xw;
                wp_prev_j = j;
                float* __restrict__ op = &wp_fk_lds[wp_off + j * 7];
                op[0] = Xw.p[0]; op[1] = Xw.p[1]; op[2] = Xw.p[2];
                op[3] = Xw.q.x;  op[4] = Xw.q.y;  op[5] = Xw.q.z;  op[6] = Xw.q.w;
                if (!wp_contig_child) {{
                    const int child = wp_full_wave ? __builtin_amdgcn_readlane(wp_lane_child, j) : {v_child}.data[j];
                    wp::array_store({v_bq}, wp_p, child, Xw);
                }}
            }}
        }}
        if (wp_contig_2d) {{
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            float* __restrict__ wp_bq_base = reinterpret_cast<float*>(
                {v_bq}.data + static_cast<size_t>(wp_base_p) * static_cast<size_t>(wp_n_joints)
            );
            if (wp_full_wave) {{
                if ((reinterpret_cast<size_t>(wp_bq_base) & 15u) == 0u) {{
                    float4* __restrict__ wp_b4 = reinterpret_cast<float4*>(wp_bq_base);
                    const float4* __restrict__ wp_l4 = reinterpret_cast<const float4*>(wp_fk_lds);
                    const int wp_wave_v4 = wp_wave_f >> 2;
                    #pragma unroll 4
                    for (int idx = wp_lane; idx < wp_wave_v4; idx += 32)
                        wp_b4[idx] = wp_l4[idx];
                }} else {{
                    #pragma unroll 4
                    for (int idx = wp_lane; idx < wp_wave_f; idx += 32)
                        wp_bq_base[idx] = wp_fk_lds[idx];
                }}
            }} else {{
                const int wp_rem_f = (wp_n_batch - wp_base_p) * wp_row_f;
                for (int idx = wp_lane; idx < wp_wave_f; idx += 32) {{
                    if (idx < wp_rem_f)
                        wp_bq_base[idx] = wp_fk_lds[idx];
                }}
            }}
        }} else if (wp_contig_child) {{
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            const int wp_n_rows = wp_full_wave ? 32 : (wp_n_batch - wp_base_p);
            const size_t wp_bq_row_stride = static_cast<size_t>({v_bq}.shape[1]);
            for (int r = 0; r < wp_n_rows; ++r) {{
                float* __restrict__ dst = reinterpret_cast<float*>(
                    {v_bq}.data + static_cast<size_t>(wp_base_p + r) * wp_bq_row_stride + static_cast<size_t>(wp_child0)
                );
                const float* __restrict__ src = &wp_fk_lds[r * wp_row_f];
                #pragma unroll 4
                for (int f = wp_lane; f < wp_row_f; f += 32)
                    dst[f] = src[f];
            }}
        }}
    }} else if (wp_valid) {{
        const int wp_off = wp_lane * wp_row_f;
        for (int j = 0; j < wp_n_joints; ++j) {{
            if ({v_art}.data[j] < 0)
                continue;
            const float* __restrict__ xp = &wp_fk_lds[wp_off + j * 7];
            wp::transform_t<wp::float32> Xw(
                wp::vec_t<3, wp::float32>(xp[0], xp[1], xp[2]),
                wp::quat_t<wp::float32>(xp[3], xp[4], xp[5], xp[6])
            );
            int root = j;
            int anc = {v_anc}.data[root];
            while (anc >= 0) {{
                const float* __restrict__ ap = &wp_fk_lds[wp_off + anc * 7];
                wp::transform_t<wp::float32> Xa(
                    wp::vec_t<3, wp::float32>(ap[0], ap[1], ap[2]),
                    wp::quat_t<wp::float32>(ap[3], ap[4], ap[5], ap[6])
                );
                Xw = wp::mul(Xa, Xw);
                root = anc;
                anc = {v_anc}.data[anc];
            }}
            const int par = {v_par}.data[root];
            if (par >= 0) {{
                Xw = wp::mul(*wp::address({v_bq}, wp_p, par), Xw);
            }}
            wp::array_store({v_bq}, wp_p, {v_child}.data[j], Xw);
        }}
    }}
}}
"""
    return code, {"role": "fk_accum_on", "num_args": 6, "kernel_dim": 2}


def _project_dual_body_contact_scatter_wave32(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a workgroup-early-exit + 3-step shfl_xor wave32-coalesced scatter sibling for dual-body contact solvers."""
    if not _eligible_hip_no_struct_check(adj, options) or adj.kernel_dim != 1 or options.get("block_dim") != 256:
        return None
    if "wp::atomic_add(" not in forward_body:
        return None

    # Structurally match the trailing dual-body scatter block:
    # if (v_inactive) { continue; }
    # <compute body_a, body_b>
    # if (v_ba >= 0) wp::atomic_add(deltas, v_ba, v_da);
    # if (v_bb >= 0) wp::atomic_add(deltas, v_bb, v_db);
    # if (v_invw_copy) {
    #   if (v_ba >= 0) wp::atomic_add(invw, v_ba, 1.0);
    #   if (v_bb >= 0) wp::atomic_add(invw, v_bb, 1.0);
    # }
    tail_re = re.compile(
        r"(?P<inact_if>[ \t]*if\s*\(\s*(?P<inact>var_\d+)\s*\)\s*\{\s*(?://[^\n]*\n\s*)?continue;\s*\})\s*\n"
        r"(?P<body_lookup>.*?)"
        r"[ \t]*var_\d+\s*=\s*\(\s*(?P<ba>var_\d+)\s*>=\s*var_\d+\s*\);\s*\n"
        r"[ \t]*if\s*\(\s*var_\d+\s*\)\s*\{\s*(?://[^\n]*\n\s*)?var_\d+\s*=\s*wp::atomic_add\(\s*(?P<deltas>var_\w+)\s*,\s*(?P=ba)\s*,\s*(?P<da>var_\d+)\s*\);\s*\}\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*\(\s*(?P<bb>var_\d+)\s*>=\s*var_\d+\s*\);\s*\n"
        r"[ \t]*if\s*\(\s*var_\d+\s*\)\s*\{\s*(?://[^\n]*\n\s*)?var_\d+\s*=\s*wp::atomic_add\(\s*(?P=deltas)\s*,\s*(?P=bb)\s*,\s*(?P<db>var_\d+)\s*\);\s*\}\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<iw_copy>var_\d+)\s*=\s*wp::copy\(\s*(?P<invw>var_\w+)\s*\);\s*\n"
        r"[ \t]*if\s*\(\s*(?P=iw_copy)\s*\)\s*\{\s*"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*\(\s*(?P=ba)\s*>=\s*var_\d+\s*\);\s*\n"
        r"[ \t]*if\s*\(\s*var_\d+\s*\)\s*\{\s*(?://[^\n]*\n\s*)?var_\d+\s*=\s*wp::atomic_add\(\s*(?P=invw)\s*,\s*(?P=ba)\s*,\s*(?P<w1>var_\d+)\s*\);\s*\}\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*\(\s*(?P=bb)\s*>=\s*var_\d+\s*\);\s*\n"
        r"[ \t]*if\s*\(\s*var_\d+\s*\)\s*\{\s*(?://[^\n]*\n\s*)?var_\d+\s*=\s*wp::atomic_add\(\s*(?P=invw)\s*,\s*(?P=bb)\s*,\s*(?P<w2>var_\d+)\s*\);\s*\}\s*\n"
        r"[ \t]*\}\s*$",
        re.DOTALL,
    )
    m = tail_re.search(forward_body)
    if not m:
        return None

    # Verify deltas is 1D vec6<float32> and invw is 1D float32, and find optional contact_count + contact_impulse args.
    arg_by_emit = {f"var_{a.label}": a for a in adj.args}
    deltas_arg = arg_by_emit.get(m.group("deltas"))
    invw_arg = arg_by_emit.get(m.group("invw"))
    if deltas_arg is None or invw_arg is None:
        return None
    if not (_is_1d_array_of(deltas_arg.type, lambda dt: _is_vec_f32(dt, 6)) and _is_1d_array_of(invw_arg.type, lambda dt: dt == float32)):
        return None
    # Verify w1 and w2 are const 1.0 floats.
    if (
        f"const wp::float32 {m.group('w1')} = 1.0;" not in forward_body
        or f"const wp::float32 {m.group('w2')} = 1.0;" not in forward_body
    ):
        return None

    # Workgroup early-exit when contact_count is present (handles both null and non-null contact_impulse).
    early_exit = ""
    if "var_contact_count" in arg_by_emit and "var_contact_impulse" in arg_by_emit:
        cc_arg = arg_by_emit["var_contact_count"]
        ci_arg = arg_by_emit["var_contact_impulse"]
        if _is_1d_array_of(cc_arg.type, lambda dt: dt == int32) and _is_1d_array_of(ci_arg.type, lambda dt: _is_vec_f32(dt, 6)):
            early_exit = (
                "    if (var_contact_count.data &&\n"
                "        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) >= static_cast<size_t>(var_contact_count.data[0])) {\n"
                "        const size_t _eidx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);\n"
                "        if (var_contact_impulse.data && _eidx < dim.size)\n"
                "            wp::array_store(var_contact_impulse, static_cast<wp::int32>(_eidx), wp::vec_t<6, wp::float32>(0.0f));\n"
                "        return;\n"
                "    }\n"
            )

    inact = m.group("inact")
    ba = m.group("ba")
    bb = m.group("bb")
    da = m.group("da")
    db = m.group("db")
    deltas = m.group("deltas")
    invw = m.group("invw")
    body_lookup = m.group("body_lookup")

    # Replace any remaining 'continue;' before the tail with nothing? Verify there are no other continues.
    prefix = forward_body[: m.start()]
    if "continue;" in prefix:
        return None

    # Split primal var declarations from forward body so we can guard valid threads cleanly while keeping waves converged.
    fwd_marker = "// forward\n"
    fm_idx = prefix.find(fwd_marker)
    if fm_idx < 0:
        return None
    decls = prefix[: fm_idx + len(fwd_marker)]
    exec_prefix = prefix[fm_idx + len(fwd_marker) :]

    scatter_block = f"""
        wp::int32 wp_ba = -1;
        wp::int32 wp_bb = -1;
        wp::vec_t<6, wp::float32> wp_da(0.0f);
        wp::vec_t<6, wp::float32> wp_db(0.0f);
        if (_idx < dim.size) {{
{exec_prefix}
            if (!{inact}) {{
{body_lookup}
                wp_ba = {ba};
                wp_bb = {bb};
                wp_da = {da};
                wp_db = {db};
            }}
        }}
        const bool wp_has_invw = static_cast<bool>({invw});
        const int wp_lane = static_cast<int>(threadIdx.x & 31);
        auto wp_wave_scatter = [&](wp::int32 b, wp::vec_t<6, wp::float32> d) {{
            float w = (b >= 0) ? 1.0f : 0.0f;
            #pragma unroll
            for (int mask = 1; mask <= 4; mask <<= 1) {{
                const int ob = __shfl_xor(b, mask, 32);
                const float od0 = __shfl_xor(d[0], mask, 32);
                const float od1 = __shfl_xor(d[1], mask, 32);
                const float od2 = __shfl_xor(d[2], mask, 32);
                const float od3 = __shfl_xor(d[3], mask, 32);
                const float od4 = __shfl_xor(d[4], mask, 32);
                const float od5 = __shfl_xor(d[5], mask, 32);
                const float ow  = __shfl_xor(w, mask, 32);
                if (b >= 0 && ob == b) {{
                    if ((wp_lane & mask) == 0) {{
                        d[0] += od0; d[1] += od1; d[2] += od2;
                        d[3] += od3; d[4] += od4; d[5] += od5;
                        w += ow;
                    }} else {{
                        b = -1;
                    }}
                }}
            }}
            if (b >= 0) {{
                wp::atomic_add({deltas}, b, d);
                if (wp_has_invw) {{
                    wp::atomic_add({invw}, b, w);
                }}
            }}
        }};
        wp_wave_scatter(wp_ba, wp_da);
        wp_wave_scatter(wp_bb, wp_db);
"""

    code = f"""
extern "C" __launch_bounds__(64) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
{early_exit}
    const size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
    if (static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) >= dim.size)
        return;
    {{
{decls}
{scatter_block}
    }}
}}
"""
    return code, {"role": "dual_body_contact_scatter_wave32", "num_args": len(adj.args), "kernel_dim": 1}


def _project_sap_broadphase_wave32(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a block_dim=64, AABB-first, shape1-cached, wave32-ballot-atomic sibling for SAP broadphase."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 1 or len(adj.args) != 23:
        return None
    if "binary_search_0(" not in forward_body or "_process_sap_work_package_0(" not in forward_body:
        return None
    # Verify argument types structurally (23 args matching SAP broadphase).
    args = adj.args
    if not (
        _is_1d_array_of(args[0].type, lambda dt: _is_vec_f32(dt, 3))
        and _is_1d_array_of(args[1].type, lambda dt: _is_vec_f32(dt, 3))
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[3].type, lambda dt: _is_vec_f32(dt, 3))
        and all(_is_1d_array_of(args[k].type, lambda dt: dt == int32) for k in range(4, 10))
        and all(_is_int32_scalar(args[k].type) for k in range(10, 14))
        and _is_bool_scalar(args[14].type)
        and _is_1d_array_of(args[15].type, lambda dt: type_is_vector(dt) and type_length(dt) == 2 and type_scalar_type(dt) == int32)
        and _is_int32_scalar(args[16].type)
        and _is_1d_array_of(args[17].type, lambda dt: dt == int32)
        and _is_1d_array_of(args[18].type, lambda dt: dt == int32)
        and _is_bool_scalar(args[19].type)
        and _is_1d_array_of(args[20].type, lambda dt: type_is_vector(dt) and type_length(dt) == 2 and type_scalar_type(dt) == int32)
        and _is_1d_array_of(args[21].type, lambda dt: dt == int32)
        and _is_int32_scalar(args[22].type)
    ):
        return None

    v = [f"var_{a.label}" for a in args]
    (
        v_lo, v_hi, v_gap, v_disp, v_cgrp, v_swld, v_wmap, v_wends,
        v_sidx, v_csum, v_wcnt, v_maxspw, v_nsweep, v_nregw, v_idmap,
        v_fpairs, v_nfpairs, v_sbody, v_bflags, v_incsk,
        v_cpair, v_ccnt, v_maxcp,
    ) = v

    code = f"""
extern "C" __launch_bounds__(128) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
    const int wp_total_intervals = {v_wcnt} * {v_maxspw};
    const int wp_total_work = {v_csum}.data[wp_total_intervals - 1];
    if (wp_total_work <= 0)
        return;

    const long long wp_n_waves = (static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x)) >> 5;
    const long long wp_wave_id = (static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) + static_cast<long long>(threadIdx.x)) >> 5;
    const int wp_lane = static_cast<int>(threadIdx.x & 31);
    const long long wp_raw_per_wave = (static_cast<long long>(wp_total_work) + wp_n_waves - 1ll) / wp_n_waves;
    const long long wp_per_wave = (wp_raw_per_wave + 31ll) & ~31ll;
    const long long wp_w_start64 = wp_wave_id * wp_per_wave;
    if (wp_w_start64 >= static_cast<long long>(wp_total_work))
        return;
    const int wp_w_start = static_cast<int>(wp_w_start64);
    const long long wp_w_end64 = wp_w_start64 + wp_per_wave;
    const int wp_w_end = (wp_w_end64 < static_cast<long long>(wp_total_work)) ? static_cast<int>(wp_w_end64) : wp_total_work;

    const bool wp_single_seg = ({v_nregw} == 0);
    const bool wp_has_gap = ({v_gap}.shape[0] > 0);
    const bool wp_has_disp = ({v_disp}.shape[0] > 0);
    const bool wp_fast_aabb = (!wp_has_disp);

    int wp_cached_flat = -1;
    int wp_cached_end_csum = -1;
    int wp_cached_world_id = 0;
    int wp_cached_i = 0;
    int wp_cached_wstart = 0;
    int wp_cached_num_shapes = 0;
    int wp_cached_j_base = 0;
    int wp_cached_s1 = -1;
    wp::vec_t<3, wp::float32> wp_lo1(0.0f);
    wp::vec_t<3, wp::float32> wp_hi1(0.0f);
    float wp_g1 = 0.0f;

    int flat_id = 0;
    if (wp_lane == 0) {{
        flat_id = binary_search_0({v_csum}, wp_w_start, 0, wp_total_intervals);
    }}
    flat_id = __shfl(flat_id, 0, 32);

    for (int workid = wp_w_start + wp_lane; workid < wp_w_end; workid += 32) {{
        if (workid >= wp_cached_end_csum) {{
            if ({v_csum}.data[flat_id] <= workid) {{
                if (flat_id + 1 < wp_total_intervals && {v_csum}.data[flat_id + 1] > workid) {{
                    flat_id += 1;
                }} else {{
                    flat_id = binary_search_0({v_csum}, workid, flat_id + 1, wp_total_intervals);
                }}
            }}
            wp_cached_end_csum = {v_csum}.data[flat_id];
            if (flat_id != wp_cached_flat) {{
                wp_cached_flat = flat_id;
                const int prev_csum = (flat_id > 0) ? {v_csum}.data[flat_id - 1] : 0;
                wp_cached_j_base = flat_id + 1 - prev_csum;
                int world_id = 0;
                int i = flat_id;
                int wstart = 0;
                if (!wp_single_seg) {{
                    world_id = flat_id / {v_maxspw};
                    i = flat_id - world_id * {v_maxspw};
                    if (world_id > 0)
                        wstart = {v_wends}.data[world_id - 1];
                }}
                const int wend = {v_wends}.data[world_id];
                wp_cached_world_id = world_id;
                wp_cached_i = i;
                wp_cached_wstart = wstart;
                wp_cached_num_shapes = wend - wstart;
                wp_cached_s1 = -1;
                if (i < wp_cached_num_shapes) {{
                    const int ls1 = {v_sidx}.data[world_id * {v_maxspw} + i];
                    if (ls1 >= 0) {{
                        const int s1 = {v_idmap} ? ls1 : {v_wmap}.data[wstart + ls1];
                        wp_cached_s1 = s1;
                        if (wp_fast_aabb) {{
                            wp_g1 = wp_has_gap ? {v_gap}.data[s1] : 0.0f;
                            const wp::vec_t<3, wp::float32> l1 = {v_lo}.data[s1];
                            const wp::vec_t<3, wp::float32> h1 = {v_hi}.data[s1];
                            wp_lo1 = wp::vec_t<3, wp::float32>(l1[0] - wp_g1, l1[1] - wp_g1, l1[2] - wp_g1);
                            wp_hi1 = wp::vec_t<3, wp::float32>(h1[0] + wp_g1, h1[1] + wp_g1, h1[2] + wp_g1);
                        }}
                    }}
                }}
            }}
        }}

        bool wp_emit = false;
        int wp_out_s1 = 0;
        int wp_out_s2 = 0;

        if (wp_cached_s1 >= 0) {{
            int j = wp_cached_j_base + workid;
            if (!wp_single_seg)
                j = j % {v_maxspw};
            if (j < wp_cached_num_shapes && wp_cached_i < j) {{
                const int ls2 = {v_sidx}.data[wp_cached_world_id * {v_maxspw} + j];
                if (ls2 >= 0) {{
                    const int s2_tmp = {v_idmap} ? ls2 : {v_wmap}.data[wp_cached_wstart + ls2];
                    const int s1_tmp = wp_cached_s1;
                    if (s1_tmp != s2_tmp) {{
                        bool aabb_ok = true;
                        if (wp_fast_aabb) {{
                            const float g2 = wp_has_gap ? {v_gap}.data[s2_tmp] : 0.0f;
                            const float* __restrict__ lo2p = reinterpret_cast<const float*>(&{v_lo}.data[s2_tmp]);
                            const float* __restrict__ hi2p = reinterpret_cast<const float*>(&{v_hi}.data[s2_tmp]);
                            aabb_ok = (wp_lo1[1] <= hi2p[1] + g2 && wp_hi1[1] >= lo2p[1] - g2);
                            if (aabb_ok)
                                aabb_ok = (wp_lo1[2] <= hi2p[2] + g2 && wp_hi1[2] >= lo2p[2] - g2);
                            if (aabb_ok)
                                aabb_ok = (wp_lo1[0] <= hi2p[0] + g2 && wp_hi1[0] >= lo2p[0] - g2);
                        }}
                        if (aabb_ok) {{
                            const int shape1 = (s1_tmp < s2_tmp) ? s1_tmp : s2_tmp;
                            const int shape2 = (s1_tmp < s2_tmp) ? s2_tmp : s1_tmp;
                            const int cg1 = {v_cgrp}.data[shape1];
                            const int cg2 = {v_cgrp}.data[shape2];
                            bool proc_pair = false;
                            if (wp_single_seg) {{
                                proc_pair = test_group_pair_0(cg1, cg2);
                            }} else {{
                                const int w1 = {v_swld}.data[shape1];
                                const int w2 = {v_swld}.data[shape2];
                                const bool is_m1 = (wp_cached_world_id >= {v_nregw});
                                if (!(w1 == -1 && w2 == -1 && !is_m1))
                                    proc_pair = test_world_and_group_pair_0(w1, w2, cg1, cg2);
                            }}
                            if (proc_pair
                                && !is_shape_pair_same_body_filtered_0(shape1, shape2, {v_sbody})
                                && !is_shape_pair_immovable_filtered_0(shape1, shape2, {v_sbody}, {v_bflags}, {v_incsk})) {{
                                const wp::vec_t<2, wp::int32> pair(shape1, shape2);
                                if ({v_nfpairs} == 0 || !is_pair_excluded_0(pair, {v_fpairs}, {v_nfpairs})) {{
                                    if (!wp_fast_aabb) {{
                                        const float g1 = wp_has_gap ? {v_gap}.data[shape1] : 0.0f;
                                        const float g2 = wp_has_gap ? {v_gap}.data[shape2] : 0.0f;
                                        aabb_ok = check_aabb_overlap_moving_0(shape1, shape2, {v_lo}, {v_hi}, g1, g2, {v_disp});
                                    }}
                                    if (aabb_ok) {{
                                        wp_emit = true;
                                        wp_out_s1 = shape1;
                                        wp_out_s2 = shape2;
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
            }}
        }}

        if (wp_emit) {{
            const unsigned long long wp_mask = __ballot(true);
            const int wp_cnt = __popcll(wp_mask);
            const int wp_leader = __ffsll(wp_mask) - 1;
            const int wp_rank = __popcll(wp_mask & ((1ull << wp_lane) - 1ull));
            int wp_base = 0;
            if (wp_lane == wp_leader) {{
                wp_base = ::atomicAdd({v_ccnt}.data, wp_cnt);
            }}
            wp_base = __shfl(wp_base, wp_leader, 32);
            const int wp_pairid = wp_base + wp_rank;
            if (wp_pairid < {v_maxcp}) {{
                wp::array_store({v_cpair}, wp_pairid, wp::vec_t<2, wp::int32>(wp_out_s1, wp_out_s2));
            }}
        }}
    }}
}}
"""
    return code, {"role": "sap_broadphase_wave32", "num_args": 23, "kernel_dim": 1}


def _match_ik_pair_fuse_role(adj, options) -> dict | None:
    """Structurally tag consecutive 3-row position/rotation Jacobian and residual kernels for pair fusion."""
    args = adj.args
    nargs = len(args)

    # 1. Position analytic Jacobian: 2D (batch, n_dofs), 9 args:
    # (link_index: int32, link_offset: vec3, affects_dof: uint8[D], body_q: transform[B,M],
    #  joint_S_s: vec6[B,D], start_idx: int32, n_dofs: int32, weight: float32, jacobian: float32[B,R,D])
    if (
        adj.kernel_dim == 2
        and nargs == 9
        and _is_int32_scalar(args[0].type)
        and _is_vec_f32(args[1].type, 3)
        and _is_1d_array_of(args[2].type, lambda dt: getattr(dt, "__name__", "") == "uint8")
        and is_array(args[3].type) and args[3].type.ndim == 2 and getattr(args[3].type.dtype, "__name__", "") == "transformf"
        and _is_2d_array_of(args[4].type, lambda dt: _is_vec_f32(dt, 6))
        and _is_int32_scalar(args[5].type)
        and _is_int32_scalar(args[6].type)
        and args[7].type in (float32, builtins.float)
        and is_array(args[8].type) and args[8].type.ndim == 3 and args[8].type.dtype == float32
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 13 and _parse_tid2d(adj, body[0]) is not None:
            p_var, d_var = _parse_tid2d(adj, body[0])
            a5, a8 = args[5].label, args[8].label
            ok = True
            for k in range(3):
                sk = body[10 + k]
                if not (isinstance(sk, ast.Assign) and len(sk.targets) == 1 and isinstance(sk.targets[0], ast.Subscript)):
                    ok = False
                    break
                tgt = sk.targets[0]
                if not (
                    _is_name(tgt.value, a8)
                    and isinstance(tgt.slice, ast.Tuple)
                    and len(tgt.slice.elts) == 3
                    and _is_name(tgt.slice.elts[0], p_var)
                    and _is_add_pair(tgt.slice.elts[1], lambda n: _is_name(n, a5), lambda n, _k=k: _is_int_const(n, _k))
                    and _is_name(tgt.slice.elts[2], d_var)
                ):
                    ok = False
                    break
            if ok:
                return {"role": "ik_pos_jac", "num_args": 9, "kernel_dim": 2}

    # 2. Rotation analytic Jacobian: 2D (batch, n_dofs), 6 args:
    # (affects_dof: uint8[D], joint_S_s: vec6[B,D], start_idx: int32, n_dofs: int32, weight: float32, jacobian: float32[B,R,D])
    if (
        adj.kernel_dim == 2
        and nargs == 6
        and _is_1d_array_of(args[0].type, lambda dt: getattr(dt, "__name__", "") == "uint8")
        and _is_2d_array_of(args[1].type, lambda dt: _is_vec_f32(dt, 6))
        and _is_int32_scalar(args[2].type)
        and _is_int32_scalar(args[3].type)
        and args[4].type in (float32, builtins.float)
        and is_array(args[5].type) and args[5].type.ndim == 3 and args[5].type.dtype == float32
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 7 and _parse_tid2d(adj, body[0]) is not None:
            p_var, d_var = _parse_tid2d(adj, body[0])
            a2, a5 = args[2].label, args[5].label
            ok = True
            for k in range(3):
                sk = body[4 + k]
                if not (isinstance(sk, ast.Assign) and len(sk.targets) == 1 and isinstance(sk.targets[0], ast.Subscript)):
                    ok = False
                    break
                tgt = sk.targets[0]
                if not (
                    _is_name(tgt.value, a5)
                    and isinstance(tgt.slice, ast.Tuple)
                    and len(tgt.slice.elts) == 3
                    and _is_name(tgt.slice.elts[0], p_var)
                    and _is_add_pair(tgt.slice.elts[1], lambda n: _is_name(n, a2), lambda n, _k=k: _is_int_const(n, _k))
                    and _is_name(tgt.slice.elts[2], d_var)
                ):
                    ok = False
                    break
            if ok:
                return {"role": "ik_rot_jac", "num_args": 6, "kernel_dim": 2}

    # 3. Position residuals: 1D (batch,), 8 args:
    # (body_q: transform[B,M], target_pos: vec3[P], link_index: int32, link_offset: vec3,
    #  start_idx: int32, weight: float32, problem_idx_map: int32[B], residuals: float32[B,R])
    if (
        adj.kernel_dim == 1
        and nargs == 8
        and is_array(args[0].type) and args[0].type.ndim == 2 and getattr(args[0].type.dtype, "__name__", "") == "transformf"
        and _is_1d_array_of(args[1].type, lambda dt: _is_vec_f32(dt, 3))
        and _is_int32_scalar(args[2].type)
        and _is_vec_f32(args[3].type, 3)
        and _is_int32_scalar(args[4].type)
        and args[5].type in (float32, builtins.float)
        and _is_1d_array_of(args[6].type, lambda dt: dt == int32)
        and _is_2d_array_of(args[7].type, lambda dt: dt == float32)
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 8 and _parse_tid1d(adj, body[0]) is not None:
            r_var = _parse_tid1d(adj, body[0])
            a4, a7 = args[4].label, args[7].label
            ok = True
            for k in range(3):
                sk = body[5 + k]
                if not (
                    isinstance(sk, ast.Assign)
                    and len(sk.targets) == 1
                    and _match_sub2d(
                        sk.targets[0],
                        {a7},
                        lambda n: _is_name(n, r_var),
                        lambda n, _k=k: _is_add_pair(n, lambda x: _is_name(x, a4), lambda x: _is_int_const(x, _k)),
                    ) == a7
                ):
                    ok = False
                    break
            if ok:
                return {"role": "ik_pos_res", "num_args": 8, "kernel_dim": 1}

    # 4. Rotation residuals: 1D (batch,), 9 args:
    # (body_q: transform[B,M], target_rot: vec4[P], link_index: int32, link_offset_rot: quat,
    #  canonicalize: bool, start_idx: int32, weight: float32, problem_idx_map: int32[B], residuals: float32[B,R])
    if (
        adj.kernel_dim == 1
        and nargs == 9
        and is_array(args[0].type) and args[0].type.ndim == 2 and getattr(args[0].type.dtype, "__name__", "") == "transformf"
        and _is_1d_array_of(args[1].type, lambda dt: _is_vec_f32(dt, 4))
        and _is_int32_scalar(args[2].type)
        and getattr(args[3].type, "__name__", "") == "quatf"
        and _is_bool_scalar(args[4].type)
        and _is_int32_scalar(args[5].type)
        and args[6].type in (float32, builtins.float)
        and _is_1d_array_of(args[7].type, lambda dt: dt == int32)
        and _is_2d_array_of(args[8].type, lambda dt: dt == float32)
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 17 and _parse_tid1d(adj, body[0]) is not None:
            r_var = _parse_tid1d(adj, body[0])
            a5, a8 = args[5].label, args[8].label
            ok = True
            for k in range(3):
                sk = body[14 + k]
                if not (
                    isinstance(sk, ast.Assign)
                    and len(sk.targets) == 1
                    and _match_sub2d(
                        sk.targets[0],
                        {a8},
                        lambda n: _is_name(n, r_var),
                        lambda n, _k=k: _is_add_pair(n, lambda x: _is_name(x, a5), lambda x: _is_int_const(x, _k)),
                    ) == a8
                ):
                    ok = False
                    break
            if ok:
                return {"role": "ik_rot_res", "num_args": 9, "kernel_dim": 1}

    # 5. Limit analytic Jacobian: 2D (batch, n_dofs), 8 args:
    # (joint_q: float32[B,C], limit_lower: float32[D], limit_upper: float32[D], dof_to_coord: int32[D],
    #  n_dofs: int32, start_idx: int32, weight: float32, jacobian: float32[B,R,D])
    if (
        adj.kernel_dim == 2
        and nargs == 8
        and _is_2d_array_of(args[0].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[1].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[3].type, lambda dt: dt == int32)
        and _is_int32_scalar(args[4].type)
        and _is_int32_scalar(args[5].type)
        and args[6].type in (float32, builtins.float)
        and is_array(args[7].type) and args[7].type.ndim == 3 and args[7].type.dtype == float32
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 10 and _parse_tid2d(adj, body[0]) is not None:
            p_var, d_var = _parse_tid2d(adj, body[0])
            a5, a7 = args[5].label, args[7].label
            s9 = body[9]
            if (
                isinstance(s9, ast.Assign)
                and len(s9.targets) == 1
                and isinstance(s9.targets[0], ast.Subscript)
                and _is_name(s9.targets[0].value, a7)
                and isinstance(s9.targets[0].slice, ast.Tuple)
                and len(s9.targets[0].slice.elts) == 3
                and _is_name(s9.targets[0].slice.elts[0], p_var)
                and _is_add_pair(s9.targets[0].slice.elts[1], lambda n: _is_name(n, a5), lambda n: _is_name(n, d_var))
                and _is_name(s9.targets[0].slice.elts[2], d_var)
            ):
                return {"role": "ik_limit_jac", "num_args": 8, "kernel_dim": 2}

    # 6. Limit residuals: 2D (batch, n_dofs), 8 args:
    # (joint_q: float32[B,C], limit_lower: float32[D], limit_upper: float32[D], dof_to_coord: int32[D],
    #  n_dofs: int32, weight: float32, start_idx: int32, residuals: float32[B,R])
    if (
        adj.kernel_dim == 2
        and nargs == 8
        and _is_2d_array_of(args[0].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[1].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[3].type, lambda dt: dt == int32)
        and _is_int32_scalar(args[4].type)
        and args[5].type in (float32, builtins.float)
        and _is_int32_scalar(args[6].type)
        and _is_2d_array_of(args[7].type, lambda dt: dt == float32)
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 9 and _parse_tid2d(adj, body[0]) is not None:
            p_var, d_var = _parse_tid2d(adj, body[0])
            a6, a7 = args[6].label, args[7].label
            s8 = body[8]
            if (
                isinstance(s8, ast.Assign)
                and len(s8.targets) == 1
                and _match_sub2d(
                    s8.targets[0],
                    {a7},
                    lambda n: _is_name(n, p_var),
                    lambda n: _is_add_pair(n, lambda x: _is_name(x, a6), lambda x: _is_name(x, d_var)),
                ) == a7
            ):
                return {"role": "ik_limit_res", "num_args": 8, "kernel_dim": 2}

    # 7. Sum-of-squares cost reduction: 1D (batch,), 3 args:
    # (residuals: float32[B,R], num_residuals: int32, costs: float32[B])
    if (
        adj.kernel_dim == 1
        and nargs == 3
        and _is_2d_array_of(args[0].type, lambda dt: dt == float32)
        and _is_int32_scalar(args[1].type)
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 4 and _parse_tid1d(adj, body[0]) is not None:
            p_var = _parse_tid1d(adj, body[0])
            a0, a1, a2 = args[0].label, args[1].label, args[2].label
            s1, s2, s3 = body[1], body[2], body[3]
            if (
                isinstance(s1, ast.Assign)
                and len(s1.targets) == 1
                and isinstance(s1.targets[0], ast.Name)
                and _is_float_const_or_cast(adj, s1.value, 0.0)
                and isinstance(s2, ast.For)
                and not s2.orelse
                and isinstance(s2.target, ast.Name)
                and _is_range_call(adj, s2.iter)
                and len(s2.iter.args) == 1
                and _is_name(s2.iter.args[0], a1)
                and len(s2.body) == 2
                and isinstance(s3, ast.Assign)
                and len(s3.targets) == 1
                and _match_sub1d(s3.targets[0], {a2}, lambda n: _is_name(n, p_var)) == a2
                and _is_name(s3.value, s1.targets[0].id)
            ):
                return {"role": "ik_compute_costs", "num_args": 3, "kernel_dim": 1}

    # 8. LM accept/reject: 1D (batch,), 5 args:
    # (cost_curr: f32[B], cost_prop: f32[B], pred_red: f32[B], rho_min: f32, accept: i32[B])
    if (
        adj.kernel_dim == 1
        and nargs == 5
        and _is_1d_array_of(args[0].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[1].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
        and _is_float32_scalar(args[3].type)
        and _is_1d_array_of(args[4].type, lambda dt: dt == int32)
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 3 and _parse_tid1d(adj, body[0]) is not None:
            p_var = _parse_tid1d(adj, body[0])
            a0, a1, a2, a3, a4 = (args[i].label for i in range(5))
            s1, s2 = body[1], body[2]
            if (
                isinstance(s1, ast.Assign)
                and len(s1.targets) == 1
                and isinstance(s1.targets[0], ast.Name)
                and isinstance(s1.value, ast.BinOp)
                and isinstance(s1.value.op, ast.Div)
                and isinstance(s1.value.left, ast.BinOp)
                and isinstance(s1.value.left.op, ast.Sub)
                and _match_sub1d(s1.value.left.left, {a0}, lambda n: _is_name(n, p_var)) == a0
                and _match_sub1d(s1.value.left.right, {a1}, lambda n: _is_name(n, p_var)) == a1
                and isinstance(s1.value.right, ast.BinOp)
                and isinstance(s1.value.right.op, ast.Add)
                and _match_sub1d(s1.value.right.left, {a2}, lambda n: _is_name(n, p_var)) == a2
                and _is_float_const_or_cast(adj, s1.value.right.right, 1.0e-8)
                and isinstance(s2, ast.Assign)
                and len(s2.targets) == 1
                and _match_sub1d(s2.targets[0], {a4}, lambda n: _is_name(n, p_var)) == a4
                and isinstance(s2.value, ast.IfExp)
                and isinstance(s2.value.test, ast.Compare)
                and len(s2.value.test.ops) == 1
                and isinstance(s2.value.test.ops[0], ast.GtE)
                and _is_name(s2.value.test.left, s1.targets[0].id)
                and _is_name(s2.value.test.comparators[0], a3)
            ):
                return {"role": "ik_accept_reject", "num_args": 5, "kernel_dim": 1}

    # 9. LM state update: 1D (batch,), 13 args:
    # (q_prop: f32[B,C], res_prop: f32[B,R], costs_prop: f32[B], accept: i32[B],
    #  n_coords: i32, num_res: i32, lam_fac: f32, lam_min: f32, lam_max: f32,
    #  q_curr: f32[B,C], res_curr: f32[B,R], costs: f32[B], lam: f32[B])
    if (
        adj.kernel_dim == 1
        and nargs == 13
        and _is_2d_array_of(args[0].type, lambda dt: dt == float32)
        and _is_2d_array_of(args[1].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[3].type, lambda dt: dt == int32)
        and _is_int32_scalar(args[4].type)
        and _is_int32_scalar(args[5].type)
        and _is_float32_scalar(args[6].type)
        and _is_float32_scalar(args[7].type)
        and _is_float32_scalar(args[8].type)
        and _is_2d_array_of(args[9].type, lambda dt: dt == float32)
        and _is_2d_array_of(args[10].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[11].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[12].type, lambda dt: dt == float32)
    ):
        body = _folded_body(adj)
        if body is not None and len(body) == 2 and _parse_tid1d(adj, body[0]) is not None:
            p_var = _parse_tid1d(adj, body[0])
            a3, a4, a5, a11, a12 = args[3].label, args[4].label, args[5].label, args[11].label, args[12].label
            s1 = body[1]
            if (
                isinstance(s1, ast.If)
                and isinstance(s1.test, ast.Compare)
                and len(s1.test.ops) == 1
                and isinstance(s1.test.ops[0], ast.Eq)
                and _match_sub1d(s1.test.left, {a3}, lambda n: _is_name(n, p_var)) == a3
                and len(s1.body) == 4
                and isinstance(s1.body[0], ast.For)
                and _is_range_call(adj, s1.body[0].iter)
                and len(s1.body[0].iter.args) == 1
                and _is_name(s1.body[0].iter.args[0], a4)
                and isinstance(s1.body[1], ast.For)
                and _is_range_call(adj, s1.body[1].iter)
                and len(s1.body[1].iter.args) == 1
                and _is_name(s1.body[1].iter.args[0], a5)
                and isinstance(s1.body[2], ast.Assign)
                and _match_sub1d(s1.body[2].targets[0], {a11}, lambda n: _is_name(n, p_var)) == a11
                and isinstance(s1.body[3], ast.Assign)
                and _match_sub1d(s1.body[3].targets[0], {a12}, lambda n: _is_name(n, p_var)) == a12
                and len(s1.orelse) == 2
                and isinstance(s1.orelse[1], ast.Assign)
                and _match_sub1d(s1.orelse[1].targets[0], {a12}, lambda n: _is_name(n, p_var)) == a12
            ):
                return {"role": "ik_update_lm_state", "num_args": 13, "kernel_dim": 1}

    return None


def _project_dense_gemm_batched_block(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a block-parallel sibling for batched 1D dense GEMM kernels (`dense_gemm` per batch)."""
    if not _eligible_forward_sibling(adj, options) or adj.kernel_dim != 1 or len(adj.args) != 11:
        return None
    if "dense_gemm_0(" not in forward_body:
        return None
    args = adj.args
    if not (
        _is_1d_array_of(args[0].type, lambda dt: dt == int32)
        and _is_1d_array_of(args[1].type, lambda dt: dt == int32)
        and _is_1d_array_of(args[2].type, lambda dt: dt == int32)
        and _is_bool_scalar(args[3].type)
        and _is_bool_scalar(args[4].type)
        and _is_1d_array_of(args[5].type, lambda dt: dt == int32)
        and _is_1d_array_of(args[6].type, lambda dt: dt == int32)
        and _is_1d_array_of(args[7].type, lambda dt: dt == int32)
        and _is_1d_array_of(args[8].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[9].type, lambda dt: dt == float32)
        and _is_1d_array_of(args[10].type, lambda dt: dt == float32)
    ):
        return None

    v_m, v_n, v_p, v_tA, v_tB, v_As, v_Bs, v_Cs, v_A, v_B, v_C = [f"var_{a.label}" for a in args]

    code = f"""
extern "C" __launch_bounds__(256) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
    const wp::int32 wp_nbatch = static_cast<wp::int32>(dim.size);
    if (wp_nbatch <= 0)
        return;
    const wp::int32 wp_bpb = static_cast<wp::int32>(gridDim.x) / wp_nbatch;
    if (wp_bpb <= 0)
        return;
    const wp::int32 wp_batch = static_cast<wp::int32>(blockIdx.x) / wp_bpb;
    if (wp_batch >= wp_nbatch)
        return;
    const wp::int32 wp_sub_blk = static_cast<wp::int32>(blockIdx.x) - wp_batch * wp_bpb;
    const wp::int32 wp_tid = wp_sub_blk * static_cast<wp::int32>(blockDim.x) + static_cast<wp::int32>(threadIdx.x);
    const wp::int32 wp_stride = wp_bpb * static_cast<wp::int32>(blockDim.x);

    const wp::int32 wp_m = {v_m}.data[wp_batch];
    const wp::int32 wp_n = {v_n}.data[wp_batch];
    const wp::int32 wp_p = {v_p}.data[wp_batch];
    const wp::int32 wp_total = wp_m * wp_n;
    if (wp_tid >= wp_total || wp_n <= 0 || wp_m <= 0)
        return;

    const float* __restrict__ wp_A = {v_A}.data + {v_As}.data[wp_batch];
    const float* __restrict__ wp_B = {v_B}.data + {v_Bs}.data[wp_batch];
    float* __restrict__ wp_C = {v_C}.data + {v_Cs}.data[wp_batch];
    const bool wp_tA = {v_tA};
    const bool wp_tB = {v_tB};

    for (wp::int32 wp_out = wp_tid; wp_out < wp_total; wp_out += wp_stride) {{
        const wp::int32 wp_i = wp_out / wp_n;
        const wp::int32 wp_j = wp_out - wp_i * wp_n;
        float wp_sum = 0.0f;
        if (!wp_tA && !wp_tB) {{
            const float* __restrict__ a_row = wp_A + wp_i * wp_p;
            for (wp::int32 wp_k = 0; wp_k < wp_p; ++wp_k)
                wp_sum += a_row[wp_k] * wp_B[wp_k * wp_n + wp_j];
        }} else if (wp_tA && !wp_tB) {{
            for (wp::int32 wp_k = 0; wp_k < wp_p; ++wp_k)
                wp_sum += wp_A[wp_k * wp_m + wp_i] * wp_B[wp_k * wp_n + wp_j];
        }} else if (!wp_tA && wp_tB) {{
            const float* __restrict__ a_row = wp_A + wp_i * wp_p;
            const float* __restrict__ b_row = wp_B + wp_j * wp_p;
            for (wp::int32 wp_k = 0; wp_k < wp_p; ++wp_k)
                wp_sum += a_row[wp_k] * b_row[wp_k];
        }} else {{
            const float* __restrict__ b_row = wp_B + wp_j * wp_p;
            for (wp::int32 wp_k = 0; wp_k < wp_p; ++wp_k)
                wp_sum += wp_A[wp_k * wp_m + wp_i] * b_row[wp_k];
        }}
        wp_C[wp_out] = wp_sum;
    }}
}}
"""
    return code, {"role": "dense_gemm_batched_block", "num_args": 11, "kernel_dim": 1}


def _project_active_count_prefix_bd64(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a block_dim=64 sibling with workgroup early-exit for 1D active-count-prefix loops.

    Matches 1D kernels that load a device-side active count `count = min(max_arg, count_arr[0])`,
    start at `idx = wp.tid()`, and loop `while idx < count:`. Launching with block_dim=64
    instead of 256 spreads small active prefixes (e.g. 2K-5K items) across 4x more CUs while
    inactive workgroups exit on a single scalar check before entering the body.
    """
    if not _eligible_forward_sibling(adj, options, allow_structs=True) or adj.kernel_dim != 1:
        return None
    if int(options.get("block_dim", 256) or 256) != 256:
        return None
    if "builtin_block_dim(" in forward_body or "wp::tile" in forward_body or "__syncthreads" in forward_body:
        return None

    m = re.search(
        r"var_\d+\s*=\s*wp::address\(\s*(?P<cnt_arr>var_\w+)\s*,\s*(?P<zvar>var_\d+)\s*\);\s*\n"
        r"\s*(?P<ld>var_\d+)\s*=\s*wp::load\(\s*var_\d+\s*,\s*(?P=cnt_arr)\s*,\s*var_\d+\s*\);\s*\n"
        r"\s*(?P<cnt>var_\d+)\s*=\s*wp::min\(\s*(?P<max_arg>var_\w+)\s*,\s*(?P=ld)\s*\);\s*\n"
        r"(?:\s*//[^\n]*\n)*"
        r"\s*(?P<tid>var_\d+)\s*=\s*builtin_tid1d\(\);\s*\n"
        r"(?:\s*//[^\n]*\n)*"
        r"\s*start_while_0:;\s*\n"
        r"\s*(?P<cond>var_\d+)\s*=\s*\(\s*(?P=tid)\s*<\s*(?P=cnt)\s*\);\s*\n"
        r"\s*if\s*\(\s*\(\s*(?P=cond)\s*\)\s*==\s*false\s*\)\s*goto\s+end_while_0;",
        forward_body,
    )
    if not m:
        return None

    zvar = m.group("zvar")
    if f"const wp::int32 {zvar} = 0;" not in forward_body:
        return None

    arg_by_emit = {f"var_{a.label}": a for a in adj.args}
    cnt_arr_name = m.group("cnt_arr")
    max_arg_name = m.group("max_arg")
    cnt_arg = arg_by_emit.get(cnt_arr_name)
    max_arg = arg_by_emit.get(max_arg_name)
    if cnt_arg is None or max_arg is None:
        return None
    if not (_is_1d_array_of(cnt_arg.type, lambda dt: dt == int32) and _is_int32_scalar(max_arg.type)):
        return None

    from warp._src.codegen import _coalesce_shared_idx_hip_atomics  # noqa: PLC0415

    opt_body = forward_body
    if "wp::normalize(" in opt_body:
        opt_body = opt_body.replace("wp::normalize(", "wp_hip_fast_normalize(")
    if "wp::atan2(" in opt_body:
        opt_body = opt_body.replace("wp::atan2(", "wp_hip_fast_atan2(")
    if "wp::div(" in opt_body and "tile_" not in opt_body:
        opt_body = opt_body.replace("wp::div(", "wp_hip_fast_div(")
    opt_body = _coalesce_shared_idx_hip_atomics(opt_body)

    # Sink loop-head 1D scalar loads that are only consumed inside guarded inner calls
    # (avoids 3 wasted global loads per contact when color/filter check fails).
    load_re = re.compile(
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<p>var_\d+)\s*=\s*wp::address\(\s*(?P<arr>var_\w+)\s*,\s*(?P<idx>var_\d+)\s*\);\n"
        r"[ \t]*(?P<ld>var_\d+)\s*=\s*wp::load\(\s*(?P=p)\s*,\s*(?P=arr)\s*,\s*var_\d+\s*\);\n"
        r"[ \t]*(?P<dst>var_\d+)\s*=\s*wp::copy\(\s*(?P=ld)\s*\);\n"
    )
    wh_pos = opt_body.find("if ((")
    if wh_pos >= 0:
        end_hdr = opt_body.find("goto end_while_0;", wh_pos)
        if end_hdr >= 0:
            body_start = opt_body.find("\n", end_hdr) + 1
            first_if = opt_body.find("\n            if (", body_start)
            if first_if > body_start:
                hdr_chunk = opt_body[body_start:first_if]
                rest_chunk = opt_body[first_if:]
                # Keep the first load (indices/corners), sink subsequent scalar array loads
                # if they only appear as call arguments inside rest_chunk.
                matches = list(load_re.finditer(hdr_chunk))
                if len(matches) >= 2:
                    new_hdr = hdr_chunk
                    new_rest = rest_chunk
                    for lm in matches[1:]:
                        dst = lm.group("dst")
                        arr = lm.group("arr")
                        idx = lm.group("idx")
                        # Only sink if dst is never assigned again and never used as array index.
                        if (
                            f"wp::assign({dst}," not in new_rest
                            and f"{dst} =" not in new_rest
                            and f"wp::extract({dst}," not in new_rest
                            and f"wp::address(" + dst not in new_rest
                        ):
                            new_hdr = new_hdr.replace(lm.group(0), "", 1)
                            new_rest = re.sub(rf"\b{re.escape(dst)}\b", f"({arr}.data[{idx}])", new_rest)
                    opt_body = opt_body[:body_start] + new_hdr + new_rest

    code = f"""
extern "C" __launch_bounds__(64) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
    if ({cnt_arr_name}.data) {{
        const wp::int32 _wp_active_cnt = wp::min({max_arg_name}, {cnt_arr_name}.data[0]);
        if (_wp_active_cnt <= 0 || static_cast<size_t>(blockIdx.x) * 64u >= static_cast<size_t>(_wp_active_cnt))
            return;
    }}
    const size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
    if (_idx >= dim.size)
        return;
    {{
{opt_body}
    }}
}}
"""
    return code, {"role": "active_count_prefix_bd64", "num_args": len(adj.args), "kernel_dim": 1}


def _project_read_then_reset_fill1(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a forward sibling that resets a 1-to-1 read-only float32 input array to 1.0f after reading.

    Used by hip_graph_planner's reset-fill1 pass when a 1D kernel reads `arr[tid]` (covering the full
    array) and a subsequent `fill_(1.0)` on `arr` has no intervening accesses.
    """
    if not _eligible_ik_pair_fuse(adj, options) or adj.kernel_dim != 1 or len(adj.args) != 6:
        return None
    if adj.called_user_functions or adj.get_total_required_shared() > 0:
        return None
    if "wp::tile" in forward_body or "__syncthreads" in forward_body or "builtin_block_dim(" in forward_body:
        return None
    args = adj.args
    if not (
        _is_1d_array_of(args[0].type, lambda dt: _is_vec_f32(dt, 3))
        and _is_1d_array_of(args[1].type, lambda dt: _is_vec_f32(dt, 3))
        and _is_1d_array_of(args[2].type, lambda dt: dt == float32)
        and _is_float32_scalar(args[3].type)
        and _is_1d_array_of(args[4].type, lambda dt: _is_vec_f32(dt, 3))
        and _is_1d_array_of(args[5].type, lambda dt: _is_vec_f32(dt, 3))
    ):
        return None
    body = _folded_body(adj)
    if body is None or len(body) < 4 or _parse_tid1d(adj, body[0]) is None:
        return None
    p_var = _parse_tid1d(adj, body[0])
    a2 = args[2].label
    # Verify no early return/continue and a2 is only read at a2[p_var].
    a2_reads = 0
    for stmt in body[1:]:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Return, ast.Continue, ast.Break)):
                return None
            if isinstance(node, ast.Subscript) and _is_name(node.value, a2):
                if isinstance(node.ctx, ast.Store):
                    return None
                if not _is_name(node.slice, p_var):
                    return None
                a2_reads += 1
    if a2_reads != 1:
        return None
    m_tid = re.search(r"\b(var_\d+)\s*=\s*builtin_tid1d\(\);", forward_body)
    if not m_tid:
        return None
    tid_var = m_tid.group(1)
    reset_stmt = f"        wp::array_store(var_{a2}, {tid_var}, 1.0f);\n"
    reset_body = forward_body + reset_stmt
    code = f"""
extern "C" __launch_bounds__(256) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {{
{reset_body}
    }}
}}
"""
    return code, {"role": "reset_fill1_f32", "num_args": 6, "kernel_dim": 1, "reset_arg_idx": 2}


def _project_reset_zero5_color(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    """Emit a nogs 1D sibling that zeroes 5 pre-accumulated (vec3, vec3, mat33, mat33, mat33)
    per-element scratch arrays indexed by a color-group index array right after reading them.
    """
    if not _eligible_forward_sibling(adj, options, allow_structs=True) or adj.kernel_dim != 1:
        return None
    if len(adj.args) < 12 or adj.get_total_required_shared() > 0:
        return None
    if "wp::tile" in forward_body or "__syncthreads" in forward_body or "builtin_block_dim(" in forward_body:
        return None
    args = adj.args
    if not _is_1d_array_of(args[2].type, lambda dt: dt == int32):
        return None
    # Find 5 consecutive 1D arrays: (vec3, vec3, mat33, mat33, mat33)
    def _is_mat33_f32(dt) -> bool:
        return bool(
            getattr(dt, "_shape_", None) == (3, 3)
            and getattr(dt, "_wp_scalar_type_", None) == float32
        )
    base_idx = -1
    for i in range(3, len(args) - 4):
        if (
            _is_1d_array_of(args[i].type, lambda dt: _is_vec_f32(dt, 3))
            and _is_1d_array_of(args[i + 1].type, lambda dt: _is_vec_f32(dt, 3))
            and _is_1d_array_of(args[i + 2].type, _is_mat33_f32)
            and _is_1d_array_of(args[i + 3].type, _is_mat33_f32)
            and _is_1d_array_of(args[i + 4].type, _is_mat33_f32)
        ):
            base_idx = i
            break
    if base_idx < 0:
        return None
    names = [f"var_{args[base_idx + k].label}" for k in range(5)]
    # Verify each of the 5 arrays is addressed once with the same index variable and never written.
    idx_var = None
    last_load_end = -1
    for nm in names:
        if f"wp::array_store({nm}," in forward_body or f"wp::atomic_add({nm}," in forward_body:
            return None
        ms = list(re.finditer(rf"var_\d+\s*=\s*wp::address\(\s*{re.escape(nm)}\s*,\s*(var_\d+)\s*\);", forward_body))
        if len(ms) != 1:
            return None
        iv = ms[0].group(1)
        if idx_var is None:
            idx_var = iv
        elif idx_var != iv:
            return None
        # Find the corresponding load line immediately following address
        ml = re.search(rf"wp::load\([^;\n]*{re.escape(nm)}[^;\n]*\);\s*\n", forward_body[ms[0].start():])
        if not ml:
            return None
        end_pos = ms[0].start() + ml.end()
        if end_pos > last_load_end:
            last_load_end = end_pos
    if idx_var is None or last_load_end < 0:
        return None
    zero_stmts = (
        f"        wp::array_store({names[0]}, {idx_var}, wp::vec_t<3, wp::float32>(0.0f));\n"
        f"        wp::array_store({names[1]}, {idx_var}, wp::vec_t<3, wp::float32>(0.0f));\n"
        f"        wp::array_store({names[2]}, {idx_var}, wp::mat_t<3, 3, wp::float32>(0.0f));\n"
        f"        wp::array_store({names[3]}, {idx_var}, wp::mat_t<3, 3, wp::float32>(0.0f));\n"
        f"        wp::array_store({names[4]}, {idx_var}, wp::mat_t<3, 3, wp::float32>(0.0f));\n"
    )
    reset_body = forward_body[:last_load_end] + zero_stmts + forward_body[last_load_end:]
    # Convert grid-stride `continue;` early exits to `return;` for nogs 1D template
    reset_body = re.sub(r"\bcontinue;", "return;", reset_body)
    code = f"""
extern "C" __launch_bounds__(256) __global__ void __WP_RNE_FUSED_NAME__(
    {forward_args})
{{
    const size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
    if (_idx >= dim.size)
        return;
    {{
{reset_body}
    }}
}}
"""
    return code, {
        "role": "reset_zero5_color",
        "num_args": len(adj.args),
        "kernel_dim": 1,
        "color_arg_idx": 2,
        "arr_indices": [base_idx + k for k in range(5)],
    }


def _project_general_hip_siblings(adj, options, forward_body: str, forward_args: str) -> tuple[str, dict] | None:
    for fn in (
        _project_fk_accum_on,
        _project_dual_body_contact_scatter_wave32,
        _project_sap_broadphase_wave32,
        _project_dense_gemm_batched_block,
        _project_active_count_prefix_bd64,
        _project_read_then_reset_fill1,
        _project_reset_zero5_color,
    ):
        res = fn(adj, options, forward_body, forward_args)
        if res is not None:
            return res
    return None
