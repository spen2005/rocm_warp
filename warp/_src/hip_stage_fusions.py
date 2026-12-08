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
        return None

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


def match_cacc_world(adj, options) -> dict | None:
    """Match 1D world-body acceleration init kernel (`_cacc_world`) structurally."""
    if not _eligible_common(adj, options) or adj.kernel_dim != 1 or len(adj.args) != 2 or adj.called_user_functions:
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
