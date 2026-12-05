# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler metadata and sibling emission for gfx1201 linesearch + efc update fusion (Pass 7)."""

from __future__ import annotations

import ast
import builtins
import copy
import ctypes
import re

import warp as wp
from warp._src.types import array, array_t, float32, int32, is_array, is_struct, is_tile, is_tile_stack, matches_array_class
from warp._src.types import bool as wp_bool


LS_WAVE_SUM_HELPERS = """#if !defined(WP_LS_WAVE_SUM_DEFINED)
#define WP_LS_WAVE_SUM_DEFINED
static __device__ __forceinline__ wp::float32 wp_ls_wave_sum(wp::float32 x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}
static __device__ __forceinline__ wp::int32 wp_ls_wave_sum(wp::int32 x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}
template <unsigned N>
static __device__ __forceinline__ wp::vec_t<N, wp::float32> wp_ls_wave_sum(wp::vec_t<N, wp::float32> v) {
    #pragma unroll
    for (unsigned k = 0; k < N; ++k) {
        wp::float32 x = v[k];
        x += __shfl_xor(x, 16, 32);
        x += __shfl_xor(x, 8, 32);
        x += __shfl_xor(x, 4, 32);
        x += __shfl_xor(x, 2, 32);
        x += __shfl_xor(x, 1, 32);
        v[k] = x;
    }
    return v;
}
template <unsigned R, unsigned C>
static __device__ __forceinline__ wp::mat_t<R, C, wp::float32> wp_ls_wave_sum(wp::mat_t<R, C, wp::float32> m) {
    #pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        #pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            wp::float32 x = m.data[r][c];
            x += __shfl_xor(x, 16, 32);
            x += __shfl_xor(x, 8, 32);
            x += __shfl_xor(x, 4, 32);
            x += __shfl_xor(x, 2, 32);
            x += __shfl_xor(x, 1, 32);
            m.data[r][c] = x;
        }
    }
    return m;
}
#endif
"""

_WAVE_VAL_TYPE_RE = (
    r"(?:wp::float32|wp::int32|wp::vec_t<\s*\d+\s*,\s*wp::float32\s*>|wp::mat_t<\s*3\s*,\s*3\s*,\s*wp::float32\s*>)"
)
_WAVE_REG_DECL_RE = re.compile(
    r"^(?P<indent>[ \t]*)wp::tile_register_t<(?P<typ>"
    + _WAVE_VAL_TYPE_RE
    + r")\s*,\s*wp::tile_layout_register_t<wp::tile_shape_t<32>>>\s+(?P<var>var_\d+)\s*=\s*"
    r"wp::tile_register_t<(?P=typ)\s*,\s*wp::tile_layout_register_t<wp::tile_shape_t<32>>>\{\}\s*;$",
    re.MULTILINE,
)
_WAVE_SH_DECL_RE = re.compile(
    r"^(?P<indent>[ \t]*)wp::tile_shared_t<(?P<typ>"
    + _WAVE_VAL_TYPE_RE
    + r")\s*,\s*wp::tile_layout_strided_t<wp::tile_shape_t<1>\s*,\s*wp::tile_stride_t<1>>\s*,\s*true>\s+(?P<var>var_\d+)\s*=\s*"
    r"wp::tile_alloc_empty<(?P=typ)\s*,\s*wp::tile_shape_t<1>\s*,\s*wp::tile_stride_t<1>\s*,\s*false>\(\)\s*;$",
    re.MULTILINE,
)
_WAVE_TILE_CTOR_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<var>var_\d+)\s*=\s*wp::tile<(?P<typ>"
    + _WAVE_VAL_TYPE_RE
    + r")>\(\s*(?P<src>var_\d+)\s*\)\s*;$",
    re.MULTILINE,
)
_WAVE_TILE_REDUCE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<sh>var_\d+)\s*=\s*wp::tile_reduce\(\s*wp::add\s*,\s*(?P<reg>var_\d+)\s*\)\s*;$",
    re.MULTILINE,
)
_WAVE_TILE_EXTRACT_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_extract\(\s*(?P<sh>var_\d+)\s*,\s*(?P<idx>var_\d+)\s*\)\s*;$",
    re.MULTILINE,
)


_WAVE_SYNC_CALL_RE = re.compile(r"\b_syncthreads_\d+\(\s*\)\s*;")
_WAVE_TID2D_RE = re.compile(r"\bbuiltin_tid2d\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;")


def _strip_cpp_line_comments(code: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in code.splitlines())


def _lower_tiles_to_wave32(body: str) -> str | None:
    """Lower block_dim=32 add-reduction tiles to wave32 __shfl_xor so 4 worlds can share a 128-thread WG."""
    # Lower intra-wave _syncthreads_N() calls (WP_TILE_SYNC at block_dim=32) to a wave32 barrier + compiler fence.
    sync_lowered_lines: list[str] = []
    for line in body.splitlines(keepends=True):
        if "//" in line:
            code_part, comment_part = line.split("//", 1)
            code_part = _WAVE_SYNC_CALL_RE.sub(
                '{ asm volatile("" ::: "memory"); __builtin_amdgcn_wave_barrier(); }',
                code_part,
            )
            sync_lowered_lines.append(code_part + "//" + comment_part)
        else:
            sync_lowered_lines.append(
                _WAVE_SYNC_CALL_RE.sub(
                    '{ asm volatile("" ::: "memory"); __builtin_amdgcn_wave_barrier(); }',
                    line,
                )
            )
    body = "".join(sync_lowered_lines)

    code_only = _strip_cpp_line_comments(body)
    if re.search(
        r"\b(?:__)?syncthreads\b|_syncthreads|\bWP_TILE_SYNC\b|\bthreadIdx\b|\bblockDim\b|\btile_shared_storage\b",
        code_only,
    ):
        return None

    zero_consts = set(re.findall(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*0\s*;", code_only))

    reg_vars: dict[str, str] = {}
    sh_vars: dict[str, str] = {}
    ok = True

    def _repl_reg_decl(m: re.Match[str]) -> str:
        reg_vars[m.group("var")] = m.group("typ")
        return f"{m.group('indent')}{m.group('typ')} {m.group('var')};"

    def _repl_sh_decl(m: re.Match[str]) -> str:
        sh_vars[m.group("var")] = m.group("typ")
        return f"{m.group('indent')}{m.group('typ')} {m.group('var')};"

    out = _WAVE_REG_DECL_RE.sub(_repl_reg_decl, body)
    out = _WAVE_SH_DECL_RE.sub(_repl_sh_decl, out)
    if not reg_vars or not sh_vars:
        return None

    def _repl_ctor(m: re.Match[str]) -> str:
        nonlocal ok
        var = m.group("var")
        typ = m.group("typ")
        if reg_vars.get(var) != typ:
            ok = False
            return m.group(0)
        return f"{m.group('indent')}{var} = {m.group('src')};"

    n_reduces = 0

    def _repl_reduce(m: re.Match[str]) -> str:
        nonlocal ok, n_reduces
        sh = m.group("sh")
        reg = m.group("reg")
        if sh not in sh_vars or reg not in reg_vars or sh_vars[sh] != reg_vars[reg]:
            ok = False
            return m.group(0)
        n_reduces += 1
        return f"{m.group('indent')}{sh} = wp_ls_wave_sum({reg});"

    def _repl_extract(m: re.Match[str]) -> str:
        nonlocal ok
        sh = m.group("sh")
        idx = m.group("idx")
        if sh not in sh_vars or idx not in zero_consts:
            ok = False
            return m.group(0)
        return f"{m.group('indent')}{m.group('out')} = {sh};"

    out = _WAVE_TILE_CTOR_RE.sub(_repl_ctor, out)
    out = _WAVE_TILE_REDUCE_RE.sub(_repl_reduce, out)
    out = _WAVE_TILE_EXTRACT_RE.sub(_repl_extract, out)
    if not ok or n_reduces == 0:
        return None

    lowered_code_only = _strip_cpp_line_comments(out)
    if re.search(r"\b(?:wp::)?tile(?:_[a-zA-Z0-9_]+)?\b", lowered_code_only):
        return None

    # Replace builtin_block_dim() with wave32 stride 32 and builtin_tid2d with shift/mask for shape[1]==32.
    out_lines: list[str] = []
    for line in out.splitlines(keepends=True):
        if "//" in line:
            code_part, comment_part = line.split("//", 1)
            code_part = code_part.replace("builtin_block_dim()", "static_cast<wp::int32>(32)")
            code_part = _WAVE_TID2D_RE.sub(
                r"\1 = static_cast<wp::int32>(_idx >> 5); \2 = static_cast<wp::int32>(_idx & 31);",
                code_part,
            )
            out_lines.append(code_part + "//" + comment_part)
        else:
            line = line.replace("builtin_block_dim()", "static_cast<wp::int32>(32)")
            line = _WAVE_TID2D_RE.sub(
                r"\1 = static_cast<wp::int32>(_idx >> 5); \2 = static_cast<wp::int32>(_idx & 31);",
                line,
            )
            out_lines.append(line)
    return "".join(out_lines)


def _callees_wave32_safe(adj) -> bool:
    seen = set()
    pending = list(adj.called_user_functions)
    while pending:
        f = pending.pop()
        if f in seen:
            continue
        seen.add(f)
        if f.native_snippet is not None:
            if f.native_snippet.strip() != "WP_TILE_SYNC();":
                return False
            continue
        if f.adj is None:
            return False
        if f.adj.get_total_required_shared() > 0:
            return False
        if any(is_tile(v.type) or is_tile_stack(v.type) for v in (*f.adj.args, *f.adj.variables)):
            return False
        if f.adj.tree is not None:
            for node in ast.walk(f.adj.tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr in ("block_dim", "tid")
                    and isinstance(node.value, ast.Name)
                ):
                    return False
        pending.extend(f.adj.called_user_functions)
    return True


def project_wave32_tile_reduce(adj, options, forward_body: str, lane_cas=None):
    """Emit a standalone gfx1201 block_dim=128 (4 worlds/WG) wave32-shuffle sibling for 2D (nworld, 32) tile-reduce kernels."""
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or getattr(adj, "hip_tid_axis0_mutated", False)
        or not _callees_wave32_safe(adj)
    ):
        return None

    if lane_cas is not None:
        src_body, cas_targets = lane_cas
        cas_targets = tuple(cas_targets)
    else:
        src_body = forward_body
        cas_targets = ()

    wave_body = _lower_tiles_to_wave32(src_body)
    if wave_body is None:
        return None

    wave_body, rc_applied = _apply_linesearch_wave32_regcache(adj, options, wave_body, is_efc_fused=False)
    meta = {"lane_cas_targets": cas_targets, "nogs": True}
    if not rc_applied:
        # Lower top-level grid-stride early exit `continue;` to `return;` for non-grid-stride template.
        out_lines: list[str] = []
        for line in wave_body.splitlines(keepends=True):
            code_part = line.split("//", 1)[0].strip()
            if code_part == "continue;":
                out_lines.append(line.replace("continue;", "return;", 1))
            else:
                out_lines.append(line)
        wave_body = "".join(out_lines)

    return wave_body, meta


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


def _resolve_int_const(adj, node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value
    try:
        val = adj.eval_static(node)
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
    except Exception:
        pass
    ns = getattr(getattr(adj, "func", None), "__globals__", None)
    if isinstance(ns, dict):
        return _eval_attr_in_ns(node, ns)
    return None


def _eval_attr_in_ns(node: ast.AST, ns: dict) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    obj = ns.get(parts[0])
    if obj is None:
        return None
    for attr in parts[1:]:
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    if isinstance(obj, int) and not isinstance(obj, bool):
        return int(obj)
    return None


def _extract_tid1d_name(adj, stmt: ast.stmt) -> str | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and _is_wp_call(adj, stmt.value, "tid")
        and len(stmt.value.args) == 0
    ):
        return stmt.targets[0].id
    return None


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


def match_zero_change_counters(adj, options):
    """Match a 1D kernel that zeroes two 1D int32 counter arrays: arr0[w] = 0; arr1[w] = 0."""
    if (
        not _eligible_common(adj, options)
        or adj.kernel_dim != 1
        or adj.called_user_functions
        or adj.tree is None
        or not adj.tree.body
        or len(adj.args) != 2
    ):
        return None

    stmts = _strip_docstring(adj.tree.body[0].body)
    if len(stmts) != 3:
        return None

    world_name = _extract_tid1d_name(adj, stmts[0])
    if world_name is None:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    indices: list[int] = []
    for stmt in (stmts[1], stmts[2]):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not _is_int_const(stmt.value, 0):
            return None
        idx = _match_1d_sub(stmt.targets[0], world_name, arg_map, int32)
        if idx is None:
            return None
        indices.append(idx)

    if indices[0] == indices[1]:
        return None

    return {
        "role": "zero_change_counters",
        "arr0_idx": indices[0],
        "arr1_idx": indices[1],
        "num_args": 2,
        "kernel_dim": 1,
    }


def _extract_vec3_return_force_state(ret_stmt: ast.stmt, ns: dict) -> tuple[ast.AST, int] | None:
    """Match `return wp.vec3(force_expr, float(STATE_CONST), cost_expr)` -> (force_expr, state_int)."""
    if not isinstance(ret_stmt, ast.Return) or not isinstance(ret_stmt.value, ast.Call):
        return None
    call = ret_stmt.value
    if not (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "vec3"
        and len(call.args) == 3
        and not call.keywords
    ):
        return None
    st_arg = call.args[1]
    if (
        isinstance(st_arg, ast.Call)
        and isinstance(st_arg.func, ast.Name)
        and st_arg.func.id == "float"
        and len(st_arg.args) == 1
        and not st_arg.keywords
    ):
        st_val = _eval_attr_in_ns(st_arg.args[0], ns)
    else:
        st_val = _eval_attr_in_ns(st_arg, ns)
    if st_val is None:
        return None
    return call.args[0], st_val


def _is_neg_mul(expr: ast.AST, d_name: str, j_name: str) -> bool:
    """Match `-D * jaref` or `-(D * jaref)`."""
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Mult):
        return False
    left, right = expr.left, expr.right
    if (
        isinstance(left, ast.UnaryOp)
        and isinstance(left.op, ast.USub)
        and isinstance(left.operand, ast.Name)
        and isinstance(right, ast.Name)
        and {left.operand.id, right.id} == {d_name, j_name}
    ):
        return True
    return False


def _match_eval_constraint_pyramidal(caller_adj, call_node: ast.Call) -> tuple[int, int, int, int] | None:
    """Structurally verify pyramidal branches of _eval_constraint and extract (SAT, QUAD, LNEG, LPOS)."""
    if not isinstance(call_node.func, ast.Name):
        return None
    callee = caller_adj.resolve_path([call_node.func.id])
    if callee is None or not hasattr(callee, "adj") or callee.adj is None:
        return None
    c_adj = callee.adj
    if c_adj.tree is None or not c_adj.tree.body:
        return None
    fn_def = c_adj.tree.body[0]
    if not isinstance(fn_def, ast.FunctionDef) or len(fn_def.args.args) < 6:
        return None

    param_names = [a.arg for a in fn_def.args.args]
    is_eq_p, is_fr_p, is_el_p, jaref_p, d_p, floss_p = param_names[:6]
    ns = dict(getattr(callee.func, "__globals__", {}))
    stmts = _strip_docstring(fn_def.body)
    if len(stmts) != 4 or not all(isinstance(s, ast.If) for s in stmts):
        return None

    # 1. Equality branch: if is_equality: force = -D * jaref; ...; return wp.vec3(force, float(QUAD), ...)
    if_eq = stmts[0]
    if (
        not isinstance(if_eq.test, ast.Name)
        or if_eq.test.id != is_eq_p
        or if_eq.orelse
        or len(if_eq.body) < 2
    ):
        return None
    eq_ret = _extract_vec3_return_force_state(if_eq.body[-1], ns)
    if eq_ret is None:
        return None
    eq_force_expr, st_quad_eq = eq_ret
    if isinstance(eq_force_expr, ast.Name):
        # Verify assigned `-D * jaref` earlier in if_eq.body
        found_eq_force = False
        for s in if_eq.body[:-1]:
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == eq_force_expr.id
                and _is_neg_mul(s.value, d_p, jaref_p)
            ):
                found_eq_force = True
                break
        if not found_eq_force:
            return None
    elif not _is_neg_mul(eq_force_expr, d_p, jaref_p):
        return None

    # 2. Friction branch: if is_friction: rf = safe_div(floss, D); if jaref <= -rf: ... elif jaref >= rf: ... else: ...
    if_fr = stmts[1]
    if (
        not isinstance(if_fr.test, ast.Name)
        or if_fr.test.id != is_fr_p
        or if_fr.orelse
        or len(if_fr.body) != 2
    ):
        return None
    rf_assign, fr_if = if_fr.body
    if (
        not isinstance(rf_assign, ast.Assign)
        and not isinstance(rf_assign, ast.AnnAssign)
    ) or not isinstance(fr_if, ast.If):
        return None
    if (
        not isinstance(rf_assign, ast.Assign)
        or len(rf_assign.targets) != 1
        or not isinstance(rf_assign.targets[0], ast.Name)
        or not isinstance(rf_assign.value, ast.Call)
        or len(rf_assign.value.args) != 2
        or not isinstance(rf_assign.value.args[0], ast.Name)
        or rf_assign.value.args[0].id != floss_p
        or not isinstance(rf_assign.value.args[1], ast.Name)
        or rf_assign.value.args[1].id != d_p
    ):
        return None
    rf_name = rf_assign.targets[0].id
    # jaref <= -rf
    if not (
        isinstance(fr_if.test, ast.Compare)
        and isinstance(fr_if.test.left, ast.Name)
        and fr_if.test.left.id == jaref_p
        and len(fr_if.test.ops) == 1
        and isinstance(fr_if.test.ops[0], ast.LtE)
        and len(fr_if.test.comparators) == 1
        and isinstance(fr_if.test.comparators[0], ast.UnaryOp)
        and isinstance(fr_if.test.comparators[0].op, ast.USub)
        and isinstance(fr_if.test.comparators[0].operand, ast.Name)
        and fr_if.test.comparators[0].operand.id == rf_name
        and len(fr_if.body) == 1
        and len(fr_if.orelse) == 1
        and isinstance(fr_if.orelse[0], ast.If)
    ):
        return None
    lneg_ret = _extract_vec3_return_force_state(fr_if.body[0], ns)
    if lneg_ret is None or not (isinstance(lneg_ret[0], ast.Name) and lneg_ret[0].id == floss_p):
        return None
    st_lneg = lneg_ret[1]

    fr_elif = fr_if.orelse[0]
    if not (
        isinstance(fr_elif.test, ast.Compare)
        and isinstance(fr_elif.test.left, ast.Name)
        and fr_elif.test.left.id == jaref_p
        and len(fr_elif.test.ops) == 1
        and isinstance(fr_elif.test.ops[0], ast.GtE)
        and len(fr_elif.test.comparators) == 1
        and isinstance(fr_elif.test.comparators[0], ast.Name)
        and fr_elif.test.comparators[0].id == rf_name
        and len(fr_elif.body) == 1
        and len(fr_elif.orelse) == 1
    ):
        return None
    lpos_ret = _extract_vec3_return_force_state(fr_elif.body[0], ns)
    if (
        lpos_ret is None
        or not (
            isinstance(lpos_ret[0], ast.UnaryOp)
            and isinstance(lpos_ret[0].op, ast.USub)
            and isinstance(lpos_ret[0].operand, ast.Name)
            and lpos_ret[0].operand.id == floss_p
        )
    ):
        return None
    st_lpos = lpos_ret[1]

    fr_else_ret = _extract_vec3_return_force_state(fr_elif.orelse[0], ns)
    if fr_else_ret is None or not _is_neg_mul(fr_else_ret[0], d_p, jaref_p) or fr_else_ret[1] != st_quad_eq:
        return None

    # 3. Elliptic branch: if is_elliptic: ...
    if_el = stmts[2]
    if not isinstance(if_el.test, ast.Name) or if_el.test.id != is_el_p or if_el.orelse:
        return None

    # 4. Limit / pyramidal contact branch: if jaref >= 0.0: return (0.0, SAT, 0.0) else: return (-D * jaref, QUAD, ...)
    if_lim = stmts[3]
    if not (
        isinstance(if_lim.test, ast.Compare)
        and isinstance(if_lim.test.left, ast.Name)
        and if_lim.test.left.id == jaref_p
        and len(if_lim.test.ops) == 1
        and isinstance(if_lim.test.ops[0], ast.GtE)
        and len(if_lim.test.comparators) == 1
        and _is_float_const(if_lim.test.comparators[0], 0.0)
        and len(if_lim.body) == 1
        and len(if_lim.orelse) == 1
    ):
        return None
    sat_ret = _extract_vec3_return_force_state(if_lim.body[0], ns)
    if sat_ret is None or not _is_float_const(sat_ret[0], 0.0):
        return None
    st_sat = sat_ret[1]

    lim_else_ret = _extract_vec3_return_force_state(if_lim.orelse[0], ns)
    if lim_else_ret is None or not _is_neg_mul(lim_else_ret[0], d_p, jaref_p) or lim_else_ret[1] != st_quad_eq:
        return None

    return (st_sat, st_quad_eq, st_lneg, st_lpos)


def _clone_ast(node):
    if isinstance(node, ast.AST):
        return type(node)(
            **{field: _clone_ast(getattr(node, field)) for field in node._fields if hasattr(node, field)}
        )
    if isinstance(node, list):
        return [_clone_ast(item) for item in node]
    return node


def match_update_constraint_efc(adj, options):
    """Match 2D pyramidal incremental constraint-update kernel (cone_rows=False, track_changes=True)."""
    if (
        not _eligible_common(adj, options)
        or adj.kernel_dim != 2
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 8:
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
    changed_var = body[4].targets[0].id

    # 5. if tid == 0 and ls_exhausted_in[worldid]: changed = 1
    if not (
        isinstance(body[5], ast.If)
        and not body[5].orelse
        and len(body[5].body) == 1
        and isinstance(body[5].test, ast.BoolOp)
        and isinstance(body[5].test.op, ast.And)
        and len(body[5].test.values) == 2
        and isinstance(body[5].test.values[0], ast.Compare)
        and isinstance(body[5].test.values[0].left, ast.Name)
        and body[5].test.values[0].left.id == tid_name
        and len(body[5].test.values[0].ops) == 1
        and isinstance(body[5].test.values[0].ops[0], ast.Eq)
        and len(body[5].test.values[0].comparators) == 1
        and _is_int_const(body[5].test.values[0].comparators[0], 0)
        and isinstance(body[5].body[0], ast.Assign)
        and len(body[5].body[0].targets) == 1
        and isinstance(body[5].body[0].targets[0], ast.Name)
        and body[5].body[0].targets[0].id == changed_var
        and _is_int_const(body[5].body[0].value, 1)
    ):
        return None
    ls_exh_idx = _match_1d_sub(body[5].test.values[1], world_name, arg_map, wp_bool)
    if ls_exh_idx is None:
        return None

    # 6. for efcid in range(tid, wp.min(nefc_in[worldid], njmax_in), efc_stride):
    loop = body[6]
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

    # Inspect loop body:
    #   [0] old_state = efc_state_out[w, efcid]
    #   [1] is_equality = efcid < ne
    #   [2] is_friction = (not is_equality) and (efcid < ne + nf)
    #   [3] is_elliptic = ...
    #   [4] frictionloss = floss_in[w, efcid] if is_friction else 0.0
    #   ... scalar inits & `if is_elliptic: ...`
    #   [-6] res = _eval_constraint(is_equality, is_friction, is_elliptic, jaref[w, efcid], D[w, efcid], frictionloss, ...)
    #   [-5] new_state = int(res[1])
    #   [-4] force_out[w, efcid] = res[0]
    #   [-3] state_out[w, efcid] = new_state
    #   [-2] if (old_state == QUAD) != (new_state == QUAD): qids_out[w, wp.atomic_add(qcnt_out, w, 1)] = efcid
    #   [-1] if old_state != new_state: changed += 1
    lbody = loop.body
    if len(lbody) < 12:
        return None

    # [0] old_state = efc_state_out[w, efcid]
    if not (isinstance(lbody[0], ast.Assign) and len(lbody[0].targets) == 1 and isinstance(lbody[0].targets[0], ast.Name)):
        return None
    old_state_var = lbody[0].targets[0].id
    state_idx = _match_2d_sub(lbody[0].value, world_name, efcid_var, arg_map, int32)
    if state_idx is None:
        return None

    # [1] is_equality = efcid < ne
    if not (
        isinstance(lbody[1], ast.Assign)
        and len(lbody[1].targets) == 1
        and isinstance(lbody[1].targets[0], ast.Name)
        and isinstance(lbody[1].value, ast.Compare)
        and isinstance(lbody[1].value.left, ast.Name)
        and lbody[1].value.left.id == efcid_var
        and len(lbody[1].value.ops) == 1
        and isinstance(lbody[1].value.ops[0], ast.Lt)
        and len(lbody[1].value.comparators) == 1
        and isinstance(lbody[1].value.comparators[0], ast.Name)
        and lbody[1].value.comparators[0].id == ne_var
    ):
        return None
    is_eq_var = lbody[1].targets[0].id

    # [2] is_friction = (not is_equality) and (efcid < ne + nf)
    if not (
        isinstance(lbody[2], ast.Assign)
        and len(lbody[2].targets) == 1
        and isinstance(lbody[2].targets[0], ast.Name)
        and isinstance(lbody[2].value, ast.BoolOp)
        and isinstance(lbody[2].value.op, ast.And)
        and len(lbody[2].value.values) == 2
        and isinstance(lbody[2].value.values[0], ast.UnaryOp)
        and isinstance(lbody[2].value.values[0].op, ast.Not)
        and isinstance(lbody[2].value.values[0].operand, ast.Name)
        and lbody[2].value.values[0].operand.id == is_eq_var
        and isinstance(lbody[2].value.values[1], ast.Compare)
        and isinstance(lbody[2].value.values[1].left, ast.Name)
        and lbody[2].value.values[1].left.id == efcid_var
        and len(lbody[2].value.values[1].ops) == 1
        and isinstance(lbody[2].value.values[1].ops[0], ast.Lt)
        and len(lbody[2].value.values[1].comparators) == 1
        and isinstance(lbody[2].value.values[1].comparators[0], ast.BinOp)
        and isinstance(lbody[2].value.values[1].comparators[0].op, ast.Add)
        and isinstance(lbody[2].value.values[1].comparators[0].left, ast.Name)
        and isinstance(lbody[2].value.values[1].comparators[0].right, ast.Name)
        and {lbody[2].value.values[1].comparators[0].left.id, lbody[2].value.values[1].comparators[0].right.id}
        == {ne_var, nf_var}
    ):
        return None
    is_fr_var = lbody[2].targets[0].id

    # [3] is_elliptic = ...
    if not (isinstance(lbody[3], ast.Assign) and len(lbody[3].targets) == 1 and isinstance(lbody[3].targets[0], ast.Name)):
        return None
    is_el_var = lbody[3].targets[0].id

    # [4] frictionloss = floss_in[w, efcid] if is_friction else 0.0
    if not (
        isinstance(lbody[4], ast.Assign)
        and len(lbody[4].targets) == 1
        and isinstance(lbody[4].targets[0], ast.Name)
        and isinstance(lbody[4].value, ast.IfExp)
        and isinstance(lbody[4].value.test, ast.Name)
        and lbody[4].value.test.id == is_fr_var
        and _is_float_const(lbody[4].value.orelse, 0.0)
    ):
        return None
    floss_var = lbody[4].targets[0].id
    floss_idx = _match_2d_sub(lbody[4].value.body, world_name, efcid_var, arg_map, float32)
    if floss_idx is None:
        return None

    # [-6] res = _eval_constraint(is_equality, is_friction, is_elliptic, jaref[w, efcid], D[w, efcid], frictionloss, ...)
    eval_stmt = lbody[-6]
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

    # Verify _eval_constraint pyramidal semantics & extract enum constants
    state_consts = _match_eval_constraint_pyramidal(adj, eval_stmt.value)
    if state_consts is None:
        return None
    st_sat, st_quad, st_lneg, st_lpos = state_consts

    # [-5] new_state = int(res[1])
    ns_stmt = lbody[-5]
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

    # [-4] force_out[w, efcid] = res[0]
    f_stmt = lbody[-4]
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

    # [-3] state_out[w, efcid] = new_state
    s_stmt = lbody[-3]
    if not (
        isinstance(s_stmt, ast.Assign)
        and len(s_stmt.targets) == 1
        and isinstance(s_stmt.value, ast.Name)
        and s_stmt.value.id == new_state_var
        and _match_2d_sub(s_stmt.targets[0], world_name, efcid_var, arg_map, int32) == state_idx
    ):
        return None

    # [-2] if (old_state == QUAD) != (new_state == QUAD): qids_out[w, wp.atomic_add(qcnt_out, w, 1)] = efcid
    q_if = lbody[-2]
    if not (
        isinstance(q_if, ast.If)
        and not q_if.orelse
        and len(q_if.body) == 1
        and isinstance(q_if.test, ast.Compare)
        and len(q_if.test.ops) == 1
        and isinstance(q_if.test.ops[0], ast.NotEq)
        and len(q_if.test.comparators) == 1
    ):
        return None
    for cmp_expr, v_name in ((q_if.test.left, old_state_var), (q_if.test.comparators[0], new_state_var)):
        if not (
            isinstance(cmp_expr, ast.Compare)
            and isinstance(cmp_expr.left, ast.Name)
            and cmp_expr.left.id == v_name
            and len(cmp_expr.ops) == 1
            and isinstance(cmp_expr.ops[0], ast.Eq)
            and len(cmp_expr.comparators) == 1
            and _resolve_int_const(adj, cmp_expr.comparators[0]) == st_quad
        ):
            return None
    q_assign = q_if.body[0]
    if not (
        isinstance(q_assign, ast.Assign)
        and len(q_assign.targets) == 1
        and isinstance(q_assign.value, ast.Name)
        and q_assign.value.id == efcid_var
        and isinstance(q_assign.targets[0], ast.Subscript)
        and isinstance(q_assign.targets[0].value, ast.Name)
        and isinstance(q_assign.targets[0].slice, ast.Tuple)
        and len(q_assign.targets[0].slice.elts) == 2
        and isinstance(q_assign.targets[0].slice.elts[0], ast.Name)
        and q_assign.targets[0].slice.elts[0].id == world_name
    ):
        return None
    qids_entry = arg_map.get(q_assign.targets[0].value.id)
    if qids_entry is None or not (
        matches_array_class(qids_entry[1], array) and qids_entry[1].ndim == 2 and qids_entry[1].dtype == int32
    ):
        return None
    qids_idx = qids_entry[0]
    q_atom = q_assign.targets[0].slice.elts[1]
    if not (
        _is_wp_call(adj, q_atom, "atomic_add")
        and len(q_atom.args) == 3
        and isinstance(q_atom.args[0], ast.Name)
        and isinstance(q_atom.args[1], ast.Name)
        and q_atom.args[1].id == world_name
        and _is_int_const(q_atom.args[2], 1)
    ):
        return None
    qcnt_entry = arg_map.get(q_atom.args[0].id)
    if qcnt_entry is None or not (
        matches_array_class(qcnt_entry[1], array) and qcnt_entry[1].ndim == 1 and qcnt_entry[1].dtype == int32
    ):
        return None
    qcnt_idx = qcnt_entry[0]

    # [-1] if old_state != new_state: changed += 1
    c_if = lbody[-1]
    if not (
        isinstance(c_if, ast.If)
        and not c_if.orelse
        and len(c_if.body) == 1
        and isinstance(c_if.test, ast.Compare)
        and isinstance(c_if.test.left, ast.Name)
        and c_if.test.left.id == old_state_var
        and len(c_if.test.ops) == 1
        and isinstance(c_if.test.ops[0], ast.NotEq)
        and len(c_if.test.comparators) == 1
        and isinstance(c_if.test.comparators[0], ast.Name)
        and c_if.test.comparators[0].id == new_state_var
        and isinstance(c_if.body[0], ast.AugAssign)
        and isinstance(c_if.body[0].op, ast.Add)
        and isinstance(c_if.body[0].target, ast.Name)
        and c_if.body[0].target.id == changed_var
        and _is_int_const(c_if.body[0].value, 1)
    ):
        return None

    # 7. if changed: wp.atomic_add(state_changed_count_out, worldid, changed)
    tail_if = body[7]
    if not (
        isinstance(tail_if, ast.If)
        and not tail_if.orelse
        and len(tail_if.body) == 1
        and isinstance(tail_if.test, ast.Name)
        and tail_if.test.id == changed_var
        and isinstance(tail_if.body[0], ast.Expr)
        and _is_wp_call(adj, tail_if.body[0].value, "atomic_add")
        and len(tail_if.body[0].value.args) == 3
        and isinstance(tail_if.body[0].value.args[0], ast.Name)
        and isinstance(tail_if.body[0].value.args[1], ast.Name)
        and tail_if.body[0].value.args[1].id == world_name
        and isinstance(tail_if.body[0].value.args[2], ast.Name)
        and tail_if.body[0].value.args[2].id == changed_var
    ):
        return None
    scnt_entry = arg_map.get(tail_if.body[0].value.args[0].id)
    if scnt_entry is None or not (
        matches_array_class(scnt_entry[1], array) and scnt_entry[1].ndim == 1 and scnt_entry[1].dtype == int32
    ):
        return None
    scnt_idx = scnt_entry[0]

    return {
        "role": "update_efc_pyramidal",
        "ne_idx": ne_idx,
        "nf_idx": nf_idx,
        "nefc_idx": nefc_idx,
        "d_idx": d_idx,
        "floss_idx": floss_idx,
        "njmax_idx": njmax_idx,
        "efc_stride_idx": efc_stride_idx,
        "jaref_idx": jaref_idx,
        "ls_exh_idx": ls_exh_idx,
        "done_idx": done_idx,
        "force_idx": force_idx,
        "state_idx": state_idx,
        "qids_idx": qids_idx,
        "qcnt_idx": qcnt_idx,
        "scnt_idx": scnt_idx,
        "STATE_SATISFIED": st_sat,
        "STATE_QUADRATIC": st_quad,
        "STATE_LINEARNEG": st_lneg,
        "STATE_LINEARPOS": st_lpos,
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


def _find_pyramidal_eval_params(
    adj, body: list[ast.stmt], world_name: str, tid_name: str, ne_var: str, nf_var: str, nefc_var: str, arg_map: dict
) -> tuple[int, int] | None:
    """Locate the pyramidal p0 reduction loop `for efcid in range(ne + tid, nefc, wp.block_dim()):`
    and verify it calls the 7-arg pyramidal helper with (efcid, ne, nf, D[w, efcid], floss[w], ...).
    Returns (d_idx, floss_idx) or None (rejects elliptic kernels which pass 14 args / store quad)."""
    for stmt in body:
        if not isinstance(stmt, ast.For) or not isinstance(stmt.target, ast.Name):
            continue
        if not (
            isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Name)
            and adj.resolve_path([stmt.iter.func.id]) is builtins.range
            and len(stmt.iter.args) == 3
            and isinstance(stmt.iter.args[0], ast.BinOp)
            and isinstance(stmt.iter.args[0].op, ast.Add)
            and isinstance(stmt.iter.args[0].left, ast.Name)
            and isinstance(stmt.iter.args[0].right, ast.Name)
            and {stmt.iter.args[0].left.id, stmt.iter.args[0].right.id} == {ne_var, tid_name}
            and isinstance(stmt.iter.args[1], ast.Name)
            and stmt.iter.args[1].id == nefc_var
            and _is_wp_call(adj, stmt.iter.args[2], "block_dim")
        ):
            continue
        efcid_v = stmt.target.id
        if len(stmt.body) != 1:
            return None
        s0 = stmt.body[0]
        if not (isinstance(s0, ast.AugAssign) and isinstance(s0.op, ast.Add) and isinstance(s0.value, ast.Call)):
            return None
        call = s0.value
        # Pyramidal helper takes exactly 7 positional args:
        # (efcid, ne, nf, efc_D[worldid, efcid], efc_frictionloss[worldid], Jaref[worldid, efcid], jv[worldid, efcid])
        if len(call.args) != 7 or call.keywords:
            return None
        if not (
            isinstance(call.args[0], ast.Name)
            and call.args[0].id == efcid_v
            and isinstance(call.args[1], ast.Name)
            and call.args[1].id == ne_var
            and isinstance(call.args[2], ast.Name)
            and call.args[2].id == nf_var
        ):
            return None
        d_idx = _match_2d_sub(call.args[3], world_name, efcid_v, arg_map, float32)
        # floss[worldid] is a 1D slice of a 2D float32 array
        floss_arg = call.args[4]
        floss_idx = None
        if (
            isinstance(floss_arg, ast.Subscript)
            and isinstance(floss_arg.value, ast.Name)
            and isinstance(floss_arg.slice, ast.Name)
            and floss_arg.slice.id == world_name
        ):
            entry = arg_map.get(floss_arg.value.id)
            if entry is not None and matches_array_class(entry[1], array) and entry[1].ndim == 2 and entry[1].dtype == float32:
                floss_idx = entry[0]
        if d_idx is not None and floss_idx is not None:
            return d_idx, floss_idx
    return None


def project_linesearch_efc(adj, options, forward_body: str, forward_args: str):
    """Match pyramidal incremental iterative linesearch kernel and emit `<name>_efc_fused` sibling."""
    if (
        not _eligible_common(adj, options)
        or adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or adj.tree is None
        or not adj.tree.body
    ):
        return None

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 10:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # Prologue:
    #   [0] worldid, tid = wp.tid()
    #   [1] if done_in[worldid]: return
    #   [2] ne = ne_in[worldid]
    #   [3] nf = nf_in[worldid]
    #   [4] nefc = wp.min(njmax_in, nefc_in[worldid])
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return None
    world_name, tid_name = tid_names

    done_idx = _match_done_early_return(body[1], world_name, arg_map)
    if done_idx is None:
        return None

    if not (isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name)):
        return None
    ne_var = body[2].targets[0].id
    ne_idx = _match_1d_sub(body[2].value, world_name, arg_map, int32)
    if ne_idx is None:
        return None

    if not (isinstance(body[3], ast.Assign) and len(body[3].targets) == 1 and isinstance(body[3].targets[0], ast.Name)):
        return None
    nf_var = body[3].targets[0].id
    nf_idx = _match_1d_sub(body[3].value, world_name, arg_map, int32)
    if nf_idx is None:
        return None

    if not (isinstance(body[4], ast.Assign) and len(body[4].targets) == 1 and isinstance(body[4].targets[0], ast.Name)):
        return None
    nefc_var = body[4].targets[0].id
    min_pair = _match_min_nefc_njmax(adj, body[4].value, world_name, arg_map)
    if min_pair is None:
        return None
    nefc_idx, njmax_idx = min_pair

    # Confirm pyramidal mode and extract efc_D_in, efc_frictionloss_in indices.
    pyramidal_params = _find_pyramidal_eval_params(adj, body, world_name, tid_name, ne_var, nf_var, nefc_var, arg_map)
    if pyramidal_params is None:
        return None
    d_idx, floss_idx = pyramidal_params

    # Epilogue [-2]: for efcid in range(tid, nefc, wp.block_dim()):
    #                   jaref_out[worldid, efcid] += alpha * jv_in[worldid, efcid]
    jaref_loop = body[-2]
    if not (
        isinstance(jaref_loop, ast.For)
        and not jaref_loop.orelse
        and isinstance(jaref_loop.target, ast.Name)
        and len(jaref_loop.body) == 1
        and isinstance(jaref_loop.iter, ast.Call)
        and isinstance(jaref_loop.iter.func, ast.Name)
        and adj.resolve_path([jaref_loop.iter.func.id]) is builtins.range
        and len(jaref_loop.iter.args) == 3
        and isinstance(jaref_loop.iter.args[0], ast.Name)
        and jaref_loop.iter.args[0].id == tid_name
        and isinstance(jaref_loop.iter.args[1], ast.Name)
        and jaref_loop.iter.args[1].id == nefc_var
        and _is_wp_call(adj, jaref_loop.iter.args[2], "block_dim")
    ):
        return None
    ep_efcid = jaref_loop.target.id
    jaref_aug = jaref_loop.body[0]
    if not (
        isinstance(jaref_aug, ast.AugAssign)
        and isinstance(jaref_aug.op, ast.Add)
        and isinstance(jaref_aug.value, ast.BinOp)
        and isinstance(jaref_aug.value.op, ast.Mult)
    ):
        return None
    jaref_out_idx = _match_2d_sub(jaref_aug.target, world_name, ep_efcid, arg_map, float32)
    if jaref_out_idx is None:
        return None
    jv_in_idx = None
    alpha_var = None
    for a_expr, b_expr in ((jaref_aug.value.left, jaref_aug.value.right), (jaref_aug.value.right, jaref_aug.value.left)):
        cand_jv = _match_2d_sub(b_expr, world_name, ep_efcid, arg_map, float32)
        if cand_jv is not None and isinstance(a_expr, ast.Name):
            jv_in_idx = cand_jv
            alpha_var = a_expr.id
            break
    if jv_in_idx is None or alpha_var is None:
        return None

    # Epilogue [-1]: if tid == 0: ... ls_exh_out[worldid] = wp.abs(alpha) < noise_floor ...
    tail_if = body[-1]
    if not (
        isinstance(tail_if, ast.If)
        and not tail_if.orelse
        and isinstance(tail_if.test, ast.Compare)
        and isinstance(tail_if.test.left, ast.Name)
        and tail_if.test.left.id == tid_name
        and len(tail_if.test.ops) == 1
        and isinstance(tail_if.test.ops[0], ast.Eq)
        and len(tail_if.test.comparators) == 1
        and _is_int_const(tail_if.test.comparators[0], 0)
    ):
        return None

    ls_exh_idx = None
    for s in tail_if.body:
        if not (isinstance(s, ast.Assign) and len(s.targets) == 1):
            continue
        cand_exh = _match_1d_sub(s.targets[0], world_name, arg_map, wp_bool)
        if cand_exh is None:
            continue
        if (
            isinstance(s.value, ast.Compare)
            and _is_wp_call(adj, s.value.left, "abs")
            and len(s.value.left.args) == 1
            and isinstance(s.value.left.args[0], ast.Name)
            and s.value.left.args[0].id == alpha_var
            and len(s.value.ops) == 1
            and isinstance(s.value.ops[0], ast.Lt)
            and len(s.value.comparators) == 1
            and isinstance(s.value.comparators[0], ast.Name)
        ):
            ls_exh_idx = cand_exh
            break
    if ls_exh_idx is None:
        return None

    # Emit C++ variable names from adj.symbols for the immutable prologue locals.
    for sym_name in (world_name, tid_name, ne_var, nf_var, nefc_var):
        if sym_name not in adj.symbols:
            return None
    w_emit = adj.symbols[world_name].emit()
    tid_emit = adj.symbols[tid_name].emit()
    ne_emit = adj.symbols[ne_var].emit()
    nf_emit = adj.symbols[nf_var].emit()
    nefc_emit = adj.symbols[nefc_var].emit()

    jaref_label = f"var_{adj.args[jaref_out_idx].label}"
    jv_label = f"var_{adj.args[jv_in_idx].label}"
    d_label = f"var_{adj.args[d_idx].label}"
    floss_label = f"var_{adj.args[floss_idx].label}"
    ls_exh_label = f"var_{adj.args[ls_exh_idx].label}"

    # Extract noise_floor C++ variable name directly from the ls_exhausted store in forward_body.
    ls_exh_re = re.compile(
        r"(\bvar_\d+)\s*=\s*wp::abs\(\s*(var_\d+)\s*\);\s*\n"
        r"\s*(\bvar_\d+)\s*=\s*\(\s*\1\s*<\s*(var_\d+)\s*\);\s*\n"
        r"\s*wp::array_store\(\s*" + re.escape(ls_exh_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*\3\s*\);"
    )
    exh_matches = list(ls_exh_re.finditer(forward_body))
    if len(exh_matches) != 1:
        return None
    exh_alpha_emit = exh_matches[0].group(2)
    noise_floor_emit = exh_matches[0].group(4)

    # Locate the exact Jaref update loop in forward_body.
    jaref_loop_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<bdim>var_\d+)\s*=\s*builtin_block_dim\(\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*"
        + re.escape(nefc_emit)
        + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<addr>var_\d+)\s*=\s*wp::address\(\s*"
        + re.escape(jv_label)
        + r"\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<jv>var_\d+)\s*=\s*wp::load\(\s*(?P=addr)\s*,\s*"
        + re.escape(jv_label)
        + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<mul>var_\d+)\s*=\s*wp::mul\(\s*(?P<alpha>var_\d+)\s*,\s*(?P=jv)\s*\);\s*\n"
        r"[ \t]*var_\d+\s*=\s*wp::atomic_add\(\s*"
        + re.escape(jaref_label)
        + r"\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=efcid)\s*,\s*(?P=mul)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    loop_matches = list(jaref_loop_re.finditer(forward_body))
    if len(loop_matches) != 1:
        return None
    lm = loop_matches[0]
    alpha_emit = lm.group("alpha")
    if alpha_emit != exh_alpha_emit:
        return None

    # Rewrite A: zero change counters on early return (done worlds) before continue;/return;.
    exit_lines: list[tuple[int, str, str]] = []
    body_lines = forward_body.splitlines(keepends=True)
    for idx_line, line in enumerate(body_lines):
        stripped = line.lstrip()
        if stripped.startswith("//"):
            continue
        code_part = line.split("//", 1)[0].strip()
        if code_part in ("continue;", "return;"):
            exit_lines.append((idx_line, line[: len(line) - len(stripped)], code_part))
    if len(exit_lines) != 1:
        return None
    exit_idx, exit_indent, exit_kw = exit_lines[0]
    body_lines[exit_idx] = (
        f"{exit_indent}if ({tid_emit} == 0) {{\n"
        f"{exit_indent}    wp_efc_qcnt_ptr[{w_emit}] = 0;\n"
        f"{exit_indent}    wp_efc_scnt_ptr[{w_emit}] = 0;\n"
        f"{exit_indent}}}\n"
        f"{exit_indent}{exit_kw}\n"
    )
    rewritten_body = "".join(body_lines)

    # Rewrite B: replace the Jaref update loop with the fused Jaref + pyramidal efc + wave32 ballot loop.
    ind = lm.group("indent")
    fused_loop = (
        f"{ind}{{\n"
        f"{ind}    const wp::int32 _wp_w = {w_emit};\n"
        f"{ind}    const wp::int32 _wp_tid = {tid_emit};\n"
        f"{ind}    const wp::int32 _wp_ne = {ne_emit};\n"
        f"{ind}    const wp::int32 _wp_nenf = _wp_ne + {nf_emit};\n"
        f"{ind}    const wp::int32 _wp_nefc = {nefc_emit};\n"
        f"{ind}    const wp::float32 _wp_alpha = {alpha_emit};\n"
        f"{ind}    const size_t _wp_wu = static_cast<size_t>(_wp_w);\n"
        f"{ind}    wp::float32* const _wp_force_row = wp_efc_force_ptr + _wp_wu * static_cast<size_t>(wp_efc_force_s0);\n"
        f"{ind}    wp::int32* const _wp_state_row = wp_efc_state_ptr + _wp_wu * static_cast<size_t>(wp_efc_state_s0);\n"
        f"{ind}    wp::int32* const _wp_qids_row = wp_efc_qids_ptr + _wp_wu * static_cast<size_t>(wp_efc_qids_s0);\n"
        f"{ind}    wp::int32 _wp_q_total = 0;\n"
        f"{ind}    wp::int32 _wp_s_total = 0;\n"
        f"{ind}    for (wp::int32 _wp_base = 0; _wp_base < _wp_nefc; _wp_base += 32) {{\n"
        f"{ind}        const wp::int32 _wp_efcid = _wp_base + _wp_tid;\n"
        f"{ind}        bool _wp_qflip = false;\n"
        f"{ind}        bool _wp_schg = false;\n"
        f"{ind}        if (_wp_efcid < _wp_nefc) {{\n"
        f"{ind}            const wp::float32 _wp_jv = *wp::address({jv_label}, _wp_w, _wp_efcid);\n"
        f"{ind}            wp::float32* const _wp_jaref_p = wp::address({jaref_label}, _wp_w, _wp_efcid);\n"
        f"{ind}            const wp::float32 _wp_jaref = (*_wp_jaref_p) + _wp_alpha * _wp_jv;\n"
        f"{ind}            *_wp_jaref_p = _wp_jaref;\n"
        f"{ind}            const wp::float32 _wp_D = *wp::address({d_label}, _wp_w, _wp_efcid);\n"
        f"{ind}            wp::float32 _wp_force;\n"
        f"{ind}            wp::int32 _wp_new_st;\n"
        f"{ind}            if (_wp_efcid < _wp_ne) {{\n"
        f"{ind}                _wp_force = -_wp_D * _wp_jaref;\n"
        f"{ind}                _wp_new_st = wp_efc_st_quad;\n"
        f"{ind}            }} else if (_wp_efcid < _wp_nenf) {{\n"
        f"{ind}                const wp::float32 _wp_floss = *wp::address({floss_label}, _wp_w, _wp_efcid);\n"
        f"{ind}                const wp::float32 _wp_denom = (_wp_D != 0.0f) ? _wp_D : 1.0e-15f;\n"
        f"{ind}                const wp::float32 _wp_rf = __fdiv_rn(_wp_floss, _wp_denom);\n"
        f"{ind}                if (_wp_jaref <= -_wp_rf) {{\n"
        f"{ind}                    _wp_force = _wp_floss;\n"
        f"{ind}                    _wp_new_st = wp_efc_st_lneg;\n"
        f"{ind}                }} else if (_wp_jaref >= _wp_rf) {{\n"
        f"{ind}                    _wp_force = -_wp_floss;\n"
        f"{ind}                    _wp_new_st = wp_efc_st_lpos;\n"
        f"{ind}                }} else {{\n"
        f"{ind}                    _wp_force = -_wp_D * _wp_jaref;\n"
        f"{ind}                    _wp_new_st = wp_efc_st_quad;\n"
        f"{ind}                }}\n"
        f"{ind}            }} else {{\n"
        f"{ind}                if (_wp_jaref >= 0.0f) {{\n"
        f"{ind}                    _wp_force = 0.0f;\n"
        f"{ind}                    _wp_new_st = wp_efc_st_sat;\n"
        f"{ind}                }} else {{\n"
        f"{ind}                    _wp_force = -_wp_D * _wp_jaref;\n"
        f"{ind}                    _wp_new_st = wp_efc_st_quad;\n"
        f"{ind}                }}\n"
        f"{ind}            }}\n"
        f"{ind}            const wp::int32 _wp_old_st = _wp_state_row[_wp_efcid];\n"
        f"{ind}            _wp_force_row[_wp_efcid] = _wp_force;\n"
        f"{ind}            _wp_state_row[_wp_efcid] = _wp_new_st;\n"
        f"{ind}            _wp_qflip = (_wp_old_st == wp_efc_st_quad) != (_wp_new_st == wp_efc_st_quad);\n"
        f"{ind}            _wp_schg = (_wp_old_st != _wp_new_st);\n"
        f"{ind}        }}\n"
        f"{ind}        const wp::uint32 _wp_qmask = static_cast<wp::uint32>(__ballot(_wp_qflip));\n"
        f"{ind}        const wp::uint32 _wp_smask = static_cast<wp::uint32>(__ballot(_wp_schg));\n"
        f"{ind}        if (_wp_qflip) {{\n"
        f"{ind}            const wp::int32 _wp_rank = static_cast<wp::int32>(__builtin_amdgcn_mbcnt_lo(_wp_qmask, 0u));\n"
        f"{ind}            _wp_qids_row[_wp_q_total + _wp_rank] = _wp_efcid;\n"
        f"{ind}        }}\n"
        f"{ind}        _wp_q_total += static_cast<wp::int32>(__popc(_wp_qmask));\n"
        f"{ind}        _wp_s_total += static_cast<wp::int32>(__popc(_wp_smask));\n"
        f"{ind}    }}\n"
        f"{ind}    if (_wp_tid == 0) {{\n"
        f"{ind}        const bool _wp_ls_exh = (wp::abs(_wp_alpha) < {noise_floor_emit});\n"
        f"{ind}        wp_efc_qcnt_ptr[_wp_w] = _wp_q_total;\n"
        f"{ind}        wp_efc_scnt_ptr[_wp_w] = _wp_s_total + (_wp_ls_exh ? 1 : 0);\n"
        f"{ind}    }}\n"
        f"{ind}}}"
    )

    rewritten_body, n_sub = jaref_loop_re.subn(lambda _m: fused_loop, rewritten_body, count=1)
    if n_sub != 1:
        return None

    new_args = (
        forward_args
        + ",\n    wp::float32* wp_efc_force_ptr"
        + ",\n    wp::int32 wp_efc_force_s0"
        + ",\n    wp::int32* wp_efc_state_ptr"
        + ",\n    wp::int32 wp_efc_state_s0"
        + ",\n    wp::int32* wp_efc_qids_ptr"
        + ",\n    wp::int32 wp_efc_qids_s0"
        + ",\n    wp::int32* wp_efc_qcnt_ptr"
        + ",\n    wp::int32* wp_efc_scnt_ptr"
        + ",\n    wp::int32 wp_efc_st_sat"
        + ",\n    wp::int32 wp_efc_st_quad"
        + ",\n    wp::int32 wp_efc_st_lneg"
        + ",\n    wp::int32 wp_efc_st_lpos"
    )
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None

    wave_body = _lower_tiles_to_wave32(rewritten_body)
    wave_block_dim = 32
    rc_applied = False
    if wave_body is not None:
        rewritten_body, rc_applied = _apply_linesearch_wave32_regcache(adj, options, wave_body, is_efc_fused=True)
        wave_block_dim = 128

    from warp._src.hip_persistent_solver import extract_linesearch_persistent_meta  # noqa: PLC0415

    ls_persistent = extract_linesearch_persistent_meta(adj, options)
    meta = {
        "role": "linesearch_iter",
        "ne_idx": ne_idx,
        "nf_idx": nf_idx,
        "nefc_idx": nefc_idx,
        "d_idx": d_idx,
        "floss_idx": floss_idx,
        "njmax_idx": njmax_idx,
        "jaref_idx": jaref_out_idx,
        "ls_exh_idx": ls_exh_idx,
        "done_idx": done_idx,
        "num_args": len(adj.args),
        "arg_sizes": arg_sizes,
        "kernel_dim": adj.kernel_dim,
        "wave_block_dim": wave_block_dim,
        "nogs": rc_applied,
    }
    if ls_persistent is not None:
        meta["persistent"] = ls_persistent
    return new_args, rewritten_body, meta


def _apply_linesearch_wave32_regcache(adj, options, wave_body: str, is_efc_fused: bool = False) -> tuple[str, bool]:
    """Apply gfx1201 wave32 register-resident constraint cache (nefc <= 128), ctx_search register broadcast (nv <= 64),
    and non-grid-stride lowering (SGPR spill reduction) to pyramidal iterative linesearch kernels.

    Falls back dynamically to the global-memory loops when nefc > 128 (e.g., three_humanoids) or non-contiguous.
    Returns (wave_body, False) unchanged if the kernel does not structurally match pyramidal iterative linesearch.
    """
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or adj.tree is None
        or not adj.tree.body
    ):
        return wave_body, False

    raw_body = _strip_docstring(adj.tree.body[0].body)
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) < 10:
        return wave_body, False

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # Prologue: worldid, tid = wp.tid(); if done[w]: return; ne = ...; nf = ...; nefc = wp.min(...)
    tid_names = _extract_tid2d_names(adj, body[0])
    if tid_names is None:
        return wave_body, False
    world_name, tid_name = tid_names

    if _match_done_early_return(body[1], world_name, arg_map) is None:
        return wave_body, False

    if not (isinstance(body[2], ast.Assign) and len(body[2].targets) == 1 and isinstance(body[2].targets[0], ast.Name)):
        return wave_body, False
    ne_var = body[2].targets[0].id
    if _match_1d_sub(body[2].value, world_name, arg_map, int32) is None:
        return wave_body, False

    if not (isinstance(body[3], ast.Assign) and len(body[3].targets) == 1 and isinstance(body[3].targets[0], ast.Name)):
        return wave_body, False
    nf_var = body[3].targets[0].id
    if _match_1d_sub(body[3].value, world_name, arg_map, int32) is None:
        return wave_body, False

    if not (isinstance(body[4], ast.Assign) and len(body[4].targets) == 1 and isinstance(body[4].targets[0], ast.Name)):
        return wave_body, False
    nefc_var = body[4].targets[0].id
    if _match_min_nefc_njmax(adj, body[4].value, world_name, arg_map) is None:
        return wave_body, False

    pyramidal_params = _find_pyramidal_eval_params(adj, body, world_name, tid_name, ne_var, nf_var, nefc_var, arg_map)
    if pyramidal_params is None:
        return wave_body, False
    d_idx, floss_idx = pyramidal_params

    for sym_name in (world_name, tid_name, ne_var, nf_var, nefc_var):
        if sym_name not in adj.symbols:
            return wave_body, False
    w_emit = adj.symbols[world_name].emit()
    tid_emit = adj.symbols[tid_name].emit()
    ne_emit = adj.symbols[ne_var].emit()
    nf_emit = adj.symbols[nf_var].emit()
    nefc_emit = adj.symbols[nefc_var].emit()
    d_label = f"var_{adj.args[d_idx].label}"
    floss_label = f"var_{adj.args[floss_idx].label}"

    # 1. Anchor right after nefc = wp::min(...)
    nefc_anchor_re = re.compile(
        r"^(?P<indent>[ \t]*)" + re.escape(nefc_emit) + r"\s*=\s*wp::min\([^;]+;",
        re.MULTILINE,
    )
    nefc_matches = list(nefc_anchor_re.finditer(wave_body))
    if len(nefc_matches) != 1:
        return wave_body, False
    base_ind = nefc_matches[0].group("indent")

    # 2. Match start_for_7 (alpha=0 pyramidal eval loop)
    loop7_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<start>var_\d+)\s*=\s*wp::add\(\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*"
        + re.escape(tid_emit)
        + r"\s*\);\s*\n"
        r"[ \t]*(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*(?P=start)\s*,\s*"
        + re.escape(nefc_emit)
        + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<d_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(d_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<fl_view>var_\d+)\s*=\s*wp::view\(\s*" + re.escape(floss_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<ja_addr>var_\d+)\s*=\s*wp::address\(\s*(?P<jaref_in>var_\w+)\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<jv_addr>var_\d+)\s*=\s*wp::address\(\s*(?P<jv_in>var_\w+)\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<d_val>var_\d+)\s*=\s*wp::load\(\s*(?P=d_addr)\s*,\s*" + re.escape(d_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<ja_val>var_\d+)\s*=\s*wp::load\(\s*(?P=ja_addr)\s*,\s*(?P=jaref_in)\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<jv_val>var_\d+)\s*=\s*wp::load\(\s*(?P=jv_addr)\s*,\s*(?P=jv_in)\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<res>var_\d+)\s*=\s*(?P<fn>_compute_efc_eval_pt_alpha_zero_pyramidal_\d+)\(\s*(?P=efcid)\s*,\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*"
        + re.escape(nf_emit)
        + r"\s*,\s*(?P=d_val)\s*,\s*(?P=fl_view)\s*,\s*(?P=ja_val)\s*,\s*(?P=jv_val)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<sum>var_\d+)\s*=\s*wp::add\(\s*(?P<acc>var_\d+)\s*,\s*(?P=res)\s*\);\s*\n"
        r"[ \t]*wp::assign\(\s*(?P=acc)\s*,\s*(?P=sum)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    m7_list = list(loop7_re.finditer(wave_body))
    if len(m7_list) != 1:
        return wave_body, False
    m7 = m7_list[0]
    jaref_in_label = m7.group("jaref_in")
    jv_in_label = m7.group("jv_in")
    fn_alpha0 = m7.group("fn")

    # 3. Match start_for_9 (lo_in single-alpha pyramidal eval loop)
    loop9_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<start>var_\d+)\s*=\s*wp::add\(\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*"
        + re.escape(tid_emit)
        + r"\s*\);\s*\n"
        r"[ \t]*(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*(?P=start)\s*,\s*"
        + re.escape(nefc_emit)
        + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<d_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(d_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<fl_view>var_\d+)\s*=\s*wp::view\(\s*" + re.escape(floss_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<ja_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jaref_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<jv_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jv_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<d_val>var_\d+)\s*=\s*wp::load\(\s*(?P=d_addr)\s*,\s*" + re.escape(d_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<ja_val>var_\d+)\s*=\s*wp::load\(\s*(?P=ja_addr)\s*,\s*" + re.escape(jaref_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<jv_val>var_\d+)\s*=\s*wp::load\(\s*(?P=jv_addr)\s*,\s*" + re.escape(jv_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<res>var_\d+)\s*=\s*(?P<fn>_compute_efc_eval_pt_pyramidal_\d+)\(\s*(?P=efcid)\s*,\s*(?P<alpha>var_\d+)\s*,\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*"
        + re.escape(nf_emit)
        + r"\s*,\s*(?P=d_val)\s*,\s*(?P=fl_view)\s*,\s*(?P=ja_val)\s*,\s*(?P=jv_val)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<sum>var_\d+)\s*=\s*wp::add\(\s*(?P<acc>var_\d+)\s*,\s*(?P=res)\s*\);\s*\n"
        r"[ \t]*wp::assign\(\s*(?P=acc)\s*,\s*(?P=sum)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    m9_list = list(loop9_re.finditer(wave_body))
    if len(m9_list) != 1:
        return wave_body, False
    m9 = m9_list[0]

    # 4. Match start_for_13 (3-alpha pyramidal eval loop inside LS_ITERATIONS loop)
    loop13_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<start>var_\d+)\s*=\s*wp::add\(\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*"
        + re.escape(tid_emit)
        + r"\s*\);\s*\n"
        r"[ \t]*(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*(?P=start)\s*,\s*"
        + re.escape(nefc_emit)
        + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<d_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(d_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<fl_view>var_\d+)\s*=\s*wp::view\(\s*" + re.escape(floss_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<ja_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jaref_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<jv_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jv_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<d_val>var_\d+)\s*=\s*wp::load\(\s*(?P=d_addr)\s*,\s*" + re.escape(d_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<ja_val>var_\d+)\s*=\s*wp::load\(\s*(?P=ja_addr)\s*,\s*" + re.escape(jaref_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<jv_val>var_\d+)\s*=\s*wp::load\(\s*(?P=jv_addr)\s*,\s*" + re.escape(jv_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<fn>_compute_efc_eval_pt_3alphas_pyramidal_\d+)\(\s*(?P=efcid)\s*,\s*(?P<a_lo>var_\d+)\s*,\s*(?P<a_hi>var_\d+)\s*,\s*(?P<a_mid>var_\d+)\s*,\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*"
        + re.escape(nf_emit)
        + r"\s*,\s*(?P=d_val)\s*,\s*(?P=fl_view)\s*,\s*(?P=ja_val)\s*,\s*(?P=jv_val)\s*,\s*(?P<r_lo>var_\d+)\s*,\s*(?P<r_hi>var_\d+)\s*,\s*(?P<r_mid>var_\d+)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<s_lo>var_\d+)\s*=\s*wp::add\(\s*(?P<acc_lo>var_\d+)\s*,\s*(?P=r_lo)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<s_hi>var_\d+)\s*=\s*wp::add\(\s*(?P<acc_hi>var_\d+)\s*,\s*(?P=r_hi)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<s_mid>var_\d+)\s*=\s*wp::add\(\s*(?P<acc_mid>var_\d+)\s*,\s*(?P=r_mid)\s*\);\s*\n"
        r"[ \t]*wp::assign\(\s*(?P=acc_lo)\s*,\s*(?P=s_lo)\s*\);\s*\n"
        r"[ \t]*wp::assign\(\s*(?P=acc_hi)\s*,\s*(?P=s_hi)\s*\);\s*\n"
        r"[ \t]*wp::assign\(\s*(?P=acc_mid)\s*,\s*(?P=s_mid)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    m13_list = list(loop13_re.finditer(wave_body))
    if len(m13_list) != 1:
        return wave_body, False
    m13 = m13_list[0]

    # 5. Match start_for_5 (equality constraints loop: for efcid in range(tid, ne, 32))
    loop5_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*"
        + re.escape(ne_emit)
        + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<jv_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jv_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<jv_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=jv_addr)\s*,\s*" + re.escape(jv_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<jv_cp>var_\d+)\s*=\s*wp::copy\(\s*(?P=jv_ld)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<d_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(d_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<d_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=d_addr)\s*,\s*" + re.escape(d_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<jvd>var_\d+)\s*=\s*wp::mul\(\s*(?P=jv_cp)\s*,\s*(?P=d_ld)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<ja_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jaref_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
        r"[ \t]*(?P<ja_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=ja_addr)\s*,\s*" + re.escape(jaref_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"[ \t]*(?P<t0>var_\d+)\s*=\s*wp::mul\(\s*(?P=jvd)\s*,\s*(?P=ja_ld)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<half_jv>var_\d+)\s*=\s*wp::mul\(\s*var_\d+\s*,\s*(?P=jv_cp)\s*\);\s*\n"
        r"[ \t]*(?P<t1>var_\d+)\s*=\s*wp::mul\(\s*(?P=half_jv)\s*,\s*(?P=jvd)\s*\);\s*\n"
        r"[ \t]*(?P<v2>var_\d+)\s*=\s*wp::vec_t<2,\s*wp::float32>\(\s*(?P=t0)\s*,\s*(?P=t1)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<sum>var_\d+)\s*=\s*wp::add\(\s*(?P<acc>var_\d+)\s*,\s*(?P=v2)\s*\);\s*\n"
        r"(?:[ \t]*wp::assign\(\s*var_\d+\s*,\s*(?P=jv_cp)\s*\);\s*\n)?"
        r"[ \t]*wp::assign\(\s*(?P=acc)\s*,\s*(?P=sum)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    m5_list = list(loop5_re.finditer(wave_body))
    if len(m5_list) != 1:
        return wave_body, False
    m5 = m5_list[0]

    # 6. Match epilogue (either start_for_17 for _wave32_packed OR fused loop for _efc_fused)
    if not is_efc_fused:
        loop17_re = re.compile(
            r"(?P<indent>[ \t]*)(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
            r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
            + re.escape(tid_emit)
            + r"\s*,\s*"
            + re.escape(nefc_emit)
            + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
            r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
            r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
            r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
            r"(?:[ \t]*//[^\n]*\n)*"
            r"[ \t]*(?P<jv_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(jv_in_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=efcid)\s*\);\s*\n"
            r"[ \t]*(?P<jv_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=jv_addr)\s*,\s*" + re.escape(jv_in_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
            r"[ \t]*(?P<mul>var_\d+)\s*=\s*wp::mul\(\s*(?P<alpha>var_\d+)\s*,\s*(?P=jv_ld)\s*\);\s*\n"
            r"[ \t]*(?:wp::hip_atomic_add_lane_exclusive\(\s*&wp::index\(\s*(?P<jaref_out1>var_\w+)\s*,\s*"
            + re.escape(w_emit)
            + r"\s*,\s*(?P=efcid)\s*\)\s*,\s*(?P=mul)\s*\)|var_\d+\s*=\s*wp::atomic_add\(\s*(?P<jaref_out2>var_\w+)\s*,\s*"
            + re.escape(w_emit)
            + r"\s*,\s*(?P=efcid)\s*,\s*(?P=mul)\s*\));\s*\n"
            r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
            r"[ \t]*end_for_(?P=lid):;"
        )
        m17_list = list(loop17_re.finditer(wave_body))
        if len(m17_list) != 1:
            return wave_body, False
        m17 = m17_list[0]
        jaref_out_label = m17.group("jaref_out1") or m17.group("jaref_out2")
        alpha_emit = m17.group("alpha")
    else:
        fused_ep_re = re.compile(
            r"^(?P<indent>[ \t]*)for\s*\(\s*wp::int32\s+_wp_base\s*=\s*0;\s*_wp_base\s*<\s*_wp_nefc;\s*_wp_base\s*\+=\s*32\s*\)\s*\{\n"
            r"(?P<body>.*?)"
            r"^(?P=indent)\}(?=\n)",
            re.DOTALL | re.MULTILINE,
        )
        mep_list = list(fused_ep_re.finditer(wave_body))
        if len(mep_list) != 1:
            return wave_body, False
        mep = mep_list[0]
        ja_out_all = re.findall(r"wp::address\(\s*(var_\w+)\s*,\s*_wp_w\s*,\s*_wp_efcid\s*\)", mep.group("body"))
        if len(ja_out_all) < 2:
            return wave_body, False
        jaref_out_label = ja_out_all[1]

    # 7. Optional match for FUSE_JV sparse row dot loop (start_for_1)
    fuse_jv_re = re.compile(
        r"(?P<indent>[ \t]*)(?:if\s*\(\s*(?P<cond>var_\d+)\s*\)\s*\{\s*\n)?"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*"
        + re.escape(nefc_emit)
        + r"\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<efcid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<jv_var>var_\d+)\s*=\s*(?P<sdot>_sparse_row_dot_\d+)\(\s*"
        r"(?P<rownnz>var_\w+)\s*,\s*(?P<rowadr>var_\w+)\s*,\s*(?P<colind>var_\w+)\s*,\s*(?P<Jval>var_\w+)\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=efcid)\s*,\s*(?P<search>var_\w+)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*wp::array_store\(\s*(?P<jv_out>var_\w+)\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=efcid)\s*,\s*(?P=jv_var)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;\s*\n"
        r"(?:[ \t]*\}\s*\n)?"
        r"(?:[ \t]*//[^\n]*\n)*"
        r'[ \t]*\{\s*asm volatile\("" ::: "memory"\);\s*__builtin_amdgcn_wave_barrier\(\);\s*\}'
    )
    m_fjv_list = list(fuse_jv_re.finditer(wave_body))
    m_fjv = m_fjv_list[0] if len(m_fjv_list) == 1 else None

    # 8. Optional match for start_for_3 (dofid in range(tid, nv, 32)) to get nv_emit and reuse _wp_rc_s0/_wp_rc_s1
    nv_emit = None
    m3 = None
    if m_fjv is not None:
        search_label = m_fjv.group("search")
        loop3_re = re.compile(
            r"(?P<indent>[ \t]*)(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
            r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
            + re.escape(tid_emit)
            + r"\s*,\s*(?P<nv>var_\w+)\s*,\s*(?P=bdim)\s*\);\s*\n"
            r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
            r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
            r"[ \t]*(?P<dofid>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
            r"(?:[ \t]*//[^\n]*\n)*"
            r"[ \t]*(?P<s_addr>var_\d+)\s*=\s*wp::address\(\s*" + re.escape(search_label) + r"\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=dofid)\s*\);\s*\n"
            r"[ \t]*(?P<s_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=s_addr)\s*,\s*" + re.escape(search_label) + r"\s*,\s*var_\d+\s*\);\s*\n"
            r"[ \t]*(?P<s_cp>var_\d+)\s*=\s*wp::copy\(\s*(?P=s_ld)\s*\);\s*\n"
            r"(?:[ \t]*//[^\n]*\n)*"
            r"[ \t]*(?P<ma_addr>var_\d+)\s*=\s*wp::address\(\s*(?P<ma_arr>var_\w+)\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=dofid)\s*\);\s*\n"
            r"[ \t]*(?P<qs_addr>var_\d+)\s*=\s*wp::address\(\s*(?P<qs_arr>var_\w+)\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=dofid)\s*\);\s*\n"
            r"[ \t]*(?P<ma_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=ma_addr)\s*,\s*(?P=ma_arr)\s*,\s*var_\d+\s*\);\s*\n"
            r"[ \t]*(?P<qs_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=qs_addr)\s*,\s*(?P=qs_arr)\s*,\s*var_\d+\s*\);\s*\n"
            r"[ \t]*(?P<diff>var_\d+)\s*=\s*wp::sub\(\s*(?P=ma_ld)\s*,\s*(?P=qs_ld)\s*\);\s*\n"
            r"[ \t]*(?P<t0>var_\d+)\s*=\s*wp::mul\(\s*(?P=s_cp)\s*,\s*(?P=diff)\s*\);\s*\n"
            r"(?:[ \t]*//[^\n]*\n)*"
            r"[ \t]*(?P<hs>var_\d+)\s*=\s*wp::mul\(\s*var_\d+\s*,\s*(?P=s_cp)\s*\);\s*\n"
            r"[ \t]*(?P<mv_addr>var_\d+)\s*=\s*wp::address\(\s*(?P<mv_arr>var_\w+)\s*,\s*" + re.escape(w_emit) + r"\s*,\s*(?P=dofid)\s*\);\s*\n"
            r"[ \t]*(?P<mv_ld>var_\d+)\s*=\s*wp::load\(\s*(?P=mv_addr)\s*,\s*(?P=mv_arr)\s*,\s*var_\d+\s*\);\s*\n"
            r"[ \t]*(?P<t1>var_\d+)\s*=\s*wp::mul\(\s*(?P=hs)\s*,\s*(?P=mv_ld)\s*\);\s*\n"
            r"[ \t]*(?P<v2>var_\d+)\s*=\s*wp::vec_t<2,\s*wp::float32>\(\s*(?P=t0)\s*,\s*(?P=t1)\s*\);\s*\n"
            r"(?:[ \t]*//[^\n]*\n)*"
            r"[ \t]*(?P<sum>var_\d+)\s*=\s*wp::add\(\s*(?P<acc>var_\d+)\s*,\s*(?P=v2)\s*\);\s*\n"
            r"[ \t]*wp::assign\(\s*(?P=acc)\s*,\s*(?P=sum)\s*\);\s*\n"
            r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
            r"[ \t]*end_for_(?P=lid):;"
        )
        m3_list = list(loop3_re.finditer(wave_body))
        if len(m3_list) == 1:
            m3 = m3_list[0]
            nv_emit = m3.group("nv")

    # Ensure strict loop ordering so cache load happens before all reads and after any dense FUSE_JV write.
    if not (nefc_matches[0].end() < m5.start() < m7.start() < m9.start() < m13.start()):
        return wave_body, False

    # Build minimal prologue snippet inserted right after nefc = wp::min(...)
    # Keep ONLY the regcache arrays and scalar bounds live across start_for_11 so SGPR spills stay minimal.
    bi = base_ind
    prologue_lines = [
        f"{bi}const wp::int32 _wp_rc_w = {w_emit};",
        f"{bi}const wp::int32 _wp_rc_tid = {tid_emit};",
        f"{bi}const wp::int32 _wp_rc_ne = {ne_emit};",
        f"{bi}const wp::int32 _wp_rc_nf = {nf_emit};",
        f"{bi}const wp::int32 _wp_rc_nenf = _wp_rc_ne + _wp_rc_nf;",
        f"{bi}const wp::int32 _wp_rc_nefc = {nefc_emit};",
        f"{bi}const size_t _wp_rc_wu = static_cast<size_t>(_wp_rc_w);",
    ]
    if m_fjv is not None:
        jv_out_label = m_fjv.group("jv_out")
        prologue_lines.append(
            f"{bi}const bool _wp_rc_enabled = (_wp_rc_nefc <= 128) && ({d_label}.strides[1] == 4) && ({floss_label}.strides[1] == 4) && ({jaref_in_label}.strides[1] == 4) && ({jaref_out_label}.strides[1] == 4) && ({jv_in_label}.strides[1] == 4) && ({jv_out_label}.strides[1] == 4) && ({jv_in_label}.data == {jv_out_label}.data) && ({jaref_in_label}.data == {jaref_out_label}.data);"
        )
    else:
        prologue_lines.append(
            f"{bi}const bool _wp_rc_enabled = (_wp_rc_nefc <= 128) && ({d_label}.strides[1] == 4) && ({floss_label}.strides[1] == 4) && ({jaref_in_label}.strides[1] == 4) && ({jaref_out_label}.strides[1] == 4) && ({jv_in_label}.strides[1] == 4) && ({jaref_in_label}.data == {jaref_out_label}.data);"
        )

    prologue_lines.extend([
        f"{bi}const wp::int32 _wp_rc_nchunks = (_wp_rc_nefc + 31) >> 5;",
        f"{bi}wp::float32 _wp_rc_D0 = 0.0f, _wp_rc_D1 = 0.0f, _wp_rc_D2 = 0.0f, _wp_rc_D3 = 0.0f;",
        f"{bi}wp::float32 _wp_rc_Ja0 = 0.0f, _wp_rc_Ja1 = 0.0f, _wp_rc_Ja2 = 0.0f, _wp_rc_Ja3 = 0.0f;",
        f"{bi}wp::float32 _wp_rc_jv0 = 0.0f, _wp_rc_jv1 = 0.0f, _wp_rc_jv2 = 0.0f, _wp_rc_jv3 = 0.0f;",
        f"{bi}wp::float32 _wp_rc_fl0 = 0.0f, _wp_rc_fl1 = 0.0f, _wp_rc_fl2 = 0.0f, _wp_rc_fl3 = 0.0f;",
    ])

    if m_fjv is not None and nv_emit is not None:
        search_label = m_fjv.group("search")
        prologue_lines.extend([
            f"{bi}const bool _wp_rc_s_cached = ({nv_emit} <= 64) && ({search_label}.strides[1] == 4);",
            f"{bi}wp::float32 _wp_rc_s0 = 0.0f;",
            f"{bi}wp::float32 _wp_rc_s1 = 0.0f;",
            f"{bi}if (_wp_rc_s_cached) {{",
            f"{bi}    const wp::float32* const _wp_s_ptr = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({search_label}.data) + _wp_rc_wu * static_cast<size_t>({search_label}.strides[0]));",
            f"{bi}    if (_wp_rc_tid < {nv_emit}) _wp_rc_s0 = _wp_s_ptr[_wp_rc_tid];",
            f"{bi}    if (_wp_rc_tid + 32 < {nv_emit}) _wp_rc_s1 = _wp_s_ptr[_wp_rc_tid + 32];",
            f"{bi}}}",
        ])

    def _emit_load_cache(indent: str, load_jv: bool) -> list[str]:
        lines = [
            f"{indent}if (_wp_rc_enabled) {{",
            f"{indent}    const wp::float32* const _pD = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({d_label}.data) + _wp_rc_wu * static_cast<size_t>({d_label}.strides[0]));",
            f"{indent}    const wp::float32* const _pJa = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({jaref_in_label}.data) + _wp_rc_wu * static_cast<size_t>({jaref_in_label}.strides[0]));",
            f"{indent}    const wp::float32* const _pJv = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({jv_in_label}.data) + _wp_rc_wu * static_cast<size_t>({jv_in_label}.strides[0]));",
            f"{indent}    const wp::float32* const _pFl = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({floss_label}.data) + _wp_rc_wu * static_cast<size_t>({floss_label}.strides[0]));",
            f"{indent}    #pragma nounroll",
            f"{indent}    for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{",
            f"{indent}        const wp::int32 _e = _wp_rc_tid + (_k << 5);",
            f"{indent}        if (_e < _wp_rc_nefc) {{",
            f"{indent}            const wp::float32 _d = _pD[_e];",
            f"{indent}            const wp::float32 _ja = _pJa[_e];",
            f"{indent}            const wp::float32 _fl = (_e >= _wp_rc_ne && _e < _wp_rc_nenf) ? _pFl[_e] : 0.0f;",
            f"{indent}            if (_k == 0) {{ _wp_rc_D0 = _d; _wp_rc_Ja0 = _ja; _wp_rc_fl0 = _fl; }}",
            f"{indent}            else if (_k == 1) {{ _wp_rc_D1 = _d; _wp_rc_Ja1 = _ja; _wp_rc_fl1 = _fl; }}",
            f"{indent}            else if (_k == 2) {{ _wp_rc_D2 = _d; _wp_rc_Ja2 = _ja; _wp_rc_fl2 = _fl; }}",
            f"{indent}            else {{ _wp_rc_D3 = _d; _wp_rc_Ja3 = _ja; _wp_rc_fl3 = _fl; }}",
        ]
        if load_jv:
            lines.extend([
                f"{indent}            const wp::float32 _jv = _pJv[_e];",
                f"{indent}            if (_k == 0) _wp_rc_jv0 = _jv; else if (_k == 1) _wp_rc_jv1 = _jv; else if (_k == 2) _wp_rc_jv2 = _jv; else _wp_rc_jv3 = _jv;",
            ])
        else:
            lines.extend([
                f"{indent}            if (!_wp_rc_recomp) {{",
                f"{indent}                const wp::float32 _jv = _pJv[_e];",
                f"{indent}                if (_k == 0) _wp_rc_jv0 = _jv; else if (_k == 1) _wp_rc_jv1 = _jv; else if (_k == 2) _wp_rc_jv2 = _jv; else _wp_rc_jv3 = _jv;",
                f"{indent}            }}",
            ])
        lines.extend([
            f"{indent}        }}",
            f"{indent}    }}",
            f"{indent}}}",
        ])
        return lines

    # When m_fjv is None, a dense FUSE_JV loop may still compute ctx_jv_out between
    # nefc and start_for_5; defer _emit_load_cache(load_jv=True) until right before
    # start_for_5 (after FUSE_JV's wave_barrier) so _wp_rc_jv0..3 never read stale jv.
    # Apply replacements from bottom to top (using span offsets on original wave_body)
    replacements: list[tuple[int, int, str]] = []

    # Anchor insertion
    replacements.append((nefc_matches[0].end(), nefc_matches[0].end(), "\n" + "\n".join(prologue_lines)))

    # FUSE_JV replacement (if matched)
    if m_fjv is not None:
        fi = m_fjv.group("indent")
        cond = m_fjv.group("cond") or "true"
        rownnz_l = m_fjv.group("rownnz")
        rowadr_l = m_fjv.group("rowadr")
        colind_l = m_fjv.group("colind")
        Jval_l = m_fjv.group("Jval")
        search_l = m_fjv.group("search")
        jv_out_l = m_fjv.group("jv_out")
        sdot_fn = m_fjv.group("sdot")
        use_scache = nv_emit is not None

        def _wave_uniform_dot_body(ei_expr: str, indent: str) -> str:
            if use_scache:
                return (
                    f"{indent}const bool _inb = ({ei_expr} < _wp_rc_nefc);\n"
                    f"{indent}const wp::int32 _nnz = _inb ? _pRnnz[{ei_expr}] : 0;\n"
                    f"{indent}const wp::int32 _adr = _inb ? _pRadr[{ei_expr}] : 0;\n"
                    f"{indent}wp::float32 _dot = 0.0f;\n"
                    f"{indent}if (_wp_rc_s_cached) {{\n"
                    f"{indent}    wp::int32 _max_nnz = _nnz;\n"
                    f"{indent}    _max_nnz = wp::max(_max_nnz, __shfl_xor(_max_nnz, 16, 32));\n"
                    f"{indent}    _max_nnz = wp::max(_max_nnz, __shfl_xor(_max_nnz, 8, 32));\n"
                    f"{indent}    _max_nnz = wp::max(_max_nnz, __shfl_xor(_max_nnz, 4, 32));\n"
                    f"{indent}    _max_nnz = wp::max(_max_nnz, __shfl_xor(_max_nnz, 2, 32));\n"
                    f"{indent}    _max_nnz = wp::max(_max_nnz, __shfl_xor(_max_nnz, 1, 32));\n"
                    f"{indent}    const wp::int32* const _pCol_r = _pCol + _adr;\n"
                    f"{indent}    const wp::float32* const _pJ_r = _pJ + _adr;\n"
                    f"{indent}    wp::int32 _j = 0;\n"
                    f"{indent}    for (; _j + 4 <= _max_nnz; _j += 4) {{\n"
                    f"{indent}        wp::int32 _c0 = 0, _c1 = 0, _c2 = 0, _c3 = 0;\n"
                    f"{indent}        wp::float32 _w0 = 0.0f, _w1 = 0.0f, _w2 = 0.0f, _w3 = 0.0f;\n"
                    f"{indent}        if (_j + 4 <= _nnz) {{\n"
                    f"{indent}            _c0 = _pCol_r[_j]; _c1 = _pCol_r[_j + 1]; _c2 = _pCol_r[_j + 2]; _c3 = _pCol_r[_j + 3];\n"
                    f"{indent}            _w0 = _pJ_r[_j];   _w1 = _pJ_r[_j + 1];   _w2 = _pJ_r[_j + 2];   _w3 = _pJ_r[_j + 3];\n"
                    f"{indent}        }} else {{\n"
                    f"{indent}            if (_j < _nnz)     {{ _c0 = _pCol_r[_j];     _w0 = _pJ_r[_j]; }}\n"
                    f"{indent}            if (_j + 1 < _nnz) {{ _c1 = _pCol_r[_j + 1]; _w1 = _pJ_r[_j + 1]; }}\n"
                    f"{indent}            if (_j + 2 < _nnz) {{ _c2 = _pCol_r[_j + 2]; _w2 = _pJ_r[_j + 2]; }}\n"
                    f"{indent}        }}\n"
                    f"{indent}        const wp::float32 _s0a = __shfl(_wp_rc_s0, _c0 & 31, 32), _s0b = __shfl(_wp_rc_s1, _c0 & 31, 32);\n"
                    f"{indent}        const wp::float32 _s1a = __shfl(_wp_rc_s0, _c1 & 31, 32), _s1b = __shfl(_wp_rc_s1, _c1 & 31, 32);\n"
                    f"{indent}        const wp::float32 _s2a = __shfl(_wp_rc_s0, _c2 & 31, 32), _s2b = __shfl(_wp_rc_s1, _c2 & 31, 32);\n"
                    f"{indent}        const wp::float32 _s3a = __shfl(_wp_rc_s0, _c3 & 31, 32), _s3b = __shfl(_wp_rc_s1, _c3 & 31, 32);\n"
                    f"{indent}        _dot += _w0 * ((_c0 < 32) ? _s0a : _s0b);\n"
                    f"{indent}        _dot += _w1 * ((_c1 < 32) ? _s1a : _s1b);\n"
                    f"{indent}        _dot += _w2 * ((_c2 < 32) ? _s2a : _s2b);\n"
                    f"{indent}        _dot += _w3 * ((_c3 < 32) ? _s3a : _s3b);\n"
                    f"{indent}    }}\n"
                    f"{indent}    for (; _j < _max_nnz; ++_j) {{\n"
                    f"{indent}        const bool _act = (_j < _nnz);\n"
                    f"{indent}        const wp::int32 _col = _act ? _pCol_r[_j] : 0;\n"
                    f"{indent}        const wp::float32 _jv_w = _act ? _pJ_r[_j] : 0.0f;\n"
                    f"{indent}        const wp::int32 _ln = _col & 31;\n"
                    f"{indent}        const wp::float32 _sv0 = __shfl(_wp_rc_s0, _ln, 32);\n"
                    f"{indent}        const wp::float32 _sv1 = __shfl(_wp_rc_s1, _ln, 32);\n"
                    f"{indent}        _dot += _jv_w * ((_col < 32) ? _sv0 : _sv1);\n"
                    f"{indent}    }}\n"
                    f"{indent}}} else if (_inb) {{\n"
                    f"{indent}    const char* const _sb = reinterpret_cast<const char*>({search_l}.data) + _wp_rc_wu * static_cast<size_t>({search_l}.strides[0]);\n"
                    f"{indent}    const wp::int32 _ss1 = {search_l}.strides[1];\n"
                    f"{indent}    #pragma clang loop unroll_count(4)\n"
                    f"{indent}    for (wp::int32 _j = 0; _j < _nnz; ++_j) {{\n"
                    f"{indent}        const wp::int32 _sid = _adr + _j;\n"
                    f"{indent}        const wp::int32 _col = _pCol[_sid];\n"
                    f"{indent}        _dot += _pJ[_sid] * *reinterpret_cast<const wp::float32*>(_sb + static_cast<size_t>(_col) * static_cast<size_t>(_ss1));\n"
                    f"{indent}    }}\n"
                    f"{indent}}}\n"
                )
            return (
                f"{indent}const bool _inb = ({ei_expr} < _wp_rc_nefc);\n"
                f"{indent}wp::float32 _dot = _inb ? {sdot_fn}({rownnz_l}, {rowadr_l}, {colind_l}, {Jval_l}, _wp_rc_w, {ei_expr}, {search_l}) : 0.0f;\n"
            )

        fjv_code = (
            f"{fi}{{\n"
            f"{fi}    const bool _wp_rc_recomp = ({cond});\n"
            f"{fi}    if (_wp_rc_recomp) {{\n"
            f"{fi}        const bool _wp_sp_contig = ({rownnz_l}.strides[1] == 4) && ({rowadr_l}.strides[1] == 4) && ({colind_l}.strides[2] == 4) && ({Jval_l}.strides[2] == 4);\n"
            f"{fi}        if (_wp_sp_contig) {{\n"
            f"{fi}            const wp::int32* const _pRnnz = reinterpret_cast<const wp::int32*>(reinterpret_cast<const char*>({rownnz_l}.data) + _wp_rc_wu * static_cast<size_t>({rownnz_l}.strides[0]));\n"
            f"{fi}            const wp::int32* const _pRadr = reinterpret_cast<const wp::int32*>(reinterpret_cast<const char*>({rowadr_l}.data) + _wp_rc_wu * static_cast<size_t>({rowadr_l}.strides[0]));\n"
            f"{fi}            const wp::int32* const _pCol = reinterpret_cast<const wp::int32*>(reinterpret_cast<const char*>({colind_l}.data) + _wp_rc_wu * static_cast<size_t>({colind_l}.strides[0]));\n"
            f"{fi}            const wp::float32* const _pJ = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({Jval_l}.data) + _wp_rc_wu * static_cast<size_t>({Jval_l}.strides[0]));\n"
            f"{fi}            char* const _jv_out_b = reinterpret_cast<char*>({jv_out_l}.data) + _wp_rc_wu * static_cast<size_t>({jv_out_l}.strides[0]);\n"
            f"{fi}            const wp::int32 _jv_out_s1 = {jv_out_l}.strides[1];\n"
            f"{fi}            #pragma nounroll\n"
            f"{fi}            for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
            f"{fi}                const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
            + _wave_uniform_dot_body("_e", f"{fi}                ")
            + f"{fi}                if (_inb) {{\n"
            f"{fi}                    *reinterpret_cast<wp::float32*>(_jv_out_b + static_cast<size_t>(_e) * static_cast<size_t>(_jv_out_s1)) = _dot;\n"
            f"{fi}                    if (_wp_rc_enabled) {{\n"
            f"{fi}                        if (_k == 0) _wp_rc_jv0 = _dot; else if (_k == 1) _wp_rc_jv1 = _dot; else if (_k == 2) _wp_rc_jv2 = _dot; else _wp_rc_jv3 = _dot;\n"
            f"{fi}                    }}\n"
            f"{fi}                }}\n"
            f"{fi}            }}\n"
            f"{fi}        }} else {{\n"
            f"{fi}            for (wp::int32 _e = _wp_rc_tid; _e < _wp_rc_nefc; _e += 32) {{\n"
            f"{fi}                wp::float32 _dot = {sdot_fn}({rownnz_l}, {rowadr_l}, {colind_l}, {Jval_l}, _wp_rc_w, _e, {search_l});\n"
            f"{fi}                wp::array_store({jv_out_l}, _wp_rc_w, _e, _dot);\n"
            f"{fi}            }}\n"
            f"{fi}            if (_wp_rc_enabled) {{\n"
            f"{fi}                const wp::float32* const _pJv = reinterpret_cast<const wp::float32*>(reinterpret_cast<const char*>({jv_in_label}.data) + _wp_rc_wu * static_cast<size_t>({jv_in_label}.strides[0]));\n"
            f"{fi}                #pragma nounroll\n"
            f"{fi}                for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
            f"{fi}                    const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
            f"{fi}                    if (_e < _wp_rc_nefc) {{\n"
            f"{fi}                        const wp::float32 _jv = _pJv[_e];\n"
            f"{fi}                        if (_k == 0) _wp_rc_jv0 = _jv; else if (_k == 1) _wp_rc_jv1 = _jv; else if (_k == 2) _wp_rc_jv2 = _jv; else _wp_rc_jv3 = _jv;\n"
            f"{fi}                    }}\n"
            f"{fi}                }}\n"
            f"{fi}            }}\n"
            f"{fi}        }}\n"
            f"{fi}    }}\n"
            + "\n".join(_emit_load_cache(f"{fi}    ", load_jv=False))
            + "\n"
            f"{fi}    if (!_wp_rc_enabled) {{\n"
            f'{fi}        {{ asm volatile("" ::: "memory"); __builtin_amdgcn_wave_barrier(); }}\n'
            f"{fi}    }}\n"
            f"{fi}}}"
        )
        replacements.append((m_fjv.start(), m_fjv.end(), fjv_code))

    # start_for_3 replacement (reuse _wp_rc_s0/_wp_rc_s1 when _wp_rc_s_cached)
    if m3 is not None:
        i3 = m3.group("indent")
        ma_arr = m3.group("ma_arr")
        qs_arr = m3.group("qs_arr")
        mv_arr = m3.group("mv_arr")
        acc3 = m3.group("acc")
        search_l3 = m_fjv.group("search")
        loop3_code = (
            f"{i3}{{\n"
            f"{i3}    const char* const _ma_b = reinterpret_cast<const char*>({ma_arr}.data) + _wp_rc_wu * static_cast<size_t>({ma_arr}.strides[0]);\n"
            f"{i3}    const wp::int32 _ma_s1 = {ma_arr}.strides[1];\n"
            f"{i3}    const char* const _qs_b = reinterpret_cast<const char*>({qs_arr}.data) + _wp_rc_wu * static_cast<size_t>({qs_arr}.strides[0]);\n"
            f"{i3}    const wp::int32 _qs_s1 = {qs_arr}.strides[1];\n"
            f"{i3}    const char* const _mv_b = reinterpret_cast<const char*>({mv_arr}.data) + _wp_rc_wu * static_cast<size_t>({mv_arr}.strides[0]);\n"
            f"{i3}    const wp::int32 _mv_s1 = {mv_arr}.strides[1];\n"
            f"{i3}    if (_wp_rc_s_cached) {{\n"
            f"{i3}        if (_wp_rc_tid < {nv_emit}) {{\n"
            f"{i3}            const wp::float32 _ma = *reinterpret_cast<const wp::float32*>(_ma_b + static_cast<size_t>(_wp_rc_tid) * static_cast<size_t>(_ma_s1));\n"
            f"{i3}            const wp::float32 _qs = *reinterpret_cast<const wp::float32*>(_qs_b + static_cast<size_t>(_wp_rc_tid) * static_cast<size_t>(_qs_s1));\n"
            f"{i3}            const wp::float32 _mv = *reinterpret_cast<const wp::float32*>(_mv_b + static_cast<size_t>(_wp_rc_tid) * static_cast<size_t>(_mv_s1));\n"
            f"{i3}            {acc3} = wp::add({acc3}, wp::vec_t<2, wp::float32>(_wp_rc_s0 * (_ma - _qs), 0.5f * _wp_rc_s0 * _mv));\n"
            f"{i3}        }}\n"
            f"{i3}        if (_wp_rc_tid + 32 < {nv_emit}) {{\n"
            f"{i3}            const wp::int32 _d1 = _wp_rc_tid + 32;\n"
            f"{i3}            const wp::float32 _ma = *reinterpret_cast<const wp::float32*>(_ma_b + static_cast<size_t>(_d1) * static_cast<size_t>(_ma_s1));\n"
            f"{i3}            const wp::float32 _qs = *reinterpret_cast<const wp::float32*>(_qs_b + static_cast<size_t>(_d1) * static_cast<size_t>(_qs_s1));\n"
            f"{i3}            const wp::float32 _mv = *reinterpret_cast<const wp::float32*>(_mv_b + static_cast<size_t>(_d1) * static_cast<size_t>(_mv_s1));\n"
            f"{i3}            {acc3} = wp::add({acc3}, wp::vec_t<2, wp::float32>(_wp_rc_s1 * (_ma - _qs), 0.5f * _wp_rc_s1 * _mv));\n"
            f"{i3}        }}\n"
            f"{i3}    }} else {{\n"
            f"{i3}        const char* const _sb = reinterpret_cast<const char*>({search_l3}.data) + _wp_rc_wu * static_cast<size_t>({search_l3}.strides[0]);\n"
            f"{i3}        const wp::int32 _ss1 = {search_l3}.strides[1];\n"
            f"{i3}        for (wp::int32 _d = _wp_rc_tid; _d < {nv_emit}; _d += 32) {{\n"
            f"{i3}            const wp::float32 _sv = *reinterpret_cast<const wp::float32*>(_sb + static_cast<size_t>(_d) * static_cast<size_t>(_ss1));\n"
            f"{i3}            const wp::float32 _ma = *reinterpret_cast<const wp::float32*>(_ma_b + static_cast<size_t>(_d) * static_cast<size_t>(_ma_s1));\n"
            f"{i3}            const wp::float32 _qs = *reinterpret_cast<const wp::float32*>(_qs_b + static_cast<size_t>(_d) * static_cast<size_t>(_qs_s1));\n"
            f"{i3}            const wp::float32 _mv = *reinterpret_cast<const wp::float32*>(_mv_b + static_cast<size_t>(_d) * static_cast<size_t>(_mv_s1));\n"
            f"{i3}            {acc3} = wp::add({acc3}, wp::vec_t<2, wp::float32>(_sv * (_ma - _qs), 0.5f * _sv * _mv));\n"
            f"{i3}        }}\n"
            f"{i3}    }}\n"
            f"{i3}}}"
        )
        replacements.append((m3.start(), m3.end(), loop3_code))

    # start_for_5 replacement (equality constraints)
    i5 = m5.group("indent")
    acc5 = m5.group("acc")
    deferred_load_prefix = ("\n".join(_emit_load_cache(i5, load_jv=True)) + "\n") if m_fjv is None else ""
    loop5_code = (
        deferred_load_prefix
        + f"{i5}if (_wp_rc_ne > 0) {{\n"
        f"{i5}    if (_wp_rc_enabled) {{\n"
        f"{i5}        #pragma nounroll\n"
        f"{i5}        for (wp::int32 _k = 0; _k < ((_wp_rc_ne + 31) >> 5); ++_k) {{\n"
        f"{i5}            const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
        f"{i5}            if (_e < _wp_rc_ne) {{\n"
        f"{i5}                const wp::float32 _jv = (_k == 0) ? _wp_rc_jv0 : ((_k == 1) ? _wp_rc_jv1 : ((_k == 2) ? _wp_rc_jv2 : _wp_rc_jv3));\n"
        f"{i5}                const wp::float32 _d = (_k == 0) ? _wp_rc_D0 : ((_k == 1) ? _wp_rc_D1 : ((_k == 2) ? _wp_rc_D2 : _wp_rc_D3));\n"
        f"{i5}                const wp::float32 _ja = (_k == 0) ? _wp_rc_Ja0 : ((_k == 1) ? _wp_rc_Ja1 : ((_k == 2) ? _wp_rc_Ja2 : _wp_rc_Ja3));\n"
        f"{i5}                const wp::float32 _jvd = _jv * _d;\n"
        f"{i5}                {acc5} = wp::add({acc5}, wp::vec_t<2, wp::float32>(_jvd * _ja, 0.5f * _jv * _jvd));\n"
        f"{i5}            }}\n"
        f"{i5}        }}\n"
        f"{i5}    }} else {{\n"
        f"{i5}        for (wp::int32 _e = _wp_rc_tid; _e < _wp_rc_ne; _e += 32) {{\n"
        f"{i5}            const wp::float32 _jv = *wp::address({jv_in_label}, _wp_rc_w, _e);\n"
        f"{i5}            const wp::float32 _d = *wp::address({d_label}, _wp_rc_w, _e);\n"
        f"{i5}            const wp::float32 _ja = *wp::address({jaref_in_label}, _wp_rc_w, _e);\n"
        f"{i5}            const wp::float32 _jvd = _jv * _d;\n"
        f"{i5}            {acc5} = wp::add({acc5}, wp::vec_t<2, wp::float32>(_jvd * _ja, 0.5f * _jv * _jvd));\n"
        f"{i5}        }}\n"
        f"{i5}    }}\n"
        f"{i5}}}"
    )
    replacements.append((m5.start(), m5.end(), loop5_code))

    # start_for_7 replacement (alpha=0 pyramidal eval)
    i7 = m7.group("indent")
    acc7 = m7.group("acc")
    efcid7 = m7.group("efcid")
    loop7_code = (
        f"{i7}{efcid7} = 0;\n"
        f"{i7}if (_wp_rc_enabled) {{\n"
        f"{i7}    #pragma nounroll\n"
        f"{i7}    for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
        f"{i7}        const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
        f"{i7}        if (_e >= _wp_rc_ne && _e < _wp_rc_nefc) {{\n"
        f"{i7}            const wp::float32 _d = (_k == 0) ? _wp_rc_D0 : ((_k == 1) ? _wp_rc_D1 : ((_k == 2) ? _wp_rc_D2 : _wp_rc_D3));\n"
        f"{i7}            const wp::float32 _ja = (_k == 0) ? _wp_rc_Ja0 : ((_k == 1) ? _wp_rc_Ja1 : ((_k == 2) ? _wp_rc_Ja2 : _wp_rc_Ja3));\n"
        f"{i7}            const wp::float32 _jv = (_k == 0) ? _wp_rc_jv0 : ((_k == 1) ? _wp_rc_jv1 : ((_k == 2) ? _wp_rc_jv2 : _wp_rc_jv3));\n"
        f"{i7}            wp::float32 _fl = (_k == 0) ? _wp_rc_fl0 : ((_k == 1) ? _wp_rc_fl1 : ((_k == 2) ? _wp_rc_fl2 : _wp_rc_fl3));\n"
        f"{i7}            wp::array_t<wp::float32> _fl_a;\n"
        f"{i7}            _fl_a.data = &_fl;\n"
        f"{i7}            _fl_a.strides[0] = 0;\n"
        f"{i7}            _fl_a.shape.dims[0] = 1024;\n"
        f"{i7}            _fl_a.ndim = 1;\n"
        f"{i7}            {acc7} = wp::add({acc7}, {fn_alpha0}(_e, _wp_rc_ne, _wp_rc_nf, _d, _fl_a, _ja, _jv));\n"
        f"{i7}        }}\n"
        f"{i7}    }}\n"
        f"{i7}}} else {{\n"
        f"{i7}    const wp::array_t<wp::float32> _fl_fb = wp::view({floss_label}, _wp_rc_w);\n"
        f"{i7}    for (wp::int32 _e = _wp_rc_ne + _wp_rc_tid; _e < _wp_rc_nefc; _e += 32) {{\n"
        f"{i7}        const wp::float32 _d = *wp::address({d_label}, _wp_rc_w, _e);\n"
        f"{i7}        const wp::float32 _ja = *wp::address({jaref_in_label}, _wp_rc_w, _e);\n"
        f"{i7}        const wp::float32 _jv = *wp::address({jv_in_label}, _wp_rc_w, _e);\n"
        f"{i7}        {acc7} = wp::add({acc7}, {fn_alpha0}(_e, _wp_rc_ne, _wp_rc_nf, _d, _fl_fb, _ja, _jv));\n"
        f"{i7}    }}\n"
        f"{i7}}}"
    )
    replacements.append((m7.start(), m7.end(), loop7_code))

    # start_for_9 replacement (lo_in single-alpha pyramidal eval)
    i9 = m9.group("indent")
    acc9 = m9.group("acc")
    efcid9 = m9.group("efcid")
    alpha9 = m9.group("alpha")
    fn_eval1 = m9.group("fn")
    loop9_code = (
        f"{i9}{efcid9} = 0;\n"
        f"{i9}if (_wp_rc_enabled) {{\n"
        f"{i9}    #pragma nounroll\n"
        f"{i9}    for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
        f"{i9}        const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
        f"{i9}        if (_e >= _wp_rc_ne && _e < _wp_rc_nefc) {{\n"
        f"{i9}            const wp::float32 _d = (_k == 0) ? _wp_rc_D0 : ((_k == 1) ? _wp_rc_D1 : ((_k == 2) ? _wp_rc_D2 : _wp_rc_D3));\n"
        f"{i9}            const wp::float32 _ja = (_k == 0) ? _wp_rc_Ja0 : ((_k == 1) ? _wp_rc_Ja1 : ((_k == 2) ? _wp_rc_Ja2 : _wp_rc_Ja3));\n"
        f"{i9}            const wp::float32 _jv = (_k == 0) ? _wp_rc_jv0 : ((_k == 1) ? _wp_rc_jv1 : ((_k == 2) ? _wp_rc_jv2 : _wp_rc_jv3));\n"
        f"{i9}            wp::float32 _fl = (_k == 0) ? _wp_rc_fl0 : ((_k == 1) ? _wp_rc_fl1 : ((_k == 2) ? _wp_rc_fl2 : _wp_rc_fl3));\n"
        f"{i9}            wp::array_t<wp::float32> _fl_a;\n"
        f"{i9}            _fl_a.data = &_fl;\n"
        f"{i9}            _fl_a.strides[0] = 0;\n"
        f"{i9}            _fl_a.shape.dims[0] = 1024;\n"
        f"{i9}            _fl_a.ndim = 1;\n"
        f"{i9}            {acc9} = wp::add({acc9}, {fn_eval1}(_e, {alpha9}, _wp_rc_ne, _wp_rc_nf, _d, _fl_a, _ja, _jv));\n"
        f"{i9}        }}\n"
        f"{i9}    }}\n"
        f"{i9}}} else {{\n"
        f"{i9}    const wp::array_t<wp::float32> _fl_fb = wp::view({floss_label}, _wp_rc_w);\n"
        f"{i9}    for (wp::int32 _e = _wp_rc_ne + _wp_rc_tid; _e < _wp_rc_nefc; _e += 32) {{\n"
        f"{i9}        const wp::float32 _d = *wp::address({d_label}, _wp_rc_w, _e);\n"
        f"{i9}        const wp::float32 _ja = *wp::address({jaref_in_label}, _wp_rc_w, _e);\n"
        f"{i9}        const wp::float32 _jv = *wp::address({jv_in_label}, _wp_rc_w, _e);\n"
        f"{i9}        {acc9} = wp::add({acc9}, {fn_eval1}(_e, {alpha9}, _wp_rc_ne, _wp_rc_nf, _d, _fl_fb, _ja, _jv));\n"
        f"{i9}    }}\n"
        f"{i9}}}"
    )
    replacements.append((m9.start(), m9.end(), loop9_code))

    # start_for_13 replacement (3-alpha pyramidal eval inside LS_ITERATIONS loop)
    i13 = m13.group("indent")
    efcid13 = m13.group("efcid")
    fn_eval3 = m13.group("fn")
    a_lo, a_hi, a_mid = m13.group("a_lo"), m13.group("a_hi"), m13.group("a_mid")
    r_lo, r_hi, r_mid = m13.group("r_lo"), m13.group("r_hi"), m13.group("r_mid")
    acc_lo, acc_hi, acc_mid = m13.group("acc_lo"), m13.group("acc_hi"), m13.group("acc_mid")
    loop13_code = (
        f"{i13}{efcid13} = 0;\n"
        f"{i13}if (_wp_rc_enabled) {{\n"
        f"{i13}    #pragma nounroll\n"
        f"{i13}    for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
        f"{i13}        const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
        f"{i13}        if (_e >= _wp_rc_ne && _e < _wp_rc_nefc) {{\n"
        f"{i13}            const wp::float32 _d = (_k == 0) ? _wp_rc_D0 : ((_k == 1) ? _wp_rc_D1 : ((_k == 2) ? _wp_rc_D2 : _wp_rc_D3));\n"
        f"{i13}            const wp::float32 _ja = (_k == 0) ? _wp_rc_Ja0 : ((_k == 1) ? _wp_rc_Ja1 : ((_k == 2) ? _wp_rc_Ja2 : _wp_rc_Ja3));\n"
        f"{i13}            const wp::float32 _jv = (_k == 0) ? _wp_rc_jv0 : ((_k == 1) ? _wp_rc_jv1 : ((_k == 2) ? _wp_rc_jv2 : _wp_rc_jv3));\n"
        f"{i13}            wp::float32 _fl = (_k == 0) ? _wp_rc_fl0 : ((_k == 1) ? _wp_rc_fl1 : ((_k == 2) ? _wp_rc_fl2 : _wp_rc_fl3));\n"
        f"{i13}            wp::array_t<wp::float32> _fl_a;\n"
        f"{i13}            _fl_a.data = &_fl;\n"
        f"{i13}            _fl_a.strides[0] = 0;\n"
        f"{i13}            _fl_a.shape.dims[0] = 1024;\n"
        f"{i13}            _fl_a.ndim = 1;\n"
        f"{i13}            {fn_eval3}(_e, {a_lo}, {a_hi}, {a_mid}, _wp_rc_ne, _wp_rc_nf, _d, _fl_a, _ja, _jv, {r_lo}, {r_hi}, {r_mid});\n"
        f"{i13}            {acc_lo} = wp::add({acc_lo}, {r_lo});\n"
        f"{i13}            {acc_hi} = wp::add({acc_hi}, {r_hi});\n"
        f"{i13}            {acc_mid} = wp::add({acc_mid}, {r_mid});\n"
        f"{i13}        }}\n"
        f"{i13}    }}\n"
        f"{i13}}} else {{\n"
        f"{i13}    const wp::array_t<wp::float32> _fl_fb = wp::view({floss_label}, _wp_rc_w);\n"
        f"{i13}    for (wp::int32 _e = _wp_rc_ne + _wp_rc_tid; _e < _wp_rc_nefc; _e += 32) {{\n"
        f"{i13}        const wp::float32 _d = *wp::address({d_label}, _wp_rc_w, _e);\n"
        f"{i13}        const wp::float32 _ja = *wp::address({jaref_in_label}, _wp_rc_w, _e);\n"
        f"{i13}        const wp::float32 _jv = *wp::address({jv_in_label}, _wp_rc_w, _e);\n"
        f"{i13}        {fn_eval3}(_e, {a_lo}, {a_hi}, {a_mid}, _wp_rc_ne, _wp_rc_nf, _d, _fl_fb, _ja, _jv, {r_lo}, {r_hi}, {r_mid});\n"
        f"{i13}        {acc_lo} = wp::add({acc_lo}, {r_lo});\n"
        f"{i13}        {acc_hi} = wp::add({acc_hi}, {r_hi});\n"
        f"{i13}        {acc_mid} = wp::add({acc_mid}, {r_mid});\n"
        f"{i13}    }}\n"
        f"{i13}}}"
    )
    replacements.append((m13.start(), m13.end(), loop13_code))

    # Epilogue replacement
    if not is_efc_fused:
        i17 = m17.group("indent")
        loop17_code = (
            f"{i17}if (_wp_rc_enabled) {{\n"
            f"{i17}    wp::float32* const _pJaOut = reinterpret_cast<wp::float32*>(reinterpret_cast<char*>({jaref_out_label}.data) + _wp_rc_wu * static_cast<size_t>({jaref_out_label}.strides[0]));\n"
            f"{i17}    #pragma nounroll\n"
            f"{i17}    for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
            f"{i17}        const wp::int32 _e = _wp_rc_tid + (_k << 5);\n"
            f"{i17}        if (_e < _wp_rc_nefc) {{\n"
            f"{i17}            const wp::float32 _ja = (_k == 0) ? _wp_rc_Ja0 : ((_k == 1) ? _wp_rc_Ja1 : ((_k == 2) ? _wp_rc_Ja2 : _wp_rc_Ja3));\n"
            f"{i17}            const wp::float32 _jv = (_k == 0) ? _wp_rc_jv0 : ((_k == 1) ? _wp_rc_jv1 : ((_k == 2) ? _wp_rc_jv2 : _wp_rc_jv3));\n"
            f"{i17}            _pJaOut[_e] = _ja + {alpha_emit} * _jv;\n"
            f"{i17}        }}\n"
            f"{i17}    }}\n"
            f"{i17}}} else {{\n"
            f"{i17}    for (wp::int32 _e = _wp_rc_tid; _e < _wp_rc_nefc; _e += 32) {{\n"
            f"{i17}        const wp::float32 _jv = *wp::address({jv_in_label}, _wp_rc_w, _e);\n"
            f"{i17}        wp::float32* const _pJa = wp::address({jaref_out_label}, _wp_rc_w, _e);\n"
            f"{i17}        *_pJa = (*_pJa) + {alpha_emit} * _jv;\n"
            f"{i17}    }}\n"
            f"{i17}}}"
        )
        replacements.append((m17.start(), m17.end(), loop17_code))
    else:
        iep = mep.group("indent")
        ep_code = (
            f"{iep}if (_wp_rc_enabled) {{\n"
            f"{iep}    wp::float32* const _pJaOut = reinterpret_cast<wp::float32*>(reinterpret_cast<char*>({jaref_out_label}.data) + _wp_rc_wu * static_cast<size_t>({jaref_out_label}.strides[0]));\n"
            f"{iep}    #pragma nounroll\n"
            f"{iep}    for (wp::int32 _k = 0; _k < _wp_rc_nchunks; ++_k) {{\n"
            f"{iep}        const wp::int32 _wp_efcid = _wp_tid + (_k << 5);\n"
            f"{iep}        bool _wp_qflip = false;\n"
            f"{iep}        bool _wp_schg = false;\n"
            f"{iep}        if (_wp_efcid < _wp_nefc) {{\n"
            f"{iep}            const wp::float32 _ja = (_k == 0) ? _wp_rc_Ja0 : ((_k == 1) ? _wp_rc_Ja1 : ((_k == 2) ? _wp_rc_Ja2 : _wp_rc_Ja3));\n"
            f"{iep}            const wp::float32 _jv = (_k == 0) ? _wp_rc_jv0 : ((_k == 1) ? _wp_rc_jv1 : ((_k == 2) ? _wp_rc_jv2 : _wp_rc_jv3));\n"
            f"{iep}            const wp::float32 _wp_jaref = _ja + _wp_alpha * _jv;\n"
            f"{iep}            _pJaOut[_wp_efcid] = _wp_jaref;\n"
            f"{iep}            const wp::float32 _wp_D = (_k == 0) ? _wp_rc_D0 : ((_k == 1) ? _wp_rc_D1 : ((_k == 2) ? _wp_rc_D2 : _wp_rc_D3));\n"
            f"{iep}            wp::float32 _wp_force;\n"
            f"{iep}            wp::int32 _wp_new_st;\n"
            f"{iep}            if (_wp_efcid < _wp_ne) {{\n"
            f"{iep}                _wp_force = -_wp_D * _wp_jaref;\n"
            f"{iep}                _wp_new_st = wp_efc_st_quad;\n"
            f"{iep}            }} else if (_wp_efcid < _wp_nenf) {{\n"
            f"{iep}                const wp::float32 _wp_floss = (_k == 0) ? _wp_rc_fl0 : ((_k == 1) ? _wp_rc_fl1 : ((_k == 2) ? _wp_rc_fl2 : _wp_rc_fl3));\n"
            f"{iep}                const wp::float32 _wp_denom = (_wp_D != 0.0f) ? _wp_D : 1.0e-15f;\n"
            f"{iep}                const wp::float32 _wp_rf = __fdiv_rn(_wp_floss, _wp_denom);\n"
            f"{iep}                if (_wp_jaref <= -_wp_rf) {{\n"
            f"{iep}                    _wp_force = _wp_floss;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_lneg;\n"
            f"{iep}                }} else if (_wp_jaref >= _wp_rf) {{\n"
            f"{iep}                    _wp_force = -_wp_floss;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_lpos;\n"
            f"{iep}                }} else {{\n"
            f"{iep}                    _wp_force = -_wp_D * _wp_jaref;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_quad;\n"
            f"{iep}                }}\n"
            f"{iep}            }} else {{\n"
            f"{iep}                if (_wp_jaref >= 0.0f) {{\n"
            f"{iep}                    _wp_force = 0.0f;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_sat;\n"
            f"{iep}                }} else {{\n"
            f"{iep}                    _wp_force = -_wp_D * _wp_jaref;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_quad;\n"
            f"{iep}                }}\n"
            f"{iep}            }}\n"
            f"{iep}            const wp::int32 _wp_old_st = _wp_state_row[_wp_efcid];\n"
            f"{iep}            _wp_force_row[_wp_efcid] = _wp_force;\n"
            f"{iep}            _wp_state_row[_wp_efcid] = _wp_new_st;\n"
            f"{iep}            _wp_qflip = (_wp_old_st == wp_efc_st_quad) != (_wp_new_st == wp_efc_st_quad);\n"
            f"{iep}            _wp_schg = (_wp_old_st != _wp_new_st);\n"
            f"{iep}        }}\n"
            f"{iep}        const wp::uint32 _wp_qmask = static_cast<wp::uint32>(__ballot(_wp_qflip));\n"
            f"{iep}        const wp::uint32 _wp_smask = static_cast<wp::uint32>(__ballot(_wp_schg));\n"
            f"{iep}        if (_wp_qflip) {{\n"
            f"{iep}            const wp::int32 _wp_rank = static_cast<wp::int32>(__builtin_amdgcn_mbcnt_lo(_wp_qmask, 0u));\n"
            f"{iep}            _wp_qids_row[_wp_q_total + _wp_rank] = _wp_efcid;\n"
            f"{iep}        }}\n"
            f"{iep}        _wp_q_total += static_cast<wp::int32>(__popc(_wp_qmask));\n"
            f"{iep}        _wp_s_total += static_cast<wp::int32>(__popc(_wp_smask));\n"
            f"{iep}    }}\n"
            f"{iep}}} else {{\n"
            f"{iep}    for (wp::int32 _wp_base = 0; _wp_base < _wp_nefc; _wp_base += 32) {{\n"
            f"{iep}        const wp::int32 _wp_efcid = _wp_base + _wp_tid;\n"
            f"{iep}        bool _wp_qflip = false;\n"
            f"{iep}        bool _wp_schg = false;\n"
            f"{iep}        if (_wp_efcid < _wp_nefc) {{\n"
            f"{iep}            const wp::float32 _wp_jv = *wp::address({jv_in_label}, _wp_w, _wp_efcid);\n"
            f"{iep}            wp::float32* const _wp_jaref_p = wp::address({jaref_out_label}, _wp_w, _wp_efcid);\n"
            f"{iep}            const wp::float32 _wp_jaref = (*_wp_jaref_p) + _wp_alpha * _wp_jv;\n"
            f"{iep}            *_wp_jaref_p = _wp_jaref;\n"
            f"{iep}            const wp::float32 _wp_D = *wp::address({d_label}, _wp_w, _wp_efcid);\n"
            f"{iep}            wp::float32 _wp_force;\n"
            f"{iep}            wp::int32 _wp_new_st;\n"
            f"{iep}            if (_wp_efcid < _wp_ne) {{\n"
            f"{iep}                _wp_force = -_wp_D * _wp_jaref;\n"
            f"{iep}                _wp_new_st = wp_efc_st_quad;\n"
            f"{iep}            }} else if (_wp_efcid < _wp_nenf) {{\n"
            f"{iep}                const wp::float32 _wp_floss = *wp::address({floss_label}, _wp_w, _wp_efcid);\n"
            f"{iep}                const wp::float32 _wp_denom = (_wp_D != 0.0f) ? _wp_D : 1.0e-15f;\n"
            f"{iep}                const wp::float32 _wp_rf = __fdiv_rn(_wp_floss, _wp_denom);\n"
            f"{iep}                if (_wp_jaref <= -_wp_rf) {{\n"
            f"{iep}                    _wp_force = _wp_floss;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_lneg;\n"
            f"{iep}                }} else if (_wp_jaref >= _wp_rf) {{\n"
            f"{iep}                    _wp_force = -_wp_floss;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_lpos;\n"
            f"{iep}                }} else {{\n"
            f"{iep}                    _wp_force = -_wp_D * _wp_jaref;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_quad;\n"
            f"{iep}                }}\n"
            f"{iep}            }} else {{\n"
            f"{iep}                if (_wp_jaref >= 0.0f) {{\n"
            f"{iep}                    _wp_force = 0.0f;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_sat;\n"
            f"{iep}                }} else {{\n"
            f"{iep}                    _wp_force = -_wp_D * _wp_jaref;\n"
            f"{iep}                    _wp_new_st = wp_efc_st_quad;\n"
            f"{iep}                }}\n"
            f"{iep}            }}\n"
            f"{iep}            const wp::int32 _wp_old_st = _wp_state_row[_wp_efcid];\n"
            f"{iep}            _wp_force_row[_wp_efcid] = _wp_force;\n"
            f"{iep}            _wp_state_row[_wp_efcid] = _wp_new_st;\n"
            f"{iep}            _wp_qflip = (_wp_old_st == wp_efc_st_quad) != (_wp_new_st == wp_efc_st_quad);\n"
            f"{iep}            _wp_schg = (_wp_old_st != _wp_new_st);\n"
            f"{iep}        }}\n"
            f"{iep}        const wp::uint32 _wp_qmask = static_cast<wp::uint32>(__ballot(_wp_qflip));\n"
            f"{iep}        const wp::uint32 _wp_smask = static_cast<wp::uint32>(__ballot(_wp_schg));\n"
            f"{iep}        if (_wp_qflip) {{\n"
            f"{iep}            const wp::int32 _wp_rank = static_cast<wp::int32>(__builtin_amdgcn_mbcnt_lo(_wp_qmask, 0u));\n"
            f"{iep}            _wp_qids_row[_wp_q_total + _wp_rank] = _wp_efcid;\n"
            f"{iep}        }}\n"
            f"{iep}        _wp_q_total += static_cast<wp::int32>(__popc(_wp_qmask));\n"
            f"{iep}        _wp_s_total += static_cast<wp::int32>(__popc(_wp_smask));\n"
            f"{iep}    }}\n"
            f"{iep}}}"
        )
        replacements.append((mep.start(), mep.end(), ep_code))

    # Apply replacements in reverse order of start offset
    replacements.sort(key=lambda r: r[0], reverse=True)
    out = wave_body
    for start, end, repl in replacements:
        out = out[:start] + repl + out[end:]
    # Lower top-level grid-stride early exit `continue;` to `return;` for non-grid-stride template.
    out_lines: list[str] = []
    for line in out.splitlines(keepends=True):
        code_part = line.split("//", 1)[0].strip()
        if code_part == "continue;":
            out_lines.append(line.replace("continue;", "return;", 1))
        else:
            out_lines.append(line)
    return "".join(out_lines), True
