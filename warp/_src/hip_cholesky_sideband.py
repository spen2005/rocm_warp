# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler metadata and sibling emission for gfx1201 per-world Cholesky sideband."""

from __future__ import annotations

import ast
import builtins
import copy
import ctypes
import re

import warp as wp
from warp._src.codegen import _match_hip_gather_loop
from warp._src.hip_blocked_cholesky import WORKSPACE_BYTES as _CHOL_WORKSPACE_BYTES
from warp._src.types import array, array_t, float32, int32, is_array, is_struct, matches_array_class
from warp._src.types import bool as wp_bool

_INC_HESSIAN_PATTERN = (
    ast.parse("""def pattern():
    world, slot, lane = api.tid()
    n_changes = changed_count[world]
    for change_idx in range(slot, n_changes, slots):
        efcid = changed_ids[world, change_idx]
        D = D_arr[world, efcid]
        sign = float(0.0)
        if state_arr[world, efcid] == active_value:
            sign = D
        else:
            sign = -D
        rownnz = rownnz_arr[world, efcid]
        rowadr = rowadr_arr[world, efcid]
        n_entries = rownnz * (rownnz + 1) // 2
        for entry in range(lane, n_entries, 32):
            ii = int((api.sqrt(float(8 * entry + 1)) - 1.0) * 0.5)
            jj = entry - ii * (ii + 1) // 2
            Ji = val_arr[world, 0, rowadr + ii]
            Jj = val_arr[world, 0, rowadr + jj]
            h = sign * Ji * Jj
            if h != 0.0:
                colindi = colind_arr[world, 0, rowadr + ii]
                colindj = colind_arr[world, 0, rowadr + jj]
                api.atomic_add(h_out[world, api.min(colindi, colindj)], api.max(colindi, colindj), h)
""")
    .body[0]
    .body
)


class _FoldStatic(ast.NodeTransformer):
    def __init__(self, adj):
        self.adj = adj
        self.active_value = None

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

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq) and len(node.comparators) == 1:
            comp = node.comparators[0]
            val = None
            if isinstance(comp, ast.Attribute):
                try:
                    v, _ = self.adj.resolve_static_expression(comp, eval_types=False)
                    if isinstance(v, int) and not isinstance(v, bool):
                        val = v
                except Exception:
                    pass
            elif isinstance(comp, ast.Constant) and type(comp.value) is int:
                val = comp.value
            if val is not None:
                self.active_value = val
                node.comparators[0] = ast.Name(id="__wp_active_val__", ctx=ast.Load())
        return node


def begin_inc_hessian_sb(adj, node, iterator):
    if (
        not adj.builder
        or not adj.builder._is_kernel(adj)
        or adj.kernel_dim != 3
        or not _eligible_common(adj, adj.builder_options)
        or iterator.type is not wp._src.types.range_t
    ):
        return None
    fn = adj.tree.body[0]
    raw_body = list(fn.body)
    if (
        raw_body
        and isinstance(raw_body[0], ast.Expr)
        and isinstance(raw_body[0].value, ast.Constant)
        and isinstance(raw_body[0].value.value, str)
    ):
        raw_body = raw_body[1:]
    if len(raw_body) != 3 or node is not raw_body[-1]:
        return None
    def _clone_ast(n):
        if isinstance(n, ast.AST):
            return type(n)(**{f: _clone_ast(getattr(n, f)) for f in n._fields if hasattr(n, f)})
        if isinstance(n, list):
            return [_clone_ast(x) for x in n]
        return n
    folder = _FoldStatic(adj)
    body = folder.visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    names = {}
    if not _match_hip_gather_loop(_INC_HESSIAN_PATTERN, body, names):
        return None
    names.pop("active_value", None)
    if len(set(names.values())) != len(names):
        return None
    for role, obj in (("api", wp), ("int", int), ("float", float)):
        if adj.resolve_path([names[role]]) is not obj:
            return None
    if adj.resolve_path(["range"]) is not builtins.range:
        return None
    args = {arg.label: arg.type for arg in adj.args}
    for role, dtype, ndim in (
        ("rownnz_arr", int32, 2),
        ("rowadr_arr", int32, 2),
        ("colind_arr", int32, 3),
        ("val_arr", float32, 3),
        ("D_arr", float32, 2),
        ("state_arr", int32, 2),
        ("changed_ids", int32, 2),
        ("changed_count", int32, 1),
        ("h_out", float32, 3),
    ):
        typ = args.get(names[role])
        if not matches_array_class(typ, array) or typ.dtype != dtype or typ.ndim != ndim:
            return None
    if args.get(names["slots"]) != int32:
        return None
    return {"names": names, "outer_iter": iterator.emit(), "active_value": folder.active_value}


def mark_inc_hessian_sb(adj, node):
    site = getattr(adj, "hip_chol_inc_fast", None)
    if not site or not isinstance(node.target, ast.Name) or node.target.id != site["names"]["entry"]:
        return
    roles = (
        "world",
        "lane",
        "change_idx",
        "n_changes",
        "slots",
        "rownnz",
        "rowadr",
        "n_entries",
        "sign",
        "changed_ids",
        "D_arr",
        "state_arr",
        "rownnz_arr",
        "rowadr_arr",
        "colind_arr",
        "val_arr",
        "h_out",
    )
    site["vars"] = {role: adj.symbols[site["names"][role]].emit() for role in roles}
    site["outer_label"] = adj.loop_blocks[-1].label
    adj.add_forward("/* wp_inc_sb_fast */", skip_replay=True)


def rewrite_inc_hessian_forward(adj, forward_body: str) -> str:
    """Replace /* wp_inc_sb_fast */ in _cuda_kernel_forward with standalone wave32 nosideband fast path."""
    inc_fast = getattr(adj, "hip_chol_inc_fast", None)
    if (
        not inc_fast
        or "vars" not in inc_fast
        or "outer_label" not in inc_fast
        or "outer_iter" not in inc_fast
        or inc_fast.get("active_value") is None
        or "/* wp_inc_sb_fast */" not in forward_body
    ):
        return forward_body
    v = inc_fast["vars"]
    outer_lbl = inc_fast["outer_label"]
    outer_iter = inc_fast["outer_iter"]
    active_val = inc_fast["active_value"]
    fast_call = (
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)\n"
        f"        if (int _wp_inc_n = wp::hip_inc_hessian_wave_nosideband("
        f"{v['changed_ids']}, {v['D_arr']}, {v['state_arr']}, {v['rownnz_arr']}, {v['rowadr_arr']}, "
        f"{v['colind_arr']}, {v['val_arr']}, {v['h_out']}, "
        f"{v['world']}, {v['lane']}, {v['change_idx']}, {v['n_changes']}, {v['slots']}, "
        f"{v['rownnz']}, {v['rowadr']}, {v['n_entries']}, {v['sign']}, {active_val}, dim)) {{\n"
        f"            if (_wp_inc_n > 1) {outer_iter}.i += _wp_inc_n - 1;\n"
        f"            goto start_{outer_lbl};\n"
        f"        }}\n"
        "#endif"
    )
    return forward_body.replace("/* wp_inc_sb_fast */", fast_call, 1)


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
    if (
        arch != "gfx1201"
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or options.get("enable_backward")
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or _has_unsupported_param(adj)
    ):
        return False
    return True


def emit_sideband_helper(match, adj, c_func_name: str, return_type: str, forward_args: str) -> str:
    """Emit a companion templated device helper that forwards into the sideband Cholesky fast path."""
    if match.kind != "augmented":
        return ""
    with_newton = "true" if match.with_newton else "false"
    args_str = ", ".join(a.emit() for a in adj.args)
    return (
        "\n#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)\n"
        "template <int _WpCholMode>\n"
        f"static CUDA_CALLABLE {return_type} {c_func_name}_sideband(\n"
        f"    {forward_args},\n"
        "    wp::array_t<wp::uint32> _wp_chol_sb,\n"
        "    wp::int32 _wp_chol_w)\n"
        "{\n"
        "    wp::vec_t<2, wp::float32> _wp_hip_cholesky_ret;\n"
        f"    if (wp::hip_blocked_cholesky_augmented_factorize_solve_96_sideband<{with_newton}, {match.vector_size}, _WpCholMode>("
        f"{args_str}, _wp_chol_sb, _wp_chol_w, &_wp_hip_cholesky_ret))\n"
        "        return _wp_hip_cholesky_ret;\n"
        f"    return {c_func_name}({args_str});\n"
        "}\n"
        "#endif\n"
    )


def _extract_world_indexed_3d_param(arg_var, arg_index: dict[str, int]) -> int | None:
    origin = getattr(arg_var, "ref_origin", None)
    if origin is None or len(origin.steps) != 1:
        return None
    step = origin.steps[0]
    if step.kind != "view" or len(step.payload) != 1:
        return None
    if getattr(step.payload[0], "hip_tid_axis", None) != 0:
        return None
    root = origin.root
    if root is None or not getattr(root, "is_parameter", False):
        return None
    return arg_index.get(root.label)


def _extract_static_int_arg(arg_var, forward_body: str, adj=None) -> int | None:
    const = getattr(arg_var, "constant", None)
    if isinstance(const, int) and not isinstance(const, bool):
        return int(const)
    emit = arg_var.emit() if hasattr(arg_var, "emit") else ""
    if re.fullmatch(r"\d+", emit):
        return int(emit)
    if not re.fullmatch(r"var_\w+", emit):
        return None
    if re.search(rf"&\s*{re.escape(emit)}\b", forward_body):
        return None
    assigns = re.findall(
        rf"(?<![\w.]){re.escape(emit)}\s*(?:[+\-*/%&|^]?=)(?!=)\s*([^;\n]+);",
        forward_body,
    )
    if len(assigns) != 1:
        return None
    rhs = assigns[0].strip()
    m = re.fullmatch(r"(?:wp::int32\s*\(\s*)?(\d+)(?:\s*\))?", rhs)
    if m:
        return int(m.group(1))
    m_copy = re.fullmatch(r"wp::copy\s*\(\s*(var_\w+)\s*\)", rhs)
    if m_copy:
        src = m_copy.group(1)
        m_const = re.search(rf"\bconst\s+wp::int32\s+{re.escape(src)}\s*=\s*(\d+)\s*;", forward_body)
        if m_const:
            return int(m_const.group(1))
        if adj is not None:
            for v in getattr(adj, "variables", ()):
                if hasattr(v, "emit") and v.emit() == src:
                    vc = getattr(v, "constant", None)
                    if isinstance(vc, int) and not isinstance(vc, bool):
                        return int(vc)
    return None


def project_chol_sideband(adj, options, forward_body: str, forward_args: str, forward_tile_reset_str: str):
    """Project a Cholesky consumer or incremental Hessian producer to a sideband sibling kernel."""
    if not _eligible_common(adj, options):
        return None
    if getattr(adj, "hip_chol_tid0_mutated", False):
        return None

    arg_index_3d = {
        arg.label: i
        for i, arg in enumerate(adj.args)
        if matches_array_class(arg.type, array) and arg.type.ndim == 3 and arg.type.dtype == float32
    }

    # 1. Cholesky consumer (1D block_dim == 32 kernel calling matched blocked Cholesky augmented helper).
    if adj.kernel_dim == 1 and options.get("block_dim") == 32:
        user_calls = getattr(adj, "hip_chol_user_calls", None)
        if not user_calls:
            return None
        aug_calls = []
        solve_calls = []
        for item in user_calls:
            func = item[0]
            match = getattr(getattr(func, "adj", None), "hip_blocked_cholesky_lds", None)
            if match is None:
                continue
            if match.kind == "augmented":
                aug_calls.append(item)
            elif match.kind == "solve":
                solve_calls.append(item)
        if len(aug_calls) != 1:
            return None

        aug_func, orig_call, assignment, func_name, call_args_str, fwd_args = aug_calls[0]
        if len(fwd_args) != 5 or forward_body.count(orig_call) != 1:
            return None
        a_idx = _extract_world_indexed_3d_param(fwd_args[0], arg_index_3d)
        u_idx = _extract_world_indexed_3d_param(fwd_args[3], arg_index_3d)
        if a_idx is None or u_idx is None:
            return None

        solve_count = len(solve_calls)
        if solve_count == 0:
            role = "chol_initial"
            mode = 0
            reset_prefix = (
                "if (threadIdx.x == 0 && wp_chol_sideband.data != nullptr) {\n"
                "        const int _sb_w = wp::launch_coord(_idx, dim).i;\n"
                "        if (_sb_w >= 0 && _sb_w < wp_chol_sideband.shape[0] && wp_chol_sideband.shape[1] >= 4) {\n"
                "            wp::uint32* _sb_row = wp_chol_sideband.data + size_t(_sb_w) * size_t(wp_chol_sideband.strides[0] >> 2);\n"
                "            _sb_row[0] &= ~(1u << 30);\n"
                "            _sb_row[2] = 0u;\n"
                "            _sb_row[3] = 0u;\n"
                "        }\n"
                "    }\n"
            )
            new_reset = (forward_tile_reset_str + "\n    " + reset_prefix) if forward_tile_reset_str else reset_prefix
        else:
            role = "chol_loop"
            mode = 1
            new_reset = forward_tile_reset_str

        repl_call = (
            f"{assignment}{func_name}_sideband<{mode}>({call_args_str}, "
            "wp_chol_sideband, wp::launch_coord(_idx, dim).i);"
        )
        new_body = forward_body.replace(orig_call, repl_call, 1)
        new_args = forward_args + ",\n    wp::array_t<wp::uint32> wp_chol_sideband"
        arg_sizes = _arg_byte_sizes(adj)
        if arg_sizes is None:
            return None
        meta = {
            "role": role,
            "a_idx": a_idx,
            "u_idx": u_idx,
            "num_args": len(adj.args),
            "arg_sizes": arg_sizes,
            "kernel_dim": adj.kernel_dim,
        }

        # Statically verify whether the kernel's dynamic LDS can be shrunk to
        # _CHOL_WORKSPACE_BYTES (3,456 B) once Pass 1 checks runtime array strides.
        aug_match = aug_func.adj.hip_blocked_cholesky_lds
        b_idx = _extract_world_indexed_3d_param(fwd_args[1], arg_index_3d)
        r_idx = _extract_world_indexed_3d_param(fwd_args[4], arg_index_3d)
        m_const = _extract_static_int_arg(fwd_args[2], forward_body, adj)
        own_smem_zero = (
            adj.get_own_required_shared() == 0
            and adj.max_required_extra_shared_memory == 0
            and all(
                getattr(c.adj, "hip_blocked_cholesky_lds", None) is not None
                or c.adj.get_total_required_shared() == 0
                for c in adj.called_user_functions
            )
        )
        fast_ok = (
            own_smem_zero
            and b_idx is not None
            and r_idx is not None
            and m_const is not None
            and 0 < m_const <= 96
            and (m_const & 15) == 0
            and ((not aug_match.with_newton) or (0 < aug_match.vector_size <= 96))
        )
        if fast_ok:
            for s_item in solve_calls:
                s_func, _, _, _, _, s_fwd_args = s_item
                s_match = s_func.adj.hip_blocked_cholesky_lds
                if (
                    len(s_fwd_args) != 4
                    or _extract_world_indexed_3d_param(s_fwd_args[0], arg_index_3d) != u_idx
                    or _extract_world_indexed_3d_param(s_fwd_args[1], arg_index_3d) != b_idx
                    or _extract_static_int_arg(s_fwd_args[2], forward_body, adj) != m_const
                    or _extract_world_indexed_3d_param(s_fwd_args[3], arg_index_3d) != r_idx
                    or (s_match.with_newton and not (0 < s_match.vector_size <= 96))
                ):
                    fast_ok = False
                    break
        if fast_ok:
            meta["b_idx"] = b_idx
            meta["r_idx"] = r_idx
            meta["fast_matrix_size"] = m_const
            meta["fast_smem_bytes"] = _CHOL_WORKSPACE_BYTES

        return new_args, new_reset, new_body, meta

    # 2. Incremental Hessian producer (3D kernel updating a 3D float32 array via atomic_add).
    if adj.kernel_dim == 3 and not adj.called_user_functions:
        sites = getattr(adj, "hip_chol_h_inc_sites", None)
        disqualified = getattr(adj, "hip_chol_h_inc_disqualified", set())
        if not sites:
            return None
        candidates = {label for label, _, _, _ in sites if label in arg_index_3d and label not in disqualified}
        if len(candidates) != 1:
            return None
        target_label = next(iter(candidates))
        h_idx = arg_index_3d[target_label]

        rewritten = forward_body
        replaced = 0
        for label, orig_call, row_emit, col_emit in sites:
            if label != target_label:
                continue
            if orig_call not in rewritten:
                return None
            repl = f"wp_chol_sb_accum.mark({row_emit}, {col_emit});\n        {orig_call}"
            rewritten = rewritten.replace(orig_call, repl, 1)
            replaced += 1
        if replaced == 0:
            return None

        inc_fast = getattr(adj, "hip_chol_inc_fast", None)
        if inc_fast and "vars" in inc_fast and "outer_label" in inc_fast and "/* wp_inc_sb_fast */" in rewritten:
            v = inc_fast["vars"]
            outer_lbl = inc_fast["outer_label"]
            fast_call = (
                f"if (wp::hip_inc_hessian_sideband_wave("
                f"{v['colind_arr']}, {v['val_arr']}, {v['h_out']}, "
                f"{v['world']}, {v['lane']}, {v['rownnz']}, {v['rowadr']}, {v['n_entries']}, {v['sign']}, "
                f"wp_chol_sb_accum)) goto start_{outer_lbl};"
            )
            rewritten = rewritten.replace("/* wp_inc_sb_fast */", fast_call, 1)

        accum_decl = "wp::HipCholSidebandDirtyAccum wp_chol_sb_accum(wp_chol_sideband, wp::launch_coord(_idx, dim).i);"
        new_reset = (forward_tile_reset_str + "\n    " + accum_decl) if forward_tile_reset_str else accum_decl
        new_args = forward_args + ",\n    wp::array_t<wp::uint32> wp_chol_sideband"
        arg_sizes = _arg_byte_sizes(adj)
        if arg_sizes is None:
            return None
        meta = {
            "role": "h_incremental",
            "h_idx": h_idx,
            "num_args": len(adj.args),
            "arg_sizes": arg_sizes,
            "kernel_dim": adj.kernel_dim,
        }
        if inc_fast and "names" in inc_fast and inc_fast.get("active_value") is not None:
            arg_idx_by_label = {arg.label: i for i, arg in enumerate(adj.args)}
            inames = inc_fast["names"]
            try:
                meta["persistent"] = {
                    "rownnz_idx": arg_idx_by_label[inames["rownnz_arr"]],
                    "rowadr_idx": arg_idx_by_label[inames["rowadr_arr"]],
                    "colind_idx": arg_idx_by_label[inames["colind_arr"]],
                    "j_idx": arg_idx_by_label[inames["val_arr"]],
                    "d_idx": arg_idx_by_label[inames["D_arr"]],
                    "state_idx": arg_idx_by_label[inames["state_arr"]],
                    "qids_idx": arg_idx_by_label[inames["changed_ids"]],
                    "qcnt_idx": arg_idx_by_label[inames["changed_count"]],
                    "slots_idx": arg_idx_by_label[inames["slots"]],
                    "h_idx": arg_idx_by_label[inames["h_out"]],
                    "active_value": int(inc_fast["active_value"]),
                }
            except KeyError:
                pass
        return new_args, new_reset, rewritten, meta

    return None


def _eligible_solve_done(adj, options) -> bool:
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or adj.called_user_functions
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or _has_unsupported_param(adj)
        or adj.tree is None
        or not adj.tree.body
    ):
        return False
    return True


def _is_int_const(node: ast.expr, expected: int) -> bool:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value == expected
    if (
        expected < 0
        and isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value == expected
    return False


def _is_float_const(node: ast.expr, expected: float) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and type(node.value) is not bool
        and float(node.value) == expected
    )


def _match_1d_world_sub(
    node: ast.expr,
    world_name: str,
    arg_map: dict[str, tuple[int, object]],
    dtype,
) -> int | None:
    if (
        not isinstance(node, ast.Subscript)
        or not isinstance(node.value, ast.Name)
        or not isinstance(node.slice, ast.Name)
        or node.slice.id != world_name
    ):
        return None
    entry = arg_map.get(node.value.id)
    if entry is None:
        return None
    idx, typ = entry
    if matches_array_class(typ, array) and typ.ndim == 1 and typ.dtype == dtype:
        return idx
    return None


def _resolve_int_const(adj, node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    try:
        val, _ = adj.resolve_static_expression(node, eval_types=False)
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
    except Exception:
        return None
    return None


def match_solve_done(adj, options) -> dict | None:
    """Structurally match the 1D (W,) per-world solver convergence check kernel."""
    if adj.kernel_dim != 1 or not _eligible_solve_done(adj, options):
        return None

    fn = adj.tree.body[0]
    raw_body = list(fn.body)
    if (
        raw_body
        and isinstance(raw_body[0], ast.Expr)
        and isinstance(raw_body[0].value, ast.Constant)
        and isinstance(raw_body[0].value.value, str)
    ):
        raw_body = raw_body[1:]
    def _clone_ast(n):
        if isinstance(n, ast.AST):
            return type(n)(**{f: _clone_ast(getattr(n, f)) for f in n._fields if hasattr(n, f)})
        if isinstance(n, list):
            return [_clone_ast(x) for x in n]
        return n
    body = _FoldStatic(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    if len(body) != 11:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    # 0: worldid = wp.tid()
    s0 = body[0]
    if (
        not isinstance(s0, ast.Assign)
        or len(s0.targets) != 1
        or not isinstance(s0.targets[0], ast.Name)
        or not isinstance(s0.value, ast.Call)
        or s0.value.args
        or s0.value.keywords
        or not isinstance(s0.value.func, ast.Attribute)
        or s0.value.func.attr != "tid"
        or not isinstance(s0.value.func.value, ast.Name)
        or adj.resolve_path([s0.value.func.value.id]) is not wp
    ):
        return None
    world_name = s0.targets[0].id

    # 1: if done_in[w]: return
    s1 = body[1]
    if (
        not isinstance(s1, ast.If)
        or s1.orelse
        or len(s1.body) != 1
        or not isinstance(s1.body[0], ast.Return)
        or s1.body[0].value is not None
    ):
        return None
    done_in_idx = _match_1d_world_sub(s1.test, world_name, arg_map, wp_bool)
    if done_in_idx is None:
        return None

    # 2: niter[w] += 1
    s2 = body[2]
    if not isinstance(s2, ast.AugAssign) or not isinstance(s2.op, ast.Add) or not _is_int_const(s2.value, 1):
        return None
    niter_idx = _match_1d_world_sub(s2.target, world_name, arg_map, int32)
    if niter_idx is None:
        return None

    # 3: tol = opt_tol[w % opt_tol.shape[0]]
    s3 = body[3]
    if (
        not isinstance(s3, ast.Assign)
        or len(s3.targets) != 1
        or not isinstance(s3.targets[0], ast.Name)
        or not isinstance(s3.value, ast.Subscript)
        or not isinstance(s3.value.value, ast.Name)
        or not isinstance(s3.value.slice, ast.BinOp)
        or not isinstance(s3.value.slice.op, ast.Mod)
        or not isinstance(s3.value.slice.left, ast.Name)
        or s3.value.slice.left.id != world_name
        or not isinstance(s3.value.slice.right, ast.Subscript)
        or not isinstance(s3.value.slice.right.value, ast.Attribute)
        or s3.value.slice.right.value.attr != "shape"
        or not isinstance(s3.value.slice.right.value.value, ast.Name)
        or s3.value.slice.right.value.value.id != s3.value.value.id
        or not _is_int_const(s3.value.slice.right.slice, 0)
    ):
        return None
    tol_var = s3.targets[0].id
    tol_entry = arg_map.get(s3.value.value.id)
    if tol_entry is None:
        return None
    tol_idx, tol_typ = tol_entry
    if not (matches_array_class(tol_typ, array) and tol_typ.ndim == 1 and tol_typ.dtype == float32):
        return None

    # 4: scale = scale_arr[w]
    s4 = body[4]
    if not isinstance(s4, ast.Assign) or len(s4.targets) != 1 or not isinstance(s4.targets[0], ast.Name):
        return None
    scale_var = s4.targets[0].id
    scale_idx = _match_1d_world_sub(s4.value, world_name, arg_map, float32)
    if scale_idx is None:
        return None

    # 5: alpha = alpha_arr[w]
    s5 = body[5]
    if not isinstance(s5, ast.Assign) or len(s5.targets) != 1 or not isinstance(s5.targets[0], ast.Name):
        return None
    alpha_var = s5.targets[0].id
    alpha_idx = _match_1d_world_sub(s5.value, world_name, arg_map, float32)
    if alpha_idx is None:
        return None

    # 6: imp = scale * imp_arr[w]
    s6 = body[6]
    if (
        not isinstance(s6, ast.Assign)
        or len(s6.targets) != 1
        or not isinstance(s6.targets[0], ast.Name)
        or not isinstance(s6.value, ast.BinOp)
        or not isinstance(s6.value.op, ast.Mult)
        or not isinstance(s6.value.left, ast.Name)
        or s6.value.left.id != scale_var
    ):
        return None
    imp_var = s6.targets[0].id
    imp_idx = _match_1d_world_sub(s6.value.right, world_name, arg_map, float32)
    if imp_idx is None:
        return None

    # 7: grad = scale * wp.sqrt(grad_dot_arr[w])
    s7 = body[7]
    if (
        not isinstance(s7, ast.Assign)
        or len(s7.targets) != 1
        or not isinstance(s7.targets[0], ast.Name)
        or not isinstance(s7.value, ast.BinOp)
        or not isinstance(s7.value.op, ast.Mult)
        or not isinstance(s7.value.left, ast.Name)
        or s7.value.left.id != scale_var
        or not isinstance(s7.value.right, ast.Call)
        or len(s7.value.right.args) != 1
        or s7.value.right.keywords
        or not isinstance(s7.value.right.func, ast.Attribute)
        or s7.value.right.func.attr != "sqrt"
        or not isinstance(s7.value.right.func.value, ast.Name)
        or adj.resolve_path([s7.value.right.func.value.id]) is not wp
    ):
        return None
    grad_var = s7.targets[0].id
    grad_dot_idx = _match_1d_world_sub(s7.value.right.args[0], world_name, arg_map, float32)
    if grad_dot_idx is None:
        return None

    # 8: model_imp = scale * 0.5 * ndec_arr[w]
    s8 = body[8]
    if (
        not isinstance(s8, ast.Assign)
        or len(s8.targets) != 1
        or not isinstance(s8.targets[0], ast.Name)
        or not isinstance(s8.value, ast.BinOp)
        or not isinstance(s8.value.op, ast.Mult)
    ):
        return None
    mimp_var = s8.targets[0].id
    if (
        isinstance(s8.value.left, ast.BinOp)
        and isinstance(s8.value.left.op, ast.Mult)
        and isinstance(s8.value.left.left, ast.Name)
        and s8.value.left.left.id == scale_var
        and _is_float_const(s8.value.left.right, 0.5)
    ):
        ndec_idx = _match_1d_world_sub(s8.value.right, world_name, arg_map, float32)
    elif (
        isinstance(s8.value.left, ast.Name)
        and s8.value.left.id == scale_var
        and isinstance(s8.value.right, ast.BinOp)
        and isinstance(s8.value.right.op, ast.Mult)
        and _is_float_const(s8.value.right.left, 0.5)
    ):
        ndec_idx = _match_1d_world_sub(s8.value.right.right, world_name, arg_map, float32)
    else:
        return None
    if ndec_idx is None:
        return None

    # 9: done = (alpha == 0.0) or (imp > 0.0 and imp < tol) or (grad < tol) or (mimp < tol)
    s9 = body[9]
    if (
        not isinstance(s9, ast.Assign)
        or len(s9.targets) != 1
        or not isinstance(s9.targets[0], ast.Name)
        or not isinstance(s9.value, ast.BoolOp)
        or not isinstance(s9.value.op, ast.Or)
        or len(s9.value.values) != 4
    ):
        return None
    done_var = s9.targets[0].id
    c0, c1, c2, c3 = s9.value.values
    # c0: alpha == 0.0
    if not (
        isinstance(c0, ast.Compare)
        and len(c0.ops) == 1
        and isinstance(c0.ops[0], ast.Eq)
        and len(c0.comparators) == 1
        and isinstance(c0.left, ast.Name)
        and c0.left.id == alpha_var
        and _is_float_const(c0.comparators[0], 0.0)
    ):
        return None
    # c1: imp > 0.0 and imp < tol
    if not (
        isinstance(c1, ast.BoolOp)
        and isinstance(c1.op, ast.And)
        and len(c1.values) == 2
        and isinstance(c1.values[0], ast.Compare)
        and len(c1.values[0].ops) == 1
        and isinstance(c1.values[0].ops[0], ast.Gt)
        and len(c1.values[0].comparators) == 1
        and isinstance(c1.values[0].left, ast.Name)
        and c1.values[0].left.id == imp_var
        and _is_float_const(c1.values[0].comparators[0], 0.0)
        and isinstance(c1.values[1], ast.Compare)
        and len(c1.values[1].ops) == 1
        and isinstance(c1.values[1].ops[0], ast.Lt)
        and len(c1.values[1].comparators) == 1
        and isinstance(c1.values[1].left, ast.Name)
        and c1.values[1].left.id == imp_var
        and isinstance(c1.values[1].comparators[0], ast.Name)
        and c1.values[1].comparators[0].id == tol_var
    ):
        return None
    # c2: grad < tol
    if not (
        isinstance(c2, ast.Compare)
        and len(c2.ops) == 1
        and isinstance(c2.ops[0], ast.Lt)
        and len(c2.comparators) == 1
        and isinstance(c2.left, ast.Name)
        and c2.left.id == grad_var
        and isinstance(c2.comparators[0], ast.Name)
        and c2.comparators[0].id == tol_var
    ):
        return None
    # c3: mimp < tol
    if not (
        isinstance(c3, ast.Compare)
        and len(c3.ops) == 1
        and isinstance(c3.ops[0], ast.Lt)
        and len(c3.comparators) == 1
        and isinstance(c3.left, ast.Name)
        and c3.left.id == mimp_var
        and isinstance(c3.comparators[0], ast.Name)
        and c3.comparators[0].id == tol_var
    ):
        return None

    # 10: if done or niter[w] == opt_iters:
    s10 = body[10]
    if (
        not isinstance(s10, ast.If)
        or s10.orelse
        or len(s10.body) != 3
        or not isinstance(s10.test, ast.BoolOp)
        or not isinstance(s10.test.op, ast.Or)
        or len(s10.test.values) != 2
        or not isinstance(s10.test.values[0], ast.Name)
        or s10.test.values[0].id != done_var
    ):
        return None
    niter_eq = s10.test.values[1]
    if (
        not isinstance(niter_eq, ast.Compare)
        and True
    ) or not (
        len(niter_eq.ops) == 1
        and isinstance(niter_eq.ops[0], ast.Eq)
        and len(niter_eq.comparators) == 1
        and _match_1d_world_sub(niter_eq.left, world_name, arg_map, int32) == niter_idx
        and isinstance(niter_eq.comparators[0], ast.Name)
    ):
        return None
    iters_name = niter_eq.comparators[0].id
    iters_entry = arg_map.get(iters_name)
    if iters_entry is None or iters_entry[1] != int32:
        return None
    iters_idx = iters_entry[0]

    # 10.0: if not done and niter[w] == opt_iters: [wp.printf(...);] overflow[w] = overflow[w] | overflow_bit
    inner_if, set_done, dec_nsolving = s10.body
    if (
        not isinstance(inner_if, ast.If)
        or inner_if.orelse
        or len(inner_if.body) not in (1, 2)
        or not isinstance(inner_if.test, ast.BoolOp)
        or not isinstance(inner_if.test.op, ast.And)
        or len(inner_if.test.values) != 2
        or not isinstance(inner_if.test.values[0], ast.UnaryOp)
        or not isinstance(inner_if.test.values[0].op, ast.Not)
        or not isinstance(inner_if.test.values[0].operand, ast.Name)
        or inner_if.test.values[0].operand.id != done_var
        or not isinstance(inner_if.test.values[1], ast.Compare)
        or len(inner_if.test.values[1].ops) != 1
        or not isinstance(inner_if.test.values[1].ops[0], ast.Eq)
        or len(inner_if.test.values[1].comparators) != 1
        or _match_1d_world_sub(inner_if.test.values[1].left, world_name, arg_map, int32) != niter_idx
        or not isinstance(inner_if.test.values[1].comparators[0], ast.Name)
        or inner_if.test.values[1].comparators[0].id != iters_name
    ):
        return None

    if len(inner_if.body) == 2:
        pf_stmt, ov_stmt = inner_if.body
        if not (
            isinstance(pf_stmt, ast.Expr)
            and isinstance(pf_stmt.value, ast.Call)
            and isinstance(pf_stmt.value.func, ast.Attribute)
            and pf_stmt.value.func.attr == "printf"
            and isinstance(pf_stmt.value.func.value, ast.Name)
            and adj.resolve_path([pf_stmt.value.func.value.id]) is wp
        ):
            return None
    else:
        ov_stmt = inner_if.body[0]
    if (
        isinstance(ov_stmt, ast.Assign)
        and len(ov_stmt.targets) == 1
        and isinstance(ov_stmt.value, ast.BinOp)
        and isinstance(ov_stmt.value.op, ast.BitOr)
    ):
        overflow_idx = _match_1d_world_sub(ov_stmt.targets[0], world_name, arg_map, int32)
        if overflow_idx is None or _match_1d_world_sub(ov_stmt.value.left, world_name, arg_map, int32) != overflow_idx:
            return None
        overflow_bit = _resolve_int_const(adj, ov_stmt.value.right)
    elif isinstance(ov_stmt, ast.AugAssign) and isinstance(ov_stmt.op, ast.BitOr):
        overflow_idx = _match_1d_world_sub(ov_stmt.target, world_name, arg_map, int32)
        if overflow_idx is None:
            return None
        overflow_bit = _resolve_int_const(adj, ov_stmt.value)
    else:
        return None
    if overflow_bit is None:
        return None

    # 10.1: done_out[w] = True
    if (
        not isinstance(set_done, ast.Assign)
        or len(set_done.targets) != 1
        or not isinstance(set_done.value, ast.Constant)
        or set_done.value.value is not True
    ):
        return None
    done_out_idx = _match_1d_world_sub(set_done.targets[0], world_name, arg_map, wp_bool)
    if done_out_idx is None:
        return None

    # 10.2: wp.atomic_add(nsolving_out, 0, -1)
    if (
        not isinstance(dec_nsolving, ast.Expr)
        or not isinstance(dec_nsolving.value, ast.Call)
        or len(dec_nsolving.value.args) != 3
        or dec_nsolving.value.keywords
        or not isinstance(dec_nsolving.value.func, ast.Attribute)
        or dec_nsolving.value.func.attr != "atomic_add"
        or not isinstance(dec_nsolving.value.func.value, ast.Name)
        or adj.resolve_path([dec_nsolving.value.func.value.id]) is not wp
        or not isinstance(dec_nsolving.value.args[0], ast.Name)
        or not _is_int_const(dec_nsolving.value.args[1], 0)
        or not _is_int_const(dec_nsolving.value.args[2], -1)
    ):
        return None
    nsolving_entry = arg_map.get(dec_nsolving.value.args[0].id)
    if nsolving_entry is None:
        return None
    nsolving_idx, nsolving_typ = nsolving_entry
    if not (matches_array_class(nsolving_typ, array) and nsolving_typ.ndim == 1 and nsolving_typ.dtype == int32):
        return None

    return {
        "role": "solve_done",
        "tol_idx": tol_idx,
        "iters_idx": iters_idx,
        "scale_idx": scale_idx,
        "grad_dot_idx": grad_dot_idx,
        "ndec_idx": ndec_idx,
        "imp_idx": imp_idx,
        "alpha_idx": alpha_idx,
        "done_in_idx": done_in_idx,
        "niter_idx": niter_idx,
        "overflow_idx": overflow_idx,
        "nsolving_idx": nsolving_idx,
        "done_out_idx": done_out_idx,
        "overflow_bit": int(overflow_bit),
        "num_args": len(adj.args),
        "kernel_dim": 1,
    }


def project_chol_sideband_done(sb_args: str, sb_reset: str, sb_body: str, sb_meta: dict):
    """Emit a chol_loop sibling that fuses the 1D per-world solve_done epilogue."""
    if sb_meta.get("role") != "chol_loop":
        return None

    rewritten_lines: list[str] = []
    for line in sb_body.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("//"):
            rewritten_lines.append(line)
            continue
        code_part = line.split("//", 1)[0]
        if code_part.strip() == "return;":
            indent_len = len(line) - len(stripped)
            rewritten_lines.append(line[:indent_len] + "goto wp_chol_done_epilogue;\n")
        elif "return;" in code_part:
            return None
        else:
            rewritten_lines.append(line)

    epilogue = (
        "    {\n"
        + "".join(rewritten_lines)
        + "    }\n"
        "wp_chol_done_epilogue:\n"
        "    {\n"
        "        const int _wp_sd_w = wp::launch_coord(_idx, dim).i;\n"
        "        if ((threadIdx.x & 31u) == 0u && _wp_sd_w >= 0 && _wp_sd_w < dim.shape[0]) {\n"
        "            if (!wp_sd_done_in[_wp_sd_w]) {\n"
        "                const int _niter = wp_sd_niter[_wp_sd_w] + 1;\n"
        "                wp_sd_niter[_wp_sd_w] = _niter;\n"
        "                const float _tol = wp_sd_tol[_wp_sd_w % wp_sd_tol_n];\n"
        "                const float _sc = wp_sd_scale[_wp_sd_w];\n"
        "                const float _alpha = wp_sd_alpha[_wp_sd_w];\n"
        "                const float _imp = wp::mul(_sc, wp_sd_imp[_wp_sd_w]);\n"
        "                const float _grad = wp::mul(_sc, wp::sqrt(wp_sd_grad_dot[_wp_sd_w]));\n"
        "                const float _mimp = wp::mul(wp::mul(_sc, 0.5f), wp_sd_ndec[_wp_sd_w]);\n"
        "                const bool _done = (_alpha == 0.0f)\n"
        "                    || (_imp > 0.0f && _imp < _tol)\n"
        "                    || (_grad < _tol)\n"
        "                    || (_mimp < _tol);\n"
        "                if (_done || _niter == wp_sd_iters) {\n"
        "                    if (!_done && _niter == wp_sd_iters) {\n"
        "                        wp_sd_overflow[_wp_sd_w] = wp_sd_overflow[_wp_sd_w] | wp_sd_overflow_bit;\n"
        "                    }\n"
        "                    wp_sd_done_out[_wp_sd_w] = true;\n"
        "                    ::atomicAdd(wp_sd_nsolving, -1);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
    )
    done_args = (
        sb_args
        + ",\n    const wp::float32* wp_sd_tol"
        + ",\n    wp::int32 wp_sd_tol_n"
        + ",\n    wp::int32 wp_sd_iters"
        + ",\n    const wp::float32* wp_sd_scale"
        + ",\n    const wp::float32* wp_sd_grad_dot"
        + ",\n    const wp::float32* wp_sd_ndec"
        + ",\n    const wp::float32* wp_sd_imp"
        + ",\n    const wp::float32* wp_sd_alpha"
        + ",\n    const bool* wp_sd_done_in"
        + ",\n    wp::int32* wp_sd_niter"
        + ",\n    wp::int32* wp_sd_overflow"
        + ",\n    wp::int32* wp_sd_nsolving"
        + ",\n    bool* wp_sd_done_out"
        + ",\n    wp::int32 wp_sd_overflow_bit"
    )
    done_meta = {
        "role": "chol_loop_done",
        "num_args": int(sb_meta["num_args"]) + 15,
        "kernel_dim": int(sb_meta["kernel_dim"]),
    }
    return done_args, sb_reset, epilogue, done_meta
