# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Wave-owned LDS row accumulation and lane-column CAS projection for gfx1201."""

import ast
import copy
import ctypes
import re

from warp._src.types import (
    array,
    array_t,
    bool as wp_bool,
    float32,
    int32,
    is_array,
    is_struct,
    is_tile,
    is_tile_stack,
    matches_array_class,
)


def _has_unsupported_param(adj) -> bool:
    for arg in adj.args:
        if is_struct(arg.type):
            return True
        if is_array(arg.type):
            if not matches_array_class(arg.type, array) or is_struct(arg.type.dtype):
                return True
    return False


def _eligible_common(adj, options) -> bool:
    if (
        adj.called_user_functions
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or options.get("enable_backward")
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or not options.get("hip_coalesce_local_fp32")
        or _has_unsupported_param(adj)
    ):
        return False
    return True


def _rewrite_wave_lds_csr_transpose(adj, rewritten: str) -> tuple[str, bool]:
    """Rewrite a trailing CSR transpose-SpMV loop inside a wave-owned LDS kernel
    into a converged wave32-cooperative coalesced loop.

    Matches loops of the form:
        for i in range(rownnz):
            s = rowadr + i
            col = col_arr[[w,] s]
            val = val_arr[w, s] * scale
            wp_lds_accum.add(col, val)
    where `w` is `_wave_world` (wave-uniform).
    """
    arg_info: dict[str, tuple[int, object]] = {}
    for arg in adj.args:
        if matches_array_class(arg.type, array):
            arg_info[arg.emit()] = (arg.type.ndim, arg.type.dtype)

    fwd_marker = "// forward"
    fwd_pos = rewritten.find(fwd_marker)
    if fwd_pos < 0:
        return rewritten, False
    decl_part = rewritten[: fwd_pos + len(fwd_marker)]
    exec_part = rewritten[fwd_pos + len(fwd_marker) :]

    ws = r"(?:\s*(?://[^\n]*|#[^\n]*)?\n)*\s*"
    ident = r"var_[a-zA-Z0-9_]+"

    loop_wrappers = [
        (
            r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P<nnz>" + ident + r")\);"
            + ws
            + r"while\s*\(\s*wp::iter_cmp\((?P=rng)\)\s*\)\s*\{"
            + ws
            + r"(?P<k>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);",
            ws + r"\}",
        ),
        (
            r"(?P<rng>var_\d+)\s*=\s*wp::range\((?P<nnz>" + ident + r")\);"
            + ws
            + r"start_for_(?P<lid>\d+):;"
            + ws
            + r"if\s*\(iter_cmp\((?P=rng)\)\s*==\s*0\)\s*goto\s+end_for_(?P=lid);"
            + ws
            + r"(?P<k>var_\d+)\s*=\s*wp::iter_next\((?P=rng)\);",
            ws + r"goto\s+start_for_(?P=lid);" + ws + r"end_for_(?P=lid):;",
        ),
    ]

    body_pat = (
        ws
        + r"(?P<s>var_\d+)\s*=\s*wp::add\((?P<rowadr>" + ident + r"),\s*(?P=k)\);"
        + ws
        + r"(?P<ci_ptr>var_\d+)\s*=\s*wp::address\((?P<col_arr>" + ident + r"),\s*(?:(?P<cw>" + ident + r"),\s*)?(?P=s)\);"
        + ws
        + r"(?P<ci_ld>var_\d+)\s*=\s*wp::load\((?P=ci_ptr)(?:,\s*(?P=col_arr),\s*var_\d+)?\);"
        + ws
        + r"(?:(?P<ci_cp>var_\d+)\s*=\s*wp::copy\((?P=ci_ld)\);" + ws + r")?"
        + r"(?P<vi_ptr>var_\d+)\s*=\s*wp::address\((?P<val_arr>" + ident + r"),\s*(?P<w>" + ident + r"),\s*(?P=s)\);"
        + ws
        + r"(?P<vi_ld>var_\d+)\s*=\s*wp::load\((?P=vi_ptr)(?:,\s*(?P=val_arr),\s*var_\d+)?\);"
        + ws
        + r"(?P<prod>var_\d+)\s*=\s*wp::mul\((?P<mul_a>" + ident + r"),\s*(?P<mul_b>" + ident + r")\);"
        + ws
        + r"(?:var_\d+\s*=\s*wp::view\([^;]*\);" + ws + r")?"
        + r"wp_lds_accum\.add\(\s*(?:(?P=ci_cp)|(?P=ci_ld))\s*,\s*(?P=prod)\s*\);"
    )

    m = None
    for hdr, ftr in loop_wrappers:
        pat = re.compile(r"(?P<full>" + hdr + body_pat + ftr + r")" + ws + r"$")
        cand = pat.search(exec_part)
        if cand is not None:
            m = cand
            break

    if m is None:
        return rewritten, False

    col_arr = m.group("col_arr")
    val_arr = m.group("val_arr")
    w = m.group("w")
    cw = m.group("cw")
    vi_ld = m.group("vi_ld")
    mul_a = m.group("mul_a")
    mul_b = m.group("mul_b")
    if mul_a == vi_ld:
        scale = mul_b
    elif mul_b == vi_ld:
        scale = mul_a
    else:
        return rewritten, False

    if cw is not None and cw != w:
        return rewritten, False
    col_is_2d = cw is not None
    expected_col = (2, int32) if col_is_2d else (1, int32)
    if arg_info.get(col_arr) != expected_col or arg_info.get(val_arr) != (2, float32):
        return rewritten, False

    nnz = m.group("nnz")
    rowadr = m.group("rowadr")
    orig_loop = m.group("full")
    preamble = exec_part[: m.start()]

    # Verify `w` is the exact variable bound to `_wave_world` and not reassigned in preamble.
    preamble_code = "\n".join(line.split("//", 1)[0] for line in preamble.splitlines())
    if f"{w} = _wave_world;" not in preamble_code:
        return rewritten, False
    w_defs = re.findall(rf"\b{re.escape(w)}\s*=|\bwp::assign\(\s*{re.escape(w)}\s*,", preamble_code)
    if len(w_defs) != 1:
        return rewritten, False

    if col_is_2d:
        col_stride_chk = (
            f"{col_arr}.strides[1] == 4 && {col_arr}.strides[0] >= 0 && (({col_arr}.strides[0] & 3) == 0)"
        )
        col_base_decl = (
            f"        const size_t _ci_s0 = static_cast<size_t>({col_arr}.strides[0]) >> 2;\n"
            f"        const wp::int32* __restrict__ _ci_base = {col_arr}.data + static_cast<size_t>(_wave_world) * _ci_s0;\n"
        )
    else:
        col_stride_chk = f"{col_arr}.strides[0] == 4"
        col_base_decl = f"        const wp::int32* __restrict__ _ci_base = {col_arr}.data;\n"

    loop_body = (
        "    for (int _wave_base = 0; _wave_base < dim.shape[1]; _wave_base += 32) {\n"
        "        const int _wave_col = _wave_base + static_cast<int>(threadIdx.x & 31u);\n"
        "        const bool _wave_col_valid = (_wave_col < dim.shape[1]);\n"
        "        int _csr_nnz = 0;\n"
        "        int _csr_rowadr = 0;\n"
        "        wp::float32 _csr_scale = 0.0f;\n"
        "        {\n"
        + decl_part
        + "\n        if (_wave_col_valid) {\n"
        + preamble
        + f"\n            _csr_nnz = {nnz};\n"
        + f"            _csr_rowadr = {rowadr};\n"
        + f"            _csr_scale = {scale};\n"
        + "            if (!("
        + col_stride_chk
        + f" && {val_arr}.strides[1] == 4 && {val_arr}.strides[0] >= 0 && (({val_arr}.strides[0] & 3) == 0))) {{\n"
        + orig_loop
        + "\n                _csr_nnz = 0;\n"
        + "            }\n"
        + "            _wave_col_next:;\n"
        + "        }\n"
        + "        }\n"
        + "        unsigned int _csr_mask = static_cast<unsigned int>(__ballot(_csr_nnz > 0 && _csr_scale != 0.0f));\n"
        + "        if (_csr_mask != 0u) {\n"
        + "            const int _wl = __lane_id();\n"
        + col_base_decl
        + f"            const size_t _vi_s0 = static_cast<size_t>({val_arr}.strides[0]) >> 2;\n"
        + f"            const wp::float32* __restrict__ _vi_base = {val_arr}.data + static_cast<size_t>(_wave_world) * _vi_s0;\n"
        + "            while (_csr_mask != 0u) {\n"
        + "                const int _s = __ffs(_csr_mask) - 1;\n"
        + "                _csr_mask &= _csr_mask - 1u;\n"
        + "                const int _wn = __shfl(_csr_nnz, _s);\n"
        + "                const int _wr = __shfl(_csr_rowadr, _s);\n"
        + "                const wp::float32 _wf = __shfl(_csr_scale, _s);\n"
        + "                const wp::int32* __restrict__ _ci_row = _ci_base + _wr;\n"
        + "                const wp::float32* __restrict__ _vi_row = _vi_base + _wr;\n"
        + "                for (int _wk = _wl; _wk < _wn; _wk += 32) {\n"
        + "                    wp_lds_accum.add(_ci_row[_wk], _vi_row[_wk] * _wf);\n"
        + "                }\n"
        + "            }\n"
        + "        }\n"
        + "    }\n"
    )
    return loop_body, True


def project_wave_lds_row(adj, options, forward_body: str):
    """Project a 2D row-owned FP32 atomic_add kernel to wave-owned LDS accumulation."""
    if adj.kernel_dim != 2 or not _eligible_common(adj, options):
        return None
    if getattr(adj, "hip_tid_axis0_mutated", False):
        return None
    block_dim = options.get("block_dim", 256)
    if block_dim not in (32, 64, 128, 256):
        return None
    if adj.get_total_required_shared() > 0 or any(
        is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables
    ):
        return None

    sites = getattr(adj, "hip_wave_lds_row_sites", None)
    disqualified = getattr(adj, "hip_wave_lds_disqualified", set())
    if not sites:
        return None

    arg_index = {
        arg.label: i
        for i, arg in enumerate(adj.args)
        if matches_array_class(arg.type, array) and arg.type.ndim == 2 and arg.type.dtype == float32
    }
    candidates = {label for label, _, _ in sites if label in arg_index and label not in disqualified}
    if len(candidates) != 1:
        return None

    target_label = next(iter(candidates))
    target_idx = arg_index[target_label]
    target_emit = f"var_{target_label}"

    rewritten = forward_body
    replaced = 0
    for label, orig_call, repl_call in sites:
        if label != target_label:
            continue
        if orig_call not in rewritten:
            return None
        rewritten = rewritten.replace(orig_call, repl_call, 1)
        replaced += 1

    # Also rewrite the CSR burst loop emitted by finalize_hip_csr_burst if present.
    burst_pat = re.compile(
        rf"wp::hip_atomic_add_predicted_row\(row,\s*(cols\[k\]),\s*(wp::mul\(vals\[k\],\s*[^)]+\)),\s*"
        rf"{re.escape(target_emit)},\s*[^,]+,\s*_idx,\s*dim,\s*wp_predictions\);"
    )
    rewritten, burst_count = burst_pat.subn(r"wp_lds_accum.add(\1, \2);", rewritten)
    if replaced == 0 and burst_count == 0:
        return None

    # Ensure no dangling wp_predictions reference or unrewritten atomic on target remains.
    if "wp_predictions" in rewritten:
        return None
    for line in rewritten.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("//"):
            continue
        if "atomic_" in stripped and target_emit in stripped:
            return None

    # Generalize to arbitrary bounds.shape[1] >= 32 by looping each wave32 over
    # columns j = lane, lane + 32, ... for its owned row _wave_world = _idx / 32.
    tid2d_pat = re.compile(r"\bbuiltin_tid2d\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;")
    code_only = "\n".join(line.split("//", 1)[0] for line in rewritten.splitlines())
    general_cols = False
    if (
        tid2d_pat.search(code_only)
        and "_idx" not in code_only
        and "builtin_block_dim" not in code_only
        and "__syncthreads" not in code_only
    ):
        rewritten = tid2d_pat.sub(r"\1 = _wave_world; \2 = _wave_col;", rewritten)
        rewritten = re.sub(r"\b(?:return|continue)\s*;", "goto _wave_col_next;", rewritten)
        csr_body, is_csr_t = _rewrite_wave_lds_csr_transpose(adj, rewritten)
        if is_csr_t:
            rewritten = csr_body
        else:
            rewritten = (
                "    for (int _wave_col = static_cast<int>(threadIdx.x & 31u); _wave_col < dim.shape[1]; _wave_col += 32) {\n"
                "        {\n"
                + rewritten
                + "\n        }\n"
                "        _wave_col_next:;\n"
                "    }\n"
            )
        reset_str = (
            "const int _wave_world = static_cast<int>(_idx / 32); "
            "if (_wave_world >= dim.shape[0]) return; "
            f"wp::HipWaveLdsRowAccum<{block_dim}> wp_lds_accum(wp_lds_buf + (threadIdx.x / 32) * 128, {target_emit}, _idx);"
        )
        general_cols = True
    else:
        reset_str = (
            f"wp::HipWaveLdsRowAccum<{block_dim}> wp_lds_accum(wp_lds_buf + (threadIdx.x / 32) * 128, {target_emit}, _idx);"
        )

    storage_str = f"__shared__ float wp_lds_buf[{(block_dim // 32) * 256}];"
    return storage_str, reset_str, rewritten, (target_idx, block_dim, general_cols)


def project_lane_column_cas(adj, options, forward_body: str):
    """Project lane-strided 2D row FP32 atomics (block_dim=32) to host-validated CAS."""
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or options.get("enable_backward")
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or not options.get("hip_coalesce_local_fp32")
        or getattr(adj, "hip_tid_axis0_mutated", False)
        or getattr(adj, "hip_lane_col_mutated", False)
    ):
        return None

    sites = getattr(adj, "hip_lane_col_sites", None)
    if not sites:
        return None

    arg_index = {
        arg.label: i
        for i, arg in enumerate(adj.args)
        if matches_array_class(arg.type, array) and arg.type.ndim == 2 and arg.type.dtype == float32
    }

    rewritten = forward_body
    target_indices = []
    seen = set()
    for label, orig_call, repl_call in sites:
        if label not in arg_index:
            return None
        if orig_call not in rewritten:
            return None
        rewritten = rewritten.replace(orig_call, repl_call, 1)
        idx = arg_index[label]
        if idx not in seen:
            seen.add(idx)
            target_indices.append(idx)

    if not target_indices:
        return None

    return rewritten, tuple(target_indices)


def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return stmts[1:]
    return stmts


def _extract_tid2d_names(stmt: ast.stmt) -> tuple[str, str] | None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, (ast.Tuple, ast.List)) or len(target.elts) != 2:
        return None
    if not all(isinstance(e, ast.Name) for e in target.elts):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call) or call.args or call.keywords:
        return None
    if isinstance(call.func, ast.Attribute) and call.func.attr == "tid":
        return target.elts[0].id, target.elts[1].id
    return None


def _is_bare_return(stmts: list[ast.stmt]) -> bool:
    return len(stmts) == 1 and isinstance(stmts[0], ast.Return) and stmts[0].value is None


def _match_world_subscript(node: ast.expr, world_name: str, arg_map: dict[str, tuple[int, object]]) -> tuple[int, object] | None:
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
        return None
    if not isinstance(node.slice, ast.Name) or node.slice.id != world_name:
        return None
    return arg_map.get(node.value.id)


def _extract_leading_world_guards(
    adj, stmts: list[ast.stmt], world_name: str
) -> tuple[list[list], list[ast.stmt]]:
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    guards: list[list] = []
    idx = 0
    while idx < len(stmts):
        stmt = stmts[idx]
        if not isinstance(stmt, ast.If) or stmt.orelse or not _is_bare_return(stmt.body):
            break
        test = stmt.test
        # Pattern 1: if bool_arr[worldid]: return
        sub = _match_world_subscript(test, world_name, arg_map)
        if sub is not None:
            param_idx, param_type = sub
            if matches_array_class(param_type, array) and param_type.ndim == 1 and param_type.dtype == wp_bool:
                guards.append(["truthy", param_idx])
                idx += 1
                continue
        # Pattern 2: if int_arr[worldid] == 0: return
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == 0
            and type(test.comparators[0].value) is int
        ):
            sub = _match_world_subscript(test.left, world_name, arg_map)
            if sub is not None:
                param_idx, param_type = sub
                if matches_array_class(param_type, array) and param_type.ndim == 1 and param_type.dtype == int32:
                    guards.append(["eq0", param_idx])
                    idx += 1
                    continue
        break
    return guards, stmts[idx:]


def _contains_return(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Return):
                return True
    return False


def match_zero_2d(adj, options):
    """Match a 2D FP32 row-zeroing kernel with optional leading per-world early-return guards."""
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or adj.kernel_dim != 2
        or not _eligible_common(adj, options)
        or adj.tree is None
        or not adj.tree.body
    ):
        return None
    stmts = _strip_docstring(adj.tree.body[0].body)
    if len(stmts) < 2:
        return None
    tid_names = _extract_tid2d_names(stmts[0])
    if tid_names is None:
        return None
    world_name, col_name = tid_names
    guards, rest = _extract_leading_world_guards(adj, stmts[1:], world_name)
    if len(rest) != 1:
        return None
    assign = rest[0]
    if not isinstance(assign, ast.Assign) or len(assign.targets) != 1:
        return None
    if not isinstance(assign.value, ast.Constant) or assign.value.value != 0.0:
        return None
    target = assign.targets[0]
    if (
        not isinstance(target, ast.Subscript)
        or not isinstance(target.value, ast.Name)
        or not isinstance(target.slice, ast.Tuple)
        or len(target.slice.elts) != 2
        or not isinstance(target.slice.elts[0], ast.Name)
        or not isinstance(target.slice.elts[1], ast.Name)
        or target.slice.elts[0].id != world_name
        or target.slice.elts[1].id != col_name
    ):
        return None
    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}
    out_info = arg_map.get(target.value.id)
    if out_info is None:
        return None
    out_idx, out_type = out_info
    if not (matches_array_class(out_type, array) and out_type.ndim == 2 and out_type.dtype == float32):
        return None
    return {
        "role": "zero_2d",
        "out_idx": out_idx,
        "guards": guards,
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


def _arg_byte_sizes(adj) -> list[int] | None:
    sizes: list[int] = []
    for arg in adj.args:
        if is_struct(arg.type):
            return None
        if is_array(arg.type):
            if not matches_array_class(arg.type, array) or is_struct(arg.type.dtype):
                return None
            sizes.append(ctypes.sizeof(array_t))
        elif hasattr(arg.type, "_type_"):
            sizes.append(ctypes.sizeof(arg.type._type_))
        else:
            return None
    return sizes


def _eligible_graph_role(adj, options) -> bool:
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
        or not options.get("hip_coalesce_local_fp32")
        or _has_unsupported_param(adj)
        or adj.tree is None
        or not adj.tree.body
    ):
        return False
    return True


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

    def visit_If(self, node):
        val = self._eval_wp_static(node.test)
        if isinstance(val, bool):
            stmts = node.body if val else node.orelse
            out = []
            for s in stmts:
                res = self.visit(s)
                if isinstance(res, list):
                    out.extend(res)
                elif res is not None:
                    out.append(res)
            return out
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            stmts = node.body if node.test.value else node.orelse
            out = []
            for s in stmts:
                res = self.visit(s)
                if isinstance(res, list):
                    out.extend(res)
                elif res is not None:
                    out.append(res)
            return out
        return self.generic_visit(node)


def _clone_ast(node):
    if isinstance(node, ast.AST):
        return type(node)(
            **{field: _clone_ast(getattr(node, field)) for field in node._fields if hasattr(node, field)}
        )
    if isinstance(node, list):
        return [_clone_ast(item) for item in node]
    return node


def _fold_body_stmts(adj) -> list[ast.stmt]:
    raw = _strip_docstring(list(adj.tree.body[0].body))
    mod = ast.Module(body=_clone_ast(raw), type_ignores=[])
    return _FoldStatic(adj).visit(mod).body


def _extract_tid1d_name(stmt: ast.stmt) -> str | None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, ast.Name):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call) or call.args or call.keywords:
        return None
    if isinstance(call.func, ast.Attribute) and call.func.attr == "tid":
        return target.id
    return None


def _match_2d_subscript(
    node: ast.expr, world_name: str, col_name: str, arg_map: dict[str, tuple[int, object]]
) -> tuple[int, object] | None:
    if (
        not isinstance(node, ast.Subscript)
        or not isinstance(node.value, ast.Name)
        or not isinstance(node.slice, ast.Tuple)
        or len(node.slice.elts) != 2
        or not isinstance(node.slice.elts[0], ast.Name)
        or not isinstance(node.slice.elts[1], ast.Name)
        or node.slice.elts[0].id != world_name
        or node.slice.elts[1].id != col_name
    ):
        return None
    return arg_map.get(node.value.id)


def _match_eq0_world(
    node: ast.expr, world_name: str, arg_map: dict[str, tuple[int, object]]
) -> int | None:
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and len(node.comparators) == 1
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value == 0
        and type(node.comparators[0].value) is int
    ):
        sub = _match_world_subscript(node.left, world_name, arg_map)
        if sub is not None:
            param_idx, param_type = sub
            if matches_array_class(param_type, array) and param_type.ndim == 1 and param_type.dtype == int32:
                return param_idx
    return None


def _is_float_const(node: ast.expr, expected: float) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and type(node.value) is not bool:
        return float(node.value) == expected
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and not node.keywords
    ):
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and type(arg.value) is not bool:
            return float(arg.value) == expected
    return False


def match_zero_grad_dot(adj, options):
    """Match a 1D (W,) kernel resetting/scaling grad_dot, newton_decrement, grad_scale, search_unchanged."""
    if adj.kernel_dim != 1 or not _eligible_graph_role(adj, options):
        return None
    stmts = _fold_body_stmts(adj)
    if len(stmts) < 6:
        return None
    world_name = _extract_tid1d_name(stmts[0])
    if world_name is None:
        return None

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    def _check_1d(sub, dtype) -> int | None:
        if sub is None:
            return None
        p_idx, p_type = sub
        if matches_array_class(p_type, array) and p_type.ndim == 1 and p_type.dtype == dtype:
            return p_idx
        return None

    # Stmt 1: unchanged[w] = False  OR  unchanged[w] = done[w] or changed[w] == 0
    s1 = stmts[1]
    if not isinstance(s1, ast.Assign) or len(s1.targets) != 1:
        return None
    unchanged_idx = _check_1d(_match_world_subscript(s1.targets[0], world_name, arg_map), wp_bool)
    if unchanged_idx is None:
        return None

    stable_fast = False
    done_idx_0 = -1
    changed_idx = -1
    if isinstance(s1.value, ast.Constant) and s1.value.value is False:
        stable_fast = False
    elif (
        isinstance(s1.value, ast.BoolOp)
        and isinstance(s1.value.op, ast.Or)
        and len(s1.value.values) == 2
    ):
        d_idx = _check_1d(_match_world_subscript(s1.value.values[0], world_name, arg_map), wp_bool)
        c_idx = _match_eq0_world(s1.value.values[1], world_name, arg_map)
        if d_idx is None or c_idx is None:
            return None
        stable_fast = True
        done_idx_0 = d_idx
        changed_idx = c_idx
    else:
        return None

    # Stmt 2: if done[w]: return
    s2 = stmts[2]
    if not isinstance(s2, ast.If) or s2.orelse or not _is_bare_return(s2.body):
        return None
    done_idx = _check_1d(_match_world_subscript(s2.test, world_name, arg_map), wp_bool)
    if done_idx is None:
        return None
    if stable_fast and done_idx != done_idx_0:
        return None

    alpha_idx = -1
    scale_idx_s = -1
    grad_dot_idx_s = -1
    ndec_idx_s = -1

    if stable_fast:
        if len(stmts) != 7:
            return None
        s3 = stmts[3]
        if not isinstance(s3, ast.If) or s3.orelse or len(s3.body) != 9:
            return None
        if _match_eq0_world(s3.test, world_name, arg_map) != changed_idx:
            return None
        b = s3.body
        # b[0]: sigma = scale[w]
        if not isinstance(b[0], ast.Assign) or len(b[0].targets) != 1 or not isinstance(b[0].targets[0], ast.Name):
            return None
        sigma_var = b[0].targets[0].id
        scale_idx_s = _check_1d(_match_world_subscript(b[0].value, world_name, arg_map), float32)
        if scale_idx_s is None:
            return None
        # b[1]: new_sigma = sigma - alpha[w]
        if (
            not isinstance(b[1], ast.Assign)
            or len(b[1].targets) != 1
            or not isinstance(b[1].targets[0], ast.Name)
            or not isinstance(b[1].value, ast.BinOp)
            or not isinstance(b[1].value.op, ast.Sub)
            or not isinstance(b[1].value.left, ast.Name)
            or b[1].value.left.id != sigma_var
        ):
            return None
        new_sigma_var = b[1].targets[0].id
        alpha_idx = _check_1d(_match_world_subscript(b[1].value.right, world_name, arg_map), float32)
        if alpha_idx is None:
            return None
        # b[2]: ratio = float(0.0)
        if (
            not isinstance(b[2], ast.Assign)
            or len(b[2].targets) != 1
            or not isinstance(b[2].targets[0], ast.Name)
            or not _is_float_const(b[2].value, 0.0)
        ):
            return None
        ratio_var = b[2].targets[0].id
        # b[3]: if sigma != 0.0: ratio = new_sigma / sigma
        if (
            not isinstance(b[3], ast.If)
            or b[3].orelse
            or len(b[3].body) != 1
            or not isinstance(b[3].test, ast.Compare)
            or len(b[3].test.ops) != 1
            or not isinstance(b[3].test.ops[0], ast.NotEq)
            or not isinstance(b[3].test.left, ast.Name)
            or b[3].test.left.id != sigma_var
            or len(b[3].test.comparators) != 1
            or not _is_float_const(b[3].test.comparators[0], 0.0)
        ):
            return None
        r_ass = b[3].body[0]
        if (
            not isinstance(r_ass, ast.Assign)
            or len(r_ass.targets) != 1
            or not isinstance(r_ass.targets[0], ast.Name)
            or r_ass.targets[0].id != ratio_var
            or not isinstance(r_ass.value, ast.BinOp)
            or not isinstance(r_ass.value.op, ast.Div)
            or not isinstance(r_ass.value.left, ast.Name)
            or r_ass.value.left.id != new_sigma_var
            or not isinstance(r_ass.value.right, ast.Name)
            or r_ass.value.right.id != sigma_var
        ):
            return None
        # b[4]: ratio_sq = ratio * ratio
        if (
            not isinstance(b[4], ast.Assign)
            or len(b[4].targets) != 1
            or not isinstance(b[4].targets[0], ast.Name)
            or not isinstance(b[4].value, ast.BinOp)
            or not isinstance(b[4].value.op, ast.Mult)
            or not isinstance(b[4].value.left, ast.Name)
            or b[4].value.left.id != ratio_var
            or not isinstance(b[4].value.right, ast.Name)
            or b[4].value.right.id != ratio_var
        ):
            return None
        ratio_sq_var = b[4].targets[0].id
        if len({sigma_var, new_sigma_var, ratio_var, ratio_sq_var, world_name}) != 5:
            return None
        # b[5]: grad_dot[w] *= ratio_sq
        if (
            not isinstance(b[5], ast.AugAssign)
            or not isinstance(b[5].op, ast.Mult)
            or not isinstance(b[5].value, ast.Name)
            or b[5].value.id != ratio_sq_var
        ):
            return None
        grad_dot_idx_s = _check_1d(_match_world_subscript(b[5].target, world_name, arg_map), float32)
        # b[6]: ndec[w] *= ratio_sq
        if (
            not isinstance(b[6], ast.AugAssign)
            or not isinstance(b[6].op, ast.Mult)
            or not isinstance(b[6].value, ast.Name)
            or b[6].value.id != ratio_sq_var
        ):
            return None
        ndec_idx_s = _check_1d(_match_world_subscript(b[6].target, world_name, arg_map), float32)
        # b[7]: scale[w] = new_sigma
        if (
            not isinstance(b[7], ast.Assign)
            or len(b[7].targets) != 1
            or not isinstance(b[7].value, ast.Name)
            or b[7].value.id != new_sigma_var
        ):
            return None
        scale_idx_w = _check_1d(_match_world_subscript(b[7].targets[0], world_name, arg_map), float32)
        if grad_dot_idx_s is None or ndec_idx_s is None or scale_idx_w != scale_idx_s:
            return None
        # b[8]: return
        if not isinstance(b[8], ast.Return) or b[8].value is not None:
            return None
        rest = stmts[4:]
    else:
        if len(stmts) != 6:
            return None
        rest = stmts[3:]

    # Final 3 statements: grad_dot[w] = 0.0; ndec[w] = 0.0; scale[w] = 1.0
    def _match_set_const(stmt: ast.stmt, expected: float) -> int | None:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not _is_float_const(stmt.value, expected):
            return None
        return _check_1d(_match_world_subscript(stmt.targets[0], world_name, arg_map), float32)

    grad_dot_idx = _match_set_const(rest[0], 0.0)
    ndec_idx = _match_set_const(rest[1], 0.0)
    scale_idx = _match_set_const(rest[2], 1.0)
    if grad_dot_idx is None or ndec_idx is None or scale_idx is None:
        return None
    if len({grad_dot_idx, ndec_idx, scale_idx}) != 3:
        return None
    if stable_fast:
        if scale_idx != scale_idx_s or {grad_dot_idx, ndec_idx} != {grad_dot_idx_s, ndec_idx_s}:
            return None

    return {
        "role": "zero_grad_dot",
        "stable_fast": stable_fast,
        "changed_idx": changed_idx,
        "alpha_idx": alpha_idx,
        "done_idx": done_idx,
        "grad_dot_idx": grad_dot_idx,
        "ndec_idx": ndec_idx,
        "scale_idx": scale_idx,
        "unchanged_idx": unchanged_idx,
        "num_args": len(adj.args),
        "kernel_dim": 1,
    }


def match_grad_2d(adj, options):
    """Match a 2D (W, nv) gradient + atomic_add(grad_dot, w, g * g) kernel."""
    if adj.kernel_dim != 2 or not _eligible_graph_role(adj, options):
        return None
    stmts = _fold_body_stmts(adj)
    if len(stmts) < 5:
        return None
    tid_names = _extract_tid2d_names(stmts[0])
    if tid_names is None:
        return None
    world_name, col_name = tid_names
    guards, rest = _extract_leading_world_guards(adj, stmts[1:], world_name)
    if len(rest) != 3:
        return None

    truthy_guards = [idx for kind, idx in guards if kind == "truthy"]
    eq0_guards = [idx for kind, idx in guards if kind == "eq0"]
    if len(truthy_guards) != 1 or len(eq0_guards) > 1 or len(guards) != len(truthy_guards) + len(eq0_guards):
        return None
    done_idx = truthy_guards[0]
    stable_fast = len(eq0_guards) == 1
    changed_idx = eq0_guards[0] if stable_fast else -1

    arg_map = {arg.label: (i, arg.type) for i, arg in enumerate(adj.args)}

    def _check_2d_f32(node: ast.expr) -> int | None:
        sub = _match_2d_subscript(node, world_name, col_name, arg_map)
        if sub is None:
            return None
        p_idx, p_type = sub
        if matches_array_class(p_type, array) and p_type.ndim == 2 and p_type.dtype == float32:
            return p_idx
        return None

    # rest[0]: g = ma[w, j] - smooth[w, j] - qfrc[w, j]
    r0 = rest[0]
    if (
        not isinstance(r0, ast.Assign)
        or len(r0.targets) != 1
        or not isinstance(r0.targets[0], ast.Name)
        or not isinstance(r0.value, ast.BinOp)
        or not isinstance(r0.value.op, ast.Sub)
        or not isinstance(r0.value.left, ast.BinOp)
        or not isinstance(r0.value.left.op, ast.Sub)
    ):
        return None
    g_var = r0.targets[0].id
    ma_idx = _check_2d_f32(r0.value.left.left)
    smooth_idx = _check_2d_f32(r0.value.left.right)
    qfrc_idx = _check_2d_f32(r0.value.right)
    if ma_idx is None or smooth_idx is None or qfrc_idx is None:
        return None

    # rest[1]: grad_out[w, j] = g
    r1 = rest[1]
    if (
        not isinstance(r1, ast.Assign)
        or len(r1.targets) != 1
        or not isinstance(r1.value, ast.Name)
        or r1.value.id != g_var
    ):
        return None
    grad_idx = _check_2d_f32(r1.targets[0])
    if grad_idx is None:
        return None

    # rest[2]: wp.atomic_add(dot_out, w, g * g)
    r2 = rest[2]
    if not isinstance(r2, ast.Expr) or not isinstance(r2.value, ast.Call):
        return None
    call = r2.value
    if (
        not isinstance(call.func, ast.Attribute)
        or call.func.attr != "atomic_add"
        or len(call.args) != 3
        or call.keywords
        or not isinstance(call.args[0], ast.Name)
        or not isinstance(call.args[1], ast.Name)
        or call.args[1].id != world_name
        or not isinstance(call.args[2], ast.BinOp)
        or not isinstance(call.args[2].op, ast.Mult)
        or not isinstance(call.args[2].left, ast.Name)
        or call.args[2].left.id != g_var
        or not isinstance(call.args[2].right, ast.Name)
        or call.args[2].right.id != g_var
    ):
        return None
    dot_info = arg_map.get(call.args[0].id)
    if dot_info is None:
        return None
    grad_dot_idx, dot_type = dot_info
    if not (matches_array_class(dot_type, array) and dot_type.ndim == 1 and dot_type.dtype == float32):
        return None

    return {
        "role": "grad_2d",
        "stable_fast": stable_fast,
        "ma_idx": ma_idx,
        "smooth_idx": smooth_idx,
        "qfrc_idx": qfrc_idx,
        "changed_idx": changed_idx,
        "done_idx": done_idx,
        "grad_idx": grad_idx,
        "grad_dot_idx": grad_dot_idx,
        "num_args": len(adj.args),
        "kernel_dim": 2,
    }


def project_wave_lds_row_store_only(adj, options, wave_lds_result):
    """Build a store-only _wave_lds_row sibling for graph-level zero + force-scatter fusion."""
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if arch != "gfx1201" or adj.tree is None or not adj.tree.body:
        return None
    stmts = _strip_docstring(adj.tree.body[0].body)
    if len(stmts) < 2:
        return None
    tid_names = _extract_tid2d_names(stmts[0])
    if tid_names is None:
        return None
    world_name, _col_name = tid_names
    guards, rest = _extract_leading_world_guards(adj, stmts[1:], world_name)
    lds_storage, lds_reset, lds_body, lds_meta = wave_lds_result
    target_idx, block_dim = lds_meta[0], lds_meta[1]
    general_cols = bool(lds_meta[2]) if len(lds_meta) > 2 else False
    if not rest or ((guards or not general_cols) and _contains_return(rest)):
        return None
    old_ctor = f"wp::HipWaveLdsRowAccum<{block_dim}>"
    if old_ctor not in lds_reset:
        return None
    store_only_reset = lds_reset.replace(old_ctor, f"wp::HipWaveLdsRowAccum<{block_dim}, true>", 1)
    if general_cols:
        if not guards:
            store_only_body = lds_body + "\n    wp_lds_accum.commit();\n"
        else:
            loop_end = "\n        }\n        _wave_col_next:;\n    }\n"
            if lds_body.endswith(loop_end):
                store_only_body = lds_body[: -len(loop_end)] + "\n            wp_lds_accum.commit();" + loop_end
            else:
                marker = "\n            _wave_col_next:;"
                if marker not in lds_body:
                    return None
                idx = lds_body.rfind(marker)
                store_only_body = lds_body[:idx] + "\n            wp_lds_accum.commit();" + lds_body[idx:]
    else:
        store_only_body = lds_body + "\n    wp_lds_accum.commit();\n"
    truthy_guards = [idx for kind, idx in guards if kind == "truthy"]
    eq0_guards = [idx for kind, idx in guards if kind == "eq0"]
    meta = {
        "role": "force_scatter_lds",
        "out_idx": target_idx,
        "block_dim": block_dim,
        "guards": guards,
        "done_idx": truthy_guards[0] if len(truthy_guards) == 1 else -1,
        "eq0_idx": eq0_guards[0] if len(eq0_guards) == 1 else -1,
        "num_args": len(adj.args),
        "arg_sizes": _arg_byte_sizes(adj),
        "kernel_dim": 2,
        "general_cols": general_cols,
    }
    return lds_storage, store_only_reset, store_only_body, meta


def project_wave_lds_row_grad(adj, options, wave_lds_result, store_only_meta, forward_args: str):
    """Build a fused _wave_lds_row_grad sibling combining force_scatter_lds + zero_grad_dot + grad_2d."""
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if arch != "gfx1201" or not store_only_meta or store_only_meta.get("arg_sizes") is None:
        return None
    guards = store_only_meta.get("guards", ())
    truthy_guards = [idx for kind, idx in guards if kind == "truthy"]
    eq0_guards = [idx for kind, idx in guards if kind == "eq0"]
    if len(truthy_guards) != 1 or len(eq0_guards) > 1 or len(guards) != len(truthy_guards) + len(eq0_guards):
        return None

    lds_storage, lds_reset, lds_body, lds_meta = wave_lds_result
    target_idx, block_dim = lds_meta[0], lds_meta[1]
    old_ctor = f"wp::HipWaveLdsRowAccum<{block_dim}>"
    if old_ctor not in lds_reset:
        return None
    store_only_reset = lds_reset.replace(old_ctor, f"wp::HipWaveLdsRowAccum<{block_dim}, true>", 1)

    done_emit = f"var_{adj.args[truthy_guards[0]].label}"
    out_emit = f"var_{adj.args[target_idx].label}"
    eq0_emit = f"var_{adj.args[eq0_guards[0]].label}" if eq0_guards else None
    eq0_expr = f"(*wp::address({eq0_emit}, _fg_w) == 0)" if eq0_emit is not None else "false"

    grad_args = (
        forward_args
        + ",\n    wp::int32 wp_fg_stable_fast"
        + ",\n    wp::array_t<wp::float32> wp_fg_smooth"
        + ",\n    wp::array_t<wp::float32> wp_fg_ma"
        + ",\n    wp::array_t<wp::float32> wp_fg_alpha"
        + ",\n    wp::array_t<wp::float32> wp_fg_grad"
        + ",\n    wp::array_t<wp::float32> wp_fg_grad_dot"
        + ",\n    wp::array_t<wp::float32> wp_fg_ndec"
        + ",\n    wp::array_t<wp::float32> wp_fg_scale"
        + ",\n    wp::array_t<bool> wp_fg_unchanged"
    )

    prologue = f"""const int _fg_w = static_cast<int>(_idx / 32);
    const unsigned _fg_lane = threadIdx.x & 31u;
    if (_fg_w < dim.shape[0]) {{
        const bool _fg_done = *wp::address({done_emit}, _fg_w);
        const bool _fg_eq0 = {eq0_expr};
        const bool _fg_unchanged = (wp_fg_stable_fast != 0) ? (_fg_done || _fg_eq0) : false;
        if (_fg_lane == 0u) {{
            *wp::address(wp_fg_unchanged, _fg_w) = _fg_unchanged;
            if (!_fg_done && wp_fg_stable_fast != 0 && _fg_eq0) {{
                const float _fg_sigma = *wp::address(wp_fg_scale, _fg_w);
                const float _fg_new_sigma = wp::sub(_fg_sigma, *wp::address(wp_fg_alpha, _fg_w));
                const float _fg_ratio = (_fg_sigma != 0.0f) ? wp::div(_fg_new_sigma, _fg_sigma) : 0.0f;
                const float _fg_ratio_sq = wp::mul(_fg_ratio, _fg_ratio);
                *wp::address(wp_fg_grad_dot, _fg_w) = wp::mul(*wp::address(wp_fg_grad_dot, _fg_w), _fg_ratio_sq);
                *wp::address(wp_fg_ndec, _fg_w) = wp::mul(*wp::address(wp_fg_ndec, _fg_w), _fg_ratio_sq);
                *wp::address(wp_fg_scale, _fg_w) = _fg_new_sigma;
            }}
        }}
        if (_fg_done || (wp_fg_stable_fast != 0 && _fg_eq0)) {{
            return;
        }}
        if (_fg_eq0) {{
            const int _fg_ncols = {out_emit}.shape[1];
            float _fg_dot = 0.0f;
            for (int _c = static_cast<int>(_fg_lane); _c < _fg_ncols; _c += 32) {{
                const float _qfc = *wp::address({out_emit}, _fg_w, _c);
                const float _g = wp::sub(wp::sub(*wp::address(wp_fg_ma, _fg_w, _c), *wp::address(wp_fg_smooth, _fg_w, _c)), _qfc);
                *wp::address(wp_fg_grad, _fg_w, _c) = _g;
                _fg_dot = wp::add(_fg_dot, wp::mul(_g, _g));
            }}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
            _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 16, 32));
            _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 8, 32));
            _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 4, 32));
            _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 2, 32));
            _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 1, 32));
#endif
            if (_fg_lane == 0u) {{
                *wp::address(wp_fg_grad_dot, _fg_w) = _fg_dot;
                *wp::address(wp_fg_ndec, _fg_w) = 0.0f;
                *wp::address(wp_fg_scale, _fg_w) = 1.0f;
            }}
            return;
        }}
    }}
    {store_only_reset}"""

    epilogue = """
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    __builtin_amdgcn_wave_barrier();
    {
        const int _fg_ncols = wp_lds_accum.ncols;
        float _fg_dot = 0.0f;
        for (int _c = static_cast<int>(_fg_lane); _c < _fg_ncols; _c += 32) {
            const float _v = wp_lds_accum.wave_lds[_c];
            const float _qfc = (__float_as_uint(_v) == 0x80000000u) ? 0.0f : _v;
            wp_lds_accum.dst_row[_c] = _qfc;
            const float _g = wp::sub(wp::sub(*wp::address(wp_fg_ma, _fg_w, _c), *wp::address(wp_fg_smooth, _fg_w, _c)), _qfc);
            *wp::address(wp_fg_grad, _fg_w, _c) = _g;
            _fg_dot = wp::add(_fg_dot, wp::mul(_g, _g));
        }
        _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 16, 32));
        _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 8, 32));
        _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 4, 32));
        _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 2, 32));
        _fg_dot = wp::add(_fg_dot, __shfl_xor(_fg_dot, 1, 32));
        if (_fg_lane == 0u) {
            *wp::address(wp_fg_grad_dot, _fg_w) = _fg_dot;
            *wp::address(wp_fg_ndec, _fg_w) = 0.0f;
            *wp::address(wp_fg_scale, _fg_w) = 1.0f;
        }
        wp_lds_accum.touched = false;
        wp_lds_accum.committed = false;
    }
#endif
"""
    grad_body = lds_body + epilogue
    grad_meta = {
        "num_args": len(adj.args),
        "appended_read_arrays": [len(adj.args) + 1, len(adj.args) + 2, len(adj.args) + 3],
        "appended_write_arrays": [
            len(adj.args) + 4,
            len(adj.args) + 5,
            len(adj.args) + 6,
            len(adj.args) + 7,
            len(adj.args) + 8,
        ],
    }
    return grad_args, lds_storage, prologue, grad_body, grad_meta
