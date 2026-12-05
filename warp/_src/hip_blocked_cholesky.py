# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LDS-resident 96x96 (6x6 of 16x16) blocked Cholesky matcher for wave32 gfx1201."""

from __future__ import annotations

import ast
import builtins
import inspect
from dataclasses import dataclass

import warp as wp
from warp._src.types import array, float32, int32, matches_array_class, type_is_vector, type_length, type_scalar_type

WORKSPACE_BYTES = (3 * 256 + 96) * 4  # 3,456 B (18 waves/CU on gfx1201)

_AUGMENTED_PATTERN = (
    ast.parse("""def pattern():
    rhs_tile = api.tile_zeros(shape=(matrix_size_static, 1), dtype=float, storage="shared")
    for k in range(0, matrix_size, block_size):
        end = k + block_size
        input_rhs = api.tile_load(b, shape=(block_size, 1), offset=(k, 0), storage="shared", bounds_check=False)
        A_kk_tile = api.tile_load(
            A, shape=(block_size, block_size), offset=(k, k), storage="shared", bounds_check=False, aligned=True
        )
        input_diagonal_rhs = api.tile_view(input_rhs, shape=(border_size, 1), offset=(0, 0))
        if end == matrix_size:
            api.tile_assign(A_kk_tile, input_diagonal_rhs, offset=(0, border_size))
            A_kk_tile[border_size, border_size] = 1.0e30
        for j in range(0, k, block_size):
            U_block = api.tile_load(
                U_out, shape=(block_size, block_size), offset=(j, k), storage="shared", bounds_check=False, aligned=True
            )
            api.tile_matmul(api.tile_transpose(U_block), U_block, A_kk_tile, alpha=-1.0)
        api.tile_cholesky_inplace(A_kk_tile, fill_mode="upper")
        diagonal_border = api.tile_view(A_kk_tile, shape=(border_size, 1), offset=(0, border_size))
        if end == matrix_size:
            api.tile_assign(rhs_tile, diagonal_border, offset=(k, 0))
        api.tile_store(U_out, A_kk_tile, offset=(k, k), bounds_check=False, aligned=True)
        for i in range(end, matrix_size, block_size):
            A_ki_tile = api.tile_load(
                A, shape=(block_size, block_size), offset=(k, i), storage="shared", bounds_check=False, aligned=True
            )
            if i + block_size == matrix_size:
                api.tile_assign(A_ki_tile, input_rhs, offset=(0, border_size))
            for j in range(0, k, block_size):
                U_jk_tile = api.tile_load(
                    U_out, shape=(block_size, block_size), offset=(j, k), storage="shared", bounds_check=False, aligned=True
                )
                U_ji_tile = api.tile_load(
                    U_out, shape=(block_size, block_size), offset=(j, i), storage="shared", bounds_check=False, aligned=True
                )
                api.tile_matmul(api.tile_transpose(U_jk_tile), U_ji_tile, A_ki_tile, alpha=-1.0)
            api.tile_lower_solve_inplace(api.tile_transpose(A_kk_tile), A_ki_tile)
            panel_border = api.tile_view(A_ki_tile, shape=(block_size, 1), offset=(0, border_size))
            if i + block_size == matrix_size:
                api.tile_assign(rhs_tile, panel_border, offset=(k, 0))
            api.tile_store(U_out, A_ki_tile, offset=(k, i), bounds_check=False, aligned=True)
    for i in range(matrix_size - block_size, -1, -block_size):
        i_end = i + block_size
        tmp_tile = api.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
        for j in range(i_end, matrix_size, block_size):
            U_tile = api.tile_load(
                U_out, shape=(block_size, block_size), offset=(i, j), storage="shared", bounds_check=False, aligned=True
            )
            x_tile = api.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
            api.tile_matmul(U_tile, x_tile, tmp_tile, alpha=-1.0)
        U_tile = api.tile_load(
            U_out, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
        )
        api.tile_upper_solve_inplace(U_tile, tmp_tile)
    sums = api.vec2(0.0)
    return sums
""")
    .body[0]
    .body
)

_SOLVE_PATTERN = (
    ast.parse("""def pattern():
    rhs_tile = api.tile_load(b, shape=(matrix_size_static, 1), offset=(0, 0), storage="shared", bounds_check=False)
    for i in range(0, matrix_size, block_size):
        rhs_view = api.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
        for j in range(0, i, block_size):
            U_block = api.tile_load(
                U, shape=(block_size, block_size), offset=(j, i), storage="shared", bounds_check=False, aligned=True
            )
            y_block = api.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
            api.tile_matmul(api.tile_transpose(U_block), y_block, rhs_view, alpha=-1.0)
        U_tile = api.tile_load(
            U, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
        )
        api.tile_lower_solve_inplace(api.tile_transpose(U_tile), rhs_view)
    for i in range(matrix_size - block_size, -1, -block_size):
        i_end = i + block_size
        tmp_tile = api.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
        for j in range(i_end, matrix_size, block_size):
            U_tile = api.tile_load(
                U, shape=(block_size, block_size), offset=(i, j), storage="shared", bounds_check=False, aligned=True
            )
            x_tile = api.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
            api.tile_matmul(U_tile, x_tile, tmp_tile, alpha=-1.0)
        U_tile = api.tile_load(
            U, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
        )
        api.tile_upper_solve_inplace(U_tile, tmp_tile)
    sums = api.vec2(0.0)
    return sums
""")
    .body[0]
    .body
)

_NEWTON_BRANCH_PATTERN = ast.parse("sums = newton_fn(rhs_tile, b, result_out)").body
_STORE_BRANCH_PATTERN = ast.parse("api.tile_store(result_out, rhs_tile, offset=(0, 0), bounds_check=False)").body

_NEWTON_DECREMENT_PATTERN = (
    ast.parse("""def pattern():
    grad_tile = api.tile_load(b, shape=(vector_size_static, 1), offset=(0, 0), bounds_check=False)
    active_solution = api.tile_view(solution_tile, shape=(vector_size_static, 1), offset=(0, 0))
    api.tile_store(search_out, api.tile_map(api.mul, active_solution, -1.0), bounds_check=False)
    return api.tile_reduce(api.add, api.tile_map(search_sums, grad_tile, active_solution))[0]
""")
    .body[0]
    .body
)

_SEARCH_SUMS_PATTERN = (
    ast.parse("""def pattern():
    return api.vec2(solution * solution, grad * solution)
""")
    .body[0]
    .body
)


@dataclass(frozen=True)
class BlockedCholeskyMatch:
    kind: str  # "augmented" or "solve"
    with_newton: bool
    vector_size: int


def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
        return stmts[1:]
    return stmts


def _is_2d_float32_array(t) -> bool:
    return matches_array_class(t, array) and t.ndim == 2 and t.dtype == float32


def _is_vec2f(t) -> bool:
    return type_is_vector(t) and type_length(t) == 2 and type_scalar_type(t) == float32


def _resolve_const(adj, name: str):
    val = adj.resolve_path([name])
    if val is not None:
        return val
    func = getattr(adj, "func", None)
    if func is not None:
        closure = inspect.getclosurevars(func)
        if name in closure.nonlocals:
            return closure.nonlocals[name]
        if name in closure.globals:
            return closure.globals[name]
        if name in closure.builtins:
            return closure.builtins[name]
    return None


def _verify_newton_callee(adj) -> int | None:
    from warp._src.codegen import _match_hip_gather_loop  # noqa: PLC0415

    if len(adj.called_user_functions) != 1:
        return None
    callee = next(iter(adj.called_user_functions))
    cadj = callee.adj
    if cadj.tree is None or not cadj.tree.body:
        return None
    cbody = _strip_docstring(cadj.tree.body[0].body)
    cnames: dict[str, str] = {}
    if not _match_hip_gather_loop(_NEWTON_DECREMENT_PATTERN, cbody, cnames):
        return None
    if len(set(cnames.values())) != len(cnames):
        return None
    if _resolve_const(cadj, cnames["api"]) is not wp:
        return None
    vector_size = _resolve_const(cadj, cnames["vector_size_static"])
    if not isinstance(vector_size, int) or not (1 <= vector_size <= 96):
        return None
    if len(cadj.args) != 3:
        return None
    if (
        cadj.args[0].label != cnames["solution_tile"]
        or cadj.args[1].label != cnames["b"]
        or cadj.args[2].label != cnames["search_out"]
    ):
        return None
    sums_func = _resolve_const(cadj, cnames["search_sums"])
    if sums_func is None or not hasattr(sums_func, "adj") or sums_func.adj.tree is None:
        return None
    sadj = sums_func.adj
    sbody = _strip_docstring(sadj.tree.body[0].body)
    snames: dict[str, str] = {}
    if not _match_hip_gather_loop(_SEARCH_SUMS_PATTERN, sbody, snames):
        return None
    if len(set(snames.values())) != len(snames):
        return None
    if _resolve_const(sadj, snames["api"]) is not wp:
        return None
    if len(sadj.args) != 2:
        return None
    if sadj.args[0].label != snames["grad"] or sadj.args[1].label != snames["solution"]:
        return None
    return vector_size


def _match_epilogue(if_stmt: ast.stmt, names: dict[str, str], adj) -> tuple[bool, int] | None:
    from warp._src.codegen import _match_hip_gather_loop  # noqa: PLC0415

    if not isinstance(if_stmt, ast.If) or not isinstance(if_stmt.test, ast.Constant) or type(if_stmt.test.value) is not bool:
        return None
    with_newton = if_stmt.test.value
    if with_newton:
        if not _match_hip_gather_loop(_NEWTON_BRANCH_PATTERN, if_stmt.body, names):
            return None
        vector_size = _verify_newton_callee(adj)
        if vector_size is None:
            return None
        return True, vector_size
    if adj.called_user_functions:
        return None
    if not _match_hip_gather_loop(_STORE_BRANCH_PATTERN, if_stmt.orelse, names):
        return None
    return False, 0


def match_blocked_cholesky(adj) -> BlockedCholeskyMatch | None:
    """Match 96x96 (16x16 tiled) blocked Cholesky helper functions on wave32 gfx1201."""
    from warp._src.codegen import _match_hip_gather_loop  # noqa: PLC0415

    options = adj.builder_options
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        adj.builder is None
        or adj.builder._is_kernel(adj)
        or arch != "gfx1201"
        or options.get("block_dim") != 32
        or options.get("mode", "release") != "release"
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.uses_grad_call
        or adj.deterministic.enabled
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or adj.tree is None
        or not adj.tree.body
        or adj.return_var is None
        or len(adj.return_var) != 1
        or not _is_vec2f(adj.return_var[0].type)
    ):
        return None

    body = _strip_docstring(adj.tree.body[0].body)

    if len(adj.args) == 5:
        if len(body) != 6 or not (
            _is_2d_float32_array(adj.args[0].type)
            and _is_2d_float32_array(adj.args[1].type)
            and adj.args[2].type == int32
            and _is_2d_float32_array(adj.args[3].type)
            and _is_2d_float32_array(adj.args[4].type)
        ):
            return None
        names: dict[str, str] = {}
        if not _match_hip_gather_loop(_AUGMENTED_PATTERN, [*body[:4], body[5]], names):
            return None
        epilogue = _match_epilogue(body[4], names, adj)
        if epilogue is None or len(set(names.values())) != len(names):
            return None
        with_newton, vector_size = epilogue
        if (
            adj.args[0].label != names["A"]
            or adj.args[1].label != names["b"]
            or adj.args[2].label != names["matrix_size"]
            or adj.args[3].label != names["U_out"]
            or adj.args[4].label != names["result_out"]
        ):
            return None
        if _resolve_const(adj, names["api"]) is not wp or _resolve_const(adj, names["float"]) is not float:
            return None
        if _resolve_const(adj, "range") is not builtins.range:
            return None
        if (
            _resolve_const(adj, names["block_size"]) != 16
            or _resolve_const(adj, names["border_size"]) != 15
            or _resolve_const(adj, names["matrix_size_static"]) != 96
        ):
            return None
        return BlockedCholeskyMatch(kind="augmented", with_newton=with_newton, vector_size=vector_size)

    if len(adj.args) == 4:
        if len(body) != 6 or not (
            _is_2d_float32_array(adj.args[0].type)
            and _is_2d_float32_array(adj.args[1].type)
            and adj.args[2].type == int32
            and _is_2d_float32_array(adj.args[3].type)
        ):
            return None
        names = {}
        if not _match_hip_gather_loop(_SOLVE_PATTERN, [*body[:4], body[5]], names):
            return None
        epilogue = _match_epilogue(body[4], names, adj)
        if epilogue is None or len(set(names.values())) != len(names):
            return None
        with_newton, vector_size = epilogue
        if (
            adj.args[0].label != names["U"]
            or adj.args[1].label != names["b"]
            or adj.args[2].label != names["matrix_size"]
            or adj.args[3].label != names["result_out"]
        ):
            return None
        if _resolve_const(adj, names["api"]) is not wp:
            return None
        if _resolve_const(adj, "range") is not builtins.range:
            return None
        if _resolve_const(adj, names["block_size"]) != 16 or _resolve_const(adj, names["matrix_size_static"]) != 96:
            return None
        return BlockedCholeskyMatch(kind="solve", with_newton=with_newton, vector_size=vector_size)

    return None


def emit_fast_path(match: BlockedCholeskyMatch, adj) -> str:
    """Emit the C++ gfx1201 LDS-resident fast-path prefix for a matched function."""
    with_newton = "true" if match.with_newton else "false"
    args_str = ", ".join(a.emit() for a in adj.args)
    if match.kind == "augmented":
        fn = f"wp::hip_blocked_cholesky_augmented_factorize_solve_96<{with_newton}, {match.vector_size}>"
    else:
        fn = f"wp::hip_blocked_cholesky_solve_96<{with_newton}, {match.vector_size}>"
    return (
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)\n"
        "    {\n"
        "        wp::vec_t<2, wp::float32> _wp_hip_cholesky_ret;\n"
        f"        if ({fn}({args_str}, &_wp_hip_cholesky_ret))\n"
        "            return _wp_hip_cholesky_ret;\n"
        "    }\n"
        "#endif\n"
    )
