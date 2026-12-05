# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test native tile Cholesky factors and adjoints on CUDA and CPU.

Disable MathDx solvers to exercise the native implementations, including
cooperative CPU blocks, in-place calls, tile views, and shared diagonals.
"""

import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import warp as wp
from warp._src.build import build_cuda
from warp.tests.unittest_utils import *

if TYPE_CHECKING:
    from warp._src.context import DeviceLike

# Disable mathdx solver ops (Cholesky and triangular solves) for all kernels
# defined in this module. Triangular-solve coverage with the solver disabled
# lives in test_tile_solve_no_mathdx.py; this file focuses on the Cholesky
# factorization paths.
wp.set_module_options({"enable_mathdx_solver": False})

TILE_DIM = 32
N = 8


# -----------------------------------------------------------------------------
# Lower Cholesky factorization
# -----------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def tile_cholesky_lower_kernel(gA: wp.array2d[wp.float64], gL: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    L = wp.tile_cholesky(A)
    wp.tile_store(gL, L)


@wp.kernel(enable_backward=False)
def tile_cholesky_lower_inplace_kernel(gA: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    wp.tile_cholesky_inplace(A)
    wp.tile_store(gA, A)


# -----------------------------------------------------------------------------
# Upper Cholesky factorization
# -----------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def tile_cholesky_upper_kernel(gA: wp.array2d[wp.float64], gU: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    U = wp.tile_cholesky(A, fill_mode="upper")
    wp.tile_store(gU, U)


@wp.kernel(enable_backward=False)
def tile_cholesky_upper_inplace_kernel(gA: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    wp.tile_cholesky_inplace(A, fill_mode="upper")
    wp.tile_store(gA, A)


@wp.kernel(enable_backward=False)
def tile_cholesky_lower_inplace_keep_opposite_kernel(gA: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    wp.tile_cholesky_inplace(A, zero_opposite=False)
    wp.tile_store(gA, A)


@wp.kernel(enable_backward=False)
def tile_cholesky_upper_inplace_keep_opposite_kernel(gA: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    wp.tile_cholesky_inplace(A, fill_mode="upper", zero_opposite=False)
    wp.tile_store(gA, A)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _spd(n, seed=0):
    """Return an SPD matrix and its lower Cholesky factor."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A = A @ A.T + n * np.eye(n)
    L = np.linalg.cholesky(A)
    return A, L


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_cholesky_lower(test, device):
    A_np, L_ref = _spd(N, seed=1)

    A = wp.array(A_np, dtype=wp.float64, device=device)
    L = wp.zeros((N, N), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_cholesky_lower_kernel, dim=[1], inputs=[A, L], block_dim=TILE_DIM, device=device)
    assert_np_equal(L.numpy(), L_ref, tol=1e-10)


def test_cholesky_lower_inplace(test, device):
    A_np, L_ref = _spd(N, seed=2)

    A = wp.array(A_np.copy(), dtype=wp.float64, device=device)
    wp.launch_tiled(tile_cholesky_lower_inplace_kernel, dim=[1], inputs=[A], block_dim=TILE_DIM, device=device)
    # The lower-triangular factor lives in the lower triangle (upper zeroed).
    A_out = A.numpy()
    assert_np_equal(np.tril(A_out), L_ref, tol=1e-10)
    assert_np_equal(np.triu(A_out, k=1), np.zeros((N, N)), tol=0.0)


def test_cholesky_upper(test, device):
    A_np, L_ref = _spd(N, seed=3)
    U_ref = L_ref.T  # A = U^T U with U = L^T

    A = wp.array(A_np, dtype=wp.float64, device=device)
    U = wp.zeros((N, N), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_cholesky_upper_kernel, dim=[1], inputs=[A, U], block_dim=TILE_DIM, device=device)
    assert_np_equal(U.numpy(), U_ref, tol=1e-10)


def test_cholesky_upper_inplace(test, device):
    A_np, L_ref = _spd(N, seed=4)
    U_ref = L_ref.T

    A = wp.array(A_np.copy(), dtype=wp.float64, device=device)
    wp.launch_tiled(tile_cholesky_upper_inplace_kernel, dim=[1], inputs=[A], block_dim=TILE_DIM, device=device)
    A_out = A.numpy()
    assert_np_equal(np.triu(A_out), U_ref, tol=1e-10)


def test_cholesky_lower_inplace_keep_opposite(test, device):
    A_np, L_ref = _spd(N, seed=5)

    A = wp.array(A_np.copy(), dtype=wp.float64, device=device)
    wp.launch_tiled(
        tile_cholesky_lower_inplace_keep_opposite_kernel, dim=[1], inputs=[A], block_dim=TILE_DIM, device=device
    )
    A_out = A.numpy()
    assert_np_equal(np.tril(A_out), L_ref, tol=1e-10)
    np.testing.assert_array_equal(np.triu(A_out, k=1), np.triu(A_np, k=1))


def test_cholesky_upper_inplace_keep_opposite(test, device):
    A_np, L_ref = _spd(N, seed=6)

    A = wp.array(A_np.copy(), dtype=wp.float64, device=device)
    wp.launch_tiled(
        tile_cholesky_upper_inplace_keep_opposite_kernel, dim=[1], inputs=[A], block_dim=TILE_DIM, device=device
    )
    A_out = A.numpy()
    assert_np_equal(np.triu(A_out), L_ref.T, tol=1e-10)
    np.testing.assert_array_equal(np.tril(A_out, k=-1), np.tril(A_np, k=-1))


# -----------------------------------------------------------------------------
# Cholesky adjoint -- exercises cooperative_scalar_cholesky_adj via the
# `enable_mathdx_solver=False` module setting. Kernels here are the same
# shape as the lower/upper backward kernels in test_tile_cholesky.py.
# -----------------------------------------------------------------------------


@wp.kernel
def tile_cholesky_lower_backward_kernel(gA: wp.array2d[wp.float64], gL: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N), storage="shared")
    L = wp.tile_cholesky(A)
    wp.tile_store(gL, L)


@wp.kernel
def tile_cholesky_upper_backward_kernel(gA: wp.array2d[wp.float64], gU: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N), storage="shared")
    U = wp.tile_cholesky(A, fill_mode="upper")
    wp.tile_store(gU, U)


def _cholesky_adjoint_numpy_lower(L, adj_L):
    P = L.T @ adj_L
    P = np.tril(P)
    P[np.diag_indices_from(P)] *= 0.5
    S = P + P.T
    X = np.linalg.solve(L.T, S)
    B = np.linalg.solve(L.T, X.T)
    grad_A = np.tril(B)
    grad_A[np.diag_indices_from(grad_A)] *= 0.5
    return grad_A


def _cholesky_adjoint_numpy_upper(U, adj_U):
    P = adj_U @ U.T
    P = np.triu(P)
    P[np.diag_indices_from(P)] *= 0.5
    S = P + P.T
    X = np.linalg.solve(U, S)
    B = np.linalg.solve(U, X.T)
    grad_A = np.triu(B)
    grad_A[np.diag_indices_from(grad_A)] *= 0.5
    return grad_A


def test_cholesky_lower_backward(test, device):
    A_np, L_ref = _spd(N, seed=20)
    rng = np.random.default_rng(21)
    adj_L = rng.standard_normal((N, N))

    A = wp.array(A_np, dtype=wp.float64, requires_grad=True, device=device)
    L = wp.zeros((N, N), dtype=wp.float64, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_cholesky_lower_backward_kernel, dim=[1], inputs=[A, L], block_dim=TILE_DIM, device=device)
    tape.backward(grads={L: wp.array(adj_L, dtype=wp.float64, device=device)})

    grad_A = A.grad.numpy()
    grad_A_ref = _cholesky_adjoint_numpy_lower(L_ref, adj_L)
    assert_np_equal(L.numpy(), L_ref, tol=1e-10)
    assert_np_equal(np.tril(grad_A), grad_A_ref, tol=1e-8)
    assert_np_equal(np.triu(grad_A, k=1), np.zeros((N, N)), tol=0.0)


def test_cholesky_upper_backward(test, device):
    A_np, L_ref = _spd(N, seed=22)
    U_ref = L_ref.T
    rng = np.random.default_rng(23)
    adj_U = rng.standard_normal((N, N))

    A = wp.array(A_np, dtype=wp.float64, requires_grad=True, device=device)
    U = wp.zeros((N, N), dtype=wp.float64, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(tile_cholesky_upper_backward_kernel, dim=[1], inputs=[A, U], block_dim=TILE_DIM, device=device)
    tape.backward(grads={U: wp.array(adj_U, dtype=wp.float64, device=device)})

    grad_A = A.grad.numpy()
    grad_A_ref = _cholesky_adjoint_numpy_upper(U_ref, adj_U)
    assert_np_equal(U.numpy(), U_ref, tol=1e-10)
    assert_np_equal(np.triu(grad_A), grad_A_ref, tol=1e-8)
    assert_np_equal(np.tril(grad_A, k=-1), np.zeros((N, N)), tol=0.0)


# -----------------------------------------------------------------------------
# Larger-N adjoint smoke -- exercises the cooperative_scalar_cholesky_adj
# shared-mem scratch budget at a non-trivial tile size. Two __shared__ T W[n*n]
# buffers in float64 total 16 KiB at n=32 and 64 KiB at n=64 (before counting
# the shared input/output tiles). Catch budget failures in CI rather than at
# runtime.
# -----------------------------------------------------------------------------

N32 = 32


@wp.kernel
def tile_cholesky_lower_backward_n32_kernel(gA: wp.array2d[wp.float64], gL: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N32, N32), storage="shared")
    L = wp.tile_cholesky(A)
    wp.tile_store(gL, L)


def test_cholesky_lower_backward_n32(test, device):
    A_np, L_ref = _spd(N32, seed=40)
    rng = np.random.default_rng(41)
    adj_L = rng.standard_normal((N32, N32))

    A = wp.array(A_np, dtype=wp.float64, requires_grad=True, device=device)
    L = wp.zeros((N32, N32), dtype=wp.float64, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_cholesky_lower_backward_n32_kernel, dim=[1], inputs=[A, L], block_dim=TILE_DIM, device=device
        )
    tape.backward(grads={L: wp.array(adj_L, dtype=wp.float64, device=device)})

    grad_A = A.grad.numpy()
    grad_A_ref = _cholesky_adjoint_numpy_lower(L_ref, adj_L)
    assert_np_equal(L.numpy(), L_ref, tol=1e-10)
    assert_np_equal(np.tril(grad_A), grad_A_ref, tol=1e-7)
    assert_np_equal(np.triu(grad_A, k=1), np.zeros((N32, N32)), tol=0.0)


# This kernel lives in its own module so that the block_dim == 1 launch
# specializes only it instead of recompiling every kernel in this module,
# including the unrelated N=32 Cholesky adjoint. The module-scope
# enable_mathdx_solver option does not carry over to a unique module, so it is
# repeated here. The launch is always a single block, so the grid-stride
# wrapper is not needed either.
@wp.kernel(enable_backward=False, grid_stride=False, module="unique", module_options={"enable_mathdx_solver": False})
def tile_cholesky_lower_isolated_kernel(gA: wp.array2d[wp.float64], gL: wp.array2d[wp.float64]):
    A = wp.tile_load(gA, shape=(N, N))
    L = wp.tile_cholesky(A)
    wp.tile_store(gL, L)


def test_cholesky_lower_block_dim_1(test, device):
    """Check the lower Cholesky factorization with a single-thread block.

    At ``block_dim == 1`` the thread-strided loops collapse to sequential, but
    the codegen path must still compile and run correctly on every device.
    """
    A_np, L_ref = _spd(N, seed=42)

    A = wp.array(A_np, dtype=wp.float64, device=device)
    L = wp.zeros((N, N), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_cholesky_lower_isolated_kernel, dim=[1], inputs=[A, L], block_dim=1, device=device)
    assert_np_equal(L.numpy(), L_ref, tol=1e-10)


# -----------------------------------------------------------------------------
# Suite registration
# -----------------------------------------------------------------------------


class TestTileCholeskyNoMathDx(unittest.TestCase):
    pass


_devices = get_test_devices()

cholesky_tests = [
    ("test_cholesky_lower", test_cholesky_lower),
    ("test_cholesky_lower_inplace", test_cholesky_lower_inplace),
    ("test_cholesky_upper", test_cholesky_upper),
    ("test_cholesky_upper_inplace", test_cholesky_upper_inplace),
    ("test_cholesky_lower_inplace_keep_opposite", test_cholesky_lower_inplace_keep_opposite),
    ("test_cholesky_upper_inplace_keep_opposite", test_cholesky_upper_inplace_keep_opposite),
    ("test_cholesky_lower_backward", test_cholesky_lower_backward),
    ("test_cholesky_upper_backward", test_cholesky_upper_backward),
    ("test_cholesky_lower_backward_n32", test_cholesky_lower_backward_n32),
    ("test_cholesky_lower_block_dim_1", test_cholesky_lower_block_dim_1),
]

for name, func in cholesky_tests:
    add_function_test(TestTileCholeskyNoMathDx, name, func, devices=_devices, check_output=False)

for name, func in cholesky_tests:
    if name.endswith("block_dim_1"):
        continue
    add_function_test(
        TestTileCholeskyNoMathDx,
        f"{name}_cpu_blocks",
        func,
        devices=get_cpu_test_devices(),
        check_output=False,
        enable_cpu_blocks=True,
    )


def make_cholesky_storage_kernel(n, dtype, upper, inplace, view, backward=False):
    padded_n = n + 2 if inplace else n
    offset = 1 if inplace else 0

    @wp.kernel(module="unique", enable_backward=backward)
    def factor_kernel(matrices: wp.array3d[dtype], factors: wp.array3d[dtype], observed: wp.array3d[dtype]):
        batch = wp.tid()
        if wp.static(view):
            full = wp.tile_load(matrices[batch], shape=(padded_n, padded_n), storage="shared")
            matrix = wp.tile_transpose(wp.tile_view(full, offset=(offset, offset), shape=(n, n)))
        else:
            matrix = wp.tile_load(matrices[batch], shape=(n, n), storage="shared")
        if wp.static(inplace):
            if wp.static(upper):
                wp.tile_cholesky_inplace(matrix, fill_mode="upper")
            else:
                wp.tile_cholesky_inplace(matrix)
            wp.tile_store(factors[batch], matrix)
        else:
            if wp.static(upper):
                factor = wp.tile_cholesky(matrix, fill_mode="upper")
            else:
                factor = wp.tile_cholesky(matrix)
            wp.tile_store(factors[batch], factor)
        wp.tile_store(observed[batch], matrix)

    wp.set_module_options({"enable_backward": backward, "enable_mathdx_solver": False}, module=factor_kernel.module)
    return factor_kernel


def cholesky_storage_inputs(n, dtype, upper, view, inplace=False):
    rng = np.random.default_rng(45 + n)
    normal = rng.standard_normal((2, n, n))
    matrices = (normal @ normal.transpose(0, 2, 1) / n + np.eye(n)).astype(dtype)
    expected = np.linalg.cholesky(matrices.astype(np.float64))
    if upper:
        expected = expected.transpose(0, 2, 1)
    unused = np.tril_indices(n, -1) if upper else np.triu_indices(n, 1)
    matrices[:, unused[0], unused[1]] = np.nan
    if view and inplace:
        padded = np.full((2, n + 2, n + 2), np.nan, dtype=dtype)
        padded[:, 1:-1, 1:-1] = matrices.transpose(0, 2, 1)
    elif view:
        padded = matrices.transpose(0, 2, 1).copy()
    else:
        padded = matrices.copy()
    return padded, matrices, expected


def check_cholesky_storage_cases(test, device, cases):
    """Check Cholesky factors, in-place semantics, and input immutability for ``(dtype, n, block_dim, view, upper, inplace)`` cases."""
    tolerances = {wp.float32: (np.float32, 2e-6), wp.float64: (np.float64, 1e-12)}
    for dtype, n, block_dim, view, upper, inplace in cases:
        np_dtype, tol = tolerances[dtype]
        with test.subTest(dtype=dtype, n=n, block_dim=block_dim, upper=upper, inplace=inplace, view=view):
            padded, matrices, expected = cholesky_storage_inputs(n, np_dtype, upper, view, inplace)
            a = wp.array(padded, dtype=dtype, device=device)
            factors = wp.empty((2, n, n), dtype=dtype, device=device)
            observed = wp.empty_like(factors)
            factor_kernel = make_cholesky_storage_kernel(n, dtype, upper, inplace, view)
            wp.launch_tiled(factor_kernel, dim=2, inputs=[a, factors, observed], block_dim=block_dim, device=device)
            np.testing.assert_allclose(factors.numpy(), expected, rtol=tol, atol=tol)
            if inplace:
                np.testing.assert_allclose(observed.numpy(), expected, rtol=tol, atol=tol)
            else:
                np.testing.assert_array_equal(observed.numpy(), matrices)
            np.testing.assert_array_equal(a.numpy(), padded)


def test_cholesky_storage_and_blocks_cuda(test, device: "DeviceLike"):
    """Check FP64 CUDA Cholesky across triangles, in-place calls, views, and diagonal-sharing block-size boundaries."""
    cases = [
        (wp.float64, n, block_dim, view, upper, inplace)
        for n, block_dim, view in (
            (5, 128, True),  # padded transposed view, shared diagonal
            (32, 32, False),  # block_dim == warp size, no sharing
            (32, 128, False),  # multi-warp block, shared diagonal
            (64, 64, False),  # block_dim == n, no sharing
        )
        for upper in (False, True)
        for inplace in (False, True)
    ]
    if device.max_shared_memory_per_block <= 65536:
        # The out-of-place FP64 case needs two matrix tiles and static allocator storage.
        cases = [
            (dtype, 63, 63, view, upper, inplace)
            if n == 64 and not inplace
            else (dtype, n, block, view, upper, inplace)
            for dtype, n, block, view, upper, inplace in cases
        ]
    # FP32 does not take the shared-diagonal path; keep a minimal regression check.
    cases += [(wp.float32, 32, 128, False, False, False), (wp.float32, 32, 128, False, True, True)]
    # The single-wave FP32 factorization must handle both transposed tile views and aliased output.
    for n in (16, 27):
        cases += [(wp.float32, n, 32, True, upper, inplace) for upper in (False, True) for inplace in (False, True)]
    check_cholesky_storage_cases(test, device, cases)


def test_cholesky_storage_and_blocks_cpu(test, device: "DeviceLike"):
    """Check CPU Cholesky aliasing and padded views for both triangles."""
    check_cholesky_storage_cases(
        test,
        device,
        [
            (wp.float64, 5, 128, True, False, True),
            (wp.float64, 5, 128, True, True, True),
            (wp.float64, 17, 64, False, True, False),
        ],
    )


def test_cholesky_storage_gradients(test, device):
    """Check large-block Cholesky gradients through both triangles and transposed tile views."""
    rng = np.random.default_rng(46)
    for dtype, np_dtype, tol in ((wp.float32, np.float32, 2e-5), (wp.float64, np.float64, 2e-8)):
        for n, view in ((5, True), (17, False)):
            for upper in (False, True):
                with test.subTest(dtype=dtype, n=n, upper=upper, view=view):
                    padded, matrices, _ = cholesky_storage_inputs(n, np_dtype, upper, view)
                    a = wp.array(padded, dtype=dtype, device=device, requires_grad=True)
                    factors = wp.empty((2, n, n), dtype=dtype, device=device, requires_grad=True)
                    observed = wp.empty((2, n, n), dtype=dtype, device=device)
                    factor_kernel = make_cholesky_storage_kernel(n, dtype, upper, False, view, backward=True)
                    with wp.Tape() as tape:
                        wp.launch_tiled(
                            factor_kernel, dim=2, inputs=[a, factors, observed], block_dim=128, device=device
                        )
                    weights = rng.standard_normal((2, n, n)).astype(np_dtype)
                    seed = wp.array(weights, dtype=dtype, device=device)
                    tape.backward(grads={factors: seed})
                    if device.is_cuda and view:
                        tape.zero()
                        seed.assign(weights)
                        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                            tape.backward(grads={factors: seed})
                        wp.capture_launch(capture.graph)

                    def objective(triangle, weight, upper=upper):
                        stored = np.triu(triangle) if upper else np.tril(triangle)
                        symmetric = stored + stored.T - np.diag(np.diag(stored))
                        factor = np.linalg.cholesky(symmetric)
                        return np.sum((factor.T if upper else factor) * weight)

                    expected = np.zeros((2, n, n), dtype=np.float64)
                    rows, cols = np.triu_indices(n) if upper else np.tril_indices(n)
                    step = 1e-5
                    for batch in range(2):
                        for i, j in zip(rows, cols, strict=True):
                            plus = matrices[batch].astype(np.float64)
                            minus = plus.copy()
                            plus[i, j] += step
                            minus[i, j] -= step
                            expected[batch, i, j] = (
                                objective(plus, weights[batch]) - objective(minus, weights[batch])
                            ) / (2 * step)
                    if view:
                        expected = expected.transpose(0, 2, 1)
                    np.testing.assert_allclose(a.grad.numpy(), expected, rtol=tol, atol=tol)


add_function_test(
    TestTileCholeskyNoMathDx,
    "test_cholesky_storage_and_blocks",
    test_cholesky_storage_and_blocks_cuda,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestTileCholeskyNoMathDx,
    "test_cholesky_storage_and_blocks",
    test_cholesky_storage_and_blocks_cpu,
    devices=get_cpu_test_devices(),
)
add_function_test(
    TestTileCholeskyNoMathDx,
    "test_cholesky_storage_and_blocks_cpu_blocks",
    test_cholesky_storage_and_blocks_cpu,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileCholeskyNoMathDx,
    "test_cholesky_storage_gradients",
    test_cholesky_storage_gradients,
    devices=get_test_devices(),
)
add_function_test(
    TestTileCholeskyNoMathDx,
    "test_cholesky_storage_gradients_cpu_blocks",
    test_cholesky_storage_gradients,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)


def test_factor_solve_shared_vector(test, device):
    n = 27

    def make_kernel(upper, zero, observe):
        @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
        def kernel(
            inputs: wp.array3d[float],
            rhs: wp.array2d[float],
            factors: wp.array3d[float],
            solutions: wp.array2d[float],
        ):
            batch = wp.tid()
            a = wp.tile_load(inputs[batch], shape=(n, n), storage="shared")
            if wp.static(upper):
                wp.tile_cholesky_inplace(a, fill_mode="upper", zero_opposite=zero)
            else:
                wp.tile_cholesky_inplace(a, fill_mode="lower", zero_opposite=zero)
            if wp.static(observe):
                wp.tile_store(factors[batch], a)
            y = wp.tile_load(rhs[batch], shape=n, storage="shared")
            if wp.static(upper):
                x = wp.tile_cholesky_solve(a, y, fill_mode="upper")
            else:
                x = wp.tile_cholesky_solve(a, y, fill_mode="lower")
            if wp.static(not observe):
                wp.tile_store(factors[batch], a)
            wp.tile_store(solutions[batch], x)

        return kernel

    rng = np.random.default_rng(471)
    mat = rng.normal(size=(n, n)).astype(np.float32)
    spd = mat @ mat.T + np.eye(n, dtype=np.float32)
    rhs = rng.normal(size=(4, n)).astype(np.float32)
    rhs[3, 0] = np.nan
    b = wp.array(rhs, device=device)
    for upper, zero in ((False, False), (True, False), (False, True), (True, True)):
        matrices = np.repeat(spd[None], 4, axis=0)
        ignored = np.tril_indices(n, -1) if upper else np.triu_indices(n, 1)
        matrices[:, ignored[0], ignored[1]] = -123.5
        matrices[1] = np.eye(n, dtype=np.float32)
        matrices[1, -1, -1] = -0.0
        matrices[2, -1, -1] = np.nan
        a = wp.array(matrices, device=device)
        results = []
        for observe in (False, True):
            f = wp.empty_like(a)
            x = wp.empty_like(b)
            wp.launch_tiled(make_kernel(upper, zero, observe), dim=4, inputs=[a, b, f, x], block_dim=32, device=device)
            results.append((f.numpy(), x.numpy()))
        for candidate, reference in zip(results[0], results[1], strict=True):
            np.testing.assert_array_equal(candidate.view(np.uint32), reference.view(np.uint32))
        factor, solution = results[0]
        np.testing.assert_array_equal(factor[0, ignored[0], ignored[1]], 0.0 if zero else -123.5)
        np.testing.assert_allclose(solution[0], np.linalg.solve(spd.astype(np.float64), rhs[0]), rtol=2e-5, atol=2e-6)


    @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
    def solve_after_write(matrix: wp.array2d[float], rhs: wp.array[float], out: wp.array[float], change: int):
        a = wp.tile_load(matrix, shape=(n, n), storage="shared")
        wp.tile_cholesky_inplace(a, fill_mode="upper")
        if change:
            a[0, 0] = 4.0
        y = wp.tile_load(rhs, shape=n, storage="shared")
        wp.tile_store(out, wp.tile_cholesky_solve(a, y, fill_mode="upper"))

    # The branch can replace a diagonal after factorization but before both divisions.
    # Factoring after the write would instead take its square root and return the wrong first component.
    diagonal = wp.array(4 * np.eye(n, dtype=np.float32), device=device)
    ones = wp.ones(n, dtype=float, device=device)
    x = wp.empty_like(ones)
    for change in (0, 1):
        wp.launch_tiled(solve_after_write, dim=1, inputs=[diagonal, ones, x, change], block_dim=32, device=device)
        expected = np.full(n, 0.25, dtype=np.float32)
        if change:
            expected[0] = 0.0625
        np.testing.assert_array_equal(x.numpy(), expected)


add_function_test(
    TestTileCholeskyNoMathDx, "test_factor_solve_shared_vector", test_factor_solve_shared_vector, devices=get_test_devices()
)


def test_indexed_factor_shared_storage(test, device):
    n = 27
    size = n * n

    def make_kernel(observe_indices, observe_flat, observe_factor=0):
        @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
        def solve(
            mapping: wp.array[int], values: wp.array2d[float], rhs: wp.array2d[float],
            out: wp.array2d[float], observed: wp.array2d[int], raw: wp.array2d[float],
            index_offset: int, value_offset: int,
        ):
            batch = wp.tid()
            indices = wp.tile_load(mapping, shape=(size,), offset=(batch * size + index_offset,), storage="shared")
            flat = wp.tile_load_indexed(values[batch], indices=indices, shape=(size,), offset=(value_offset,), storage="shared")
            if wp.static(observe_flat):
                wp.tile_store(raw[batch], flat)
            matrix = wp.tile_reshape(flat, (n, n))
            wp.tile_cholesky_inplace(matrix, fill_mode="upper")
            y = wp.tile_load(rhs[batch], shape=n, storage="shared")
            x = wp.tile_cholesky_solve(matrix, y, fill_mode="upper")
            wp.tile_store(out[batch], x)
            if wp.static(observe_factor == 1):
                wp.tile_store(raw[batch], flat)
            elif wp.static(observe_factor == 2):
                raw[batch, 0] = matrix[0, 0]
            if wp.static(observe_indices):
                wp.tile_store(observed[batch], indices)

        return solve

    rng = np.random.default_rng(319)
    batch_count = 3
    maps = np.empty((batch_count, size), dtype=np.int32)
    values = np.zeros((batch_count, size * 2), dtype=np.float32)
    rhs = rng.normal(size=(batch_count, n)).astype(np.float32)
    ref = []
    for batch in range(batch_count):
        f = rng.normal(size=(n, n)).astype(np.float32)
        a = f @ f.T + np.eye(n, dtype=np.float32)
        order = rng.permutation(size)
        values[batch, 2 * order] = a.ravel()
        maps[batch] = order
        discarded = np.tril_indices(n, -1)
        maps[batch].reshape(n, n)[discarded] = -1 if batch == 0 else size + batch
        ref.append(np.linalg.solve(a.astype(np.float64), rhs[batch]))
    # Exercise non-unit byte strides in both the original index load and the gather.
    padded = np.zeros(size * batch_count * 2, dtype=np.int32)
    padded[::-2] = maps.ravel()
    index_base = wp.array(padded, device=device)
    mapping = wp.array(ptr=index_base.ptr + (padded.size - 1) * padded.itemsize, shape=(maps.size,),
                       strides=(-2 * padded.itemsize,), dtype=int, device=device, copy=False)
    value_base = wp.array(values[:, ::-1].copy(), device=device)
    value_view = wp.array(ptr=value_base.ptr + (values.shape[1] - 1) * values.itemsize, shape=(batch_count, size),
                          strides=(values.strides[0], -2 * values.itemsize), dtype=float, device=device, copy=False)
    y = wp.array(rhs, device=device)
    results = []
    sizes = []
    extreme_results = {}
    for observe_indices, observe_flat in ((False, False), (False, True), (True, True)):
        kernel = make_kernel(observe_indices, observe_flat)
        x = wp.empty_like(y)
        seen = wp.zeros((batch_count, size), dtype=int, device=device)
        raw = wp.empty((batch_count, size), dtype=float, device=device)
        kwargs = dict(dim=batch_count, inputs=[mapping, value_view, y, x, seen, raw, 0, 0], block_dim=32, device=device)
        wp.launch_tiled(kernel, **kwargs)
        eager = x.numpy().copy()
        np.testing.assert_allclose(eager, ref, atol=2e-6, rtol=2e-5)
        if device.is_cuda:
            cmd = wp.launch_tiled(kernel, record_cmd=True, **kwargs)
            sizes.append(cmd.hooks.forward_smem_bytes)
            x.zero_()
            with wp.ScopedCapture(device=device) as cap:
                cmd.launch()
            wp.capture_launch(cap.graph)
            np.testing.assert_array_equal(x.numpy(), eager)
            if device.is_hip and not observe_flat:
                saved_mapping = wp.array(maps.ravel(), device=device)
                saved_values = wp.array(values[:, ::2].copy(), device=device)
                x.fill_(float("nan"))
                with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as apic:
                    wp.launch_tiled(kernel, dim=batch_count, inputs=[saved_mapping, saved_values, y, x, seen, raw, 0, 0],
                                    block_dim=32, device=device)
                with tempfile.TemporaryDirectory() as directory:
                    path = directory + "/indexed-solve"
                    wp.capture_save(apic.graph, path, outputs={"solution": x}, source_fallback=True)
                    if cmd.hooks.forward_smem_bytes == 224:
                        # Replay on another HIP architecture may recompile the retained source.
                        (source,) = Path(path + "_modules").glob("*.cu")
                        build_cuda(str(source), "gfx942", str(Path(directory) / "retarget.hsaco"),
                                   pch_dir=None, use_precompiled_headers=False)
                    loaded = wp.capture_load(path, device=device)
                    poisoned = wp.full_like(x, value=float("nan"))
                    loaded.set_param("solution", poisoned)
                    wp.capture_launch(loaded)
                    restored = wp.empty_like(x)
                    loaded.get_param("solution", restored)
                    np.testing.assert_array_equal(restored.numpy(), eager)
        if observe_indices:
            np.testing.assert_array_equal(seen.numpy(), maps)
        results.append(eager)
        # Bounds checks must not wrap INT_MAX + lane or INT_MIN + an INT_MIN index.
        extreme = wp.full(size, value=-2**31, dtype=int, device=device)
        for index_offset, value_offset, expected in ((2**31 - 1, 0, values[0, 0]), (0, -2**31, 0)):
            wp.launch_tiled(
                kernel, dim=1, inputs=[extreme, value_view, y, x, seen, raw, index_offset, value_offset],
                block_dim=32, device=device,
            )
            if observe_flat:
                np.testing.assert_array_equal(raw.numpy()[0], expected)
            exceptional = x.numpy()[0].view(np.uint32)
            if not observe_flat:
                extreme_results[index_offset] = exceptional.copy()
            else:
                np.testing.assert_array_equal(exceptional, extreme_results[index_offset])
    for result in results[1:]:
        np.testing.assert_array_equal(results[0].view(np.uint32), result.view(np.uint32))
    # Repeated pivot broadcasts must preserve exceptional RHS and factor words.
    if device.is_hip and device.arch_str == "gfx1201" and not wp.config.verify_fp:
        source = values[:, ::2].copy()
        special = rhs.copy()
        special.view(np.uint32)[:, 0] = [0x7fc12345, 0xffa54321, 0x80000000]
        source.view(np.uint32)[1, maps[1, n + 1]] = 0x7fa12345
        source.view(np.uint32)[2, maps[2, 2*n + 2]] = 0x7f800000
        args = [mapping, wp.array(source, device=device), wp.array(special, device=device), x, seen, raw, 0, 0]
        outputs = []
        for observe_flat in (False, True):
            wp.launch_tiled(make_kernel(False, observe_flat), dim=batch_count, inputs=args,
                            block_dim=32, device=device)
            outputs.append(x.numpy().view(np.uint32))
        np.testing.assert_array_equal(*outputs)

    # Indexed gathers truncate byte displacements to whole elements for unaligned source strides.
    odd_values = np.zeros_like(values)
    odd_values[:, np.arange(size) * 6 // values.itemsize] = values[:, ::2]
    odd_base = wp.array(odd_values, device=device)
    odd_view = wp.array(ptr=odd_base.ptr, shape=(batch_count, size), strides=(values.strides[0], 6),
                        dtype=float, device=device, copy=False)
    for observes in ((False, False), (True, True)):
        wp.launch_tiled(make_kernel(*observes), dim=batch_count, block_dim=32, device=device,
                        inputs=[mapping, odd_view, y, x, seen, raw, 0, 0])
        np.testing.assert_array_equal(x.numpy().view(np.uint32), results[0].view(np.uint32))

    # The flat owning tile and its matrix reshape both expose the updated factor.
    for observer in (1, 2):
        cmd_args = kwargs | {"inputs": [mapping, value_view, y, x, seen, raw, 0, 0]}
        kernel = make_kernel(False, False, observer)
        wp.launch_tiled(kernel, **cmd_args)
        expected_diagonal = np.sqrt(values[np.arange(batch_count), 2 * maps[:, 0]])
        np.testing.assert_allclose(raw.numpy()[:, 0], expected_diagonal, rtol=2e-6)
        np.testing.assert_array_equal(x.numpy().view(np.uint32), results[0].view(np.uint32))
        if device.is_cuda and device.is_hip and device.arch_str in ("gfx1036", "gfx1201"):
            cmd = wp.launch_tiled(kernel, record_cmd=True, **cmd_args)
            expected_size = 3152 if wp.config.mode == "release" and not wp.config.verify_fp else 6080
            test.assertEqual(cmd.hooks.forward_smem_bytes, expected_size)
    if device.is_cuda and device.is_hip and device.arch_str in ("gfx1036", "gfx1201"):
        expected = 3152 if wp.config.mode == "release" and not wp.config.verify_fp else 6080
        test.assertEqual(sizes, [224 if expected == 3152 else 6080, expected, 6080])
        # A cooperative load may receive a different global view and offset in each lane.
        def make_lane_kernel(observe):
            @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
            def lane_solve(
                mapping: wp.array[int], values: wp.array2d[float], rhs: wp.array[float],
                solution: wp.array[float], scratch: wp.array[int],
            ):
                _, lane = wp.tid()
                indices = wp.tile_load(mapping, shape=(size,), offset=(lane * size,), storage="shared")
                flat = wp.tile_load_indexed(values[lane], indices=indices, shape=(size,), offset=(lane,), storage="shared")
                matrix = wp.tile_reshape(flat, (n, n))
                wp.tile_cholesky_inplace(matrix, fill_mode="upper")
                y = wp.tile_load(rhs, shape=n, storage="shared")
                x = wp.tile_cholesky_solve(matrix, y, fill_mode="upper")
                wp.tile_store(solution, x)
                if wp.static(observe):
                    wp.tile_store(scratch, indices)
            return lane_solve

        lane_ids = np.arange(32, dtype=np.int32)
        lane_maps = np.arange(size, dtype=np.int32)[None, :] + lane_ids[:, None]
        lane_values = np.zeros((32, size + 64), dtype=np.float32)
        diagonal = np.arange(n) * (n + 1)
        lane_values[lane_ids[:, None], diagonal + 2 * lane_ids[:, None]] = lane_ids[:, None] + 1
        sol = wp.zeros(n, dtype=float, device=device)
        inputs = [wp.array(lane_maps.ravel(), device=device), wp.array(lane_values, device=device),
                  wp.ones(n, dtype=float, device=device), sol, wp.zeros(size, dtype=int, device=device)]
        for observe in (False, True):
            wp.launch_tiled(make_lane_kernel(observe), dim=1, inputs=inputs, block_dim=32, device=device)
            np.testing.assert_allclose(sol.numpy(), 1 / ((diagonal % 32) + 1), rtol=2e-6)

        # The 64-thread executable retains the regular shared matrix and index allocations.
        alternate = kwargs | {"block_dim": 64}
        kernel = make_kernel(False, False)
        cmd = wp.launch_tiled(kernel, record_cmd=True, **alternate)
        test.assertEqual(cmd.hooks.forward_smem_bytes, 6080)
        x.fill_(float("nan"))
        cmd.launch()
        np.testing.assert_allclose(x.numpy(), ref, atol=2e-6, rtol=2e-5)


add_function_test(
    TestTileCholeskyNoMathDx, "test_indexed_factor_shared_storage", test_indexed_factor_shared_storage,
    devices=get_test_devices(),
)


def test_wave32_cholesky_and_solve_general(test, device):
    """Test wave32 fp32 Cholesky factorization and triangular/Cholesky solves across n <= 48."""
    sizes = (7, 12, 24, 28, 32, 33, 35, 36, 40, 48)

    def make_factor_and_solve_kernel(n, upper, inplace, zero_opposite, nrhs):
        @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
        def kernel(
            gA: wp.array2d[wp.float32],
            gF: wp.array2d[wp.float32],
            gY1: wp.array[wp.float32],
            gX1: wp.array[wp.float32],
            gX1_in: wp.array[wp.float32],
            gY2: wp.array2d[wp.float32],
            gX2: wp.array2d[wp.float32],
            gX2_in: wp.array2d[wp.float32],
        ):
            A = wp.tile_load(gA, shape=(n, n), storage="shared")
            if wp.static(inplace):
                if wp.static(upper):
                    wp.tile_cholesky_inplace(A, fill_mode="upper", zero_opposite=zero_opposite)
                else:
                    wp.tile_cholesky_inplace(A, fill_mode="lower", zero_opposite=zero_opposite)
                wp.tile_store(gF, A)
                F = A
            else:
                if wp.static(upper):
                    F = wp.tile_cholesky(A, fill_mode="upper")
                else:
                    F = wp.tile_cholesky(A, fill_mode="lower")
                wp.tile_store(gF, F)

            y1 = wp.tile_load(gY1, shape=n, storage="shared")
            if wp.static(upper):
                x1 = wp.tile_cholesky_solve(F, y1, fill_mode="upper")
            else:
                x1 = wp.tile_cholesky_solve(F, y1, fill_mode="lower")
            wp.tile_store(gX1, x1)

            y1_in = wp.tile_load(gY1, shape=n, storage="shared")
            if wp.static(upper):
                wp.tile_cholesky_solve_inplace(F, y1_in, fill_mode="upper")
            else:
                wp.tile_cholesky_solve_inplace(F, y1_in, fill_mode="lower")
            wp.tile_store(gX1_in, y1_in)

            y2 = wp.tile_load(gY2, shape=(n, nrhs), storage="shared")
            if wp.static(upper):
                x2 = wp.tile_cholesky_solve(F, y2, fill_mode="upper")
            else:
                x2 = wp.tile_cholesky_solve(F, y2, fill_mode="lower")
            wp.tile_store(gX2, x2)

            y2_in = wp.tile_load(gY2, shape=(n, nrhs), storage="shared")
            if wp.static(upper):
                wp.tile_cholesky_solve_inplace(F, y2_in, fill_mode="upper")
            else:
                wp.tile_cholesky_solve_inplace(F, y2_in, fill_mode="lower")
            wp.tile_store(gX2_in, y2_in)

        return kernel

    nrhs = 4
    for n in sizes:
        rng = np.random.default_rng(1000 + n)
        M = rng.standard_normal((n, n))
        A_spd = (M @ M.T / n + np.eye(n)).astype(np.float32)
        L_ref = np.linalg.cholesky(A_spd.astype(np.float64))
        U_ref = L_ref.T
        y1_np = rng.standard_normal(n).astype(np.float32)
        y2_np = rng.standard_normal((n, nrhs)).astype(np.float32)
        x1_ref = np.linalg.solve(A_spd.astype(np.float64), y1_np.astype(np.float64))
        x2_ref = np.linalg.solve(A_spd.astype(np.float64), y2_np.astype(np.float64))

        for upper in (False, True):
            for inplace, zero_opposite in ((False, True), (True, True), (True, False)):
                with test.subTest(n=n, upper=upper, inplace=inplace, zero_opposite=zero_opposite):
                    A_in = A_spd.copy()
                    unused = np.tril_indices(n, -1) if upper else np.triu_indices(n, 1)
                    A_in[unused] = -77.25

                    gA = wp.array(A_in, dtype=wp.float32, device=device)
                    gF = wp.empty((n, n), dtype=wp.float32, device=device)
                    gY1 = wp.array(y1_np, dtype=wp.float32, device=device)
                    gX1 = wp.empty(n, dtype=wp.float32, device=device)
                    gX1_in = wp.empty(n, dtype=wp.float32, device=device)
                    gY2 = wp.array(y2_np, dtype=wp.float32, device=device)
                    gX2 = wp.empty((n, nrhs), dtype=wp.float32, device=device)
                    gX2_in = wp.empty((n, nrhs), dtype=wp.float32, device=device)

                    kernel = make_factor_and_solve_kernel(n, upper, inplace, zero_opposite, nrhs)
                    wp.launch_tiled(
                        kernel,
                        dim=[1],
                        inputs=[gA, gF, gY1, gX1, gX1_in, gY2, gX2, gX2_in],
                        block_dim=32,
                        device=device,
                    )

                    F_out = gF.numpy()
                    if upper:
                        np.testing.assert_allclose(np.triu(F_out), U_ref, rtol=5e-6, atol=5e-6)
                    else:
                        np.testing.assert_allclose(np.tril(F_out), L_ref, rtol=5e-6, atol=5e-6)
                    if zero_opposite:
                        np.testing.assert_array_equal(F_out[unused], 0.0)
                    else:
                        np.testing.assert_array_equal(F_out[unused], -77.25)

                    np.testing.assert_allclose(gX1.numpy(), x1_ref, rtol=2e-5, atol=2e-5)
                    np.testing.assert_allclose(gX1_in.numpy(), x1_ref, rtol=2e-5, atol=2e-5)
                    np.testing.assert_allclose(gX2.numpy(), x2_ref, rtol=2e-5, atol=2e-5)
                    np.testing.assert_allclose(gX2_in.numpy(), x2_ref, rtol=2e-5, atol=2e-5)


add_function_test(
    TestTileCholeskyNoMathDx,
    "test_wave32_cholesky_and_solve_general",
    test_wave32_cholesky_and_solve_general,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
