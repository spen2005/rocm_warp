# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tile triangular-solve tests with mathdx solver disabled (cooperative scalar fallback path).

Setting ``enable_mathdx_solver=False`` at module scope routes
``tile_cholesky_solve``, ``tile_lower_solve``, and ``tile_upper_solve`` (and
their inplace variants) through the cooperative scalar substitution
primitives in ``tile_solve.h`` on GPU and cooperative CPU blocks,
exercising the path that runs whenever Warp is built without libmathdx or
when a user disables the option per-module.
"""

import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

# Disable mathdx solver ops (Cholesky and triangular solves) for all kernels
# defined in this module.
wp.set_module_options({"enable_mathdx_solver": False})

TILE_DIM = 32
N = 8
M_RHS = 4


# -----------------------------------------------------------------------------
# tile_lower_solve  (Lz = y)
# -----------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def tile_lower_solve_vec_kernel(gL: wp.array2d[wp.float64], gy: wp.array1d[wp.float64], gz: wp.array1d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    z = wp.tile_lower_solve(L, y)
    wp.tile_store(gz, z)


@wp.kernel(enable_backward=False)
def tile_lower_solve_mat_kernel(gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64], gz: wp.array2d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    z = wp.tile_lower_solve(L, y)
    wp.tile_store(gz, z)


@wp.kernel(enable_backward=False)
def tile_lower_solve_inplace_vec_kernel(gL: wp.array2d[wp.float64], gy: wp.array1d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    wp.tile_lower_solve_inplace(L, y)
    wp.tile_store(gy, y)


@wp.kernel(enable_backward=False)
def tile_lower_solve_inplace_mat_kernel(gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    wp.tile_lower_solve_inplace(L, y)
    wp.tile_store(gy, y)


# -----------------------------------------------------------------------------
# tile_upper_solve  (Ux = z)
# -----------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def tile_upper_solve_vec_kernel(gU: wp.array2d[wp.float64], gz: wp.array1d[wp.float64], gx: wp.array1d[wp.float64]):
    U = wp.tile_load(gU, shape=(N, N))
    z = wp.tile_load(gz, shape=N)
    x = wp.tile_upper_solve(U, z)
    wp.tile_store(gx, x)


@wp.kernel(enable_backward=False)
def tile_upper_solve_mat_kernel(gU: wp.array2d[wp.float64], gz: wp.array2d[wp.float64], gx: wp.array2d[wp.float64]):
    U = wp.tile_load(gU, shape=(N, N))
    z = wp.tile_load(gz, shape=(N, M_RHS))
    x = wp.tile_upper_solve(U, z)
    wp.tile_store(gx, x)


@wp.kernel(enable_backward=False)
def tile_upper_solve_inplace_vec_kernel(gU: wp.array2d[wp.float64], gz: wp.array1d[wp.float64]):
    U = wp.tile_load(gU, shape=(N, N))
    z = wp.tile_load(gz, shape=N)
    wp.tile_upper_solve_inplace(U, z)
    wp.tile_store(gz, z)


@wp.kernel(enable_backward=False)
def tile_upper_solve_inplace_mat_kernel(gU: wp.array2d[wp.float64], gz: wp.array2d[wp.float64]):
    U = wp.tile_load(gU, shape=(N, N))
    z = wp.tile_load(gz, shape=(N, M_RHS))
    wp.tile_upper_solve_inplace(U, z)
    wp.tile_store(gz, z)


# -----------------------------------------------------------------------------
# tile_cholesky_solve  (LL^T x = y, given L) -- exercises both forward and
# back substitution composed.
# -----------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def tile_cholesky_solve_vec_kernel(gL: wp.array2d[wp.float64], gy: wp.array1d[wp.float64], gx: wp.array1d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    x = wp.tile_cholesky_solve(L, y)
    wp.tile_store(gx, x)


@wp.kernel(enable_backward=False)
def tile_cholesky_solve_mat_kernel(gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64], gx: wp.array2d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    x = wp.tile_cholesky_solve(L, y)
    wp.tile_store(gx, x)


@wp.kernel(enable_backward=False)
def tile_cholesky_solve_inplace_vec_kernel(gL: wp.array2d[wp.float64], gy: wp.array1d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    wp.tile_cholesky_solve_inplace(L, y)
    wp.tile_store(gy, y)


@wp.kernel(enable_backward=False)
def tile_cholesky_solve_inplace_mat_kernel(gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    wp.tile_cholesky_solve_inplace(L, y)
    wp.tile_store(gy, y)


@wp.kernel
def tile_lower_solve_backward_vec_kernel(
    gL: wp.array2d[wp.float64], gy: wp.array1d[wp.float64], gz: wp.array1d[wp.float64]
):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    z = wp.tile_lower_solve(L, y)
    wp.tile_store(gz, z)


@wp.kernel
def tile_lower_solve_backward_transposed_vec_kernel(
    gU: wp.array2d[wp.float64], gy: wp.array1d[wp.float64], gz: wp.array1d[wp.float64]
):
    U = wp.tile_load(gU, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    z = wp.tile_lower_solve(wp.tile_transpose(U), y)
    wp.tile_store(gz, z)


@wp.kernel
def tile_lower_solve_backward_mat_kernel(
    gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64], gz: wp.array2d[wp.float64]
):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    z = wp.tile_lower_solve(L, y)
    wp.tile_store(gz, z)


@wp.kernel
def tile_lower_solve_backward_mat_colmajor_kernel(
    gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64], gz: wp.array2d[wp.float64]
):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(M_RHS, N))
    z = wp.tile_lower_solve(L, wp.tile_transpose(y))
    wp.tile_store(gz, z)


@wp.kernel
def tile_lower_solve_backward_mat_float32_kernel(gL: wp.array2d[float], gy: wp.array2d[float], gz: wp.array2d[float]):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    z = wp.tile_lower_solve(L, y)
    wp.tile_store(gz, z)


# -----------------------------------------------------------------------------
# Test helpers
# -----------------------------------------------------------------------------


def _spd_lower_factor(n, seed=0):
    """Return a lower-triangular L such that A = L L^T is SPD (well-conditioned)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A = A @ A.T + n * np.eye(n)
    return np.linalg.cholesky(A)  # lower


def _make_arr(arr_np, dtype, device):
    return wp.array(arr_np.astype(np.float64), dtype=dtype, device=device)


# -----------------------------------------------------------------------------
# Test functions (parameterised over device)
# -----------------------------------------------------------------------------


def test_lower_solve_vector(test, device):
    L_np = _spd_lower_factor(N, seed=1)
    y_np = np.arange(1.0, N + 1.0)
    z_ref = np.linalg.solve(L_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)
    z = wp.zeros(N, dtype=wp.float64, device=device)

    wp.launch_tiled(tile_lower_solve_vec_kernel, dim=[1], inputs=[L, y, z], block_dim=TILE_DIM, device=device)
    assert_np_equal(z.numpy(), z_ref, tol=1e-10)


def test_lower_solve_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=2)
    y_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    z_ref = np.linalg.solve(L_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)
    z = wp.zeros((N, M_RHS), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_lower_solve_mat_kernel, dim=[1], inputs=[L, y, z], block_dim=TILE_DIM, device=device)
    assert_np_equal(z.numpy(), z_ref, tol=1e-10)


def test_lower_solve_inplace_vector(test, device):
    L_np = _spd_lower_factor(N, seed=3)
    y_np = np.arange(1.0, N + 1.0)
    z_ref = np.linalg.solve(L_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)

    wp.launch_tiled(tile_lower_solve_inplace_vec_kernel, dim=[1], inputs=[L, y], block_dim=TILE_DIM, device=device)
    assert_np_equal(y.numpy(), z_ref, tol=1e-10)


def test_lower_solve_inplace_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=4)
    y_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    z_ref = np.linalg.solve(L_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)

    wp.launch_tiled(tile_lower_solve_inplace_mat_kernel, dim=[1], inputs=[L, y], block_dim=TILE_DIM, device=device)
    assert_np_equal(y.numpy(), z_ref, tol=1e-10)


def _lower_solve_adjoint_numpy(L, y, adj_z):
    """Compute reference gradients for ``z = tile_lower_solve(L, y)``.

    ``L`` is lower triangular and loaded directly (no transpose), so the
    gradient lands on L itself. Backward of L z = y:
        w = solve(L^T, adj_z)
        grad_y = w
        grad_L = -tril(outer(w, z))   for a vector RHS
        grad_L = -tril(W @ Z^T)       for a matrix RHS

    Returns (grad_L, grad_y).
    """
    z = np.linalg.solve(L, y)
    w = np.linalg.solve(L.T, adj_z)
    if y.ndim == 1:
        grad_L = -np.tril(np.outer(w, z))
    else:
        grad_L = -np.tril(w @ z.T)
    return grad_L, w


def _lower_solve_backward(L_np, y_np, adj_z, device):
    """Run tile_lower_solve forward+backward; return (z, grad_L, grad_y) as NumPy."""
    L_wp = wp.array(L_np, dtype=wp.float64, requires_grad=True, device=device)
    y_wp = wp.array(y_np, dtype=wp.float64, requires_grad=True, device=device)
    z_wp = wp.zeros(y_np.shape, dtype=wp.float64, requires_grad=True, device=device)

    kernel = tile_lower_solve_backward_vec_kernel if y_np.ndim == 1 else tile_lower_solve_backward_mat_kernel

    with wp.Tape() as tape:
        wp.launch_tiled(kernel, dim=[1], inputs=[L_wp, y_wp, z_wp], block_dim=TILE_DIM, device=device)

    tape.backward(grads={z_wp: wp.array(adj_z, dtype=wp.float64, device=device)})
    return z_wp.numpy(), L_wp.grad.numpy(), y_wp.grad.numpy()


def _lower_solve_backward_colmajor(L_np, y_np, adj_z, device):
    """Run backward with logical ``y`` represented by a transposed tile view."""
    L_wp = wp.array(L_np, dtype=wp.float64, requires_grad=True, device=device)
    y_wp = wp.array(y_np.T.copy(), dtype=wp.float64, requires_grad=True, device=device)
    z_wp = wp.zeros(y_np.shape, dtype=wp.float64, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_lower_solve_backward_mat_colmajor_kernel,
            dim=[1],
            inputs=[L_wp, y_wp, z_wp],
            block_dim=TILE_DIM,
            device=device,
        )

    tape.backward(grads={z_wp: wp.array(adj_z, dtype=wp.float64, device=device)})
    return z_wp.numpy(), L_wp.grad.numpy(), y_wp.grad.numpy()


def test_lower_solve_backward_vector(test, device):
    L_np = _spd_lower_factor(N, seed=10)
    rng = np.random.default_rng(11)
    y_np = rng.standard_normal(N)
    adj_z = rng.standard_normal(N)

    z, grad_L, grad_y = _lower_solve_backward(L_np, y_np, adj_z, device)
    z_ref = np.linalg.solve(L_np, y_np)
    grad_L_ref, grad_y_ref = _lower_solve_adjoint_numpy(L_np, y_np, adj_z)

    assert_np_equal(z, z_ref, tol=1e-10)
    assert_np_equal(grad_L, grad_L_ref, tol=1e-8)
    assert_np_equal(grad_y, grad_y_ref, tol=1e-8)
    # grad_L is lower triangular, so its strictly-upper part is zero.
    assert_np_equal(np.triu(grad_L, k=1), np.zeros((N, N)), tol=1e-12)


def test_lower_solve_backward_transposed_vector(test, device):
    U_np = _spd_lower_factor(N, seed=18).T
    rng = np.random.default_rng(19)
    y_np = rng.standard_normal(N)
    adj_z = rng.standard_normal(N)

    U_wp = wp.array(U_np, dtype=wp.float64, requires_grad=True, device=device)
    y_wp = wp.array(y_np, dtype=wp.float64, requires_grad=True, device=device)
    z_wp = wp.zeros(N, dtype=wp.float64, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_lower_solve_backward_transposed_vec_kernel,
            dim=[1],
            inputs=[U_wp, y_wp, z_wp],
            block_dim=TILE_DIM,
            device=device,
        )
    tape.backward(grads={z_wp: wp.array(adj_z, dtype=wp.float64, device=device)})

    z_ref = np.linalg.solve(U_np.T, y_np)
    grad_L_ref, grad_y_ref = _lower_solve_adjoint_numpy(U_np.T, y_np, adj_z)
    grad_U_ref = grad_L_ref.T

    assert_np_equal(z_wp.numpy(), z_ref, tol=1e-10)
    assert_np_equal(U_wp.grad.numpy(), grad_U_ref, tol=1e-8)
    assert_np_equal(y_wp.grad.numpy(), grad_y_ref, tol=1e-8)
    # grad_U is upper triangular, so its strictly-lower part is zero.
    assert_np_equal(np.tril(U_wp.grad.numpy(), k=-1), np.zeros((N, N)), tol=1e-12)


def test_lower_solve_backward_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=12)
    rng = np.random.default_rng(13)
    y_np = rng.standard_normal((N, M_RHS))
    adj_z = rng.standard_normal((N, M_RHS))

    z, grad_L, grad_y = _lower_solve_backward(L_np, y_np, adj_z, device)
    z_ref = np.linalg.solve(L_np, y_np)
    grad_L_ref, grad_y_ref = _lower_solve_adjoint_numpy(L_np, y_np, adj_z)

    assert_np_equal(z, z_ref, tol=1e-10)
    assert_np_equal(grad_L, grad_L_ref, tol=1e-8)
    assert_np_equal(grad_y, grad_y_ref, tol=1e-8)
    # grad_L is lower triangular, so its strictly-upper part is zero.
    assert_np_equal(np.triu(grad_L, k=1), np.zeros((N, N)), tol=1e-12)


def test_lower_solve_backward_matrix_colmajor(test, device):
    L_np = _spd_lower_factor(N, seed=14)
    rng = np.random.default_rng(15)
    y_np = rng.standard_normal((N, M_RHS))
    adj_z = rng.standard_normal((N, M_RHS))

    z, grad_L, grad_y_base = _lower_solve_backward_colmajor(L_np, y_np, adj_z, device)
    z_ref = np.linalg.solve(L_np, y_np)
    grad_L_ref, grad_y_ref = _lower_solve_adjoint_numpy(L_np, y_np, adj_z)

    assert_np_equal(z, z_ref, tol=1e-10)
    assert_np_equal(grad_L, grad_L_ref, tol=1e-8)
    assert_np_equal(grad_y_base, grad_y_ref.T, tol=1e-8)
    # grad_L is lower triangular, so its strictly-upper part is zero.
    assert_np_equal(np.triu(grad_L, k=1), np.zeros((N, N)), tol=1e-12)


def test_lower_solve_backward_matrix_float32(test, device):
    L_np = _spd_lower_factor(N, seed=16).astype(np.float32)
    rng = np.random.default_rng(17)
    y_np = rng.standard_normal((N, M_RHS)).astype(np.float32)
    adj_z = rng.standard_normal((N, M_RHS)).astype(np.float32)

    L_wp = wp.array(L_np, dtype=float, requires_grad=True, device=device)
    y_wp = wp.array(y_np, dtype=float, requires_grad=True, device=device)
    z_wp = wp.zeros(y_np.shape, dtype=float, requires_grad=True, device=device)

    with wp.Tape() as tape:
        wp.launch_tiled(
            tile_lower_solve_backward_mat_float32_kernel,
            dim=[1],
            inputs=[L_wp, y_wp, z_wp],
            block_dim=TILE_DIM,
            device=device,
        )
    tape.backward(grads={z_wp: wp.array(adj_z, dtype=float, device=device)})

    z_ref = np.linalg.solve(L_np, y_np)
    grad_L_ref, grad_y_ref = _lower_solve_adjoint_numpy(L_np, y_np, adj_z)
    np.testing.assert_allclose(z_wp.numpy(), z_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(L_wp.grad.numpy(), grad_L_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_wp.grad.numpy(), grad_y_ref, rtol=1e-5, atol=1e-5)


def test_upper_solve_vector(test, device):
    L_np = _spd_lower_factor(N, seed=5)
    U_np = L_np.T  # upper triangular
    z_np = np.arange(1.0, N + 1.0)
    x_ref = np.linalg.solve(U_np, z_np)

    U = _make_arr(U_np, wp.float64, device)
    z = _make_arr(z_np, wp.float64, device)
    x = wp.zeros(N, dtype=wp.float64, device=device)

    wp.launch_tiled(tile_upper_solve_vec_kernel, dim=[1], inputs=[U, z, x], block_dim=TILE_DIM, device=device)
    assert_np_equal(x.numpy(), x_ref, tol=1e-10)


def test_upper_solve_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=6)
    U_np = L_np.T
    z_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    x_ref = np.linalg.solve(U_np, z_np)

    U = _make_arr(U_np, wp.float64, device)
    z = _make_arr(z_np, wp.float64, device)
    x = wp.zeros((N, M_RHS), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_upper_solve_mat_kernel, dim=[1], inputs=[U, z, x], block_dim=TILE_DIM, device=device)
    assert_np_equal(x.numpy(), x_ref, tol=1e-10)


def test_upper_solve_inplace_vector(test, device):
    L_np = _spd_lower_factor(N, seed=7)
    U_np = L_np.T
    z_np = np.arange(1.0, N + 1.0)
    x_ref = np.linalg.solve(U_np, z_np)

    U = _make_arr(U_np, wp.float64, device)
    z = _make_arr(z_np, wp.float64, device)

    wp.launch_tiled(tile_upper_solve_inplace_vec_kernel, dim=[1], inputs=[U, z], block_dim=TILE_DIM, device=device)
    assert_np_equal(z.numpy(), x_ref, tol=1e-10)


def test_upper_solve_inplace_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=8)
    U_np = L_np.T
    z_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    x_ref = np.linalg.solve(U_np, z_np)

    U = _make_arr(U_np, wp.float64, device)
    z = _make_arr(z_np, wp.float64, device)

    wp.launch_tiled(tile_upper_solve_inplace_mat_kernel, dim=[1], inputs=[U, z], block_dim=TILE_DIM, device=device)
    assert_np_equal(z.numpy(), x_ref, tol=1e-10)


def test_cholesky_solve_vector(test, device):
    L_np = _spd_lower_factor(N, seed=9)
    A_np = L_np @ L_np.T
    y_np = np.arange(1.0, N + 1.0)
    x_ref = np.linalg.solve(A_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)
    x = wp.zeros(N, dtype=wp.float64, device=device)

    wp.launch_tiled(tile_cholesky_solve_vec_kernel, dim=[1], inputs=[L, y, x], block_dim=TILE_DIM, device=device)
    assert_np_equal(x.numpy(), x_ref, tol=1e-10)


def test_cholesky_solve_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=10)
    A_np = L_np @ L_np.T
    y_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    x_ref = np.linalg.solve(A_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)
    x = wp.zeros((N, M_RHS), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_cholesky_solve_mat_kernel, dim=[1], inputs=[L, y, x], block_dim=TILE_DIM, device=device)
    assert_np_equal(x.numpy(), x_ref, tol=1e-10)


def test_cholesky_solve_inplace_vector(test, device):
    L_np = _spd_lower_factor(N, seed=11)
    A_np = L_np @ L_np.T
    y_np = np.arange(1.0, N + 1.0)
    x_ref = np.linalg.solve(A_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)

    wp.launch_tiled(tile_cholesky_solve_inplace_vec_kernel, dim=[1], inputs=[L, y], block_dim=TILE_DIM, device=device)
    assert_np_equal(y.numpy(), x_ref, tol=1e-10)


def test_cholesky_solve_inplace_matrix(test, device):
    L_np = _spd_lower_factor(N, seed=12)
    A_np = L_np @ L_np.T
    y_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    x_ref = np.linalg.solve(A_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)

    wp.launch_tiled(tile_cholesky_solve_inplace_mat_kernel, dim=[1], inputs=[L, y], block_dim=TILE_DIM, device=device)
    assert_np_equal(y.numpy(), x_ref, tol=1e-10)


# -----------------------------------------------------------------------------
# block_dim == 1 smoke (GPU codegen for single-thread-block must compile and
# produce correct results -- the cooperative scalar path's thread-strided loops
# should collapse to sequential, exercising a different codegen path from
# block_dim == TILE_DIM. CPU coverage is incidental via the per-device fanout
# of the regular tests.)
#
# These kernels live in their own modules so that the block_dim == 1 launch
# specializes only them instead of recompiling every kernel in this module.
# The module-scope enable_mathdx_solver option does not carry over to a unique
# module, so it is repeated here. The launch is always a single block, so the
# grid-stride wrapper is not needed either.
# -----------------------------------------------------------------------------


@wp.kernel(enable_backward=False, grid_stride=False, module="unique", module_options={"enable_mathdx_solver": False})
def tile_lower_solve_vec_isolated_kernel(
    gL: wp.array2d[wp.float64], gy: wp.array1d[wp.float64], gz: wp.array1d[wp.float64]
):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=N)
    z = wp.tile_lower_solve(L, y)
    wp.tile_store(gz, z)


@wp.kernel(enable_backward=False, grid_stride=False, module="unique", module_options={"enable_mathdx_solver": False})
def tile_cholesky_solve_mat_isolated_kernel(
    gL: wp.array2d[wp.float64], gy: wp.array2d[wp.float64], gx: wp.array2d[wp.float64]
):
    L = wp.tile_load(gL, shape=(N, N))
    y = wp.tile_load(gy, shape=(N, M_RHS))
    x = wp.tile_cholesky_solve(L, y)
    wp.tile_store(gx, x)


def test_lower_solve_block_dim_1(test, device):
    L_np = _spd_lower_factor(N, seed=30)
    y_np = np.arange(1.0, N + 1.0)
    z_ref = np.linalg.solve(L_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)
    z = wp.zeros(N, dtype=wp.float64, device=device)

    wp.launch_tiled(tile_lower_solve_vec_isolated_kernel, dim=[1], inputs=[L, y, z], block_dim=1, device=device)
    assert_np_equal(z.numpy(), z_ref, tol=1e-10)


def test_cholesky_solve_matrix_block_dim_1(test, device):
    L_np = _spd_lower_factor(N, seed=31)
    A_np = L_np @ L_np.T
    y_np = np.arange(1.0, N * M_RHS + 1.0).reshape(N, M_RHS)
    x_ref = np.linalg.solve(A_np, y_np)

    L = _make_arr(L_np, wp.float64, device)
    y = _make_arr(y_np, wp.float64, device)
    x = wp.zeros((N, M_RHS), dtype=wp.float64, device=device)

    wp.launch_tiled(tile_cholesky_solve_mat_isolated_kernel, dim=[1], inputs=[L, y, x], block_dim=1, device=device)
    assert_np_equal(x.numpy(), x_ref, tol=1e-10)


def test_fp32_transposed_triangular_rhs(test, device):
    def make_solve(columns):
        @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
        def solve(
            factor: wp.array2d[wp.float32],
            rhs: wp.array2d[wp.float32],
            forward: wp.array2d[wp.float32],
            result: wp.array2d[wp.float32],
        ):
            lower = wp.tile_load(factor, shape=(16, 16), storage="shared")
            x = wp.tile_transpose(wp.tile_load(rhs, shape=(columns, 16), storage="shared"))
            wp.tile_lower_solve_inplace(lower, x)
            wp.tile_store(forward, x)
            z = wp.tile_upper_solve(wp.tile_transpose(lower), x)
            wp.tile_store(result, z)

        return solve

    rng = np.random.default_rng(41)
    for columns in (1, 16):
        solve = make_solve(columns)
        factor = np.tril(rng.normal(0, 0.08, (16, 16))).astype(np.float32)
        np.fill_diagonal(factor, 1.5)
        factor[6, 6] = 0.0  # Both operations retain the undivided residual at a zero diagonal.
        factor[np.triu_indices(16, 1)] = np.nan
        rhs = rng.normal(size=(columns, 16)).astype(np.float32)
        expected = rhs.T.astype(np.float64).copy()
        for i in range(16):
            expected[i] -= factor[i, :i].astype(np.float64) @ expected[:i]
            if factor[i, i] != 0:
                expected[i] /= factor[i, i]
        forward_ref = expected.copy()
        for i in reversed(range(16)):
            expected[i] -= factor[i + 1 :, i].astype(np.float64) @ expected[i + 1 :]
            if factor[i, i] != 0:
                expected[i] /= factor[i, i]

        a = wp.array(factor, device=device)
        b = wp.array(rhs, device=device)
        y = wp.empty((16, columns), dtype=wp.float32, device=device)
        x = wp.empty_like(y)
        wp.launch_tiled(solve, dim=1, inputs=[a, b], outputs=[y, x], block_dim=32, device=device)
        np.testing.assert_allclose(y.numpy(), forward_ref, atol=1e-6, rtol=2e-6)
        np.testing.assert_allclose(x.numpy(), expected, atol=1e-6, rtol=2e-6)


def test_fp32_cholesky_solve_27(test, device):
    def make_solve(case):
        @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_solver": False})
        def solve(a: wp.array2d[float], b: wp.array[float], out: wp.array[float]):
            factor = wp.tile_load(a, shape=(27, 27), storage="shared")
            if wp.static(case == 0):
                rhs = wp.tile_load(b, shape=27)
                wp.tile_store(out, wp.tile_cholesky_solve(factor, rhs, fill_mode="upper"))
            elif wp.static(case == 1):
                rhs = wp.tile_load(b, shape=27, storage="shared")
                wp.tile_cholesky_solve_inplace(factor, rhs)
                wp.tile_store(out, rhs)
            elif wp.static(case == 2):
                backing = wp.tile_load(b, shape=54, storage="shared")
                rhs = backing[::2]
                wp.tile_cholesky_solve_inplace(factor, rhs)
                wp.tile_store(out, backing)
            else:
                rhs = factor[0]
                wp.tile_cholesky_solve_inplace(factor, rhs)
                wp.tile_store(out, rhs)

        return solve

    rng = np.random.default_rng(37)
    lower = np.tril(rng.normal(0, 0.04, (27, 27))).astype(np.float32)
    np.fill_diagonal(lower, 1.5)
    lower[13, 13] = 0  # Preserve the residual when a diagonal is zero.
    rhs = rng.normal(size=27).astype(np.float32)
    for case in range(4):
        factor = lower.T.copy() if case == 0 else lower.copy()
        unused = np.tril_indices(27, -1) if case == 0 else np.triu_indices(27, 1)
        # The last case reads a row of the factor as the RHS and modifies it in place.
        factor[unused] = 0.125 if case == 3 else np.nan
        ref_factor = factor.T.astype(np.float64) if case == 0 else factor.astype(np.float64)
        ref = ref_factor[0] if case == 3 else rhs.astype(np.float64)
        for i in range(27):
            value = ref[i] - ref_factor[i, :i] @ ref[:i]
            ref[i] = value / ref_factor[i, i] if ref_factor[i, i] != 0 else value
        for i in reversed(range(27)):
            value = ref[i] - ref_factor[i + 1 :, i] @ ref[i + 1 :]
            ref[i] = value / ref_factor[i, i] if ref_factor[i, i] != 0 else value
        values = rhs
        if case == 2:
            values = np.full(54, 901.25, dtype=np.float32)
            values[::2] = rhs
        kernel = make_solve(case)
        a = wp.array(factor, device=device)
        b = wp.array(values, device=device)
        out = wp.empty_like(b)
        for block in (16, 32):
            wp.launch_tiled(kernel, dim=1, inputs=[a, b], outputs=[out], block_dim=block, device=device)
            result = out.numpy()
            if case == 2:
                np.testing.assert_array_equal(result[1::2], values[1::2])
                result = result[::2]
            np.testing.assert_allclose(result, ref, atol=1e-6, rtol=2e-6)


# -----------------------------------------------------------------------------
# Suite registration
# -----------------------------------------------------------------------------


class TestTileSolveNoMathDx(unittest.TestCase):
    pass


devices = get_test_devices()

solve_tests = [
    ("test_fp32_cholesky_solve_27", test_fp32_cholesky_solve_27),
    ("test_fp32_transposed_triangular_rhs", test_fp32_transposed_triangular_rhs),
    ("test_lower_solve_vector", test_lower_solve_vector),
    ("test_lower_solve_matrix", test_lower_solve_matrix),
    ("test_lower_solve_inplace_vector", test_lower_solve_inplace_vector),
    ("test_lower_solve_inplace_matrix", test_lower_solve_inplace_matrix),
    ("test_lower_solve_backward_vector", test_lower_solve_backward_vector),
    ("test_lower_solve_backward_transposed_vector", test_lower_solve_backward_transposed_vector),
    ("test_lower_solve_backward_matrix", test_lower_solve_backward_matrix),
    ("test_lower_solve_backward_matrix_colmajor", test_lower_solve_backward_matrix_colmajor),
    ("test_lower_solve_backward_matrix_float32", test_lower_solve_backward_matrix_float32),
    ("test_upper_solve_vector", test_upper_solve_vector),
    ("test_upper_solve_matrix", test_upper_solve_matrix),
    ("test_upper_solve_inplace_vector", test_upper_solve_inplace_vector),
    ("test_upper_solve_inplace_matrix", test_upper_solve_inplace_matrix),
    ("test_cholesky_solve_vector", test_cholesky_solve_vector),
    ("test_cholesky_solve_matrix", test_cholesky_solve_matrix),
    ("test_cholesky_solve_inplace_vector", test_cholesky_solve_inplace_vector),
    ("test_cholesky_solve_inplace_matrix", test_cholesky_solve_inplace_matrix),
    ("test_lower_solve_block_dim_1", test_lower_solve_block_dim_1),
    ("test_cholesky_solve_matrix_block_dim_1", test_cholesky_solve_matrix_block_dim_1),
]

for name, func in solve_tests:
    add_function_test(TestTileSolveNoMathDx, name, func, devices=devices, check_output=False)

for name, func in solve_tests:
    if name.endswith("block_dim_1"):
        continue
    add_function_test(
        TestTileSolveNoMathDx,
        f"{name}_cpu_blocks",
        func,
        devices=get_cpu_test_devices(),
        check_output=False,
        enable_cpu_blocks=True,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
