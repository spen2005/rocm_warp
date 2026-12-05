# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tile FFT tests exercising the cooperative scalar fallback path.

This file mirrors the kernel definitions and test logic from test_tile_fft.py
so that the no-MathDx variants compile as a separate Warp module. Setting
``enable_mathdx_fft=False`` at the module level routes ``tile_fft`` /
``tile_ifft`` and their adjoints through ``wp::tile_fft_entry``'s cooperative
shared-memory branch on GPU and cooperative CPU blocks, while one-lane CPU
launches retain the sequential branch. This is
the fallback path used when ``enable_mathdx_fft=False``, which is also the
path selected when Warp is built without libmathdx.
"""

import functools
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import warp as wp
from warp._src import builtins as wp_builtins
from warp.tests.unittest_utils import *

# Disable MathDx FFT for all kernels defined in this module.
wp.set_module_options({"enable_mathdx_fft": False})

# num threads per-tile
TILE_DIM = 32
FFT_SIZE_FP32 = 64
FFT_SIZE_FP64 = 64
FFT_3D_DIM0 = 2
FFT_3D_DIM1 = 4


@wp.kernel
def tile_fft_kernel_vec2f(gx: wp.array2d[wp.vec2f], gy: wp.array2d[wp.vec2f]):
    xy = wp.tile_load(gx, shape=(FFT_SIZE_FP32, FFT_SIZE_FP32))
    wp.tile_fft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_fft_kernel_vec2d(gx: wp.array2d[wp.vec2d], gy: wp.array2d[wp.vec2d]):
    xy = wp.tile_load(gx, shape=(FFT_SIZE_FP64, FFT_SIZE_FP64))
    wp.tile_fft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_ifft_kernel_vec2f(gx: wp.array2d[wp.vec2f], gy: wp.array2d[wp.vec2f]):
    xy = wp.tile_load(gx, shape=(FFT_SIZE_FP32, FFT_SIZE_FP32))
    wp.tile_ifft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_ifft_kernel_vec2d(gx: wp.array2d[wp.vec2d], gy: wp.array2d[wp.vec2d]):
    xy = wp.tile_load(gx, shape=(FFT_SIZE_FP64, FFT_SIZE_FP64))
    wp.tile_ifft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_fft_3d_kernel_vec2f(gx: wp.array3d[wp.vec2f], gy: wp.array3d[wp.vec2f]):
    xy = wp.tile_load(gx, shape=(FFT_3D_DIM0, FFT_3D_DIM1, FFT_SIZE_FP32))
    wp.tile_fft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_fft_3d_kernel_vec2d(gx: wp.array3d[wp.vec2d], gy: wp.array3d[wp.vec2d]):
    xy = wp.tile_load(gx, shape=(FFT_3D_DIM0, FFT_3D_DIM1, FFT_SIZE_FP64))
    wp.tile_fft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_ifft_3d_kernel_vec2f(gx: wp.array3d[wp.vec2f], gy: wp.array3d[wp.vec2f]):
    xy = wp.tile_load(gx, shape=(FFT_3D_DIM0, FFT_3D_DIM1, FFT_SIZE_FP32))
    wp.tile_ifft(xy)
    wp.tile_store(gy, xy)


@wp.kernel
def tile_ifft_3d_kernel_vec2d(gx: wp.array3d[wp.vec2d], gy: wp.array3d[wp.vec2d]):
    xy = wp.tile_load(gx, shape=(FFT_3D_DIM0, FFT_3D_DIM1, FFT_SIZE_FP64))
    wp.tile_ifft(xy)
    wp.tile_store(gy, xy)


# Tolerances chosen with ~5-15x headroom over max abs errors measured on
# CPU and CUDA (RTX 5090, sm_120) across all kernels here: ~7e-6 worst case
# for fp32 and ~7e-15 for fp64 (forward and adjoint).
_FFT_TOL = {wp.vec2f: 3.0e-5, wp.vec2d: 1.0e-13}


def test_tile_fft(test, device, wp_dtype, kernel, data_shape, block_dim=TILE_DIM):
    np_real_dtype = {wp.vec2f: np.float32, wp.vec2d: np.float64}[wp_dtype]
    np_cplx_dtype = {wp.vec2f: np.complex64, wp.vec2d: np.complex128}[wp_dtype]
    tol = _FFT_TOL[wp_dtype]
    fft_size = data_shape[-1] // 2
    complex_shape = (*data_shape[:-1], fft_size)

    rng = np.random.default_rng(42)

    X = rng.random(data_shape, dtype=np_real_dtype)
    Y = np.zeros_like(X)

    X_wp = wp.array(X, requires_grad=True, dtype=wp_dtype, device=device)
    Y_wp = wp.array(Y, requires_grad=True, dtype=wp_dtype, device=device)

    X_c = X.view(np_cplx_dtype).reshape(complex_shape)
    Y_c = np.fft.fft(X_c, axis=-1)

    with wp.Tape() as tape:
        wp.launch_tiled(kernel, dim=[1], inputs=[X_wp, Y_wp], block_dim=block_dim, device=device)

    Y_wp_c = Y_wp.numpy().view(np_cplx_dtype).reshape(complex_shape)
    assert_np_equal(Y_wp_c, Y_c, tol=tol)

    adj_Y = rng.random(data_shape, dtype=np_real_dtype)
    adj_Y_c = adj_Y.view(np_cplx_dtype).reshape(complex_shape)

    tape.backward(grads={Y_wp: wp.array(adj_Y, dtype=wp_dtype, device=device)})

    expected_grad_c = np.fft.ifft(adj_Y_c, axis=-1) * fft_size
    actual_grad_c = X_wp.grad.numpy().view(np_cplx_dtype).reshape(complex_shape)

    assert_np_equal(actual_grad_c, expected_grad_c, tol=tol)


def test_tile_ifft(test, device, wp_dtype, kernel, data_shape, block_dim=TILE_DIM):
    np_real_dtype = {wp.vec2f: np.float32, wp.vec2d: np.float64}[wp_dtype]
    np_cplx_dtype = {wp.vec2f: np.complex64, wp.vec2d: np.complex128}[wp_dtype]
    tol = _FFT_TOL[wp_dtype]
    fft_size = data_shape[-1] // 2
    complex_shape = (*data_shape[:-1], fft_size)

    rng = np.random.default_rng(42)

    X = rng.random(data_shape, dtype=np_real_dtype)
    Y = np.zeros_like(X)

    X_wp = wp.array(X, requires_grad=True, dtype=wp_dtype, device=device)
    Y_wp = wp.array(Y, requires_grad=True, dtype=wp_dtype, device=device)

    X_c = X.view(np_cplx_dtype).reshape(complex_shape)
    Y_c = np.fft.ifft(X_c, axis=-1) * fft_size

    with wp.Tape() as tape:
        wp.launch_tiled(kernel, dim=[1], inputs=[X_wp, Y_wp], block_dim=block_dim, device=device)

    Y_wp_c = Y_wp.numpy().view(np_cplx_dtype).reshape(complex_shape)
    assert_np_equal(Y_wp_c, Y_c, tol=tol)

    adj_Y = rng.random(data_shape, dtype=np_real_dtype)
    adj_Y_c = adj_Y.view(np_cplx_dtype).reshape(complex_shape)

    tape.backward(grads={Y_wp: wp.array(adj_Y, dtype=wp_dtype, device=device)})

    expected_grad_c = np.fft.fft(adj_Y_c, axis=-1)
    actual_grad_c = X_wp.grad.numpy().view(np_cplx_dtype).reshape(complex_shape)

    assert_np_equal(actual_grad_c, expected_grad_c, tol=tol)


def mixed_fft_kernel(size, wp_dtype, inverse):
    @wp.kernel(module="unique")
    def transform(src: wp.array2d[wp_dtype], dst: wp.array2d[wp_dtype]):
        tile = wp.tile_load(src, shape=(2, size))
        if wp.static(inverse):
            wp.tile_ifft(tile)
        else:
            wp.tile_fft(tile)
        wp.tile_store(dst, tile)

    return transform


def test_hip_mixed_fft(test, device):
    for size, block_dim in ((15, 15), (96, 32), (160, 32), (224, 32), (480, 32)):
        for wp_dtype in (wp.vec2f, wp.vec2d):
            for inverse in (False, True):
                with test.subTest(size=size, dtype=wp_dtype, inverse=inverse):
                    transform = mixed_fft_kernel(size, wp_dtype, inverse)
                    check = test_tile_ifft if inverse else test_tile_fft
                    check(test, device, wp_dtype, transform, (2, 2 * size), block_dim=block_dim)


test_devices = get_test_devices()


class TestTileFFTNoMathDx(unittest.TestCase):
    def test_hip_mixed_fft_adjoint_scratch(self):
        # A 6144-point FP32 row fits 64 KiB of LDS. Counting two rows
        # for backward would reject a valid launch on a 64 KiB device.
        for inverse in (False, True):
            with self.subTest(inverse=inverse):
                kernel = mixed_fft_kernel(6144, wp.vec2f, inverse)
                options = kernel.module.resolve_options(wp.config, block_dim=32) | {
                    "output_arch": "gfx1036",
                    "enable_mathdx_fft": False,
                }
                _, _, meta, _, _ = kernel.module._run_codegen(options, is_cpu=False)
                self.assertEqual(sorted(meta.values()), [49152, 49152])

    def test_mixed_fft_cached_metadata(self):
        kernel = mixed_fft_kernel(96, wp.vec2f, False)
        module = kernel.module
        module.get_module_hash(32)
        options = module.resolved_options[32] | {"deterministic": wp.config.DeterministicMode.RUN_TO_RUN}
        snapshot = module._snapshot_deterministic_metadata(32, options, rebuild=True)
        self.assertIn(kernel.get_mangled_name(), snapshot)
        # This kernel does not call wp.tid().
        self.assertIsNone(module._get_kernel_tid_extent_limit(kernel, 32))

    def test_hip_mixed_fft_codegen_limits(self):
        wp.init()

        def dispatch(shape, device_bytes=0):
            item = SimpleNamespace(type=wp_builtins.tile(dtype=wp.vec2f, shape=shape))
            options = {
                "output_arch": "gfx1036",
                "block_dim": 32,
                "enable_mathdx_fft": False,
                "_hip_device_shared_memory_limit": device_bytes,
            }
            builder = SimpleNamespace(hip_fft_tables={})
            wp_builtins.tile_fft_generic_lto_dispatch_func(
                {}, None, [], {"inout": item}, options, builder, direction="forward"
            )
            return builder.hip_fft_tables[(shape[-1], "float")]

        with mock.patch.object(wp_builtins, "_add_hip_fft_table", side_effect=AssertionError("unexpected table")):
            for shape, budget, expected in (
                ((1, 3**19), 0, "divisible"),
                ((1, 3 * 2**28), 0, "32-bit tile limit"),
                ((2**25, 96), 0, "32-bit tile limit"),
                ((1, 96), 512, "512 bytes per block"),
                ((0, 96), 0, "positive tile dimensions"),
            ):
                with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, expected):
                    dispatch(shape, budget)

        self.assertIn("values[]", dispatch((1, 96), 768))
        # Offline AOT carries no physical LDS limit. Even a 1.5 GiB row
        # produces O(sqrt(N)) constants and can never exhaust host RAM here.
        size = 3 * 2**26
        table = dispatch((1, size))
        self.assertIn("hip_fft_split_roots", table)
        self.assertLess(table.count("0x"), 65_536)


add_function_test(
    TestTileFFTNoMathDx,
    "test_hip_mixed_fft",
    test_hip_mixed_fft,
    devices=[device for device in test_devices if device.is_hip],
    check_output=False,
)


add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_fft_2d_vec2f",
    functools.partial(
        test_tile_fft,
        wp_dtype=wp.vec2f,
        kernel=tile_fft_kernel_vec2f,
        data_shape=(FFT_SIZE_FP32, 2 * FFT_SIZE_FP32),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_fft_2d_vec2d",
    functools.partial(
        test_tile_fft,
        wp_dtype=wp.vec2d,
        kernel=tile_fft_kernel_vec2d,
        data_shape=(FFT_SIZE_FP64, 2 * FFT_SIZE_FP64),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_ifft_2d_vec2f",
    functools.partial(
        test_tile_ifft,
        wp_dtype=wp.vec2f,
        kernel=tile_ifft_kernel_vec2f,
        data_shape=(FFT_SIZE_FP32, 2 * FFT_SIZE_FP32),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_ifft_2d_vec2d",
    functools.partial(
        test_tile_ifft,
        wp_dtype=wp.vec2d,
        kernel=tile_ifft_kernel_vec2d,
        data_shape=(FFT_SIZE_FP64, 2 * FFT_SIZE_FP64),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_fft_3d_vec2f",
    functools.partial(
        test_tile_fft,
        wp_dtype=wp.vec2f,
        kernel=tile_fft_3d_kernel_vec2f,
        data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP32),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_fft_3d_vec2d",
    functools.partial(
        test_tile_fft,
        wp_dtype=wp.vec2d,
        kernel=tile_fft_3d_kernel_vec2d,
        data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP64),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_ifft_3d_vec2f",
    functools.partial(
        test_tile_ifft,
        wp_dtype=wp.vec2f,
        kernel=tile_ifft_3d_kernel_vec2f,
        data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP32),
    ),
    devices=test_devices,
    check_output=False,
)
add_function_test(
    TestTileFFTNoMathDx,
    "test_tile_ifft_3d_vec2d",
    functools.partial(
        test_tile_ifft,
        wp_dtype=wp.vec2d,
        kernel=tile_ifft_3d_kernel_vec2d,
        data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP64),
    ),
    devices=test_devices,
    check_output=False,
)

cpu_block_fft_tests = (
    (
        "test_tile_fft_2d_vec2f_cpu_blocks",
        functools.partial(
            test_tile_fft,
            wp_dtype=wp.vec2f,
            kernel=tile_fft_kernel_vec2f,
            data_shape=(FFT_SIZE_FP32, 2 * FFT_SIZE_FP32),
        ),
    ),
    (
        "test_tile_fft_2d_vec2d_cpu_blocks",
        functools.partial(
            test_tile_fft,
            wp_dtype=wp.vec2d,
            kernel=tile_fft_kernel_vec2d,
            data_shape=(FFT_SIZE_FP64, 2 * FFT_SIZE_FP64),
        ),
    ),
    (
        "test_tile_ifft_2d_vec2f_cpu_blocks",
        functools.partial(
            test_tile_ifft,
            wp_dtype=wp.vec2f,
            kernel=tile_ifft_kernel_vec2f,
            data_shape=(FFT_SIZE_FP32, 2 * FFT_SIZE_FP32),
        ),
    ),
    (
        "test_tile_ifft_2d_vec2d_cpu_blocks",
        functools.partial(
            test_tile_ifft,
            wp_dtype=wp.vec2d,
            kernel=tile_ifft_kernel_vec2d,
            data_shape=(FFT_SIZE_FP64, 2 * FFT_SIZE_FP64),
        ),
    ),
    (
        "test_tile_fft_3d_vec2f_cpu_blocks",
        functools.partial(
            test_tile_fft,
            wp_dtype=wp.vec2f,
            kernel=tile_fft_3d_kernel_vec2f,
            data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP32),
        ),
    ),
    (
        "test_tile_fft_3d_vec2d_cpu_blocks",
        functools.partial(
            test_tile_fft,
            wp_dtype=wp.vec2d,
            kernel=tile_fft_3d_kernel_vec2d,
            data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP64),
        ),
    ),
    (
        "test_tile_ifft_3d_vec2f_cpu_blocks",
        functools.partial(
            test_tile_ifft,
            wp_dtype=wp.vec2f,
            kernel=tile_ifft_3d_kernel_vec2f,
            data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP32),
        ),
    ),
    (
        "test_tile_ifft_3d_vec2d_cpu_blocks",
        functools.partial(
            test_tile_ifft,
            wp_dtype=wp.vec2d,
            kernel=tile_ifft_3d_kernel_vec2d,
            data_shape=(FFT_3D_DIM0, FFT_3D_DIM1, 2 * FFT_SIZE_FP64),
        ),
    ),
)
for name, func in cpu_block_fft_tests:
    add_function_test(
        TestTileFFTNoMathDx,
        name,
        func,
        devices=get_cpu_test_devices(),
        check_output=False,
        enable_cpu_blocks=True,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
