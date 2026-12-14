# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import unittest
from typing import Any
from unittest import mock

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


# construct kernel + test function for atomic ops on each vec/matrix type
def make_atomic_test(type):
    def test_atomic_kernel(
        out_add: wp.array[type],
        out_min: wp.array[type],
        out_max: wp.array[type],
        val: wp.array[type],
    ):
        tid = wp.tid()

        wp.atomic_add(out_add, 0, val[tid])
        wp.atomic_min(out_min, wp.uint32(0), val[tid])
        wp.atomic_max(out_max, wp.int64(0), val[tid])

    # register a custom kernel (no decorator) function
    # this lets us register the same function definition
    # against multiple symbols, with different arg types
    kernel = wp.Kernel(func=test_atomic_kernel, key=f"test_atomic_{type.__name__}_kernel")

    def test_atomic(test, device):
        n = 1024

        rng = np.random.default_rng(42)

        if type == wp.int32:
            base = (rng.random(size=1, dtype=np.float32) * 100.0).astype(np.int32)
            val = (rng.random(size=n, dtype=np.float32) * 100.0).astype(np.int32)

        elif type == wp.float32:
            base = rng.random(size=1, dtype=np.float32)
            val = rng.random(size=n, dtype=np.float32)

        elif type == wp.float64:
            base = rng.random(size=1, dtype=np.float64)
            val = rng.random(size=n, dtype=np.float64)

        else:
            base = rng.random(size=(1, *type._shape_), dtype=float)
            val = rng.random(size=(n, *type._shape_), dtype=float)

        add_array = wp.array(base, dtype=type, device=device, requires_grad=True)
        min_array = wp.array(base, dtype=type, device=device, requires_grad=True)
        max_array = wp.array(base, dtype=type, device=device, requires_grad=True)
        add_array.zero_()
        min_array.fill_(10000)
        max_array.fill_(-10000)

        val_array = wp.array(val, dtype=type, device=device, requires_grad=True)

        tape = wp.Tape()
        with tape:
            wp.launch(kernel, n, inputs=[add_array, min_array, max_array, val_array], device=device)

        assert_np_equal(add_array.numpy(), np.sum(val, axis=0), tol=1.0e-2)
        assert_np_equal(min_array.numpy(), np.min(val, axis=0), tol=1.0e-2)
        assert_np_equal(max_array.numpy(), np.max(val, axis=0), tol=1.0e-2)

        if type != wp.int32:
            add_array.grad.fill_(1)
            tape.backward()
            assert_np_equal(val_array.grad.numpy(), np.ones_like(val))
            tape.zero()

            min_array.grad.fill_(1)
            tape.backward()
            min_grad_array = np.zeros_like(val)
            argmin = val.argmin(axis=0)
            if val.ndim == 1:
                min_grad_array[argmin] = 1
            elif val.ndim == 2:
                for i in range(val.shape[1]):
                    min_grad_array[argmin[i], i] = 1
            elif val.ndim == 3:
                for i in range(val.shape[1]):
                    for j in range(val.shape[2]):
                        min_grad_array[argmin[i, j], i, j] = 1
            assert_np_equal(val_array.grad.numpy(), min_grad_array)
            tape.zero()

            max_array.grad.fill_(1)
            tape.backward()
            max_grad_array = np.zeros_like(val)
            argmax = val.argmax(axis=0)
            if val.ndim == 1:
                max_grad_array[argmax] = 1
            elif val.ndim == 2:
                for i in range(val.shape[1]):
                    max_grad_array[argmax[i], i] = 1
            elif val.ndim == 3:
                for i in range(val.shape[1]):
                    for j in range(val.shape[2]):
                        max_grad_array[argmax[i, j], i, j] = 1
            assert_np_equal(val_array.grad.numpy(), max_grad_array)

    return test_atomic


# atomic functions must return the previous value that was stored
def make_atomic_return_test(type):
    def test_atomic_return_value(
        in_add: wp.array[type],
        in_min: wp.array[type],
        in_max: wp.array[type],
        val: wp.array[type],
        out_add: wp.array[type],
        out_min: wp.array[type],
        out_max: wp.array[type],
    ):
        tid = wp.tid()

        out_add[tid] = wp.atomic_add(in_add, tid, val[tid])
        out_min[tid] = wp.atomic_min(in_min, tid, val[tid])
        out_max[tid] = wp.atomic_max(in_max, tid, val[tid])

    kernel = wp.Kernel(func=test_atomic_return_value, key=f"test_atomic_{type.__name__}_return_kernel")

    def test_atomic(test, device):
        n = 1024

        rng = np.random.default_rng(42)

        def random(type):
            np_type = wp.dtype_to_numpy(type)
            if np.issubdtype(np_type, np.integer):
                return rng.integers(-10000, 10000, size=n, dtype=np_type)
            else:
                return rng.random(size=n, dtype=np_type)

        in_add_array = wp.array(random(type), dtype=type, device=device)
        in_min_array = wp.array(random(type), dtype=type, device=device)
        in_max_array = wp.array(random(type), dtype=type, device=device)
        val_array = wp.array(random(type), dtype=type, device=device)
        out_add_array = wp.zeros(n, dtype=type, device=device)
        out_min_array = wp.zeros(n, dtype=type, device=device)
        out_max_array = wp.zeros(n, dtype=type, device=device)

        # the input arrays will be modified in-place by the atomic ops
        # keep a copy of the originals to verify the returned values
        original_add = in_add_array.numpy().copy()
        original_min = in_min_array.numpy().copy()
        original_max = in_max_array.numpy().copy()

        wp.launch(
            kernel,
            n,
            inputs=[in_add_array, in_min_array, in_max_array, val_array],
            outputs=[out_add_array, out_min_array, out_max_array],
            device=device,
        )

        assert_np_equal(out_add_array.numpy(), original_add)
        assert_np_equal(out_min_array.numpy(), original_min)
        assert_np_equal(out_max_array.numpy(), original_max)

    return test_atomic


# generate test functions for atomic types
test_atomic_int = make_atomic_test(wp.int32)
test_atomic_float = make_atomic_test(wp.float32)
test_atomic_double = make_atomic_test(wp.float64)
test_atomic_vec2 = make_atomic_test(wp.vec2)
test_atomic_vec3 = make_atomic_test(wp.vec3)
test_atomic_vec4 = make_atomic_test(wp.vec4)
test_atomic_mat22 = make_atomic_test(wp.mat22)
test_atomic_mat33 = make_atomic_test(wp.mat33)
test_atomic_mat44 = make_atomic_test(wp.mat44)
test_atomic_return_int = make_atomic_return_test(wp.int32)
test_atomic_return_long = make_atomic_return_test(wp.int64)
test_atomic_return_float = make_atomic_return_test(wp.float32)
test_atomic_return_double = make_atomic_return_test(wp.float64)


def test_atomic_add_half_neighbors(test, device):
    """A scalar atomic update preserves every bit of the adjacent half-word."""

    @wp.kernel(module="unique", enable_backward=False)
    def add_half(x: wp.array[wp.float16], old: wp.array[wp.float16], parity: int):
        i = wp.tid()
        old[i] = wp.atomic_add(x, 2 * i + parity, wp.float16(1.0))

    # Include signed zeros, subnormals, and signaling NaNs of both signs.
    neighbors = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x7C01, 0xFC01], dtype=np.uint16)
    updates = np.arange(len(neighbors), dtype=np.float16)
    for parity in (0, 1):
        with test.subTest(parity=parity):
            bits = np.empty(2 * len(neighbors), dtype=np.uint16)
            bits[parity::2] = updates.view(np.uint16)
            bits[1 - parity :: 2] = neighbors
            x = wp.array(bits.view(np.float16), dtype=wp.float16, device=device)
            old = wp.empty(len(neighbors), dtype=wp.float16, device=device)
            wp.launch(add_half, dim=len(neighbors), inputs=[x, old, parity], device=device)
            actual = x.numpy()
            np.testing.assert_array_equal(actual[1 - parity :: 2].view(np.uint16), neighbors)
            np.testing.assert_array_equal(actual[parity::2], updates + 1)
            np.testing.assert_array_equal(old.numpy(), updates)


def test_spatial_atomic_rounding(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def update(x: wp.array[wp.spatial_vector], y: wp.array2d[wp.spatial_vector], old: wp.array2d[wp.spatial_vector]):
        i = wp.tid()
        one = wp.spatial_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        old[i, 0] = wp.atomic_add(x, 0, one)
        old[i, 1] = wp.atomic_sub(x, 1, one)
        old[i, 2] = wp.atomic_add(y, 0, 0, one)
        old[i, 3] = wp.atomic_sub(y, 1, 0, one)

    # Unit increments round away independently. Summing a wave first would
    # change both the stored result and the values returned to later lanes.
    values = np.full((2, 6), 2**24, dtype=np.float32)
    values[1] *= -1
    x = wp.array(values, dtype=wp.spatial_vector, device=device)
    y = wp.array(values[:, None, :], dtype=wp.spatial_vector, device=device)
    old = wp.empty((32, 4), dtype=wp.spatial_vector, device=device)
    wp.launch(update, dim=32, inputs=[x, y, old], device=device)
    np.testing.assert_array_equal(x.numpy(), values)
    np.testing.assert_array_equal(y.numpy(), values[:, None, :])
    np.testing.assert_array_equal(old.numpy(), np.tile(values, (32, 2, 1)))


def test_hip_uniform_atomic_rounding(test, device, dtype):
    from warp._src import context

    @wp.kernel(module="unique", enable_backward=False)
    def update(x: wp.array[dtype], y: wp.array2d[dtype], old: wp.array2d[dtype]):
        i = wp.tid()
        old[i, 0] = wp.atomic_add(x, 0, dtype(1.0))
        old[i, 1] = wp.atomic_sub(x, 1, dtype(1.0))
        old[i, 2] = wp.atomic_add(y, 0, 0, dtype(1.0))
        old[i, 3] = wp.atomic_sub(y, 1, 0, dtype(1.0))

    # Each unit increment or decrement independently rounds back to the initial
    # value. Every serial order therefore has the same final and prior values.
    tie = 2 ** (24 if dtype == wp.float32 else 53)
    for fast_math in (False, True):
        for coalesce in (False, True):
            with mock.patch.object(context, "_hip_coalesce_local_fp32", coalesce):
                wp.set_module_options({"fast_math": fast_math}, module=update.module)
                for n in (2, 7, 32):
                    for mode in ("owning", "external", "command"):
                        with test.subTest(fast_math=fast_math, coalesce=coalesce, lanes=n, mode=mode):
                            x = wp.array([tie, -tie], dtype=dtype, device=device)
                            y = wp.array([[tie], [-tie]], dtype=dtype, device=device)
                            old = wp.empty((n, 4), dtype=dtype, device=device)
                            if mode == "external":
                                x_arg = wp.array(ptr=x.ptr, shape=x.shape, dtype=dtype, device=device)
                                y_arg = wp.array(ptr=y.ptr, shape=y.shape, dtype=dtype, device=device)
                            else:
                                x_arg, y_arg = x, y
                            cmd = wp.launch(
                                update,
                                dim=n,
                                inputs=[x_arg, y_arg, old],
                                block_dim=32,
                                record_cmd=mode == "command",
                                device=device,
                            )
                            if mode == "command":
                                cmd.launch()
                            np.testing.assert_array_equal(old.numpy(), np.tile([tie, -tie, tie, -tie], (n, 1)))
                            np.testing.assert_array_equal(x.numpy(), [tie, -tie])
                            np.testing.assert_array_equal(y.numpy(), [[tie], [-tie]])



def test_hip_local_fp32_predecessors(test, device):
    """A colliding wave must return every predecessor and preserve native exceptional arithmetic."""
    from warp._src import context

    @wp.func_native("return __builtin_amdgcn_wavefrontsize();")
    def compiled_wave_width() -> int:
        ...

    @wp.kernel(module="unique", enable_backward=False)
    def scatter(x: wp.array[float], values: wp.array[float], old: wp.array[float], width: wp.array[int]):
        i = wp.tid()
        if i == 0:
            width[0] = compiled_wave_width()
        if i % 5 != 3:
            old[i] = wp.atomic_add(x, 0, values[i])

    @wp.kernel(module="unique", enable_backward=False)
    def serial(x: wp.array[float], values: wp.array[float], old: wp.array[float]):
        for i in range(32):
            if i % 5 != 3:
                old[i] = wp.atomic_add(x, 0, values[i])

    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        n = 8192
        values = wp.ones(n, dtype=float, device=device)
        x = wp.zeros(1, dtype=float, device=device)
        old = wp.full(n, -1.0, dtype=float, device=device)
        width = wp.empty(1, dtype=int, device=device)
        wp.launch(scatter, dim=n, inputs=[x, values, old, width], device=device)
        active = np.arange(n) % 5 != 3
        np.testing.assert_array_equal(np.sort(old.numpy()[active]), np.arange(active.sum()))
        test.assertEqual(x.numpy()[0], active.sum())

        # Wave64 uses the original hardware operation, which permits a different ordering.
        if width.numpy()[0] != 32:
            return
        exceptional = np.ones(32, dtype=np.float32).view(np.uint32)
        exceptional[[1, 2, 5, 7]] = [0x00000001, 0x80000000, 0x7FC12345, 0xFFCABCDE]
        mixed = np.tile(np.array([0.0, 1.0, 0.0, 4.0, -3.0, 0.0, -0.0, 0.0], dtype=np.float32), 4).view(np.uint32)
        zeros = np.zeros(32, dtype=np.uint32)
        # Include +0 on a normal sum, +0 on +/-0, and +0 on an exceptional starting word.
        for initial, bits in (
            (0, exceptional),
            (0, mixed),
            (0xC0500000, mixed),
            (0, zeros),
            (0x80000000, zeros),
            (0x80000001, zeros),
            (0x7FC12345, zeros),
        ):
            with test.subTest(initial=hex(initial)):
                values = wp.array(bits.view(np.float32), device=device)
                results = []
                for kernel, dim in ((serial, 1), (scatter, 32)):
                    x = wp.array(np.array([initial], dtype=np.uint32).view(np.float32), device=device)
                    old = wp.full(32, -1.0, dtype=float, device=device)
                    args = [x, values, old] if dim == 1 else [x, values, old, width]
                    wp.launch(kernel, dim=dim, inputs=args, block_dim=32, device=device)
                    results.append(np.append(old.numpy(), x.numpy()).view(np.uint32))
                np.testing.assert_array_equal(results[0], results[1])


def test_hip_local_fp32_2d_predecessors(test, device):
    from warp._src import context

    @wp.kernel(module="unique", enable_backward=False)
    def scatter(target: wp.array2d[float], old: wp.array[float], group_count: int, stride: int):
        i = wp.tid()
        if i % 8 != 3:
            group = (i // stride) % group_count
            old[i] = wp.atomic_add(target, group // 2, group % 2, 1.0)

    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        n = 8192
        indices = np.arange(n)
        active = indices % 8 != 3
        # Dense groups can commit in any order. Dispersed addresses use native atomics.
        for stride in (1, 8, 32):
            x = wp.zeros((2, 2), dtype=float, device=device)
            old = wp.full(n, -1.0, dtype=float, device=device)
            wp.launch(scatter, dim=n, inputs=[x, old, 4, stride], device=device)
            results = old.numpy()
            np.testing.assert_array_equal(results[~active], -1)
            totals = x.numpy().ravel()
            for group in range(4):
                live = active & ((indices // stride) % 4 == group)
                np.testing.assert_array_equal(np.sort(results[live]), np.arange(live.sum()))
                test.assertEqual(totals[group], live.sum())


def test_hip_fp32_row_atomic(test, device):
    from warp._src import context

    @wp.func
    def generic_row(target: wp.array3d[Any], plane: int, col: int, value: float):
        return wp.atomic_add(target[plane, 0], col, value)

    @wp.kernel(module="unique", enable_backward=False)
    def scatter(
        target: wp.array3d[float],
        values: wp.array[float],
        old: wp.array[float],
        mode: int,
    ):
        wave, col = wp.tid()
        i = wave * 32 + col
        plane = wave % target.shape[0]
        if mode == 2:
            old[i] = generic_row(target, plane, col, values[i])
        elif mode == 1:
            old[i] = wp.atomic_add(target[plane, 0], col, values[i])
        else:
            old[i] = wp.atomic_add(target, plane, 0, col, values[i])

    @wp.kernel(module="unique", enable_backward=False)
    def product(target: wp.array3d[float], a: wp.array[float], b: wp.array[float]):
        wave, lane = wp.tid()
        wp.atomic_add(target[wave, 0], lane, a[lane] * b[lane])

    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        # (1+d)*(1-d) rounds to 1 in FP32. A fused multiply-add would give 0.25 - 2**-26.
        a = wp.full(32, 1.0 + 2.0**-13, dtype=float, device=device)
        b = wp.full(32, 1.0 - 2.0**-13, dtype=float, device=device)
        for fast_math in (False, True):
            wp.set_module_options({"fast_math": fast_math}, module=product.module)
            target = wp.full((1, 1, 32), -0.75, dtype=float, device=device)
            wp.launch(product, (1, 32), inputs=[target, a, b], device=device)
            np.testing.assert_array_equal(target.numpy(), np.full((1, 1, 32), 0.25, dtype=np.float32))

        bits = np.array(
            [
                0, 0x80000000, 1, 0x007FFFFF, 0x00800000, 0x80800000, 0x3F800000,
                0xBF800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC12345, 0xFF903345,
            ],
            dtype=np.uint32,
        )
        count = len(bits) ** 2
        padded = ((count + 31) // 32) * 32
        initial = np.resize(np.repeat(bits, len(bits)), padded).reshape(-1, 1, 32).view(np.float32)
        values = wp.array(np.resize(np.tile(bits, len(bits)), padded).view(np.float32), device=device)
        results = []
        for mode in (0, 1, 2):
            x = wp.array(initial, device=device)
            old = wp.empty(padded, dtype=float, device=device)
            wp.launch(scatter, (padded // 32, 32), inputs=[x, values, old, mode], device=device)
            results.append(np.concatenate([old.numpy(), x.numpy().ravel()]).view(np.uint32))
        np.testing.assert_array_equal(results[0], results[1])
        np.testing.assert_array_equal(results[0], results[2])

        # Addresses are distinct within each wave but shared across blocks.
        n = 4096
        values = wp.ones(n, dtype=float, device=device)
        old = wp.empty_like(values)
        x = wp.zeros((1, 1, 32), dtype=float, device=device)
        wp.launch(scatter, (n // 32, 32), inputs=[x, values, old, 1], block_dim=32, device=device)
        np.testing.assert_array_equal(x.numpy(), np.full((1, 1, 32), n // 32))
        np.testing.assert_array_equal(
            np.sort(old.numpy().reshape(-1, 32), axis=0),
            np.broadcast_to(np.arange(n // 32)[:, None], (n // 32, 32)),
        )


def test_hip_fp32_distinct_row_atomic(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def scatter(target: wp.array2d[float], old: wp.array2d[float], mode: int):
        row, col = wp.tid()
        if mode == 3 and (row + col) % 5 == 0:
            return
        dest = row
        if mode == 4:
            dest = 0
        index = col ^ 1
        if mode == 1:
            index = col % 17
        elif mode == 2:
            index = col % 32
        old[row, col] = wp.atomic_add(target[dest], index, 1.0)

    rows = 19
    for width in (32, 33, 63, 64, 65):
        row, col = np.indices((rows, width))
        for mode in range(5):
            target = wp.zeros((rows, 96), dtype=float, device=device)
            old = wp.full((rows, width), -1.0, dtype=float, device=device)
            wp.launch(scatter, (rows, width), inputs=[target, old, mode], device=device)
            dest = np.zeros_like(row) if mode == 4 else row
            index = col % 17 if mode == 1 else col % 32 if mode == 2 else col ^ 1
            active = (row + col) % 5 != 0 if mode == 3 else np.ones_like(row, dtype=bool)
            expected = np.zeros((rows, 96))
            np.add.at(expected, (dest[active], index[active]), 1.0)
            np.testing.assert_array_equal(target.numpy(), expected)
            result = old.numpy()
            np.testing.assert_array_equal(result[~active], -1)
            # Each distinct physical element must return every serial predecessor once.
            keys = dest[active] * 96 + index[active]
            order = np.lexsort((result[active], keys))
            observed = result[active][order]
            _, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
            np.testing.assert_array_equal(observed, np.arange(len(observed)) - np.repeat(starts, counts))


def test_hip_fp32_indirect_column_atomic(test, device):
    from warp._src import context

    def make_kernel(reference, fast_math=False):
        @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": fast_math})
        def scatter(target: wp.array2d[float], mapping: wp.array[int], value: wp.array2d[float],
                    old: wp.array2d[float], row_offset: int):
            row, column = wp.tid()
            index = mapping[column]
            if wp.static(reference):
                old[row, column] = wp.atomic_add(target, row + row_offset, index, value[row, column])
            else:
                old[row, column] = wp.atomic_add(target, row, index, value[row, column])
        return scatter

    rows, width = 3, 128
    bits = np.array([0, 0x80000000, 1, 0x007FFFFF, 0x3F800000, 0xBF800000, 0x7F7FFFFF,
                     0x7F800000, 0xFF800000, 0x7FC12345, 0xFF903345], dtype=np.uint32)
    index = 4 * np.arange(width, dtype=np.int32)
    initial = np.zeros((rows, 4 * width), dtype=np.float32)
    initial[:, index] = np.resize(np.repeat(bits, len(bits)), (rows, width)).view(np.float32)
    values = np.resize(bits, (rows, width)).view(np.float32)
    mapping = wp.array(index, device=device)
    value = wp.array(values, device=device)
    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        for fast_math in (False, True):
            results = []
            for reference in (True, False):
                target = wp.array(initial, device=device)
                old = wp.empty_like(value)
                wp.launch(make_kernel(reference, fast_math), (rows, width), inputs=[target, mapping, value, old, 0],
                          block_dim=32, device=device)
                results.append(np.concatenate((target.numpy(), old.numpy()), axis=1).view(np.uint32))
            np.testing.assert_array_equal(results[0], results[1])

    # Four blocks have independent increasing addresses internally but update the same 32 entries.
    mapping = wp.array(4 * (np.arange(width, dtype=np.int32) % 32), device=device)
    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        target = wp.zeros((rows, 4 * width), device=device)
        value = wp.ones((rows, width), device=device)
        old = wp.empty_like(value)
        wp.launch(make_kernel(False), (rows, width), inputs=[target, mapping, value, old, 0], block_dim=32, device=device)
        np.testing.assert_array_equal(target.numpy()[:, 4 * np.arange(32)], 4)
        observed = np.sort(old.numpy().reshape(rows, 4, 32), axis=1)
        np.testing.assert_array_equal(observed, np.broadcast_to(np.arange(4)[None, :, None], observed.shape))


def test_hip_fp32_lane_column_atomic(test, device):
    from warp._src import context

    def make_kernel(reference=False, used_result=False):
        @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
        def update(dst: wp.array2d[float], vals: wp.array2d[float], width: int):
            row, lane = wp.tid()
            for col in range(lane, width, wp.block_dim()):
                if wp.static(used_result):
                    vals[row, col] = wp.atomic_add(dst, row, col, vals[row, col])
                elif wp.static(reference):
                    dst[row, col + 0] += vals[row, col]
                else:
                    dst[row, col] += vals[row, col]

        return update

    def code(kernel, **extra):
        options = (
            kernel.module.resolve_options(wp.config)
            | kernel.options
            | {
                "output_arch": "gfx1201",
                "block_dim": 32,
                "hip_coalesce_local_fp32": True,
            }
            | extra
        )
        return context.ModuleBuilder(kernel.module, options).codegen("cuda")

    marker = "wp::hip_atomic_add_lane_exclusive("
    kernels = [make_kernel(reference=True), make_kernel()]
    test.assertEqual(code(kernels[1]).count(marker), 1)
    test.assertIn("_lane_column_cas", code(kernels[1]))
    for src in (
        code(kernels[0]),
        code(make_kernel(used_result=True)),
        code(kernels[1], output_arch="gfx1036"),
        code(kernels[1], block_dim=64),
        code(kernels[1], verify_fp=True),
    ):
        test.assertNotIn(marker, src)

    rows, width = 3, 67
    words = np.array(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x7F812345,
            0xFFC23456,
            0x7F800000,
            0xFF800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x3F800000,
            0xBF800000,
            0x00800000,
        ],
        dtype=np.uint32,
    )
    old = np.resize(words, (rows, width)).view(np.float32)
    operands = np.resize(words[::-1], (rows, width)).view(np.float32)
    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        for shape, record, overlap in (
            ((rows, 32), False, False),
            ((rows, 32), True, False),
            ((rows, 16), False, False),
            ((rows, 32), False, True),
        ):
            observed = []
            for kernel in kernels:
                vals = wp.array(np.ones_like(operands) if overlap else operands, device=device)
                owner = wp.zeros((rows, 1), device=device) if overlap else wp.array(old, device=device)
                dst = (
                    wp.array(ptr=owner.ptr, shape=(rows, width), strides=(4, 0), dtype=float, device=device)
                    if overlap
                    else owner
                )
                cmd = wp.launch(
                    kernel, shape, inputs=[dst, vals, width], block_dim=32, device=device, record_cmd=record
                )
                if record:
                    cmd.launch()
                observed.append(owner.numpy().view(np.uint32))
            np.testing.assert_array_equal(*observed)
            if overlap:
                # The scalar CPU backend reports a block dimension of one.
                count = sum(width - lane for lane in range(32)) if device.is_cpu else width
                np.testing.assert_array_equal(observed[1].view(np.float32), count)


def test_hip_predicted_row_atomic(test, device):
    from warp._src import context

    @wp.kernel(module="unique", enable_backward=False)
    def scatter(target: wp.array2d[float], old: wp.array3d[float], repeats: int):
        row, lane = wp.tid()
        for i in range(repeats):
            for j in range(repeats):
                col = lane % 3
                slot = 2 * (i * repeats + j)
                old[row, lane, slot] = wp.atomic_add(target[row], col, 1.0)
                # A separately spelled update invalidates the cached expectation.
                old[row, lane, slot + 1] = wp.atomic_add(target, row, col, 1.0)

    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        dst = wp.zeros((9, 3), dtype=float, device=device)
        previous = wp.empty((9, 32, 8), dtype=float, device=device)
        wp.launch(scatter, (9, 32), inputs=[dst, previous, 2], block_dim=256, device=device)
        words = previous.numpy()
        final = dst.numpy()
        for row in range(9):
            for col in range(3):
                seen = np.sort(words[row, col::3].ravel())
                np.testing.assert_array_equal(seen, np.arange(len(seen)))
                test.assertEqual(final[row, col], len(seen))

        if device.is_hip:
            # Concurrent kernels can reuse the same words between a prediction and its CAS.
            dst.zero_()
            wp.synchronize_device(device)
            streams = [wp.Stream(device), wp.Stream(device)]
            outputs = [wp.empty_like(previous), wp.empty_like(previous)]
            for stream, result in zip(streams, outputs):
                wp.launch(scatter, (9, 32), inputs=[dst, result, 2], block_dim=256, device=device, stream=stream)
            wp.synchronize_device(device)
            combined = np.concatenate([result.numpy() for result in outputs], axis=-1)
            for row in range(9):
                for col in range(3):
                    seen = np.sort(combined[row, col::3].ravel())
                    np.testing.assert_array_equal(seen, np.arange(len(seen)))

            # Group members add exactly the same operand, so even an arbitrary native
            # serialization has the same multiset of predecessor words per address.
            seed = np.tile(np.array([0x7fa12345, 1, 0x80000000], dtype=np.uint32), (9, 1)).view(np.float32)
            receipts = []
            for block in (64, 256):
                dst.assign(seed)
                wp.launch(scatter, (9, 32), inputs=[dst, previous, 2], block_dim=block, device=device)
                hist = previous.numpy().view(np.uint32)
                receipts.append([dst.numpy().view(np.uint32)] + [
                    np.sort(hist[:, col::3].reshape(9, -1), axis=1) for col in range(3)
                ])
            for control, predicted in zip(*receipts):
                np.testing.assert_array_equal(control, predicted)


def test_hip_predicted_row_rebind(test, device):
    from warp._src import context

    @wp.kernel(module="unique", enable_backward=False)
    def scatter(target: wp.array2d[float], wider: wp.array2d[float], n: int):
        row, lane = wp.tid()
        view = target[row]
        for i in range(n):
            for j in range(n):
                wp.atomic_add(target[row], 0, 1.0)
                wp.atomic_add(view, 1, 1.0)
                if i > 0:
                    wp.atomic_add(target[row], 200, 1.0)
            row = lane % 2
            view = target[row]
            target = wider

    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        results = []
        for block in (64, 256):
            target = wp.zeros((8, 32), dtype=float, device=device)
            wider = wp.zeros((8, 256), dtype=float, device=device)
            wp.launch(scatter, (8, 32), inputs=[target, wider, 3], block_dim=block, device=device)
            results.append((target.numpy(), wider.numpy()))
        for small, wide in results:
            np.testing.assert_array_equal(small[:, 0], np.full(8, 96))
            np.testing.assert_array_equal(small[:, 1], [480, 480, 96, 96, 96, 96, 96, 96])
            np.testing.assert_array_equal(wide[:, 0], [768, 768, 0, 0, 0, 0, 0, 0])
            np.testing.assert_array_equal(wide[:, 1], [384, 384, 0, 0, 0, 0, 0, 0])
            np.testing.assert_array_equal(wide[:, 200], [768, 768, 0, 0, 0, 0, 0, 0])


def test_hip_predicted_row_lds_budget(test, device):
    from warp._src import context

    @wp.kernel(module="unique", enable_backward=False)
    def scatter_with_tile(src: wp.array[float], copy: wp.array[float], target: wp.array2d[float], n: int):
        row, lane = wp.tid()
        tile = wp.tile_load(src, shape=(15872,), storage="shared")
        wp.tile_store(copy, tile)
        for i in range(n):
            for j in range(n):
                wp.atomic_add(target[row], lane % 2, 1.0)

    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        data = np.arange(15872, dtype=np.float32)
        src = wp.array(data, device=device)
        copy = wp.empty_like(src)
        target = wp.zeros((8, 2), dtype=float, device=device)
        wp.launch(scatter_with_tile, (8, 32), inputs=[src, copy, target, 2], block_dim=256, device=device)
        np.testing.assert_array_equal(copy.numpy(), data)
        np.testing.assert_array_equal(target.numpy(), np.full((8, 2), 64.0))


def test_hip_fp32_grouped_row_exceptional(test, device):
    from warp._src import context

    @wp.kernel(module="unique", enable_backward=False)
    def scatter(target: wp.array2d[float], values: wp.array2d[float], old: wp.array2d[float]):
        row, lane = wp.tid()
        if lane % 7 != 1:
            old[row, lane] = wp.atomic_add(target[row], (lane // 2) % 4, values[row, lane])

    @wp.kernel(module="unique", enable_backward=False)
    def serial(target: wp.array2d[float], values: wp.array2d[float], old: wp.array2d[float]):
        row = wp.tid()
        for lane in range(32):
            if lane % 7 != 1:
                old[row, lane] = wp.atomic_add(target, row, (lane // 2) % 4, values[row, lane])

    # One peer group's operands can overflow or cancel midway through the fold
    # while neighbouring addresses contain normal values or different NaN payloads.
    seeds = np.array([0, 0x80000000, 1, 0x7F7FFFFF, 0x7FC12345, 0xFF903345], dtype=np.uint32)
    initial = np.stack([np.roll(seeds, i)[:4] for i in range(len(seeds))]).view(np.float32)
    values = np.ones((len(seeds), 32), dtype=np.float32)
    values.view(np.uint32)[:, [4, 8, 11, 19, 22, 31]] = [0x7F7FFFFF, 0, 0xBF800000, 0x80000000, 1, 0xFF903456]
    values_wp = wp.array(values, device=device)
    results = []
    with mock.patch.object(context, "_hip_coalesce_local_fp32", True):
        for kernel, dim in ((serial, len(seeds)), (scatter, values.shape)):
            target = wp.array(initial, device=device)
            old = wp.full(values.shape, -121.0, dtype=float, device=device)
            wp.launch(kernel, dim, inputs=[target, values_wp, old], block_dim=32, device=device)
            results.append(np.concatenate([old.numpy().ravel(), target.numpy().ravel()]).view(np.uint32))
    np.testing.assert_array_equal(results[0], results[1])


def test_atomic_add_supported_dtypes(test, device, dtype):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)
    # Use a smaller N for bfloat16 so every intermediate sum (1..64) is exactly representable
    N = 64 if scalar_type is wp.bfloat16 else 1024

    @wp.kernel(module="unique")
    def kernel(arr: wp.array[dtype]):
        wp.atomic_add(arr, 0, dtype(scalar_type(1)))

    arr = wp.zeros(1, dtype=dtype, device=device)
    wp.launch(kernel, dim=N, outputs=(arr,), device=device)

    size = 1 if not hasattr(dtype, "_shape_") else dtype._shape_
    if scalar_type is wp.bfloat16:
        np_arr = arr.numpy().flatten()
        if np_arr.dtype == np.uint16:
            # ml_dtypes not installed: manual bit-level conversion to float32
            result_float = (np_arr.astype(np.uint32) << 16).view(np.float32)
        else:
            # ml_dtypes installed: .numpy() returns ml_dtypes.bfloat16
            result_float = np_arr.astype(np.float32)
        assert_np_equal(result_float, np.full(size, N, dtype=np.float32))
    else:
        assert_np_equal(arr.numpy().flatten(), np.full(size, N, dtype=wp.dtype_to_numpy(scalar_type)))


def test_atomic_min_supported_dtypes(test, device, dtype):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)

    @wp.kernel(module="unique")
    def kernel(arr: wp.array[dtype]):
        wp.atomic_min(arr, 0, dtype(scalar_type(0)))

    arr = wp.zeros(1, dtype=dtype, device=device)
    wp.launch(kernel, dim=1, outputs=(arr,), device=device)


def test_atomic_max_supported_dtypes(test, device, dtype):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)

    @wp.kernel(module="unique")
    def kernel(arr: wp.array[dtype]):
        wp.atomic_max(arr, 0, dtype(scalar_type(0)))

    arr = wp.zeros(1, dtype=dtype, device=device)
    wp.launch(kernel, dim=1, outputs=(arr,), device=device)


def test_atomic_add_unsupported_dtypes(test, device, dtype):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)

    dtype_str = re.escape(wp.types.type_repr(dtype))
    scalar_type_str = wp.types.type_repr(scalar_type)

    @wp.kernel(module="unique")
    def kernel(arr: wp.array[dtype]):
        wp.atomic_add(arr, 0, dtype(scalar_type(0)))

    arr = wp.zeros(1, dtype=dtype, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        (
            r"atomic_add\(\) operations only work on arrays with \[u\]int32, \[u\]int64, float16, bfloat16, float32, or float64 "
            rf"as the underlying scalar types, but got {dtype_str} \(with scalar type {scalar_type_str}\)$"
        ),
    ):
        wp.launch(kernel, dim=1, outputs=(arr,), device=device)


def test_atomic_min_unsupported_dtypes(test, device, dtype):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)

    dtype_str = re.escape(wp.types.type_repr(dtype))
    scalar_type_str = wp.types.type_repr(scalar_type)

    @wp.kernel(module="unique")
    def kernel(arr: wp.array[dtype]):
        wp.atomic_min(arr, 0, dtype(scalar_type(0)))

    arr = wp.zeros(1, dtype=dtype, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        (
            r"atomic_min\(\) operations only work on arrays with \[u\]int32, \[u\]int64, bfloat16, float32, or float64 "
            rf"as the underlying scalar types, but got {dtype_str} \(with scalar type {scalar_type_str}\)$"
        ),
    ):
        wp.launch(kernel, dim=1, outputs=(arr,), device=device)


def test_atomic_max_unsupported_dtypes(test, device, dtype):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)

    dtype_str = re.escape(wp.types.type_repr(dtype))
    scalar_type_str = wp.types.type_repr(scalar_type)

    @wp.kernel(module="unique")
    def kernel(arr: wp.array[dtype]):
        wp.atomic_max(arr, 0, dtype(scalar_type(0)))

    arr = wp.zeros(1, dtype=dtype, device=device)
    with test.assertRaisesRegex(
        RuntimeError,
        (
            r"atomic_max\(\) operations only work on arrays with \[u\]int32, \[u\]int64, bfloat16, float32, or float64 "
            rf"as the underlying scalar types, but got {dtype_str} \(with scalar type {scalar_type_str}\)$"
        ),
    ):
        wp.launch(kernel, dim=1, outputs=(arr,), device=device)


devices = get_test_devices()


class TestAtomic(unittest.TestCase):
    pass


add_function_test(TestAtomic, "test_hip_predicted_row_rebind", test_hip_predicted_row_rebind, devices=devices)
add_function_test(TestAtomic, "test_hip_predicted_row_lds_budget", test_hip_predicted_row_lds_budget, devices=devices)
add_function_test(TestAtomic, "test_hip_fp32_lane_column_atomic", test_hip_fp32_lane_column_atomic, devices=devices)
add_function_test(TestAtomic, "test_hip_predicted_row_atomic", test_hip_predicted_row_atomic, devices=devices)
add_function_test(TestAtomic, "test_atomic_int", test_atomic_int, devices=devices)
add_function_test(TestAtomic, "test_atomic_float", test_atomic_float, devices=devices)
add_function_test(TestAtomic, "test_atomic_double", test_atomic_double, devices=devices)
add_function_test(TestAtomic, "test_atomic_add_half_neighbors", test_atomic_add_half_neighbors, devices=devices)
add_function_test(
    TestAtomic,
    "test_hip_local_fp32_predecessors",
    test_hip_local_fp32_predecessors,
    devices=[d for d in devices if d.is_hip],
)
add_function_test(
    TestAtomic,
    "test_hip_local_fp32_2d_predecessors",
    test_hip_local_fp32_2d_predecessors,
    devices=[d for d in devices if d.is_hip],
)
add_function_test(
    TestAtomic,
    "test_hip_fp32_row_atomic",
    test_hip_fp32_row_atomic,
    devices=[d for d in devices if d.is_hip],
)
add_function_test(
    TestAtomic,
    "test_hip_fp32_distinct_row_atomic",
    test_hip_fp32_distinct_row_atomic,
    devices=[d for d in devices if d.is_hip],
)
add_function_test(
    TestAtomic, "test_hip_fp32_indirect_column_atomic", test_hip_fp32_indirect_column_atomic,
    devices=[d for d in devices if d.is_hip],
)
add_function_test(
    TestAtomic,
    "test_hip_fp32_grouped_row_exceptional",
    test_hip_fp32_grouped_row_exceptional,
    devices=[d for d in devices if d.is_hip and d.arch_str.split(":")[0] == "gfx1201"],
)
for dtype in (wp.float32, wp.float64):
    add_function_test(
        TestAtomic,
        f"test_hip_uniform_atomic_rounding_{dtype.__name__}",
        test_hip_uniform_atomic_rounding,
        devices=[d for d in devices if d.is_hip],
        dtype=dtype,
    )

add_function_test(TestAtomic, "test_spatial_atomic_rounding", test_spatial_atomic_rounding, devices=devices)
add_function_test(TestAtomic, "test_atomic_vec2", test_atomic_vec2, devices=devices)
add_function_test(TestAtomic, "test_atomic_vec3", test_atomic_vec3, devices=devices)
add_function_test(TestAtomic, "test_atomic_vec4", test_atomic_vec4, devices=devices)
add_function_test(TestAtomic, "test_atomic_mat22", test_atomic_mat22, devices=devices)
add_function_test(TestAtomic, "test_atomic_mat33", test_atomic_mat33, devices=devices)
add_function_test(TestAtomic, "test_atomic_mat44", test_atomic_mat44, devices=devices)
add_function_test(TestAtomic, "test_atomic_return_int", test_atomic_return_int, devices=devices)
add_function_test(TestAtomic, "test_atomic_return_long", test_atomic_return_long, devices=devices)
add_function_test(TestAtomic, "test_atomic_return_float", test_atomic_return_float, devices=devices)
add_function_test(TestAtomic, "test_atomic_return_double", test_atomic_return_double, devices=devices)

for dtype in (
    wp.int32,
    wp.uint32,
    wp.int64,
    wp.uint64,
    wp.float16,
    wp.bfloat16,
    wp.float32,
    wp.float64,
    wp.vec3i,
    wp.vec3ui,
    wp.vec3l,
    wp.vec3ul,
    wp.vec3h,
    wp.vec3f,
    wp.vec3d,
):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)
    # CUDA bfloat16 requires compute capability 8.0.
    dtype_devices = [d for d in devices if not d.is_cuda or d.is_hip or d.arch >= 80] if scalar_type is wp.bfloat16 else devices

    add_function_test(
        TestAtomic,
        f"test_atomic_add_supported_dtypes_{dtype.__name__}",
        test_atomic_add_supported_dtypes,
        devices=dtype_devices,
        # bfloat16 .numpy() emits a UserWarning about raw uint16 representation
        check_output=scalar_type is not wp.bfloat16,
        dtype=dtype,
    )

    if scalar_type is not wp.float16:
        add_function_test(
            TestAtomic,
            f"test_atomic_min_supported_dtypes_{dtype.__name__}",
            test_atomic_min_supported_dtypes,
            devices=dtype_devices,
            check_output=scalar_type is not wp.bfloat16,
            dtype=dtype,
        )
        add_function_test(
            TestAtomic,
            f"test_atomic_max_supported_dtypes_{dtype.__name__}",
            test_atomic_max_supported_dtypes,
            devices=dtype_devices,
            check_output=scalar_type is not wp.bfloat16,
            dtype=dtype,
        )


for dtype in (
    wp.int8,
    wp.uint8,
    wp.int16,
    wp.uint16,
    wp.float16,
    wp.vec3b,
    wp.vec3ub,
    wp.vec3s,
    wp.vec3us,
    wp.vec3h,
):
    scalar_type = getattr(dtype, "_wp_scalar_type_", dtype)

    if scalar_type is not wp.float16:
        add_function_test(
            TestAtomic,
            f"test_atomic_add_unsupported_dtypes_{dtype.__name__}",
            test_atomic_add_unsupported_dtypes,
            devices=devices,
            dtype=dtype,
        )

    add_function_test(
        TestAtomic,
        f"test_atomic_min_unsupported_dtypes_{dtype.__name__}",
        test_atomic_min_unsupported_dtypes,
        devices=devices,
        dtype=dtype,
    )

    add_function_test(
        TestAtomic,
        f"test_atomic_max_unsupported_dtypes_{dtype.__name__}",
        test_atomic_max_unsupported_dtypes,
        devices=devices,
        dtype=dtype,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
