# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *


@wp.kernel
def multiply_by_one_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 1.0


def launch_multiply_by_one(array: wp.array[wp.float32]):
    wp.launch(multiply_by_one_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_two_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 2.0


def launch_multiply_by_two(array: wp.array[wp.float32]):
    wp.launch(multiply_by_two_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_two_kernel_limited(array: wp.array[wp.float32], condition: wp.array[wp.int32], limit: float):
    tid = wp.tid()
    array[tid] = array[tid] * 2.0

    # set termination condition if limit exceeded
    if array[tid] > limit:
        condition[0] = 0


def launch_multiply_by_two_until_limit(array: wp.array[wp.float32], cond: wp.array[wp.int32], limit: float):
    wp.launch(multiply_by_two_kernel_limited, dim=array.size, inputs=[array, cond, limit])


@wp.kernel
def multiply_by_three_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 3.0


def launch_multiply_by_three(array: wp.array[wp.float32]):
    wp.launch(multiply_by_three_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_five_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 5.0


def launch_multiply_by_five(array: wp.array[wp.float32]):
    wp.launch(multiply_by_five_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_seven_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 7.0


def launch_multiply_by_seven(array: wp.array[wp.float32]):
    wp.launch(multiply_by_seven_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_eleven_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 11.0


def launch_multiply_by_eleven(array: wp.array[wp.float32]):
    wp.launch(multiply_by_eleven_kernel, dim=array.size, inputs=[array])


@wp.kernel
def multiply_by_thirteen_kernel(array: wp.array[wp.float32]):
    tid = wp.tid()
    array[tid] = array[tid] * 13.0


def launch_multiply_by_thirteen(array: wp.array[wp.float32]):
    wp.launch(multiply_by_thirteen_kernel, dim=array.size, inputs=[array])


def launch_multiply_by_two_or_thirteen(array: wp.array[wp.float32], cond: wp.array[wp.int32]):
    wp.capture_if(
        cond,
        lambda: launch_multiply_by_two(array),
        lambda: launch_multiply_by_thirteen(array),
    )


def launch_multiply_by_three_or_eleven(array: wp.array[wp.float32], cond: wp.array[wp.int32]):
    wp.capture_if(
        cond,
        lambda: launch_multiply_by_three(array),
        lambda: launch_multiply_by_eleven(array),
    )


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                launch_multiply_by_two,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_pinned_copy(test, device):
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("Conditional graph nodes not supported")
        n = 129
        source = wp.zeros(n + 2, dtype=int, device="cpu", pinned=True)
        destination = wp.zeros(n + 4, dtype=int, device="cpu", pinned=True)
        temporary = wp.empty(n + 5, dtype=int)
        condition = wp.ones(1, dtype=int)

        def transfer():
            wp.copy(temporary, source, dest_offset=5, src_offset=2, count=n)
            wp.copy(destination, temporary, dest_offset=3, src_offset=5, count=n)

        with wp.ScopedCapture() as capture:
            wp.capture_if(condition, on_true=transfer)

        for value, enabled in ((7, True), (1, False), (-3, True)):
            data = np.arange(n, dtype=np.int32) + value
            source.numpy()[2:] = data
            destination.numpy()[:] = -1
            condition.fill_(int(enabled))
            wp.capture_launch(capture.graph)
            wp.synchronize_stream(wp.get_stream(device))
            expected = np.full(n + 4, -1, dtype=np.int32)
            if enabled:
                expected[3 : 3 + n] = data
            np.testing.assert_array_equal(destination.numpy(), expected)


def test_if_bulk_memory_nodes(test, device):
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("Conditional graph nodes not supported")
        count = 1024 * 1024 + 3
        data = np.arange(count + 4, dtype=np.uint8)
        source = wp.array(data, device="cpu", pinned=True)
        scratch = wp.empty(count + 4, dtype=wp.uint8)
        output = wp.full(count + 4, 19, dtype=wp.uint8, device="cpu", pinned=True)
        predicate = wp.ones(1, dtype=int)

        def transfer():
            wp.copy(scratch, source, dest_offset=1, src_offset=1, count=count)
            wp.copy(output, scratch, dest_offset=2, src_offset=1, count=count)
            scratch.zero_()

        with wp.ScopedCapture() as capture:
            wp.capture_if(predicate, transfer)
        wp.capture_launch(capture.graph)
        wp.synchronize_stream()
        expected = np.full(count + 4, 19, dtype=np.uint8)
        expected[2 : count + 2] = data[1 : count + 1]
        np.testing.assert_array_equal(output.numpy(), expected)
        np.testing.assert_array_equal(scratch.numpy(), np.zeros(count + 4, dtype=np.uint8))


def test_if_copy_with_offsets(test, device):
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("Conditional graph nodes not supported")
        source = wp.array(np.arange(10, dtype=np.int32))
        target = wp.full(9, -1, dtype=wp.int32)
        condition = wp.zeros(1, dtype=wp.int32)

        with wp.ScopedCapture() as capture:
            wp.capture_if(condition, lambda: wp.copy(target, source, dest_offset=2, src_offset=3, count=4))

        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(target.numpy(), [-1] * 9)
        condition.fill_(1)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(target.numpy(), [-1, -1, 3, 4, 5, 6, -1, -1, -1])


def test_hip_conditional_unregistered_capture(test, device):
    import ctypes

    runtime = wp._src.context.runtime
    if not device.is_hip or not runtime.core.wp_hip_graph_requires_managed_launch(None):
        test.skipTest("requires the stock HIP conditional event bridge")

    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("conditional graphs are unavailable on this HIP device")
        hip = ctypes.CDLL("libamdhip64.so")
        stream = wp.Stream(device)
        native_stream = ctypes.c_void_p(stream.cuda_stream)
        value = wp.zeros(1, dtype=wp.int32, device=device)
        predicate = ctypes.cast(value.ptr, ctypes.POINTER(ctypes.c_int))
        for kind in ("if", "while"):
            with test.subTest(kind=kind):
                body = ctypes.c_void_p()
                graph = ctypes.c_void_p()
                handle = ctypes.c_uint64()
                # Bypass Warp's registry, as a third-party native HIP consumer can.
                test.assertEqual(hip.hipStreamBeginCapture(native_stream, 1), 0)
                try:
                    args = (device.context, native_stream, 0, False, predicate, ctypes.byref(body))
                    if kind == "if":
                        inserted = runtime.core.wp_cuda_graph_insert_if_else(*args, None)
                    else:
                        inserted = runtime.core.wp_cuda_graph_insert_while(*args, ctypes.byref(handle))
                    diagnostic = runtime.get_error_string()
                finally:
                    test.assertEqual(hip.hipStreamEndCapture(native_stream, ctypes.byref(graph)), 0)
                    if graph.value:
                        test.addCleanup(hip.hipGraphDestroy, graph)
                test.assertFalse(inserted)
                test.assertIn("Warp-owned capture", diagnostic)
                test.assertIsNone(body.value)
                count = ctypes.c_size_t()
                test.assertEqual(hip.hipGraphGetNodes(graph, None, ctypes.byref(count)), 0)
                test.assertEqual(count.value, 0)


def test_hip_conditional_pending_input(test, device):
    """Release a graph with a future native input and enqueue its consumer immediately."""
    import ctypes
    import threading

    if not device.is_hip or not wp._src.context.runtime.core.wp_hip_graph_requires_managed_launch(None):
        test.skipTest("requires the stock HIP conditional event bridge")
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("conditional graphs are unavailable on this HIP device")
        stream = wp.Stream(device)
        peer = wp.Stream(device)
        pending = wp.Event(device, interprocess=True)
        hip = ctypes.CDLL("libamdhip64.so")
        # A separate physical producer remains runnable when the caller's hardware queue is gated.
        mask = ctypes.c_uint32(0xFFFFFFFF)
        producer = ctypes.c_void_p()
        test.assertEqual(hip.hipExtStreamCreateWithCUMask(ctypes.byref(producer), 1, ctypes.byref(mask)), 0)
        test.addCleanup(hip.hipStreamDestroy, producer)
        exported = (ctypes.c_ubyte * 64)()
        native_event = ctypes.c_void_p(pending.cuda_event)
        test.assertEqual(hip.hipIpcGetEventHandle(ctypes.byref(exported), native_event), 0)
        value = wp.full(1, 3.0)
        observed = wp.empty_like(value)
        condition = wp.ones(1, dtype=int)
        with wp.ScopedCapture() as capture:
            wp.capture_if(condition, lambda: launch_multiply_by_two(value))
        with test.assertRaisesRegex(RuntimeError, "wp.capture_launch"):
            _ = capture.graph.graph
        wp.synchronize_device(device)

        released = threading.Event()

        def release_input():
            released.set()
            hip.hipEventRecord(native_event, producer)

        watchdog = threading.Timer(5.0, release_input)
        stream.wait_event(pending)
        watchdog.start()
        try:
            wp.capture_launch(capture.graph, stream=stream)
            peer.wait_event(stream.record_event())
            wp.copy(observed, value, stream=peer)
            tail = peer.record_event()
            del capture
            test.assertFalse(released.is_set())
            test.assertFalse(tail.is_complete)
        finally:
            watchdog.cancel()
            watchdog.join()
            if not released.is_set():
                release_input()
        wp.synchronize_event(tail)
        np.testing.assert_array_equal(observed.numpy(), [6.0])


def test_release_conditional_after_launch(test, device):
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("Conditional graph nodes not supported")
        values = wp.ones(1024, dtype=wp.float32)
        predicate = wp.ones(1, dtype=wp.int32)
        for _ in range(4):
            with wp.ScopedCapture() as capture:
                wp.capture_if(predicate, launch_multiply_by_two, array=values)
            wp.capture_launch(capture.graph)
            del capture
        np.testing.assert_array_equal(values.numpy(), np.full(1024, 16.0, dtype=np.float32))


def test_if_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture if branch graph
        with wp.ScopedCapture(force_module_load=False) as if_capture:
            launch_multiply_by_two(array)

        # capture main graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                if_capture.graph,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_if(
                condition,
                launch_multiply_by_two,
                array=array,
            )

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_native_scan(test, device):
    with wp.ScopedDevice(device):
        count = 4096
        predicate = wp.zeros(1, dtype=int)
        source = wp.ones(count, dtype=int)
        output = wp.zeros_like(source)
        size = wp.utils.array_scan_temp_storage_size(count, wp.int32, device)
        scratch = wp.empty(max(1, size), dtype=wp.uint8)
        with wp.ScopedCapture() as capture:
            wp.capture_if(predicate, lambda: wp.utils.array_scan(source, output, temp_storage=scratch))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(output.numpy(), np.zeros(count, dtype=np.int32))
        predicate.fill_(1)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(output.numpy(), np.arange(1, count + 1, dtype=np.int32))


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_with_subgraph(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture if branch graph
            with wp.ScopedCapture(force_module_load=False) as if_capture:
                launch_multiply_by_two(array)

            wp.capture_if(
                condition,
                if_capture.graph,
            )

            if cond == 0:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_else_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                launch_multiply_by_two,
                launch_multiply_by_three,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_else_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        with wp.ScopedCapture(force_module_load=False) as capture_true:
            launch_multiply_by_two(array)

        with wp.ScopedCapture(force_module_load=False) as capture_false:
            launch_multiply_by_three(array)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                capture_true.graph,
                capture_false.graph,
                array=array,
            )

            launch_multiply_by_one(array)

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_if_else_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_if(
                condition,
                launch_multiply_by_two,
                launch_multiply_by_three,
                array=array,
            )

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_if_else_with_subgraph(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture if-true branch graph
            with wp.ScopedCapture(force_module_load=False) as if_true_capture:
                launch_multiply_by_two(array)
            if_true_graph = if_true_capture.graph

            # capture if-false branch graph
            with wp.ScopedCapture(force_module_load=False) as if_false_capture:
                launch_multiply_by_three(array)
            if_false_graph = if_false_capture.graph

            wp.capture_if(
                condition,
                if_true_graph,
                if_false_graph,
            )

            if cond == 0:
                expected = np.array([3.0, 6.0, 9.0, 12.0], dtype=np.float32)
            else:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_else_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                on_false=launch_multiply_by_two,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_else_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture subgraph for multiply by two
        with wp.ScopedCapture(force_module_load=False) as multiply_capture:
            launch_multiply_by_two(array=array)
        multiply_graph = multiply_capture.graph

        # capture main graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_if(
                condition,
                on_false=multiply_graph,
                array=array,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_else_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_if(
                condition,
                on_false=launch_multiply_by_two,
                array=array,
            )

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_else_with_subgraph(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture else branch graph
            with wp.ScopedCapture(force_module_load=False) as else_capture:
                launch_multiply_by_two(array)
            else_graph = else_capture.graph

            wp.capture_if(
                condition,
                on_false=else_graph,
            )

            if cond == 0:
                expected = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            else:
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_independent_conditional_graphs(test, device):
    @wp.kernel(module="unique")
    def add_one(total: wp.array[int]):
        wp.atomic_add(total, 0, 1)

    with wp.ScopedDevice(device):
        enabled = wp.ones(1, dtype=int)
        total = wp.zeros(1, dtype=int)
        streams = [wp.Stream(device), wp.Stream(device)]
        wp.load_module(module=add_one.module, device=device)
        wp.synchronize_device(device)

        graphs = []
        for _ in streams:
            with wp.ScopedCapture(force_module_load=False) as capture:
                wp.capture_if(enabled, lambda: wp.launch(add_one, 1024, [total]))
            graphs.append(capture.graph)

        for _ in range(32):
            for graph, stream in zip(graphs, streams, strict=True):
                wp.capture_launch(graph, stream=stream)
        wp.synchronize_device(device)
        test.assertEqual(total.numpy()[0], 65536)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_conditional_dispatch_order(test, device):
    @wp.kernel(module="unique")
    def advance(value: wp.array[int], errors: wp.array[int], expected: int):
        if value[0] != expected:
            errors[0] += 1
        value[0] = expected + 1

    with wp.ScopedDevice(device):
        enabled = wp.ones(1, dtype=int)
        source = wp.zeros(1, dtype=int)
        copied = wp.zeros(1, dtype=int)
        errors = wp.zeros(1, dtype=int)
        wp.load_module(module=advance.module, device=device)

        def body():
            # Cross a 64-packet device queue boundary before the memory node.
            for index in range(70):
                wp.launch(advance, 1, [source, errors, index])
            wp.copy(copied, source)
            wp.capture_if(enabled, lambda: wp.launch(advance, 1, [copied, errors, 70]))
            for index in range(71, 142):
                wp.launch(advance, 1, [copied, errors, index])

        with wp.ScopedCapture() as capture:
            wp.capture_if(enabled, body)
        for _ in range(2):
            source.zero_()
            wp.capture_launch(capture.graph)
            test.assertEqual(copied.numpy()[0], 142)
        test.assertEqual(errors.numpy()[0], 0)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_replay_across_streams(test, device):
    @wp.kernel(module="unique")
    def update(trips: wp.array[int], counts: wp.array[int]):
        i = wp.tid()
        counts[i] += 1
        if i == 0:
            trips[0] -= 1

    with wp.ScopedDevice(device):
        streams = [wp.Stream(device), wp.Stream(device)]
        start = wp.array([4], dtype=int)
        trips = wp.empty_like(start)
        counts = wp.zeros(1024, dtype=int)
        observed = wp.empty_like(counts)
        wp.load_module(module=update.module, device=device)
        wp.synchronize_device(device)
        with wp.ScopedCapture() as capture:
            wp.copy(trips, start)
            wp.capture_while(trips, lambda: wp.launch(update, counts.size, [trips, counts]))
            wp.copy(observed, counts)

        for i in range(96):
            wp.capture_launch(capture.graph, stream=streams[i % 2])
        wp.synchronize_device(device)
        np.testing.assert_array_equal(observed.numpy(), np.full(1024, 384))
        test.assertEqual(trips.numpy()[0], 0)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                condition,
                launch_multiply_by_two_until_limit,
                array=array,
                cond=condition,
                limit=1000,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@wp.kernel
def prepare_queued_loop(sequence: wp.array[int], condition: wp.array[int]):
    condition[0] = sequence[0] % 4


@wp.kernel
def run_queued_iteration(condition: wp.array[int], total: wp.array[int]):
    condition[0] -= 1
    total[0] += 1


@wp.kernel
def finish_queued_loop(sequence: wp.array[int], total: wp.array[int], results: wp.array[int]):
    results[sequence[0]] = total[0]
    sequence[0] += 1


def test_condition_first_element(test, device):
    with wp.ScopedDevice(device):
        condition = wp.array([0, 1], dtype=int)
        calls = []
        wp.capture_if(condition, lambda: calls.append(1), lambda: calls.append(0))
        wp.capture_while(condition, lambda: test.fail("Read the wrong predicate"))
        test.assertEqual(calls, [0])

        empty = wp.empty(0, dtype=int)
        with test.assertRaisesRegex(ValueError, "at least one element"):
            wp.capture_if(empty, lambda: None)
        with test.assertRaisesRegex(ValueError, "at least one element"):
            wp.capture_while(empty, lambda: None)


def test_while_pending_fill(test, device):
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("Conditional graph nodes not supported")

        condition = wp.zeros(1, dtype=int)
        total = wp.zeros(1, dtype=int)
        wp.load_module(device=device)
        with wp.ScopedCapture(force_module_load=False) as branch:
            condition.fill_(1)
            wp.capture_if(condition, lambda: wp.launch(run_queued_iteration, 1, inputs=[condition, total]))
        wp.capture_launch(branch.graph)
        test.assertEqual(condition.numpy()[0], 0)
        test.assertEqual(total.numpy()[0], 1)
        total.zero_()

        for batched in (False, True):
            with wp.ScopedCapture(force_module_load=False) as capture:
                if batched:
                    total.zero_()
                condition.fill_(3)
                wp.capture_while(condition, lambda: wp.launch(run_queued_iteration, 1, inputs=[condition, total]))

            for i in range(2):
                wp.capture_launch(capture.graph)
                test.assertEqual(condition.numpy()[0], 0)
                test.assertEqual(total.numpy()[0], 3 if batched else 3 * (i + 1))


def test_queued_while_capture(test, device):
    with wp.ScopedDevice(device):
        if not wp.is_conditional_graph_supported():
            test.skipTest("Conditional graph nodes not supported")

        count = 32
        sequence = wp.zeros(1, dtype=int)
        condition = wp.zeros(1, dtype=int)
        total = wp.zeros(1, dtype=int)
        results = wp.full(count, -1, dtype=int)
        wp.load_module(device=device)

        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.launch(prepare_queued_loop, 1, inputs=[sequence, condition])
            wp.capture_while(condition, lambda: wp.launch(run_queued_iteration, 1, inputs=[condition, total]))
            wp.launch(finish_queued_loop, 1, inputs=[sequence, total, results])

        # The suffix and the next replay must observe all iterations, even if the
        # host queues the entire sequence without inspecting intermediate results.
        for _ in range(count):
            wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(results.numpy(), np.cumsum(np.arange(count) % 4))


def test_while_capture_with_subgraph(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        array = wp.zeros(4, dtype=wp.float32)
        condition = wp.zeros(1, dtype=wp.int32)

        # preload module before graph capture
        wp.load_module(device=device)

        # capture subgraph for body of while loop
        with wp.ScopedCapture(force_module_load=False) as body_capture:
            launch_multiply_by_two_until_limit(array=array, cond=condition, limit=1000)

        # capture main graph with while node
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                condition,
                body_capture.graph,
                array=array,
                cond=condition,
                limit=1000,
            )

        # test different conditions
        for cond in [0, 1]:
            array.assign([1.0, 2.0, 3.0, 4.0])
            condition.assign([cond])

            wp.capture_launch(capture.graph)

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


def test_while_nocapture(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            wp.capture_while(
                condition,
                launch_multiply_by_two_until_limit,
                array=array,
                cond=condition,
                limit=1000,
            )

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_while_with_subgraph(test, device):
    with wp.ScopedDevice(device):
        # test different conditions
        for cond in [0, 1]:
            array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)
            condition = wp.array([cond], dtype=wp.int32)

            # capture body graph
            with wp.ScopedCapture(force_module_load=False) as body_capture:
                launch_multiply_by_two_until_limit(array=array, cond=condition, limit=1000)
            body_graph = body_capture.graph

            wp.capture_while(
                condition,
                body_graph,
            )

            # Check the output matches expected values
            if cond == 0:
                # No iterations executed since condition was false
                expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            else:
                # Multiple iterations until limit reached
                expected = np.array([256.0, 512.0, 768.0, 1024.0], dtype=np.float32)

            np.testing.assert_array_equal(array.numpy(), expected)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_complex_capture(test, device):
    assert device.is_cuda

    with wp.ScopedDevice(device):
        # data array
        array = wp.zeros(4, dtype=wp.float32)

        # condition arrays
        condition1 = wp.zeros(1, dtype=wp.int32)
        condition2 = wp.zeros(1, dtype=wp.int32)
        while_condition = wp.zeros(1, dtype=wp.int32)

        limit = 1000

        # preload module before graph capture
        wp.load_module(device=device)

        # capture graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(
                while_condition,
                launch_multiply_by_two_until_limit,
                array=array,
                cond=while_condition,
                limit=limit,
            )

            launch_multiply_by_seven(array)

            wp.capture_if(
                condition1,
                launch_multiply_by_two_or_thirteen,  # nested if-else
                launch_multiply_by_three_or_eleven,  # nested if-else
                array=array,
                cond=condition2,
            )

            launch_multiply_by_five(array)

        # test different conditions
        for cond1 in [0, 1]:
            for cond2 in [0, 1]:
                for while_cond in [0, 1]:
                    # reset data
                    array.assign([1.0, 2.0, 3.0, 4.0])

                    # set conditions
                    condition1.assign([cond1])
                    condition2.assign([cond2])
                    while_condition.assign([while_cond])

                    # launch the graph
                    wp.capture_launch(capture.graph)

                    # calculate expected values based on conditions
                    base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                    cond = while_cond
                    while cond != 0:
                        base = 2 * base
                        # set cond to zero if any value exceeds limit
                        if np.any(base > limit):
                            cond = 0

                    # multiply by 7
                    base *= 7.0

                    # apply nested conditions
                    if cond1:
                        if cond2:
                            base *= 2.0  # multiply by 2
                        else:
                            base *= 13.0  # multiply by 13
                    else:
                        if cond2:
                            base *= 3.0  # multiply by 3
                        else:
                            base *= 11.0  # multiply by 11

                    # multiply by 5
                    base *= 5.0

                    if not np.array_equal(array.numpy(), base):
                        # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                        np.testing.assert_array_equal(array.numpy(), base)


def test_complex_capture_with_subgraphs(test, device):
    if device.is_cuda and not wp.is_conditional_graph_supported():
        test.skipTest("Conditional graph nodes not supported")

    with wp.ScopedDevice(device):
        # data array
        array = wp.zeros(4, dtype=wp.float32)

        # condition arrays
        condition1 = wp.zeros(1, dtype=wp.int32)
        while_condition = wp.zeros(1, dtype=wp.int32)

        limit = 1000

        # preload module before graph capture
        wp.load_module(device=device)

        # capture subgraphs
        with wp.ScopedCapture(force_module_load=False) as while_capture:
            launch_multiply_by_two_until_limit(array, while_condition, limit)
        while_graph = while_capture.graph

        with wp.ScopedCapture(force_module_load=False) as if_true_capture:
            launch_multiply_by_two(array)
            launch_multiply_by_thirteen(array)
        if_true_graph = if_true_capture.graph

        with wp.ScopedCapture(force_module_load=False) as if_false_capture:
            launch_multiply_by_three(array)
            launch_multiply_by_eleven(array)
        if_false_graph = if_false_capture.graph

        # capture main graph
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.capture_while(while_condition, while_graph)

            launch_multiply_by_seven(array)

            wp.capture_if(condition1, if_true_graph, if_false_graph)

            launch_multiply_by_five(array)

        # test different conditions
        for cond1 in [0, 1]:
            for while_cond in [0, 1]:
                # reset data
                array.assign([1.0, 2.0, 3.0, 4.0])

                # set conditions
                condition1.assign([cond1])
                while_condition.assign([while_cond])

                # launch the graph
                wp.capture_launch(capture.graph)

                # calculate expected values based on conditions
                base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                cond = while_cond
                while cond != 0:
                    base = 2 * base
                    # set cond to zero if any value exceeds limit
                    if np.any(base > limit):
                        cond = 0

                # multiply by 7
                base *= 7.0

                # apply nested conditions
                if cond1:
                    base *= 2.0  # multiply by 2
                    base *= 13.0  # multiply by 13
                else:
                    base *= 3.0  # multiply by 3
                    base *= 11.0  # multiply by 11

                # multiply by 5
                base *= 5.0

                if not np.array_equal(array.numpy(), base):
                    # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                    np.testing.assert_array_equal(array.numpy(), base)


def test_complex_nocapture(test, device):
    with wp.ScopedDevice(device):
        limit = 1000

        # test different conditions
        for cond1 in [0, 1]:
            for cond2 in [0, 1]:
                for while_cond in [0, 1]:
                    # set data
                    array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)

                    # set conditions
                    condition1 = wp.array([cond1], dtype=wp.int32)
                    condition2 = wp.array([cond2], dtype=wp.int32)
                    while_condition = wp.array([while_cond], dtype=wp.int32)

                    wp.capture_while(
                        while_condition,
                        launch_multiply_by_two_until_limit,
                        array=array,
                        cond=while_condition,
                        limit=limit,
                    )

                    launch_multiply_by_seven(array)

                    wp.capture_if(
                        condition1,
                        launch_multiply_by_two_or_thirteen,  # nested if-else
                        launch_multiply_by_three_or_eleven,  # nested if-else
                        array=array,
                        cond=condition2,
                    )

                    launch_multiply_by_five(array)

                    # calculate expected values based on conditions
                    base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                    cond = while_cond
                    while cond != 0:
                        base = 2 * base
                        # set cond to zero if any value exceeds limit
                        if np.any(base > limit):
                            cond = 0

                    # multiply by 7
                    base *= 7.0

                    # apply nested conditions
                    if cond1:
                        if cond2:
                            base *= 2.0  # multiply by 2
                        else:
                            base *= 13.0  # multiply by 13
                    else:
                        if cond2:
                            base *= 3.0  # multiply by 3
                        else:
                            base *= 11.0  # multiply by 11

                    # multiply by 5
                    base *= 5.0

                    if not np.array_equal(array.numpy(), base):
                        # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                        np.testing.assert_array_equal(array.numpy(), base)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_complex_with_subgraphs(test, device):
    with wp.ScopedDevice(device):
        limit = 1000

        # test different conditions
        for cond1 in [0, 1]:
            for while_cond in [0, 1]:
                # set data
                array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32)

                # set conditions
                condition1 = wp.array([cond1], dtype=wp.int32)
                while_condition = wp.array([while_cond], dtype=wp.int32)

                # capture while loop body graph
                with wp.ScopedCapture(force_module_load=False) as while_body_capture:
                    launch_multiply_by_two_until_limit(array=array, cond=while_condition, limit=limit)
                while_body_graph = while_body_capture.graph

                # capture nested if-else true branch
                with wp.ScopedCapture(force_module_load=False) as if_true_capture:
                    launch_multiply_by_two(array=array)
                    launch_multiply_by_thirteen(array=array)
                if_true_graph = if_true_capture.graph

                # capture nested if-else false branch
                with wp.ScopedCapture(force_module_load=False) as if_false_capture:
                    launch_multiply_by_three(array=array)
                    launch_multiply_by_eleven(array=array)
                if_false_graph = if_false_capture.graph

                wp.capture_while(
                    while_condition,
                    while_body_graph,
                )

                launch_multiply_by_seven(array)

                wp.capture_if(
                    condition1,
                    if_true_graph,
                    if_false_graph,
                )

                launch_multiply_by_five(array)

                # calculate expected values based on conditions
                base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                cond = while_cond
                while cond != 0:
                    base = 2 * base
                    # set cond to zero if any value exceeds limit
                    if np.any(base > limit):
                        cond = 0

                # multiply by 7
                base *= 7.0

                # apply nested conditions
                if cond1:
                    base *= 2.0  # multiply by 2
                    base *= 13.0  # multiply by 13
                else:
                    base *= 3.0  # multiply by 3
                    base *= 11.0  # multiply by 11

                # multiply by 5
                base *= 5.0

                if not np.array_equal(array.numpy(), base):
                    # print(f"Conditions: while_cond={while_cond}, cond1={cond1}, cond2={cond2}, limit={limit}")
                    np.testing.assert_array_equal(array.numpy(), base)


def test_graph_debug_dot_print(test, device):
    """Test debug graph output in DOT format."""
    array = wp.array([1.0, 2.0, 3.0, 4.0], dtype=wp.float32, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        wp.launch(multiply_by_two_kernel, dim=array.size, inputs=[array], device=device)
        wp.launch(multiply_by_three_kernel, dim=array.size, inputs=[array], device=device)
        wp.launch(multiply_by_five_kernel, dim=array.size, inputs=[array], device=device)
        wp.launch(multiply_by_seven_kernel, dim=array.size, inputs=[array], device=device)

    with tempfile.TemporaryDirectory() as temp_dir:
        dot_path = os.path.join(temp_dir, "test_graph.dot")
        wp.capture_debug_dot_print(capture.graph, dot_path, verbose=True)
        with open(dot_path) as dot_file:
            dot = dot_file.read()

    test.assertTrue(dot.startswith("digraph"))
    test.assertRegex(dot, r"multiply_by_two_kernel_[0-9a-f]+_cuda_kernel_forward")
    test.assertRegex(dot, r"multiply_by_three_kernel_[0-9a-f]+_cuda_kernel_forward")
    test.assertRegex(dot, r"multiply_by_five_kernel_[0-9a-f]+_cuda_kernel_forward")
    test.assertRegex(dot, r"multiply_by_seven_kernel_[0-9a-f]+_cuda_kernel_forward")


# ================================================================================================================
# freeing parent-graph allocations during body capture
# ================================================================================================================


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_free_during_body_capture(test, device):
    """Test freeing a parent-graph allocation while a conditional body graph is being captured.

    Dropping the last reference to an array allocated in the parent graph while a
    conditional body graph is being captured must not add a free node to the body
    graph or latch a CUDA error. The allocation is retained for the lifetime of the
    graph instead.
    """
    with wp.ScopedDevice(device):
        # preload module before graph capture
        wp.load_module(device=device)

        for branch in ("on_true", "on_false", "while"):
            array = wp.zeros(4, dtype=wp.float32)
            condition = wp.zeros(1, dtype=wp.int32)
            holder = {}

            def if_body(holder=holder, array=array):
                launch_multiply_by_two(array)
                holder.pop("temp")  # drop the last reference during body capture

            def while_body(holder=holder, array=array, condition=condition):
                launch_multiply_by_two_until_limit(array, condition, 16.0)
                holder.pop("temp")  # drop the last reference during body capture

            stderr_capture = StdErrCapture()
            stderr_capture.begin()
            try:
                with wp.ScopedCapture(force_module_load=False) as capture:
                    # allocated in the parent graph, freed during body capture
                    holder["temp"] = wp.zeros(1024, dtype=wp.float32)
                    launch_multiply_by_one(holder["temp"])
                    if branch == "on_true":
                        wp.capture_if(condition, on_true=if_body)
                    elif branch == "on_false":
                        wp.capture_if(condition, on_false=if_body)
                    else:
                        wp.capture_while(condition, while_body=while_body)
            finally:
                output = stderr_capture.end()

            test.assertEqual(output, "", f"unexpected stderr output during capture ({branch}): {output}")

            # test different conditions
            for cond in [0, 1]:
                array.assign([1.0, 2.0, 3.0, 4.0])
                condition.assign([cond])

                wp.capture_launch(capture.graph)

                if branch == "on_true":
                    factor = 2.0 if cond else 1.0
                    expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) * factor
                elif branch == "on_false":
                    factor = 1.0 if cond else 2.0
                    expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) * factor
                else:
                    if cond:
                        # multiplied by two until an element exceeds the limit of 16
                        expected = np.array([8.0, 16.0, 24.0, 32.0], dtype=np.float32)
                    else:
                        expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

                np.testing.assert_array_equal(array.numpy(), expected)

            # a latched CUDA error would poison this non-contiguous clone
            src = wp.zeros((8, 8), dtype=wp.float32)
            clone = wp.clone(src[::2])
            wp.synchronize_device()
            test.assertEqual(clone.shape, (4, 8))


# ================================================================================================================
# test exceptions
# ================================================================================================================


# body graphs with allocations are not supported
def body_with_alloc():
    wp.zeros(10)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_if(test, device):
    with wp.ScopedDevice(device):
        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Conditional body graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_if(condition=cond, on_true=body_with_alloc)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_else(test, device):
    with wp.ScopedDevice(device):
        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Conditional body graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_if(condition=cond, on_false=body_with_alloc)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_while(test, device):
    with wp.ScopedDevice(device):
        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Conditional body graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_while(condition=cond, while_body=body_with_alloc)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_if_subgraph(test, device):
    with wp.ScopedDevice(device):
        # capture body subgraph
        with wp.ScopedCapture() as body_capture:
            body_with_alloc()

        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Child graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_if(condition=cond, on_true=body_capture.graph)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_else_subgraph(test, device):
    with wp.ScopedDevice(device):
        # capture body subgraph
        with wp.ScopedCapture() as body_capture:
            body_with_alloc()

        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Child graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_if(condition=cond, on_false=body_capture.graph)


@unittest.skipUnless(wp.is_conditional_graph_supported(), "Conditional graph nodes not supported")
def test_error_alloc_while_subgraph(test, device):
    with wp.ScopedDevice(device):
        # capture body subgraph
        with wp.ScopedCapture() as body_capture:
            body_with_alloc()

        cond = wp.ones(1, dtype=wp.int32)
        with (
            suppress_native_error_output(),
            test.assertRaisesRegex(
                RuntimeError, r"Child graph contains an unsupported operation \(memory allocation\)"
            ),
        ):
            with wp.ScopedCapture():
                wp.capture_while(condition=cond, while_body=body_capture.graph)


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()
cuda_devices_with_mempool = get_cuda_test_devices_with_mempool()
# Ordinary graph capture and conditional nodes have separate capability checks.
cuda_devices_with_graph_capture = [d for d in cuda_devices if d.supports_graph_capture]


class TestConditionalCaptures(unittest.TestCase):
    pass


# tests with graph capture
add_function_test(
    TestConditionalCaptures,
    "test_hip_conditional_unregistered_capture",
    test_hip_conditional_unregistered_capture,
    devices=cuda_devices,
    check_output=False,
)
add_function_test(
    TestConditionalCaptures, "test_hip_conditional_pending_input", test_hip_conditional_pending_input, devices=cuda_devices
)
add_function_test(TestConditionalCaptures, "test_if_capture", test_if_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures,
    "test_independent_conditional_graphs",
    test_independent_conditional_graphs,
    devices=cuda_devices,
)
add_function_test(
    TestConditionalCaptures, "test_conditional_dispatch_order", test_conditional_dispatch_order, devices=cuda_devices
)
add_function_test(TestConditionalCaptures, "test_if_native_scan", test_if_native_scan, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_release_conditional_after_launch", test_release_conditional_after_launch, devices=cuda_devices
)
add_function_test(TestConditionalCaptures, "test_if_pinned_copy", test_if_pinned_copy, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_if_bulk_memory_nodes", test_if_bulk_memory_nodes, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_if_copy_with_offsets", test_if_copy_with_offsets, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_if_capture_with_subgraph", test_if_capture_with_subgraph, devices=devices
)
add_function_test(TestConditionalCaptures, "test_if_else_capture", test_if_else_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures,
    "test_if_else_capture_with_subgraph",
    test_if_else_capture_with_subgraph,
    devices=devices,
)
add_function_test(TestConditionalCaptures, "test_else_capture", test_else_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_else_capture_with_subgraph", test_else_capture_with_subgraph, devices=devices
)
add_function_test(TestConditionalCaptures, "test_while_capture", test_while_capture, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_while_pending_fill", test_while_pending_fill, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_queued_while_capture", test_queued_while_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_while_capture_with_subgraph", test_while_capture_with_subgraph, devices=devices
)
add_function_test(TestConditionalCaptures, "test_complex_capture", test_complex_capture, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures,
    "test_complex_capture_with_subgraphs",
    test_complex_capture_with_subgraphs,
    devices=devices,
)


# tests without graph capture
add_function_test(TestConditionalCaptures, "test_condition_first_element", test_condition_first_element, devices=devices)
add_function_test(TestConditionalCaptures, "test_if_nocapture", test_if_nocapture, devices=devices)
add_function_test(TestConditionalCaptures, "test_if_with_subgraph", test_if_with_subgraph, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_if_else_nocapture", test_if_else_nocapture, devices=devices)
add_function_test(
    TestConditionalCaptures, "test_if_else_with_subgraph", test_if_else_with_subgraph, devices=cuda_devices
)
add_function_test(TestConditionalCaptures, "test_else_nocapture", test_else_nocapture, devices=devices)
add_function_test(TestConditionalCaptures, "test_else_with_subgraph", test_else_with_subgraph, devices=cuda_devices)
add_function_test(
    TestConditionalCaptures, "test_while_replay_across_streams", test_while_replay_across_streams, devices=cuda_devices
)
add_function_test(TestConditionalCaptures, "test_while_nocapture", test_while_nocapture, devices=devices)
add_function_test(TestConditionalCaptures, "test_while_with_subgraph", test_while_with_subgraph, devices=cuda_devices)
add_function_test(TestConditionalCaptures, "test_complex_nocapture", test_complex_nocapture, devices=devices)
add_function_test(
    TestConditionalCaptures,
    "test_complex_with_subgraphs",
    test_complex_with_subgraphs,
    devices=cuda_devices,
)


add_function_test(
    TestConditionalCaptures, "test_graph_debug_dot_print", test_graph_debug_dot_print, devices=cuda_devices_with_graph_capture
)

add_function_test(
    TestConditionalCaptures,
    "test_free_during_body_capture",
    test_free_during_body_capture,
    devices=cuda_devices_with_mempool,
)

add_function_test(
    TestConditionalCaptures, "test_error_alloc_if", test_error_alloc_if, devices=cuda_devices_with_mempool
)
add_function_test(
    TestConditionalCaptures, "test_error_alloc_else", test_error_alloc_else, devices=cuda_devices_with_mempool
)
add_function_test(
    TestConditionalCaptures, "test_error_alloc_while", test_error_alloc_while, devices=cuda_devices_with_mempool
)
add_function_test(
    TestConditionalCaptures,
    "test_error_alloc_if_subgraph",
    test_error_alloc_if_subgraph,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestConditionalCaptures,
    "test_error_alloc_else_subgraph",
    test_error_alloc_else_subgraph,
    devices=cuda_devices_with_mempool,
)
add_function_test(
    TestConditionalCaptures,
    "test_error_alloc_while_subgraph",
    test_error_alloc_while_subgraph,
    devices=cuda_devices_with_mempool,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
