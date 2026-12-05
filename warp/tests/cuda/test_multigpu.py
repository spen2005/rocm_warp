# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import subprocess
import sys
import time
import unittest

import numpy as np

import warp as wp
from warp._src.utils import check_p2p
from warp.tests.unittest_utils import *


@wp.kernel
def inc(a: wp.array[float]):
    tid = wp.tid()
    a[tid] = a[tid] + 1.0


@wp.kernel
def arange(start: int, step: int, a: wp.array[int]):
    tid = wp.tid()
    a[tid] = start + step * tid


def _check_gfx1036_dispatch(enabled):
    core = wp._src.context.runtime.core
    devices = wp.get_cuda_devices()
    case = unittest.TestCase()
    safe = [d for d in devices if enabled or d.arch_str.split(":")[0] != "gfx1036"]
    preferred = safe[0] if safe else wp.get_device("cpu")
    case.assertEqual(wp.get_preferred_device(), preferred)
    case.assertEqual(wp.is_cuda_available(), bool(safe))
    case.assertEqual(wp.get_device(), preferred)
    for device in devices:
        if enabled or device.arch_str.split(":")[0] != "gfx1036":
            out = wp.zeros(32, dtype=int, device=device)
            wp.launch(arange, dim=32, inputs=[123, 1, out], device=device)
            # The hardware loss occurs when the GPU idles before a later consumer.
            time.sleep(0.01)
            np.testing.assert_array_equal(out.numpy(), 123 + np.arange(32))
            with wp.ScopedCapture(device=device) as capture:
                wp.launch(arange, dim=32, inputs=[42, 1, out], device=device)
            wp.capture_launch(capture.graph)
            time.sleep(0.01)
            np.testing.assert_array_equal(out.numpy(), 42 + np.arange(32))
        else:
            case.assertIsNone(core.wp_cuda_device_get_primary_context(device.ordinal))
            case.assertIsNone(core.wp_cuda_context_create(device.ordinal))
            current = ctypes.c_int()
            case.assertEqual(core.hipGetDevice(ctypes.byref(current)), 0)
            case.assertEqual(core.hipSetDevice(device.ordinal), 0)
            try:
                case.assertIsNone(core.wp_cuda_context_get_current())
                case.assertIsNone(core.wp_alloc_device_default(None, 128, None))
            finally:
                case.assertEqual(core.hipSetDevice(current.value), 0)
            with case.assertRaisesRegex(RuntimeError, "AMD_OPT_FLUSH=0"):
                wp.zeros(32, dtype=int, device=device)


class TestMultiGPU(unittest.TestCase):
    def test_hip_gfx1036_dispatch_fences(self):
        devices = wp.get_cuda_devices()
        if sys.platform != "linux" or not any(d.is_hip and d.arch_str.split(":")[0] == "gfx1036" for d in devices):
            self.skipTest("Requires a Linux gfx1036 HIP device")
        if wp._src.context.runtime.driver_version_raw // 100000 not in (714, 717):
            self.skipTest("Requires an affected HIP runtime")

        visible = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
        identifiers = visible.split(",") if visible else [str(i) for i in range(len(devices))]
        order = sorted(range(len(devices)), key=lambda i: devices[i].arch_str.split(":")[0] != "gfx1036")
        if len(identifiers) == len(devices) and identifiers[order[0]].isdecimal():
            env = os.environ.copy()
            env.pop("AMD_OPT_FLUSH", None)
            env["HIP_VISIBLE_DEVICES"] = identifiers[order[0]]
            for preinitialized in (False, True):
                with self.subTest(automatic_default=True, preinitialized=preinitialized):
                    probe = (
                        "import ctypes; "
                        + ("assert ctypes.CDLL('libamdhip64.so.7').hipInit(0) == 0; " if preinitialized else "")
                        + "from warp.tests.cuda.test_multigpu import _check_gfx1036_dispatch; "
                        + f"_check_gfx1036_dispatch({not preinitialized}); "
                        + "libc = ctypes.CDLL(None); libc.getenv.restype = ctypes.c_char_p; "
                        + "assert libc.getenv(b'AMD_OPT_FLUSH') == b'0'"
                    )
                    result = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        for enabled in (False, True):
            with self.subTest(system_fences=enabled):
                env = os.environ.copy()
                env["AMD_OPT_FLUSH"] = "0"
                # Put a blocked GPU before usable GPUs in inventory when the host exposes both.
                if len(identifiers) == len(devices):
                    env["HIP_VISIBLE_DEVICES"] = ",".join(identifiers[i] for i in order)
                # HIP may already have initialized in another library with an earlier setting.
                # Both the launch environment and the environment seen by Warp agree here.
                probe = (
                    "import ctypes, os; "
                    f"os.environ['AMD_OPT_FLUSH'] = '{0 if enabled else 1}'; "
                    "assert ctypes.CDLL('libamdhip64.so.7').hipInit(0) == 0; "
                    "os.environ['AMD_OPT_FLUSH'] = '0'; "
                    "from warp.tests.cuda.test_multigpu import _check_gfx1036_dispatch; "
                    f"_check_gfx1036_dispatch({enabled})"
                )
                result = subprocess.run(
                    [sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    def test_multigpu_set_device(self):
        # save default device
        saved_device = wp.get_device()

        n = 32

        wp.set_device("cuda:0")
        a0 = wp.empty(n, dtype=int)
        wp.launch(arange, dim=a0.size, inputs=[0, 1, a0])

        wp.set_device("cuda:1")
        a1 = wp.empty(n, dtype=int)
        wp.launch(arange, dim=a1.size, inputs=[0, 1, a1])

        # restore default device
        wp.set_device(saved_device)

        assert a0.device == "cuda:0"
        assert a1.device == "cuda:1"

        expected = np.arange(n, dtype=int)

        assert_np_equal(a0.numpy(), expected)
        assert_np_equal(a1.numpy(), expected)

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    def test_multigpu_scoped_device(self):
        n = 32

        with wp.ScopedDevice("cuda:0"):
            a0 = wp.empty(n, dtype=int)
            wp.launch(arange, dim=a0.size, inputs=[0, 1, a0])

        with wp.ScopedDevice("cuda:1"):
            a1 = wp.empty(n, dtype=int)
            wp.launch(arange, dim=a1.size, inputs=[0, 1, a1])

        assert a0.device == "cuda:0"
        assert a1.device == "cuda:1"

        expected = np.arange(n, dtype=int)

        assert_np_equal(a0.numpy(), expected)
        assert_np_equal(a1.numpy(), expected)

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    def test_multigpu_pending_stream_writes(self):
        """Writes on independent producer streams survive a different device's synchronization."""
        consumer, producer = wp.get_cuda_devices()[:2]
        streams = [wp.Stream(producer), wp.Stream(producer)]
        with wp.ScopedDevice(consumer):
            consumer_array = wp.empty(32, dtype=int, device=consumer)
            wp.launch(arange, dim=consumer_array.size, inputs=[0, 1, consumer_array], device=consumer)
            with wp.ScopedDevice(producer):
                outputs = [wp.zeros(32, dtype=int, device=producer) for _ in streams]
                wp.synchronize_device(producer)
                for i, (array, stream) in enumerate(zip(outputs, streams, strict=True)):
                    wp.launch(arange, dim=array.size, inputs=[100 * i + 1, 1, array], stream=stream)
            np.testing.assert_array_equal(consumer_array.numpy(), np.arange(32))
            for i, (array, stream) in enumerate(zip(outputs, streams, strict=True)):
                wp.synchronize_stream(stream)
                np.testing.assert_array_equal(array.numpy(), 100 * i + 1 + np.arange(32))

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    def test_multigpu_nesting(self):
        initial_device = wp.get_device()
        initial_cuda_device = wp.get_cuda_device()

        with wp.ScopedDevice("cuda:1"):
            assert wp.get_device() == "cuda:1"
            assert wp.get_cuda_device() == "cuda:1"

            with wp.ScopedDevice("cuda:0"):
                assert wp.get_device() == "cuda:0"
                assert wp.get_cuda_device() == "cuda:0"

                with wp.ScopedDevice("cpu"):
                    assert wp.get_device() == "cpu"
                    assert wp.get_cuda_device() == "cuda:0"

                    wp.set_device("cuda:1")

                    assert wp.get_device() == "cuda:1"
                    assert wp.get_cuda_device() == "cuda:1"

                assert wp.get_device() == "cuda:0"
                assert wp.get_cuda_device() == "cuda:0"

            assert wp.get_device() == "cuda:1"
            assert wp.get_cuda_device() == "cuda:1"

        assert wp.get_device() == initial_device
        assert wp.get_cuda_device() == initial_cuda_device

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    @unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
    def test_multigpu_pingpong(self):
        n = 1024 * 1024

        a0 = wp.zeros(n, dtype=float, device="cuda:0")
        a1 = wp.zeros(n, dtype=float, device="cuda:1")

        iters = 10

        for _ in range(iters):
            wp.launch(inc, dim=a0.size, inputs=[a0], device=a0.device)
            wp.synchronize_device(a0.device)
            wp.copy(a1, a0)

            wp.launch(inc, dim=a1.size, inputs=[a1], device=a1.device)
            wp.synchronize_device(a1.device)
            wp.copy(a0, a1)

        expected = np.full(n, iters * 2, dtype=np.float32)

        assert_np_equal(a0.numpy(), expected)
        assert_np_equal(a1.numpy(), expected)

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    @unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
    def test_multigpu_pingpong_streams(self):
        n = 1024 * 1024

        a0 = wp.zeros(n, dtype=float, device="cuda:0")
        a1 = wp.zeros(n, dtype=float, device="cuda:1")

        stream0 = wp.get_stream("cuda:0")
        stream1 = wp.get_stream("cuda:1")

        iters = 10

        for _ in range(iters):
            wp.launch(inc, dim=a0.size, inputs=[a0], stream=stream0)
            stream1.wait_stream(stream0)
            wp.copy(a1, a0, stream=stream1)

            wp.launch(inc, dim=a1.size, inputs=[a1], stream=stream1)
            stream0.wait_stream(stream1)
            wp.copy(a0, a1, stream=stream0)

        expected = np.full(n, iters * 2, dtype=np.float32)

        assert_np_equal(a0.numpy(), expected)
        assert_np_equal(a1.numpy(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=False)
