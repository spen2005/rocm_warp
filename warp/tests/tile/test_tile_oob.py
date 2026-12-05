# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import signal
import sys
import unittest

import warp as wp
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices, run_python_subprocess

# The OOB bounds checks only fire in debug mode, so compile this whole module
# in debug. Subprocesses then amortize compilation through the normal kernel cache.
wp.set_module_options({"mode": "debug"})


def _run_in_subprocess(func_name: str, device, timeout: int = 60):
    result = run_python_subprocess(
        "import sys; import warp.tests.tile.test_tile_oob as mod; getattr(mod, sys.argv[1])(sys.argv[2])",
        func_name,
        str(device),
        timeout=timeout,
        hide_gpu=str(device) == "cpu",
    )
    return result.returncode, result.stdout, result.stderr


def _assert_aborted(test_case, returncode):
    if sys.platform == "win32":
        test_case.assertNotEqual(returncode, 0)
    else:
        test_case.assertIn(returncode, [-signal.SIGABRT, -signal.SIGILL, -signal.SIGTRAP])


@wp.kernel
def shared_tile_oob_kernel(out: wp.array[int]):
    i = wp.tid()

    t = wp.tile_zeros(shape=1, dtype=int, storage="shared")
    out[0] = wp.tile_extract(t, i)


@wp.kernel
def shared_tile_oob_tiled_kernel(out: wp.array[int]):
    _, lane = wp.tid()

    t = wp.tile_zeros(shape=1, dtype=int, storage="shared")
    out[0] = wp.tile_extract(t, lane)


@wp.kernel
def shared_tile_negative_oob_kernel(out: wp.array[int]):
    t = wp.tile_zeros(shape=1, dtype=int, storage="shared")
    out[0] = wp.tile_extract(t, -1)


@wp.kernel
def shared_tile_2d_oob_kernel(out: wp.array[int]):
    t = wp.tile_zeros(shape=(2, 2), dtype=int, storage="shared")
    out[0] = wp.tile_extract(t, 0, 2)


# Public wp.tile_extract() retags tile arguments to shared storage during type
# resolution, so use a native snippet to exercise register layout bounds directly.
@wp.func_native(
    """
    auto val = tile_extract(t, i);
    out[0] = val;
    """
)
def native_register_tile_extract(t: wp.tile[int, 1], i: int, out: wp.array[int]): ...


@wp.kernel
def register_tile_oob_kernel(out: wp.array[int]):
    i = wp.tid()

    t = wp.tile_zeros(shape=1, dtype=int, storage="register")
    native_register_tile_extract(t, i, out)


def _trigger_shared_tile_oob(device):
    wp.config.log_level = wp.LOG_WARNING

    with wp.ScopedDevice(device):
        wp.launch(shared_tile_oob_kernel, dim=2, inputs=[wp.zeros(1, dtype=int, device=device)], device=device)


def _trigger_shared_tile_oob_cuda(device):
    wp.config.log_level = wp.LOG_WARNING

    with wp.ScopedDevice(device):
        out = wp.zeros(1, dtype=int, device=device)
        wp.launch_tiled(shared_tile_oob_tiled_kernel, dim=[1], inputs=[out], block_dim=2, device=device)
        wp.synchronize_device(device)


def _trigger_shared_tile_negative_oob(device):
    wp.config.log_level = wp.LOG_WARNING

    with wp.ScopedDevice(device):
        wp.launch(shared_tile_negative_oob_kernel, dim=1, inputs=[wp.zeros(1, dtype=int, device=device)], device=device)


def _trigger_shared_tile_2d_oob(device):
    wp.config.log_level = wp.LOG_WARNING

    with wp.ScopedDevice(device):
        wp.launch(shared_tile_2d_oob_kernel, dim=1, inputs=[wp.zeros(1, dtype=int, device=device)], device=device)


def _trigger_register_tile_oob(device):
    wp.config.log_level = wp.LOG_WARNING

    with wp.ScopedDevice(device):
        wp.launch(register_tile_oob_kernel, dim=2, inputs=[wp.zeros(1, dtype=int, device=device)], device=device)


@unittest.skipIf(
    sys.platform == "win32",
    "The CUDA device-side assert can trigger a kernel bugcheck on Windows release-qualification systems.",
)
def test_cuda_shared_tile_oob_reports_tile_index(test, device):
    # Warp reports this CUDA error as output in the subprocess, so assert
    # on the diagnostic text instead of the process exit status. Allow extra
    # time because the device assert leaves the CUDA context unusable, and
    # synchronization or teardown can be delayed on a loaded CI runner.
    _returncode, stdout, stderr = _run_in_subprocess("_trigger_shared_tile_oob_cuda", device, timeout=120)

    output = stdout + stderr
    test.assertRegex(output, r"Warp tile index out of bounds in shared tile")
    test.assertRegex(output, r"coordinate dimension 0 has index 1, outside valid range \[0, 1\)")
    test.assertRegex(output, r"device-side assert triggered|HSA_STATUS_ERROR_EXCEPTION|unspecified launch failure")


def _observe_negative_tile_fault_during_copy(device):
    with wp.ScopedDevice(device):
        out = wp.zeros(1, dtype=int, device=device)
        host = wp.empty(1, dtype=int, device="cpu", pinned=True)
        stream = wp.get_stream(device)
        wp.launch(shared_tile_negative_oob_kernel, dim=1, inputs=[out], stream=stream)
        # Wait for the trap without draining the debug record through a Python
        # synchronization API. The next public copy must report its own error.
        if wp.get_device(device).runtime.core.wp_cuda_stream_synchronize(stream.cuda_stream):
            raise AssertionError("Expected the negative tile index to fault the stream")
        print("Before failing copy", file=sys.stderr, flush=True)
        try:
            wp.copy(host, out, stream=stream)
        finally:
            print("After failing copy", file=sys.stderr, flush=True)


def test_hip_copy_reports_pending_negative_tile_fault(test, device):
    code, _stdout, stderr = _run_in_subprocess("_observe_negative_tile_fault_during_copy", device, timeout=120)
    test.assertNotEqual(code, 0)
    during_copy = stderr.partition("Before failing copy")[2].partition("After failing copy")[0]
    test.assertRegex(during_copy, r"coordinate dimension 0 has index -1, outside valid range \[0, 1\)")
    test.assertIn("Warp copy error:", stderr)


def test_valid_debug_tile_in_capture(test, device):
    # The first load of a debug module can occur during capture. Its error
    # reporting state must be ready on other streams before replay.
    with wp.ScopedDevice(device):
        output = wp.full(1, -1, dtype=int)
        with wp.ScopedCapture(force_module_load=False) as capture:
            wp.launch_tiled(shared_tile_oob_tiled_kernel, dim=[1], inputs=[output], block_dim=1)
        stream = wp.Stream(device)
        stream.wait_stream(wp.get_stream(device))
        wp.capture_launch(capture.graph, stream=stream)
        wp.synchronize_stream(stream)
        test.assertEqual(output.numpy().tolist(), [0])


# The CPU OOB checks abort the process, so run them as fixed-device tests
# against "cpu" rather than parameterizing over all test devices.
class TestTileOOB(unittest.TestCase):
    def test_shared_tile_oob_reports_tile_index(self):
        returncode, stdout, stderr = _run_in_subprocess("_trigger_shared_tile_oob", "cpu")
        _assert_aborted(self, returncode)

        output = stdout + stderr
        self.assertRegex(output, r"Warp tile index out of bounds in shared tile")
        self.assertRegex(output, r"coordinate dimension 0 has index 1, outside valid range \[0, 1\)")

    def test_shared_tile_negative_oob_reports_tile_index(self):
        returncode, stdout, stderr = _run_in_subprocess("_trigger_shared_tile_negative_oob", "cpu")
        _assert_aborted(self, returncode)

        output = stdout + stderr
        self.assertRegex(output, r"Warp tile index out of bounds in shared tile")
        self.assertRegex(output, r"coordinate dimension 0 has index -1, outside valid range \[0, 1\)")

    def test_register_tile_oob_reports_tile_index(self):
        returncode, stdout, stderr = _run_in_subprocess("_trigger_register_tile_oob", "cpu")
        _assert_aborted(self, returncode)

        output = stdout + stderr
        self.assertRegex(output, r"Warp tile index out of bounds in register tile")
        self.assertRegex(output, r"coordinate dimension 0 has index 1, outside valid range \[0, 1\)")

    def test_shared_tile_2d_oob_reports_dimension(self):
        returncode, stdout, stderr = _run_in_subprocess("_trigger_shared_tile_2d_oob", "cpu")
        _assert_aborted(self, returncode)

        output = stdout + stderr
        self.assertRegex(output, r"Warp tile index out of bounds in shared tile")
        self.assertRegex(output, r"coordinate dimension 1 has index 2, outside valid range \[0, 2\)")


cuda_devices = get_cuda_test_devices()

add_function_test(
    TestTileOOB,
    "test_cuda_shared_tile_oob_reports_tile_index",
    test_cuda_shared_tile_oob_reports_tile_index,
    devices=cuda_devices,
)

add_function_test(TestTileOOB, "test_valid_debug_tile_in_capture", test_valid_debug_tile_in_capture, devices=cuda_devices)


add_function_test(
    TestTileOOB,
    "test_hip_copy_reports_pending_negative_tile_fault",
    test_hip_copy_reports_pending_negative_tile_fault,
    devices=[device for device in cuda_devices if device.is_hip],
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
