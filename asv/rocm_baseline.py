# SPDX-License-Identifier: Apache-2.0
"""Measure Warp launch, copy and clear through the public API on a selected device.

Run the same script under each Warp installation, e.g. with
`python asv/rocm_baseline.py --device cuda:0`. Pass `--device cpu` for a CPU
reference. The final stdout line is JSON. Times include Python dispatch and
device synchronization at batch boundaries. Verification uses exact FP32 inputs.
"""

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import time

import numpy as np

import warp as wp


@wp.kernel
def saxpy(x: wp.array[float], y: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = 2.0 * x[i] + y[i]


def gpu_status():
    if not shutil.which("rocm-smi"):
        return None
    try:
        result = subprocess.run(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, OSError) as exc:
        return str(exc)


def measure(device, n, repeat, samples):
    i = np.arange(n)
    x = (i % 128 + 1).astype(np.float32)
    y = (i % 31 + 1).astype(np.float32)
    a, b = (wp.array(data, device=device) for data in (x, y))
    out = wp.empty_like(a)
    results = []
    operations = (
        ("saxpy", lambda: wp.launch(saxpy, dim=n, inputs=[a, b, out], block_dim=256, device=device), 2 * x + y),
        ("d2d" if not device.is_cpu else "copy", lambda: wp.copy(out, a), x),
        ("zero", out.zero_, np.zeros_like(x)),
    )
    for name, enqueue, expected in operations:
        enqueue()
        timings = []
        for _ in range(samples):
            out.fill_(-1.0)
            wp.synchronize_device(device)
            start = time.perf_counter_ns()
            for _ in range(repeat):
                enqueue()
            wp.synchronize_device(device)
            timings.append((time.perf_counter_ns() - start) / (repeat * 1000))
            np.testing.assert_array_equal(out.numpy(), expected)
        results.append(
            {"operation": name, "elements": n, "median_us": statistics.median(timings), "samples_us": timings}
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 65536, 1048576])
    parser.add_argument("--repeat", type=int, default=32)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if min(*args.sizes, args.repeat, args.samples) < 1:
        parser.error("sizes, repeat and samples must be positive")
    device = wp.get_device(args.device)
    report = {
        "warp_version": wp.__version__,
        "warp_path": wp.__file__,
        "host": platform.node(),
        "device": str(device),
        "device_name": device.name,
        "architecture": getattr(device, "arch_name", None) or getattr(device, "arch_str", None) or device.arch,
        "repeat": args.repeat,
        "gpu_status_before": None if device.is_cpu else gpu_status(),
        "results": [],
    }
    for size in args.sizes:
        report["results"].extend(measure(device, size, args.repeat, args.samples))
    report["gpu_status_after"] = None if device.is_cpu else gpu_status()
    print(json.dumps(report))
