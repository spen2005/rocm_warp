# SPDX-License-Identifier: Apache-2.0
"""Time volume allocation, FP32 stores and lookups on an exactly representable grid."""

import argparse
import json
import statistics
import time

import numpy as np

import warp as wp


@wp.kernel(enable_backward=False)
def store(volume: wp.uint64, side: int):
    i = wp.tid()
    wp.volume_store_f(volume, i // (side * side), (i // side) % side, i % side, float(i))


@wp.kernel(enable_backward=False)
def lookup(volume: wp.uint64, side: int, values: wp.array[float]):
    i = wp.tid()
    values[i] = wp.volume_lookup_f(volume, i // (side * side), (i // side) % side, i % side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    side = 64
    size = side**3
    values = wp.empty(size, dtype=float, device=device)
    expected = np.arange(size, dtype=np.float32)
    samples = {"allocate": [], "store": [], "lookup": []}
    for batch in range(8):
        wp.synchronize_device(device)
        start = time.perf_counter_ns()
        volume = wp.Volume.allocate([0] * 3, [side - 1] * 3, 1.0, bg_value=-1.0, device=device)
        wp.synchronize_device(device)
        if batch:
            samples["allocate"].append((time.perf_counter_ns() - start) / 1000)
        for name, kernel, inputs in (("store", store, [volume.id, side]), ("lookup", lookup, [volume.id, side, values])):
            command = wp.launch(kernel, size, inputs=inputs, device=device, record_cmd=True)
            start = time.perf_counter_ns()
            for _ in range(32):
                command.launch()
            wp.synchronize_device(device)
            if batch:
                samples[name].append((time.perf_counter_ns() - start) / 32000)
        np.testing.assert_array_equal(values.numpy(), expected)
        del volume
    print(json.dumps({
        "device": device.name, "warp": wp.__file__, "voxels": size, "samples_us": samples,
        "median_us": {k: statistics.median(v) for k, v in samples.items()},
    }))


if __name__ == "__main__":
    main()
