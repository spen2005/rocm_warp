# SPDX-License-Identifier: Apache-2.0
"""Check every texel-center result and time the six upstream ASV vector sampling workloads."""

import argparse
import json
import statistics
import time

import numpy as np
from benchmarks import texture as bench

import warp as wp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--replays", type=int, default=32, help="launches per timed batch and warmup batch")
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    device = wp.get_device(args.device)
    failed = False
    for sample in bench.TextureBaseVector.params:
        dim, channels = sample[:2], int(sample[-1])
        data = getattr(bench, f"_make_texture{dim}_data")(42, channels)
        expected = np.tile(data.reshape(-1, channels), (bench.NUM_QUERIES // (data.size // channels), 1))
        result = {"sample": sample, "device": device.name, "warp": wp.__version__}
        try:
            tex = getattr(bench, f"_make_texture{dim}")(data, device)
            output = wp.empty(bench.NUM_QUERIES, dtype=wp.vec2f if channels == 2 else wp.vec4f, device=device)
            cmd = wp.launch(
                getattr(bench, f"sample_texture{sample}"),
                bench.NUM_QUERIES,
                [tex, output],
                device=device,
                record_cmd=True,
            )
            cmd.launch()
            wp.synchronize_device(device)
            actual = output.numpy()
            result["max_abs"] = float(np.max(np.abs(actual - expected)))
            np.testing.assert_array_equal(actual, expected)
            for _ in range(args.replays):
                cmd.launch()
            wp.synchronize_device(device)
            samples = []
            for _ in range(5):
                start = time.perf_counter_ns()
                for _ in range(args.replays):
                    cmd.launch()
                wp.synchronize_device(device)
                samples.append((time.perf_counter_ns() - start) / (1000 * args.replays))
            result.update(median_us=statistics.median(samples), samples_us=samples)
        except (RuntimeError, AssertionError) as exc:
            failed = True
            result["error"] = str(exc)
        print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
