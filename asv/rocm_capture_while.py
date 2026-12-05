# SPDX-License-Identifier: Apache-2.0
"""Measure equivalent straight-line and conditional graph replays, checking every batch."""

import argparse
import json
import statistics
import time

import warp as wp


@wp.kernel(enable_backward=False)
def reset(condition: wp.array[int], iterations: int):
    condition[0] = iterations


@wp.kernel(enable_backward=False)
def step(condition: wp.array[int], visits: wp.array[int]):
    condition[0] -= 1
    visits[0] += 1


@wp.kernel(enable_backward=False)
def finish(condition: wp.array[int], visits: wp.array[int], result: wp.array[int]):
    result[0] = visits[0]
    result[1] += wp.abs(condition[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeat", type=int, default=32)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--iterations", nargs="+", type=int, default=[0, 1, 2, 8, 100])
    parser.add_argument("--straight-only", action="store_true", help="Measure the baseline on runtimes without conditionals")
    args = parser.parse_args()
    if min(args.iterations) < 0 or min(args.repeat, args.samples) < 1:
        parser.error("iterations must be nonnegative, repeat and samples must be positive")
    device = wp.get_device(args.device)
    stream = wp.get_stream(device)
    condition = wp.zeros(1, dtype=int, device=device)
    visits = wp.zeros_like(condition)
    result = wp.zeros(2, dtype=int, device=device)
    wp.load_module(device=device)

    def body():
        wp.launch(step, 1, inputs=[condition, visits], stream=stream)

    for count in args.iterations:
        graphs = {}
        for mode in (["straight"] if args.straight_only else ["straight", "conditional"]):
            with wp.ScopedCapture(stream=stream) as capture:
                wp.launch(reset, 1, inputs=[condition, count], stream=stream)
                if mode == "conditional":
                    wp.capture_while(condition, body, stream=stream)
                else:
                    for _ in range(count):
                        body()
                wp.launch(finish, 1, inputs=[condition, visits, result], stream=stream)
            graphs[mode] = capture.graph

        samples = {mode: [] for mode in graphs}
        for batch in range(args.samples + 1):
            order = list(graphs) if batch % 2 else list(reversed(graphs))
            for mode in order:
                visits.zero_()
                result.zero_()
                wp.synchronize_stream(stream)
                start = time.perf_counter_ns()
                for _ in range(args.repeat):
                    wp.capture_launch(graphs[mode], stream=stream)
                wp.synchronize_stream(stream)
                elapsed = (time.perf_counter_ns() - start) / (1000 * args.repeat)
                actual = result.numpy().tolist()
                if actual != [count * args.repeat, 0]:
                    raise AssertionError(f"{mode} with {count} iterations returned {actual}")
                if batch:
                    samples[mode].append(elapsed)
        print(json.dumps({
            "warp": wp.__file__, "device": device.name, "iterations": count, "replays_per_sample": args.repeat,
            "samples_us": samples, "median_us": {k: statistics.median(v) for k, v in samples.items()},
        }), flush=True)


if __name__ == "__main__":
    main()
