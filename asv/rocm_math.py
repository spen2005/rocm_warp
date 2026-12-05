# SPDX-License-Identifier: Apache-2.0
"""Compare Warp float32 math against NumPy and time cached launches on one device."""

import argparse
import json
import statistics
import time

import numpy as np

import warp as wp


def unary_kernel(op):
    @wp.kernel(module=f"rocm_math_{op.key}", enable_backward=False)
    def compute(x: wp.array[float], out: wp.array[float]):
        i = wp.tid()
        out[i] = op(x[i])

    return compute


def binary_kernel(op):
    @wp.kernel(module=f"rocm_math_{op.key}", enable_backward=False)
    def compute(x: wp.array[float], y: wp.array[float], out: wp.array[float]):
        i = wp.tid()
        out[i] = op(x[i], y[i])

    return compute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--repeat", type=int, default=32)
    parser.add_argument("--timer", choices=("wall", "event"), default="wall")
    parser.add_argument("--no-mempool", action="store_true", help="Use regular allocations during setup")
    args = parser.parse_args()
    if args.size < 1 or args.repeat < 1:
        parser.error("size and repeat must be positive")
    device = wp.get_device(args.device)
    if args.no_mempool and device.is_cuda:
        wp.set_mempool_enabled(device, False)
    if args.timer == "event":
        if not device.is_cuda:
            parser.error("event timing requires a GPU device")
        stream = wp.get_stream(device)
        begin, end = (wp.Event(device, enable_timing=True) for _ in range(2))
    # Positive nonzero inputs stay inside the real domain of every operation.
    x = np.linspace(0.01, 0.99, args.size, dtype=np.float32)
    y = x[::-1].copy()
    a, b = (wp.array(v, device=device) for v in (x, y))
    out = wp.empty_like(a)
    operations = {
        "abs": np.abs,
        "acos": np.arccos,
        "asin": np.arcsin,
        "atan": np.arctan,
        "ceil": np.ceil,
        "cos": np.cos,
        "cosh": np.cosh,
        "degrees": np.degrees,
        "exp": np.exp,
        "floor": np.floor,
        "log": np.log,
        "log2": np.log2,
        "log10": np.log10,
        "radians": np.radians,
        "round": np.round,
        "sin": np.sin,
        "sinh": np.sinh,
        "sqrt": np.sqrt,
        "tan": np.tan,
        "tanh": np.tanh,
        "trunc": np.trunc,
        "atan2": np.arctan2,
        "min": np.minimum,
        "max": np.maximum,
        "pow": np.power,
    }
    results = {}
    for name, reference in operations.items():
        op = getattr(wp, name)
        if name in ("atan2", "min", "max", "pow"):
            kernel = binary_kernel(op)
            inputs = [a, b, out]
            expected = reference(x, y)
        else:
            kernel = unary_kernel(op)
            inputs = [a, out]
            expected = reference(x)
        command = wp.launch(kernel, dim=args.size, inputs=inputs, device=device, record_cmd=True)
        command.launch()
        actual = out.numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6, err_msg=name)
        samples = []
        for _ in range(5):
            if args.timer == "event":
                stream.record_event(begin)
            else:
                start = time.perf_counter_ns()
            for _ in range(args.repeat):
                command.launch()
            if args.timer == "event":
                stream.record_event(end)
                wp.synchronize_event(end)
                elapsed_us = wp.get_event_elapsed_time(begin, end) * 1000
            else:
                wp.synchronize_device(device)
                elapsed_us = (time.perf_counter_ns() - start) / 1000
            samples.append(elapsed_us / args.repeat)
        results[name] = {
            "max_abs": float(np.max(np.abs(actual - expected))),
            "median_us": statistics.median(samples),
            "samples_us": samples,
        }
    print(
        json.dumps(
            {"warp": wp.__file__, "device": device.name, "size": args.size, "timer": args.timer, "results": results}
        )
    )


if __name__ == "__main__":
    main()
