# SPDX-License-Identifier: Apache-2.0
"""Time and verify JAX interop on the selected Warp GPU with a matching JAX plugin.

Use XLA_PYTHON_CLIENT_PREALLOCATE=false on shared hardware. The last stdout
line is JSON. Timings include Python dispatch and one completion per batch.
"""

import argparse
import json
import statistics
import time

import jax
import numpy as np

import warp as wp


@wp.kernel
def triple(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    y[i] = x[i] * 3.0


def launch_triple(x: wp.array[float], y: wp.array[float]):
    wp.launch(triple, x.size, inputs=[x], outputs=[y])


def measure(run, verify, repeat, samples):
    verify(run())
    timings = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        for _ in range(repeat):
            result = run()
        if isinstance(result, jax.Array):
            result.block_until_ready()
        timings.append((time.perf_counter_ns() - start) / (repeat * 1000))
        verify(result)
    return {"median_us": statistics.median(timings), "samples_us": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=1048576)
    parser.add_argument("--repeat", type=int, default=32)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if min(args.size, args.repeat, args.samples) < 1:
        parser.error("size, repeat and samples must be positive")

    device = wp.get_device(args.device)
    jax_device = wp.device_to_jax(device)
    host_array = np.arange(args.size, dtype=np.float32)
    source = jax.device_put(host_array, jax_device).block_until_ready()
    view = wp.from_jax(source)
    address = source.unsafe_buffer_pointer()
    expected = host_array * np.float32(3.0)

    def check_warp_view(result):
        assert result.ptr == address
        np.testing.assert_array_equal(result.numpy(), host_array)

    def check_jax_view(result):
        assert result.unsafe_buffer_pointer() == address
        np.testing.assert_array_equal(np.asarray(result), host_array)

    def check_triple(result):
        np.testing.assert_array_equal(np.asarray(result), expected)

    with jax.default_device(jax_device):
        results = {
            "from_jax": measure(lambda: wp.from_jax(source), check_warp_view, args.repeat, args.samples),
            "to_jax": measure(lambda: wp.to_jax(view), check_jax_view, args.repeat, args.samples),
        }
        kernel = wp.jax_kernel(triple)
        operations = {"native_xla": jax.jit(lambda x: x * 3.0), "jax_kernel": jax.jit(lambda x: kernel(x)[0])}
        for mode in wp.JaxCallableGraphMode:
            func = wp.jax_callable(launch_triple, graph_mode=mode)
            operations[mode.name] = jax.jit(lambda x, func=func: func(x)[0])
        for name, op in operations.items():
            results[name] = measure(lambda op=op: op(source), check_triple, args.repeat, args.samples)

    print(
        json.dumps(
            {
                "warp_path": wp.__file__,
                "warp_version": wp.__version__,
                "jax_version": jax.__version__,
                "jax_platform_version": jax_device.client.platform_version,
                "device": device.name,
                "size": args.size,
                "repeat": args.repeat,
                "samples": args.samples,
                "results": results,
            }
        )
    )


if __name__ == "__main__":
    main()
