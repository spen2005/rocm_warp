# SPDX-License-Identifier: Apache-2.0
"""Check tiled kernels against NumPy and time warm launches using GPU events.

Run with the chosen Warp checkout on PYTHONPATH. Each JSON line describes one
kernel, including all timing samples in microseconds per launch. Factorizations
use 8x8 positive definite matrices. Scans and sums use the same 64 entries.
The mixed precision GEMMs use two independent 32x32 matrices with small integer
entries so their products are exactly representable in the output dtype.
"""

import argparse
import json
import statistics

import numpy as np

import warp as wp
from warp._src.context import builtin_functions


@wp.kernel(module="unique", enable_backward=False)
def cholesky(a: wp.array3d[float], result: wp.array3d[float]):
    i = wp.tid()
    tile = wp.tile_load(a[i], shape=(8, 8))
    wp.tile_store(result[i], wp.tile_cholesky(tile))


@wp.kernel(module="unique", enable_backward=False)
def matmul(a: wp.array3d[float], result: wp.array3d[float]):
    i = wp.tid()
    tile = wp.tile_load(a[i], shape=(8, 8))
    wp.tile_store(result[i], wp.tile_matmul(tile, tile))


@wp.kernel(module="unique", enable_backward=False)
def scan(a: wp.array2d[float], result: wp.array2d[float]):
    i = wp.tid()
    tile = wp.tile_load(a[i], shape=64)
    wp.tile_store(result[i], wp.tile_scan_inclusive(tile))


@wp.kernel(module="unique", enable_backward=False)
def row_sum(a: wp.array2d[float], result: wp.array2d[float]):
    i = wp.tid()
    tile = wp.tile_load(a[i], shape=64)
    wp.tile_store(result[i], wp.tile_sum(tile))


def make_factor_kernel(name):
    factor = builtin_functions[name]

    @wp.kernel(module="unique", enable_backward=False)
    def decompose(a: wp.array3d[float], result: wp.array3d[float], pivots: wp.array2d[int], status: wp.array2d[int]):
        i = wp.tid()
        packed, p, info = factor(wp.tile_load(a[i], shape=(8, 8)))
        wp.tile_store(result[i], packed)
        wp.tile_store(pivots[i], p)
        wp.tile_store(status[i], info)

    return decompose


def make_gemm_kernel(dtype, out_dtype):
    @wp.kernel(module="unique", module_options={"enable_backward": False})
    def gemm(a: wp.array3d[dtype], b: wp.array3d[dtype], result: wp.array3d[out_dtype]):
        i = wp.tid()
        left = wp.tile_load(a[i], shape=(32, 32))
        right = wp.tile_load(b[i], shape=(32, 32))
        output = wp.tile_zeros(shape=(32, 32), dtype=out_dtype)
        wp.tile_matmul(left, right, output)
        wp.tile_store(result[i], output)

    return gemm


def check(actual, expected, *, exact=False):
    if exact:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    return float(np.max(np.abs(actual - expected)))


def check_factors(name, matrices, packed, pivots, status):
    np.testing.assert_array_equal(status, 0)
    batch, n = pivots.shape
    np.testing.assert_equal(np.all((pivots >= 0) & (pivots < n)), True)  # SPD inputs have only 1x1 pivots.
    rows = np.arange(batch)
    permutation = np.tile(np.arange(n), (batch, 1))
    for k in range(n):
        old = permutation[:, k].copy()
        permutation[:, k] = permutation[rows, pivots[:, k]]
        permutation[rows, pivots[:, k]] = old
    lower = np.tril(packed, -1) + np.eye(n)
    expected = matrices[rows[:, None], permutation]
    if name == "tile_lu":
        return check(lower @ np.triu(packed), expected)
    expected = np.take_along_axis(expected, permutation[:, None, :], axis=2)
    diagonal = np.diagonal(packed, axis1=-2, axis2=-1)
    return check((lower * diagonal[:, None, :]) @ lower.transpose(0, 2, 1), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--repeat", type=int, default=64)
    args = parser.parse_args()
    if min(args.batch, args.samples, args.repeat) < 1:
        parser.error("batch, samples and repeat must be positive")

    device = wp.get_device(args.device)
    if device.is_cpu:
        parser.error("GPU events require a GPU device")
    stream = wp.get_stream(device)

    def measure(name, kernel, arrays, verify):
        command = wp.launch_tiled(kernel, dim=args.batch, inputs=arrays, device=device, block_dim=64, record_cmd=True)
        command.launch()
        wp.synchronize_device(device)
        error = verify()
        start = wp.Event(device, enable_timing=True)
        stop = wp.Event(device, enable_timing=True)
        timings = []
        for _ in range(args.samples):
            stream.record_event(start)
            for _ in range(args.repeat):
                command.launch()
            stream.record_event(stop)
            wp.synchronize_event(stop)
            timings.append(wp.get_event_elapsed_time(start, stop) * 1000 / args.repeat)
        print(
            json.dumps(
                {
                    "operation": name,
                    "device": device.name,
                    "warp": wp.__version__,
                    "warp_path": wp.__file__,
                    "batch": args.batch,
                    "block_dim": 64,
                    "repeat": args.repeat,
                    "max_abs_error": error,
                    "median_us": statistics.median(timings),
                    "samples_us": timings,
                }
            ),
            flush=True,
        )

    rng = np.random.default_rng(42)
    normal = rng.standard_normal((args.batch, 8, 8)).astype(np.float32)
    matrices = normal @ normal.transpose(0, 2, 1) / 8 + 2 * np.eye(8, dtype=np.float32)
    input_matrix = wp.array(matrices, device=device)
    output = wp.empty_like(input_matrix)
    measure(
        "tile_cholesky", cholesky, [input_matrix, output], lambda: check(output.numpy(), np.linalg.cholesky(matrices))
    )
    measure("tile_matmul", matmul, [input_matrix, output], lambda: check(output.numpy(), matrices @ matrices))

    rows = matrices.reshape(-1, 64)
    input_rows = wp.array(rows, device=device)
    scan_output = wp.empty_like(input_rows)
    measure(
        "tile_scan_inclusive", scan, [input_rows, scan_output], lambda: check(scan_output.numpy(), rows.cumsum(axis=1))
    )
    sums = wp.empty((args.batch, 1), dtype=float, device=device)
    measure("tile_sum", row_sum, [input_rows, sums], lambda: check(sums.numpy(), rows.sum(axis=1, keepdims=True)))

    left, right = rng.integers(-3, 4, size=(2, args.batch, 32, 32)).astype(np.float32)
    expected = left @ right
    for dtype, out_dtype in ((wp.float16, wp.float16), (wp.bfloat16, wp.float32)):
        a = wp.array(left, dtype=dtype, device=device)
        b = wp.array(right, dtype=dtype, device=device)
        product = wp.empty(expected.shape, dtype=out_dtype, device=device)
        measure(
            f"tile_matmul_{dtype.__name__}",
            make_gemm_kernel(dtype, out_dtype),
            [a, b, product],
            lambda product=product: check(product.numpy().astype(np.float32), expected, exact=True),
        )

    for name in ("tile_lu", "tile_ldlt"):
        if name not in builtin_functions:
            print(json.dumps({"operation": name, "status": "unavailable", "warp": wp.__version__}))
            continue
        pivots = wp.empty((args.batch, 8), dtype=int, device=device)
        status = wp.empty((args.batch, 1), dtype=int, device=device)
        measure(
            name,
            make_factor_kernel(name),
            [input_matrix, output, pivots, status],
            lambda name=name, pivots=pivots, status=status: check_factors(
                name, matrices, output.numpy(), pivots.numpy(), status.numpy()
            ),
        )


if __name__ == "__main__":
    main()
