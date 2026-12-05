# SPDX-License-Identifier: Apache-2.0
"""Benchmark public sparse operations on a nonsymmetric periodic three-diagonal matrix."""

import argparse
import functools
import json
import statistics
import time

import numpy as np

import warp as wp
import warp.sparse as sp


def dense(matrix):
    offsets = matrix.offsets.numpy()
    columns = matrix.columns.numpy()[: offsets[-1]]
    values = matrix.values.numpy().reshape(-1)[: offsets[-1]]
    result = np.zeros((matrix.nrow, matrix.ncol), dtype=np.float32)
    result[np.repeat(np.arange(matrix.nrow), np.diff(offsets)), columns] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--operations", nargs="+", help="Measure a subset of the operations")
    args = parser.parse_args()
    if args.size < 5:
        parser.error("size must be at least five")
    device = wp.get_device(args.device)
    n = args.size
    rows = np.repeat(np.arange(n, dtype=np.int32), 3)
    columns = (rows + np.tile(np.array([-1, 0, 1], np.int32), n)) % n
    values = np.tile(np.array([-2, 3, 1], np.float32), n)
    reference = np.zeros((n, n), dtype=np.float32)
    reference[rows, columns] = values
    triplets = [wp.array(data, device=device) for data in (rows, columns, values)]
    x = np.arange(n, dtype=np.float32) % 7
    vector = wp.array(x, device=device)
    with wp.ScopedDevice(device):

        def construct():
            return sp.bsr_from_triplets(n, n, *triplets)

        a = construct()
        transpose = sp.bsr_transposed(a)
        operations = {
            "bsr_from_triplets": (construct, reference),
            "bsr_copy": (lambda: sp.bsr_copy(a), reference),
            "bsr_transposed": (lambda: sp.bsr_transposed(a), reference.T),
            "bsr_axpy": (
                lambda: sp.bsr_axpy(a, sp.bsr_copy(transpose), alpha=2.0, beta=-1.0),
                2 * reference - reference.T,
            ),
            "bsr_mv": (lambda: sp.bsr_mv(a, vector), reference @ x),
            "bsr_mm": (lambda: sp.bsr_mm(a, a), reference @ reference),
        }
        if args.operations:
            unknown = set(args.operations) - operations.keys()
            if unknown:
                parser.error(f"unknown operations: {sorted(unknown)}")
            operations = {name: operations[name] for name in args.operations}
        results = {}
        for name, (operation, expected) in operations.items():
            result = operation()
            wp.synchronize_device(device)
            actual = result.numpy() if expected.ndim == 1 else dense(result)
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            samples = []
            for _ in range(7):
                # AXPY overwrites its destination and can grow its host-side nnz
                # upper bound. Give each timed call the same input topology.
                if name == "bsr_axpy":
                    calls = [
                        functools.partial(sp.bsr_axpy, a, sp.bsr_copy(transpose), alpha=2.0, beta=-1.0)
                        for _ in range(8)
                    ]
                    wp.synchronize_device(device)
                else:
                    calls = [operation] * 8
                start = time.perf_counter_ns()
                for call in calls:
                    result = call()
                wp.synchronize_device(device)
                samples.append((time.perf_counter_ns() - start) / 8000)
            actual = result.numpy() if expected.ndim == 1 else dense(result)
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            results[name] = {"median_us": statistics.median(samples), "samples_us": samples}
    print(json.dumps({"warp": wp.__file__, "device": device.name, "rows": n, "results": results}))


if __name__ == "__main__":
    main()
