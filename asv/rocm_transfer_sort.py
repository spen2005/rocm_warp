# SPDX-License-Identifier: Apache-2.0
"""Locate the first differing stage of an upload, partial radix sort, and readback."""

import argparse
import json

import numpy as np

import warp as wp


@wp.func
def key_for(i: int, generation: wp.uint64):
    return (wp.uint64(i) * wp.uint64(0x9E3779B97F4A7C15)) ^ generation


@wp.kernel(enable_backward=False)
def inspect_chunk(
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    count: int,
    generation: wp.uint64,
    bit: int,
    sorted_input: bool,
    report: wp.array[wp.vec3i],
    stamp: int,
):
    chunk = wp.tid()
    bad_key = int(0)
    bad_order = int(0)
    for i in range(chunk * 1024, wp.min((chunk + 1) * 1024, count)):
        index = indices[i]
        if index < 0 or index >= count or keys[i] != key_for(index, generation):
            bad_key += 1
        if sorted_input:
            if i > 0:
                prev = keys[i - 1] >> wp.uint64(bit)
                curr = keys[i] >> wp.uint64(bit)
                if prev > curr or (prev == curr and indices[i - 1] >= index):
                    bad_order += 1
        elif index != i:
            bad_order += 1
    report[chunk] = wp.vec3i(stamp, bad_key, bad_order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=1 << 20)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.count <= (1 << 30) or args.rounds < 1:
        parser.error("count must be in [1, 2**30] and rounds must be positive")
    n = args.count
    chunks = (n + 1023) // 1024
    device = wp.get_device(args.device)
    rng = np.random.default_rng(42)
    with wp.ScopedDevice(device):
        report = wp.empty(chunks, dtype=wp.vec3i)
        host_report = wp.empty(chunks, dtype=wp.vec3i, device="cpu", pinned=device.is_cuda)
        pre = wp.empty_like(report)
        order_in = np.arange(n, dtype=np.int32)
        for iteration in range(args.rounds):
            salt = rng.bit_generator.random_raw()
            keys_in = np.zeros(2 * n, np.uint64)
            keys_in[:n] = order_in.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(salt)
            values_in = np.zeros(2 * n, np.int32)
            values_in[:n] = order_in
            bit = (1, 32, 63)[iteration % 3]
            order = np.argsort(keys_in[:n] >> bit, kind="stable")
            keys, values = wp.array(keys_in, device=device), wp.array(values_in, device=device)
            inputs = [keys, values, n, wp.uint64(salt), bit]
            stamp = iteration % 1_000_000 + 1
            wp.launch(inspect_chunk, chunks, inputs=[*inputs, False, pre, -stamp])
            wp.utils.radix_sort_pairs(keys, values, n, begin_bit=bit, end_bit=64)
            wp.launch(inspect_chunk, chunks, inputs=[*inputs, True, report, stamp])
            # Freeze each first read immediately, before the next transfer can complete.
            first_keys = keys.numpy()[:n].copy()
            first_values = values.numpy()[:n].copy()
            counts = {
                "readback_keys": int(np.count_nonzero(first_keys != keys_in[order])),
                "readback_indices": int(np.count_nonzero(first_values != order)),
            }
            for name, buffer, expected_stamp in (("pre_sort", pre, -stamp), ("post_sort", report, stamp)):
                wp.copy(host_report, buffer)
                if device.is_cuda:
                    wp.synchronize_stream(wp.get_stream(device))
                result = host_report.numpy()
                counts[name + "_stamps"] = int(np.count_nonzero(result[:, 0] != expected_stamp))
                counts[name + "_keys"], counts[name + "_order"] = map(int, result[:, 1:].sum(axis=0))
            if any(counts.values()):
                counts["repeat_keys"] = int(np.count_nonzero(keys.numpy()[:n] != keys_in[order]))
                counts["repeat_indices"] = int(np.count_nonzero(values.numpy()[:n] != order))
            print(json.dumps({"round": iteration, "count": n, "bit": bit, "mismatches": counts}), flush=True)
            if any(counts.values()):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
