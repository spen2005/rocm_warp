# SPDX-License-Identifier: Apache-2.0
"""Check scalar FP16 atomic add results and time distinct and contended destinations."""

import argparse
import json
import statistics

import numpy as np

import warp as wp


@wp.kernel(enable_backward=False)
def add_half(values: wp.array[wp.float16], previous: wp.array[wp.float16], destinations: int):
    i = wp.tid()
    previous[i] = wp.atomic_add(values, i % destinations, wp.float16(1.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-mempool", action="store_true", help="Use regular allocations during setup")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    if args.no_mempool:
        wp.set_mempool_enabled(device, False)
    stream = wp.get_stream(device)
    begin, end = (wp.Event(device, enable_timing=True) for _ in range(2))
    count = 65_536
    previous = wp.empty(count, dtype=wp.float16, device=device)
    results = {}
    for destinations in (count, 256):
        values = wp.zeros(destinations, dtype=wp.float16, device=device)
        command = wp.launch(
            add_half, dim=count, inputs=[values, previous, destinations], device=device, record_cmd=True
        )
        command.launch()
        wp.synchronize_stream(stream)
        writers = count // destinations
        np.testing.assert_array_equal(values.numpy(), np.full(destinations, writers, dtype=np.float16))
        # Every writer to one element must see a distinct prior value.
        observed = np.sort(previous.numpy().reshape(writers, destinations), axis=0)
        np.testing.assert_array_equal(observed, np.broadcast_to(np.arange(writers)[:, None], observed.shape))
        samples = []
        for _ in range(13):
            values.zero_()
            stream.record_event(begin)
            for _ in range(8):
                command.launch()
            stream.record_event(end)
            wp.synchronize_event(end)
            samples.append(1000 * wp.get_event_elapsed_time(begin, end) / 8)
        results[destinations] = {"median_us": statistics.median(samples), "samples_us": samples}
    print(json.dumps({"warp": wp.__file__, "device": device.name, "updates": count, "results": results}))


if __name__ == "__main__":
    main()
