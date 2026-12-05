# SPDX-License-Identifier: Apache-2.0
"""Validate and time ray and closest-point queries against a triangulated plane."""

import argparse
import json
import statistics
import time

import numpy as np

import warp as wp


@wp.kernel(enable_backward=False)
def ray(mesh: wp.uint64, origins: wp.array[wp.vec3], distances: wp.array[float]):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, origins[i], wp.vec3(0.0, 0.0, -1.0), 2.0)
    distances[i] = hit.t if hit.result else -1.0


@wp.kernel(enable_backward=False)
def nearest(mesh: wp.uint64, origins: wp.array[wp.vec3], distances: wp.array[float]):
    i = wp.tid()
    origin = origins[i]
    hit = wp.mesh_query_point_no_sign(mesh, origin, 2.0)
    if hit.result:
        closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
        distances[i] = wp.length(origin - closest)
    else:
        distances[i] = -1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    device = wp.get_device(args.device)
    side = 65
    y, x = np.mgrid[:side, :side]
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype(np.float32)
    lower_left = (y[:-1, :-1] * side + x[:-1, :-1]).ravel()
    indices = np.column_stack(
        (lower_left, lower_left + 1, lower_left + side + 1, lower_left, lower_left + side + 1, lower_left + side)
    ).astype(np.int32)
    rng = np.random.default_rng(42)
    origins = rng.uniform([0.01, 0.01, 0.05], [side - 1.01, side - 1.01, 0.95], (16384, 3)).astype(np.float32)
    with wp.ScopedDevice(device):
        mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3), indices=wp.array(indices.ravel()))
        points = wp.array(origins, dtype=wp.vec3)
        output = wp.empty(len(origins), dtype=float)
        results = {}
        for name, kernel in (("mesh_query_ray", ray), ("mesh_query_point_no_sign", nearest)):
            command = wp.launch(kernel, dim=len(origins), inputs=[mesh.id, points, output], record_cmd=True)
            command.launch()
            wp.synchronize_device(device)
            actual = output.numpy()
            np.testing.assert_allclose(actual, origins[:, 2], rtol=0.0, atol=1e-6)
            samples = []
            for _ in range(7):
                start = time.perf_counter_ns()
                for _ in range(8):
                    command.launch()
                wp.synchronize_device(device)
                samples.append((time.perf_counter_ns() - start) / 8000)
            results[name] = {
                "max_abs": float(np.max(np.abs(actual - origins[:, 2]))),
                "median_us": statistics.median(samples),
                "samples_us": samples,
            }
        print(
            json.dumps(
                {"device": device.name, "triangles": indices.size // 3, "queries": len(origins), "results": results}
            )
        )


if __name__ == "__main__":
    main()
