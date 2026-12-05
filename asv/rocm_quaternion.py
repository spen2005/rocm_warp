# SPDX-License-Identifier: Apache-2.0
"""Validate FP32 rotation kernels against FP64 rotations and time warmed launches."""

import argparse
import json
import statistics
import time

import numpy as np
from scipy.spatial.transform import Rotation

import warp as wp


@wp.kernel(enable_backward=False)
def rotate(q: wp.array[wp.quat], v: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    out[i] = wp.quat_rotate(q[i], v[i])


@wp.kernel(enable_backward=False)
def rotate_inverse(q: wp.array[wp.quat], v: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    out[i] = wp.quat_rotate_inv(q[i], v[i])


@wp.kernel(enable_backward=False)
def to_matrix(q: wp.array[wp.quat], out: wp.array[wp.mat33]):
    i = wp.tid()
    out[i] = wp.quat_to_matrix(q[i])


@wp.kernel(enable_backward=False)
def from_matrix(m: wp.array[wp.mat33], out: wp.array[wp.quat]):
    i = wp.tid()
    out[i] = wp.quat_from_matrix(m[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    device = wp.get_device(args.device)
    n = 65536
    rng = np.random.default_rng(17)
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=1)[:, None]
    quats[:8] = np.vstack((np.eye(4), -np.eye(4)))
    quats = quats.astype(np.float32)
    vectors = rng.uniform(-2, 2, (n, 3)).astype(np.float32)
    rotations = Rotation.from_quat(quats)
    matrices = rotations.as_matrix().astype(np.float32)
    q = wp.array(quats, dtype=wp.quat, device=device)
    v = wp.array(vectors, dtype=wp.vec3, device=device)
    m = wp.array(matrices, dtype=wp.mat33, device=device)
    results = {}
    for name, kernel, inputs, dtype, expected in (
        ("quat_rotate", rotate, [q, v], wp.vec3, rotations.apply(vectors)),
        ("quat_rotate_inv", rotate_inverse, [q, v], wp.vec3, rotations.apply(vectors, inverse=True)),
        ("quat_to_matrix", to_matrix, [q], wp.mat33, rotations.as_matrix()),
        ("quat_from_matrix", from_matrix, [m], wp.quat, rotations.as_quat()),
    ):
        out = wp.empty(n, dtype=dtype, device=device)
        cmd = wp.launch(kernel, n, inputs=[*inputs, out], device=device, record_cmd=True)
        cmd.launch()
        actual = out.numpy().astype(np.float64)
        if name == "quat_from_matrix":
            # q and -q represent the same rotation. Preserve magnitude errors.
            actual[np.sum(actual * expected, axis=1) < 0] *= -1
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6, err_msg=name)
        samples = []
        for _ in range(7):
            start = time.perf_counter_ns()
            for _ in range(32):
                cmd.launch()
            wp.synchronize_device(device)
            samples.append((time.perf_counter_ns() - start) / 32000)
        results[name] = {
            "max_abs": float(np.max(np.abs(actual - expected))),
            "median_us": statistics.median(samples),
            "samples_us": samples,
        }
    print(json.dumps(dict(device=device.name, count=n, results=results)))


if __name__ == "__main__":
    main()
