# SPDX-License-Identifier: Apache-2.0
"""Compare MuJoCo Warp trajectories against C MuJoCo and an optional saved Warp reference.

Use matching MuJoCo Warp source and MuJoCo packages in both environments.
Run the upstream CPU version with --write-reference, then the ROCm version
with --compare-reference. The final stdout line contains the maximum absolute
errors and source paths. Each component at every time step is also validated.
"""

import argparse
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
from mujoco_warp import test_data

import warp as wp

TOLERANCE = 5e-5


def trajectory(model_path, steps, *, fixed_iterations=False, eager=False):
    # The pinned MuJoCo Warp fixture seeds its randomized startup at 42.
    mj_model, mj_data, model, data = test_data.fixture(model_path, nworld=1, qvel_noise=0.01, ctrl_noise=0.1)
    if fixed_iterations:
        model.opt.graph_conditional = False
    model_name = Path(model_path).stem
    graph_conditional = bool(model.opt.graph_conditional)
    print(f"{model_name}: graph_conditional={graph_conditional}", flush=True)
    arrays = {f"{model_name}_{prefix}{field}": [] for prefix in ("", "C") for field in ("qpos", "qvel")}
    if not eager:
        with wp.ScopedCapture() as capture:
            mjw.step(model, data)
    for _ in range(steps):
        mujoco.mj_step(mj_model, mj_data)
        if eager:
            mjw.step(model, data)
        else:
            wp.capture_launch(capture.graph)
        for field in ("qpos", "qvel"):
            arrays[f"{model_name}_{field}"].append(getattr(data, field).numpy()[0].copy())
            arrays[f"{model_name}_C{field}"].append(getattr(mj_data, field).copy())
    snapshots = {key: np.stack(values) for key, values in arrays.items()}
    snapshots[f"{model_name}_graph_conditional"] = graph_conditional
    return snapshots


def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOLERANCE, rtol=TOLERANCE)
    return float(np.max(np.abs(actual - expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument(
        "--fixed-iterations", action="store_true", help="Override the stock model solver for diagnostics"
    )
    parser.add_argument("--eager", action="store_true", help="Call step directly without capturing a graph")
    parser.add_argument("--write-reference", type=Path)
    parser.add_argument("--compare-reference", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.write_reference and args.write_reference.exists():
        parser.error("choose a new reference output path")

    device = wp.get_device(args.device)
    snapshots = {}
    with wp.ScopedDevice(device):
        for path in ("pendula.xml", "humanoid/humanoid.xml"):
            snapshots.update(trajectory(path, args.steps, fixed_iterations=args.fixed_iterations, eager=args.eager))

    models = ("pendula", "humanoid")
    settings = {model: snapshots[f"{model}_graph_conditional"] for model in models}
    reference_settings = None
    fields = [f"{model}_{field}" for model in models for field in ("qpos", "qvel")]
    metrics = {}
    for key in fields:
        c_key = key.replace("_", "_C", 1)
        metrics[key] = {"warp_vs_c": compare(snapshots[key], snapshots[c_key])}
    if args.compare_reference:
        with np.load(args.compare_reference, allow_pickle=False) as reference:
            reference_settings = {
                model: bool(reference[f"{model}_graph_conditional"])
                if f"{model}_graph_conditional" in reference
                else None
                for model in models
            }
            for key in fields:
                c_key = key.replace("_", "_C", 1)
                np.testing.assert_array_equal(reference[c_key], snapshots[c_key])
                metrics[key]["warp_vs_reference"] = compare(snapshots[key], reference[key])
    if args.write_reference:
        with args.write_reference.open("xb") as output:
            np.savez(output, **snapshots)

    print(
        json.dumps(
            {
                "device": device.name,
                "steps": args.steps,
                "execution": "eager" if args.eager else "captured",
                "graph_conditional": settings,
                "reference_graph_conditional": reference_settings,
                "atol": TOLERANCE,
                "rtol": TOLERANCE,
                "warp_path": wp.__file__,
                "mujoco_warp_path": mjw.__file__,
                "mujoco_version": mujoco.__version__,
                "max_absolute_errors": metrics,
            }
        )
    )


if __name__ == "__main__":
    main()
