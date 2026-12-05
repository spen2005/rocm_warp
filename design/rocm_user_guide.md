# ROCm / RDNA 4 (`gfx1201`) User Guide for Warp & MuJoCo Warp

This guide covers building, configuring, benchmarking, and troubleshooting the ROCm/HIP backend of Warp (`rocm_warp`, branch `spen2005/amd-warp-1.21`) on AMD RDNA 4 (`gfx1201`, e.g., Radeon AI PRO R9700), with a focus on high-throughput MuJoCo Warp simulations.

---

## 1. Prerequisites

- **GPU**: AMD RDNA 4 (`gfx1201`, e.g., Radeon AI PRO R9700 32 GB) with ROCm/HIP drivers installed.
  - All `gfx1201`-specific codegen, native kernels, and HIP graph planner passes automatically fall back cleanly on other ROCm architectures and CPU.
- **ROCm / HIP Toolkit**: ROCm 7.x (`hipcc`, `libamdhip64`, `libhiprtc`).
- **Python**: Python 3.12 with `numpy`, `scipy`, `mujoco`, and `mujoco_warp`.
- **Host Compiler**: GCC 13+ (or Clang) for building `warp/bin/warp.so`.

---

## 2. Building `rocm_warp`

From the root of the `rocm_warp` repository:

```bash
# Point ROCM_PATH at your ROCm installation (e.g., /opt/rocm or a Python rocm_sdk root)
export ROCM_PATH="$(python -m rocm_sdk path --root)"   # or /opt/rocm
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$LD_LIBRARY_PATH"

# Full release build targeting gfx1201
python build_lib.py --rocm-path="$ROCM_PATH" --hip-arch=gfx1201

# Incremental rebuild after editing warp/native/*.cu or *.h
python build_lib.py --rocm-path="$ROCM_PATH" --hip-arch=gfx1201 --quick
```

Verify that Warp initializes on your AMD GPU:

```bash
python -c "import warp as wp; wp.init(); print(wp.get_device())"
```

Expected output includes:
- `Devices: "cuda:0" : "AMD Radeon AI PRO R9700" (32 GiB, gfx1201, mempool enabled)`

---

## 3. Recommended Runtime Configuration

For maximum throughput on RDNA 4 (`gfx1201`) — especially for CUDA/HIP-graph-captured physics pipelines such as MuJoCo Warp — set the following environment variables and Python config flag:

### Environment Variables

```bash
export HIP_VISIBLE_DEVICES=0

# Avoid unnecessary HSA cache flushes between graph nodes
export AMD_OPT_FLUSH=0

# Enable wave32 local FP32 atomic coalescing on gfx1201
export WARP_EXPERIMENTAL_HIP_COALESCE_LOCAL_FP32=1

# Run conditional while/if graph nodes directly on the device HSA queue
export WARP_EXPERIMENTAL_HIP_HSA_CONDITIONAL=device

# Preserve exact graph staging for HIP captures
export WARP_EXPERIMENTAL_HIP_STAGE_EXACT_GRAPH=1

# Persistent kernel JIT cache directory (warm runs reuse compiled HSACOs in <1s)
export WARP_CACHE_PATH=/tmp/warp_rocm_cache
```

### Python Configuration

Enable graph-resident array allocations before capturing HIP graphs:

```python
import warp as wp

wp.config.hip_graph_resident_arrays = True
```

---

## 4. Running MuJoCo Warp Benchmarks

Ensure `rocm_warp` precedes any installed Warp package on `PYTHONPATH`:

```bash
export PYTHONPATH="/path/to/rocm_warp:/path/to/mujoco_warp:$PYTHONPATH"
```

Example: running `unitree_g1_flat` (8,192 parallel worlds) with `testspeed`:

```bash
python -c '
import sys, warp as wp
wp.config.hip_graph_resident_arrays = True
from mujoco_warp.testspeed import main

sys.argv = [
    "testspeed",
    "/path/to/scene_mjx_flat_terrain.xml",
    "--clear_warp_cache=false",
    "--format=short",
    "--event_trace=true",
    "--measure_solver=true",
    "--measure_alloc=true",
    "--nworld=8192",
    "--nconmax=48",
    "--njmax=192",
    "--replay=/path/to/shuffle_dance.npz",
    "--override=opt.warn_overflow=~ITERATIONS|~LS_ITERATIONS",
]
main()
'
```

**Note on cold vs. warm runs:** The first run compiles and caches HSACO binaries in `WARP_CACHE_PATH` (`jit_duration` ~10–60 s depending on scene complexity). Run a second time with `--clear_warp_cache=false` to measure warm steady-state throughput (`jit_duration` < 1 s).

---

## 5. Verified R9700 (`gfx1201`) Performance Summary

Measured on AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB) with unmodified `mujoco_warp` (`01eb45d`) using the full nightly benchmark flags (`--event_trace=true --measure_solver=true --measure_alloc=true`), compared against the MuJoCo Warp nightly RTX PRO 6000 Blackwell (`B6000`) reference at the same commit (`01eb45d`) and latest nightly (`2026-12-03`):

| Benchmark | R9700 (`step/s`) | B6000 (`01eb45d`) | % of B6000 (`01eb45d`) | % of B6000 (`latest`) | Converged |
|---|---:|---:|---:|---:|---|
| `cloth_render` | `52,816` | `157,294` | **33.58%** | 33.67% | `32 / 32` |
| `myoarm` | `1,336,754` | `3,960,445` | **33.75%** | 26.27% | `8192 / 8192` |
| `three_humanoids` | `753,125` | `2,207,603` | **34.12%** | 30.40% | `8192 / 8192` |
| `unitree_g1_hfield` | `1,136,585` | `3,323,637` | **34.20%** | 33.43% | `8192 / 8192` |
| `franka_emika_panda` | `16,994,135` (`18.66M` no-trace) | `49,212,948` | **34.53%** | 35.15% | `32768 / 32768` |
| `sharpa_wave` | `923,764` | `2,599,645` | **35.53%** | 34.83% | `8192 / 8192` |
| `unitree_g1_flat` | `2,129,648` | `5,850,668` | **36.40%** | 34.74% | `8192 / 8192` |
| `aloha_clutter` | `237,820` | `638,136` | **37.27%** | 36.40% | `2048 / 2048` |
| `aloha_pot` | `1,760,016` | `4,698,324` | **37.46%** | 35.85% | `8192 / 8192` |
| `humanoid` | `4,201,889` | `9,984,767` | **42.08%** | 38.53% | `8192 / 8192` |
| `aloha_sdf` | `982,869` | `2,292,457` | **42.87%** | 42.11% | `8192 / 8192` |

All **11 / 11** runnable benchmarks exceed **33% of B6000 (`01eb45d`)** (`33.58% – 42.87%`) with 100% world convergence.

---

## 6. Overview of General `gfx1201` Optimizations

All optimizations are general compiler, native-runtime, and HIP graph-planner transforms (zero hardcoded kernel names, HSACO digests, or scene-specific constants):

- **HIP Graph Planner & Persistent Wave32 Solver** (`warp/_src/hip_graph_planner.py`, `warp/_src/hip_persistent_solver.py`):
  - Fuses conditional Newton `while`-loop bodies (sparse pyramidal, dense pyramidal, dense/sparse elliptic cone, and compact sparse elliptic up to `nv <= 64`) and their solver-init chains into single wave32-per-world (or 16-lane half-wave for `nv <= 16`) kernels with LDS-resident Hessian and constraint caches.
  - Fuses `zero_memset -> force_scatter`, RNE, passive, CACC, and Cholesky sideband chains.
- **Wave32 Tile Linear Algebra** (`warp/native/tile.h`, `warp/_src/hip_cholesky_wave_pack.py`, `warp/_src/hip_tiled_wave_pack.py`):
  - General wave32 unblocked Cholesky (`n <= 48`), fused triangular solve (`n <= 64`), register-only fused Cholesky+solve (`2..48`), and `block_dim=128` 4-worlds/WG packing.
- **Collision, CCD, SDF & Broadphase** (`warp/_src/codegen.py`, `warp/native/warp.cu`, `warp/_src/hip_broadphase_opt.py`, `warp/_src/hip_read_motion.py`, `warp/native/builtin.h`, `warp/native/vec.h`):
  - Default `__launch_bounds__` on `gfx1201` + RDNA 4 `min_blocks` relaxation (eliminating phantom 64 KB promoted-alloca LDS), `const&` for non-mutated `array_t`/`@wp.struct` `@wp.func` params, `-mllvm -amdgpu-inline-max-bb=20000`, hardware `fminf`/`fmaxf` + `-fapprox-func -freciprocal-math` (preserving subnormals), hoisted 2D grid-stride loops, read-only branch load sinking, and a multi-world dynamic-LDS pair-filter broadphase sibling.
- **Tendons, Actuation, Tactile Sensors & Island DSU** (`warp/_src/hip_tendon_wave.py`, `warp/_src/hip_wave_lds.py`):
  - Generalized `HipWaveLdsRowAccum` (`shape[1] >= 32`), 2D `_nogs` with 32-bit `tid2d`, wave32-cooperative coalesced 2D CSR row-copy, row-owned LDS write-staging & LDS `ds_add_f32` accumulation, and zero-length-array dead-branch specialization.
- **BVH & Mesh Raycast / Refit** (`warp/native/intersect.h`, `warp/native/mesh.h`, `warp/native/mesh.cu`, `warp/native/bvh.cu`):
  - Branchless `vec3_select` + precomputed Woop ray transform (eliminating 49 KB promoted-alloca LDS), `cur_node`-in-register BVH traversal with FMA AABB slab tests, and single-launch `mesh_refit_bvh_kernel` with sibling-only child loads and release/acquire fences.

---

## 7. Debugging, Verification & Ablation Controls

Each major `gfx1201` optimization can be toggled via environment variables for debugging or A/B verification:

| Environment Variable | Default | Effect when set to `0` |
|---|---|---|
| `WARP_HIP_GRAPH_PLANNER` | `1` | Disables all HIP graph planner passes (Pass 1–14). |
| `WARP_HIP_PERSISTENT_SOLVER` | `1` | Disables Pass 14 persistent wave32 Newton solver fusion (falls back to Pass 1–7). |
| `WARP_HIP_SOLVE_INIT_FUSION` | `1` | Disables Pass 11c / Pass 14b solver-init fusion. |
| `WARP_HIP_PAIR_FILTER_LDS` | `1` | Disables multi-world dynamic-LDS pair-filter broadphase sibling. |
| `WARP_HIP_GRAPH_PLANNER_STATS` | `0` | Set to `1` to log graph planner pass activation counts. |

### Running Warp Unit Tests

```bash
export HIP_VISIBLE_DEVICES=0
pytest warp/tests/test_codegen.py -q
pytest warp/tests/test_atomic.py -q
pytest warp/tests/test_math.py -q
pytest warp/tests/tile/test_tile_cholesky_no_mathdx.py warp/tests/tile/test_tile_solve_no_mathdx.py -q
pytest warp/tests/geometry/test_mesh_query_ray.py warp/tests/geometry/test_bvh.py warp/tests/geometry/test_mesh.py -q
```

### Troubleshooting

- **Stale kernel cache after editing `warp/_src/codegen.py` or `warp/_src/hip_*.py`**: clear or point `WARP_CACHE_PATH` to a fresh directory so modified codegen paths recompile.
- **GPU contention**: check `rocm-smi --showpids` before benchmarking to ensure no other KFD processes are sharing the GPU.
- **VRAM limits on 32 GB R9700**: very high-resolution multi-camera rendering scenes (e.g., `primitives` allocating an 18.5 GB single render buffer) may exceed 32 GB VRAM; reduce `--nworld` or `--render_width`/`--render_height` accordingly.
