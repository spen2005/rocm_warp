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

Measured on AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB) with unmodified `mujoco_warp` (`01eb45d`) using the full nightly benchmark flags (`--event_trace=true --measure_solver=true --measure_alloc=true`), compared against the MuJoCo Warp nightly RTX PRO 6000 Blackwell (`B6000`) reference at the same commit (`01eb45d`):

| Benchmark | R9700 (`step/s`) | B6000 (`01eb45d`) | % of B6000 (`01eb45d`) | Gain vs. 33% Milestone | Converged |
|---|---:|---:|---:|---:|---|
| `myoarm` | `1,796,644` | `3,960,445` | **45.36%** | +34.4% | `8192 / 8192` |
| `unitree_g1_hfield` | `1,509,308` | `3,323,637` | **45.41%** | +32.8% | `8192 / 8192` |
| `franka_emika_panda` | `22,503,169` | `49,212,948` | **45.73%** | +32.4% | `32768 / 32768` |
| `sharpa_wave` | `1,200,422` | `2,599,645` | **46.18%** | +30.0% | `8192 / 8192` |
| `humanoid` | `4,636,997` | `9,984,767` | **46.44%** | +10.4% | `8192 / 8192` |
| `aloha_clutter` | `298,943` | `638,136` | **46.85%** | +25.7% | `2048 / 2048` |
| `unitree_g1_flat` | `2,741,286` | `5,850,668` | **46.85%** | +28.7% | `8192 / 8192` |
| `three_humanoids` | `1,090,959` | `2,207,603` | **49.42%** | +44.9% | `8192 / 8192` |
| `aloha_pot` | `2,331,575` | `4,698,324` | **49.63%** | +32.5% | `8192 / 8192` |
| `cloth_render` | `79,847` | `157,294` | **50.76%** | +51.2% | `32 / 32` |
| `aloha_sdf` | `1,262,380` | `2,292,457` | **55.07%** | +28.4% | `8192 / 8192` |

All **11 / 11** runnable benchmarks exceed **45% of B6000 (`01eb45d`)** (`45.36% – 55.07%`) with 100% world convergence (`warp.tests.test_codegen`: 220/220 OK).

---

## 6. Overview of General `gfx1201` Optimizations

All optimizations are general compiler, native-runtime, and HIP graph-planner transforms (zero hardcoded kernel names, HSACO digests, or scene-specific constants):

- **HIP Graph Planner & Persistent Wave32 Solver** (`warp/_src/hip_graph_planner.py`, `warp/_src/hip_persistent_solver.py`, `warp/native/tile_cholesky.h`):
  - **Pass 14 / 14b**: Fuses conditional Newton `while`-loop bodies and their solver-init chains across dense/sparse pyramidal (`nv <= 48` and `48 < nv <= 96` `bchol96` with 16×16 block-sparse zero-tile skipping), dense/sparse elliptic, and compact sparse elliptic (`nv <= 64` with panel-4 blocked LDS Cholesky, `int8 lds_cdof[256]`, and uncapped `max_lds_contacts`). Uses exact-`kNv` LDS/Cholesky sizing, LDS-budget-aware `rc_cap`, unified Init+Loop (`init_pass`), fused `qfrc_constraint` + active-DOF compacted dense `H`, and 1-cycle `v_add_f32_dpp` + `v_readlane_b32` wave reductions.
  - **Passes 15–25**: Constant-flag dead-kernel & capture-local dead-buffer pruning (Pass 15/15b), row-LDS-atomic store-only + zero-memset bypass (Pass 16), CSR row-copy + SpMV fusion (Pass 17), dense contact Jacobian+update fusion (Pass 18), dense non-contact EFC fusion with 1-thread/world small-`nv` fast path (Pass 19), `kinematics2` LDS fusion (Pass 20), single-pass all-tendon transmission + actuator/tendon CSR SpMV fusion (Pass 21), LDS-coalesced shared-tree topological collapse (Pass 22), fused `deriv_smooth_vel` (Pass 23), fused `com_pos + camlight` (Pass 24), and Subwave-16 Cholesky for `n <= 12` (Pass 25).
- **Wave32 Tile Linear Algebra** (`warp/native/tile.h`, `warp/_src/hip_cholesky_wave_pack.py`, `warp/_src/hip_tiled_wave_pack.py`):
  - General wave32 unblocked Cholesky (`n <= 48`), fused triangular solve (`n <= 64`), register-only fused Cholesky+solve (`2..48`, including `n == 27` on `gfx1201`), and `block_dim=128` 4-worlds/WG packing.
- **Collision, CCD, SDF & Broadphase** (`warp/_src/codegen.py`, `warp/native/warp.cu`, `warp/_src/hip_broadphase_opt.py`, `warp/_src/hip_cjac_licm.py`, `warp/native/builtin.h`, `warp/native/vec.h`):
  - Wave32 filter compaction for filtered grid-stride loops and in-place Wave32 refill filter compaction (`block_dim=128`) for 1D non-grid-stride heavy kernels, elliptic `nmaxdim=3` CJAC LICM, `vec_t` `Length <= 8` register-select (eliminating 100% of LDS/scratch spills in `_sdf_narrowphase`), `rsqrtf` in `wp::normalize()`, and fast non-constant integer `mod`/`floordiv`.
  - Broadphase wave-level candidate compaction + batched emit, zero-bank-conflict 12B AoS `vec3` `s_xpos`, flattened preload, `int2` loads, packed `uint16_t` sleep flags, and 64 KB `block_dim=512` multi-world LDS.
- **Tendons, Actuation, Tactile Sensors & Small-Grid Reductions** (`warp/_src/hip_tendon_wave.py`, `warp/_src/hip_wave_lds.py`, `warp/_src/context.py`):
  - 256-col `HipWaveLdsRowAccum`, Wave32-coalesced CSR transpose-SpMV + hoisted `commit()`, 2-row packing & exact-grid launch for 2D row-LDS `f32`/`vec3f` atomics, wave-coalesced `vec_t<N, float>` atomics (`wp_hip_atomic_add_vec_noret`), small-grid cooperative `min`/`max` reduction (`_coop_minmax`), and dead-def sinking + unrolled 3-channel zero-fill for large 2D WO kernels.
- **BVH & Mesh Raycast / Refit** (`warp/native/intersect.h`, `warp/native/mesh.h`, `warp/native/bvh.h`, `warp/native/mesh.cu`, `warp/native/bvh.cu`):
  - Intra-wave butterfly XOR sibling merge + L2-coherent sibling loads (eliminating per-node `global_inv`), hoisted `edge_sum` + self-resetting `MeshDeviceBlock` (removing separate 4 B memset), early `min_t` Woop triangle cull, 1-entry register top-of-stack in `mesh_query_ray`, and FMA ray-AABB in `bvh_query_ray`.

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
