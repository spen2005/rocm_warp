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

| Benchmark | R9700 (`step/s`) | B6000 (`01eb45d`) | % of B6000 (`01eb45d`) | Gain vs. 45% Milestone | Converged |
|---|---:|---:|---:|---:|---|
| `cloth_render` | `86,520` *(up to `86,866`)* | `157,294` | **55.01%** | +8.4% | `32 / 32` |
| `franka_emika_panda` | `27,197,451` | `49,212,948` | **55.26%** | +20.9% | `32768 / 32768` |
| `myoarm` | `2,190,238` | `3,960,445` | **55.30%** | +21.9% | `8192 / 8192` |
| `aloha_clutter` | `360,419` | `638,136` | **56.48%** | +20.6% | `2048 / 2048` |
| `unitree_g1_flat` | `3,354,799` | `5,850,668` | **57.34%** | +22.4% | `8192 / 8192` |
| `three_humanoids` | `1,275,178` | `2,207,603` | **57.76%** | +16.9% | `8192 / 8192` |
| `humanoid` | `5,909,284` | `9,984,767` | **59.18%** | +27.4% | `8192 / 8192` |
| `unitree_g1_hfield` | `2,005,908` | `3,323,637` | **60.35%** | +32.9% | `8192 / 8192` |
| `sharpa_wave` | `1,618,781` | `2,599,645` | **62.27%** | +34.9% | `8192 / 8192` |
| `aloha_pot` | `2,980,603` | `4,698,324` | **63.44%** | +27.8% | `8192 / 8192` |
| `aloha_sdf` | `1,474,628` | `2,292,457` | **64.33%** | +16.8% | `8192 / 8192` |

All **11 / 11** runnable benchmarks exceed **55% of B6000 (`01eb45d`)** (`55.01% – 64.33%`, with 4 benchmarks above 60%) with 100% world convergence (`warp.tests.test_codegen`: 220/220 OK).

---

## 6. Overview of General `gfx1201` Optimizations

All optimizations are general compiler, native-runtime, and HIP graph-planner transforms (zero hardcoded kernel names, HSACO digests, or scene-specific constants):

- **HIP Graph Planner & Persistent Wave32 Solver** (`warp/_src/hip_graph_planner.py`, `warp/_src/hip_persistent_solver.py`, `warp/native/tile_cholesky.h`):
  - **Pass 14 / 14b**: Fuses conditional Newton `while`-loop bodies and their solver-init chains across dense/sparse pyramidal (`nv <= 48`, dedicated 4.8 KB-LDS 13-WG/CU block-diagonal sparse pyramidal solver with `bchol96` fallback, and `48 < nv <= 96` `bchol96` with 16×16 block-sparse zero-tile skipping), dense/sparse elliptic, and 7-WG/CU (`9,344 B` LDS) compact sparse elliptic (`nv <= 64` with algebraic rank-2 `condim == 3` cone Hessian, 4-column blocked LDS Cholesky, `int8 lds_cdof[256]`, and register-cached `qacc`). Uses wave32 scalarization (`readfirstlane`), dynamic LDS occupancy optimization (`kNoLdsBuf`, `lds_D` gating), fused single-pass coalesced Stage 0, exact convergence early-exit, and 1-cycle `v_add_f32_dpp` + `v_readlane_b32` wave reductions.
  - **Passes 8b–30**: Fused `rne + _qfrc_bias` (Pass 8b), 1-DOF full `passive` + zero-memset absorption (Pass 9b), packed multi-world dense/sparse solve-init + `pre2_zero` absorption (Pass 11d), constant-flag dead-kernel & capture-local dead-buffer pruning (Pass 15/15b), row-LDS-atomic + normalize + 2D consumer fusion with sound `Mesh.refit()` span-proven `skip_flush` (Pass 16/16b), CSR row-copy + SpMV fusion (Pass 17), dense contact Jacobian+update with `ballot32` zero-contact skip (Pass 18), dense & wave32 sparse non-contact EFC fusion (Pass 19/19b), `kinematics2` LDS fusion (Pass 20), single-pass all-tendon transmission + CSR SpMV (Pass 21), LDS-coalesced & level-parallel Wave32 shared-tree collapse (Pass 22), fused `deriv_smooth_vel` (Pass 23), level-parallel Wave32 / `lanes=16` full kinematics + `com_pos + camlight` (Pass 24/24b/24c/24d), Subwave-16 Cholesky for `n <= 12` (Pass 25), fused `crb + M` (Pass 26), full `euler` / implicit tail / 1D-flattened `advance` (Pass 27a/27c/27d), fused `fwd_actuation + _qfrc_smooth + xfrc_accumulate [+ chol16]` (Pass 28/28b/28c/28d), `fwd_velocity` (`com_vel + cacc + rne + _qfrc_bias`) mega-fusions (Pass 29/29c), and root-graph adjacent 2D per-world pair fusion (Pass 30).
- **ROCr Scratch Dispatch & Cold-Branch Two-Kernel Splitting** (`warp/_src/context.py`, `warp/_src/hip_cold_branch_split.py`):
  - Defaults `HSA_NO_SCRATCH_RECLAIM=1` before `wp_init()` to eliminate ROCr's `USE_SCRATCH_ONCE` synchronous CP-to-Host KFD interrupt overhead on high-scratch kernels, and enables `WARP_HIP_COLD_SPLIT=1` by default (Pattern 1 & Pattern 2 fast/slow splitting with wave32 work-stealing and outer-loop `wp_r_skip` resume).
- **Wave32 Tile Linear Algebra** (`warp/native/tile.h`, `warp/_src/hip_cholesky_wave_pack.py`, `warp/_src/hip_tiled_wave_pack.py`):
  - General wave32 unblocked Cholesky (`n <= 48`), fused triangular solve (`n <= 64`), register-only fused Cholesky+solve (`2..48`, including `n == 27` on `gfx1201`), half-wave DPP backward solves, and `block_dim=128` 4-worlds/WG packing.
- **Collision, CCD, SDF & Broadphase** (`warp/_src/codegen.py`, `warp/native/warp.cu`, `warp/_src/hip_broadphase_opt.py`, `warp/_src/hip_cjac_licm.py`, `warp/native/builtin.h`, `warp/native/vec.h`):
  - Wave32 filter compaction for filtered grid-stride loops and in-place Wave32 refill filter compaction (`block_dim=128`) for 1D non-grid-stride heavy kernels, elliptic `nmaxdim=3` CJAC LICM, `vec_t` `Length <= 8` register-select, `rsqrtf`/`rcpf`/`sqrtf`/`atan2` fast-math siblings, non-unrolled BVH/mesh spatial-query loops, and fast non-constant integer `mod`/`floordiv`.
  - Broadphase wave-level candidate compaction + batched emit, zero-bank-conflict 12B AoS `vec3` `s_xpos`, flattened preload, `int2` loads, packed `uint16_t` sleep flags, and 64 KB `block_dim=512` multi-world LDS.
- **Tendons, Actuation, Tactile Sensors & Small-Grid Reductions** (`warp/_src/hip_tendon_wave.py`, `warp/_src/hip_wave_lds.py`, `warp/_src/context.py`):
  - Tail-Zero-Split 16 KB LDS staging (`2 → 4 WGs/CU`) with 64b/128b nontemporal stores, SGPR 2D read-only row-pointer hoisting, LDS-cached read-only 2D arrays with 64-bit `ds_load_b64` loads, `amdgpu_waves_per_eu(16, 16)` 96-VGPR enforcement, 256-col `HipWaveLdsRowAccum`, Wave32-coalesced CSR transpose-SpMV, wave-coalesced `vec_t<N, float>` atomics, small-grid cooperative `min`/`max` reduction (`_coop_minmax`), and 128-bit nontemporal stores for large write-only 2D `vec4f`/`quatf` outputs.
- **BVH & Mesh Raycast / Refit** (`warp/native/intersect.h`, `warp/native/mesh.h`, `warp/native/bvh.h`, `warp/native/mesh.cu`, `warp/native/bvh.cu`):
  - Global address-space (`address_space(1)`) BVH/mesh loads (`global_load_*` instead of `flat_load_*`), value-passing `noinline` `mesh_query_ray_impl` (zero caller spills), front-to-back `bvh_query_ray` register descent, direct FMA AABB slab tests, zero-read intra-wave `bvh_store_node_xyz` refit stores, L2-coherent sibling loads, and self-resetting `MeshDeviceBlock`.

---

## 7. Debugging, Verification & Ablation Controls

Each major `gfx1201` optimization can be toggled via environment variables for debugging or A/B verification:

| Environment Variable | Default | Effect when set to `0` |
|---|---|---|
| `WARP_HIP_GRAPH_PLANNER` | `1` | Disables all HIP graph planner passes (Pass 1–30). |
| `WARP_HIP_PERSISTENT_SOLVER` | `1` | Disables Pass 14 persistent wave32 Newton solver fusion (falls back to Pass 1–7). |
| `WARP_HIP_SOLVE_INIT_FUSION` | `1` | Disables Pass 11c/11d / Pass 14b solver-init fusion. |
| `WARP_HIP_COLD_SPLIT` | `1` | Disables cold-branch two-kernel splitting for heavy CCD/narrowphase kernels. |
| `HSA_NO_SCRATCH_RECLAIM` | `1` *(auto-set)* | Set to `0` to re-enable ROCr per-dispatch scratch reclamation. |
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
