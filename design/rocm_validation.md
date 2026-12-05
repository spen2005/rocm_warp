# ROCm validation on the Radeon AI PRO R9700

The local reference is NVIDIA Warp `98d6b5ed5` (1.21.0.dev0). The initial AMD release is `ac56e32a9` (1.15.0+rocm10.2.0). The GPU runs ROCm SDK 7.14.1, targets gfx1201, and exposes Warp's `cuda:0` name. The initial MuJoCo Warp measurements used the unmodified checkout at `01eb45d02`. Later measurements below identify the downstream capability and solver changes. The test process loaded MuJoCo Core 4.0.2 from its locked CPython 3.12 wheel, SHA-256 `f99c59155792d7558af80cd4dd44dc04aa4564e5df614997993ada0ba568d677`.

## Pristine MuJoCo Warp acceptance

The primary integration target is the unmodified downstream `01eb45d02b457683de08e4d03db24c80dfc106b7` with its stock solver settings. Selecting the local Warp package through its existing `import warp` is the only backend change. At Warp `02d3c20ba` on HIP 7.14.1, R9700 model loading succeeds, but capturing the default pendula step raises `RuntimeError: Conditional graph nodes are not supported on HIP/ROCm` inside the solver's `wp.capture_while`. The independently built upstream CPU backend completes all four 16-step position/velocity comparisons against C MuJoCo on both pendula and humanoid with the stock settings at `rtol=atol=5e-5`. The stock GPU test inventory with JAX and headless EGL comprises 4,128 nodes. Eager `mjw.step` on the R9700 with the same unchanged defaults completes both trajectories and passes all 12 elementwise comparisons among GPU, upstream CPU and C MuJoCo. Stock captured-simulation throughput remains unavailable at this checkpoint.

At 64 steps on the pristine default models, integrated Warp `aed54e455` using eager GPU execution kept every qpos and qvel element within the same tolerance against C MuJoCo. GPU versus upstream CPU first exceeded the threshold for pendula velocity at step 50 (maximum absolute difference 1.22e−4). On humanoid, upstream CPU versus C and GPU versus CPU first exceeded tolerance at step 32. Their respective maximum absolute velocity errors were both 0.19944, compared with a GPU/C maximum of 7.54e−5. Both solvers reported a line-search iteration limit. The CPU reference used captured execution and both backends recorded `graph_conditional=True`.

Run `asv/rocm_mujoco_trajectory.py` with `--device cpu --write-reference cpu.npz` on upstream Warp, then `--device cuda:0 --compare-reference cpu.npz` using this package. Both runs use the stock solver by default. Add `--eager` to execute directly, or `--fixed-iterations` for the historical convergence-masked solver diagnostic. The output and newly saved reference archives record each model's effective `graph_conditional` value. Older reference archives remain readable and have unknown solver metadata.

The later fixed-iteration trajectories, speed results and portable solver patches below are diagnostic measurements. They use explicit solver options or a different downstream commit; their results do not satisfy the pristine integration acceptance gate.

The full pristine suite on this baseline completed 4,128 cases on the R9700, with 3,875 passed, 218 failed and 35 skipped. Upstream CPU completed 4,127 cases, with 4,072 passed and 55 skipped. The failures comprise 212 conditional-graph exceptions (including two propagated through JAX), five toolkit-version warnings promoted to errors, and one missing cylinder contact. Nine batched GPU processes aborted or took an illegal instruction, leaving 120 results outstanding in the initial pass. All 120 produced ordinary pytest outcomes on retry in smaller batches. The [case ledger](rocm_mujoco_cases.csv) retains separate columns for the baseline and subsequent candidate runs.

HIP 7.14.1 preconditional build `aed54e455` completed the same inventory with 3,876 passed, 217 failed and 35 skipped. The scoped contraction change fixes the cylinder contact. The 212 conditional exceptions and five toolkit-warning failures remain. The initial run recorded 3,962 distinct cases and a second run completed the 166 missing cases on the same native library.

The separate managed-loop candidate (native SHA-256 `518ce20426d5f945d9a370d7571c9225281f9b3043daf9b8ff731f8b2eff0121`) completed all 4,128 stock cases. There were 4,080 passes, 35 skips, three pytest failures and ten isolated SIGSEGVs. All 3,875 baseline passes still pass, and 205 baseline failures now pass. Four initial processes segfaulted and one aborted, leaving 21 cases for smaller-batch retries. Ten still segfaulted in their own processes, including seven `test_run_qacc_smooth` variants, two discrete pendulum step-equivalence variants, and the clamped force-range derivative case. GDB on stock `ForwardTest::test_run_qacc_smooth0` placed the crash inside HIP 7.14.1 during top-level conditional segment submission from `wp_cuda_graph_launch` to `hipGraphLaunch` on the second graph. Two tendon-waking cases returned graph creation or conditional insertion errors in a batch after two sleep/island cases. Both tendon cases passed when rerun in separate fresh processes. The ledger retains their failed batch outcomes. The remaining failure is the side-to-side cylinder case on this candidate, which predates the scoped contraction fix.

A separate exclusive official `three_humanoids` run tested the frozen device-controlled candidate (native SHA-256 `e1fd8ea1091b1a16a1176253a38236266263a7f5d75d9338ce4fa89ff428d173`) on the same R9700. Using unmodified testspeed at `01eb45d02`, 8,192 worlds, 1,000 steps, `nconmax=100`, `njmax=192`, event tracing, memory, solver and allocation measurement enabled, the result was 191,485.92 world-steps/s in 42.781 s, with all 8,192 worlds finite and 2,280,128,512 bytes total device memory reported. JIT took 44.980 s separately. Environment settings were `WARP_EXPERIMENTAL_HIP_HSA_CONDITIONAL=device` and `AMD_OPT_FLUSH=0`. The HIP host-worker candidate achieved 203,865.73 world-steps/s under the same benchmark settings. These are single runs. The full-suite counts above apply to the separate managed-loop build. The frozen native library predates checkout commit `3365af1a2`. Its exact source commit is unverified.


The [frozen device-controlled case ledger](rocm_mujoco_device_e1fd8ea1.csv) covers all 4,128 cases on native `e1fd8ea1`: 4,039 passed, 38 failed, 35 skipped and 16 crashed in fresh single-case processes (SIGFPE). All 46 missing outcomes after the initial grouped run were resolved by retry. The 38 pytest failures comprise 23 unsupported conditional copy shapes reporting a device-to-device requirement, 13 conditional-body kernels without a registered AMD code object, and two acceleration tolerance failures in the one- and two-world discrete flex drape fixture. The two tendon-waking cases failed both individually and after the two preceding sleep/island tests. GDB traced the isolated `test_run_qacc_smooth0` crash to ROCr `AcquireQueueMainScratch` during `hsa_queue_create` at capture time. The earlier managed-loop candidate's crash for this case occurred during replay. Relative to the managed-loop build, the frozen device build recovered the cylinder case, regressed 36 former passes to failures and six former passes to process crashes.


The frozen device-controlled continuation from `52f88f214` (native SHA-256 `61acea38fa6693514c80a2aa715b4a9b69865da47c33f05f8a4b1ec454085311`) completed the same exclusive stock benchmark at 216,182.87 world-steps/s in 37.894 s with all 8,192 worlds finite. JIT took 23.915 s, reported total device memory was 2,280,128,512 bytes and mean solver iterations were 2.67640. On this build, fresh stock tests for `run_qacc_smooth0`, the clamped force-range derivative and discrete pendulum step equivalence0 passed. The one-world discrete flex drape case still exceeded the acceleration tolerance (`rtol=0.1, atol=50`) after 20 steps for one of its 27 values. The largest violating absolute difference was 51.71835818 on each of the two frozen device-controlled binaries. The managed-loop candidate and upstream CPU passed this case.


With device-local conditional descriptors, frozen native `90eb573057febf8a55953eb1044601a686b3b2d417434ef785ad0278d60f6f34` from `98324ca29` completed the same official benchmark in 37.717 s (217,194.99 world-steps/s). All 8,192 worlds remained finite. Total device memory increased by 2 MiB to 2,282,225,664 bytes, JIT took 50.294 s and the reported mean iteration count was 2.67645. The 0.47% throughput difference from the previous frozen continuation is a single-run observation.


On `90eb5730`, 13 affected stock nodes were run one per fresh process. Five passed: both tendon-waking cases, Cholesky variants 0 and 2, and deterministic graph capture variant 0. The other six Cholesky variants (1, 3, 4, 5, 6, 7) and both flex-candidate tie-breaking tests failed at conditional capture with an ambiguous native rocPRIM kernel object. These 13 cases do not provide a full-suite coverage count for this later native build.


The [full stock case ledger for `1c96baae8`](rocm_mujoco_device_ac3b146c.csv) records **4,091 passed, 35 skipped and 2 failed** on the R9700 with HIP 7.14.1, native SHA-256 `ac3b146c82013e4b9f68fce4c81271cda7e6d65f26872fc414ebccd5853a45b5`. The unmodified `01eb45d02` checkout used an independent runtime snapshot, initially empty shader cache, `WARP_EXPERIMENTAL_HIP_HSA_CONDITIONAL=device` and `AMD_OPT_FLUSH=0`. All 4,128 cases produced outcomes on the first pass in 173 batches, with zero crashes, timeouts or missing results. Every one of the 4,039 earlier `e1fd8ea1` passes remained green. All 16 preceding SIGFPE cases and 36 conditional copy/kernel registration failures now passed. The remaining failures are `test_discrete_flex_drape_multistep_parity0` and `…parity1`. The one- and two-world fixtures both exceeded the stock acceleration tolerance on one of 27 components in world 0 after 20 steps, with maximum violating absolute error 51.71835818 (`atol=50, rtol=0.1`). Position and velocity checks for that world passed. The 35 skips retain their individual reasons in the ledger. Throughput figures for the other native hashes above are separate measurements.


The [independent integrated-runtime ledger](rocm_mujoco_device_b77763ef.csv) covers a fresh run on `6692f3caaa3bfeeccd2535a235462051934ed579`, native SHA-256 `b77763ef63316d4942537c07be528e31329b3e9a6b9459bef3b2c5c20f05e7ef`. The R9700 ran HIP 7.14.1 with GPU conditional control, ordinary graph allocation, the default host-transfer threshold, and a new empty kernel cache. The unchanged downstream `01eb45d02` returned **4,091 passed, 35 skipped, and 2 failed** on the first pass over 4,128 cases in 173 batches. The byte-for-byte match with the earlier case ledger includes every outcome and reason (CSV SHA-256 `01afd5599230a79082a3d1b554917595766eb8c87aabb8277b080b5a78cd125d`). Both flex drape runs again exceeded the 20-step world-0 acceleration tolerance on one component with maximum violating absolute error 51.71835818. Each case produced an outcome in the initial batch, with zero process crashes or timeouts. The frozen native hash was rechecked and the stock checkout remained clean after the run.


A disposable trace of the stock side-to-side cylinder collision reproduced the missing contact on the R9700 and the expected contact on upstream CPU. At the first EPA face both backends have identical float32 vertices and normal. Their first measured difference is the plane projection numerator `wp.dot(normal, p2)`, −0.0399994813 on HIP and −0.0399994850 on CPU. An IEEE single-precision fused multiply-add reproduces HIP. NVIDIA NVRTC 12.8 compiling the standalone Warp vec3 dot expression for compute_80 with the default `--fmad=true` also fuses its final product. The first branch difference occurs when adding vertex 9. Face 23 is coplanar with the new support point in exact arithmetic. HIP computes its projected axial coordinate one float32 ULP away from the common vertex coordinate, producing a visibility residual of 2⁻²². CPU computes zero. The stock face-deletion threshold is 1e−10. A replay on both backends using the same recorded vertices reproduced the split. For the reduced projection, the sm_80 cubin emitted by NVRTC 12.8 uses a fused cross-product term and correctly rounded division. Replaying that instruction order on both recorded input triples reproduced the HIP projection and residual. At vertex 10 the algorithms have accumulated 31 and 28 face records respectively. At vertex 13 the axial component of the chosen support difference is about 2 on HIP and 0 on CPU. HIP exhausts its 181 face slots at vertex 25, while CPU converges at vertex 29. This trace identifies a floating-point-sensitive capacity limit in the stock algorithm. The full CUDA kernel's contact count still requires hardware validation.

### Elementwise floating-point contraction

Warp candidate `547eb9d4f` allows the HIP compiler to fuse separate float32 and float64 scalar or vector multiply/add/subtract operations with `fuse_fp=True`. Compound geometry routines retain their existing contraction setting. With inputs `(1 + ε, 1 − ε, −1)` for the relevant type's machine epsilon, CUDA NVRTC 12.8 emits a single FFMA in the actual generated FP32 forward kernel for `p = a * b; y = p + c`. With fusion disabled it emits a multiply and a separate add. R9700 bit checks produced −ε² for fused FP32/FP64 and positive zero for unfused FP32/FP64 and both FP16 modes. Both scalar and vector kernels passed. A pre-fix serialized graph with an incompatible packaged binary and a prior guest cache generated a new HIP binary, produced the fused result and reused its cache on the next load.

On HIP 7.14.1 the candidate passed all 258 pristine MuJoCo collision tests, including side-to-side cylinder contact and mesh translation, and all 12 stock eager trajectory comparisons. All 482 selected numerical, adjoint, matrix, FP16/BF16, option, geometry and APIC tests passed. The nine original upstream mesh query tests also passed with default contraction and USD assets. The gfx1036 integrated GPU, with `AMD_OPT_FLUSH=0`, passed the same six scalar/vector dtype and fusion checks and both cylinder and mesh-translation fixtures.

The following are median R9700 device microseconds per kernel. Each graph contains 32 multiply/add kernels over 1,048,576 entries. Two runs per build, each with 11 samples, used populated inputs and checked every output element. The two old-build runs had different medians. No measured CUDA hardware ratio is available.

| Element type | Old run 1 | Old run 2 | Candidate run 1 | Candidate run 2 |
| --- | ---: | ---: | ---: | ---: |
| FP32 scalar | 15.81 | 11.27 | 11.27 | 11.26 |
| FP32 vec3 | 25.05 | 27.59 | 27.54 | 27.55 |
| FP64 scalar | 23.21 | 19.00 | 18.99 | 19.00 |
| FP64 vec3 | 169.51 | 168.10 | 167.33 | 167.34 |

## Direct checks and acceptance criteria

| Check | Acceptance criterion | Local upstream CPU | Initial AMD release on R9700 |
| --- | --- | --- | --- |
| FP32 SAXPY, copy, zero | Exact for every element after each of five batches at lengths 1, 65,536, and 1,048,576 | 9/9 | 9/9 |
| Downstream math and kinematics | Pass 27 math and 4 kinematics tests using their original assertions | 31/31 | 31/31 |
| Kernel capture and replay | Increment a 2-element integer buffer. Expect (1,1) after capture and (4,4) after three replays | Untested individually | Passed |
| Downstream graph stepping | Ten captured simulation steps, qpos/qvel versus C MuJoCo at atol=rtol=1e−5, solver iteration counts exact. Four integrators, two damping choices, one or two worlds | 16/16 | Failed first case. All 8 qpos values stayed at their initial values, maximum absolute error 0.01029313 |
| Uncaptured simulation with device printing enabled | Advance a pendulum for ten steps and compare its state with C MuJoCo | Untested individually | HIP launch error 401 in the time-update kernel |
| Same graph stepping suite with buffered device printf | Same 16 unmodified tests and tolerances, fresh kernel cache | N/A | 16/16 with a diagnostic HIPRTC wrapper that adds `-mprintf-kind=buffered` |

AMD's compiler supports two printf lowering modes. Its hostcall implementation requires PCIe atomics. On this host an overflow-reporting kernel that contains a printf can fail to launch even when no overflow occurs. Removing only the overflow warnings in a diagnostic pendulum model produced the C MuJoCo result in captured and direct execution. The wrapper result above tests a compiler flag on the baseline release. A fresh-cache run on the integrated build is a separate acceptance gate.

## Public API performance baseline

Values are median wall-clock microseconds per operation, five batches of 32 calls. Allocation, warm-up, module compilation and output checking take place outside the timed region. Timings include Python dispatch and the final device synchronization for each batch. The input arrays contain small integers represented exactly in FP32. Ratio is AMD elapsed time divided by local upstream CPU elapsed time.

| Elements | Operation | Upstream CPU (µs) | AMD release R9700 (µs) | AMD / CPU |
| ---: | --- | ---: | ---: | ---: |
| 1 | SAXPY | 6.94 | 38.04 | 5.48 |
| 1 | Copy | 1.34 | 84.03 | 62.7 |
| 1 | Zero | 0.47 | 7.66 | 16.3 |
| 65,536 | SAXPY | 9.76 | 17.63 | 1.81 |
| 65,536 | Copy | 3.31 | 32.94 | 9.95 |
| 65,536 | Zero | 1.53 | 8.17 | 5.34 |
| 1,048,576 | SAXPY | 93.68 | 396.93 | 4.24 |
| 1,048,576 | Copy | 61.91 | 99.77 | 1.61 |
| 1,048,576 | Zero | 71.92 | 136.84 | 1.90 |

An independent training process already occupied the R9700. GPU busy was 100% before the run. These observations quantify performance under contention. Acceptance of a GPU speed regression requires measurements across comparable idle GPU runs and a reference CUDA GPU. The workstation has no CUDA GPU.

On the separate gfx1036 integrated GPU, Linux HIP 7.14 and 7.17 lost device-memory writes when a kernel completed and the GPU idled before the next operation. A 32-element native HIP kernel returned zeros after a 10 ms delay. Warp eager launches, graph replay and a native inclusive scan reproduced the loss. Synchronizing after the idle interval did not restore the output. The [ROCm driver issue](https://github.com/ROCm/rocm-systems/issues/13469) traces the problem to agent-scope dispatch releases and coarse-grained graphics power gating.

On Linux HIP 7.14 and 7.17, when all HIP-visible GPUs are gfx1036 and the user has not set `AMD_OPT_FLUSH`, Warp sets it to `0` before initializing HIP. Normal child processes inherit this setting. Explicit values are preserved. For mixed GPU inventories, set `AMD_OPT_FLUSH=0` before starting the process to use gfx1036 alongside other GPUs. A HIP runtime initialized earlier by another library can already have frozen its fence policy. On the affected architecture and runtime versions, Warp verifies the actual release-scope fields of two consecutive AQL dispatch packets once at initialization. This catches HIP clients that initialized the runtime with a different setting. Device enumeration preserves ordinals, while default device selection prefers a GPU able to execute work and falls back to the CPU. The R9700 (gfx1201) can run with its ordinary environment on the same host. HIP applies the variable to every GPU in a process where it is set. On gfx1036, ten eager launches, ten graph replays and ten scan/sort iterations each produced exact integer results after a 10 ms idle interval. Median GPU time for a one-kernel graph replay over 32 and 32,768 integers was 5.14 and 12.47 microseconds with system releases, compared with 4.14 and 9.61 microseconds with the unsafe runtime default (seven measured batches of 100 replays).


## Integrated Warp 1.21 on gfx1201

The forward port passed 16/16 downstream graph-stepping cases with the default overflow warnings and a clean kernel cache. The local 1.21 CPU reference passed the same tests. On the R9700 the forward port also passed 27 math tests, 4 kinematics tests, 9 BVH tests, and 7 upstream R9700 tests of stream or event handoff and memory pool usage. PyTorch 2.12.0+rocm7.14.1 passed all 9 selected zero-copy/view tests (4 R9700, 5 CPU). The GPU selection covered slices, remaining storage capacity, zero strides and zero-copy sharing.

| Operation | Elements | Integrated R9700 (µs) | Integrated / AMD release elapsed time |
| --- | ---: | ---: | ---: |
| SAXPY | 1 | 38.20 | 1.00 |
| Copy | 1 | 38.40 | 0.46 |
| Zero | 1 | 8.05 | 1.05 |
| SAXPY | 65,536 | 16.10 | 0.91 |
| Copy | 65,536 | 8.44 | 0.26 |
| Zero | 65,536 | 7.63 | 0.93 |
| SAXPY | 1,048,576 | 391.91 | 0.99 |
| Copy | 1,048,576 | 95.98 | 0.96 |
| Zero | 1,048,576 | 140.38 | 1.03 |

All 9 integrated measurements used the same benchmark and exact checks as the initial release. A separate native HIP program using device events measured 172.28, 176.18 and 9.82 µs for the largest SAXPY, copy and zero operations on the same shared R9700. Its ranges across five batches were 116.20–292.91, 11.28–260.13 and 9.26–20.54 µs respectively. These wide ranges and the different timing boundary limit direct interpretation.

### Constrained MuJoCo simulation throughput

Each run used the unmodified downstream `mujoco_warp.testspeed` CLI on `pendula.xml`, 8 worlds, 16 steps, zero control noise, and `opt.graph_conditional=False`. This exercises native graph replay and the constrained solver. HIP exposes ordinary graphs on this device. Requests for conditional graph nodes fail explicitly. The downstream simulator's unconditional graph mode uses its own convergence masks.

| Counterbalanced series | Initial AMD release (world-steps/s) | Forward integration (world-steps/s) | Forward / release median |
| --- | --- | --- | ---: |
| Before slice-check optimization | 60.45, 56.61, 52.03 | 18.84, 31.05, 25.41 | 0.45 |
| With optimized release-mode slice checks | 51.11, 51.65, 55.26 | 52.33, 51.61, 53.61 | 1.01 |

Both series used run order A, B, B, A, A, B with warmed caches. Every run converged in 8/8 worlds with mean solver iterations 1.75 and mean constraints 4.375. All runs shared the R9700 with an existing training job. These results apply to this workload and hardware.

Both graphs contain 1,355 nodes, 1,753 identical edges and 1,278 kernel dispatches with identical grid and block dimensions. Before optimization, compiled code-object metadata identified hidden printf-buffer arguments on 438 dispatches per step versus 4 in the release (1,277 dispatches identified). The generated diagnostic for a zero slice step introduced this overhead in release-mode kernels. Retaining the invalid-step trap and limiting the diagnostic to debug builds reduced the count to 4. Explicit user printf remains available. The ordinary graph tests for humanoid, pendula, constraints, and collision models and all 5 `step2` reference cases also passed.

Reproduce the simulation throughput test with the same environment and the following command.

```bash
python -m mujoco_warp.testspeed mujoco_warp/mujoco_warp/test_data/pendula.xml \
    --nworld=8 --nstep=16 --noise_std=0 --override=opt.graph_conditional=False --format=json
```

The combined build at `c18e428c4` (native SHA-256 `3f328fb48e0112a911d26aca4284427ede8734a7d291896100a0eb81b2887188`) was remeasured against the AMD 1.15 reference after the graph-memory fixes. Both used MuJoCo Warp `12edb0d4` and the same fixed-iteration solver. The final A/B/B/A/A/B sequence measured release rates of 50.69, 50.25 and 51.83, and candidate rates of 50.79, 50.35 and 55.17 world-steps/s. The median throughput ratio was 1.002. The migration's own GPU tests paused at a batch boundary. All runs again converged in 8/8 worlds with the same iteration and constraint counts.

The CLI's device-wide free-memory delta was 166 MiB in the AMD release runs and 440 MiB in the final runs. A separate per-process measurement read the Linux KFD `vram_<gpu_id>` counter and queried HIP pool attributes at model construction, capture, and replay. It showed that before model construction the release already held 208,392,192 bytes, while the final build deferred GPU initialization. Both consumed 239,329,280 bytes after model construction. After the first and sixteenth replay the release held 304,394,240 bytes and the final build held 304,422,912 bytes, a difference of 28 KiB. Both reported 128 MiB reserved in the default pool with a 354,722-byte high-water mark for live allocations. HIP reported the same 44 MiB graph-pool peak in each process. The two captured graphs each contained 32 allocation nodes, 32 free nodes, 1,278 kernels, 11 memory sets and two copies.

### Downstream solver and CPU reference

At MuJoCo Warp `dd0853c4`, the stock GPU CLI selected the fixed-iteration solver by capability. It reached 49.27 world-steps/s for the same pendula workload without a manual option, with all 8 worlds converged and the same mean iterations and constraint count. The complete downstream `mujoco_warp/_src` test collection using this model configuration and the upstream Warp CPU reference finished with 4,053 passes and 62 skips across 4,115 cases. GPU-dependent test parameterization changes the candidate collection to 4,116 cases.

Deterministic flex simulation exposed a race in the downstream PCG update. Every thread read the prior inner product from a location that lane zero also overwrote. With 128 threads per block, 1,504 of 22,016 search-direction entries returned 2 instead of 44 during a repeated launch of the unmodified kernel. Downstream `12edb0d4` uses a one-element collective tile load before the overwrite. The exact direction/inner-product regression and three flex determinism tests passed on both the R9700 and the upstream CPU reference (4/4 each). This supports the original run-to-run bitwise comparison without changing tolerances. On the pristine `01eb45d02` kernel and integrated Warp `aed54e455`, a separate test used 2,048 worlds and 172 degrees of freedom with an exact expected direction value of 44. The R9700 produced 14,336 incorrect direction entries in 33,816,576 checks across 96 launches, with at least one error in 89 launches. Every inner-product result was 172. The same upstream CPU workload passed all checks. The 128-world case happened to pass on both backends in 12 launches each. These runs call the unmodified tiled kernel directly without graph capture.

On the shared R9700, a warm A/B/B/A trial of the PCG update with 128 worlds, 172 DoFs, 128 threads, seven batches of 32 launches per trial, took 41.80/33.89/71.17/86.06 µs per launch respectively (A = original, B = repaired). Each performance batch also verified all 22,016 search directions. The ranges overlapped substantially.

Captured 16-step trajectories were compared at every step against both the built upstream CPU backend and C MuJoCo. The seeded fixtures used `qvel_noise=0.01`, `ctrl_noise=0.1`, the fixture’s internal seed 42, one world, and fixed-iteration graph replay. Each qpos/qvel array passed all three pairwise comparisons at `rtol=atol=5e-5`, the base tolerance in the downstream forward tests. This is the maximum absolute difference over all components and time steps.

| Model | Field | R9700 vs C | Upstream CPU vs C | R9700 vs upstream CPU |
| --- | --- | ---: | ---: | ---: |
| Pendula | qpos | 5.26e-7 | 5.26e-7 | 3.87e-7 |
| Pendula | qvel | 4.68e-6 | 3.96e-6 | 2.86e-6 |
| Humanoid | qpos | 1.24e-6 | 6.10e-7 | 9.02e-7 |
| Humanoid | qvel | 6.01e-5 | 4.64e-5 | 5.08e-5 |

After the host reboot, the same 12 trajectory comparisons passed again on HIP 7.14.1. This run used an independently rebuilt upstream CPU reference at `98d6b5ed5`, candidate `69560efa5` (native SHA-256 `8ef66a2ad206e583afc4ffd329c635f86ec87c81b7aa4eb4ae9bd8ec1cf65481`), and downstream `1274afad`. All maxima reproduced to the precision shown above. Eleven targeted model initialization, cylinder and heightfield regressions passed in 20.47 seconds. The complete downstream collection with the AMD JAX plugin and R9700 headless EGL comprises 4,131 nodes on downstream `1274afad`. The separately pinned full-suite candidate is `02d3c20ba`, native SHA-256 `b91a6981431221b73d0d38368f4e0be3e05572ad634ee2b59ee290d7098b2a98`.

A further 64-step fixed-iteration run on downstream `1274afad` kept all R9700 qpos/qvel elements within the same C MuJoCo tolerance for both models. All pairwise pendula comparisons also passed. For humanoid the upstream Warp CPU reference first exceeded the C tolerance at step 32 and reported a line-search iteration limit. Maximum absolute CPU/C differences across the 64 steps were 7.03e-4 for position and 0.19944 for velocity. The R9700/C maxima were 1.87e-6 and 6.01e-5, and R9700/CPU maxima were 7.03e-4 and 0.19945. Thus the 16-step three-way result has an observed horizon limit.

To reproduce the historical fixed-iteration run, use NumPy, MuJoCo 4.0.2, and the same MuJoCo Warp checkout and its dependencies in both runs. Point `REFERENCE_WARP` at a source-built upstream CPU checkout containing its native libraries. Each run prints maximum absolute errors and validates every element at every step. The reference file also contains the C MuJoCo trajectory so that the candidate run can verify both workloads started identically.

```bash
results=$(mktemp -d)
PYTHONPATH="$REFERENCE_WARP:$PWD/mujoco_warp${PYTHONPATH:+:$PYTHONPATH}" \
  python rocm_warp/asv/rocm_mujoco_trajectory.py --fixed-iterations --device cpu --write-reference "$results/cpu.npz"
PYTHONPATH="$PWD/rocm_warp:$PWD/mujoco_warp${PYTHONPATH:+:$PYTHONPATH}" \
  python rocm_warp/asv/rocm_mujoco_trajectory.py --fixed-iterations --device cuda:0 --compare-reference "$results/cpu.npz"
```

### Convex and heightfield collisions

Perpendicular cylinder side contact reproduced a downstream expanding polytope algorithm (EPA) scratch-buffer exhaustion on AMD Warp 1.15 and 1.21 with HIP 7.14 and 7.17. The CPU reference reported one contact at signed distance −0.00999987. The original GPU solver returned zero contacts when expanded faces filled all 181 slots. Downstream `cb49d7ea` reclaims deleted faces in place when the buffer fills. The complete GJK suite, new constrained-scratch regression, and six cylinder tests passed on the built upstream Warp CPU reference, R9700 with HIP 7.14, and R9700 with HIP 7.17 (59/59 on each configuration). The constrained-scratch regression failed against the original source on both CPU and GPU.

A warm A/B/B/A trial used 16 worlds and seven batches of 16 captured collision launches per process, with synchronization after each batch. End-on cylinder contact returned 64 contacts at depth 0.01 for all builds. Median batch times per launch were 5.185/5.232/5.134/5.601 ms in trial order (A = original, B = repaired). Side-on contact on the repaired build returned the expected 16 contacts at depth 0.01, measured at 6.828 and 7.144 ms per launch. The original returned zero contacts for this workload and was excluded from its timing comparison. An independent training job shared the adapter.

Three heightfield collision tests on HIP 7.14 failed when loading the captured `ccd_hfield` device kernel (error 401). On the same R9700, replacing only the runtime with HIP 7.17.26434 allowed all five tests for contact limits, sparse subgrids and overflow to pass using the exact same 7.14-compiled GPU binaries. The integrated Warp printf changes also passed all five on HIP 7.14 with freshly compiled kernels. ROCm fixed duplicate printf metadata decoding in its newer runtime. [AMD runtime fix](https://github.com/ROCm/rocm-systems/commit/d9b5c94e544e3d8acf1449c4db7d4824419ce3d7)

### JAX on Radeon

The official AMD JAX 0.8.2 PJRT plugin for ROCm 7.2.1 ran on the R9700 with the local HIP 7.14.1 runtime. The upstream Warp JAX test class passed 130 tests and skipped two multi-GPU tests with one visible device. This includes actual GPU kernel and callable dispatch, data type and device mapping, staged and ordinary graph replay, foreign-runtime rejection, zero-copy DLPack, and reverse-mode differentiation. All 16 GPU autodiff cases passed, including the six square-gradient cases that originally found a native `pow(x, 1)` error. A separate direct probe found that the original native implementation changed 60,928 of 65,536 integer-valued FP32 inputs for that identity. The corrected native implementation passed the exact checks. The downstream JAX tests passed on both pendula and humanoid using fixed-iteration graphs. The two cases requesting conditional graph nodes raised the documented HIP capability error.

The benchmark below uses public API calls on 1,048,576 FP32 values. Each row reports seven batches of 32 operations with warm JITs. Array views preserve pointer identity in both directions. The kernel and every graph mode produced exactly the same values as NumPy and the independent JAX multiply. The first two rows measure the Python view operations. GPU computation timings include dispatch and final completion. Concurrent GPU activity produced wide batch ranges.

| Operation | Median µs | Batch range µs | Elapsed relative to native XLA |
| --- | ---: | ---: | ---: |
| `from_jax` | 10.65 | 10.46–18.39 | — |
| `to_jax` | 302.81 | 116.92–593.64 | — |
| `native_xla` | 162.34 | 52.30–258.28 | 1.00× |
| `jax_kernel` | 255.87 | 131.00–362.72 | 1.58× |
| `NONE` | 184.57 | 151.42–347.89 | 1.14× |
| `JAX` | 193.70 | 168.54–343.35 | 1.19× |
| `WARP` | 308.71 | 121.02–398.19 | 1.90× |
| `WARP_STAGED` | 514.46 | 169.88–1312.58 | 3.17× |
| `WARP_STAGED_EX` | 799.15 | 498.32–1429.48 | 4.92× |

The identical upstream CPU reference JAX test class passed 74 tests with two multi-GPU skips. With both AMD adapters visible, the AMD JAX plugin listed the R9700 only. With only gfx1036 visible it reported that it found no supported devices.

Install the ROCm JAX plugin compatible with the device, then run these commands using a new Warp kernel cache.

```bash
export JAX_PLATFORMS=rocm,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m pytest -q rocm_warp/warp/tests/interop/test_jax.py::TestJax
python rocm_warp/asv/rocm_jax_baseline.py --device cuda:0
python -m pytest -q mujoco_warp/mujoco_warp/_src/jax_test.py
```

## Reproduction

Use a Python environment with the dependencies pinned by the downstream checkout. Set `ROCM_PATH` to the matching development SDK. The commands below run from the parent of the Warp and MuJoCo Warp repositories. Each candidate needs its matching native libraries. Cache compilation options differ between builds, so use a fresh cache for each build.

```bash
export HIP_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/rocm_warp:$PWD/mujoco_warp${PYTHONPATH:+:$PYTHONPATH}"
export WARP_CACHE_PATH="$(mktemp -d)"
python -c 'import warp as w, mujoco_warp as m, mujoco; d=w.get_device(); print(w.__file__, m.__file__, mujoco.__version__, d.name); assert d.is_hip and "R9700" in d.name'
python -m pytest -q mujoco_warp/mujoco_warp/_src/math_test.py mujoco_warp/mujoco_warp/_src/smooth_test.py mujoco_warp/mujoco_warp/_src/forward_test.py -k 'math_test or test_kinematics or test_step_no_constraint_rows'
python rocm_warp/asv/rocm_baseline.py --device cuda:0
```

For a source-pinned CPU reference, replace the first PYTHONPATH entry with the built upstream checkout, pass `--cpu` to downstream pytest, and pass `--device cpu` to the benchmark.

To reproduce the native HIP device-event comparison on gfx1201, build and run the benchmark from the same shell.

```bash
"$ROCM_PATH/bin/hipcc" -std=c++17 -O3 --offload-arch=gfx1201 rocm_warp/asv/rocm_native_baseline.hip -o /tmp/rocm_native_baseline
/tmp/rocm_native_baseline 0
```

The opt-in FP32 atomic candidate at `40450fa7d`, native library `2637c79b`, completed the full R9700 downstream suite on HIP 7.14.1 with a fresh cache, ordinary graph allocations and the device conditional backend. Its 4,128 outcomes and normalized failure reasons matched the [previous ledger](rocm_mujoco_device_b77763ef.csv) byte for byte (SHA-256 `01afd5599230a79082a3d1b554917595766eb8c87aabb8277b080b5a78cd125d`). There were 4,091 passes, 35 skips and two flex drape failures. All 173 subprocess batches finished, with zero crashes, timeouts or missing cases. The native binary hash was verified before and after. The subsequent integrated native library `a6289606` separately passed the mixed-device dispatch-fence test and all nine isolated-gfx1036 atomic, reusable-command and debug-tile tests without a user-provided fence setting.

The frozen `61987fde2` source, native library SHA-256 `a6289606d21136e62178155876b76667e670a85cd7e8556848c4306f451d5149`, passed the same 4,091 cases with 35 skips and the same two flex drape failures on R9700. This run included 27-row Cholesky, opt-in FP32 atomics, device conditional replay and graph-resident temporaries together, with 4,128 unique results in 173 batches. The output ledger matched the preceding ledger byte for byte. No missing results or process failures were observed. Separately, all 126 tests in the Warp deterministic package passed on the CPU/gfx1036 configuration with FP32 coalescing enabled.

### Installed two-index FP32 candidate

The Linux x86-64 wheel built from `c3d81bbf2` has SHA-256 `140cdaf655dcc1eab0a10482b9443b66e6fefa2a2d7bd964e00b1d0ace942296`. Its packaged native library has SHA-256 `c3f6bf0a46bc90de82a1b4c67ba37b02885feb1b00f1546834d0bb9f5b149aeb`. The loader found HIP 7.14.1 from the active Python environment with ROCM_PATH, LD_LIBRARY_PATH and AMD_OPT_FLUSH unset and only gfx1036 visible. The installed frontend's full audit CSV matched the source matrix byte for byte. All 251 atomic, deterministic scatter and conditional graph tests passed with device-controlled conditionals and wave-local FP32 atomics enabled.

Unmodified MuJoCo Warp `01eb45d02` imported the installed package outside both source trees. The stock captured pendula and humanoid solvers ran for 16 steps. All position and velocity elements passed the C MuJoCo comparison with ordinary graph allocations. A second run enabled resident graph arrays and checked each step against both C MuJoCo and the saved upstream Warp CPU trajectory using `atol=rtol=5e-5`. Both models used conditional graphs. The largest absolute velocity differences occurred on humanoid, 7.54e-5 against C and 5.77e-5 against upstream CPU, within the combined relative and absolute tolerance. These tests cover an isolated wheel installation and use the existing ROCm SDK dependencies.

The HIP 7.14 AOT module suite on CPU and gfx1036 passed 32 tests with three skips. The graph tests exercise source recovery after damaging the packaged GPU binary, binary-only replay without the optional generated source, and rejection of source export for unverifiable unhashed modules.

R9700 downstream acceptance of the two-index optimization used frozen `dfb026b90`, GPU-controlled conditionals, resident arrays and opted-in local atomics. All 173 batches completed. Every one of the 4,128 distinct cases matched the preceding one-index run including normalized diagnostics (ledger SHA-256 `01afd5599230a79082a3d1b554917595766eb8c87aabb8277b080b5a78cd125d`). The results were 4,091 passed, 35 skipped and the same two single-/two-world flex drape acceleration failures. No nodes were missing and no retries were required. Native SHA-256 matched before and after.

The follow-up wheel at `64bdd9788` (SHA-256 `ed57b40ac078f3dc6c2a9ef957bc967151b77838d4b41bac140e4a9ba35f98ad`) passed 293 of 304 atomic, deterministic scatter, conditional capture, AOT and cluster test cases with 11 skips on CPU/gfx1036. It passed the same captured, resident-array pendula and humanoid comparisons to C MuJoCo and upstream CPU. CUDA 13.5 compilation and host-only cluster tests passed seven of 16 cases with nine GPU-dependent skips.

### Full R9700 suite with wave32 triangular solve and FP contraction

Frozen Warp `875d0aad9` and pristine MuJoCo Warp `01eb45d02` completed 4,128 cases in 173 batches on the R9700 with HIP 7.14. The [per-case ledger](rocm_mujoco_device_875d0aad9.csv) records 4,093 passes and 35 skips, with zero failures, crashes, missing cases or retries. Its SHA-256 is `33c66bbade0839a245a1d7105f029eda2d9941e83b5d59ab8777b9573d37e02d`. Relative to the full `dfb026b90` run, only the two formerly failing discrete flex drape cases changed outcome. Each skip reason was preserved. Tests used device-controlled conditionals, resident graph arrays, local FP32 atomic folding and AMD_OPT_FLUSH=0. The checked native library before and after testing had SHA-256 `edabff2c7fdeaa039a16a6ff3a6a537595ee59363691c211c024ab5b2da100c9`. The benchmark on this build averaged 369,928 world-steps/s across two R9700 runs of the official three-humanoid scene at 8,192 worlds and 1,000 steps.

### R9700 upstream Warp standard suite

Frozen source `ecce219af` ran all 11,083 collected tests on CPU and R9700 with HIP 7.14 in 7,229.847 s. The device conditional backend and local FP32 atomic folding were enabled. The test runner reported 2 failures, 89 errors and 201 skips, counting individual subtest outcomes. Grouping by the 11,083 distinct test IDs yielded 10,864 passes, 194 tests with skips and 25 tests with errors or failures. All 11,083 IDs had an outcome. The 25 affected tests belong to these groups.

| Test IDs | Affected cases | Observed issue and follow-up |
| --- | ---: | --- |
| Array interface, LLVM include directories, fixed-array capture, logger | 4 | Incorrect device pointer fixture or CUDA-specific test assumptions. Individual corrected fixtures exercised the supported backend. |
| CUDA profiler scope | 1 | HIP profiler integration subsequently exercised a real collector and checked selected dispatches on gfx1036. |
| Signed and unsigned mat44 `ddot` | 2 | Redundant hostcall requirement prevented R9700 launch. The corrected HIP kernels passed exact integer checks on gfx1036. |
| Texture compiler at optimization level 0 | 14 | HIPRTC retained hostcall requirements on ordinary sampling kernels at O0. Individual parameter combinations accounted for 78 errors. Some additional texture tests counted this launch failure as a skip. |
| Tile reduction compiler diagnostics | 1 | The subprocess required an integer CUDA architecture and PTX output. The corrected fixture checks the real HIPRTC diagnostic using a failing control and a successful vector-reduction compile. |
| Finite-value checks | 3 | Duplicate buffered printf formats prevented HIP kernel launches. An exception left stdout redirected in subsequent CPU checks. The corrected suite passed all six CPU/gfx1036 cases. |

These totals describe the frozen run. Corrected tests and operations require a further R9700 run on the integrated source.
