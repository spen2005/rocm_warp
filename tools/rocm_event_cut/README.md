# HIP 7.14 graph event experiment

This carry patch applies to ROCm systems commit ca887ee80a. It shares one hardware timestamp and system-release fence across a bounded run of default timing events at the same single-queue execution boundary. Each event keeps its handle and record generation. The operation reads the actual hardware timestamp. Graph scheduling, event flags, dependencies, and devices outside the eligible path continue through the original HIP implementation.

The experiment uses an ABI-matched Linux ROCm SDK in an isolated Python environment. The overlay creates a separate package directory and leaves both installed SDK files and application code intact. Use it before importing a package that initializes HIP.

## Build and run

From the Warp checkout, set the absolute path to the ROCm systems checkout at ca887ee80a and to a fresh build directory. The build uses CMake, Ninja, and the SDK's ordinary build dependencies, including CppHeaderParser.

```sh
rocm_sdk_root="$(python -m rocm_sdk path --root)"
git -C "$rocm_systems" apply "$PWD/tools/rocm_event_cut/hip-7.14.patch"
cmake -G Ninja -S "$rocm_systems/projects/clr" -B "$rocm_event_build" \
  -DCMAKE_BUILD_TYPE=Release -DCLR_BUILD_HIP=ON -DCLR_BUILD_OCL=OFF \
  -DROCM_PATH="$rocm_sdk_root" -DCMAKE_PREFIX_PATH="$rocm_sdk_root" \
  -DHIP_COMMON_DIR="$rocm_systems/projects/hip"
cmake --build "$rocm_event_build" --target amdhip64
python tools/rocm_event_cut/make_sdk_overlay.py \
  "$rocm_event_build/hipamd/lib/libamdhip64.so.7" "$rocm_event_overlay"
PYTHONPATH="$rocm_event_overlay:${PYTHONPATH:-}" python your_application.py
```

The R9700 comparison used the same immutable Warp package in four warm, interleaved full-scene legs. The hardened runtime measured 490,932 and 490,557 world-steps/s against 482,470 and 482,558 on stock HIP. The number of named event budgets reached increased from 9 to 19 of 33. The solver and overall throughput remain above their time budgets. Standalone conformance covers independent event rerecording, captured-event rebinding, cross-stream waits, and memory visibility before and after a gate. The stock HIP build remains the standard Warp configuration.
