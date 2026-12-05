// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// HIP's buffered printf adds a hidden argument to other kernels in this translation
// unit. Keep this diagnostic separate from the rocPRIM kernels shared with sparse operations.
#include "warp.h"

#include "cuda_util.h"
#include "deterministic.h"

namespace {

__global__ void validate_counter_replay_kernel(
    const int* __restrict__ expected_counts,
    const int* __restrict__ replay_counts,
    int count,
    int* __restrict__ error,
    int debug
)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= count)
        return;

    int expected = expected_counts[tid];
    int replayed = replay_counts[tid];
    if (expected == replayed)
        return;

    int previous = atomicCAS(error, 0, wp::deterministic::ERROR_COUNTER_REPLAY_DIVERGENCE);
    if (debug && previous == 0) {
        printf(
            "Warp deterministic mode: a thread made a different number of atomic_add() calls while assigning "
            "stable slots; thread=%d expected_calls=%d actual_calls=%d\n",
            tid, expected, replayed
        );
    }
}

}  // anonymous namespace

void wp_deterministic_counter_validate_replay_device(
    uint64_t expected_counts, uint64_t replay_counts, int count, uint64_t error, int debug
)
{
    WP_CHECK_DEVICE_WORK(nullptr);
    if (count <= 0)
        return;

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    constexpr int threads = 256;
    const int blocks = 1 + (count - 1) / threads;
    validate_counter_replay_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const int*>(expected_counts), reinterpret_cast<const int*>(replay_counts), count,
        reinterpret_cast<int*>(error), debug
    );
    check_cuda(cudaGetLastError());
}
