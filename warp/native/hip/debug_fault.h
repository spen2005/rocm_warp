// SPDX-License-Identifier: Apache-2.0
#pragma once

// Published into host-mapped storage before the first failure traps the queue.
// HIP's normal buffered printf is not drained after a failed dispatch.
#if !defined(__HIPCC_RTC__)
#include <atomic>
static_assert(std::atomic<int>::is_always_lock_free);
static_assert(sizeof(std::atomic<int>) == sizeof(int) && alignof(std::atomic<int>) == alignof(int));
#endif

struct HipDebugFault {
#if defined(__HIPCC_RTC__)
    int ready;
#else
    std::atomic<int> ready;
#endif
    int line;
    int dimension;
    int index;
    int extent;
    int rank;
    char label[192];
    char file[192];
};

#if defined(__HIPCC_RTC__) && !defined(NDEBUG)
extern "C" {
__device__ __attribute__((visibility("default"))) HipDebugFault* wp_hip_debug_fault;
}
static __device__ int wp_hip_debug_claim;  // Device memory; PCIe atomic operations are unnecessary.

template <unsigned N> __device__ inline void wp_debug_copy(char (&dst)[N], const char* src)
{
    unsigned i = 0;
    for (; i + 1 < N && src[i]; ++i)
        dst[i] = src[i];
    dst[i] = 0;
}

__device__ inline void wp_hip_debug_abort(
    const char* label, const char* file, int line, int dimension = -1, int index = 0, int extent = 0, int rank = 0)
{
    if (HipDebugFault* record = wp_hip_debug_fault) {
        if (atomicCAS(&wp_hip_debug_claim, 0, 1) == 0) {
            wp_debug_copy(record->label, label);
            wp_debug_copy(record->file, file);
            record->line = line;
            record->dimension = dimension;
            record->index = index;
            record->extent = extent;
            record->rank = rank;
            __hip_atomic_store(&record->ready, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&wp_hip_debug_claim, 2, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        // A different wave must not fault the queue while the winner is publishing.
        while (__hip_atomic_load(&wp_hip_debug_claim, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 2)
            __builtin_amdgcn_s_sleep(1);
    }
    __builtin_trap();
}
#endif
