// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <cstddef>
#include "hsa_device_printf.h"
#include "hsa_graph_signal.h"

namespace wp::hip_graph_hsa {

// The AMD device library takes OpenCL memory_order values and a global-address-space queue.
using GlobalQueue = void __attribute__((address_space(1)));
extern "C" __device__ unsigned long long __ockl_hsa_queue_load_read_index(GlobalQueue*, int);
extern "C" __device__ unsigned long long __ockl_hsa_queue_load_write_index(GlobalQueue*, int);
extern "C" __device__ void __ockl_hsa_queue_store_write_index(GlobalQueue*, unsigned long long, int);
extern "C" __device__ long long __ockl_hsa_signal_load(unsigned long long, int);
extern "C" __device__ void __ockl_hsa_signal_store(unsigned long long, long long, int);

// Captured branches are compiled once into forward/backward jumps. Nested conditionals therefore
// require no device-side recursion or nested controller waves.
struct DeviceOp {
    enum Kind { Dispatch, Memory, Unless, Jump } kind;
    alignas(16) hsa_kernel_dispatch_packet_t packet {};
    const void* src {};
    void* dst {};
    size_t count {};  // bytes for memory operations, target for branches, contiguous run length for dispatches
    unsigned value {};
    void* printf_buffer {};
    hsa_signal_t printf_mailbox {};
};

struct DeviceProgram {
    DeviceOp* ops {};
    size_t count {};
    bool ready {};
    size_t pc {};
    hsa_queue_t* queue {};
    alignas(16) hsa_kernel_dispatch_packet_t resume {};
    hsa_signal_t retired {};
    const int* fault {};
    EventCursor* event_cursor {};
    void* queue_base {};
    uint64_t doorbell_handle {};
    uint64_t write_index {};
    uint32_t queue_mask {};
    uint32_t queue_in_dev_mem {};
};

static_assert(sizeof(hsa_kernel_dispatch_packet_t) == 4 * sizeof(uint4),
              "AQL kernel dispatch packet must be 64 bytes");
static_assert(offsetof(DeviceOp, packet) % alignof(uint4) == 0 && sizeof(DeviceOp) % alignof(uint4) == 0,
              "DeviceOp::packet must remain 16-byte aligned for vectorized publication");
static_assert(offsetof(DeviceProgram, resume) % alignof(uint4) == 0,
              "DeviceProgram::resume must remain 16-byte aligned for vectorized publication");

__device__ char wp_hsa_native_anchor;

static __host__ __device__ bool transfer_alignment_matches(const void* dst, const void* src)
{
    return !src || ((reinterpret_cast<uintptr_t>(dst) ^ reinterpret_cast<uintptr_t>(src)) & 15) == 0;
}

// One workgroup controls branches. Move bulk copy/fill work to a grid so a large memory node
// can use all memory channels. A null source encodes a repeated little-endian 32-bit pattern.
static __device__ void copy_or_fill(char* dst, const char* src, size_t bytes, uint32_t pattern,
                                    size_t lane, size_t stride)
{
    const size_t padding = -reinterpret_cast<uintptr_t>(dst) & 15;
    const size_t prefix = padding < bytes ? padding : bytes;
    if (lane < prefix)
        dst[lane] = src ? src[lane] : static_cast<char>(pattern >> (8 * (lane & 3)));
    if (prefix == bytes) return;
    const unsigned shift = 8 * (prefix & 3);
    const uint32_t rotated = (pattern >> shift) | (pattern << ((32 - shift) & 31));
    const uint4 fill { rotated, rotated, rotated, rotated };
    const size_t words = (bytes - prefix) / sizeof(uint4);
    auto* aligned_dst = static_cast<char*>(__builtin_assume_aligned(dst + prefix, 16));
    for (size_t i = lane; i < words; i += stride) {
        uint4 word = fill;
        if (src) {
            const char* input = src + prefix + i * sizeof(word);
            if (transfer_alignment_matches(dst, src))
                input = static_cast<const char*>(__builtin_assume_aligned(input, 16));
            // The source may have any byte alignment. Each full word is inside the original range.
            __builtin_memcpy(&word, input, sizeof(word));
        }
        __builtin_memcpy(aligned_dst + i * sizeof(word), &word, sizeof(word));
    }
    const size_t tail = prefix + words * sizeof(uint4);
    for (size_t i = tail + lane; i < bytes; i += stride)
        dst[i] = src ? src[i] : static_cast<char>(pattern >> (8 * (i & 3)));
}

extern "C" __global__ void wp_hsa_bulk_memory(char* dst, const char* src, size_t bytes, uint32_t pattern)
{
    copy_or_fill(dst, src, bytes, pattern, size_t(blockIdx.x) * blockDim.x + threadIdx.x, size_t(gridDim.x) * blockDim.x);
}

static __device__ bool abort_faulted_program(const DeviceProgram* program)
{
    // *program->fault is a monotonic error flag with no guarded payload; a relaxed
    // SYSTEM-scope load observes host writes without issuing a GL2-wiping acquire.
    if (!__hip_atomic_load(program->fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM))
        return false;
    __ockl_hsa_signal_store(program->retired.handle, 0, __ATOMIC_RELEASE);
    return true;
}

// Copy all 64 bytes of a subsequent AQL slot with relaxed 128-bit stores.
// Template packets already carry completion_signal.handle == 0; slot `start`
// remains invalid until after the workgroup fence so the CP cannot fetch early.
static __device__ void publish_packet_relaxed(void* queue_base, uint32_t queue_mask,
                                              unsigned long long index,
                                              const hsa_kernel_dispatch_packet_t& packet)
{
    auto* dst = static_cast<char*>(__builtin_assume_aligned(
        static_cast<hsa_kernel_dispatch_packet_t*>(queue_base) + (index & queue_mask), 16));
    const auto* src = static_cast<const char*>(__builtin_assume_aligned(&packet, 16));
    uint4 w0, w1, w2, w3;
    __builtin_memcpy(&w0, src + 0, 16);
    __builtin_memcpy(&w1, src + 16, 16);
    __builtin_memcpy(&w2, src + 32, 16);
    __builtin_memcpy(&w3, src + 48, 16);
    __builtin_memcpy(dst + 0, &w0, 16);
    __builtin_memcpy(dst + 16, &w1, 16);
    __builtin_memcpy(dst + 32, &w2, 16);
    __builtin_memcpy(dst + 48, &w3, 16);
}

// Publish the leading AQL slot last: payload first, then full_header with a
// release store (agent-scope when the ring buffer is in device memory,
// system-scope otherwise) so all prior slots and metadata are visible to CP.
static __device__ void publish_first_packet(void* queue_base, uint32_t queue_mask,
                                            unsigned long long index,
                                            const hsa_kernel_dispatch_packet_t& packet,
                                            bool clear_barrier, bool queue_in_dev_mem)
{
    auto* slot = static_cast<hsa_kernel_dispatch_packet_t*>(queue_base) + (index & queue_mask);
    auto* dst = static_cast<char*>(__builtin_assume_aligned(slot, 16));
    const auto* src = static_cast<const char*>(__builtin_assume_aligned(&packet, 16));
    uint32_t d1, d2, d3;
    uint4 w1, w2, w3;
    __builtin_memcpy(&d1, src + 4, 4);
    __builtin_memcpy(&d2, src + 8, 4);
    __builtin_memcpy(&d3, src + 12, 4);
    __builtin_memcpy(&w1, src + 16, 16);
    __builtin_memcpy(&w2, src + 32, 16);
    __builtin_memcpy(&w3, src + 48, 16);
    __builtin_memcpy(dst + 4, &d1, 4);
    __builtin_memcpy(dst + 8, &d2, 4);
    __builtin_memcpy(dst + 12, &d3, 4);
    __builtin_memcpy(dst + 16, &w1, 16);
    __builtin_memcpy(dst + 32, &w2, 16);
    __builtin_memcpy(dst + 48, &w3, 16);
    uint32_t full_header = packet.full_header;
    if (clear_barrier)
        full_header &= ~(1u << HSA_PACKET_HEADER_BARRIER);
    if (queue_in_dev_mem)
        __hip_atomic_store(&slot->full_header, full_header, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    else
        __hip_atomic_store(&slot->full_header, full_header, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

extern "C" __global__ void wp_hsa_replay_program(DeviceProgram* program, int seed)
{
    if (!program->ready) __builtin_trap();
    size_t i = 0;
    if (seed) {
        int faulted = 0;
        if (!threadIdx.x) {
            bool execute = true;
            if (program->event_cursor) {
                auto* cursor = program->event_cursor;
                auto* prior = __hip_atomic_load(&cursor->head, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                auto* next = __hip_atomic_load(&prior->next, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!next) __builtin_trap();
                __hip_atomic_store(&program->retired.handle, next->signal.handle, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
                int expected = EventSlot::Reserved;
                execute = __hip_atomic_compare_exchange_strong(&next->state, &expected, int(EventSlot::Executing),
                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!execute && expected != EventSlot::Cancelled) __builtin_trap();
                __hip_atomic_store(&cursor->head, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                // No prior stores exist on seed entry; subsequent packet/doorbell release
                // (or seeded kernel completion before the wait node) orders retired = 1.
                __ockl_hsa_signal_store(program->retired.handle, 1, __ATOMIC_RELAXED);
            }
            i = execute ? 0 : program->count;
            __hip_atomic_store(&program->pc, i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            faulted = abort_faulted_program(program) ? 1 : 0;
        }
        if (__shfl(faulted, 0, 32)) return;
        i = __shfl(i, 0, 32);
    } else {
        // On seed == 0, this continuation executes on the private queue itself (a faulted queue
        // does not run), so skip the PCIe system-acquire fault check. The resume packet has
        // SCACQUIRE_FENCE_SCOPE=NONE, so load mutable program state with AGENT acquire from GL2.
        if (!threadIdx.x) {
            i = __hip_atomic_load(&program->pc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (i && program->ops[i - 1].printf_buffer) {
                const auto& last = program->ops[i - 1];
                if (!flush_device_printf(last.printf_buffer, last.printf_mailbox)) __builtin_trap();
            }
        }
        i = __shfl(i, 0, 32);
    }
    bool ran_memory = false;
    while (i < program->count) {
        const DeviceOp& op = program->ops[i];
        size_t next = i + 1;
        switch (op.kind) {
        case DeviceOp::Dispatch: {
            auto* q = program->queue;
            auto* global = (GlobalQueue*)q;
            void* const queue_base = program->queue_base;
            const uint32_t queue_mask = program->queue_mask;
            const size_t queue_size = static_cast<size_t>(queue_mask) + 1;
            const bool queue_in_dev_mem = program->queue_in_dev_mem != 0;
            const size_t limit = queue_size > 2 ? queue_size - 2 : 1;
            const size_t children = op.count < limit ? op.count : limit;
            unsigned long long start = 0;
            int stopped = 0;
            if (!threadIdx.x) {
                start = seed ? __ockl_hsa_queue_load_write_index(global, __ATOMIC_RELAXED)
                             : __hip_atomic_load(&program->write_index, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const auto end = start + children + 1;
                // On seed == 0, this continuation packet sits at slot `start - 1` with BARRIER=1,
                // so all slots < start - 1 have already retired. When children + 2 <= queue_size,
                // [start, end) cannot wrap onto start - 1, avoiding a PCIe read_index poll.
                if (seed || children + 2 > queue_size) {
                    while (end - __ockl_hsa_queue_load_read_index(global, __ATOMIC_RELAXED) > queue_size) {
                        if (abort_faulted_program(program)) {
                            stopped = 1;
                            break;
                        }
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                if (!stopped) {
                    __hip_atomic_store(&program->write_index, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __ockl_hsa_queue_store_write_index(global, end, __ATOMIC_RELAXED);
                    __hip_atomic_store(&program->pc, i + children, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (children == 1) {
                        publish_packet_relaxed(queue_base, queue_mask, start + 1, program->resume);
                        publish_first_packet(queue_base, queue_mask, start, op.packet, !ran_memory, queue_in_dev_mem);
                        __ockl_hsa_signal_store(program->doorbell_handle, start + 1, __ATOMIC_RELEASE);
                    }
                }
            }
            if (children == 1) return;
            // The seed and continuation are each a single 32-thread workgroup.
            if (__shfl(stopped, 0, 32)) return;
            start = __shfl(start, 0, 32);
            // Publish subsequent packet slots with relaxed 128-bit stores, wait for workgroup
            // stores to complete, then release slot `start` and ring the doorbell.
            for (size_t j = 1 + threadIdx.x; j <= children; j += blockDim.x) {
                const auto& packet = j == children ? program->resume : program->ops[i + j].packet;
                publish_packet_relaxed(queue_base, queue_mask, start + j, packet);
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
            __builtin_amdgcn_wave_barrier();
            if (!threadIdx.x) {
                publish_first_packet(queue_base, queue_mask, start, op.packet, !ran_memory, queue_in_dev_mem);
                __ockl_hsa_signal_store(program->doorbell_handle, start + children, __ATOMIC_RELEASE);
            }
            return;
        }
        case DeviceOp::Memory:
            if (!seed)
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            copy_or_fill(static_cast<char*>(op.dst), static_cast<const char*>(op.src), op.count, op.value,
                         threadIdx.x, blockDim.x);
            __threadfence_system();
            ran_memory = true;
            break;
        case DeviceOp::Unless:
            if (!threadIdx.x) {
                const int pred = __hip_atomic_load(static_cast<const int*>(op.src), __ATOMIC_ACQUIRE,
                                                   __HIP_MEMORY_SCOPE_AGENT);
                if (!pred) next = op.count;
            }
            next = __shfl(next, 0, 32);
            break;
        case DeviceOp::Jump:
            next = op.count;
            break;
        }
        i = next;
    }
    if (!threadIdx.x) {
        if (seed) {
            // A zero-trip body completed entirely on the parent graph stream.
            __ockl_hsa_signal_store(program->retired.handle, 0, __ATOMIC_RELEASE);
            return;
        }
        // Let the command processor signal after the current continuation fully retires.
        // A store by this kernel would release the graph's resources before packet completion.
        auto* q = program->queue;
        auto* global = (GlobalQueue*)q;
        const uint32_t queue_mask = program->queue_mask;
        const size_t queue_size = static_cast<size_t>(queue_mask) + 1;
        const auto index = __hip_atomic_load(&program->write_index, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (queue_size < 2) {
            while (index - __ockl_hsa_queue_load_read_index(global, __ATOMIC_RELAXED) >= queue_size) {
                if (abort_faulted_program(program)) return;
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __hip_atomic_store(&program->write_index, index + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __ockl_hsa_queue_store_write_index(global, index + 1, __ATOMIC_RELAXED);
        auto* slot = static_cast<hsa_barrier_and_packet_t*>(program->queue_base) + (index & queue_mask);
        __builtin_memset(reinterpret_cast<char*>(slot) + 4, 0, sizeof(*slot) - 4);
        hsa_signal_t retired {};
        retired.handle = __hip_atomic_load(&program->retired.handle, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        slot->completion_signal = retired;
        const uint32_t release_scope = program->event_cursor ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
        const uint32_t header = HSA_PACKET_TYPE_BARRIER_AND | (1 << HSA_PACKET_HEADER_BARRIER)
            | (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
            | (release_scope << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        if (program->queue_in_dev_mem)
            __hip_atomic_store(reinterpret_cast<uint32_t*>(slot), header, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        else
            __hip_atomic_store(reinterpret_cast<uint32_t*>(slot), header, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __ockl_hsa_signal_store(program->doorbell_handle, index, __ATOMIC_RELEASE);
    }
}

static __global__ void validate_program(const DeviceProgram* program)
{
    if (__hip_atomic_load(program->fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM))
        __builtin_trap();
}

} // namespace wp::hip_graph_hsa
