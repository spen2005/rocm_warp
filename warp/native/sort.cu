// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "apic.h"
#include "apic_internal.h"
#include "cuda_util.h"
#include "error.h"
#include "sort.h"

#define THRUST_IGNORE_CUB_VERSION_CHECK

#include <cassert>
#include <mutex>
#include <unordered_map>
#include <utility>

#if defined(__HIP_PLATFORM_AMD__)
#include "hip_util.h"
#include "hip/rocprim_radix_sort_fix.h"
#include <type_traits>
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#include <cub/cub.cuh>
#endif
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

// temporary buffer for radix sort
struct TempBuffer {
    void* mem = NULL;
    size_t size = 0;
    bool is_ephemeral = false;  // not cached, released after use
    CUstream stream = NULL;  // owning stream handle, used by radix_sort_stream_release() (global cache entries only)
};

// Use unique temp buffers per CUDA stream to avoid race conditions.
// - Buffers are released when their stream is destroyed/unregistered.
// - Keyed by stream id rather than the stream handle: ids are unique for the
//   lifetime of the process, while handles can be reused after a stream is
//   destroyed (unknown external streams do not pass through
//   radix_sort_stream_release()).
using TempMapPerStreamId = std::unordered_map<uint64_t, TempBuffer>;
static TempMapPerStreamId g_temp_cache;

// Temp buffers used in graphs are capture-specific.
// - This ensures that each graph is fully independent.
// - Only side-allocated buffers are tracked here. When graph allocations
//   are possible, the buffers are ephemeral: allocated and released within
//   the graph as needed, not cached or tracked.
// - The buffers are owned by the graph and released when the graph is destroyed.
//   The caches just track the latest entry to determine if a bigger buffer needs
//   to be allocated.
// - The inner maps are keyed by stream handle, not stream id: querying the id
//   of a capturing stream is not permitted (cudaErrorStreamCaptureUnsupported),
//   and these entries are capture-scoped, so handle reuse cannot outlive them.
using TempMapPerStream = std::unordered_map<CUstream, TempBuffer>;
using TempMapPerCapture = std::unordered_map<uint64_t, TempMapPerStream>;
static TempMapPerCapture g_temp_cache_per_capture;

// Side streams for unsafe operations during capture (e.g., side allocs).
static std::unordered_map<CUcontext, CUstream> g_side_streams;

// Protect g_temp_cache, g_temp_cache_per_capture, and g_side_streams.
static std::mutex g_cache_mutex;

template <int Size> struct SortPayload {
    uint8_t data[Size];
};

static CUstream get_side_stream(void* context)
{
    if (!context) {
        context = wp_cuda_context_get_current();
    }

    auto it = g_side_streams.find(static_cast<CUcontext>(context));
    if (it != g_side_streams.end()) {
        return it->second;
    }

    CUstream stream = (CUstream)wp_cuda_stream_create(WP_CURRENT_CONTEXT, 0);
    if (stream) {
        g_side_streams[static_cast<CUcontext>(context)] = stream;
    } else {
        wp::set_error_string("Warp sort error: Failed to create side stream");
    }

    return stream;
}

static void cached_side_alloc(
    size_t size, bool async, CUstream stream, uint64_t capture_id, CaptureInfo* capture, TempBuffer& temp_ret
)
{
    std::lock_guard<std::mutex> lock(g_cache_mutex);

    // Use a capture-specific temp cache.
    // If this is a child graph capture, we should use the parent's capture->id.
    if (capture)
        capture_id = capture->id;

    TempBuffer& temp = g_temp_cache_per_capture[capture_id][stream];
    if (temp.mem && temp.size >= size) {
        // existing buffer is big enough
        temp_ret = temp;
        return;
    }

    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    void* ptr = NULL;

    // Don't free the previous cached buffer here, just allocate a bigger one.
    // All temps must be retained by the graph and freed once the graph is destroyed.
    if (async) {
        // allocate on a non-capturing side stream
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
        cudaStream_t side_stream = get_side_stream(WP_CURRENT_CONTEXT);
        if (side_stream) {
            ptr = wp_alloc_device_async(WP_CURRENT_CONTEXT, size, side_stream, "(native:sort)");
            wp_cuda_stream_synchronize(side_stream);
        }
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
    } else {
        // use synchronous cudaMalloc()
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
        ptr = wp_alloc_device_default(WP_CURRENT_CONTEXT, size, "(native:sort)");
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
    }

    temp.mem = ptr;
    temp.size = ptr ? size : 0;
    temp.is_ephemeral = false;

    // Ensure the alloc is freed when the graph is destroyed.
    if (ptr) {
        if (capture) {
            FreeInfo free_info;
            free_info.context = wp_cuda_context_get_current();
            free_info.ptr = ptr;
            free_info.is_async = async;
            capture->tmp_allocs.push_back(free_info);
        } else {
            // This is an unregistered capture without a graph destruction callback.
            // The alloc will leak, so inform user how to fix it.
            fprintf(
                stderr,
                "Warp sort warning: Allocating a temporary sort buffer during unregistered graph capture. "
                "Register external captures using wp.ScopedCapture(..., external=True) or "
                "wp.capture_begin(..., external=True) to avoid memory leaks.\n"
            );
        }
    }

    temp_ret = temp;
}

static bool acquire_temp_buffer(size_t size, TempBuffer& temp_ret)
{
    CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());

    if (wp_cuda_stream_is_capturing(stream)) {
        int ordinal = wp_cuda_context_get_device_ordinal(WP_CURRENT_CONTEXT);
        bool mempool_supported = bool(wp_cuda_device_is_mempool_supported(ordinal));
        uint64_t capture_id = get_capture_id(stream);

        // Find the registered capture, which can be a top-level capture or the
        // parent of a child graph capture. This works for any participating
        // stream, including forked streams.
        CaptureInfo* capture = find_capture_info(capture_id);

#if defined(__HIP_PLATFORM_AMD__)
        // On HIP/ROCm, ephemeral graph MemAlloc/MemFree nodes introduce large
        // inter-node stalls on every graph replay. Use capture-scoped cached
        // side allocations (freed on graph destruction via capture->tmp_allocs).
        bool use_graph_allocs = false;
#else
        // Use ephemeral graph allocations when the capture is registered
        // and is not a child graph capture (where graph allocations are not allowed).
        bool use_graph_allocs = mempool_supported && capture
            && (capture->id == capture_id || capture->root_graph == get_capture_graph(stream));
#endif

        if (use_graph_allocs) {
            // Use ephemeral graph allocs, released after use.
            temp_ret.mem = wp_alloc_device_async(WP_CURRENT_CONTEXT, size, stream, "(native:sort)");
            temp_ret.size = temp_ret.mem ? size : 0;
            temp_ret.is_ephemeral = true;
        } else {
            cached_side_alloc(size, mempool_supported, stream, capture_id, capture, temp_ret);
        }
    } else {
        // No capture, use global temp cache.
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        TempBuffer& temp = g_temp_cache[get_stream_id(stream)];
        if (size > temp.size) {
            if (temp.mem) {
                free_device_on_stream(WP_CURRENT_CONTEXT, temp.mem, stream);
            }
            temp.mem = wp_alloc_device(WP_CURRENT_CONTEXT, size, "(native:sort)");
            temp.size = temp.mem ? size : 0;
            temp.is_ephemeral = false;
        }
        temp.stream = stream;
        temp_ret = temp;
    }

    return temp_ret.mem && temp_ret.size >= size;
}

static void release_temp_buffer(TempBuffer& temp)
{
    if (temp.is_ephemeral) {
        wp_free_device_async(WP_CURRENT_CONTEXT, temp.mem, NULL);
        temp.mem = NULL;
        temp.size = 0;
    }
}

template <typename KeyType, typename ValueType>
size_t radix_sort_temp_size(void* context, int n, int begin_bit, int end_bit)
{
    ContextGuard guard(context);

    cub::DoubleBuffer<KeyType> d_keys;
    cub::DoubleBuffer<ValueType> d_values;

    CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());

    // compute temporary memory required
    size_t sort_temp_size;
    if (check_cuda(
            cub::DeviceRadixSort::SortPairs(NULL, sort_temp_size, d_keys, d_values, n, begin_bit, end_bit, stream)
        )) {
        return sort_temp_size;
    } else {
        return 0;
    }
}

void radix_sort_stream_release(void* context, void* stream)
{
    std::lock_guard<std::mutex> lock(g_cache_mutex);

    // Release temporary buffers created for the given stream. Lookup is by the
    // stored stream handle rather than the stream id, since the id cannot be
    // queried while the stream is capturing. As a bonus, this also reclaims
    // entries leaked by externally destroyed streams once their handle is reused.
    // The stream can be released while another stream on this thread is capturing,
    // so relax the capture mode to allow freeing on this non-capturing stream.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
    for (auto it = g_temp_cache.begin(); it != g_temp_cache.end();) {
        if (it->second.stream == static_cast<CUstream>(stream)) {
            free_device_on_stream(context, it->second.mem, stream);
            it = g_temp_cache.erase(it);
        } else {
            ++it;
        }
    }
    check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));

    // release capture-specific info for the given stream
    for (auto& kv : g_temp_cache_per_capture) {
        kv.second.erase(static_cast<CUstream>(stream));
    }
}

void radix_sort_context_release(void* context)
{
    if (!context)
        context = wp_cuda_context_get_current();

    CUstream side_stream = NULL;
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        auto it = g_side_streams.find(static_cast<CUcontext>(context));
        if (it != g_side_streams.end()) {
            side_stream = it->second;
            g_side_streams.erase(it);
        }
    }

    // destroy outside the lock: stream destruction re-enters radix_sort_stream_release()
    if (side_stream)
        wp_cuda_stream_destroy(context, side_stream);
}

void radix_sort_end_capture(uint64_t capture_id)
{
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    g_temp_cache_per_capture.erase(capture_id);
}

#if defined(__HIP_PLATFORM_AMD__)
template <typename KeyType>
using RadixEncodedT = std::conditional_t<sizeof(KeyType) == 4, uint32_t, uint64_t>;

template <typename KeyType>
__device__ __forceinline__ RadixEncodedT<KeyType> radix_encode_key(KeyType key)
{
    if constexpr (std::is_same_v<KeyType, uint32_t>) {
        return key;
    } else if constexpr (std::is_same_v<KeyType, int32_t>) {
        return static_cast<uint32_t>(key) ^ 0x80000000u;
    } else if constexpr (std::is_same_v<KeyType, float>) {
        uint32_t bits = __float_as_uint(key);
        constexpr uint32_t sign = 0x80000000u;
        return (bits << 1) == 0 ? sign : ((bits & sign) ? ~bits : (bits | sign));
    } else if constexpr (std::is_same_v<KeyType, uint64_t>) {
        return key;
    } else if constexpr (std::is_same_v<KeyType, int64_t>) {
        return static_cast<uint64_t>(key) ^ 0x8000000000000000ull;
    } else if constexpr (std::is_same_v<KeyType, double>) {
        uint64_t bits = static_cast<uint64_t>(__double_as_longlong(key));
        constexpr uint64_t sign = 0x8000000000000000ull;
        return (bits << 1) == 0 ? sign : ((bits & sign) ? ~bits : (bits | sign));
    } else {
        return 0;
    }
}

// Single-workgroup stable 4-bit radix sort for n <= 12288 with 4-byte or 8-byte keys
// (int32_t, uint32_t, float, int64_t, uint64_t, double) and arbitrary trivially-copyable values.
// Uses LDS for double-buffered uint16_t permutation indices and 16x256 histogram
// (plus encoded keys in LDS when small enough, or keys[n..2n-1] otherwise).
// Requires zero temporary device memory and launches a single kernel.
template <typename KeyType, typename ValueType, int BLOCK_SIZE = 256>
__global__ void single_block_radix_sort_pairs_kernel(
    KeyType* __restrict__ keys,
    ValueType* __restrict__ values,
    int n,
    int begin_bit,
    int end_bit,
    bool enc_in_lds
)
{
    using EncT = RadixEncodedT<KeyType>;
    extern __shared__ uint8_t smem[];
    const int n_aligned = (n + 3) & ~3;
    uint16_t* s_idx0 = reinterpret_cast<uint16_t*>(smem);
    uint16_t* s_idx1 = s_idx0 + n_aligned;
    uint16_t* s_hist = s_idx1 + n_aligned;  // 16 * BLOCK_SIZE entries
    uint32_t* s_bucket_off = reinterpret_cast<uint32_t*>(s_hist + 16 * BLOCK_SIZE);
    // Align enc_keys pointer to 8 bytes when in LDS
    const uintptr_t enc_addr = (reinterpret_cast<uintptr_t>(s_bucket_off + 16) + 7u) & ~uintptr_t(7u);
    EncT* enc_keys = enc_in_lds ? reinterpret_cast<EncT*>(enc_addr) : reinterpret_cast<EncT*>(keys + n);

    const int tid = threadIdx.x;
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        s_idx0[i] = static_cast<uint16_t>(i);
        enc_keys[i] = radix_encode_key(keys[i]);
    }
    __syncthreads();

    uint16_t* src_idx = s_idx0;
    uint16_t* dst_idx = s_idx1;

    const int chunk = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int start = tid * chunk;
    const int end = (start + chunk < n) ? (start + chunk) : n;

    __shared__ int s_skip_pass;

    for (int bit = begin_bit; bit < end_bit; bit += 4) {
        const int width = (end_bit - bit >= 4) ? 4 : (end_bit - bit);
        const uint32_t mask = (1u << width) - 1u;

        if (tid == 0)
            s_skip_pass = 0;

        uint16_t local_count[16];
#pragma unroll
        for (int b = 0; b < 16; ++b)
            local_count[b] = 0;

        for (int i = start; i < end; ++i) {
            const uint16_t orig = src_idx[i];
            const uint32_t digit = static_cast<uint32_t>(enc_keys[orig] >> bit) & mask;
            ++local_count[digit];
        }

#pragma unroll
        for (int b = 0; b < 16; ++b)
            s_hist[b * BLOCK_SIZE + tid] = local_count[b];
        __syncthreads();

        // Exclusive scan of each bucket's 256 thread counts using 16 lanes per bucket.
        const int b = tid >> 4;
        const int lane = tid & 15;
        const int base = b * BLOCK_SIZE + lane * 16;
        uint32_t sum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            sum += s_hist[base + j];

        uint32_t prefix = sum;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t v = __shfl_up(prefix, off, 16);
            if (lane >= off)
                prefix += v;
        }
        uint32_t excl = prefix - sum;
        if (lane == 15) {
            s_bucket_off[b] = prefix;
            if (prefix == static_cast<uint32_t>(n))
                s_skip_pass = 1;
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t c = s_hist[base + j];
            s_hist[base + j] = static_cast<uint16_t>(excl);
            excl += c;
        }
        __syncthreads();

        // If all keys share the same digit for this nibble, the pass is a no-op.
        if (s_skip_pass) {
            __syncthreads();
            continue;
        }

        // Exclusive scan of the 16 bucket totals.
        if (tid < 16) {
            const uint32_t total = s_bucket_off[tid];
            uint32_t p = total;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t v = __shfl_up(p, off, 16);
                if (tid >= off)
                    p += v;
            }
            s_bucket_off[tid] = p - total;
        }
        __syncthreads();

        uint16_t local_off[16];
#pragma unroll
        for (int bucket = 0; bucket < 16; ++bucket)
            local_off[bucket] = static_cast<uint16_t>(s_bucket_off[bucket] + s_hist[bucket * BLOCK_SIZE + tid]);

        for (int i = start; i < end; ++i) {
            const uint16_t orig = src_idx[i];
            const uint32_t digit = static_cast<uint32_t>(enc_keys[orig] >> bit) & mask;
            dst_idx[local_off[digit]++] = orig;
        }
        __syncthreads();

        uint16_t* tmp = src_idx;
        src_idx = dst_idx;
        dst_idx = tmp;
    }

    // Gather original keys and values into scratch half, then copy back to [0, n).
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        const uint16_t orig = src_idx[i];
        keys[n + i] = keys[orig];
        values[n + i] = values[orig];
    }
    __syncthreads();

    for (int i = tid; i < n; i += BLOCK_SIZE) {
        keys[i] = keys[n + i];
        values[i] = values[n + i];
    }
}

// Multi-block stable 8-bit tiled radix sort for n > 12288 on HIP/ROCm.
// Layout of temp buffer (uint32_t*):
//   [0 .. 15]:                d_buf[pass] (0 = keys[0..n-1], 1 = keys[n..2n-1])
//   [16 .. 31]:               d_skip[pass] (1 if all keys share the same digit)
//   [32 .. 32 + 256*num_blocks - 1]: block_hist[bucket * num_blocks + block_id]
template <typename KeyType>
__launch_bounds__(256)
__global__ void multi_block_radix_hist_kernel(
    const KeyType* __restrict__ keys,
    uint32_t* __restrict__ temp_u32,
    int n,
    int bit,
    int width,
    int pass,
    int num_blocks
)
{
    __shared__ uint32_t s_hist[4][256];
    const int tid = threadIdx.x;
    const int bank = tid & 3;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        s_hist[k][tid] = 0u;
    __syncthreads();

    const uint32_t src_buf = (pass == 0) ? 0u : temp_u32[pass];
    const KeyType* __restrict__ src_keys = keys + (src_buf ? size_t(n) : size_t(0));
    const uint32_t mask = (1u << width) - 1u;

    const int elems_per_block = (n + num_blocks - 1) / num_blocks;
    const int blk_start = blockIdx.x * elems_per_block;
    const int blk_end = (blk_start + elems_per_block < n) ? (blk_start + elems_per_block) : n;

    uint32_t prev_d = 0xFFFFFFFFu;
    uint32_t run = 0u;
    for (int i = blk_start + tid; i < blk_end; i += 256) {
        const uint32_t d = static_cast<uint32_t>(radix_encode_key(src_keys[i]) >> bit) & mask;
        if (d == prev_d) {
            ++run;
        } else {
            if (run)
                atomicAdd(&s_hist[bank][prev_d], run);
            prev_d = d;
            run = 1u;
        }
    }
    if (run)
        atomicAdd(&s_hist[bank][prev_d], run);
    __syncthreads();

    const uint32_t total = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
    uint32_t* __restrict__ block_hist = temp_u32 + 32;
    block_hist[blockIdx.x * 256 + tid] = total;
}

__launch_bounds__(1024)
__global__ void multi_block_radix_scan_kernel(
    uint32_t* __restrict__ temp_u32,
    int n,
    int pass,
    int num_blocks
)
{
    const int tid = threadIdx.x;  // 0..1023
    const int b = tid & 255;      // bucket 0..255
    const int q = tid >> 8;       // quarter 0..3
    uint32_t* __restrict__ block_hist = temp_u32 + 32;

    const int q_stride = (num_blocks + 3) >> 2;
    const int blk_begin = q * q_stride;
    const int blk_end = (blk_begin + q_stride < num_blocks) ? (blk_begin + q_stride) : num_blocks;

    // Load up to 16 block counts per thread in parallel into VGPRs (compile-time unrolled, 0 scratch).
    uint32_t vals[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int blk = blk_begin + k;
        vals[k] = (blk < blk_end) ? block_hist[blk * 256 + b] : 0u;
    }

    uint32_t local_sum = 0u;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint32_t v = vals[k];
        vals[k] = local_sum;
        local_sum += v;
    }

    __shared__ uint32_t s_qsum[4][256];
    __shared__ uint32_t s_qoff[4][256];
    __shared__ uint32_t s_totals[256];
    __shared__ uint32_t s_skip;
    if (tid == 0)
        s_skip = 0u;
    s_qsum[q][b] = local_sum;
    __syncthreads();

    if (q == 0) {
        const uint32_t q0 = s_qsum[0][b];
        const uint32_t q1 = s_qsum[1][b];
        const uint32_t q2 = s_qsum[2][b];
        const uint32_t q3 = s_qsum[3][b];
        const uint32_t total = q0 + q1 + q2 + q3;
        s_totals[b] = total;
        if (total == static_cast<uint32_t>(n))
            s_skip = 1u;

        // Exclusive scan of s_totals[0..255] across 8 waves of 32 lanes.
        const int lane = b & 31;
        const int wave = b >> 5;
        uint32_t p = total;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(p, off, 32);
            if (lane >= off)
                p += v;
        }
        __shared__ uint32_t s_wave_sums[8];
        if (lane == 31)
            s_wave_sums[wave] = p;
        // Need sync only among q==0? Use full __syncthreads() below for all 1024 threads.
        s_qoff[0][b] = p - total;
        s_qoff[1][b] = q0;
        s_qoff[2][b] = q0 + q1;
        s_qoff[3][b] = q0 + q1 + q2;
    }
    __syncthreads();

    __shared__ uint32_t s_wave_prefix[8];
    if (tid < 8) {
        // Compute wave totals from s_qoff[0] + s_totals at lane 31 of each wave.
        const int idx31 = tid * 32 + 31;
        const uint32_t wsum = s_qoff[0][idx31] + s_totals[idx31];
        uint32_t ws = wsum;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t v = __shfl_up(ws, off, 8);
            if (tid >= off)
                ws += v;
        }
        s_wave_prefix[tid] = ws - wsum;
    }
    __syncthreads();

    const uint32_t skip = s_skip;
    if (!skip && blk_begin < blk_end) {
        const uint32_t global_off = s_qoff[0][b] + s_wave_prefix[b >> 5];
        const uint32_t q_off = (q == 0) ? global_off : (global_off + s_qoff[q][b]);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int blk = blk_begin + k;
            if (blk < blk_end)
                block_hist[blk * 256 + b] = q_off + vals[k];
        }
    }

    if (tid == 0) {
        const uint32_t src_buf = (pass == 0) ? 0u : temp_u32[pass];
        if (pass == 0)
            temp_u32[0] = 0u;
        temp_u32[16 + pass] = skip;
        temp_u32[pass + 1] = skip ? src_buf : (src_buf ^ 1u);
    }
}

template <typename KeyType, typename ValueType>
__launch_bounds__(256)
__global__ void multi_block_radix_scatter_kernel(
    KeyType* __restrict__ keys,
    ValueType* __restrict__ values,
    const uint32_t* __restrict__ temp_u32,
    int n,
    int bit,
    int width,
    int pass,
    int num_blocks
)
{
    if (temp_u32[16 + pass])
        return;

    constexpr int BLOCK_SIZE = 256;
    constexpr int TILE_SIZE = 1536;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_global_off[256];
    __shared__ uint16_t s_idx0[TILE_SIZE];
    __shared__ uint16_t s_idx1[TILE_SIZE];
    __shared__ uint8_t s_digits[TILE_SIZE];
    __shared__ uint16_t s_hist[16 * BLOCK_SIZE];
    __shared__ uint32_t s_bucket_off[16];
    __shared__ uint16_t s_first_pos[256];
    __shared__ uint16_t s_tile_cnt[256];

    const uint32_t* __restrict__ block_hist = temp_u32 + 32;
    s_global_off[tid] = block_hist[blockIdx.x * 256 + tid];

    const uint32_t src_buf = (pass == 0) ? 0u : temp_u32[pass];
    const KeyType* __restrict__ src_keys = keys + (src_buf ? size_t(n) : size_t(0));
    KeyType* __restrict__ dst_keys = keys + (src_buf ? size_t(0) : size_t(n));
    const ValueType* __restrict__ src_vals = values + (src_buf ? size_t(n) : size_t(0));
    ValueType* __restrict__ dst_vals = values + (src_buf ? size_t(0) : size_t(n));
    const uint32_t mask = (1u << width) - 1u;

    const int elems_per_block = (n + num_blocks - 1) / num_blocks;
    const int blk_start = blockIdx.x * elems_per_block;
    const int blk_end = (blk_start + elems_per_block < n) ? (blk_start + elems_per_block) : n;

    for (int tile_start = blk_start; tile_start < blk_end; tile_start += TILE_SIZE) {
        const int tile_n = (tile_start + TILE_SIZE < blk_end) ? TILE_SIZE : (blk_end - tile_start);

        for (int i = tid; i < tile_n; i += BLOCK_SIZE) {
            s_idx0[i] = static_cast<uint16_t>(i);
            s_digits[i] = static_cast<uint8_t>(static_cast<uint32_t>(radix_encode_key(src_keys[tile_start + i]) >> bit) & mask);
        }
        __syncthreads();

        uint16_t* src_idx = s_idx0;
        uint16_t* dst_idx = s_idx1;

        const int chunk = (tile_n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const int start = tid * chunk;
        const int end = (start + chunk < tile_n) ? (start + chunk) : tile_n;

        // 1 or 2 stable 4-bit sub-passes in LDS to sort tile indices by 8-bit digit.
        const int sub_passes = (width > 4) ? 2 : 1;
        for (int sp = 0; sp < sub_passes; ++sp) {
            const int sshift = sp * 4;
            const uint32_t smask = (sp == 0 && width < 4) ? ((1u << width) - 1u)
                : ((sp == 1 && width < 8) ? ((1u << (width - 4)) - 1u) : 15u);

            uint16_t local_count[16];
#pragma unroll
            for (int b = 0; b < 16; ++b)
                local_count[b] = 0;

            for (int i = start; i < end; ++i) {
                const uint16_t orig = src_idx[i];
                const uint32_t d4 = (static_cast<uint32_t>(s_digits[orig]) >> sshift) & smask;
                ++local_count[d4];
            }

#pragma unroll
            for (int b = 0; b < 16; ++b)
                s_hist[b * BLOCK_SIZE + tid] = local_count[b];
            __syncthreads();

            const int b = tid >> 4;
            const int lane = tid & 15;
            const int base = b * BLOCK_SIZE + lane * 16;
            uint32_t sum = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                sum += s_hist[base + j];

            uint32_t prefix = sum;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t v = __shfl_up(prefix, off, 16);
                if (lane >= off)
                    prefix += v;
            }
            uint32_t excl = prefix - sum;
            if (lane == 15)
                s_bucket_off[b] = prefix;

#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t c = s_hist[base + j];
                s_hist[base + j] = static_cast<uint16_t>(excl);
                excl += c;
            }
            __syncthreads();

            if (tid < 16) {
                const uint32_t total = s_bucket_off[tid];
                uint32_t p = total;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const uint32_t v = __shfl_up(p, off, 16);
                    if (tid >= off)
                        p += v;
                }
                s_bucket_off[tid] = p - total;
            }
            __syncthreads();

            uint16_t local_off[16];
#pragma unroll
            for (int bucket = 0; bucket < 16; ++bucket)
                local_off[bucket] = static_cast<uint16_t>(s_bucket_off[bucket] + s_hist[bucket * BLOCK_SIZE + tid]);

            for (int i = start; i < end; ++i) {
                const uint16_t orig = src_idx[i];
                const uint32_t d4 = (static_cast<uint32_t>(s_digits[orig]) >> sshift) & smask;
                dst_idx[local_off[d4]++] = orig;
            }
            __syncthreads();

            uint16_t* tmp = src_idx;
            src_idx = dst_idx;
            dst_idx = tmp;
        }

        // Compute per-digit first position and count in the sorted tile.
        s_first_pos[tid] = 0;
        s_tile_cnt[tid] = 0;
        __syncthreads();

        for (int pos = tid; pos < tile_n; pos += BLOCK_SIZE) {
            const uint8_t d = s_digits[src_idx[pos]];
            if (pos == 0 || d != s_digits[src_idx[pos - 1]])
                s_first_pos[d] = static_cast<uint16_t>(pos);
            if (pos == tile_n - 1 || d != s_digits[src_idx[pos + 1]])
                s_tile_cnt[d] = static_cast<uint16_t>(pos + 1);
        }
        __syncthreads();

        // Coalesced scatter to global destination!
        for (int pos = tid; pos < tile_n; pos += BLOCK_SIZE) {
            const uint16_t orig = src_idx[pos];
            const uint8_t d = s_digits[orig];
            const uint32_t rank = static_cast<uint32_t>(pos) - static_cast<uint32_t>(s_first_pos[d]);
            const uint32_t dst_pos = s_global_off[d] + rank;
            dst_keys[dst_pos] = src_keys[tile_start + orig];
            dst_vals[dst_pos] = src_vals[tile_start + orig];
        }
        __syncthreads();

        // Advance per-bucket global offsets for the next tile in this block.
        if (s_tile_cnt[tid] > 0)
            s_global_off[tid] += static_cast<uint32_t>(s_tile_cnt[tid] - s_first_pos[tid]);
        __syncthreads();
    }
}

template <typename KeyType, typename ValueType>
__launch_bounds__(256)
__global__ void multi_block_radix_copy_back_kernel(
    KeyType* __restrict__ keys,
    ValueType* __restrict__ values,
    const uint32_t* __restrict__ temp_u32,
    int n,
    int num_passes
)
{
    if (temp_u32[num_passes] == 0u)
        return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool k_aligned = ((reinterpret_cast<uintptr_t>(keys) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(keys + n) & 15u) == 0u);
    const bool v_aligned = ((reinterpret_cast<uintptr_t>(values) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(values + n) & 15u) == 0u);

    if (k_aligned) {
        constexpr int k_per_vec = 16 / int(sizeof(KeyType));
        const int n_vec = n / k_per_vec;
        uint4* __restrict__ dst_k = reinterpret_cast<uint4*>(keys);
        const uint4* __restrict__ src_k = reinterpret_cast<const uint4*>(keys + n);
        for (int i = idx; i < n_vec; i += stride)
            dst_k[i] = src_k[i];
        const int tail = n_vec * k_per_vec + idx;
        if (tail < n)
            keys[tail] = keys[n + tail];
    } else {
        for (int i = idx; i < n; i += stride)
            keys[i] = keys[n + i];
    }

    if (v_aligned) {
        constexpr int v_per_vec = 16 / int(sizeof(ValueType));
        const int n_vec = n / v_per_vec;
        uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(values);
        const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(values + n);
        for (int i = idx; i < n_vec; i += stride)
            dst_v[i] = src_v[i];
        const int tail = n_vec * v_per_vec + idx;
        if (tail < n)
            values[tail] = values[n + tail];
    } else {
        for (int i = idx; i < n; i += stride)
            values[i] = values[n + i];
    }
}

// Fast 1-bit radix pass (2 buckets: 0 and 1) for the MSB pass of odd-width bit ranges (e.g. 25 bits).
template <typename KeyType>
__launch_bounds__(256)
__global__ void multi_block_radix_hist_1bit_kernel(
    const KeyType* __restrict__ keys,
    uint32_t* __restrict__ temp_u32,
    int n,
    int bit,
    int pass,
    int num_blocks
)
{
    const uint32_t src_buf = (pass == 0) ? 0u : temp_u32[pass];
    const KeyType* __restrict__ src_keys = keys + (src_buf ? size_t(n) : size_t(0));

    const int elems_per_block = (n + num_blocks - 1) / num_blocks;
    const int blk_start = blockIdx.x * elems_per_block;
    const int blk_end = (blk_start + elems_per_block < n) ? (blk_start + elems_per_block) : n;
    const int blk_n = (blk_end > blk_start) ? (blk_end - blk_start) : 0;

    uint32_t c1 = 0u;
    for (int i = blk_start + threadIdx.x; i < blk_end; i += 256)
        c1 += static_cast<uint32_t>(radix_encode_key(src_keys[i]) >> bit) & 1u;

    // Wave32 reduction
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        c1 += __shfl_down(c1, off, 32);

    __shared__ uint32_t s_wave[8];
    if (lane == 0)
        s_wave[wave] = c1;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t total1 = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            total1 += s_wave[w];
        uint32_t* __restrict__ block_hist = temp_u32 + 32;
        block_hist[blockIdx.x * 2 + 0] = static_cast<uint32_t>(blk_n) - total1;
        block_hist[blockIdx.x * 2 + 1] = total1;
    }
}

__launch_bounds__(64)
__global__ void multi_block_radix_scan_1bit_kernel(
    uint32_t* __restrict__ temp_u32,
    int n,
    int pass,
    int num_blocks
)
{
    // num_blocks <= 64
    const int tid = threadIdx.x;
    uint32_t* __restrict__ block_hist = temp_u32 + 32;
    const uint32_t c0 = (tid < num_blocks) ? block_hist[tid * 2 + 0] : 0u;
    const uint32_t c1 = (tid < num_blocks) ? block_hist[tid * 2 + 1] : 0u;

    // Scan across 2 waves of 32 lanes
    const int lane = tid & 31;
    const int wave = tid >> 5;
    uint32_t p0 = c0;
    uint32_t p1 = c1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v0 = __shfl_up(p0, off, 32);
        const uint32_t v1 = __shfl_up(p1, off, 32);
        if (lane >= off) {
            p0 += v0;
            p1 += v1;
        }
    }
    __shared__ uint32_t s_w0[2];
    __shared__ uint32_t s_w1[2];
    if (lane == 31) {
        s_w0[wave] = p0;
        s_w1[wave] = p1;
    }
    __syncthreads();

    const uint32_t total0 = s_w0[0] + s_w0[1];
    const uint32_t total1 = s_w1[0] + s_w1[1];
    const uint32_t skip = (total0 == static_cast<uint32_t>(n) || total1 == static_cast<uint32_t>(n)) ? 1u : 0u;

    if (!skip && tid < num_blocks) {
        const uint32_t excl0 = (p0 - c0) + (wave ? s_w0[0] : 0u);
        const uint32_t excl1 = (p1 - c1) + (wave ? s_w1[0] : 0u);
        block_hist[tid * 2 + 0] = excl0;
        block_hist[tid * 2 + 1] = total0 + excl1;
    }
    if (tid == 0) {
        const uint32_t src_buf = (pass == 0) ? 0u : temp_u32[pass];
        if (pass == 0)
            temp_u32[0] = 0u;
        temp_u32[16 + pass] = skip;
        temp_u32[pass + 1] = skip ? src_buf : (src_buf ^ 1u);
    }
}

template <typename KeyType, typename ValueType>
__launch_bounds__(256)
__global__ void multi_block_radix_scatter_1bit_kernel(
    KeyType* __restrict__ keys,
    ValueType* __restrict__ values,
    const uint32_t* __restrict__ temp_u32,
    int n,
    int bit,
    int pass,
    int num_blocks
)
{
    if (temp_u32[16 + pass])
        return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const uint32_t* __restrict__ block_hist = temp_u32 + 32;
    uint32_t off0 = block_hist[blockIdx.x * 2 + 0];
    uint32_t off1 = block_hist[blockIdx.x * 2 + 1];

    const uint32_t src_buf = (pass == 0) ? 0u : temp_u32[pass];
    const KeyType* __restrict__ src_keys = keys + (src_buf ? size_t(n) : size_t(0));
    KeyType* __restrict__ dst_keys = keys + (src_buf ? size_t(0) : size_t(n));
    const ValueType* __restrict__ src_vals = values + (src_buf ? size_t(n) : size_t(0));
    ValueType* __restrict__ dst_vals = values + (src_buf ? size_t(0) : size_t(n));

    const int elems_per_block = (n + num_blocks - 1) / num_blocks;
    const int blk_start = blockIdx.x * elems_per_block;
    const int blk_end = (blk_start + elems_per_block < n) ? (blk_start + elems_per_block) : n;

    __shared__ uint32_t s_w0[8];
    __shared__ uint32_t s_w1[8];

    const uint64_t lane_mask = (1ull << lane) - 1ull;
    for (int base = blk_start; base < blk_end; base += 256) {
        const int idx = base + tid;
        const bool valid = (idx < blk_end);
        KeyType k{};
        ValueType v{};
        uint32_t d = 0u;
        if (valid) {
            k = src_keys[idx];
            v = src_vals[idx];
            d = static_cast<uint32_t>(radix_encode_key(k) >> bit) & 1u;
        }
        const uint64_t m0 = __ballot(valid && d == 0u);
        const uint64_t m1 = __ballot(valid && d == 1u);
        const uint32_t r0 = static_cast<uint32_t>(__popcll(m0 & lane_mask));
        const uint32_t r1 = static_cast<uint32_t>(__popcll(m1 & lane_mask));
        if (lane == 0) {
            s_w0[wave] = static_cast<uint32_t>(__popcll(m0));
            s_w1[wave] = static_cast<uint32_t>(__popcll(m1));
        }
        __syncthreads();

        uint32_t w_off0 = 0u;
        uint32_t w_off1 = 0u;
        uint32_t tot0 = 0u;
        uint32_t tot1 = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wave) {
                w_off0 += s_w0[w];
                w_off1 += s_w1[w];
            }
            tot0 += s_w0[w];
            tot1 += s_w1[w];
        }
        if (valid) {
            const uint32_t dst_pos = (d == 0u) ? (off0 + w_off0 + r0) : (off1 + w_off1 + r1);
            dst_keys[dst_pos] = k;
            dst_vals[dst_pos] = v;
        }
        off0 += tot0;
        off1 += tot1;
        __syncthreads();
    }
}

template <typename KeyType, typename ValueType>
bool multi_block_radix_sort_pairs_hip(
    KeyType* keys, ValueType* values, int n, int begin_bit, int end_bit, CUstream stream
)
{
    const int num_passes = (end_bit - begin_bit + 7) / 8;
    const int num_blocks = std::min(64, std::max(1, (n + 1535) / 1536));
    const size_t temp_bytes = (32 + size_t(256) * size_t(num_blocks)) * sizeof(uint32_t);

    TempBuffer temp;
    if (!acquire_temp_buffer(temp_bytes, temp)) {
        wp::set_error_string("Warp sort error: Failed to acquire radix sort buffer");
        return false;
    }

    uint32_t* temp_u32 = reinterpret_cast<uint32_t*>(temp.mem);
    bool success = true;
    int pass = 0;
    for (int bit = begin_bit; bit < end_bit; bit += 8, ++pass) {
        const int width = (end_bit - bit >= 8) ? 8 : (end_bit - bit);
        if (width == 1) {
            multi_block_radix_hist_1bit_kernel<KeyType><<<num_blocks, 256, 0, stream>>>(
                keys, temp_u32, n, bit, pass, num_blocks
            );
            multi_block_radix_scan_1bit_kernel<<<1, 64, 0, stream>>>(temp_u32, n, pass, num_blocks);
            multi_block_radix_scatter_1bit_kernel<KeyType, ValueType><<<num_blocks, 256, 0, stream>>>(
                keys, values, temp_u32, n, bit, pass, num_blocks
            );
        } else {
            multi_block_radix_hist_kernel<KeyType><<<num_blocks, 256, 0, stream>>>(
                keys, temp_u32, n, bit, width, pass, num_blocks
            );
            multi_block_radix_scan_kernel<<<1, 1024, 0, stream>>>(temp_u32, n, pass, num_blocks);
            multi_block_radix_scatter_kernel<KeyType, ValueType><<<num_blocks, 256, 0, stream>>>(
                keys, values, temp_u32, n, bit, width, pass, num_blocks
            );
        }
        if (!check_cuda(cudaGetLastError())) {
            success = false;
            break;
        }
    }

    if (success) {
        const int copy_blocks = std::min(64, (n + 255) / 256);
        multi_block_radix_copy_back_kernel<KeyType, ValueType><<<copy_blocks, 256, 0, stream>>>(
            keys, values, temp_u32, n, num_passes
        );
        success = check_cuda(cudaGetLastError());
    }

    release_temp_buffer(temp);
    return success;
}

// rocPRIM accepts partial bit ranges for unsigned keys, but only full-width floating-point keys.
// Sort a permutation by CUB's encoding, then gather the original key bits and payloads. The
// stable permutation gives both signed zeros the same rank while retaining each input sign.
template <typename Bits>
__global__ void radix_encode_float_keys(const Bits* keys, Bits* encoded, int* indices, int n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(n)) {
        constexpr Bits sign = Bits(1) << (sizeof(Bits) * 8 - 1);
        const Bits key = keys[i];
        encoded[i] = (key << 1) == 0 ? sign : ((key & sign) ? ~key : (key | sign));
        indices[i] = int(i);
    }
}

template <typename Bits, typename Value>
__global__ void radix_gather_float_pairs(Bits* keys, Value* values, const int* indices, int n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(n)) {
        keys[n + i] = keys[indices[i]];
        values[n + i] = values[indices[i]];
    }
}

template <typename Bits, typename Value>
bool radix_sort_float_range(Bits* keys, Value* values, int n, int begin_bit, int end_bit, CUstream stream)
{
    size_t sort_bytes = radix_sort_temp_size<Bits, int>(WP_CURRENT_CONTEXT, n, begin_bit, end_bit);
    if (!sort_bytes)
        return false;
    const size_t offset = (sort_bytes + alignof(Bits) - 1) & ~(alignof(Bits) - 1);
    TempBuffer temp;
    if (!acquire_temp_buffer(offset + size_t(n) * (sizeof(Bits) + 2 * sizeof(int)), temp)) {
        wp::set_error_string("Warp sort error: Failed to acquire radix sort buffer");
        return false;
    }
    auto* alt_keys = reinterpret_cast<Bits*>(static_cast<char*>(temp.mem) + offset);
    auto* indices = reinterpret_cast<int*>(alt_keys + n);
    cub::DoubleBuffer<Bits> encoded(keys + n, alt_keys);
    cub::DoubleBuffer<int> order(indices, indices + n);
    const unsigned blocks = (unsigned(n) + 255) / 256;
    radix_encode_float_keys<<<blocks, 256, 0, stream>>>(keys, encoded.Current(), order.Current(), n);
    bool success = false;
    if (check_cuda(cudaGetLastError())
        && check_cuda(
            cub::DeviceRadixSort::SortPairs(temp.mem, sort_bytes, encoded, order, n, begin_bit, end_bit, stream)
        )) {
        radix_gather_float_pairs<<<blocks, 256, 0, stream>>>(keys, values, order.Current(), n);
        if (check_cuda(cudaGetLastError())) {
            success = wp_memcpy_d2d(WP_CURRENT_CONTEXT, keys, keys + n, sizeof(Bits) * n, stream)
                && wp_memcpy_d2d(WP_CURRENT_CONTEXT, values, values + n, sizeof(Value) * n, stream);
        }
    }
    release_temp_buffer(temp);
    return success;
}
#endif

template <typename KeyType, typename ValueType>
bool radix_sort_pairs_device(void* context, KeyType* keys, ValueType* values, int n, int begin_bit, int end_bit)
{
    WP_CHECK_DEVICE_WORK(context, false);
    ContextGuard guard(context);

#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (sizeof(KeyType) == 4 || sizeof(KeyType) == 8) {
        constexpr int max_bits = int(sizeof(KeyType) * 8);
        if (n >= 0 && begin_bit >= 0 && end_bit <= max_bits && begin_bit <= end_bit) {
            if (n <= 1 || begin_bit >= end_bit)
                return true;
            CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());
            if (n <= 12288) {
                const int n_aligned = (n + 3) & ~3;
                const bool enc_in_lds = (sizeof(KeyType) == 4) ? (n <= 4096) : (n <= 2048);
                const size_t smem_bytes = size_t(2 * n_aligned) * sizeof(uint16_t)
                    + size_t(16 * 256) * sizeof(uint16_t)
                    + 16 * sizeof(uint32_t)
                    + 8
                    + (enc_in_lds ? size_t(n_aligned) * sizeof(KeyType) : 0);
                single_block_radix_sort_pairs_kernel<KeyType, ValueType, 256><<<1, 256, smem_bytes, stream>>>(
                    keys, values, n, begin_bit, end_bit, enc_in_lds
                );
                return check_cuda(cudaGetLastError());
            }
            return multi_block_radix_sort_pairs_hip<KeyType, ValueType>(
                keys, values, n, begin_bit, end_bit, stream
            );
        }
    }
    if constexpr (std::is_floating_point_v<KeyType>) {
        if (n > 0 && (begin_bit != 0 || end_bit != int(sizeof(KeyType) * 8))) {
            using Bits = std::conditional_t<sizeof(KeyType) == 4, uint32_t, uint64_t>;
            return radix_sort_float_range(
                reinterpret_cast<Bits*>(keys), values, n, begin_bit, end_bit,
                static_cast<CUstream>(wp_cuda_stream_get_current())
            );
        }
    }
#endif
    cub::DoubleBuffer<KeyType> d_keys(keys, keys + n);
    cub::DoubleBuffer<ValueType> d_values(values, values + n);

    CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());
    size_t temp_size = radix_sort_temp_size<KeyType, ValueType>(WP_CURRENT_CONTEXT, n, begin_bit, end_bit);

    if (!temp_size)
        return false;

    TempBuffer temp;
    if (!acquire_temp_buffer(temp_size, temp)) {
        wp::set_error_string("Warp sort error: Failed to acquire radix sort buffer");
        return false;
    }

    bool success = check_cuda(
        cub::DeviceRadixSort::SortPairs(temp.mem, temp.size, d_keys, d_values, n, begin_bit, end_bit, stream)
    );
    release_temp_buffer(temp);
    if (success && d_keys.Current() != keys)
        success = wp_memcpy_d2d(WP_CURRENT_CONTEXT, keys, d_keys.Current(), sizeof(KeyType) * n, stream);
    if (success && d_values.Current() != values)
        success = wp_memcpy_d2d(WP_CURRENT_CONTEXT, values, d_values.Current(), sizeof(ValueType) * n, stream);
    return success;
}

template <typename KeyType>
bool radix_sort_pairs_device_dispatch_value(
    void* context, KeyType* keys, void* values, int n, int begin_bit, int end_bit, int value_size
)
{
    if (value_size == 4) {
        return radix_sort_pairs_device<KeyType, SortPayload<4>>(
            context, keys, reinterpret_cast<SortPayload<4>*>(values), n, begin_bit, end_bit
        );
    } else if (value_size == 8) {
        return radix_sort_pairs_device<KeyType, SortPayload<8>>(
            context, keys, reinterpret_cast<SortPayload<8>*>(values), n, begin_bit, end_bit
        );
    } else {
        wp::set_error_string("Warp sort error: Unsupported radix sort value size %d", value_size);
        return false;
    }
}

void radix_sort_pairs_device(void* context, int* keys, int* values, int n, int begin_bit, int end_bit)
{
    radix_sort_pairs_device_dispatch_value(context, keys, values, n, begin_bit, end_bit, sizeof(int));
}

void radix_sort_pairs_device(void* context, uint32_t* keys, int* values, int n, int begin_bit, int end_bit)
{
    radix_sort_pairs_device_dispatch_value(context, keys, values, n, begin_bit, end_bit, sizeof(int));
}

void radix_sort_pairs_device(void* context, float* keys, int* values, int n, int begin_bit, int end_bit)
{
    radix_sort_pairs_device_dispatch_value(context, keys, values, n, begin_bit, end_bit, sizeof(int));
}

void radix_sort_pairs_device(void* context, double* keys, int* values, int n, int begin_bit, int end_bit)
{
    radix_sort_pairs_device_dispatch_value(context, keys, values, n, begin_bit, end_bit, sizeof(int));
}

void radix_sort_pairs_device(void* context, int64_t* keys, int* values, int n, int begin_bit, int end_bit)
{
    radix_sort_pairs_device_dispatch_value(context, keys, values, n, begin_bit, end_bit, sizeof(int));
}

void radix_sort_pairs_device(void* context, uint64_t* keys, int* values, int n, int begin_bit, int end_bit)
{
    radix_sort_pairs_device_dispatch_value(context, keys, values, n, begin_bit, end_bit, sizeof(int));
}

// Record-and-execute a radix sort under CUDA APIC capture: record params into
// the byte stream, then fall through so the live sort issues onto the captured
// stream. Mirror of apic_capture_radix_sort in sort.cpp, but device-scoped and
// non-skipping (the CUDA op must execute so the driver captures it into the
// native graph; the byte stream carries it for persistent .wrp save/load).
// No-op outside a CUDA APIC capture and during graph rebuild.
static void apic_capture_radix_sort_device(
    uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size, uint8_t dtype, uint64_t key_size
)
{
    APICState* state = wp_apic_get_cuda_recording_state();
    if (!state || n <= 0)
        return;
    if (value_size != 4 && value_size != 8)
        return;
    uint64_t keys_bytes = static_cast<uint64_t>(2) * static_cast<uint64_t>(n) * key_size;
    uint64_t values_bytes = static_cast<uint64_t>(2) * static_cast<uint64_t>(n) * static_cast<uint64_t>(value_size);
    APICAddress keys_addr = apic_resolve_live_ptr(state, keys, keys_bytes);
    APICAddress values_addr = apic_resolve_live_ptr(state, values, values_bytes);
    apic_record_radix_sort(
        state, keys_addr.region_id, keys_addr.offset, values_addr.region_id, values_addr.offset,
        static_cast<uint32_t>(n), begin_bit, end_bit, value_size, dtype
    );
}

// Record-and-execute a segmented sort under CUDA APIC capture. Mirror of
// apic_capture_segmented_sort in sort.cpp, device-scoped and non-skipping.
static void apic_capture_segmented_sort_device(
    uint64_t keys, uint64_t values, int n, uint64_t segment_start, uint64_t segment_end, int num_segments, uint8_t dtype
)
{
    APICState* state = wp_apic_get_cuda_recording_state();
    if (!state || n <= 0)
        return;
    // keys/values span 2*n elements (sort scratch). Keys are int32 or float32
    // (both 4 bytes); values are always int32.
    uint64_t kv_bytes = static_cast<uint64_t>(2) * static_cast<uint64_t>(n) * sizeof(uint32_t);
    // Inferred-end captures alias segment_end into the start array one element
    // in, so the start array spans num_segments+1 entries; explicit-end captures
    // use two separate num_segments-entry arrays. Match the recorded span.
    bool inferred_end = (segment_end == segment_start + sizeof(int32_t));
    uint64_t segstart_count = static_cast<uint64_t>(num_segments) + (inferred_end ? 1u : 0u);
    uint64_t segstart_bytes = segstart_count * sizeof(int32_t);
    uint64_t segend_bytes = static_cast<uint64_t>(num_segments) * sizeof(int32_t);
    APICAddress keys_addr = apic_resolve_live_ptr(state, keys, kv_bytes);
    APICAddress values_addr = apic_resolve_live_ptr(state, values, kv_bytes);
    APICAddress segstart_addr = apic_resolve_live_ptr(state, segment_start, segstart_bytes);
    APICAddress segend_addr = apic_resolve_live_ptr(state, segment_end, segend_bytes);
    apic_record_segmented_sort(
        state, keys_addr.region_id, keys_addr.offset, values_addr.region_id, values_addr.offset,
        segstart_addr.region_id, segstart_addr.offset, segend_addr.region_id, segend_addr.offset,
        static_cast<uint32_t>(n), static_cast<uint32_t>(num_segments), dtype
    );
}

template <typename Key>
static bool record_and_sort_pairs(
    uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size, uint8_t dtype
)
{
    // The sort precedes any internal copy-back operations recorded by wp_memcpy_d2d.
    apic_capture_radix_sort_device(keys, values, n, begin_bit, end_bit, value_size, dtype, sizeof(Key));
    return radix_sort_pairs_device_dispatch_value(
        WP_CURRENT_CONTEXT, reinterpret_cast<Key*>(keys), reinterpret_cast<void*>(values), n, begin_bit, end_bit,
        value_size
    );
}

bool wp_radix_sort_pairs_device_checked(
    uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size, uint8_t dtype
)
{
    switch (dtype) {
    case APIC_TYPE_INT32:
        return record_and_sort_pairs<int32_t>(keys, values, n, begin_bit, end_bit, value_size, dtype);
    case APIC_TYPE_UINT32:
        return record_and_sort_pairs<uint32_t>(keys, values, n, begin_bit, end_bit, value_size, dtype);
    case APIC_TYPE_FLOAT32:
        return record_and_sort_pairs<float>(keys, values, n, begin_bit, end_bit, value_size, dtype);
    case APIC_TYPE_FLOAT64:
        return record_and_sort_pairs<double>(keys, values, n, begin_bit, end_bit, value_size, dtype);
    case APIC_TYPE_INT64:
        return record_and_sort_pairs<int64_t>(keys, values, n, begin_bit, end_bit, value_size, dtype);
    case APIC_TYPE_UINT64:
        return record_and_sort_pairs<uint64_t>(keys, values, n, begin_bit, end_bit, value_size, dtype);
    default:
        wp::set_error_string("Warp sort error: Unsupported radix sort key type %u", unsigned(dtype));
        return false;
    }
}

void wp_radix_sort_pairs_int_device(uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size)
{
    wp_radix_sort_pairs_device_checked(keys, values, n, begin_bit, end_bit, value_size, APIC_TYPE_INT32);
}

void wp_radix_sort_pairs_uint_device(uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size)
{
    wp_radix_sort_pairs_device_checked(keys, values, n, begin_bit, end_bit, value_size, APIC_TYPE_UINT32);
}

void wp_radix_sort_pairs_float_device(uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size)
{
    wp_radix_sort_pairs_device_checked(keys, values, n, begin_bit, end_bit, value_size, APIC_TYPE_FLOAT32);
}

void wp_radix_sort_pairs_double_device(
    uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size
)
{
    wp_radix_sort_pairs_device_checked(keys, values, n, begin_bit, end_bit, value_size, APIC_TYPE_FLOAT64);
}

void wp_radix_sort_pairs_int64_device(uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size)
{
    wp_radix_sort_pairs_device_checked(keys, values, n, begin_bit, end_bit, value_size, APIC_TYPE_INT64);
}

void wp_radix_sort_pairs_uint64_device(
    uint64_t keys, uint64_t values, int n, int begin_bit, int end_bit, int value_size
)
{
    wp_radix_sort_pairs_device_checked(keys, values, n, begin_bit, end_bit, value_size, APIC_TYPE_UINT64);
}

struct ValidatedSegmentOffset {
    const int* segment_start_indices;
    const int* segment_end_indices;
    int count;
    bool is_begin;

    __host__ __device__ __forceinline__ int operator()(int segment_index) const
    {
        const int start = segment_start_indices[segment_index];
        const int end = segment_end_indices[segment_index];
        if (start < 0 || end < start || end > count)
            return 0;
        return is_begin ? start : end;
    }
};

// CUB accepts iterator-defined offsets. Map each invalid pair to [0, 0) so
// malformed device-resident metadata cannot address outside the input buffers.
// This avoids a device-to-host copy or synchronization and remains safe during
// CUDA graph capture.
auto make_validated_segment_offsets(int* segment_start_indices, int* segment_end_indices, int count)
{
    auto segment_indices = thrust::make_counting_iterator(0);
    auto begin_offsets = thrust::make_transform_iterator(
        segment_indices, ValidatedSegmentOffset { segment_start_indices, segment_end_indices, count, true }
    );
    auto end_offsets = thrust::make_transform_iterator(
        segment_indices, ValidatedSegmentOffset { segment_start_indices, segment_end_indices, count, false }
    );
    return std::make_pair(begin_offsets, end_offsets);
}

size_t
segmented_sort_temp_size(void* context, int n, int num_segments, int* segment_start_indices, int* segment_end_indices)
{
    ContextGuard guard(context);

    cub::DoubleBuffer<int> d_keys;
    cub::DoubleBuffer<int> d_values;

    auto segment_offsets = make_validated_segment_offsets(segment_start_indices, segment_end_indices, n);

    CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());

    // compute temporary memory required
    size_t sort_temp_size = 0;
    if (check_cuda(
            cub::DeviceSegmentedRadixSort::SortPairs(
                NULL, sort_temp_size, d_keys, d_values, n, num_segments, segment_offsets.first, segment_offsets.second,
                0, 32, stream
            )
        )) {
        return sort_temp_size;
    } else {
        return 0;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// rocPRIM only populates valid ranges in its output buffer. Copying the
// entire alternate buffer back would overwrite input elements between segments.
template <typename Key>
__global__ void copy_sorted_segments(
    Key* keys, int* values, const Key* sorted_keys, const int* sorted_values, const int* starts, const int* ends,
    int count, unsigned segment_count, unsigned lane_shift
)
{
    const uint64_t lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned segment = unsigned(lane >> lane_shift);
    if (segment >= segment_count)
        return;
    const int begin = starts[segment];
    const int end = ends[segment];
    if (begin < 0 || end > count || begin >= end)
        return;
    const unsigned stride = 1u << lane_shift;
    for (uint64_t i = uint64_t(begin) + (lane & (stride - 1)); i < uint64_t(end); i += stride) {
        keys[i] = sorted_keys[i];
        values[i] = sorted_values[i];
    }
}
#endif

template <typename Key>
static void copy_segmented_sort_result(
    Key* keys, int* values, Key* sorted_keys, int* sorted_values, int n, int* segment_start_indices,
    int* segment_end_indices, int num_segments, CUstream stream
)
{
#if defined(__HIP_PLATFORM_AMD__)
    if (num_segments > 0 && n > 0 && (sorted_keys != keys || sorted_values != values)) {
        // Assign a power-of-two group of lanes to each segment according to the mean length.
        constexpr unsigned threads = 128;
        const unsigned mean = 1 + (n - 1) / num_segments;
        const unsigned shift = 31u - unsigned(__builtin_clz(mean));
        const uint64_t lanes = uint64_t(num_segments) << shift;
        const dim3 grid(unsigned((lanes + threads - 1) / threads));
        copy_sorted_segments<<<grid, threads, 0, stream>>>(
            keys, values, sorted_keys, sorted_values, segment_start_indices, segment_end_indices,
            n, num_segments, shift
        );
        check_cuda(cudaGetLastError());
    }
#else
    if (sorted_keys != keys)
        wp_memcpy_d2d(WP_CURRENT_CONTEXT, keys, sorted_keys, sizeof(Key) * n);

    if (sorted_values != values)
        wp_memcpy_d2d(WP_CURRENT_CONTEXT, values, sorted_values, sizeof(int) * n);
#endif
}

// segment_start_indices and segment_end_indices are arrays of length num_segments, where segment_start_indices[i] is
// the index of the first element in the i-th segment and segment_end_indices[i] is the index after the last element in
// the i-th segment https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceSegmentedRadixSort.html
void segmented_sort_pairs_device(
    void* context,
    float* keys,
    int* values,
    int n,
    int* segment_start_indices,
    int* segment_end_indices,
    int num_segments
)
{
    WP_CHECK_DEVICE_WORK(context);
    ContextGuard guard(context);

    cub::DoubleBuffer<float> d_keys(keys, keys + n);
    cub::DoubleBuffer<int> d_values(values, values + n);

    CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());
    auto segment_offsets = make_validated_segment_offsets(segment_start_indices, segment_end_indices, n);
    size_t temp_size
        = segmented_sort_temp_size(WP_CURRENT_CONTEXT, n, num_segments, segment_start_indices, segment_end_indices);

    TempBuffer temp;
    if (!acquire_temp_buffer(temp_size, temp)) {
        wp::set_error_string("Warp sort error: Failed to acquire segmented sort buffer");
        return;
    }

    // sort
    check_cuda(
        cub::DeviceSegmentedRadixSort::SortPairs(
            temp.mem, temp.size, d_keys, d_values, n, num_segments, segment_offsets.first, segment_offsets.second, 0,
            32, stream
        )
    );

    release_temp_buffer(temp);

    copy_segmented_sort_result(
        keys, values, d_keys.Current(), d_values.Current(), n, segment_start_indices, segment_end_indices, num_segments,
        stream
    );
}

void wp_segmented_sort_pairs_float_device(
    uint64_t keys,
    uint64_t values,
    int n,
    uint64_t segment_start_indices,
    uint64_t segment_end_indices,
    int num_segments
)
{
    apic_capture_segmented_sort_device(
        keys, values, n, segment_start_indices, segment_end_indices, num_segments, APIC_TYPE_FLOAT32
    );
    segmented_sort_pairs_device(
        WP_CURRENT_CONTEXT, reinterpret_cast<float*>(keys), reinterpret_cast<int*>(values), n,
        reinterpret_cast<int*>(segment_start_indices), reinterpret_cast<int*>(segment_end_indices), num_segments
    );
}

// segment_indices is an array of length num_segments + 1, where segment_indices[i] is the index of the first element in
// the i-th segment The end of a segment is given by segment_indices[i+1]
// https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceSegmentedSort.html#a-simple-example
void segmented_sort_pairs_device(
    void* context, int* keys, int* values, int n, int* segment_start_indices, int* segment_end_indices, int num_segments
)
{
    WP_CHECK_DEVICE_WORK(context);
    ContextGuard guard(context);

    cub::DoubleBuffer<int> d_keys(keys, keys + n);
    cub::DoubleBuffer<int> d_values(values, values + n);

    CUstream stream = static_cast<CUstream>(wp_cuda_stream_get_current());
    auto segment_offsets = make_validated_segment_offsets(segment_start_indices, segment_end_indices, n);
    size_t temp_size
        = segmented_sort_temp_size(WP_CURRENT_CONTEXT, n, num_segments, segment_start_indices, segment_end_indices);

    TempBuffer temp;
    if (!acquire_temp_buffer(temp_size, temp)) {
        wp::set_error_string("Warp sort error: Failed to acquire segmented sort buffer");
        return;
    }

    // sort
    check_cuda(
        cub::DeviceSegmentedRadixSort::SortPairs(
            temp.mem, temp.size, d_keys, d_values, n, num_segments, segment_offsets.first, segment_offsets.second, 0,
            32, stream
        )
    );

    release_temp_buffer(temp);

    copy_segmented_sort_result(
        keys, values, d_keys.Current(), d_values.Current(), n, segment_start_indices, segment_end_indices, num_segments,
        stream
    );
}

void wp_segmented_sort_pairs_int_device(
    uint64_t keys,
    uint64_t values,
    int n,
    uint64_t segment_start_indices,
    uint64_t segment_end_indices,
    int num_segments
)
{
    apic_capture_segmented_sort_device(
        keys, values, n, segment_start_indices, segment_end_indices, num_segments, APIC_TYPE_INT32
    );
    segmented_sort_pairs_device(
        WP_CURRENT_CONTEXT, reinterpret_cast<int*>(keys), reinterpret_cast<int*>(values), n,
        reinterpret_cast<int*>(segment_start_indices), reinterpret_cast<int*>(segment_end_indices), num_segments
    );
}
