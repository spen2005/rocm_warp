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

        // Use ephemeral graph allocations when the capture is registered
        // and is not a child graph capture (where graph allocations are not allowed).
        bool use_graph_allocs = mempool_supported && capture
            && (capture->id == capture_id || capture->root_graph == get_capture_graph(stream));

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
