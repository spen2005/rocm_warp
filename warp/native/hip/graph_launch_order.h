// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime_api.h>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace wp::hip_graph_order {

// HIP can overlap replays of one executable on different streams. CUDA orders
// those replays. An event per executable preserves that dependency on-device.
struct Gate {
    bool bound = false;  // protected by registry_mutex, one executable per captured device program
    virtual ~Gate() = default;
    virtual hipError_t prepare(hipStream_t caller) = 0;
    virtual void finish_submission(bool launched) = 0;
};

struct Replay {
    std::vector<std::shared_ptr<Gate>> gates;
    std::mutex mutex;
    hipEvent_t tail {};
    hipStream_t last_stream {};
    unsigned long long stream_id {};
    uint64_t last_stream_destroy_gen {};
    bool last_stream_registered = false;
    bool pending_tail = false;
    bool submitted = false;
    bool destroyed = false;
    hipError_t failure = hipSuccess;
};

static std::mutex registry_mutex;
static std::unordered_map<hipGraphExec_t, std::shared_ptr<Replay>> registry;

static std::atomic<int> g_active_hip_captures { 0 };
static std::atomic<uint64_t> g_stream_destroy_gen { 1 };
static std::atomic<uint64_t> g_exec_destroy_gen { 1 };
static std::atomic<int> g_pending_lazy_tails { 0 };

static inline void begin_capture()
{
    g_active_hip_captures.fetch_add(1, std::memory_order_release);
}

static inline void end_capture()
{
    g_active_hip_captures.fetch_sub(1, std::memory_order_release);
}

static void flush_stream(hipStream_t stream, bool bump_destroy_gen = false)
{
    if (bump_destroy_gen) {
        g_stream_destroy_gen.fetch_add(1, std::memory_order_release);
    }
    if (!stream || g_pending_lazy_tails.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::vector<std::shared_ptr<Replay>> to_flush;
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        to_flush.reserve(registry.size());
        for (const auto& kv : registry) {
            if (kv.second) {
                to_flush.push_back(kv.second);
            }
        }
    }
    for (const auto& state : to_flush) {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->destroyed || !state->pending_tail || state->last_stream != stream) {
            continue;
        }
        hipError_t err = hipSuccess;
        if (!state->tail) {
            err = hipEventCreateWithFlags(&state->tail, hipEventDisableTiming);
        }
        if (err == hipSuccess) {
            err = hipEventRecord(state->tail, stream);
        }
        state->pending_tail = false;
        g_pending_lazy_tails.fetch_sub(1, std::memory_order_release);
        if (err != hipSuccess && state->failure == hipSuccess) {
            state->failure = err;
        }
        if (bump_destroy_gen) {
            state->last_stream = nullptr;
            state->last_stream_registered = false;
        }
    }
}

static bool set_gates(hipGraphExec_t exec, std::vector<std::shared_ptr<Gate>> gates)
{
    if (gates.empty()) return true;
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (const auto& gate : gates) {
        if (gate->bound) return false;
    }
    auto& entry = registry[exec];
    if (!entry) entry = std::make_shared<Replay>();
    for (const auto& gate : gates) gate->bound = true;
    entry->gates = std::move(gates);
    return true;
}

template <typename IsRegisteredFn>
static hipError_t launch_impl(hipGraphExec_t exec, hipStream_t stream, IsRegisteredFn is_registered)
{
    if (g_active_hip_captures.load(std::memory_order_acquire) > 0) {
        hipStreamCaptureStatus capture;
        hipError_t err = hipStreamIsCapturing(stream, &capture);
        if (err != hipSuccess)
            return err;
        // HIP can execute a graph immediately on a capturing stream and silently
        // omit it from the outer graph. Reject the launch before it has side effects.
        if (capture == hipStreamCaptureStatusInvalidated)
            return hipErrorStreamCaptureInvalidated;
        if (capture != hipStreamCaptureStatusNone)
            return hipErrorStreamCaptureUnsupported;
    }

    struct LaunchTlsCache {
        uint64_t exec_gen = 0;
        hipGraphExec_t exec = nullptr;
        std::shared_ptr<Replay> state;
    };
    static thread_local LaunchTlsCache tls;

    const uint64_t exec_gen = g_exec_destroy_gen.load(std::memory_order_acquire);
    Replay* state = nullptr;
    if (tls.exec_gen == exec_gen && tls.exec == exec && tls.state) {
        state = tls.state.get();
    } else {
        std::shared_ptr<Replay> state_ref;
        {
            std::lock_guard<std::mutex> lock(registry_mutex);
            auto& entry = registry[exec];
            if (!entry)
                entry = std::make_shared<Replay>();
            state_ref = entry;
        }
        tls.exec_gen = exec_gen;
        tls.exec = exec;
        tls.state = std::move(state_ref);
        state = tls.state.get();
    }

    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->destroyed)
        return hipErrorInvalidValue;
    if (state->failure != hipSuccess)
        return state->failure;

    const uint64_t stream_gen = g_stream_destroy_gen.load(std::memory_order_acquire);

    // Fast path: same non-null Warp-registered stream, no stream destroyed since last launch.
    if (state->submitted && state->last_stream_registered && stream != nullptr
        && stream == state->last_stream && stream_gen == state->last_stream_destroy_gen) {
        hipError_t err = hipSuccess;
        if (state->gates.empty()) {
            err = hipGraphLaunch(exec, stream);
            if (err != hipSuccess)
                return err;
        } else {
            size_t armed = 0;
            for (const auto& gate : state->gates) {
                err = gate->prepare(stream);
                if (err != hipSuccess) break;
                ++armed;
            }
            if (err == hipSuccess) err = hipGraphLaunch(exec, stream);
            if (err != hipSuccess) {
                while (armed) state->gates[--armed]->finish_submission(false);
                return err;
            }
            for (const auto& gate : state->gates) gate->finish_submission(true);
        }
        if (!state->pending_tail) {
            state->pending_tail = true;
            g_pending_lazy_tails.fetch_add(1, std::memory_order_release);
        }
        return hipSuccess;
    }

    hipError_t err = hipSuccess;
    unsigned long long stream_id = 0;
#if HIP_VERSION_MAJOR >= 7
    // Handles can be recycled after stream destruction. The runtime ID also
    // distinguishes per-thread default streams sharing one sentinel handle.
    err = hipStreamGetId(stream, &stream_id);
    if (err != hipSuccess)
        return err;
#endif
    if (state->submitted && (!stream_id || stream_id != state->stream_id)) {
        if (state->pending_tail) {
            if (!state->tail) {
                err = hipEventCreateWithFlags(&state->tail, hipEventDisableTiming);
                if (err != hipSuccess)
                    return err;
            }
            err = hipEventRecord(state->tail, state->last_stream);
            state->pending_tail = false;
            g_pending_lazy_tails.fetch_sub(1, std::memory_order_release);
            if (err != hipSuccess) {
                state->failure = err;
                return err;
            }
        }
        err = hipStreamWaitEvent(stream, state->tail, 0);
        if (err != hipSuccess)
            return err;
    }

    size_t armed = 0;
    for (const auto& gate : state->gates) {
        err = gate->prepare(stream);
        if (err != hipSuccess) break;
        ++armed;
    }
    if (err == hipSuccess) err = hipGraphLaunch(exec, stream);
    if (err != hipSuccess) {
        while (armed) state->gates[--armed]->finish_submission(false);
        return err;
    }
    for (const auto& gate : state->gates) gate->finish_submission(true);

    const bool registered = (stream != nullptr) && is_registered(stream);
    if (registered) {
        if (!state->pending_tail) {
            state->pending_tail = true;
            g_pending_lazy_tails.fetch_add(1, std::memory_order_release);
        }
        state->last_stream = stream;
        state->last_stream_destroy_gen = stream_gen;
        state->last_stream_registered = true;
        state->stream_id = stream_id;
        state->submitted = true;
        return hipSuccess;
    }

    if (state->pending_tail) {
        state->pending_tail = false;
        g_pending_lazy_tails.fetch_sub(1, std::memory_order_release);
    }
    if (!state->tail) {
        err = hipEventCreateWithFlags(&state->tail, hipEventDisableTiming);
        if (err != hipSuccess) {
            state->failure = err;
            return err;
        }
    }
    err = hipEventRecord(state->tail, stream);
    if (err != hipSuccess) {
        // A replay is already in flight. Do not allow the next launch to use
        // a stale or unrecorded event after this partial submission.
        state->failure = err;
        return err;
    }
    state->last_stream = stream;
    state->last_stream_destroy_gen = stream_gen;
    state->last_stream_registered = false;
    state->stream_id = stream_id;
    state->submitted = true;
    return hipSuccess;
}

static hipError_t launch(hipGraphExec_t exec, hipStream_t stream)
{
    return launch_impl(exec, stream, [](hipStream_t) { return false; });
}

static hipError_t destroy(hipGraphExec_t exec)
{
    std::shared_ptr<Replay> state;
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        auto it = registry.find(exec);
        if (it != registry.end()) {
            state = std::move(it->second);
            registry.erase(it);
        }
    }
    g_exec_destroy_gen.fetch_add(1, std::memory_order_release);
    if (!state)
        return hipGraphExecDestroy(exec);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->pending_tail) {
        state->pending_tail = false;
        g_pending_lazy_tails.fetch_sub(1, std::memory_order_release);
    }
    state->destroyed = true;
    state->gates.clear();
    hipError_t result = hipGraphExecDestroy(exec);
    hipError_t event_result = state->tail ? hipEventDestroy(state->tail) : hipSuccess;
    state->tail = nullptr;
    return result == hipSuccess ? event_result : result;
}

}  // namespace wp::hip_graph_order
