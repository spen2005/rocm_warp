// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime_api.h>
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
    unsigned long long stream_id {};
    bool submitted = false;
    hipError_t failure = hipSuccess;
};

static std::mutex registry_mutex;
static std::unordered_map<hipGraphExec_t, std::shared_ptr<Replay>> registry;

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

static hipError_t launch(hipGraphExec_t exec, hipStream_t stream)
{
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

    std::shared_ptr<Replay> state;
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        auto& entry = registry[exec];
        if (!entry)
            entry = std::make_shared<Replay>();
        state = entry;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->failure != hipSuccess)
        return state->failure;
    if (!state->tail) {
        err = hipEventCreateWithFlags(&state->tail, hipEventDisableTiming);
        if (err != hipSuccess)
            return err;
    }
    unsigned long long stream_id = 0;
#if HIP_VERSION_MAJOR >= 7
    // Handles can be recycled after stream destruction. The runtime ID also
    // distinguishes per-thread default streams sharing one sentinel handle.
    err = hipStreamGetId(stream, &stream_id);
    if (err != hipSuccess)
        return err;
#endif
    if (state->submitted && (!stream_id || stream_id != state->stream_id)) {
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
    err = hipEventRecord(state->tail, stream);
    if (err != hipSuccess) {
        // A replay is already in flight. Do not allow the next launch to use
        // a stale or unrecorded event after this partial submission.
        state->failure = err;
        return err;
    }
    state->stream_id = stream_id;
    state->submitted = true;
    return hipSuccess;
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
    if (!state)
        return hipGraphExecDestroy(exec);
    std::lock_guard<std::mutex> lock(state->mutex);
    hipError_t result = hipGraphExecDestroy(exec);
    hipError_t event_result = state->tail ? hipEventDestroy(state->tail) : hipSuccess;
    return result == hipSuccess ? event_result : result;
}

}  // namespace wp::hip_graph_order
