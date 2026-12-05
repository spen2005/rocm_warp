// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <list>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace {
// The ROCr signal payload is not part of the public HIP IPC wire contract. Admit only
// these exact Linux CLR DSOs. A fresh event additionally proves two-way aliasing before
// any command can wait on it. A different provider needs its own supported capability.
bool known_hip_ipc_provider()
{
    static const bool supported = [] {
        Dl_info provider {};
        int version = 0;
        if (hipRuntimeGetVersion(&version) != hipSuccess ||
            !dladdr(reinterpret_cast<const void*>(&hipIpcGetEventHandle), &provider) || !provider.dli_fname)
            return false;
        const char* expected = nullptr;
        off_t expected_size = 0;
        if (version == 71460850) {
            expected = "db0f21d07e81a22311906cd7c45d3854c1d07ddd2e9fa84a1fdc052b4426fca9";
            expected_size = 28941889;
        } else if (version == 71726434) {
            expected = "a64765773940767aecd4c9412c70623b8844bb991382ad5e7c5def5f2b3548ca";
            expected_size = 6693457;
        } else return false;

        // dladdr supplies a path, which a package upgrade could replace. Hash the opened
        // inode only after matching it to the actual function's executable Linux mapping.
        using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
        File image_file(std::fopen(provider.dli_fname, "rb"), &std::fclose);
        File maps(std::fopen("/proc/self/maps", "r"), &std::fclose);
        struct stat identity {};
        if (!maps || !image_file || fstat(fileno(image_file.get()), &identity) || identity.st_size != expected_size)
            return false;
        const uintptr_t symbol = reinterpret_cast<uintptr_t>(&hipIpcGetEventHandle);
        char line[4096];
        while (std::fgets(line, sizeof(line), maps.get())) {
            unsigned long begin, end, inode;
            unsigned maj, min;
            char perms[5]{};
            if (std::sscanf(line, "%lx-%lx %4s %*x %x:%x %lu", &begin, &end, perms, &maj, &min, &inode) != 6 ||
                symbol < begin || symbol >= end) continue;
            if (perms[2] != 'x' || inode != identity.st_ino || makedev(maj, min) != identity.st_dev) return false;
            std::vector<uint8_t> image(size_t(identity.st_size));
            return std::fread(image.data(), 1, image.size(), image_file.get()) == image.size()
                && apic_sha256_hex(image.data(), image.size()) == expected;
        }
        return false;
    }();
    return supported;
}

hipError_t verified_ipc_signal(const wp::hip_graph_hsa::Rocr& api, hipEvent_t event, hsa_signal_t& alias)
{
    if (!known_hip_ipc_provider()) return hipErrorNotSupported;
    struct Envelope {
        uint32_t type;
        int32_t pid;
        hsa_amd_ipc_signal_t signal;
    } envelope {};
    hipIpcEventHandle_t exported {};
    static_assert(sizeof(envelope) <= sizeof(exported));
    hipError_t status = hipIpcGetEventHandle(&exported, event);
    if (status != hipSuccess) return status;
    std::memcpy(&envelope, &exported, sizeof(envelope));
    if (envelope.type != 1 || envelope.pid != getpid() || hipEventQuery(event) != hipErrorNotReady ||
        api.hsa_amd_ipc_signal_attach(&envelope.signal, &alias) != HSA_STATUS_SUCCESS)
        return hipErrorNotSupported;
    api.hsa_signal_store_screlease(alias, 0);
    const bool ready = hipEventQuery(event) == hipSuccess;
    api.hsa_signal_store_screlease(alias, 1);
    if (!ready || hipEventQuery(event) != hipErrorNotReady) {
        api.hsa_signal_destroy(alias);
        alias = {};
        return hipErrorNotSupported;
    }
    return hipSuccess;
}

struct ConditionalWorkerQueues {
#if HIP_VERSION_MAJOR > 7 || (HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR >= 14)
    static constexpr bool built_with_execution_contexts = true;
    hipExecutionCtx_t context{};
    decltype(&hipExecutionCtxStreamCreate) create_stream{};
    decltype(&hipExecutionCtxDestroy) destroy_context{};

    hipError_t init()
    {
        Dl_info provider{};
        if (!dladdr(reinterpret_cast<const void*>(&hipStreamCreateWithFlags), &provider) || !provider.dli_fname)
            return hipErrorNotSupported;
        void* library = dlopen(provider.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
        if (!library) return hipErrorNotSupported;
        auto get = reinterpret_cast<decltype(&hipDeviceGetDevResource)>(dlsym(library, "hipDeviceGetDevResource"));
        auto describe = reinterpret_cast<decltype(&hipDevResourceGenerateDesc)>(dlsym(library, "hipDevResourceGenerateDesc"));
        auto make = reinterpret_cast<decltype(&hipGreenCtxCreate)>(dlsym(library, "hipGreenCtxCreate"));
        create_stream = reinterpret_cast<decltype(create_stream)>(dlsym(library, "hipExecutionCtxStreamCreate"));
        destroy_context = reinterpret_cast<decltype(destroy_context)>(dlsym(library, "hipExecutionCtxDestroy"));
        dlclose(library);
        if (!get || !describe || !make || !create_stream || !destroy_context) return hipErrorNotSupported;
        int ordinal;
        hipError_t rc = hipGetDevice(&ordinal);
        if (rc != hipSuccess) return rc;
        hipDevResource resources{};
        rc = get(ordinal, &resources, hipDevResourceTypeSm);
        if (rc != hipSuccess) return rc;
        hipDevResourceDesc_t desc{};
        rc = describe(&desc, &resources, 1);
        if (rc != hipSuccess) return rc;
        return make(&context, desc, ordinal, 0);
    }

    hipError_t create(hipStream_t* stream) { return create_stream(stream, context, hipStreamNonBlocking, 0); }
    ~ConditionalWorkerQueues() { if (context) destroy_context(context); }
#else
    static constexpr bool built_with_execution_contexts = false;
    hipError_t init() { return hipErrorNotSupported; }
    hipError_t create(hipStream_t*) { return hipErrorNotSupported; }
#endif
};

// Each replay publishes a distinct release signal before its GPU seed runs. The final
// AQL packet completes its ROCr signal. A one-shot ROCr notification releases the HIP IPC barrier;
// neither a host worker nor a resident GPU workgroup is needed for the handoff.
// Failed native submissions may have enqueued a prefix. Only a successful device
// synchronization begun after that failure can prove an unmarked caller tail is gone.
std::atomic<uint64_t> hip_failed_submission_generation {};
std::mutex hip_failed_submission_mutex;
std::unordered_map<void*, uint64_t> hip_quiesced_contexts;

class HipConditionalEventBridge final : public wp::hip_graph_order::Gate {
    using Slot = wp::hip_graph_hsa::EventSlot;
    struct Request {
        hipEvent_t ipc {};
        hipEvent_t consumed {};
        Slot* slot {};
        bool consumed_recorded {};
        hsa_signal_t release {};
        const wp::hip_graph_hsa::Rocr* api {};
        bool callback_pending {};
    };

    // ROCr runs queue fault and scratch handlers on this thread too. Never wait here.
    static bool notify_retired(hsa_signal_value_t, void* data)
    {
        auto& request = *static_cast<Request*>(data);
        request.api->hsa_signal_store_screlease(request.release, 0);
        __atomic_store_n(&request.callback_pending, false, __ATOMIC_RELEASE);
        return false;
    }

    void* context_;
    wp::hip_graph_hsa::Executor& executor_;
    ConditionalWorkerQueues queues_;
    hipStream_t bridge_ {};
    hipStream_t caller_ {};
    hipEvent_t failure_tail_ {};
    bool failed_launch_ = false;
    bool failure_tail_recorded_ = false;
    uint64_t failed_generation_ {};
    hipError_t error_ = hipSuccess;
    std::list<Request> pending_, ready_;
    Slot* tail_ {};

    void destroy_events(Request& request)
    {
        if (request.consumed) (void)hipEventDestroy(request.consumed);
        if (request.ipc) (void)hipEventDestroy(request.ipc);
        if (request.release.handle) executor_.runtime().hsa_signal_destroy(request.release);
        if (request.slot && request.slot->signal.handle) {
            executor_.runtime().hsa_signal_destroy(request.slot->signal);
            request.slot->signal = {};
        }
    }

    hipError_t initialize()
    {
        error_ = queues_.init();
        if (error_ == hipSuccess) error_ = queues_.create(&bridge_);
        if (error_ == hipSuccess) error_ = hipEventCreateWithFlags(&failure_tail_, hipEventDisableTiming);
        return error_;
    }

    hipError_t create_slot(std::list<Request>& work)
    {
        try {
            work.emplace_back();
        } catch (const std::bad_alloc&) {
            return hipErrorOutOfMemory;
        }
        auto& request = work.front();
        auto& api = executor_.runtime();
        request.api = &api;
        hipError_t status = hipEventCreateWithFlags(&request.ipc, hipEventDisableTiming | hipEventInterprocess);
        if (status == hipSuccess) status = hipEventCreateWithFlags(&request.consumed, hipEventDisableTiming);
        if (status == hipSuccess) status = verified_ipc_signal(api, request.ipc, request.release);
        hsa_signal_t notification {};
        if (status == hipSuccess && api.hsa_signal_create(1, 0, nullptr, &notification) != HSA_STATUS_SUCCESS)
            status = hipErrorOutOfMemory;
        if (status == hipSuccess) {
            std::string error;
            try {
                request.slot = executor_.allocate_event_slot(error);
            } catch (const std::bad_alloc&) {
                request.slot = nullptr;
            }
            if (request.slot) {
                *request.slot = {};
                request.slot->signal = notification;
            } else {
                api.hsa_signal_destroy(notification);
                status = hipErrorOutOfMemory;
            }
        }
        if (status != hipSuccess) destroy_events(request);
        return status;
    }

    void recycle()
    {
        auto* head = __atomic_load_n(&executor_.event_cursor()->head, __ATOMIC_ACQUIRE);
        while (!pending_.empty()) {
            auto& request = pending_.front();
            if (request.slot == tail_ || request.slot == head || __atomic_load_n(&request.callback_pending, __ATOMIC_ACQUIRE) || !request.consumed_recorded) break;
            auto status = hipEventQuery(request.consumed);
            if (status != hipSuccess) {
                if (status != hipErrorNotReady) error_ = status;
                break;
            }
            ready_.splice(ready_.end(), pending_, pending_.begin());
        }
    }

public:
    hipEvent_t event {};
    HipConditionalEventBridge(void* context, wp::hip_graph_hsa::Executor& executor)
        : context_(context), executor_(executor), tail_(&executor.event_cursor()->sentinel) {}

    bool can_retire()
    {
        for (auto& request : pending_)
            if (__atomic_load_n(&request.callback_pending, __ATOMIC_ACQUIRE)) return false;
        if (!bridge_) return true;
        ContextGuard guard(context_, true);
        hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
        if (hipThreadExchangeStreamCaptureMode(&mode) != hipSuccess) return false;
        bool caller_done = !failed_launch_ || (failure_tail_recorded_ && hipEventQuery(failure_tail_) == hipSuccess);
        if (!caller_done && failed_generation_) {
            std::lock_guard<std::mutex> lock(hip_failed_submission_mutex);
            auto proof = hip_quiesced_contexts.find(context_);
            caller_done = proof != hip_quiesced_contexts.end() && proof->second >= failed_generation_;
        }
        const bool drained = caller_done && hipStreamQuery(bridge_) == hipSuccess && hipStreamSynchronize(bridge_) == hipSuccess;
        (void)hipThreadExchangeStreamCaptureMode(&mode);
        return drained;
    }

    ~HipConditionalEventBridge()
    {
        ContextGuard guard(context_, true);
        executor_.destroy_device_queue();
        if (event) (void)hipEventDestroy(event);
        if (failure_tail_) (void)hipEventDestroy(failure_tail_);
        // No queue callback may observe a recycled release signal after final retirement.
        __atomic_store_n(&executor_.event_cursor()->head, &executor_.event_cursor()->sentinel, __ATOMIC_RELEASE);
        for (auto& request : ready_) destroy_events(request);
        for (auto& request : pending_) destroy_events(request);
        if (bridge_) (void)hipStreamDestroy(bridge_);
    }

    hipError_t prepare(hipStream_t caller) override
    {
        if (error_ != hipSuccess) return error_;
        if (!bridge_ && initialize() != hipSuccess) return error_;
        recycle();
        if (error_ != hipSuccess) return error_;
        std::list<Request> work;
        if (ready_.empty()) {
            const auto status = create_slot(work);
            if (status != hipSuccess) return status;
        } else {
            work.splice(work.end(), ready_, ready_.begin());
        }
        auto& request = work.front();
        auto* slot = request.slot;
        slot->next = nullptr;
        slot->state = Slot::Reserved;
        executor_.runtime().hsa_signal_store_screlease(slot->signal, 1);
        executor_.runtime().hsa_signal_store_screlease(request.release, 1);
        __atomic_store_n(&request.callback_pending, true, __ATOMIC_RELAXED);
        if (executor_.runtime().hsa_amd_signal_async_handler(slot->signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                                           notify_retired, &request) != HSA_STATUS_SUCCESS) {
            __atomic_store_n(&request.callback_pending, false, __ATOMIC_RELAXED);
            ready_.splice(ready_.end(), work);
            return hipErrorOutOfMemory;
        }
        auto status = hipStreamWaitEvent(bridge_, request.ipc, 0);
        if (status != hipSuccess) {
            pending_.splice(pending_.end(), work);
            executor_.runtime().hsa_signal_store_screlease(slot->signal, 0);
            return error_ = status;
        }
        status = hipEventRecord(event, bridge_);
        if (status == hipSuccess) status = hipEventRecord(request.consumed, bridge_);
        request.consumed_recorded = status == hipSuccess;
        pending_.splice(pending_.end(), work);
        if (status != hipSuccess) {
            // No native graph was launched. The private wait still owns this storage until drain.
            executor_.runtime().hsa_signal_store_screlease(slot->signal, 0);
            return error_ = status;
        }
        caller_ = caller;
        __atomic_store_n(&tail_->next, slot, __ATOMIC_RELEASE);
        tail_ = slot;
        return hipSuccess;
    }

    void finish_submission(bool launched) override
    {
        if (launched) return;
        error_ = hipErrorLaunchFailure;
        int state = Slot::Reserved;
        if (__atomic_compare_exchange_n(&tail_->state, &state, Slot::Cancelled, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            executor_.runtime().hsa_signal_store_screlease(tail_->signal, 0);
        // If the seed already claimed the slot, its child will retire the real signal.
        failed_launch_ = true;
        failure_tail_recorded_ = hipEventRecord(failure_tail_, caller_) == hipSuccess;
        failed_generation_ = hip_failed_submission_generation.fetch_add(1, std::memory_order_release) + 1;
    }
};
std::mutex hip_bridge_map_mutex;
std::unordered_map<hipEvent_t,std::weak_ptr<HipConditionalEventBridge>> hip_bridge_events;
}

using HipGraphGates = std::vector<std::shared_ptr<wp::hip_graph_order::Gate>>;

static bool collect_hip_graph_bridges(hipGraph_t source, HipGraphGates& gates)
{
    size_t count = 0;
    if (!check_cuda(hipGraphGetNodes(source, nullptr, &count))) return false;
    std::vector<hipGraphNode_t> nodes(count);
    if (count && !check_cuda(hipGraphGetNodes(source, nodes.data(), &count))) return false;
    for (auto node : nodes) {
        hipGraphNodeType type;
        if (!check_cuda(hipGraphNodeGetType(node, &type))) return false;
        if (type == hipGraphNodeTypeGraph) {
            hipGraph_t child;
            if (!check_cuda(hipGraphChildGraphNodeGetGraph(node, &child)) || !collect_hip_graph_bridges(child, gates))
                return false;
        } else if (type == hipGraphNodeTypeWaitEvent) {
            hipEvent_t event;
            if (!check_cuda(hipGraphEventWaitNodeGetEvent(node, &event))) return false;
            auto it = hip_bridge_events.find(event);
            if (it != hip_bridge_events.end()) {
                if (auto gate = it->second.lock()) {
                    if (std::find(gates.begin(), gates.end(), gate) != gates.end()) {
                        wp::set_error_string("Repeated use of one HIP conditional program in a native graph is unsupported");
                        return false;
                    }
                    gates.push_back(std::move(gate));
                }
            }
        }
    }
    return true;
}

static bool register_hip_graph_bridges(hipGraph_t source, hipGraphExec_t exec)
{
    HipGraphGates gates;
    {
        std::lock_guard<std::mutex> lock(hip_bridge_map_mutex);
        if (hip_bridge_events.empty()) return true;
        if (!collect_hip_graph_bridges(source, gates)) return false;
    }
    if (wp::hip_graph_order::set_gates(exec, std::move(gates))) return true;
    wp::set_error_string("A managed HIP conditional supports one executable per captured program; capture independent programs for concurrent executables");
    return false;
}

static int hip_graph_needs_event_bridge(void* graph)
{
    HipGraphGates gates;
    std::lock_guard<std::mutex> lock(hip_bridge_map_mutex);
    if (!graph || hip_bridge_events.empty()) return 0;
    return !collect_hip_graph_bridges(static_cast<hipGraph_t>(graph), gates) || !gates.empty();
}

static uint64_t hip_failed_generation()
{
    return hip_failed_submission_generation.load(std::memory_order_acquire);
}

static void mark_hip_condition_synchronization(void* context, uint64_t generation)
{
    if (!generation) return;
    std::lock_guard<std::mutex> lock(hip_failed_submission_mutex);
    auto& observed = hip_quiesced_contexts[context];
    observed = std::max(observed, generation);
}
