// SPDX-License-Identifier: Apache-2.0
// Included by warp.cu for Linux HIP builds with the public ROCr queue API.
#include "hip/conditional_event_bridge.h"
namespace {
using wp::hip_graph_hsa::Executor;
using wp::hip_graph_hsa::DeviceOp;
using wp::hip_graph_hsa::DeviceProgram;
using wp::hip_graph_hsa::wp_hsa_replay_program;

bool host_retirement_requested()
{
    static const bool enabled = std::getenv("WARP_EXPERIMENTAL_HIP_HSA_CONDITIONAL") == nullptr;
    return enabled;
}

bool device_conditionals_requested()
{
    static const bool enabled = [] {
        const char* mode = std::getenv("WARP_EXPERIMENTAL_HIP_HSA_CONDITIONAL");
        return !mode || std::strcmp(mode, "device") == 0;
    }();
    return enabled;
}

bool validate_exit_requested()
{
    static const bool enabled = [] {
        if (host_retirement_requested())
            return true;
        const char* setting = std::getenv("WARP_HIP_HSA_VALIDATE_EXIT");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    return enabled;
}
using wp::hip_graph_hsa::Kernel;

struct HipModuleImage {
    std::vector<char> bytes;
    hipModule_t module {};
    void* unload_context {};
    ~HipModuleImage() {
        // The graph user object can retire in a driver callback; HIP API calls
        // are forbidden there. Perform the original unload at a Warp safe point.
        if (unload_context)
            defer_release(ReleaseKind::Module, unload_context, reinterpret_cast<uint64_t>(module));
    }
};

struct HipKernelImage {
    std::shared_ptr<HipModuleImage> image;
    std::string entry;
    hipModule_t module {};
};

struct HipConditional;
using HipConditionRef = std::shared_ptr<HipConditional>;

struct HipBodyCommand {
    enum Kind { Dispatch, Copy, Fill, Conditional } kind;
    Kernel* kernel {};
    HipConditionRef nested;
    void* dst {};
    const void* src {};
    size_t count {}, element_size {};
    uint32_t value {};
    bool host_source = false;
    bool host_dest = false;
};

std::mutex hip_condition_registry_mutex;
std::unordered_map<hipModule_t, std::shared_ptr<HipModuleImage>> hip_module_images;
std::unordered_map<void*, HipKernelImage> hip_kernel_images;
std::unordered_map<hipGraph_t, std::weak_ptr<HipConditional>> hip_capture_bodies;

// A CLR that can submit a signal wait as a command-processor barrier exposes
// the exact HSA signal backing a HIP signal allocation. Older runtimes retain
// their ordinary batch wait and ROCr-owned retirement signal.
using HipGraphWaitSignal = hipError_t (*)(void*, uint64_t*);
HipGraphWaitSignal get_hip_graph_wait_signal()
{
    static const auto query = []() -> HipGraphWaitSignal {
        const char* setting = std::getenv("WARP_EXPERIMENTAL_HIP_GRAPH_SIGNAL_WAIT");
        if (setting && std::strcmp(setting, "0") == 0)
            return nullptr;
        Dl_info provider {};
        if (!dladdr(reinterpret_cast<const void*>(&hipGraphAddBatchMemOpNode), &provider) || !provider.dli_fname)
            return nullptr;
        void* library = dlopen(provider.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
        if (!library) return nullptr;
        auto function = reinterpret_cast<HipGraphWaitSignal>(dlsym(library, "hipExtGetGraphWaitSignal"));
        dlclose(library);
        return function;
    }();
    return query;
}

struct HipSignalAllocation {
    void* storage = nullptr;
    void* context = nullptr;
    ~HipSignalAllocation() {
        if (storage) defer_release(ReleaseKind::DeviceFree, context, reinterpret_cast<uint64_t>(storage));
    }
};

struct HipConditional {
    // The executor destroys its private queue before this HIP-owned signal is freed.
    HipSignalAllocation signal;
    std::vector<std::shared_ptr<HipModuleImage>> modules;
    Executor executor;
    wp::hip_graph_hsa::DevicePrintfService printf_service;
    DeviceProgram* program = nullptr;
    std::shared_ptr<HipConditionalEventBridge> gate;
    hipStreamBatchMemOpParams wait_op {};
    volatile hsa_signal_value_t* completion = nullptr;
    Kernel* continuation = nullptr;
    wp::hip_graph_hsa::NativeImage controller_image;
    int ordinal {};
    int integrated {};
    int32_t* predicate {};
    bool loop {};
    hipGraph_t parent_graph {};
    hipGraphNode_t parent_entry_node {};
    hipGraphNode_t loop_wait {};
    hipGraph_t capture[2] {};
    bool ready[2] {true, true};
    std::vector<HipBodyCommand> branch[2];

    ~HipConditional()
    {
        if (gate) {
            std::lock_guard<std::mutex> lock(hip_bridge_map_mutex);
            hip_bridge_events.erase(gate->event);
        }
        // A HIP user object's destructor can run on a driver callback thread.
        // Queue release of unfinished branch captures for the next Warp safe point.
        std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
        for (auto graph : capture) {
            if (graph) {
                hip_capture_bodies.erase(graph);
                defer_release(ReleaseKind::Graph, nullptr, reinterpret_cast<uint64_t>(graph));
            }
        }
    }
};

bool prepare_bulk_memory(HipConditional& root, DeviceOp& op, bool host_memory)
{
    void* args[] = { &op.dst, &op.src, &op.count, &op.value };
    const size_t blocks = 1 + (op.count - 1) / (256 * sizeof(uint4));
    hipKernelNodeParams params {};
    params.gridDim = dim3(static_cast<unsigned>(std::min<size_t>(blocks, 4096)));
    params.blockDim = dim3(256);
    params.kernelParams = args;
    const auto& image = root.controller_image;
    std::string error;
    Kernel* kernel = root.executor.prepare_in_executable(image.executable, image.image, image.bytes,
                                                          "wp_hsa_bulk_memory", params, error);
    if (!kernel) {
        wp::set_error_string("Cannot prepare bulk copy/fill in an AMD conditional: %s", error.c_str());
        return false;
    }
    op.kind = DeviceOp::Dispatch;
    op.packet = kernel->packet;
    if (host_memory) {
        op.packet.header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER)
            | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
            | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    }
    return true;
}

bool compile_device_condition(HipConditional& root, const HipConditional& condition, std::vector<DeviceOp>& out)
{
    const size_t entry = out.size();
    out.push_back({ DeviceOp::Unless });
    out.back().src = condition.predicate;
    size_t skip = entry;
    for (unsigned branch = 0; branch < 2; ++branch) {
        for (const HipBodyCommand& op : condition.branch[branch]) {
            DeviceOp command {};
            switch (op.kind) {
            case HipBodyCommand::Conditional:
                if (!compile_device_condition(root, *op.nested, out))
                    return false;
                continue;
            case HipBodyCommand::Dispatch:
                if (op.kernel->prints) {
                    command.printf_buffer = condition.executor.printf_buffer();
                    command.printf_mailbox = condition.printf_service.signal();
                    if (!command.printf_mailbox.handle) {
                        wp::set_error_string("Missing HIP GPU printf service");
                        return false;
                    }
                }
                command.kind = DeviceOp::Dispatch;
                command.packet = op.kernel->packet;
                break;
            case HipBodyCommand::Copy:
                command.kind = DeviceOp::Memory;
                command.dst = op.dst;
                command.src = op.src;
                command.count = op.count;
                break;
            case HipBodyCommand::Fill:
                if (!op.element_size || op.count > SIZE_MAX / op.element_size) {
                    wp::set_error_string("Invalid memset extent in HIP conditional");
                    return false;
                }
                command.kind = DeviceOp::Memory;
                command.dst = op.dst;
                command.value = op.value;
                if (op.element_size == 1) command.value = (op.value & 0xffu) * 0x01010101u;
                if (op.element_size == 2) command.value = (op.value & 0xffffu) * 0x10001u;
                command.count = op.count * op.element_size;
                break;
            }
            if (command.kind == DeviceOp::Memory) {
                // A separate AQL dispatch costs more on a discrete GPU. Keep short transfers in the
                // controller, especially vector stores; reads across PCIe and unaligned byte copies
                // benefit from additional waves at shorter lengths.
                size_t cutoff = root.integrated ? 32 * 1024 : 256 * 1024;
                if (!command.src) cutoff *= 2;
                else if (!wp::hip_graph_hsa::transfer_alignment_matches(command.dst, command.src))
                    cutoff /= 8;
                if (op.host_source && !root.integrated) cutoff /= 4;
                if (command.count >= cutoff && !prepare_bulk_memory(root, command, op.host_source || op.host_dest)) return false;
            }
            out.push_back(command);
        }
        if (branch == 0) {
            skip = out.size();
            out.push_back({ DeviceOp::Jump });
            out[entry].count = out.size();
        }
    }
    out[skip].count = condition.loop ? entry : out.size();
    return true;
}

// A branch capture can be cloned by HIP. A host marker carries the nested
// conditional's graph-owned identity across clones. Compilation replaces it
// with GPU branch instructions. This marker must never be part of an executable graph.
void nested_condition_marker(void*) {}

std::mutex retired_hip_conditions_mutex;
std::vector<HipConditionRef*> retired_hip_conditions;

void release_hsa_graph_branch(void* data)
{
    // ROCr can invoke a HIP user-object destructor on its own asynchronous event thread.
    // hsa_queue_destroy waits for that thread, so destroy the resources outside the callback.
    std::lock_guard<std::mutex> lock(retired_hip_conditions_mutex);
    retired_hip_conditions.push_back(static_cast<HipConditionRef*>(data));
}

bool prepare_hip_body(HipConditional& condition, hipGraph_t graph, std::vector<HipBodyCommand>& ops);

bool prepare_hip_node(HipConditional& condition, hipGraphNode_t node, std::vector<HipBodyCommand>& ops)
{
    hipGraphNodeType type;
    if (!check_cuda(hipGraphNodeGetType(node, &type)))
        return false;
    switch (type) {
    case hipGraphNodeTypeEmpty:
        return true;
    case hipGraphNodeTypeKernel: {
        hipKernelNodeParams params {};
        if (!check_cuda(hipGraphKernelNodeGetParams(node, &params)))
            return false;
        HipKernelImage image;
        {
            std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
            auto it = hip_kernel_images.find(params.func);
            if (it != hip_kernel_images.end())
                image = it->second;
        }
        std::string error;
        if (!image.image) {
            wp::hip_graph_hsa::NativeImage native;
            std::string name;
            if (!native.resolve_kernel(condition.executor, params.func, reinterpret_cast<void*>(wp_hsa_replay_program),
                                       name, error)) {
                wp::set_error_string("Cannot prepare HIP conditional native kernel: %s", error.c_str());
                return false;
            }
            auto* kernel = condition.executor.prepare_in_executable(native.executable, native.image, native.bytes,
                                                                    name.c_str(), params, error);
            if (!kernel) {
                wp::set_error_string("HIP conditional native kernel %s: %s", name.c_str(), error.c_str());
                return false;
            }
            ops.push_back({ HipBodyCommand::Dispatch, kernel });
            return true;
        }
        if (std::find(condition.modules.begin(), condition.modules.end(), image.image) == condition.modules.end())
            condition.modules.push_back(image.image);
        const auto& bytes = image.image->bytes;
        auto* kernel = condition.executor.prepare(image.module, bytes.data(), bytes.size(), image.entry.c_str(), params, error);
        if (!kernel) {
            wp::set_error_string("HIP conditional kernel %s: %s", image.entry.c_str(), error.c_str());
            return false;
        }
        ops.push_back({ HipBodyCommand::Dispatch, kernel });
        return true;
    }
    case hipGraphNodeTypeMemcpy: {
        // Warp records hipMemcpyAsync and hipMemcpy3DAsync through the HIP
        // runtime. The driver getter interprets a different node layout.
        hipMemcpy3DParms p {};
        if (!check_cuda(hipGraphMemcpyNodeGetParams(node, &p)))
            return false;
        if (p.srcArray || p.dstArray || !p.srcPtr.ptr || !p.dstPtr.ptr) {
            wp::set_error_string("HIP conditional body requires linear copy endpoints");
            return false;
        }
        auto device_alias = [&](const void* ptr, bool* host = nullptr) -> void* {
            hipPointerAttribute_t attr {};
            if (hipPointerGetAttributes(&attr, ptr) != hipSuccess)
                return nullptr;
            if (attr.type == hipMemoryTypeHost) {
                if (host) *host = true;
                return attr.devicePointer;
            }
            if (attr.type == hipMemoryTypeDevice && attr.device == condition.ordinal)
                return attr.devicePointer;
            return nullptr;
        };
        bool host_source = false;
        bool host_dest = false;
        const auto* source = static_cast<const char*>(device_alias(p.srcPtr.ptr, &host_source));
        auto* dest = static_cast<char*>(device_alias(p.dstPtr.ptr, &host_dest));
        if (!source || !dest) {
            wp::set_error_string("HIP conditional copy requires device memory or GPU-mapped pinned host memory");
            return false;
        }
        auto offset = [](const hipPitchedPtr& ptr, const hipPos& pos, size_t z, size_t y) {
            return ((pos.z + z) * ptr.ysize + pos.y + y) * ptr.pitch + pos.x;
        };
        for (size_t z = 0; z < p.extent.depth; ++z) {
            for (size_t y = 0; y < p.extent.height; ++y) {
                HipBodyCommand op { HipBodyCommand::Copy };
                op.src = source + offset(p.srcPtr, p.srcPos, z, y);
                op.dst = dest + offset(p.dstPtr, p.dstPos, z, y);
                op.count = p.extent.width;
                op.host_source = host_source;
                op.host_dest = host_dest;
                ops.push_back(std::move(op));
            }
        }
        return true;
    }
    case hipGraphNodeTypeMemset: {
        hipMemsetParams p {};
        if (!check_cuda(hipGraphMemsetNodeGetParams(node, &p)))
            return false;
        if (p.elementSize != 1 && p.elementSize != 2 && p.elementSize != 4) {
            wp::set_error_string("HIP conditional body contains an unsupported memset element size");
            return false;
        }
        for (size_t y = 0; y < p.height; ++y) {
            HipBodyCommand op { HipBodyCommand::Fill };
            op.dst = static_cast<char*>(p.dst) + y * p.pitch;
            op.value = p.value;
            op.element_size = p.elementSize;
            op.count = p.width;
            ops.push_back(std::move(op));
        }
        return true;
    }
    case hipGraphNodeTypeGraph: {
        hipGraph_t child;
        return check_cuda(hipGraphChildGraphNodeGetGraph(node, &child)) && prepare_hip_body(condition, child, ops);
    }
    case hipGraphNodeTypeHost: {
        hipHostNodeParams p {};
        if (!check_cuda(hipGraphHostNodeGetParams(node, &p)))
            return false;
        if (p.fn == nested_condition_marker) {
            HipBodyCommand op { HipBodyCommand::Conditional };
            op.nested = *static_cast<HipConditionRef*>(p.userData);
            ops.push_back(std::move(op));
            return true;
        }
        break;
    }
    default:
        break;
    }
    const char* name = type == hipGraphNodeTypeMemAlloc ? "memory allocation"
        : type == hipGraphNodeTypeMemFree ? "memory free" : "unsupported HIP graph node";
    wp::set_error_string("Conditional body graph contains an unsupported operation (%s)", name);
    return false;
}

// HIP does not guarantee that hipGraphGetNodes() returns topological order.
bool prepare_hip_body(HipConditional& condition, hipGraph_t graph, std::vector<HipBodyCommand>& ops)
{
    size_t count = 0, edges = 0;
    if (!check_cuda(hipGraphGetNodes(graph, nullptr, &count)) || !check_cuda(hipGraphGetEdges(graph, nullptr, nullptr, &edges)))
        return false;
    std::vector<hipGraphNode_t> nodes(count), from(edges), to(edges);
    if (!check_cuda(hipGraphGetNodes(graph, nodes.data(), &count)) ||
        !check_cuda(hipGraphGetEdges(graph, from.data(), to.data(), &edges)))
        return false;
    std::unordered_map<hipGraphNode_t, size_t> degree;
    std::unordered_map<hipGraphNode_t, std::vector<hipGraphNode_t>> children;
    std::unordered_map<hipGraphNode_t, std::vector<hipGraphNode_t>> parents;
    for (size_t i = 0; i < edges; ++i) {
        ++degree[to[i]];
        children[from[i]].push_back(to[i]);
        parents[to[i]].push_back(from[i]);
    }
    std::vector<hipGraphNode_t> ordered;
    for (auto n : nodes)
        if (!degree[n])
            ordered.push_back(n);
    std::unordered_set<hipGraphNode_t> since_last_barrier;
    bool force_barrier = true;
    for (size_t i = 0; i < ordered.size(); ++i) {
        auto n = ordered[i];
        hipGraphNodeType type;
        if (!check_cuda(hipGraphNodeGetType(n, &type)))
            return false;
        const size_t before = ops.size();
        if (!prepare_hip_node(condition, n, ops))
            return false;
        bool has_dep = false;
        auto pit = parents.find(n);
        if (pit != parents.end()) {
            for (auto p : pit->second) {
                if (since_last_barrier.count(p)) {
                    has_dep = true;
                    break;
                }
            }
        }
        if (type == hipGraphNodeTypeEmpty) {
            if (has_dep)
                since_last_barrier.insert(n);
        } else if (type == hipGraphNodeTypeKernel && ops.size() == before + 1 && ops.back().kind == HipBodyCommand::Dispatch) {
            Kernel* kernel = ops.back().kernel;
            if (!force_barrier && !has_dep && !kernel->prints) {
                kernel->packet.header &= static_cast<uint16_t>(~(1u << HSA_PACKET_HEADER_BARRIER));
                since_last_barrier.insert(n);
            } else {
                kernel->packet.header |= static_cast<uint16_t>(1u << HSA_PACKET_HEADER_BARRIER);
                since_last_barrier.clear();
                since_last_barrier.insert(n);
                force_barrier = kernel->prints;
            }
        } else {
            // Non-kernel ops (Memcpy, Memset, ChildGraph, nested Conditional) act as
            // synchronization boundaries for subsequent dispatches.
            since_last_barrier.clear();
            force_barrier = true;
        }
        for (auto child : children[n])
            if (!--degree[child])
                ordered.push_back(child);
    }
    if (ordered.size() != count) {
        wp::set_error_string("HIP conditional branch graph contains a dependency cycle");
        return false;
    }
    return true;
}

bool insert_hip_condition(void* context, void* stream_ptr, int* predicate, void** yes, void** no, uint64_t* loop_handle)
{
    if (!yes && !no)
        return true;
    ContextGuard guard(context);
    auto stream = static_cast<hipStream_t>(stream_ptr);
    auto parent = get_capture_graph(stream);
    std::vector<hipGraphNode_t> deps;
    if (!parent || !get_capture_dependencies(stream, deps))
        return false;
    auto node = std::make_shared<HipConditional>();
    node->predicate = predicate;
    node->loop = loop_handle != nullptr;
    if (!check_cuda(hipGetDevice(&node->ordinal)))
        return false;
    std::string error;
    if (!wp_hip_graph_conditional_supported(node->ordinal)) {
        wp::set_error_string("GPU conditional graphs are unavailable on the selected HIP device");
        return false;
    }
    if (!node->executor.init(node->ordinal, error)) {
        wp::set_error_string("Cannot prepare ROCr conditional graph: %s", error.c_str());
        return false;
    }
    // Nested nodes are captured as markers in a branch graph. The outer controller inlines
    // their commands before this graph can be executed.
    bool nested;
    {
        std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
        nested = hip_capture_bodies.count(parent) != 0;
    }
    if (!nested) {
        if (host_retirement_requested() && !get_hip_graph_wait_signal()) {
            // A capture begun directly in HIP has no Warp registry entry. Its
            // raw graph can be launched without arming the retirement gate.
            const auto* capture = get_capture_info(stream);
            if (!capture || capture->external) {
                wp::set_error_string("This HIP conditional requires a Warp-owned capture and wp.capture_launch()");
                return false;
            }
        }
        if (!check_cuda(hipDeviceGetAttribute(&node->integrated, hipDeviceAttributeIntegrated, node->ordinal))) return false;
        if (!node->executor.enable_device_queue(error)) {
            wp::set_error_string("Cannot prepare GPU dispatch queue: %s", error.c_str());
            return false;
        }
        const DeviceProgram empty {};
        node->program = static_cast<DeviceProgram*>(node->executor.allocate_instructions(sizeof(empty), error));
        if (!node->program || !node->executor.write_instructions(node->program, &empty, sizeof(empty), error)) {
            wp::set_error_string("Cannot allocate GPU conditional program: %s", error.c_str());
            return false;
        }
        if (auto query = get_hip_graph_wait_signal()) {
            node->signal.context = context ? context : get_current_context();
            if (!check_cuda(hipExtMallocWithFlags(&node->signal.storage, sizeof(hsa_signal_value_t), hipMallocSignalMemory)))
                return false;
            hsa_signal_t signal {};
            if (!check_cuda(query(node->signal.storage, &signal.handle)))
                return false;
            if (!node->executor.borrow_retirement_signal(signal, node->signal.storage, error)) {
                wp::set_error_string("Cannot use native HIP graph completion signal: %s", error.c_str());
                return false;
            }
            node->completion = static_cast<hsa_signal_value_t*>(node->signal.storage);
        } else if (!node->executor.create_retirement_signal(&node->completion, host_retirement_requested(), error)) {
            wp::set_error_string("Cannot prepare graph completion signal: %s", error.c_str());
            return false;
        }
        node->wait_op.waitValue.operation = hipStreamMemOpWaitValue64;
        node->wait_op.waitValue.address = const_cast<hsa_signal_value_t*>(node->completion);
        node->wait_op.waitValue.value64 = 0;
        node->wait_op.waitValue.flags = hipStreamWaitValueEq;
        auto& native = node->controller_image;
        void* anchor = nullptr;
        if (!check_cuda(hipGetSymbolAddress(&anchor, HIP_SYMBOL(wp::hip_graph_hsa::wp_hsa_native_anchor)))
            || !native.resolve(node->executor, anchor)) {
            wp::set_error_string("Cannot resolve Warp's native AMD continuation image");
            return false;
        }
        int seed = 0;
        void* args[] = { &node->program, &seed };
        hipKernelNodeParams params {};
        params.blockDim = dim3(32);
        params.gridDim = dim3(1);
        params.kernelParams = args;
        node->continuation = node->executor.prepare_in_executable(native.executable, native.image, native.bytes,
                                                                  "wp_hsa_replay_program", params, error);
        if (!node->continuation) {
            wp::set_error_string("Cannot prepare AMD continuation: %s", error.c_str());
            return false;
        }
        // Keep BARRIER=1 so continuation waits for preceding dispatches, but avoid full
        // packet-level acquire/release cache flushes: wp_hsa_replay_program performs explicit
        // AGENT-scope acquire loads on mutable state/predicates and release publication.
        node->continuation->packet.header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
            | (1 << HSA_PACKET_HEADER_BARRIER)
            | (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
            | (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    }
    void** output[] = {yes, no};
    for (int i = 0; i < 2; ++i) {
        if (output[i]) {
            if (!check_cuda(hipGraphCreate(&node->capture[i], 0)))
                return false;
            node->ready[i] = false;
        }
    }
    auto ref = new HipConditionRef(node);
    hipUserObject_t owner;
    if (!check_cuda(hipUserObjectCreate(&owner, ref, release_hsa_graph_branch, 1, hipUserObjectNoDestructorSync))) {
        delete ref;
        return false;
    }
    if (!check_cuda(hipGraphRetainUserObject(parent, owner, 1, hipGraphUserObjectMove))) {
        check_cuda(hipUserObjectRelease(owner, 1));
        return false;
    }
    hipGraphNode_t dispatch;
    hipGraphNode_t entry_node;
    if (node->program) {
        int seed = 1;
        void* args[] = { &node->program, &seed };
        hipKernelNodeParams params {};
        params.func = reinterpret_cast<void*>(wp_hsa_replay_program);
        params.gridDim = dim3(1);
        params.blockDim = dim3(32);
        params.kernelParams = args;
        hipGraphNode_t seeded, waited;
        hipBatchMemOpNodeParams wait { reinterpret_cast<hipCtx_t>(context), 1, &node->wait_op, 0 };
        if (!check_cuda(hipGraphAddKernelNode(&seeded, parent, deps.data(), deps.size(), &params)))
            return false;
        entry_node = seeded;
        if (host_retirement_requested() && !node->signal.storage) {
            node->gate = std::make_shared<HipConditionalEventBridge>(context ? context : get_current_context(),node->executor);
            if (!check_cuda(hipEventCreateWithFlags(&node->gate->event,hipEventDisableTiming))) return false;
            if (!check_cuda(hipGraphAddEventWaitNode(&waited, parent, &seeded, 1, node->gate->event))) return false;
            std::lock_guard<std::mutex> lock(hip_bridge_map_mutex);
            hip_bridge_events[node->gate->event] = std::shared_ptr<HipConditionalEventBridge>(node, node->gate.get());
        } else if (!check_cuda(hipGraphAddBatchMemOpNode(&waited, parent, &seeded, 1, &wait))) {
            return false;
        }
        if (validate_exit_requested()) {
            params.func = reinterpret_cast<void*>(wp::hip_graph_hsa::validate_program);
            params.blockDim = dim3(1);
            if (!check_cuda(hipGraphAddKernelNode(&dispatch, parent, &waited, 1, &params)))
                return false;
        } else {
            dispatch = waited;
            if (node->loop && !node->gate)
                node->loop_wait = waited;
        }
    } else {
        hipHostNodeParams host {};
        host.fn = nested_condition_marker;
        host.userData = ref;
        if (!check_cuda(hipGraphAddHostNode(&dispatch, parent, deps.data(), deps.size(), &host)))
            return false;
        entry_node = dispatch;
    }
    if (!check_cuda(hipStreamUpdateCaptureDependencies(stream, &dispatch, 1, hipStreamSetCaptureDependencies)))
        return false;
    node->parent_graph = parent;
    node->parent_entry_node = entry_node;
    std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
    for (int i = 0; i < 2; ++i) {
        if (output[i]) {
            *output[i] = node->capture[i];
            hip_capture_bodies[node->capture[i]] = node;
        }
    }
    if (loop_handle)
        *loop_handle = reinterpret_cast<uint64_t>(node.get());
    return true;
}

bool validate_hip_child(hipGraph_t graph)
{
    size_t count = 0;
    if (!check_cuda(hipGraphGetNodes(graph, nullptr, &count)))
        return false;
    std::vector<hipGraphNode_t> nodes(count);
    if (!check_cuda(hipGraphGetNodes(graph, nodes.data(), &count)))
        return false;
    for (auto node : nodes) {
        hipGraphNodeType type;
        if (!check_cuda(hipGraphNodeGetType(node, &type)))
            return false;
        const char* reason = nullptr;
        if (type == hipGraphNodeTypeMemAlloc)
            reason = "memory allocation";
        else if (type == hipGraphNodeTypeMemFree)
            reason = "memory free";
        else if (type == hipGraphNodeTypeKernel && device_conditionals_requested()) {
            hipKernelNodeParams p {};
            hipFunction_t controller {};
            if (!check_cuda(hipGraphKernelNodeGetParams(node, &p))
                || !check_cuda(hipGetFuncBySymbol(&controller, reinterpret_cast<const void*>(wp_hsa_replay_program))))
                return false;
            if (p.func == reinterpret_cast<void*>(wp_hsa_replay_program) || p.func == controller)
                reason = "conditional node";
        } else if (type == hipGraphNodeTypeHost) {
            hipHostNodeParams p {};
            if (!check_cuda(hipGraphHostNodeGetParams(node, &p)))
                return false;
            if (p.fn == nested_condition_marker)
                reason = "conditional node";
        } else if (type == hipGraphNodeTypeGraph) {
            hipGraph_t child;
            if (!check_cuda(hipGraphChildGraphNodeGetGraph(node, &child)) || !validate_hip_child(child))
                return false;
        }
        if (reason) {
            wp::set_error_string("Child graph contains an unsupported operation (%s)", reason);
            return false;
        }
    }
    return true;
}
}  // namespace

static void retire_hip_conditions()
{
    std::vector<HipConditionRef*> retired;
    {
        std::lock_guard<std::mutex> lock(retired_hip_conditions_mutex);
        retired.swap(retired_hip_conditions);
    }
    for (auto* ref : retired) {
        if ((*ref)->gate && !(*ref)->gate->can_retire()) {
            std::lock_guard<std::mutex> lock(retired_hip_conditions_mutex);
            retired_hip_conditions.push_back(ref);
        } else {
            delete ref;
        }
    }
}

static void register_hip_graph_module(hipModule_t module, const char* image, size_t size)
{
    if (!device_conditionals_requested()) return;
    int ordinal = -1;
    if (hipGetDevice(&ordinal) != hipSuccess) return;
    static thread_local int cached_ordinal = -1;
    static thread_local bool eligible = false;
    if (ordinal != cached_ordinal) {
        eligible = wp_hip_graph_conditional_supported(ordinal) != 0;
        cached_ordinal = ordinal;
    }
    if (!eligible) return;
    auto retained = std::make_shared<HipModuleImage>();
    retained->module = module;
    retained->bytes.assign(image, image + size);
    std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
    hip_module_images[module] = std::move(retained);
}

static void register_hip_graph_kernel(hipModule_t module, hipFunction_t kernel, const char* entry)
{
    if (!device_conditionals_requested()) return;
    std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
    auto image = hip_module_images.find(module);
    if (image != hip_module_images.end())
        hip_kernel_images[kernel] = {image->second, entry, module};
}

static bool retire_hip_graph_module(hipModule_t module)
{
    if (!device_conditionals_requested()) return false;
    std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
    auto found = hip_module_images.find(module);
    if (found == hip_module_images.end()) return false;
    auto retained = std::move(found->second);
    hip_module_images.erase(found);
    for (auto it = hip_kernel_images.begin(); it != hip_kernel_images.end();) {
        if (it->second.module == module)
            it = hip_kernel_images.erase(it);
        else
            ++it;
    }
    if (retained.use_count() == 1) return false;
    retained->unload_context = get_current_context();
    return true;
}

int wp_hip_graph_requires_managed_launch(void* graph)
{
    // Querying a null graph reports whether future conditional insertions need launch preparation.
    return graph ? hip_graph_needs_event_bridge(graph) : host_retirement_requested() && !get_hip_graph_wait_signal();
}

void* wp_hip_graph_get_conditional_parent(void* body_graph)
{
    if (!body_graph)
        return nullptr;
    std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
    auto it = hip_capture_bodies.find(static_cast<hipGraph_t>(body_graph));
    if (it == hip_capture_bodies.end())
        return nullptr;
    auto node = it->second.lock();
    return node ? static_cast<void*>(node->parent_graph) : nullptr;
}

void* wp_hip_graph_get_conditional_node(void* body_graph)
{
    if (!body_graph)
        return nullptr;
    std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
    auto it = hip_capture_bodies.find(static_cast<hipGraph_t>(body_graph));
    if (it == hip_capture_bodies.end())
        return nullptr;
    auto node = it->second.lock();
    return node ? static_cast<void*>(node->parent_entry_node) : nullptr;
}

// Called only for live nodes in a paused, Warp-owned capture. An event
// bridge or an exit-validation kernel requires the full controller chain.
int wp_hip_graph_matches_loop_wait(void* body_graph, void* seed, void* wait, void* predicate)
{
    std::shared_ptr<HipConditional> node;
    {
        std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
        auto it = hip_capture_bodies.find(static_cast<hipGraph_t>(body_graph));
        if (it == hip_capture_bodies.end())
            return 0;
        node = it->second.lock();
    }
    if (!node || !wait || wait != node->loop_wait || seed != node->parent_entry_node || predicate != node->predicate)
        return 0;

    hipBatchMemOpNodeParams params {};
    if (hipGraphBatchMemOpNodeGetParams(node->loop_wait, &params) != hipSuccess || params.count != 1
        || !params.paramArray || params.flags)
        return 0;
    const auto& op = params.paramArray[0].waitValue;
    return op.operation == hipStreamMemOpWaitValue64 && op.address == node->completion && op.value64 == 0
        && op.flags == hipStreamWaitValueEq;
}

int wp_hip_graph_conditional_supported(int ordinal)
{
    if (!device_conditionals_requested()) return 0;
    if (host_retirement_requested() && !get_hip_graph_wait_signal()) {
        if (!ConditionalWorkerQueues::built_with_execution_contexts) return 0;
        int version = 0;
        if (hipRuntimeGetVersion(&version) != hipSuccess || (version != 71460850 && version != 71726434))
            return 0;
        if (!known_hip_ipc_provider()) return 0;
    }
    hipDeviceProp_t props {};
    if (hipGetDeviceProperties(&props, ordinal) != hipSuccess) return 0;
    std::string arch(props.gcnArchName);
    arch = arch.substr(0, arch.find(':'));
    if (arch != "gfx1036" && arch != "gfx1201") return 0;
    int can_map = 0, can_wait = 0;
    return hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, ordinal) == hipSuccess && can_map
        && hipDeviceGetAttribute(&can_wait, hipDeviceAttributeCanUseStreamWaitValue, ordinal) == hipSuccess && can_wait;
}

bool wp_cuda_graph_insert_if_else(void* context, void* stream, int, bool, int* condition, void** yes, void** no)
{
    return insert_hip_condition(context, stream, condition, yes, no, nullptr);
}

bool wp_cuda_graph_insert_while(void* context, void* stream, int, bool, int* condition, void** body, uint64_t* handle)
{
    return insert_hip_condition(context, stream, condition, body, nullptr, handle);
}

bool wp_cuda_graph_set_condition(void*, void*, int, bool, int* predicate, uint64_t handle)
{
    auto* node = reinterpret_cast<HipConditional*>(handle);
    if (node && node->predicate == predicate)
        return true;
    wp::set_error_string("HIP conditional loop predicate differs from its capture");
    return false;
}

bool wp_cuda_graph_check_conditional_body(void* body)
{
    auto graph = static_cast<hipGraph_t>(body);
    HipConditionRef node;
    {
        std::lock_guard<std::mutex> lock(hip_condition_registry_mutex);
        auto it = hip_capture_bodies.find(graph);
        if (it != hip_capture_bodies.end())
            node = it->second.lock();
    }
    if (!node) {
        wp::set_error_string("Unknown HIP conditional body");
        return false;
    }
    unsigned i = node->capture[1] == graph;
    if (!prepare_hip_body(*node, graph, node->branch[i]))
        return false;
    std::string error;
    node->ready[i] = true;
    if (!node->ready[0] || !node->ready[1]) return true;
    if (node->executor.printf_buffer()) {
        wp::hip_graph_hsa::PrintfFormats formats;
        for (const auto& branch : node->branch) {
            for (const auto& op : branch) {
                if (!op.kernel || !op.kernel->prints) continue;
                for (const auto& [key, fmt] : op.kernel->formats) {
                    auto [entry, inserted] = formats.emplace(key, fmt);
                    if (!inserted && entry->second != fmt) {
                        wp::set_error_string("Conflicting AMDGPU printf metadata");
                        return false;
                    }
                }
            }
        }
        if (!node->printf_service.start(node->executor.runtime(), node->executor.printf_buffer(),
                                        node->executor.printf_bytes(), std::move(formats), error)) {
            wp::set_error_string("Cannot initialize HIP graph printf service: %s", error.c_str());
            return false;
        }
    }
    if (node->program) {
        std::vector<DeviceOp> operations;
        if (!compile_device_condition(*node, *node, operations)) return false;
        // Every possible entry, including one reached by a jump or queue-size split,
        // records the straight-line dispatch run up to a required printf service.
        size_t dispatches = 0;
        for (auto it = operations.rbegin(); it != operations.rend(); ++it) {
            if (it->kind == DeviceOp::Dispatch) {
                dispatches = 1 + (it->printf_buffer ? 0 : dispatches);
                it->count = dispatches;
            } else {
                dispatches = 0;
            }
        }
        size_t bytes = operations.size() * sizeof(DeviceOp);
        auto* ops = static_cast<DeviceOp*>(node->executor.allocate_instructions(bytes, error));
        if (!ops || !node->executor.write_instructions(ops, operations.data(), bytes, error)) {
            wp::set_error_string("Cannot finalize GPU conditional program: %s", error.c_str());
            return false;
        }
        auto* q = node->executor.device_queue();
        const DeviceProgram program {
            ops,
            operations.size(),
            true,
            0,
            q,
            node->continuation->packet,
            node->executor.retired_signal(),
            node->executor.queue_fault(),
            node->executor.event_cursor(),
            q->base_address,
            q->doorbell_signal.handle,
            0,
            q->size - 1,
            node->executor.queue_in_device_memory() ? 1u : 0u,
        };
        if (!node->executor.write_instructions(node->program, &program, sizeof(program), error)) {
            wp::set_error_string("Cannot upload GPU conditional program: %s", error.c_str());
            return false;
        }
    }
    // Keep capture graphs until user object retirement: native graphs may own
    // referenced host objects and nested graphs independently of module references.
    return true;
}

bool wp_cuda_graph_insert_child_graph(void* context, void* stream_ptr, void* child_ptr)
{
    ContextGuard guard(context);
    auto stream = static_cast<hipStream_t>(stream_ptr);
    auto child = static_cast<hipGraph_t>(child_ptr);
    auto parent = get_capture_graph(stream);
    std::vector<hipGraphNode_t> deps;
    hipGraphNode_t node;
    return parent && validate_hip_child(child) && get_capture_dependencies(stream, deps)
        && check_cuda(hipGraphAddChildGraphNode(&node, parent, deps.data(), deps.size(), child))
        && check_cuda(hipStreamUpdateCaptureDependencies(stream, &node, 1, hipStreamSetCaptureDependencies));
}
