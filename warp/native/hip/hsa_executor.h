// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_version.h>

#if defined(__linux__) && HIP_VERSION_MAJOR >= 7 && __has_include(<hsa/hsa.h>) && __has_include(<hsa/hsa_ext_amd.h>) \
    && __has_include(<hsa/hsa_ven_amd_loader.h>) && __has_include(<amd_comgr/amd_comgr.h>)
#define WP_HIP_GRAPH_HAS_HSA 1

#include "hsa_borrowed_executable.h"
#include "hsa_buffered_printf.h"
#include "hsa_graph_signal.h"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace wp::hip_graph_hsa {

// Load the same public ROCr ABI used by HIP, without imposing an HSA link or
// runtime dependency on ordinary Warp operations.
#define WP_HSA_FUNCTIONS(X) \
    X(hsa_amd_signal_create) X(hsa_amd_ipc_signal_attach) X(hsa_amd_signal_value_pointer) X(hsa_init) X(hsa_shut_down) X(hsa_status_string) X(hsa_iterate_agents) X(hsa_agent_get_info) \
    X(hsa_agent_iterate_regions) X(hsa_region_get_info) X(hsa_memory_allocate) X(hsa_memory_free) \
    X(hsa_system_get_major_extension_table) \
    X(hsa_executable_get_symbol_by_name) X(hsa_executable_symbol_get_info) \
    X(hsa_queue_create) X(hsa_queue_destroy) \
    X(hsa_amd_signal_async_handler) X(hsa_signal_create) X(hsa_signal_destroy) \
    X(hsa_signal_store_screlease) X(hsa_signal_load_scacquire) X(hsa_signal_wait_scacquire) X(hsa_amd_memory_async_copy)

struct Rocr {
    void* library = nullptr;
#define WP_HSA_DECLARE(name) decltype(&::name) name = nullptr;
    WP_HSA_FUNCTIONS(WP_HSA_DECLARE)
#undef WP_HSA_DECLARE

    Rocr() = default;
    Rocr(const Rocr&) = delete;
    ~Rocr() { if (library) dlclose(library); }

    decltype(&::hsa_amd_queue_set_priority) hsa_amd_queue_set_priority = nullptr;
    decltype(&::hsa_amd_pointer_info) hsa_amd_pointer_info = nullptr;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
    decltype(&::hsa_amd_queue_create) hsa_amd_queue_create = nullptr;
#endif

    bool load(std::string& error) {
        library = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            error = "Cannot load libhsa-runtime64.so.1";
            return false;
        }
#define WP_HSA_LOAD(name) \
        name = reinterpret_cast<decltype(name)>(dlsym(library, #name)); \
        if (!name) { error = "ROCr runtime lacks " #name; return false; }
        WP_HSA_FUNCTIONS(WP_HSA_LOAD)
#undef WP_HSA_LOAD
        hsa_amd_queue_set_priority = reinterpret_cast<decltype(hsa_amd_queue_set_priority)>(
            dlsym(library, "hsa_amd_queue_set_priority"));
        hsa_amd_pointer_info = reinterpret_cast<decltype(hsa_amd_pointer_info)>(
            dlsym(library, "hsa_amd_pointer_info"));
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
        hsa_amd_queue_create = reinterpret_cast<decltype(hsa_amd_queue_create)>(
            dlsym(library, "hsa_amd_queue_create"));
#endif
        return true;
    }
};
#undef WP_HSA_FUNCTIONS

struct Kernel {
    hsa_kernel_dispatch_packet_t packet{};
    PrintfFormats formats;
    bool prints = false;
};

// One executor is owned by a conditional execution plan. Its immutable argument
// storage and referenced executable objects survive the final replay.
class Executor {
public:
    Executor() = default;
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

    ~Executor() {
        destroy_device_queue();
        for (auto ptr : plan_memory_) api_.hsa_memory_free(ptr);
        for (auto& k : kernels_) if (k->packet.kernarg_address) api_.hsa_memory_free(k->packet.kernarg_address);
        if (printf_buffer_) api_.hsa_memory_free(printf_buffer_);
        if (upload_.handle) api_.hsa_signal_destroy(upload_);
        if (retired_.handle && !borrowed_retirement_) api_.hsa_signal_destroy(retired_);
        if (initialized_) api_.hsa_shut_down();
    }

    void destroy_device_queue() {
        if (queue_) {
            api_.hsa_queue_destroy(queue_);
            queue_ = nullptr;
        }
    }
    hsa_queue_t* device_queue() const { return queue_; }
    bool queue_in_device_memory() const { return queue_in_dev_mem_; }
    int* queue_fault() const { return gpu_fault_; }
    hsa_signal_t retired_signal() const { return retired_; }
    EventCursor* event_cursor() const { return event_cursor_; }
    EventSlot* allocate_event_slot(std::string& error) {
        return static_cast<EventSlot*>(allocate_for_graph(region_, sizeof(EventSlot), error));
    }
    bool create_retirement_signal(volatile hsa_signal_value_t** address, bool per_launch, std::string& error) {
        if (per_launch) {
            event_cursor_ = static_cast<EventCursor*>(allocate_for_graph(region_, sizeof(EventCursor), error));
            if (!event_cursor_) return false;
            *event_cursor_ = {};
            event_cursor_->head = &event_cursor_->sentinel;
            return true;
        }
        return check(api_.hsa_amd_signal_create(0, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &retired_),
                     "create graph completion signal", error)
            && check(api_.hsa_amd_signal_value_pointer(retired_, address), "find graph completion signal address", error);
    }
    bool borrow_retirement_signal(hsa_signal_t signal, void* allocation, std::string& error) {
        volatile hsa_signal_value_t* address = nullptr;
        if (!signal.handle || !check(api_.hsa_amd_signal_value_pointer(signal, &address), "resolve HIP graph signal", error)
            || address != allocation) {
            error = "HIP graph wait signal does not reference its allocation";
            return false;
        }
        borrowed_retirement_ = true;
        retired_ = signal;
        api_.hsa_signal_store_screlease(retired_, 0);
        return true;
    }
    hsa_agent_t device_agent() const { return gpu_; }
    const Rocr& runtime() const { return api_; }
    void* printf_buffer() const { return printf_buffer_; }
    size_t printf_bytes() const { return printf_bytes_; }
    void* allocate_instructions(size_t bytes, std::string& error) {
        return allocate_for_graph(device_region_.handle ? device_region_ : region_, bytes, error);
    }
    bool write_instructions(void* device, const void* data, size_t bytes, std::string& error) {
        if (!device_region_.handle) {
            std::memcpy(device, data, bytes);
            return true;
        }
        void* staging = nullptr;
        if (!check(api_.hsa_memory_allocate(region_, bytes, &staging), "allocate conditional upload staging", error))
            return false;
        std::memcpy(staging, data, bytes);
        api_.hsa_signal_store_screlease(upload_, 1);
        bool ok = check(api_.hsa_amd_memory_async_copy(device, gpu_, staging, cpu_, bytes, 0, nullptr, upload_),
                        "submit conditional instruction upload", error);
        if (ok) {
            hsa_signal_value_t result;
            do {
                result = api_.hsa_signal_wait_scacquire(upload_, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
            } while (result >= 1);
            if (result != 0) {
                error = "ROCr conditional instruction upload failed";
                ok = false;
            }
        }
        api_.hsa_memory_free(staging);
        return ok;
    }

    // Nested branches use the outer program's queue, fault flag and retirement signal.
    bool enable_device_queue(std::string& error) {
        queue_in_dev_mem_ = false;
        gpu_fault_ = static_cast<int*>(allocate_for_graph(region_, sizeof(int), error));
        if (!gpu_fault_) return false;
        *gpu_fault_ = 0;
        auto status = api_.hsa_agent_iterate_regions(gpu_, find_device_region, this);
        if (status != HSA_STATUS_INFO_BREAK && !check(status, "enumerate device regions", error)) return false;
        if (device_region_.handle && !check(api_.hsa_signal_create(0, 0, nullptr, &upload_),
                                             "create instruction upload signal", error)) return false;
        uint32_t min_size = 0, max_size = 0;
        if (!check(api_.hsa_agent_get_info(gpu_, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &min_size), "GPU queue size", error)
            || !check(api_.hsa_agent_get_info(gpu_, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &max_size), "GPU max queue size", error))
            return false;
        uint32_t queue_size = min_size < 256u ? 256u : min_size;
        if (max_size && queue_size > max_size)
            queue_size = max_size;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
        // Prefer device-memory ring buffer + queue descriptor so GPU-side AQL publication
        // and queue index updates avoid PCIe/MES wake penalties; fall back cleanly if unsupported.
        const char* dev_mem_env = std::getenv("WARP_HSA_QUEUE_DEVICE_MEM");
        const int dev_mem_mode = (dev_mem_env && dev_mem_env[0] >= '0' && dev_mem_env[0] <= '2') ? (dev_mem_env[0] - '0') : 2;
        if (dev_mem_mode > 0 && api_.hsa_amd_queue_create) {
            const uint16_t attempts[] = {
                static_cast<uint16_t>(static_cast<uint16_t>(HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF)
                                      | static_cast<uint16_t>(HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR)),
                static_cast<uint16_t>(HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF),
            };
            const size_t first_attempt = dev_mem_mode >= 2 ? 0u : 1u;
            for (size_t a = first_attempt; a < 2u; ++a) {
                hsa_amd_queue_create_desc_t desc{};
                desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
                desc.flags = attempts[a];
                desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
                desc.queue_size_bytes = queue_size * 64u;
                desc.priority = HSA_AMD_QUEUE_PRIORITY_HIGH;
                desc.callback = on_queue_error;
                desc.callback_data = this;
                desc.engine.compute.type = HSA_QUEUE_TYPE_SINGLE;
                desc.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;
                if (api_.hsa_amd_queue_create(gpu_, &desc, 1) == HSA_STATUS_SUCCESS && desc.queue) {
                    queue_ = desc.queue;
                    queue_in_dev_mem_ = true;
                    return true;
                }
            }
        }
#endif
        if (!check(api_.hsa_queue_create(gpu_, queue_size, HSA_QUEUE_TYPE_SINGLE, on_queue_error, this,
                                         UINT32_MAX, UINT32_MAX, &queue_), "create ROCr dispatch queue", error))
            return false;
        if (api_.hsa_amd_queue_set_priority)
            (void)api_.hsa_amd_queue_set_priority(queue_, HSA_AMD_QUEUE_PRIORITY_HIGH);
        if (api_.hsa_amd_pointer_info && queue_->base_address) {
            hsa_amd_pointer_info_t info{};
            info.size = sizeof(info);
            if (api_.hsa_amd_pointer_info(queue_->base_address, &info, nullptr, nullptr, nullptr) == HSA_STATUS_SUCCESS
                && info.type == HSA_EXT_POINTER_TYPE_HSA
                && info.agentOwner.handle == gpu_.handle) {
                queue_in_dev_mem_ = true;
            }
        }
        if (!queue_in_dev_mem_) {
            const char* hsa_dev_mem = std::getenv("HSA_ALLOCATE_QUEUE_DEV_MEM");
            if (hsa_dev_mem && hsa_dev_mem[0] == '1')
                queue_in_dev_mem_ = true;
        }
        return true;
    }

    bool init(int hip_ordinal, std::string& error) {
        ordinal_ = hip_ordinal;
        if (initialized_ || !api_.load(error)) return false;
        char pci[32]{};
        if (hipDeviceGetPCIBusId(pci, sizeof(pci), hip_ordinal) != hipSuccess ||
            std::sscanf(pci, "%x:%x:%x.%x", &domain_, &bus_, &device_, &function_) != 4) {
            error = "Cannot identify HIP device PCI address for ROCr dispatch";
            return false;
        }
        if (!check(api_.hsa_init(), "hsa_init", error)) return false;
        initialized_ = true;
        if (!check(api_.hsa_iterate_agents(find_agent, this), "enumerate HSA agents", error)) return false;
        if (!gpu_.handle || !cpu_.handle) {
            error = std::string("No matching ROCr GPU/CPU agent for HIP device ") + pci;
            return false;
        }
        auto status = api_.hsa_agent_iterate_regions(cpu_, find_region, this);
        if (status != HSA_STATUS_INFO_BREAK || !region_.handle) {
            error = "No HSA kernarg allocation region for the host agent";
            return false;
        }
        return true;
    }

    Kernel* prepare(hipModule_t module, const void* image, size_t image_bytes, const char* entry, const hipKernelNodeParams& params,
                    std::string& error) {
        if (!image || !image_bytes || !entry || !*entry || params.extra) {
            error = "ROCr dispatch requires a retained Warp code object, entry name and explicit kernel arguments";
            return nullptr;
        }
        hsa_executable_t executable{};
        if (!borrowed_executable(module, image, image_bytes, api_.hsa_system_get_major_extension_table, executable, error)) return nullptr;
        return prepare_in_executable(executable, image, image_bytes, entry, params, error);
    }

    Kernel* prepare_in_executable(hsa_executable_t executable, const void* image, size_t image_bytes,
                                  const char* entry, const hipKernelNodeParams& params, std::string& error) {
        KernelLayout layout{};
        if (!kernel_layout(image, image_bytes, entry, layout, error)) return nullptr;
        std::string symbol(entry);
        if (symbol.size() < 3 || symbol.compare(symbol.size() - 3, 3, ".kd") != 0) symbol += ".kd";
        hsa_executable_symbol_t sym{};
        if (!check(api_.hsa_executable_get_symbol_by_name(executable, symbol.c_str(), &gpu_, &sym),
                   "find ROCr kernel symbol", error)) return nullptr;

        // Insert before acquiring native resources so a failed preparation is cleaned up too.
        kernels_.push_back(std::make_unique<Kernel>());
        auto& packet = kernels_.back()->packet;
        uint32_t argbytes = 0, alignment = 0;
        bool dynamic_stack = false;
        auto info = [&](hsa_executable_symbol_info_t property, void* out) {
            return check(api_.hsa_executable_symbol_get_info(sym, property, out), "read ROCr kernel descriptor", error);
        };
        if (!info(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &argbytes)
            || !info(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT, &alignment)
            || !info(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &packet.kernel_object)
            || !info(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &packet.group_segment_size)
            || !info(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &packet.private_segment_size)
            || !info(HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_DYNAMIC_CALLSTACK, &dynamic_stack)) return nullptr;
        if (dynamic_stack || layout.kernarg_size != argbytes || !alignment ||
            params.sharedMemBytes > UINT32_MAX - packet.group_segment_size) {
            error = "Unsupported dynamic stack, inconsistent kernarg metadata, or excessive LDS request";
            return nullptr;
        }
        packet.group_segment_size += params.sharedMemBytes;
        if (argbytes) {
            if (!check(api_.hsa_memory_allocate(region_, argbytes, &packet.kernarg_address), "allocate kernargs", error))
                return nullptr;
            if (reinterpret_cast<uintptr_t>(packet.kernarg_address) % alignment) {
                error = "ROCr kernarg allocation does not meet the kernel alignment requirement";
                return nullptr;
            }
            std::memset(packet.kernarg_address, 0, argbytes);
        }
        const uint32_t grid[] = {params.gridDim.x, params.gridDim.y, params.gridDim.z};
        const uint32_t group[] = {params.blockDim.x, params.blockDim.y, params.blockDim.z};
        uint32_t total[3];
        for (unsigned i = 0; i < 3; i++) {
            if (!group[i] || group[i] > UINT16_MAX || !grid[i] || grid[i] > UINT32_MAX / group[i]) {
                error = "HIP launch dimensions cannot be represented in an AQL dispatch packet";
                return nullptr;
            }
            total[i] = grid[i] * group[i];
        }
        packet.grid_size_x = total[0]; packet.grid_size_y = total[1]; packet.grid_size_z = total[2];
        packet.workgroup_size_x = group[0]; packet.workgroup_size_y = group[1]; packet.workgroup_size_z = group[2];
        const uint16_t dims = total[2] != 1 ? 3 : (total[1] != 1 ? 2 : 1);
        packet.setup = dims << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        packet.header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER)
            | (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
            | (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        size_t explicit_index = 0;
        for (const auto& arg : layout.args) {
            if (arg.offset > argbytes || arg.size > argbytes - arg.offset) {
                error = "Kernel argument extends past the kernarg segment";
                return nullptr;
            }
            auto* dst = static_cast<char*>(packet.kernarg_address) + arg.offset;
            if (arg.kind == "by_value" || arg.kind == "global_buffer") {
                if (!params.kernelParams || !params.kernelParams[explicit_index]) {
                    error = "HIP graph omitted a required explicit kernel argument";
                    return nullptr;
                }
                std::memcpy(dst, params.kernelParams[explicit_index++], arg.size);
            } else if (arg.kind == "hidden_dynamic_lds_size" && arg.size == sizeof(uint32_t)) {
                uint32_t bytes = params.sharedMemBytes;
                std::memcpy(dst, &bytes, sizeof(bytes));
            } else if (arg.kind == "hidden_printf_buffer" && arg.size == sizeof(void*)) {
                if (!printf_buffer_) {
                    hipDeviceProp_t props{};
                    if (hipGetDeviceProperties(&props, ordinal_) != hipSuccess || props.maxThreadsPerBlock < 1) {
                        error = "Cannot determine the HIP printf buffer size";
                        return nullptr;
                    }
                    // ROCclr allocates 4096 bytes per maximum workgroup lane.
                    printf_bytes_ = static_cast<size_t>(props.maxThreadsPerBlock) * 4096;
                    if (!check(api_.hsa_memory_allocate(region_, printf_bytes_, &printf_buffer_), "allocate printf buffer", error))
                        return nullptr;
                    static_cast<uint32_t*>(printf_buffer_)[0] = 0;
                    static_cast<uint32_t*>(printf_buffer_)[1] = printf_bytes_ - 8;
                }
                if (!read_printf_formats(image, image_bytes, kernels_.back()->formats, error)) return nullptr;
                std::memcpy(dst, &printf_buffer_, sizeof(printf_buffer_));
                kernels_.back()->prints = true;
                packet.header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER)
                    | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
                    | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
            } else if (!set_hidden(dst, arg.kind, arg.size, grid, group, dims)) {
                error = "Unsupported hidden kernel argument or size: " + arg.kind;
                return nullptr;
            }
        }
        return kernels_.back().get();
    }

private:
    std::vector<void*> plan_memory_;
    int* gpu_fault_ = nullptr;
    hsa_signal_t retired_ {};
    EventCursor* event_cursor_ {};
    bool borrowed_retirement_ = false;
    int ordinal_ = -1;
    void* printf_buffer_ = nullptr;
    size_t printf_bytes_ = 0;
    Rocr api_;
    bool initialized_ = false;
    unsigned domain_ = 0, bus_ = 0, device_ = 0, function_ = 0;
    hsa_agent_t cpu_{}, gpu_{};
    hsa_region_t region_{}, device_region_{};
    hsa_signal_t upload_{};
    hsa_queue_t* queue_ = nullptr;
    bool queue_in_dev_mem_ = false;
    std::vector<std::unique_ptr<Kernel>> kernels_;

    void* allocate_for_graph(hsa_region_t region, size_t bytes, std::string& error) {
        // Acquire bookkeeping storage first, so a failed vector growth cannot leak the HSA allocation.
        plan_memory_.push_back(nullptr);
        if (!check(api_.hsa_memory_allocate(region, bytes, &plan_memory_.back()), "allocate GPU conditional storage", error)) {
            plan_memory_.pop_back();
            return nullptr;
        }
        return plan_memory_.back();
    }

    bool check(hsa_status_t status, const char* operation, std::string& error) {
        if (status == HSA_STATUS_SUCCESS) return true;
        const char* text = nullptr;
        api_.hsa_status_string(status, &text);
        error = std::string(operation) + ": " + (text ? text : std::to_string(status));
        return false;
    }

    static hsa_status_t find_agent(hsa_agent_t agent, void* data) {
        auto& self = *static_cast<Executor*>(data);
        hsa_device_type_t type;
        auto status = self.api_.hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
        if (status != HSA_STATUS_SUCCESS) return status;
        if (type == HSA_DEVICE_TYPE_CPU && !self.cpu_.handle) self.cpu_ = agent;
        if (type == HSA_DEVICE_TYPE_GPU) {
            uint32_t domain = 0, bdf = 0;
            if (self.api_.hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain)
                == HSA_STATUS_SUCCESS
                && self.api_.hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf)
                    == HSA_STATUS_SUCCESS
                && domain == self.domain_ && bdf == ((self.bus_ << 8) | (self.device_ << 3) | self.function_))
                self.gpu_ = agent;
        }
        return HSA_STATUS_SUCCESS;
    }

    static hsa_status_t find_device_region(hsa_region_t region, void* data) {
        auto& self = *static_cast<Executor*>(data);
        hsa_region_segment_t segment;
        uint32_t flags = 0;
        bool alloc = false;
        if (self.api_.hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment) == HSA_STATUS_SUCCESS
            && segment == HSA_REGION_SEGMENT_GLOBAL
            && self.api_.hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags) == HSA_STATUS_SUCCESS
            && (flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED)
            && self.api_.hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &alloc) == HSA_STATUS_SUCCESS
            && alloc) {
            self.device_region_ = region;
            return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
    }

    static hsa_status_t find_region(hsa_region_t region, void* data) {
        auto& self = *static_cast<Executor*>(data);
        hsa_region_segment_t segment;
        uint32_t flags = 0;
        if (self.api_.hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment) == HSA_STATUS_SUCCESS
            && segment == HSA_REGION_SEGMENT_GLOBAL
            && self.api_.hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags) == HSA_STATUS_SUCCESS
            && (flags & HSA_REGION_GLOBAL_FLAG_KERNARG)) {
            self.region_ = region;
            return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
    }

    static bool set_hidden(void* dst, const std::string& kind, size_t size, const uint32_t* grid,
                           const uint32_t* group, uint16_t dims) {
        if (kind == "hidden_grid_dims" && size == sizeof(dims)) {
            std::memcpy(dst, &dims, size);
            return true;
        }
        if (kind.empty() || kind.back() < 'x' || kind.back() > 'z') return false;
        const int axis = kind.back() - 'x';
        if (kind == std::string("hidden_block_count_") + kind.back() && size == sizeof(uint32_t)) {
            std::memcpy(dst, grid + axis, size);
            return true;
        }
        if (kind == std::string("hidden_group_size_") + kind.back() && size == sizeof(uint16_t)) {
            const uint16_t v = static_cast<uint16_t>(group[axis]);
            std::memcpy(dst, &v, size);
            return true;
        }
        // HIP grids have whole blocks and a zero global work offset.
        return (kind == std::string("hidden_remainder_") + kind.back() && size == sizeof(uint16_t))
            || (kind == std::string("hidden_global_offset_") + kind.back() && size == sizeof(uint64_t));
    }

    static void on_queue_error(hsa_status_t status, hsa_queue_t*, void* data) {
        if (status == HSA_STATUS_SUCCESS) return;
        auto& self = *static_cast<Executor*>(data);
        if (self.gpu_fault_) __atomic_store_n(self.gpu_fault_, int(status), __ATOMIC_RELEASE);
        hsa_signal_t signal = self.retired_;
        if (self.event_cursor_) {
            EventSlot* active = __atomic_load_n(&self.event_cursor_->head, __ATOMIC_ACQUIRE);
            if (active) signal = active->signal;
        }
        if (signal.handle) self.api_.hsa_signal_store_screlease(signal, 0);
    }

};

} // namespace wp::hip_graph_hsa

#else
#define WP_HIP_GRAPH_HAS_HSA 0
#endif
