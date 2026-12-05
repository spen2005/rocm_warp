// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hsa_executor.h"

namespace wp::hip_graph_hsa {

// Resolve Warp's native HIP module by its exported device symbol. The loader owns the image and
// code object for as long as the corresponding warp.so and HIP context are live.
struct NativeImage {
    hsa_ven_amd_loader_1_01_pfn_t loader {};
    hsa_executable_t executable {};
    hsa_agent_t agent {};
    const void* image {};
    size_t bytes {};

    bool segments(const Executor& executor, std::vector<hsa_ven_amd_loader_segment_descriptor_t>& out,
                  std::string& error)
    {
        agent = executor.device_agent();
        if (executor.runtime().hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader), &loader)
                != HSA_STATUS_SUCCESS) {
            error = "Cannot query ROCr loader";
            return false;
        }
        // Each call takes a coherent snapshot. A concurrent module load can change the count between calls.
        hsa_status_t status;
        do {
            size_t count = 0;
            if (loader.hsa_ven_amd_loader_query_segment_descriptors(nullptr, &count) != HSA_STATUS_SUCCESS || !count) {
                error = "No loaded ROCr segments";
                return false;
            }
            out.resize(count);
            status = loader.hsa_ven_amd_loader_query_segment_descriptors(out.data(), &count);
        } while (status == HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
        if (status != HSA_STATUS_SUCCESS) error = "Cannot query loaded ROCr segments";
        return status == HSA_STATUS_SUCCESS;
    }

    static bool contains(const hsa_ven_amd_loader_segment_descriptor_t& segment, uintptr_t address)
    {
        uintptr_t base = reinterpret_cast<uintptr_t>(segment.segment_base);
        return address >= base && address - base < segment.segment_size;
    }

    void use(const hsa_ven_amd_loader_segment_descriptor_t& segment)
    {
        image = segment.code_object_storage_base;
        bytes = segment.code_object_storage_size;
        executable = segment.executable;
    }

    bool resolve_kernel(const Executor& executor, const void* host_symbol, const void* owner_symbol,
                        std::string& entry, std::string& error)
    {
        Dl_info owner {}, function {};
        hipFunction_t handle {};
        if (!dladdr(owner_symbol, &owner) || !dladdr(host_symbol, &function) || owner.dli_fbase != function.dli_fbase
            || hipGetFuncBySymbol(&handle, host_symbol) != hipSuccess || !handle) {
            error = "Conditional kernel has no retained Warp HIP module or registered native symbol";
            return false;
        }
        const char* kernel_name = hipKernelNameRef(handle);
        if (!kernel_name || !*kernel_name) {
            error = "Cannot identify registered Warp HIP kernel";
            return false;
        }
        entry = kernel_name;
        const std::string symbol = entry + ".kd";
        std::vector<hsa_ven_amd_loader_segment_descriptor_t> objects;
        if (!segments(executor, objects, error)) return false;
        uint64_t matched = 0;
        for (const auto& seg : objects) {
            if (seg.agent.handle != agent.handle) continue;
            hsa_executable_symbol_t sym {};
            if (executor.runtime().hsa_executable_get_symbol_by_name(seg.executable, symbol.c_str(), &agent, &sym)
                != HSA_STATUS_SUCCESS) continue;
            uint64_t object = 0;
            if (executor.runtime().hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &object)
                != HSA_STATUS_SUCCESS || !object || (matched && matched != object)) {
                error = "Ambiguous native AMD kernel object for " + entry;
                return false;
            }
            matched = object;
            Dl_info backing {};
            if (contains(seg, object) && seg.code_object_storage_type == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY
                && dladdr(seg.code_object_storage_base, &backing) && backing.dli_fbase == owner.dli_fbase) {
                use(seg);
            }
        }
        if (!image) {
            error = "Cannot prove Warp native image ownership for " + entry;
            return false;
        }
        return true;
    }

    bool resolve(const Executor& executor, const void* anchor)
    {
        std::string error;
        std::vector<hsa_ven_amd_loader_segment_descriptor_t> objects;
        if (!segments(executor, objects, error)) return false;
        for (const auto& seg : objects) {
            if (seg.agent.handle == agent.handle && contains(seg, reinterpret_cast<uintptr_t>(anchor))
                && seg.code_object_storage_type == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY) {
                use(seg);
                return image && bytes;
            }
        }
        return false;
    }
};
} // namespace wp::hip_graph_hsa
