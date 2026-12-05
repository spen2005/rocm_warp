// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hsa_kernel_metadata.h"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <string_view>

namespace wp::hip_graph_hsa {

namespace metadata_detail {

// Clang emits a one-byte HIP compilation-unit identifier. Its device address
// belongs to this specific loaded module, even if two modules use identical ELF.
inline amd_comgr_status_t find_module_anchor(amd_comgr_symbol_t symbol, void* user)
{
    const auto info = api().symbol_get_info;
    amd_comgr_symbol_type_t type;
    auto status = info(symbol, AMD_COMGR_SYMBOL_INFO_TYPE, &type);
    if (status != AMD_COMGR_STATUS_SUCCESS || type != AMD_COMGR_SYMBOL_TYPE_OBJECT)
        return status;
    uint64_t size = 0;
    status = info(symbol, AMD_COMGR_SYMBOL_INFO_SIZE, &size);
    if (status != AMD_COMGR_STATUS_SUCCESS || size != 1)
        return status;
    uint64_t length = 0;
    status = info(symbol, AMD_COMGR_SYMBOL_INFO_NAME_LENGTH, &length);
    if (status != AMD_COMGR_STATUS_SUCCESS || !length || length > 128)
        return status;
    char name[129] {};
    status = info(symbol, AMD_COMGR_SYMBOL_INFO_NAME, name);
    if (status == AMD_COMGR_STATUS_SUCCESS && std::string_view(name, length).find("__hip_cuid_") == 0)
        static_cast<std::string*>(user)->assign(name, length);
    return status;
}

}  // namespace metadata_detail

// Call during preparation, on the HIP module's device. The caller owns a
// reference to the original HIP module until the final packet has completed.
// The runtime owns the returned executable; it must never be destroyed here.
inline bool borrowed_executable(
    hipModule_t module, const void* image, size_t bytes, decltype(&hsa_system_get_major_extension_table) extensions,
    hsa_executable_t& result, std::string& error)
{
    using namespace metadata_detail;
    if (!module || !image || !bytes || !extensions || !api().available() || !api().iterate_symbols
        || !api().symbol_get_info) {
        error = "Missing HIP module or ROCm loader services";
        return false;
    }
    Image data;
    std::string anchor;
    if (api().create_data(AMD_COMGR_DATA_KIND_EXECUTABLE, &data.value) != AMD_COMGR_STATUS_SUCCESS
        || api().set_data(data.value, bytes, static_cast<const char*>(image)) != AMD_COMGR_STATUS_SUCCESS
        || api().iterate_symbols(data.value, find_module_anchor, &anchor) != AMD_COMGR_STATUS_SUCCESS || anchor.empty()) {
        error = "No compiler-emitted HIP module identity symbol in code object";
        return false;
    }
    hipDeviceptr_t address {};
    size_t size = 0;
    if (hipModuleGetGlobal(&address, &size, module, anchor.c_str()) != hipSuccess || !address || size != 1) {
        error = "Could not identify loaded HIP module for " + anchor;
        return false;
    }
    hsa_ven_amd_loader_1_01_pfn_t table {};
    hsa_executable_t executable {};
    if (extensions(HSA_EXTENSION_AMD_LOADER, 1, sizeof(table), &table) != HSA_STATUS_SUCCESS
        || !table.hsa_ven_amd_loader_query_executable
        || table.hsa_ven_amd_loader_query_executable(address, &executable) != HSA_STATUS_SUCCESS || !executable.handle) {
        error = "ROCr could not resolve the executable owning the HIP module";
        return false;
    }
    result = executable;
    error.clear();
    return true;
}

}  // namespace wp::hip_graph_hsa
