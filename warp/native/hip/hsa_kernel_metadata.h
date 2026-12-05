// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host-only Linux ROCm code. Read the compiler's code-object ABI before preparing
// an HSA dispatch. COMGR represents both integers and strings as string nodes.
#include <amd_comgr/amd_comgr.h>
#include <dlfcn.h>

#include <charconv>
#include <string>
#include <utility>
#include <vector>

namespace wp::hip_graph_hsa {

struct KernelArgumentLayout {
    size_t offset, size;
    std::string kind;
};

struct KernelLayout {
    std::vector<KernelArgumentLayout> args;
    size_t kernarg_size {};
};

namespace metadata_detail {

struct Comgr {
    void* library = dlopen("libamd_comgr.so.3", RTLD_LOCAL | RTLD_LAZY);
#define WP_COMGR_FUNCTION(name) \
    decltype(&amd_comgr_##name) name = library ? reinterpret_cast<decltype(name)>(dlsym(library, "amd_comgr_" #name)) : nullptr
    WP_COMGR_FUNCTION(iterate_symbols);
    WP_COMGR_FUNCTION(symbol_get_info);
    WP_COMGR_FUNCTION(create_data);
    WP_COMGR_FUNCTION(release_data);
    WP_COMGR_FUNCTION(set_data);
    WP_COMGR_FUNCTION(get_data_metadata);
    WP_COMGR_FUNCTION(destroy_metadata);
    WP_COMGR_FUNCTION(metadata_lookup);
    WP_COMGR_FUNCTION(index_list_metadata);
    WP_COMGR_FUNCTION(get_metadata_list_size);
    WP_COMGR_FUNCTION(get_metadata_string);
#undef WP_COMGR_FUNCTION
    bool available() const
    {
        return create_data && release_data && set_data && get_data_metadata && destroy_metadata && metadata_lookup
            && index_list_metadata && get_metadata_list_size && get_metadata_string;
    }
    ~Comgr()
    {
        if (library)
            dlclose(library);
    }
};

inline const Comgr& api()
{
    static const Comgr instance;
    return instance;
}

struct Image {
    amd_comgr_data_t value {};
    ~Image()
    {
        if (value.handle)
            api().release_data(value);
    }
};

struct Node {
    amd_comgr_metadata_node_t value {};
    Node() = default;
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    ~Node()
    {
        if (value.handle)
            api().destroy_metadata(value);
    }
    bool lookup(const char* key, Node& result) const
    {
        return api().metadata_lookup(value, key, &result.value) == AMD_COMGR_STATUS_SUCCESS;
    }
    bool item(size_t index, Node& result) const
    {
        return api().index_list_metadata(value, index, &result.value) == AMD_COMGR_STATUS_SUCCESS;
    }
    bool length(size_t& result) const
    {
        return api().get_metadata_list_size(value, &result) == AMD_COMGR_STATUS_SUCCESS;
    }
    bool string(const char* key, std::string& result) const
    {
        Node field;
        size_t length = 0;
        if (!lookup(key, field) || api().get_metadata_string(field.value, &length, nullptr) != AMD_COMGR_STATUS_SUCCESS
            || length == 0)
            return false;
        result.resize(length);
        if (api().get_metadata_string(field.value, &length, result.data()) != AMD_COMGR_STATUS_SUCCESS
            || result.back() != '\0')
            return false;
        result.pop_back();
        return true;
    }
    bool integer(const char* key, size_t& result) const
    {
        std::string text;
        if (!string(key, text))
            return false;
        auto end = text.data() + text.size();
        auto parsed = std::from_chars(text.data(), end, result);
        return parsed.ec == std::errc() && parsed.ptr == end;
    }
};

}  // namespace metadata_detail

inline bool kernel_layout(const void* image, size_t bytes, const char* entry, KernelLayout& out, std::string& error)
{
    using namespace metadata_detail;
    if (!api().available()) {
        error = "AMD COMGR metadata API is unavailable";
        return false;
    }
    Image data;
    Node root, kernels;
    size_t count = 0;
    if (!image || !bytes || !entry
        || api().create_data(AMD_COMGR_DATA_KIND_EXECUTABLE, &data.value) != AMD_COMGR_STATUS_SUCCESS
        || api().set_data(data.value, bytes, static_cast<const char*>(image)) != AMD_COMGR_STATUS_SUCCESS
        || api().get_data_metadata(data.value, &root.value) != AMD_COMGR_STATUS_SUCCESS
        || !root.lookup("amdhsa.kernels", kernels) || !kernels.length(count)) {
        error = "Missing AMDGPU executable kernel metadata";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        Node kernel;
        std::string name, symbol;
        if (!kernels.item(i, kernel) || !kernel.string(".name", name) || !kernel.string(".symbol", symbol)) {
            error = "Missing AMDGPU kernel name or symbol";
            return false;
        }
        if (name != entry && symbol != entry)
            continue;

        Node args;
        KernelLayout layout;
        size_t nargs = 0;
        if (!kernel.integer(".kernarg_segment_size", layout.kernarg_size)
            || !kernel.lookup(".args", args) || !args.length(nargs)) {
            error = "Missing AMDGPU kernel argument layout for " + name;
            return false;
        }
        size_t previous_end = 0;
        for (size_t j = 0; j < nargs; ++j) {
            Node field;
            KernelArgumentLayout arg {};
            if (!args.item(j, field) || !field.integer(".offset", arg.offset) || !field.integer(".size", arg.size)
                || !field.string(".value_kind", arg.kind) || arg.kind.empty() || !arg.size
                || arg.offset < previous_end || arg.offset > layout.kernarg_size
                || arg.size > layout.kernarg_size - arg.offset) {
                error = "Invalid AMDGPU kernel argument layout for " + name;
                return false;
            }
            previous_end = arg.offset + arg.size;
            layout.args.push_back(std::move(arg));
        }
        out = std::move(layout);
        error.clear();
        return true;
    }
    error = std::string("No AMDGPU kernel metadata for ") + entry;
    return false;
}

}  // namespace wp::hip_graph_hsa
