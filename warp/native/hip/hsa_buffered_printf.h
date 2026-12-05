// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hsa_kernel_metadata.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string_view>

namespace wp::hip_graph_hsa {
using PrintfFormats = std::map<uint64_t, std::string>;

// HIPRTC's buffered printf stores a hash of constant format strings in each
// record. The corresponding text is in the linked code object's metadata.
inline bool read_printf_formats(const void* bytes, size_t size, PrintfFormats& formats, std::string& error)
{
    using namespace metadata_detail;
    Image data;
    Node root, list;
    size_t count = 0;
    error = "Malformed AMDGPU buffered printf metadata";
    if (api().create_data(AMD_COMGR_DATA_KIND_EXECUTABLE, &data.value) != AMD_COMGR_STATUS_SUCCESS
        || api().set_data(data.value, size, static_cast<const char*>(bytes)) != AMD_COMGR_STATUS_SUCCESS
        || api().get_data_metadata(data.value, &root.value) != AMD_COMGR_STATUS_SUCCESS
        || !root.lookup("amdhsa.printf", list) || !list.length(count)) return false;
    for (size_t i = 0; i < count; ++i) {
        Node item;
        size_t n = 0;
        if (!list.item(i, item) || api().get_metadata_string(item.value, &n, nullptr) != AMD_COMGR_STATUS_SUCCESS || !n)
            return false;
        std::string text(n, '\0');
        if (api().get_metadata_string(item.value, &n, text.data()) != AMD_COMGR_STATUS_SUCCESS || text.back() != '\0')
            return false;
        text.pop_back();
        size_t comma = text.find(',');
        if (text.compare(0, 4, "0:0:") || comma == std::string::npos || comma <= 4) return false;
        uint64_t hash;
        auto value = std::from_chars(text.data()+4, text.data()+comma, hash, 16);
        if (value.ec != std::errc() || value.ptr != text.data()+comma) return false;
        auto fmt = text.substr(comma+1);
        const auto inserted = formats.emplace(hash, fmt);
        if (!inserted.second && inserted.first->second != fmt) return false;
    }
    error.clear();
    return true;
}

// Decode a HIP buffered record without interpreting a device pointer on the host.
// Each scalar occupies eight bytes. Strings include their terminator and padding.
inline bool render_printf_record(std::string_view format, const char* args, size_t bytes, std::string& out)
{
    auto next = [&](uint64_t& value) {
        if (bytes < sizeof(value)) return false;
        std::memcpy(&value, args, sizeof(value));
        args += sizeof(value);
        bytes -= sizeof(value);
        return true;
    };
    size_t pos = 0;
    while (pos < format.size()) {
        size_t start = format.find('%', pos);
        if (start == format.npos) {
            out.append(format.substr(pos));
            break;
        }
        out.append(format.substr(pos, start - pos));
        pos = start + 1;
        if (pos < format.size() && format[pos] == '%') {
            out.push_back('%');
            ++pos;
            continue;
        }
        auto has = [&](std::string_view chars) {
            return pos < format.size() && chars.find(format[pos]) != chars.npos;
        };
        while (has("-+ #0'")) ++pos;
        int stars[2] {};
        int count = 0;
        auto field = [&]() {
            if (has("*")) {
                ++pos;
                uint64_t raw;
                if (!next(raw)) return false;
                stars[count++] = static_cast<int32_t>(raw);
            } else {
                while (has("0123456789")) ++pos;
            }
            return true;
        };
        if (!field()) return false;
        if (has(".")) {
            ++pos;
            if (!field()) return false;
        }
        auto spec = std::string(format.substr(start, pos - start));
        size_t mod = pos;
        if (has("hl")) {
            char c = format[pos++];
            if (pos < format.size() && format[pos] == c) ++pos;
        } else if (has("ztj")) {
            ++pos;
        }
        const auto length = format.substr(mod, pos - mod);
        if (pos == format.size()) return false;
        char kind = format[pos++];
        auto append = [&](auto value) {
            auto print = [&](char* dst, size_t size) {
                if (count == 0) return std::snprintf(dst, size, spec.c_str(), value);
                if (count == 1) return std::snprintf(dst, size, spec.c_str(), stars[0], value);
                return std::snprintf(dst, size, spec.c_str(), stars[0], stars[1], value);
            };
            char local[128];
            const int n = print(local, sizeof(local));
            if (n < 0) return false;
            if (static_cast<size_t>(n) < sizeof(local)) {
                out.append(local, n);
            } else {
                const size_t offset = out.size();
                out.resize(offset + n + 1);
                if (print(out.data() + offset, static_cast<size_t>(n) + 1) != n) return false;
                out.pop_back();
            }
            return true;
        };
        if (kind == 's' && length.empty()) {
            const char* end = static_cast<const char*>(std::memchr(args, 0, bytes));
            if (!end) return false;
            size_t padded = (static_cast<size_t>(end - args) + 8) & ~size_t(7);
            spec += kind;
            if (padded > bytes || !append(args)) return false;
            args += padded;
            bytes -= padded;
            continue;
        }
        uint64_t raw;
        if (!next(raw)) return false;
        if (std::string_view("diouxX").find(kind) != format.npos) {
            // Linux ROCm hosts and device code use LP64. Normalize the host
            // variadic argument type, retaining narrowing specified by h/hh.
            if (length.empty()) raw = static_cast<uint32_t>(raw);
            if (length == "h") raw = static_cast<uint16_t>(raw);
            if (length == "hh") raw = static_cast<uint8_t>(raw);
            spec += "ll";
            spec += kind;
            if (kind == 'd' || kind == 'i') {
                int64_t signed_value = static_cast<int64_t>(raw);
                if (length.empty()) signed_value = static_cast<int32_t>(raw);
                if (length == "h") signed_value = static_cast<int16_t>(raw);
                if (length == "hh") signed_value = static_cast<int8_t>(raw);
                if (!append(static_cast<long long>(signed_value))) return false;
            } else if (!append(static_cast<unsigned long long>(raw))) return false;
        } else {
            spec += kind;
            if (std::string_view("eEfFgGaA").find(kind) != format.npos && (length.empty() || length == "l")) {
                double v;
                std::memcpy(&v, &raw, sizeof(v));
                if (!append(v)) return false;
            } else if (kind == 'p' && length.empty()) {
                if (!append(reinterpret_cast<void*>(static_cast<uintptr_t>(raw)))) return false;
            } else if (kind == 'c' && length.empty()) {
                if (!append(static_cast<int>(raw))) return false;
            } else return false;
        }
    }
    return bytes == 0;
}

inline bool drain_printf(void* buffer, size_t bytes, const PrintfFormats& formats, std::string& error)
{
    if (!buffer || bytes < 8) { error = "Invalid AMDGPU printf buffer"; return false; }
    const auto* header = static_cast<const uint32_t*>(buffer);
    const auto* record = reinterpret_cast<const char*>(header+2);
    size_t remaining = header[0];
    if (!remaining) return true;
    error = "Malformed AMDGPU buffered printf record";
    if (remaining > bytes-8) return false;
    while (remaining) {
        if (remaining < 12) return false;
        uint32_t ctrl;
        uint64_t key;
        std::memcpy(&ctrl, record, 4);
        std::memcpy(&key, record+4, 8);
        const size_t size = ctrl >> 2;
        if (size < 12 || size > remaining || (size-12)%8) return false;
        auto it = formats.find(key);
        if (!(ctrl & 2) || it == formats.end()) {
            error = "Unsupported AMDGPU buffered printf format record";
            return false;
        }
        std::string message;
        if (!render_printf_record(it->second, record + 12, size - 12, message)) {
            error = "Malformed or unsupported AMDGPU printf arguments for " + it->second;
            return false;
        }
        FILE* stream = (ctrl & 1) ? stderr : stdout;
        if (std::fwrite(message.data(), 1, message.size(), stream) != message.size()) {
            error = "Cannot write AMDGPU printf output";
            return false;
        }
        remaining -= size;
        record += size;
    }
    error.clear();
    return true;
}
} // namespace wp::hip_graph_hsa
