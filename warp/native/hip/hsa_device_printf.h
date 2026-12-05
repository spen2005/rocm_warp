// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hsa_executor.h"
#include <mutex>
#include <thread>

namespace wp::hip_graph_hsa {

extern "C" __device__ long long __ockl_hsa_signal_load(unsigned long long, int);
extern "C" __device__ void __ockl_hsa_signal_store(unsigned long long, long long, int);

// Call once, from a single controller lane after acquiring the child kernel's
// completion signal. Each concurrently executing plan needs a private buffer.
inline __device__ bool flush_device_printf(const void* buffer, hsa_signal_t mailbox)
{
    if (!*static_cast<const volatile uint32_t*>(buffer))
        return true;
    if (__ockl_hsa_signal_load(mailbox.handle, __ATOMIC_ACQUIRE) < 0)
        return false;
    __ockl_hsa_signal_store(mailbox.handle, 1, __ATOMIC_RELEASE);
    long long state;
    while ((state = __ockl_hsa_signal_load(mailbox.handle, __ATOMIC_ACQUIRE)) == 1)
        __builtin_amdgcn_s_sleep(1);
    return state == 0;
}

// The executor must outlive this service, including its ROCr API and host-
// accessible buffer. Destroy it only after the last GPU use has retired.
class DevicePrintfService {
public:
    DevicePrintfService() = default;
    DevicePrintfService(const DevicePrintfService&) = delete;
    DevicePrintfService& operator=(const DevicePrintfService&) = delete;

    bool start(const Rocr& api, void* buffer, size_t bytes, PrintfFormats formats, std::string& error)
    {
        if (mailbox_.handle || !buffer || bytes < 8 || formats.empty()) {
            error = "Invalid buffered printf service configuration";
            return false;
        }
        if (api.hsa_signal_create(0, 0, nullptr, &mailbox_) != HSA_STATUS_SUCCESS) {
            error = "Cannot create buffered printf notification signal";
            return false;
        }
        api_ = &api;
        try {
            worker_ = std::thread([this, buffer, bytes, formats = std::move(formats)] {
                for (;;) {
                    auto state = api_->hsa_signal_wait_scacquire(
                        mailbox_, HSA_SIGNAL_CONDITION_NE, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
                    if (state < 0)
                        return;
                    if (state != 1)
                        continue;
                    std::string message;
                    bool ok = false;
                    try {
                        ok = drain_printf(buffer, bytes, formats, message);
                    } catch (const std::exception& e) {
                        message = e.what();
                    }
                    if (!ok) {
                        std::lock_guard<std::mutex> lock(mutex_);
                        error_ = std::move(message);
                    }
                    static_cast<uint32_t*>(buffer)[0] = 0;
                    api_->hsa_signal_store_screlease(mailbox_, ok ? 0 : -1);
                    if (!ok)
                        return;
                }
            });
        } catch (const std::system_error& e) {
            error = e.what();
            return false;
        }
        return true;
    }

    hsa_signal_t signal() const { return mailbox_; }

    std::string error() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return error_;
    }

    ~DevicePrintfService()
    {
        if (worker_.joinable()) {
            api_->hsa_signal_store_screlease(mailbox_, -2);
            worker_.join();
        }
        if (mailbox_.handle)
            api_->hsa_signal_destroy(mailbox_);
    }

private:
    const Rocr* api_ {};
    hsa_signal_t mailbox_ {};
    std::thread worker_;
    mutable std::mutex mutex_;
    std::string error_;
};
} // namespace wp::hip_graph_hsa
