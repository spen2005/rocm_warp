// SPDX-License-Identifier: Apache-2.0
// Native HIP device-event reference for asv/rocm_baseline.py.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <vector>

#define HIP_CHECK(expr)                                                          \
    do {                                                                         \
        const hipError_t status = (expr);                                        \
        if (status != hipSuccess) {                                              \
            std::fprintf(stderr, "%s failed: %s\n", #expr, hipGetErrorString(status)); \
            return 1;                                                            \
        }                                                                        \
    } while (false)

__global__ void saxpy(const float* x, const float* y, float* output, int count)
{
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = 2.0f * x[index] + y[index];
}

int main(int argc, char** argv)
{
    int device = 0;
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s DEVICE_ORDINAL\n", argv[0]);
        return 2;
    }
    const char* end = argv[1] + std::strlen(argv[1]);
    const auto parsed = std::from_chars(argv[1], end, device);
    if (parsed.ec != std::errc{} || parsed.ptr != end || device < 0)
        return 2;

    HIP_CHECK(hipSetDevice(device));
    hipDeviceProp_t properties;
    HIP_CHECK(hipGetDeviceProperties(&properties, device));
    std::printf("device=%s arch=%s\n", properties.name, properties.gcnArchName);

    constexpr int block_size = 256;
    constexpr int repeats = 32;
    const char* names[] = {"saxpy", "d2d", "zero"};
    for (int count : {1, 65536, 1048576}) {
        const size_t bytes = count * sizeof(float);
        std::vector<float> x(count), y(count), result(count);
        for (int i = 0; i < count; ++i) {
            x[i] = i % 128 + 1;
            y[i] = i % 31 + 1;
        }

        float *a, *b, *out;
        HIP_CHECK(hipMalloc(&a, bytes));
        HIP_CHECK(hipMalloc(&b, bytes));
        HIP_CHECK(hipMalloc(&out, bytes));
        HIP_CHECK(hipMemcpy(a, x.data(), bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(b, y.data(), bytes, hipMemcpyHostToDevice));
        hipEvent_t start, stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));

        for (int op = 0; op < 3; ++op) {
            std::vector<float> samples;
            for (int batch = 0; batch < 6; ++batch) {
                HIP_CHECK(hipMemset(out, 0xff, bytes));
                HIP_CHECK(hipEventRecord(start));
                for (int repeat = 0; repeat < repeats; ++repeat) {
                    if (op == 0) {
                        hipLaunchKernelGGL(saxpy, dim3((count + block_size - 1) / block_size), dim3(block_size), 0, 0,
                                           a, b, out, count);
                        HIP_CHECK(hipGetLastError());
                    } else if (op == 1) {
                        HIP_CHECK(hipMemcpyAsync(out, a, bytes, hipMemcpyDeviceToDevice));
                    } else {
                        HIP_CHECK(hipMemsetAsync(out, 0, bytes));
                    }
                }
                HIP_CHECK(hipEventRecord(stop));
                HIP_CHECK(hipEventSynchronize(stop));
                float elapsed_ms;
                HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
                if (batch > 0)
                    samples.push_back(elapsed_ms * 1000.0f / repeats);

                HIP_CHECK(hipMemcpy(result.data(), out, bytes, hipMemcpyDeviceToHost));
                for (int i = 0; i < count; ++i) {
                    const float expected = op == 0 ? 2.0f * x[i] + y[i] : (op == 1 ? x[i] : 0.0f);
                    if (result[i] != expected) {
                        std::fprintf(stderr, "%s mismatch at element %d: got %g, expected %g\n",
                                     names[op], i, result[i], expected);
                        return 1;
                    }
                }
            }
            std::sort(samples.begin(), samples.end());
            std::printf("n=%d op=%s median_us=%.4f min_us=%.4f max_us=%.4f exact=yes\n",
                        count, names[op], samples[2], samples.front(), samples.back());
        }

        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));
        HIP_CHECK(hipFree(a));
        HIP_CHECK(hipFree(b));
        HIP_CHECK(hipFree(out));
    }
}
