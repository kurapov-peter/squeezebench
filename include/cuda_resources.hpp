#pragma once

#include "cuda_error.hpp"
#include "gpu_resources.hpp"

#include <cuda_runtime_api.h>

#include <string_view>

namespace squeezebench {

struct CudaBackend {
    using Stream = cudaStream_t;
    using Event = cudaEvent_t;

    static void set_device(int device) {
        check_cuda(cudaSetDevice(device));
    }

    static void create_stream(Stream* value) {
        check_cuda(cudaStreamCreate(value));
    }
    static void destroy_stream(Stream value) noexcept {
        static_cast<void>(cudaStreamDestroy(value));
    }
    static void allocate_device(void** value, std::size_t size) {
        check_cuda(cudaMalloc(value, size));
    }
    static void free_device(void* value) noexcept {
        static_cast<void>(cudaFree(value));
    }
    static void allocate_host(void** value, std::size_t size) {
        check_cuda(cudaHostAlloc(value, size, cudaHostAllocDefault));
    }
    static void free_host(void* value) noexcept {
        static_cast<void>(cudaFreeHost(value));
    }
    static void create_event(Event* value) {
        check_cuda(cudaEventCreate(value));
    }
    static void destroy_event(Event value) noexcept {
        static_cast<void>(cudaEventDestroy(value));
    }
    static void record_event(Event event, Stream stream) {
        check_cuda(cudaEventRecord(event, stream));
    }
    static void synchronize_event(Event event) {
        check_cuda(cudaEventSynchronize(event));
    }
    static std::chrono::nanoseconds elapsed(Event start, Event stop) {
        float milliseconds = 0;
        check_cuda(cudaEventElapsedTime(&milliseconds, start, stop));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double, std::milli>{milliseconds});
    }
    static std::size_t l2_cache_size(int device) {
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device));
        return static_cast<std::size_t>(properties.l2CacheSize);
    }
    static void memset_async(void* data, int value, std::size_t size, Stream stream) {
        check_cuda(cudaMemsetAsync(data, value, size, stream));
    }
    static void synchronize_stream(Stream stream) {
        check_cuda(cudaStreamSynchronize(stream));
    }
    static void copy_device_to_host_async(void* destination,
                                          const void* source,
                                          std::size_t size,
                                          Stream stream) {
        check_cuda(
            cudaMemcpyAsync(destination, source, size, cudaMemcpyDeviceToHost, stream));
    }
    static void copy_host_to_device_async(void* destination,
                                          const void* source,
                                          std::size_t size,
                                          Stream stream) {
        check_cuda(
            cudaMemcpyAsync(destination, source, size, cudaMemcpyHostToDevice, stream));
    }
    static constexpr std::string_view cold_cache_description() {
        return "best-effort L2 eviction via cudaMemsetAsync";
    }
};

using CudaStream = BasicGpuStream<CudaBackend>;
using CudaDeviceBuffer = BasicGpuDeviceBuffer<CudaBackend>;
using CudaPinnedBuffer = BasicGpuPinnedBuffer<CudaBackend>;
using CudaEventTimer = BasicGpuEventTimer<CudaBackend>;

} // namespace squeezebench
