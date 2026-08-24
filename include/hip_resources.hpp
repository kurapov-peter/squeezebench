#pragma once

#include "gpu_resources.hpp"
#include "hip_error.hpp"

#include <hip/hip_runtime.h>

#include <string_view>

namespace squeezebench {

struct HipBackend {
    using Stream = hipStream_t;
    using Event = hipEvent_t;

    static void set_device(int device) {
        check_hip(hipSetDevice(device));
    }

    static void create_stream(Stream* value) {
        check_hip(hipStreamCreate(value));
    }
    static void destroy_stream(Stream value) noexcept {
        static_cast<void>(hipStreamDestroy(value));
    }
    static void allocate_device(void** value, std::size_t size) {
        check_hip(hipMalloc(value, size));
    }
    static void free_device(void* value) noexcept {
        static_cast<void>(hipFree(value));
    }
    static void allocate_host(void** value, std::size_t size) {
        check_hip(hipHostMalloc(value, size));
    }
    static void free_host(void* value) noexcept {
        static_cast<void>(hipHostFree(value));
    }
    static void create_event(Event* value) {
        check_hip(hipEventCreate(value));
    }
    static void destroy_event(Event value) noexcept {
        static_cast<void>(hipEventDestroy(value));
    }
    static void record_event(Event event, Stream stream) {
        check_hip(hipEventRecord(event, stream));
    }
    static void synchronize_event(Event event) {
        check_hip(hipEventSynchronize(event));
    }
    static std::chrono::nanoseconds elapsed(Event start, Event stop) {
        float milliseconds = 0;
        check_hip(hipEventElapsedTime(&milliseconds, start, stop));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double, std::milli>{milliseconds});
    }
    static std::size_t l2_cache_size(int device) {
        hipDeviceProp_t properties{};
        check_hip(hipGetDeviceProperties(&properties, device));
        return static_cast<std::size_t>(properties.l2CacheSize);
    }
    static void memset_async(void* data, int value, std::size_t size, Stream stream) {
        check_hip(hipMemsetAsync(data, value, size, stream));
    }
    static void synchronize_stream(Stream stream) {
        check_hip(hipStreamSynchronize(stream));
    }
    static void copy_device_to_host_async(void* destination,
                                          const void* source,
                                          std::size_t size,
                                          Stream stream) {
        check_hip(
            hipMemcpyAsync(destination, source, size, hipMemcpyDeviceToHost, stream));
    }
    static void copy_host_to_device_async(void* destination,
                                          const void* source,
                                          std::size_t size,
                                          Stream stream) {
        check_hip(
            hipMemcpyAsync(destination, source, size, hipMemcpyHostToDevice, stream));
    }
    static constexpr std::string_view cold_cache_description() {
        return "best-effort L2 eviction via hipMemsetAsync";
    }
};

using HipStream = BasicGpuStream<HipBackend>;
using HipDeviceBuffer = BasicGpuDeviceBuffer<HipBackend>;
using HipPinnedBuffer = BasicGpuPinnedBuffer<HipBackend>;
using HipEventTimer = BasicGpuEventTimer<HipBackend>;

} // namespace squeezebench
