#pragma once

#include "benchmark/runner.hpp"
#include "benchmark/cache_provisioner.hpp"
#include "hip_error.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>

namespace squeezebench {

class HipStream {
  public:
    HipStream() {
        check_hip(hipStreamCreate(&value_));
    }
    ~HipStream() {
        static_cast<void>(hipStreamDestroy(value_));
    }
    HipStream(const HipStream&) = delete;
    HipStream& operator=(const HipStream&) = delete;
    operator hipStream_t() const {
        return value_;
    }
    void* native_handle() const {
        return value_;
    }

  private:
    hipStream_t value_{};
};

class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t size) : size_{size} {
        check_hip(hipMalloc(&data_, size));
    }
    ~DeviceBuffer() {
        static_cast<void>(hipFree(data_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    std::byte* data() {
        return static_cast<std::byte*>(data_);
    }
    const std::byte* data() const {
        return static_cast<const std::byte*>(data_);
    }
    std::size_t size() const {
        return size_;
    }

  private:
    void* data_{};
    std::size_t size_;
};

class PinnedBuffer {
  public:
    explicit PinnedBuffer(std::size_t size) : size_{size} {
        check_hip(hipHostMalloc(&data_, size));
    }
    ~PinnedBuffer() {
        static_cast<void>(hipHostFree(data_));
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    std::byte* data() {
        return static_cast<std::byte*>(data_);
    }
    const std::byte* data() const {
        return static_cast<const std::byte*>(data_);
    }
    std::size_t size() const {
        return size_;
    }

  private:
    void* data_{};
    std::size_t size_;
};

class HipEvents {
  public:
    HipEvents() {
        check_hip(hipEventCreate(&start_));
        check_hip(hipEventCreate(&stop_));
    }
    ~HipEvents() {
        static_cast<void>(hipEventDestroy(stop_));
        static_cast<void>(hipEventDestroy(start_));
    }
    HipEvents(const HipEvents&) = delete;
    HipEvents& operator=(const HipEvents&) = delete;
    void start(hipStream_t stream) {
        check_hip(hipEventRecord(start_, stream));
    }
    std::chrono::nanoseconds stop(hipStream_t stream) {
        check_hip(hipEventRecord(stop_, stream));
        check_hip(hipEventSynchronize(stop_));
        float milliseconds = 0;
        check_hip(hipEventElapsedTime(&milliseconds, start_, stop_));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double, std::milli>{milliseconds});
    }

  private:
    hipEvent_t start_{};
    hipEvent_t stop_{};
};

class HipCacheProvisioner final : public CacheProvisioner {
  public:
    HipCacheProvisioner(CacheState state, int device, hipStream_t stream)
        : stream_{stream}, cold_{state == CacheState::cold} {
        if (cold_) {
            hipDeviceProp_t properties{};
            check_hip(hipGetDeviceProperties(&properties, device));
            const auto bytes =
                std::max(std::size_t{8} * 1024 * 1024,
                         static_cast<std::size_t>(properties.l2CacheSize) * 2);
            buffer_ = std::make_unique<DeviceBuffer>(bytes);
        }
    }
    void provision() override {
        if (buffer_) {
            check_hip(
                hipMemsetAsync(buffer_->data(), ++pattern_, buffer_->size(), stream_));
            check_hip(hipStreamSynchronize(stream_));
        }
    }
    std::size_t eviction_bytes() const override {
        return buffer_ ? buffer_->size() : 0;
    }
    std::string_view description() const override {
        return cold_ ? "best-effort L2 eviction via hipMemsetAsync"
                     : "warm-up operations; no explicit eviction";
    }

  private:
    hipStream_t stream_;
    bool cold_;
    std::unique_ptr<DeviceBuffer> buffer_;
    int pattern_ = 0;
};

inline MeasurementSample copy_device_to_host(std::size_t iteration,
                                             hipStream_t stream,
                                             const DeviceBuffer& source,
                                             std::size_t bytes,
                                             PinnedBuffer& destination,
                                             HipEvents& events) {
    const auto wall_start = std::chrono::steady_clock::now();
    events.start(stream);
    check_hip(hipMemcpyAsync(
        destination.data(), source.data(), bytes, hipMemcpyDeviceToHost, stream));
    const auto device_time = events.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

inline MeasurementSample copy_host_to_device(std::size_t iteration,
                                             hipStream_t stream,
                                             const PinnedBuffer& source,
                                             std::size_t bytes,
                                             DeviceBuffer& destination,
                                             HipEvents& events) {
    const auto wall_start = std::chrono::steady_clock::now();
    events.start(stream);
    check_hip(hipMemcpyAsync(
        destination.data(), source.data(), bytes, hipMemcpyHostToDevice, stream));
    const auto device_time = events.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

} // namespace squeezebench
