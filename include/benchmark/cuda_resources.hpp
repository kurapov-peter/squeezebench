#pragma once

#include "benchmark/runner.hpp"
#include "benchmark/cache_provisioner.hpp"
#include "cuda_error.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>

namespace squeezebench {

class CudaStream {
  public:
    CudaStream() {
        check_cuda(cudaStreamCreate(&value_));
    }
    ~CudaStream() {
        static_cast<void>(cudaStreamDestroy(value_));
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    operator cudaStream_t() const {
        return value_;
    }
    void* native_handle() const {
        return value_;
    }

  private:
    cudaStream_t value_{};
};

class CudaDeviceBuffer {
  public:
    explicit CudaDeviceBuffer(std::size_t size) : size_{size} {
        check_cuda(cudaMalloc(&data_, size));
    }
    ~CudaDeviceBuffer() {
        static_cast<void>(cudaFree(data_));
    }
    CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;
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

class CudaPinnedBuffer {
  public:
    explicit CudaPinnedBuffer(std::size_t size) : size_{size} {
        check_cuda(cudaHostAlloc(&data_, size, cudaHostAllocDefault));
    }
    ~CudaPinnedBuffer() {
        static_cast<void>(cudaFreeHost(data_));
    }
    CudaPinnedBuffer(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer& operator=(const CudaPinnedBuffer&) = delete;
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

class CudaEvents {
  public:
    CudaEvents() {
        check_cuda(cudaEventCreate(&start_));
        check_cuda(cudaEventCreate(&stop_));
    }
    ~CudaEvents() {
        static_cast<void>(cudaEventDestroy(stop_));
        static_cast<void>(cudaEventDestroy(start_));
    }
    void start(cudaStream_t stream) {
        check_cuda(cudaEventRecord(start_, stream));
    }
    std::chrono::nanoseconds stop(cudaStream_t stream) {
        check_cuda(cudaEventRecord(stop_, stream));
        check_cuda(cudaEventSynchronize(stop_));
        float milliseconds = 0;
        check_cuda(cudaEventElapsedTime(&milliseconds, start_, stop_));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double, std::milli>{milliseconds});
    }

  private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

class CudaCacheProvisioner final : public CacheProvisioner {
  public:
    CudaCacheProvisioner(CacheState state, int device, cudaStream_t stream)
        : stream_{stream}, cold_{state == CacheState::cold} {
        if (cold_) {
            cudaDeviceProp properties{};
            check_cuda(cudaGetDeviceProperties(&properties, device));
            const auto bytes =
                std::max(std::size_t{8} * 1024 * 1024,
                         static_cast<std::size_t>(properties.l2CacheSize) * 2);
            buffer_ = std::make_unique<CudaDeviceBuffer>(bytes);
        }
    }
    void provision() override {
        if (buffer_) {
            check_cuda(
                cudaMemsetAsync(buffer_->data(), ++pattern_, buffer_->size(), stream_));
            check_cuda(cudaStreamSynchronize(stream_));
        }
    }
    std::size_t eviction_bytes() const override {
        return buffer_ ? buffer_->size() : 0;
    }
    std::string_view description() const override {
        return cold_ ? "best-effort L2 eviction via cudaMemsetAsync"
                     : "warm-up operations; no explicit eviction";
    }

  private:
    cudaStream_t stream_;
    bool cold_;
    std::unique_ptr<CudaDeviceBuffer> buffer_;
    int pattern_ = 0;
};

inline MeasurementSample copy_device_to_host(std::size_t iteration,
                                             cudaStream_t stream,
                                             const CudaDeviceBuffer& source,
                                             std::size_t bytes,
                                             CudaPinnedBuffer& destination,
                                             CudaEvents& events) {
    const auto wall_start = std::chrono::steady_clock::now();
    events.start(stream);
    check_cuda(cudaMemcpyAsync(
        destination.data(), source.data(), bytes, cudaMemcpyDeviceToHost, stream));
    const auto device_time = events.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

inline MeasurementSample copy_host_to_device(std::size_t iteration,
                                             cudaStream_t stream,
                                             const CudaPinnedBuffer& source,
                                             std::size_t bytes,
                                             CudaDeviceBuffer& destination,
                                             CudaEvents& events) {
    const auto wall_start = std::chrono::steady_clock::now();
    events.start(stream);
    check_cuda(cudaMemcpyAsync(
        destination.data(), source.data(), bytes, cudaMemcpyHostToDevice, stream));
    const auto device_time = events.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

} // namespace squeezebench
