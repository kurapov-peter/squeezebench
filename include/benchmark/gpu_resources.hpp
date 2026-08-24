#pragma once

#include "benchmark/cache_provisioner.hpp"
#include "benchmark/runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string_view>

namespace squeezebench {

template <class Backend> class BasicGpuStream {
  public:
    using Native = typename Backend::Stream;

    BasicGpuStream() {
        Backend::create_stream(&value_);
    }
    ~BasicGpuStream() {
        Backend::destroy_stream(value_);
    }
    BasicGpuStream(const BasicGpuStream&) = delete;
    BasicGpuStream& operator=(const BasicGpuStream&) = delete;
    operator Native() const {
        return value_;
    }
    void* native_handle() const {
        return value_;
    }

  private:
    Native value_{};
};

template <class Backend> class BasicGpuDeviceBuffer {
  public:
    explicit BasicGpuDeviceBuffer(std::size_t size) : size_{size} {
        Backend::allocate_device(&data_, size);
    }
    ~BasicGpuDeviceBuffer() {
        Backend::free_device(data_);
    }
    BasicGpuDeviceBuffer(const BasicGpuDeviceBuffer&) = delete;
    BasicGpuDeviceBuffer& operator=(const BasicGpuDeviceBuffer&) = delete;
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

template <class Backend> class BasicGpuPinnedBuffer {
  public:
    explicit BasicGpuPinnedBuffer(std::size_t size) : size_{size} {
        Backend::allocate_host(&data_, size);
    }
    ~BasicGpuPinnedBuffer() {
        Backend::free_host(data_);
    }
    BasicGpuPinnedBuffer(const BasicGpuPinnedBuffer&) = delete;
    BasicGpuPinnedBuffer& operator=(const BasicGpuPinnedBuffer&) = delete;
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

template <class Backend> class BasicGpuEventTimer {
  private:
    class EventHandle {
      public:
        using Event = typename Backend::Event;

        EventHandle() {
            Backend::create_event(&value_);
        }
        ~EventHandle() {
            Backend::destroy_event(value_);
        }
        EventHandle(const EventHandle&) = delete;
        EventHandle& operator=(const EventHandle&) = delete;
        operator Event() const {
            return value_;
        }

      private:
        Event value_{};
    };

  public:
    using Stream = typename Backend::Stream;

    BasicGpuEventTimer() = default;
    ~BasicGpuEventTimer() = default;
    BasicGpuEventTimer(const BasicGpuEventTimer&) = delete;
    BasicGpuEventTimer& operator=(const BasicGpuEventTimer&) = delete;
    void start(Stream stream) {
        Backend::record_event(start_, stream);
    }
    std::chrono::nanoseconds stop(Stream stream) {
        Backend::record_event(stop_, stream);
        Backend::synchronize_event(stop_);
        return Backend::elapsed(start_, stop_);
    }

  private:
    EventHandle start_;
    EventHandle stop_;
};

template <class Backend>
class BasicGpuCacheProvisioner final : public CacheProvisioner {
  public:
    using Stream = typename Backend::Stream;
    using Buffer = BasicGpuDeviceBuffer<Backend>;

    BasicGpuCacheProvisioner(CacheState state, int device, Stream stream)
        : stream_{stream}, cold_{state == CacheState::cold} {
        if (cold_) {
            const auto bytes = std::max(std::size_t{8} * 1024 * 1024,
                                        Backend::l2_cache_size(device) * 2);
            buffer_ = std::make_unique<Buffer>(bytes);
        }
    }
    void provision() override {
        if (buffer_) {
            Backend::memset_async(
                buffer_->data(), ++pattern_, buffer_->size(), stream_);
            Backend::synchronize_stream(stream_);
        }
    }
    std::size_t eviction_bytes() const override {
        return buffer_ ? buffer_->size() : 0;
    }
    std::string_view description() const override {
        return cold_ ? Backend::cold_cache_description()
                     : "warm-up operations; no explicit eviction";
    }

  private:
    Stream stream_;
    bool cold_;
    std::unique_ptr<Buffer> buffer_;
    int pattern_ = 0;
};

template <class Backend>
MeasurementSample copy_device_to_host(std::size_t iteration,
                                      typename Backend::Stream stream,
                                      const BasicGpuDeviceBuffer<Backend>& source,
                                      std::size_t bytes,
                                      BasicGpuPinnedBuffer<Backend>& destination,
                                      BasicGpuEventTimer<Backend>& timer) {
    const auto wall_start = std::chrono::steady_clock::now();
    timer.start(stream);
    Backend::copy_device_to_host_async(
        destination.data(), source.data(), bytes, stream);
    const auto device_time = timer.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

template <class Backend>
MeasurementSample copy_host_to_device(std::size_t iteration,
                                      typename Backend::Stream stream,
                                      const BasicGpuPinnedBuffer<Backend>& source,
                                      std::size_t bytes,
                                      BasicGpuDeviceBuffer<Backend>& destination,
                                      BasicGpuEventTimer<Backend>& timer) {
    const auto wall_start = std::chrono::steady_clock::now();
    timer.start(stream);
    Backend::copy_host_to_device_async(
        destination.data(), source.data(), bytes, stream);
    const auto device_time = timer.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

} // namespace squeezebench
