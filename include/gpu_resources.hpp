#pragma once

#include <chrono>
#include <cstddef>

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

} // namespace squeezebench
