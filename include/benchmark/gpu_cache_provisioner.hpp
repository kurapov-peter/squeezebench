#pragma once

#include "benchmark/cache_provisioner.hpp"
#include "gpu_resources.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string_view>

namespace squeezebench {

template <class Backend> class GpuCacheProvisioner final : public CacheProvisioner {
  public:
    using Stream = typename Backend::Stream;
    using Buffer = BasicGpuDeviceBuffer<Backend>;

    GpuCacheProvisioner(CacheState state, int device, Stream stream)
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

} // namespace squeezebench
