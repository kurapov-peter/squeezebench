#pragma once

#include "codec.hpp"

#include <hip/hip_runtime.h>
#include <hipcomp/lz4.hpp>

#include <cstddef>
#include <cstdint>

namespace squeezebench {

// Input and output spans passed to this codec must refer to device-accessible
// memory on the codec's HIP device.
class HipcompLz4Codec final : public Compressor, public Decompressor {
  public:
    explicit HipcompLz4Codec(
        std::size_t chunk_size = ::squeezebench::default_chunk_size,
        hipStream_t stream = nullptr,
        int device_id = 0);
    ~HipcompLz4Codec();

    HipcompLz4Codec(const HipcompLz4Codec&) = delete;
    HipcompLz4Codec& operator=(const HipcompLz4Codec&) = delete;
    HipcompLz4Codec(HipcompLz4Codec&&) = delete;
    HipcompLz4Codec& operator=(HipcompLz4Codec&&) = delete;

    static CodecDescriptor descriptor() {
        return {"lz4", Device::gpu};
    }

    std::size_t max_compressed_size(std::size_t input_size) override;
    CodecIterationResult compress(InputBuffer input, OutputBuffer output) override;
    std::size_t decompressed_size(InputBuffer input) override;
    CodecIterationResult decompress(InputBuffer input, OutputBuffer output) override;

  private:
    hipStream_t stream_;
    hipcomp::LZ4Manager manager_;
    void* scratch_ = nullptr;
};

} // namespace squeezebench
