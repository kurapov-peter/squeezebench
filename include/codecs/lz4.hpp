#pragma once

#include "codec.hpp"

#include <cstddef>
#include <memory>

namespace squeezebench {

class Lz4Codec final : public Compressor, public Decompressor {
  public:
    explicit Lz4Codec(std::size_t chunk_size = default_chunk_size,
                      std::size_t worker_count = 0);
    ~Lz4Codec() override;

    Lz4Codec(const Lz4Codec&) = delete;
    Lz4Codec& operator=(const Lz4Codec&) = delete;
    Lz4Codec(Lz4Codec&&) noexcept;
    Lz4Codec& operator=(Lz4Codec&&) noexcept;

    static CodecDescriptor descriptor() {
        return {"lz4", Device::cpu};
    }
    std::size_t max_compressed_size(std::size_t input_size) override;

    CodecIterationResult compress(InputBuffer input, OutputBuffer output) override;
    std::size_t decompressed_size(InputBuffer input) override;
    CodecIterationResult decompress(InputBuffer input, OutputBuffer output) override;

  private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

} // namespace squeezebench
