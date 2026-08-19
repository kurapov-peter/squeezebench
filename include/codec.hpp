#pragma once

#include "squeezebench_config.hpp"

#include <chrono>
#include <cstddef>
#include <span>
#include <string_view>

namespace squeezebench {

inline constexpr std::size_t default_chunk_size = 64 * 1024;

using InputBuffer = std::span<const std::byte>;
using OutputBuffer = std::span<std::byte>;

enum class Device {
    cpu,
    gpu,
};

struct CodecDescriptor {
    std::string_view name;
    Device device;

    friend constexpr bool operator==(const CodecDescriptor&,
                                     const CodecDescriptor&) = default;
};

struct CodecIterationResult {
    std::size_t bytes_written;
    std::chrono::nanoseconds elapsed;
};

class Compressor {
  public:
    virtual ~Compressor() = default;
    [[nodiscard]] virtual std::size_t max_compressed_size(std::size_t input_size) = 0;
    virtual CodecIterationResult compress(InputBuffer input, OutputBuffer output) = 0;
};

class Decompressor {
  public:
    virtual ~Decompressor() = default;
    [[nodiscard]] virtual std::size_t decompressed_size(InputBuffer input) = 0;
    virtual CodecIterationResult decompress(InputBuffer input, OutputBuffer output) = 0;
};

} // namespace squeezebench
