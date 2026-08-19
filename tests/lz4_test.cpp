#include "codec_registry.hpp"
#include "codecs/lz4.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

static_assert(SQUEEZEBENCH_HAS_LZ4 == 1);

namespace {

std::array<std::byte, 4096> make_input() {
    std::array<std::byte, 4096> input{};
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<std::byte>((index / 32) % 8);
    }
    return input;
}

TEST(Lz4Codec, ParallelRoundTripPreservesInput) {
    const auto input = make_input();
    const squeezebench::CpuCodecConfiguration configuration{1024, 4};
    auto compressor = squeezebench::CodecRegistry::instance().create_compressor(
        squeezebench::Lz4Codec::descriptor(), configuration);
    auto decompressor = squeezebench::CodecRegistry::instance().create_decompressor(
        squeezebench::Lz4Codec::descriptor(), configuration);

    std::vector<std::byte> compressed(compressor->max_compressed_size(input.size()));
    const auto compression = compressor->compress(input, compressed);
    ASSERT_GT(compression.bytes_written, 0);
    EXPECT_GE(compression.elapsed.count(), 0);
    compressed.resize(compression.bytes_written);

    EXPECT_EQ(decompressor->decompressed_size(compressed), input.size());
    std::array<std::byte, 4096> decompressed{};
    const auto decompression = decompressor->decompress(compressed, decompressed);

    EXPECT_EQ(decompression.bytes_written, input.size());
    EXPECT_GE(decompression.elapsed.count(), 0);
    EXPECT_EQ(decompressed, input);
}

TEST(Lz4Codec, RejectsSmallCompressionOutput) {
    const auto input = make_input();
    squeezebench::Lz4Codec codec{1024, 4};
    std::array<std::byte, 1> output{};

    EXPECT_THROW(codec.compress(input, output), std::length_error);
}

TEST(Lz4Codec, IsRegisteredOnlyForCpuConfiguration) {
    const auto codecs = squeezebench::CodecRegistry::instance().codecs();
    EXPECT_NE(std::ranges::find(codecs, squeezebench::Lz4Codec::descriptor()),
              codecs.end());
    EXPECT_THROW(
        static_cast<void>(squeezebench::CodecRegistry::instance().create_compressor(
            squeezebench::Lz4Codec::descriptor(),
            squeezebench::GpuCodecConfiguration{})),
        std::invalid_argument);
}

} // namespace
