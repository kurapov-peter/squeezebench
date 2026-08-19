#include "codecs/lz4_record.hpp"

#include <gtest/gtest.h>
#include <lz4.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

std::vector<std::byte> make_input(std::size_t size) {
    std::vector<std::byte> input(size);
    std::mt19937 generator{0x4498};
    for (std::size_t index = 0; index < size; ++index) {
        input[index] = index < size / 2 ? static_cast<std::byte>((index / 64) % 251)
                                        : static_cast<std::byte>(generator());
    }
    return input;
}

std::vector<std::byte> decompress(squeezebench::CompressedRecordView record) {
    std::vector<std::byte> output(record.uncompressed_size);
    for (const auto& chunk : record.chunks) {
        const auto size = LZ4_decompress_safe(
            reinterpret_cast<const char*>(record.payload.data() + chunk.payload_offset),
            reinterpret_cast<char*>(output.data() + chunk.output_offset),
            static_cast<int>(chunk.compressed_size),
            static_cast<int>(chunk.output_size));
        EXPECT_EQ(size, static_cast<int>(chunk.output_size));
    }
    return output;
}

TEST(Lz4RecordBuilder, BuildsAlignedIndependentlyDecodableChunks) {
    constexpr std::size_t chunk_size = 32 * 1024;
    const auto input = make_input(chunk_size * 2 + 17);

    const auto record = squeezebench::Lz4RecordBuilder{chunk_size}.build(input);
    const auto view = record.view();

    ASSERT_EQ(view.chunks.size(), 3);
    EXPECT_EQ(view.uncompressed_size, input.size());
    EXPECT_EQ(view.chunks[0].output_offset, 0);
    EXPECT_EQ(view.chunks[1].output_offset, chunk_size);
    EXPECT_EQ(view.chunks[2].output_offset, chunk_size * 2);
    EXPECT_EQ(view.chunks[2].output_size, 17);
    for (const auto& chunk : view.chunks) {
        EXPECT_EQ(chunk.payload_offset %
                      squeezebench::Lz4RecordBuilder::required_alignment,
                  0);
        EXPECT_GT(chunk.compressed_size, 0);
        EXPECT_LE(chunk.payload_offset + chunk.compressed_size, view.payload.size());
    }
    EXPECT_EQ(decompress(view), input);
}

TEST(Lz4RecordBuilder, IsDeterministic) {
    const auto input = make_input(100'003);
    const squeezebench::Lz4RecordBuilder builder;

    const auto first = builder.build(input);
    const auto second = builder.build(input);

    EXPECT_EQ(first.payload(), second.payload());
    EXPECT_EQ(first.chunks(), second.chunks());
    EXPECT_EQ(first.uncompressed_size(), second.uncompressed_size());
}

TEST(Lz4RecordBuilder, UsesSharedDefaultChunkSize) {
    const auto input = make_input(squeezebench::default_chunk_size + 1);

    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);

    ASSERT_EQ(record.chunks().size(), 2);
    EXPECT_EQ(record.chunks()[0].output_size, squeezebench::default_chunk_size);
    EXPECT_EQ(record.chunks()[1].output_size, 1);
}

TEST(CpuLz4RecordDecompressor, ParallelRoundTripPreservesInput) {
    const auto input = make_input(squeezebench::default_chunk_size * 3 + 17);
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::CpuLz4RecordDecompressor decompressor{4};

    const auto output_size = decompressor.decompressed_size(record.view());
    ASSERT_EQ(output_size, input.size());
    EXPECT_EQ(decompressor.worker_count(), 4);
    std::vector<std::byte> output(output_size);

    const auto result = decompressor.decompress(record.view(), output);

    EXPECT_EQ(result.bytes_written, input.size());
    EXPECT_GE(result.elapsed.count(), 0);
    EXPECT_EQ(output, input);
}

TEST(CpuLz4RecordDecompressor, RejectsSmallOutput) {
    const auto input = make_input(70'000);
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::CpuLz4RecordDecompressor decompressor{2};
    const auto output_size = decompressor.decompressed_size(record.view());
    std::vector<std::byte> output(output_size - 1);

    EXPECT_THROW(decompressor.decompress(record.view(), output), std::length_error);
}

TEST(Lz4RecordBuilder, ReportsMetadataSize) {
    const auto input = make_input(70'000);
    const auto record = squeezebench::Lz4RecordBuilder{32 * 1024}.build(input);

    EXPECT_EQ(record.metadata_size(),
              sizeof(std::size_t) +
                  record.chunks().size() * sizeof(squeezebench::CompressedChunk));
}

TEST(Lz4RecordBuilder, RejectsInvalidInputs) {
    EXPECT_THROW(squeezebench::Lz4RecordBuilder{0}, std::invalid_argument);
    const squeezebench::Lz4RecordBuilder builder{64 * 1024};
    EXPECT_THROW(builder.build({}), std::invalid_argument);
}

TEST(CompressedRecord, RejectsInvalidLayout) {
    std::vector<std::byte> payload(16);
    std::vector<squeezebench::CompressedChunk> chunks{{.payload_offset = 12,
                                                       .compressed_size = 8,
                                                       .output_offset = 0,
                                                       .output_size = 16}};

    EXPECT_THROW(
        squeezebench::CompressedRecord(std::move(payload), std::move(chunks), 16),
        std::invalid_argument);
}

} // namespace
