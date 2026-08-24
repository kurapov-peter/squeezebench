#pragma once

#include "codec.hpp"
#include "compressed_record.hpp"
#include <cstddef>
#include <memory>
#include <span>

namespace squeezebench {

class Lz4RecordBuilder {
  public:
    static constexpr std::size_t required_alignment = 4;

    explicit Lz4RecordBuilder(std::size_t chunk_size = default_chunk_size);

    [[nodiscard]] CompressedRecord build(std::span<const std::byte> input) const;

  private:
    std::size_t chunk_size_;
};

class CpuLz4RecordDecompressor {
  public:
    explicit CpuLz4RecordDecompressor(std::size_t worker_count = 0);
    ~CpuLz4RecordDecompressor();

    CpuLz4RecordDecompressor(const CpuLz4RecordDecompressor&) = delete;
    CpuLz4RecordDecompressor& operator=(const CpuLz4RecordDecompressor&) = delete;
    CpuLz4RecordDecompressor(CpuLz4RecordDecompressor&&) noexcept;
    CpuLz4RecordDecompressor& operator=(CpuLz4RecordDecompressor&&) noexcept;

    // Validates and caches the record layout, and prepares all per-chunk
    // storage outside the measured decompression call.
    [[nodiscard]] std::size_t decompressed_size(CompressedRecordView record);

    CodecIterationResult decompress(CompressedRecordView record, OutputBuffer output);

    [[nodiscard]] std::size_t worker_count() const noexcept;

  private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

} // namespace squeezebench
