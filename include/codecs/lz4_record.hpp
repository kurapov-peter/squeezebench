#pragma once

#include "codec.hpp"
#include "compressed_record.hpp"
#include "executors/openmp_executor.hpp"

#include <cstddef>
#include <span>
#include <vector>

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

    // Validates and caches the record layout, and prepares all per-chunk
    // storage outside the measured decompression call.
    [[nodiscard]] std::size_t decompressed_size(CompressedRecordView record);

    CodecIterationResult decompress(CompressedRecordView record, OutputBuffer output);

    [[nodiscard]] std::size_t worker_count() const noexcept;

  private:
    [[nodiscard]] bool is_prepared_for(CompressedRecordView record) const;

    OpenMpExecutor executor_;
    const std::byte* prepared_payload_ = nullptr;
    std::size_t prepared_payload_size_ = 0;
    const CompressedChunk* prepared_chunks_ = nullptr;
    std::size_t prepared_chunk_count_ = 0;
    std::size_t prepared_output_size_ = 0;
    std::vector<int> chunk_results_;
};

} // namespace squeezebench
