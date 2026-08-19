#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace squeezebench {

struct CompressedChunk {
    std::size_t payload_offset;
    std::size_t compressed_size;
    std::size_t output_offset;
    std::size_t output_size;

    friend constexpr bool operator==(const CompressedChunk&,
                                     const CompressedChunk&) = default;
};

struct CompressedRecordView {
    std::span<const std::byte> payload;
    std::span<const CompressedChunk> chunks;
    std::size_t uncompressed_size;
};

class CompressedRecord {
  public:
    CompressedRecord(std::vector<std::byte> payload,
                     std::vector<CompressedChunk> chunks,
                     std::size_t uncompressed_size);

    [[nodiscard]] CompressedRecordView view() const noexcept;
    [[nodiscard]] const std::vector<std::byte>& payload() const noexcept;
    [[nodiscard]] const std::vector<CompressedChunk>& chunks() const noexcept;
    [[nodiscard]] std::size_t uncompressed_size() const noexcept;
    [[nodiscard]] std::size_t metadata_size() const noexcept;

  private:
    std::vector<std::byte> payload_;
    std::vector<CompressedChunk> chunks_;
    std::size_t uncompressed_size_;
};

} // namespace squeezebench
