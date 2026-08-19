#include "compressed_record.hpp"

#include <stdexcept>
#include <utility>

namespace squeezebench {

CompressedRecord::CompressedRecord(std::vector<std::byte> payload,
                                   std::vector<CompressedChunk> chunks,
                                   std::size_t uncompressed_size)
    : payload_{std::move(payload)}, chunks_{std::move(chunks)},
      uncompressed_size_{uncompressed_size} {
    if (chunks_.empty() || uncompressed_size_ == 0) {
        throw std::invalid_argument("compressed record must not be empty");
    }

    std::size_t expected_output_offset = 0;
    for (const auto& chunk : chunks_) {
        if (chunk.compressed_size == 0 || chunk.output_size == 0 ||
            chunk.payload_offset > payload_.size() ||
            chunk.compressed_size > payload_.size() - chunk.payload_offset ||
            chunk.output_offset != expected_output_offset) {
            throw std::invalid_argument("invalid compressed record layout");
        }
        expected_output_offset += chunk.output_size;
    }
    if (expected_output_offset != uncompressed_size_) {
        throw std::invalid_argument("compressed record chunks do not cover the output");
    }
}

CompressedRecordView CompressedRecord::view() const noexcept {
    return {payload_, chunks_, uncompressed_size_};
}

const std::vector<std::byte>& CompressedRecord::payload() const noexcept {
    return payload_;
}

const std::vector<CompressedChunk>& CompressedRecord::chunks() const noexcept {
    return chunks_;
}

std::size_t CompressedRecord::uncompressed_size() const noexcept {
    return uncompressed_size_;
}

std::size_t CompressedRecord::metadata_size() const noexcept {
    return sizeof(uncompressed_size_) + chunks_.size() * sizeof(CompressedChunk);
}

} // namespace squeezebench
