#include "codecs/lz4_record.hpp"

#include "executors/openmp_executor.hpp"

#include <lz4.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace squeezebench {
namespace {

std::size_t align_up(std::size_t value, std::size_t alignment) {
    const auto remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    const auto padding = alignment - remainder;
    if (value > std::numeric_limits<std::size_t>::max() - padding) {
        throw std::length_error("compressed record size overflow");
    }
    return value + padding;
}

int checked_int(std::size_t value, const char* name) {
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error(std::string{name} + " exceeds LZ4 limits");
    }
    return static_cast<int>(value);
}

} // namespace

Lz4RecordBuilder::Lz4RecordBuilder(std::size_t chunk_size) : chunk_size_{chunk_size} {
    if (chunk_size_ == 0 ||
        chunk_size_ > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("invalid LZ4 record chunk size");
    }
}

CompressedRecord Lz4RecordBuilder::build(std::span<const std::byte> input) const {
    if (input.empty()) {
        throw std::invalid_argument("cannot compress an empty record");
    }

    const auto chunk_count = (input.size() - 1) / chunk_size_ + 1;
    std::vector<CompressedChunk> chunks;
    chunks.reserve(chunk_count);
    std::vector<std::byte> payload;

    for (std::size_t index = 0; index < chunk_count; ++index) {
        const auto output_offset = index * chunk_size_;
        const auto output_size = std::min(chunk_size_, input.size() - output_offset);
        const auto bound = LZ4_compressBound(checked_int(output_size, "chunk"));
        if (bound <= 0) {
            throw std::length_error("LZ4 cannot represent record chunk");
        }

        const auto payload_offset = align_up(payload.size(), required_alignment);
        if (payload_offset >
            std::numeric_limits<std::size_t>::max() - static_cast<std::size_t>(bound)) {
            throw std::length_error("compressed record size overflow");
        }
        payload.resize(payload_offset + static_cast<std::size_t>(bound));
        const auto compressed_size = LZ4_compress_default(
            reinterpret_cast<const char*>(input.data() + output_offset),
            reinterpret_cast<char*>(payload.data() + payload_offset),
            checked_int(output_size, "chunk"),
            bound);
        if (compressed_size <= 0) {
            throw std::runtime_error("LZ4 record compression failed");
        }

        chunks.push_back({
            .payload_offset = payload_offset,
            .compressed_size = static_cast<std::size_t>(compressed_size),
            .output_offset = output_offset,
            .output_size = output_size,
        });
        payload.resize(payload_offset + static_cast<std::size_t>(compressed_size));
    }

    return CompressedRecord{std::move(payload), std::move(chunks), input.size()};
}

class CpuLz4RecordDecompressor::Implementation {
  public:
    explicit Implementation(std::size_t worker_count) : executor_{worker_count} {}

    std::size_t decompressed_size(CompressedRecordView record);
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

std::size_t CpuLz4RecordDecompressor::Implementation::decompressed_size(
    CompressedRecordView record) {
    if (record.payload.empty() || record.chunks.empty() ||
        record.uncompressed_size == 0) {
        throw std::invalid_argument("compressed record must not be empty");
    }

    std::size_t expected_output_offset = 0;
    for (const auto& chunk : record.chunks) {
        checked_int(chunk.compressed_size, "compressed chunk");
        checked_int(chunk.output_size, "output chunk");
        if (chunk.payload_offset % Lz4RecordBuilder::required_alignment != 0 ||
            chunk.compressed_size == 0 || chunk.output_size == 0 ||
            chunk.payload_offset > record.payload.size() ||
            chunk.compressed_size > record.payload.size() - chunk.payload_offset ||
            chunk.output_offset != expected_output_offset ||
            chunk.output_size >
                std::numeric_limits<std::size_t>::max() - expected_output_offset) {
            throw std::invalid_argument("invalid compressed record layout");
        }
        expected_output_offset += chunk.output_size;
    }
    if (expected_output_offset != record.uncompressed_size) {
        throw std::invalid_argument("compressed record chunks do not cover the output");
    }

    prepared_payload_ = record.payload.data();
    prepared_payload_size_ = record.payload.size();
    prepared_chunks_ = record.chunks.data();
    prepared_chunk_count_ = record.chunks.size();
    prepared_output_size_ = record.uncompressed_size;
    chunk_results_.resize(record.chunks.size());
    return prepared_output_size_;
}

CodecIterationResult
CpuLz4RecordDecompressor::Implementation::decompress(CompressedRecordView record,
                                                     OutputBuffer output) {
    if (!is_prepared_for(record)) {
        static_cast<void>(decompressed_size(record));
    }
    if (output.size() < prepared_output_size_) {
        throw std::length_error("LZ4 record output buffer is too small");
    }

    std::ranges::fill(chunk_results_, 0);
    const auto start = std::chrono::steady_clock::now();
    executor_.for_each(record.chunks.size(), [&](std::size_t index, std::size_t) {
        const auto& chunk = record.chunks[index];
        chunk_results_[index] = LZ4_decompress_safe(
            reinterpret_cast<const char*>(record.payload.data() + chunk.payload_offset),
            reinterpret_cast<char*>(output.data() + chunk.output_offset),
            static_cast<int>(chunk.compressed_size),
            static_cast<int>(chunk.output_size));
    });
    const auto stop = std::chrono::steady_clock::now();

    for (std::size_t index = 0; index < record.chunks.size(); ++index) {
        if (chunk_results_[index] !=
            static_cast<int>(record.chunks[index].output_size)) {
            throw std::runtime_error("LZ4 record decompression failed");
        }
    }
    return {prepared_output_size_, stop - start};
}

std::size_t CpuLz4RecordDecompressor::Implementation::worker_count() const noexcept {
    return executor_.worker_count();
}

bool CpuLz4RecordDecompressor::Implementation::is_prepared_for(
    CompressedRecordView record) const {
    return prepared_payload_ == record.payload.data() &&
           prepared_payload_size_ == record.payload.size() &&
           prepared_chunks_ == record.chunks.data() &&
           prepared_chunk_count_ == record.chunks.size() &&
           prepared_output_size_ == record.uncompressed_size;
}

CpuLz4RecordDecompressor::CpuLz4RecordDecompressor(std::size_t worker_count)
    : implementation_{std::make_unique<Implementation>(worker_count)} {}

CpuLz4RecordDecompressor::~CpuLz4RecordDecompressor() = default;
CpuLz4RecordDecompressor::CpuLz4RecordDecompressor(
    CpuLz4RecordDecompressor&&) noexcept = default;
CpuLz4RecordDecompressor&
CpuLz4RecordDecompressor::operator=(CpuLz4RecordDecompressor&&) noexcept = default;

std::size_t CpuLz4RecordDecompressor::decompressed_size(CompressedRecordView record) {
    return implementation_->decompressed_size(record);
}

CodecIterationResult CpuLz4RecordDecompressor::decompress(CompressedRecordView record,
                                                          OutputBuffer output) {
    return implementation_->decompress(record, output);
}

std::size_t CpuLz4RecordDecompressor::worker_count() const noexcept {
    return implementation_->worker_count();
}

} // namespace squeezebench
