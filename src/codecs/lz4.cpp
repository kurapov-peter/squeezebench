#include "codecs/lz4.hpp"

#include "codec_registry.hpp"
#include "executors/openmp_executor.hpp"

#include <lz4frame.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace squeezebench {
namespace {

void check_lz4(size_t result, const char* operation) {
    if (LZ4F_isError(result)) {
        throw std::runtime_error(std::string{operation} + ": " +
                                 LZ4F_getErrorName(result));
    }
}

struct FrameDescriptor {
    std::size_t input_offset;
    std::size_t compressed_size;
    std::size_t output_offset;
    std::size_t output_size;
};

} // namespace

class Lz4Codec::Implementation {
  public:
    Implementation(std::size_t chunk_size, std::size_t worker_count)
        : chunk_size_{chunk_size}, executor_{worker_count} {
        if (chunk_size_ == 0) {
            throw std::invalid_argument("LZ4 chunk size must be positive");
        }
        compression_contexts_.resize(executor_.worker_count());
        decompression_contexts_.resize(executor_.worker_count());
        for (auto& context : compression_contexts_) {
            check_lz4(LZ4F_createCompressionContext(&context, LZ4F_VERSION),
                      "LZ4F_createCompressionContext");
        }
        for (auto& context : decompression_contexts_) {
            check_lz4(LZ4F_createDecompressionContext(&context, LZ4F_VERSION),
                      "LZ4F_createDecompressionContext");
        }
    }

    ~Implementation() {
        for (auto* context : compression_contexts_) {
            if (context != nullptr) {
                static_cast<void>(LZ4F_freeCompressionContext(context));
            }
        }
        for (auto* context : decompression_contexts_) {
            if (context != nullptr) {
                static_cast<void>(LZ4F_freeDecompressionContext(context));
            }
        }
    }

    std::size_t max_compressed_size(std::size_t input_size) {
        if (input_size == 0) {
            throw std::invalid_argument("LZ4 cannot compress an empty buffer");
        }
        prepare_compression(input_size);
        return compression_capacity_;
    }

    CodecIterationResult compress(InputBuffer input, OutputBuffer output) {
        if (input.size() != prepared_input_size_) {
            prepare_compression(input.size());
        }
        if (output.size() < compression_capacity_) {
            throw std::length_error("LZ4 output buffer is too small");
        }

        const auto start = std::chrono::steady_clock::now();
        executor_.for_each(
            frame_bounds_.size(), [&](std::size_t index, std::size_t worker) {
                const auto input_offset = index * chunk_size_;
                const auto input_size =
                    std::min(chunk_size_, input.size() - input_offset);
                LZ4F_preferences_t preferences{};
                preferences.frameInfo.blockMode = LZ4F_blockIndependent;
                preferences.frameInfo.contentSize = input_size;
                frame_sizes_[index] = compress_frame(
                    compression_contexts_[worker],
                    input.subspan(input_offset, input_size),
                    output.subspan(frame_offsets_[index], frame_bounds_[index]),
                    preferences);
            });

        for (const auto frame_size : frame_sizes_) {
            check_lz4(frame_size, "LZ4F_compressFrame");
        }

        std::size_t compacted_size = 0;
        for (std::size_t index = 0; index < frame_sizes_.size(); ++index) {
            std::memmove(output.data() + compacted_size,
                         output.data() + frame_offsets_[index],
                         frame_sizes_[index]);
            compacted_size += frame_sizes_[index];
        }
        const auto stop = std::chrono::steady_clock::now();
        return {compacted_size, stop - start};
    }

    std::size_t decompressed_size(InputBuffer input) {
        prepare_decompression(input);
        return decompressed_size_;
    }

    CodecIterationResult decompress(InputBuffer input, OutputBuffer output) {
        if (input.data() != prepared_compressed_data_ ||
            input.size() != prepared_compressed_size_) {
            prepare_decompression(input);
        }
        if (output.size() < decompressed_size_) {
            throw std::length_error("LZ4 output buffer is too small");
        }

        std::ranges::fill(frame_errors_, 0);
        const auto start = std::chrono::steady_clock::now();
        executor_.for_each(frames_.size(), [&](std::size_t index, std::size_t worker) {
            LZ4F_resetDecompressionContext(decompression_contexts_[worker]);
            frame_errors_[index] =
                decompress_frame(decompression_contexts_[worker],
                                 input.subspan(frames_[index].input_offset,
                                               frames_[index].compressed_size),
                                 output.subspan(frames_[index].output_offset,
                                                frames_[index].output_size));
        });
        const auto stop = std::chrono::steady_clock::now();

        for (const auto error : frame_errors_) {
            check_lz4(error, "LZ4F_decompress");
        }
        return {decompressed_size_, stop - start};
    }

  private:
    void prepare_compression(std::size_t input_size) {
        if (input_size == 0) {
            throw std::invalid_argument("LZ4 cannot compress an empty buffer");
        }
        prepared_input_size_ = input_size;
        const auto frame_count = (input_size + chunk_size_ - 1) / chunk_size_;
        frame_bounds_.resize(frame_count);
        frame_offsets_.resize(frame_count);
        frame_sizes_.resize(frame_count);
        compression_capacity_ = 0;
        for (std::size_t index = 0; index < frame_count; ++index) {
            const auto input_offset = index * chunk_size_;
            const auto size = std::min(chunk_size_, input_size - input_offset);
            LZ4F_preferences_t preferences{};
            preferences.frameInfo.blockMode = LZ4F_blockIndependent;
            preferences.frameInfo.contentSize = size;
            frame_offsets_[index] = compression_capacity_;
            frame_bounds_[index] =
                LZ4F_HEADER_SIZE_MAX + LZ4F_compressBound(size, &preferences);
            check_lz4(frame_bounds_[index], "LZ4F_compressBound");
            compression_capacity_ += frame_bounds_[index];
        }
        prime_compression_contexts();
    }

    void prepare_decompression(InputBuffer input) {
        if (input.empty()) {
            throw std::invalid_argument("LZ4 cannot inspect an empty buffer");
        }
        frames_.clear();
        decompressed_size_ = 0;
        std::size_t input_offset = 0;
        LZ4F_dctx* context = nullptr;
        check_lz4(LZ4F_createDecompressionContext(&context, LZ4F_VERSION),
                  "LZ4F_createDecompressionContext");
        try {
            while (input_offset < input.size()) {
                LZ4F_resetDecompressionContext(context);
                LZ4F_frameInfo_t info{};
                auto header_size = input.size() - input_offset;
                const auto hint = LZ4F_getFrameInfo(
                    context, &info, input.data() + input_offset, &header_size);
                check_lz4(hint, "LZ4F_getFrameInfo");
                if (info.contentSize == 0 ||
                    info.contentSize > std::numeric_limits<std::size_t>::max()) {
                    throw std::runtime_error(
                        "LZ4 frame does not contain a usable content size");
                }

                const auto frame_output_size =
                    static_cast<std::size_t>(info.contentSize);
                std::vector<std::byte> scratch(frame_output_size);
                std::size_t consumed = header_size;
                std::size_t produced = 0;
                auto next_hint = hint;
                while (next_hint != 0) {
                    auto source_size = input.size() - input_offset - consumed;
                    auto destination_size = scratch.size() - produced;
                    next_hint = LZ4F_decompress(context,
                                                scratch.data() + produced,
                                                &destination_size,
                                                input.data() + input_offset + consumed,
                                                &source_size,
                                                nullptr);
                    check_lz4(next_hint, "LZ4F_decompress dry run");
                    if (source_size == 0 && destination_size == 0) {
                        throw std::runtime_error("truncated LZ4 frame");
                    }
                    consumed += source_size;
                    produced += destination_size;
                }
                if (produced != frame_output_size) {
                    throw std::runtime_error(
                        "LZ4 frame content size does not match payload");
                }
                frames_.push_back(
                    {input_offset, consumed, decompressed_size_, frame_output_size});
                input_offset += consumed;
                decompressed_size_ += frame_output_size;
            }
        } catch (...) {
            static_cast<void>(LZ4F_freeDecompressionContext(context));
            throw;
        }
        static_cast<void>(LZ4F_freeDecompressionContext(context));
        prepared_compressed_data_ = input.data();
        prepared_compressed_size_ = input.size();
        frame_errors_.resize(frames_.size());
        prime_decompression_contexts(input);
    }

    static size_t
    decompress_frame(LZ4F_dctx* context, InputBuffer input, OutputBuffer output) {
        std::size_t consumed = 0;
        std::size_t produced = 0;
        size_t hint = 1;
        while (hint != 0) {
            auto source_size = input.size() - consumed;
            auto destination_size = output.size() - produced;
            hint = LZ4F_decompress(context,
                                   output.data() + produced,
                                   &destination_size,
                                   input.data() + consumed,
                                   &source_size,
                                   nullptr);
            if (LZ4F_isError(hint)) {
                return hint;
            }
            if (source_size == 0 && destination_size == 0) {
                return static_cast<size_t>(-1);
            }
            consumed += source_size;
            produced += destination_size;
        }
        return produced == output.size() && consumed == input.size()
                   ? 0
                   : static_cast<size_t>(-1);
    }

    static size_t compress_frame(LZ4F_cctx* context,
                                 InputBuffer input,
                                 OutputBuffer output,
                                 const LZ4F_preferences_t& preferences) {
        std::size_t produced =
            LZ4F_compressBegin(context, output.data(), output.size(), &preferences);
        if (LZ4F_isError(produced)) {
            return produced;
        }
        auto result = LZ4F_compressUpdate(context,
                                          output.data() + produced,
                                          output.size() - produced,
                                          input.data(),
                                          input.size(),
                                          nullptr);
        if (LZ4F_isError(result)) {
            return result;
        }
        produced += result;
        result = LZ4F_compressEnd(
            context, output.data() + produced, output.size() - produced, nullptr);
        if (LZ4F_isError(result)) {
            return result;
        }
        return produced + result;
    }

    void prime_compression_contexts() {
        LZ4F_preferences_t preferences{};
        preferences.frameInfo.blockMode = LZ4F_blockIndependent;
        preferences.frameInfo.contentSize = chunk_size_;
        std::vector<std::byte> input(chunk_size_);
        std::vector<std::byte> output(LZ4F_HEADER_SIZE_MAX +
                                      LZ4F_compressBound(chunk_size_, &preferences));
        for (auto* context : compression_contexts_) {
            check_lz4(compress_frame(context, input, output, preferences),
                      "LZ4F compression context warm-up");
        }
    }

    void prime_decompression_contexts(InputBuffer input) {
        const auto& frame = frames_.front();
        std::vector<std::byte> output(frame.output_size);
        for (auto* context : decompression_contexts_) {
            LZ4F_resetDecompressionContext(context);
            check_lz4(decompress_frame(
                          context,
                          input.subspan(frame.input_offset, frame.compressed_size),
                          output),
                      "LZ4F decompression context warm-up");
        }
    }

    std::size_t chunk_size_;
    OpenMpExecutor executor_;
    std::size_t prepared_input_size_ = 0;
    std::size_t compression_capacity_ = 0;
    std::vector<std::size_t> frame_bounds_;
    std::vector<std::size_t> frame_offsets_;
    std::vector<std::size_t> frame_sizes_;
    const std::byte* prepared_compressed_data_ = nullptr;
    std::size_t prepared_compressed_size_ = 0;
    std::size_t decompressed_size_ = 0;
    std::vector<FrameDescriptor> frames_;
    std::vector<size_t> frame_errors_;
    std::vector<LZ4F_cctx*> compression_contexts_;
    std::vector<LZ4F_dctx*> decompression_contexts_;
};

Lz4Codec::Lz4Codec(std::size_t chunk_size, std::size_t worker_count)
    : implementation_{std::make_unique<Implementation>(chunk_size, worker_count)} {}

Lz4Codec::~Lz4Codec() = default;
Lz4Codec::Lz4Codec(Lz4Codec&&) noexcept = default;
Lz4Codec& Lz4Codec::operator=(Lz4Codec&&) noexcept = default;

std::size_t Lz4Codec::max_compressed_size(std::size_t input_size) {
    return implementation_->max_compressed_size(input_size);
}

CodecIterationResult Lz4Codec::compress(InputBuffer input, OutputBuffer output) {
    return implementation_->compress(input, output);
}

std::size_t Lz4Codec::decompressed_size(InputBuffer input) {
    return implementation_->decompressed_size(input);
}

CodecIterationResult Lz4Codec::decompress(InputBuffer input, OutputBuffer output) {
    return implementation_->decompress(input, output);
}

namespace {

const CpuCodecConfiguration&
cpu_configuration(const CodecConfiguration& configuration) {
    const auto* cpu = std::get_if<CpuCodecConfiguration>(&configuration);
    if (cpu == nullptr) {
        throw std::invalid_argument("CPU LZ4 requires CPU configuration");
    }
    return *cpu;
}

} // namespace
} // namespace squeezebench

SQUEEZEBENCH_REGISTER_CODEC(
    squeezebench::Lz4Codec,
    [](const squeezebench::CodecConfiguration& configuration)
        -> std::unique_ptr<squeezebench::Compressor> {
        const auto& cpu = squeezebench::cpu_configuration(configuration);
        return std::make_unique<squeezebench::Lz4Codec>(cpu.chunk_size,
                                                        cpu.worker_count);
    },
    [](const squeezebench::CodecConfiguration& configuration)
        -> std::unique_ptr<squeezebench::Decompressor> {
        const auto& cpu = squeezebench::cpu_configuration(configuration);
        return std::make_unique<squeezebench::Lz4Codec>(cpu.chunk_size,
                                                        cpu.worker_count);
    })
