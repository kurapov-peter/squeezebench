#include "codecs/hipcomp_lz4.hpp"

#include "codec_registry.hpp"
#include "hip_error.hpp"

#include <chrono>
#include <hip/hip_runtime.h>
#include <hipcomp.hpp>
#include <hipcomp/lz4.hpp>
#include <memory>
#include <stdexcept>

namespace squeezebench {
namespace {

const GpuCodecConfiguration&
gpu_configuration(const CodecConfiguration& configuration) {
    const auto* gpu = std::get_if<GpuCodecConfiguration>(&configuration);
    if (gpu == nullptr) {
        throw std::invalid_argument("hipCOMP LZ4 requires GPU configuration");
    }
    return *gpu;
}

std::unique_ptr<HipcompLz4Codec> make_codec(const CodecConfiguration& configuration) {
    const auto& gpu = gpu_configuration(configuration);
    return std::make_unique<HipcompLz4Codec>(
        gpu.chunk_size, gpu.stream.handle, gpu.device_id);
}

class TimedHipEvents {
  public:
    explicit TimedHipEvents(hipStream_t stream) : stream_{stream} {
        check_hip(hipEventCreate(&start_));
        try {
            check_hip(hipEventCreate(&stop_));
        } catch (...) {
            static_cast<void>(hipEventDestroy(start_));
            throw;
        }
    }

    ~TimedHipEvents() {
        static_cast<void>(hipEventDestroy(stop_));
        static_cast<void>(hipEventDestroy(start_));
    }

    void start() {
        check_hip(hipEventRecord(start_, stream_));
    }

    std::chrono::nanoseconds stop() {
        check_hip(hipEventRecord(stop_, stream_));
        check_hip(hipEventSynchronize(stop_));

        float milliseconds = 0.0F;
        check_hip(hipEventElapsedTime(&milliseconds, start_, stop_));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double, std::milli>{milliseconds});
    }

  private:
    hipStream_t stream_;
    hipEvent_t start_{};
    hipEvent_t stop_{};
};

} // namespace

class HipcompLz4Codec::Implementation {
  public:
    Implementation(std::size_t chunk_size, hipStream_t stream, int device_id)
        : stream_{stream}, manager_{chunk_size, HIPCOMP_TYPE_UCHAR, stream, device_id} {
        const auto scratch_size = manager_.get_required_scratch_buffer_size();
        if (scratch_size != 0) {
            check_hip(hipMalloc(&scratch_, scratch_size));
            manager_.set_scratch_buffer(static_cast<std::uint8_t*>(scratch_));
        }
    }

    ~Implementation() {
        if (scratch_ != nullptr) {
            static_cast<void>(hipFree(scratch_));
        }
    }

    hipStream_t stream_;
    hipcomp::LZ4Manager manager_;
    void* scratch_ = nullptr;
};

HipcompLz4Codec::HipcompLz4Codec(std::size_t chunk_size, void* stream, int device_id)
    : implementation_{std::make_unique<Implementation>(
          chunk_size, static_cast<hipStream_t>(stream), device_id)} {}

HipcompLz4Codec::~HipcompLz4Codec() = default;

std::size_t HipcompLz4Codec::max_compressed_size(std::size_t input_size) {
    return implementation_->manager_.configure_compression(input_size)
        .max_compressed_buffer_size;
}

CodecIterationResult HipcompLz4Codec::compress(InputBuffer input, OutputBuffer output) {
    if (input.empty()) {
        throw std::invalid_argument("hipCOMP LZ4 cannot compress an empty buffer");
    }

    const auto config = implementation_->manager_.configure_compression(input.size());
    if (output.size() < config.max_compressed_buffer_size) {
        throw std::length_error("hipCOMP LZ4 output buffer is too small");
    }

    auto* compressed = reinterpret_cast<std::uint8_t*>(output.data());
    const auto* uncompressed = reinterpret_cast<const std::uint8_t*>(input.data());

    TimedHipEvents timer{implementation_->stream_};
    timer.start();
    implementation_->manager_.compress(uncompressed, compressed, config);
    const auto elapsed = timer.stop();
    // hipCOMP 2.3.0 copies an uninitialized shared-memory value into the
    // high-level compression status. HIP launch/synchronization errors are
    // still checked, and scenario preparation performs a full round trip.
    // See docs/hipcomp-lz4-status-issue.md.

    return {implementation_->manager_.get_compressed_output_size(compressed), elapsed};
}

std::size_t HipcompLz4Codec::decompressed_size(InputBuffer input) {
    if (input.empty()) {
        throw std::invalid_argument("hipCOMP LZ4 cannot inspect an empty buffer");
    }
    const auto* compressed = reinterpret_cast<const std::uint8_t*>(input.data());
    return implementation_->manager_.configure_decompression(compressed)
        .decomp_data_size;
}

CodecIterationResult HipcompLz4Codec::decompress(InputBuffer input,
                                                 OutputBuffer output) {
    if (input.empty()) {
        throw std::invalid_argument("hipCOMP LZ4 cannot decompress an empty buffer");
    }

    const auto* compressed = reinterpret_cast<const std::uint8_t*>(input.data());
    const auto config = implementation_->manager_.configure_decompression(compressed);
    if (output.size() < config.decomp_data_size) {
        throw std::length_error("hipCOMP LZ4 output buffer is too small");
    }

    auto* uncompressed = reinterpret_cast<std::uint8_t*>(output.data());
    TimedHipEvents timer{implementation_->stream_};
    timer.start();
    implementation_->manager_.decompress(uncompressed, compressed, config);
    const auto elapsed = timer.stop();
    hipcomp::throwExceptionIfError(*config.get_status(), "hipCOMP LZ4 decompression");

    return {config.decomp_data_size, elapsed};
}

} // namespace squeezebench

SQUEEZEBENCH_REGISTER_CODEC(
    squeezebench::HipcompLz4Codec,
    [](const squeezebench::CodecConfiguration& configuration)
        -> std::unique_ptr<squeezebench::Compressor> {
        return squeezebench::make_codec(configuration);
    },
    [](const squeezebench::CodecConfiguration& configuration)
        -> std::unique_ptr<squeezebench::Decompressor> {
        return squeezebench::make_codec(configuration);
    })
