#include "benchmark/scenarios/in_memory_backend.hpp"

#include "benchmark/cache_provisioner.hpp"
#include "benchmark/measurement.hpp"
#include "codec_registry.hpp"
#include "executors/openmp_executor.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace squeezebench {
namespace {

MeasurementSample measure_compression(std::size_t iteration,
                                      Compressor& compressor,
                                      InputBuffer input,
                                      OutputBuffer output) {
    const auto wall_start = std::chrono::steady_clock::now();
    const auto codec_result = compressor.compress(input, output);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {
        iteration,
        input.size(),
        codec_result.bytes_written,
        codec_result.elapsed,
        wall_stop - wall_start,
    };
}

MeasurementSample measure_decompression(std::size_t iteration,
                                        Decompressor& decompressor,
                                        InputBuffer input,
                                        OutputBuffer output) {
    const auto wall_start = std::chrono::steady_clock::now();
    const auto codec_result = decompressor.decompress(input, output);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {
        iteration,
        codec_result.bytes_written,
        codec_result.bytes_written,
        codec_result.elapsed,
        wall_stop - wall_start,
    };
}

const char* scenario_name(CodecOperation operation) {
    switch (operation) {
    case CodecOperation::compress:
        return "in-memory-compress";
    case CodecOperation::decompress:
        return "in-memory-decompress";
    case CodecOperation::roundtrip:
        return "in-memory-roundtrip";
    }
    return "in-memory-unknown";
}

} // namespace

ScenarioResult run_cpu(const BenchmarkRequest& request,
                       CodecOperation operation,
                       std::span<const std::byte> input) {
    const OpenMpExecutor executor{request.workers};
    const auto workers = executor.worker_count();
    const CpuCodecConfiguration configuration{request.chunk_size, workers};
    const auto warmups = request.cache_state == CacheState::cold ? 0 : request.warmups;
    const auto [timer_resolution, timer_overhead] = characterize_steady_clock();
    auto cache = make_cpu_cache_provisioner(request.cache_state, executor);
    const auto finish = [&](std::size_t output_bytes,
                            std::optional<MeasurementSeries> compression,
                            std::optional<MeasurementSeries> decompression,
                            bool verified) {
        return make_in_memory_result(scenario_name(operation),
                                     request,
                                     input.size(),
                                     output_bytes,
                                     warmups,
                                     workers,
                                     std::string{cache->description()},
                                     cache->eviction_bytes(),
                                     "std::chrono::steady_clock inside codec call",
                                     timer_resolution,
                                     timer_overhead,
                                     std::move(compression),
                                     std::move(decompression),
                                     verified);
    };
    const CodecDescriptor descriptor{request.codec, Device::cpu};

    if (operation == CodecOperation::compress) {
        auto compressor =
            CodecRegistry::instance().create_compressor(descriptor, configuration);
        std::vector<std::byte> output(compressor->max_compressed_size(input.size()));
        for (std::size_t index = 0; index < warmups; ++index) {
            static_cast<void>(compressor->compress(input, output));
        }
        std::vector<MeasurementSample> samples;
        samples.reserve(request.iterations);
        for (std::size_t index = 0; index < request.iterations; ++index) {
            cache->provision();
            samples.push_back(measure_compression(index, *compressor, input, output));
        }
        auto measurements = make_measurement_series(std::move(samples));
        const auto output_bytes = measurements.samples.back().output_bytes;
        return finish(output_bytes, std::move(measurements), std::nullopt, true);
    }

    if (operation == CodecOperation::decompress) {
        auto decompressor =
            CodecRegistry::instance().create_decompressor(descriptor, configuration);
        const auto output_size = decompressor->decompressed_size(input);
        std::vector<std::byte> output(output_size);
        for (std::size_t index = 0; index < warmups; ++index) {
            static_cast<void>(decompressor->decompress(input, output));
        }
        std::vector<MeasurementSample> samples;
        samples.reserve(request.iterations);
        for (std::size_t index = 0; index < request.iterations; ++index) {
            cache->provision();
            samples.push_back(
                measure_decompression(index, *decompressor, input, output));
        }
        auto measurements = make_measurement_series(std::move(samples));
        const auto output_bytes = measurements.samples.back().output_bytes;
        return finish(output_bytes, std::nullopt, std::move(measurements), true);
    }

    auto compressor =
        CodecRegistry::instance().create_compressor(descriptor, configuration);
    auto decompressor =
        CodecRegistry::instance().create_decompressor(descriptor, configuration);
    std::vector<std::byte> compressed(compressor->max_compressed_size(input.size()));
    const auto setup_compression = compressor->compress(input, compressed);
    std::size_t compressed_size = setup_compression.bytes_written;
    const auto decompressed_capacity =
        decompressor->decompressed_size({compressed.data(), compressed_size});
    std::vector<std::byte> decompressed(decompressed_capacity);
    for (std::size_t index = 0; index < warmups; ++index) {
        const auto compressed_result = compressor->compress(input, compressed);
        compressed_size = compressed_result.bytes_written;
        static_cast<void>(decompressor->decompress({compressed.data(), compressed_size},
                                                   decompressed));
    }

    std::vector<MeasurementSample> compression_samples;
    std::vector<MeasurementSample> decompression_samples;
    compression_samples.reserve(request.iterations);
    decompression_samples.reserve(request.iterations);
    for (std::size_t index = 0; index < request.iterations; ++index) {
        cache->provision();
        auto compression = measure_compression(index, *compressor, input, compressed);
        compressed_size = compression.output_bytes;
        compression_samples.push_back(compression);

        cache->provision();
        decompression_samples.push_back(measure_decompression(
            index, *decompressor, {compressed.data(), compressed_size}, decompressed));
    }
    auto compression = make_measurement_series(std::move(compression_samples));
    auto decompression = make_measurement_series(std::move(decompression_samples));
    const auto decompressed_size = decompression.samples.back().output_bytes;
    const auto verified =
        decompressed_size == input.size() &&
        std::ranges::equal(std::span{decompressed}.first(decompressed_size), input);
    if (!verified) {
        throw std::runtime_error("decompressed output does not match the input");
    }
    return finish(
        decompressed_size, std::move(compression), std::move(decompression), true);
}

} // namespace squeezebench
