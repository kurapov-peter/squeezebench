#include "benchmark/scenarios/in_memory_backend.hpp"

#include "benchmark/gpu_cache_provisioner.hpp"
#include "benchmark/measurement.hpp"
#include "codec_registry.hpp"
#include "hip_resources.hpp"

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
    return {iteration,
            input.size(),
            codec_result.bytes_written,
            codec_result.elapsed,
            wall_stop - wall_start};
}

MeasurementSample measure_decompression(std::size_t iteration,
                                        Decompressor& decompressor,
                                        InputBuffer input,
                                        OutputBuffer output) {
    const auto wall_start = std::chrono::steady_clock::now();
    const auto codec_result = decompressor.decompress(input, output);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration,
            codec_result.bytes_written,
            codec_result.bytes_written,
            codec_result.elapsed,
            wall_stop - wall_start};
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

ScenarioResult run_gpu(const BenchmarkRequest& request,
                       CodecOperation operation,
                       std::span<const std::byte> input) {
    check_hip(hipSetDevice(request.device_id));
    HipStream stream;
    const GpuCodecConfiguration configuration{
        request.chunk_size, request.device_id, NativeStream{stream.native_handle()}};
    const CodecDescriptor descriptor{request.codec, Device::gpu};
    const auto warmups = request.cache_state == CacheState::cold ? 0 : request.warmups;
    const auto [timer_resolution, timer_overhead] = characterize_steady_clock();
    GpuCacheProvisioner<HipBackend> cache{
        request.cache_state, request.device_id, stream};
    const auto finish = [&](std::size_t output_bytes,
                            std::optional<MeasurementSeries> compression,
                            std::optional<MeasurementSeries> decompression,
                            bool verified) {
        return make_in_memory_result(scenario_name(operation),
                                     request,
                                     input.size(),
                                     output_bytes,
                                     warmups,
                                     request.workers,
                                     std::string{cache.description()},
                                     cache.eviction_bytes(),
                                     "HIP events on the codec stream",
                                     timer_resolution,
                                     timer_overhead,
                                     std::move(compression),
                                     std::move(decompression),
                                     verified);
    };

    HipDeviceBuffer device_input{input.size()};
    check_hip(hipMemcpyAsync(device_input.data(),
                             input.data(),
                             input.size(),
                             hipMemcpyHostToDevice,
                             stream));
    check_hip(hipStreamSynchronize(stream));

    if (operation == CodecOperation::compress) {
        auto compressor =
            CodecRegistry::instance().create_compressor(descriptor, configuration);
        HipDeviceBuffer output{compressor->max_compressed_size(input.size())};
        for (std::size_t index = 0; index < warmups; ++index) {
            static_cast<void>(
                compressor->compress({device_input.data(), device_input.size()},
                                     {output.data(), output.size()}));
        }
        std::vector<MeasurementSample> samples;
        samples.reserve(request.iterations);
        for (std::size_t index = 0; index < request.iterations; ++index) {
            cache.provision();
            samples.push_back(
                measure_compression(index,
                                    *compressor,
                                    {device_input.data(), device_input.size()},
                                    {output.data(), output.size()}));
        }
        auto measurements = make_measurement_series(std::move(samples));
        const auto output_bytes = measurements.samples.back().output_bytes;
        return finish(output_bytes, std::move(measurements), std::nullopt, true);
    }

    if (operation == CodecOperation::decompress) {
        auto decompressor =
            CodecRegistry::instance().create_decompressor(descriptor, configuration);
        const auto output_size =
            decompressor->decompressed_size({device_input.data(), device_input.size()});
        HipDeviceBuffer output{output_size};
        for (std::size_t index = 0; index < warmups; ++index) {
            static_cast<void>(
                decompressor->decompress({device_input.data(), device_input.size()},
                                         {output.data(), output.size()}));
        }
        std::vector<MeasurementSample> samples;
        samples.reserve(request.iterations);
        for (std::size_t index = 0; index < request.iterations; ++index) {
            cache.provision();
            samples.push_back(
                measure_decompression(index,
                                      *decompressor,
                                      {device_input.data(), device_input.size()},
                                      {output.data(), output.size()}));
        }
        auto measurements = make_measurement_series(std::move(samples));
        const auto output_bytes = measurements.samples.back().output_bytes;
        return finish(output_bytes, std::nullopt, std::move(measurements), true);
    }

    auto compressor =
        CodecRegistry::instance().create_compressor(descriptor, configuration);
    auto decompressor =
        CodecRegistry::instance().create_decompressor(descriptor, configuration);
    HipDeviceBuffer compressed{compressor->max_compressed_size(input.size())};
    const auto setup_compression =
        compressor->compress({device_input.data(), device_input.size()},
                             {compressed.data(), compressed.size()});
    std::size_t compressed_size = setup_compression.bytes_written;
    const auto decompressed_capacity =
        decompressor->decompressed_size({compressed.data(), compressed_size});
    HipDeviceBuffer decompressed{decompressed_capacity};
    for (std::size_t index = 0; index < warmups; ++index) {
        const auto compression =
            compressor->compress({device_input.data(), device_input.size()},
                                 {compressed.data(), compressed.size()});
        compressed_size = compression.bytes_written;
        static_cast<void>(
            decompressor->decompress({compressed.data(), compressed_size},
                                     {decompressed.data(), decompressed.size()}));
    }

    std::vector<MeasurementSample> compression_samples;
    std::vector<MeasurementSample> decompression_samples;
    compression_samples.reserve(request.iterations);
    decompression_samples.reserve(request.iterations);
    for (std::size_t index = 0; index < request.iterations; ++index) {
        cache.provision();
        auto compression =
            measure_compression(index,
                                *compressor,
                                {device_input.data(), device_input.size()},
                                {compressed.data(), compressed.size()});
        compressed_size = compression.output_bytes;
        compression_samples.push_back(compression);

        cache.provision();
        decompression_samples.push_back(
            measure_decompression(index,
                                  *decompressor,
                                  {compressed.data(), compressed_size},
                                  {decompressed.data(), decompressed.size()}));
    }
    auto compression = make_measurement_series(std::move(compression_samples));
    auto decompression = make_measurement_series(std::move(decompression_samples));

    const auto decompressed_size = decompression.samples.back().output_bytes;
    std::vector<std::byte> host_output(decompressed_size);
    check_hip(hipMemcpyAsync(host_output.data(),
                             decompressed.data(),
                             host_output.size(),
                             hipMemcpyDeviceToHost,
                             stream));
    check_hip(hipStreamSynchronize(stream));
    const auto verified = std::ranges::equal(host_output, input);
    if (!verified) {
        throw std::runtime_error("decompressed GPU output does not match input");
    }
    return finish(
        decompressed_size, std::move(compression), std::move(decompression), true);
}

} // namespace squeezebench
