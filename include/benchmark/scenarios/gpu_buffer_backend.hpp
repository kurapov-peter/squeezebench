#pragma once

#include "benchmark/gpu_cache_provisioner.hpp"
#include "benchmark/gpu_timing.hpp"
#include "benchmark/input.hpp"
#include "benchmark/measurement.hpp"
#include "codec_registry.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <vector>

namespace squeezebench {

template <class Backend>
ScenarioResult run_gpu_buffer_scenario_for(std::string_view scenario,
                                           const BenchmarkRequest& request) {
    using Stream = BasicGpuStream<Backend>;
    using DeviceBuffer = BasicGpuDeviceBuffer<Backend>;
    using PinnedBuffer = BasicGpuPinnedBuffer<Backend>;
    using EventTimer = BasicGpuEventTimer<Backend>;

    const bool compressed = scenario == "gpu-buffer-compress-to-host";
    if (!compressed && scenario != "gpu-buffer-to-host") {
        throw std::invalid_argument("unsupported GPU buffer scenario");
    }
    if (request.iterations <= 5) {
        throw std::invalid_argument("--iterations must be greater than 5");
    }

    const auto input = read_input_file(request.input_path);
    Backend::set_device(request.device_id);
    Stream stream;
    DeviceBuffer device_input{input.size()};
    Backend::copy_host_to_device_async(
        device_input.data(), input.data(), input.size(), stream);
    Backend::synchronize_stream(stream);

    const auto warmups =
        request.cache_state == CacheState::cold ? std::size_t{0} : request.warmups;
    GpuCacheProvisioner<Backend> cache{request.cache_state, request.device_id, stream};
    EventTimer transfer_timer;
    const auto measure_download = [&](std::size_t iteration,
                                      const DeviceBuffer& source,
                                      std::size_t bytes,
                                      PinnedBuffer& destination) {
        const auto timing = measure_gpu_operation<Backend>(stream, transfer_timer, [&] {
            Backend::copy_device_to_host_async(
                destination.data(), source.data(), bytes, stream);
        });
        return MeasurementSample{iteration, bytes, bytes, timing.device, timing.wall};
    };
    std::unique_ptr<Compressor> compressor;
    std::unique_ptr<DeviceBuffer> compressed_device;
    std::unique_ptr<PinnedBuffer> host_output;
    std::size_t transfer_bytes = input.size();

    if (compressed) {
        const GpuCodecConfiguration configuration{request.chunk_size,
                                                  request.device_id,
                                                  NativeStream{stream.native_handle()}};
        const CodecDescriptor descriptor{request.codec, Device::gpu};
        compressor =
            CodecRegistry::instance().create_compressor(descriptor, configuration);
        compressed_device = std::make_unique<DeviceBuffer>(
            compressor->max_compressed_size(input.size()));

        const auto validation_compression = compressor->compress(
            {device_input.data(), device_input.size()},
            {compressed_device->data(), compressed_device->size()});
        transfer_bytes = validation_compression.bytes_written;

        auto decompressor =
            CodecRegistry::instance().create_decompressor(descriptor, configuration);
        const auto restored_size = decompressor->decompressed_size(
            {compressed_device->data(), transfer_bytes});
        DeviceBuffer restored{restored_size};
        static_cast<void>(
            decompressor->decompress({compressed_device->data(), transfer_bytes},
                                     {restored.data(), restored.size()}));
        PinnedBuffer validation_host{restored_size};
        Backend::copy_device_to_host_async(
            validation_host.data(), restored.data(), restored_size, stream);
        Backend::synchronize_stream(stream);
        if (restored_size != input.size() ||
            !std::equal(input.begin(), input.end(), validation_host.data())) {
            throw std::runtime_error("GPU compression validation failed");
        }
        host_output = std::make_unique<PinnedBuffer>(compressed_device->size());
    } else {
        host_output = std::make_unique<PinnedBuffer>(input.size());
        static_cast<void>(
            measure_download(0, device_input, input.size(), *host_output));
        if (!std::equal(input.begin(), input.end(), host_output->data())) {
            throw std::runtime_error("GPU-to-host transfer validation failed");
        }
    }

    for (std::size_t index = 0; index < warmups; ++index) {
        if (compressed) {
            transfer_bytes =
                compressor
                    ->compress({device_input.data(), device_input.size()},
                               {compressed_device->data(), compressed_device->size()})
                    .bytes_written;
        }
        static_cast<void>(
            measure_download(index,
                             compressed ? *compressed_device : device_input,
                             transfer_bytes,
                             *host_output));
    }

    std::vector<MeasurementSample> compression_samples;
    std::vector<MeasurementSample> transfer_samples;
    std::vector<MeasurementSample> end_to_end_samples;
    compression_samples.reserve(request.iterations);
    transfer_samples.reserve(request.iterations);
    end_to_end_samples.reserve(request.iterations);
    for (std::size_t index = 0; index < request.iterations; ++index) {
        cache.provision();
        const auto end_start = std::chrono::steady_clock::now();
        if (compressed) {
            const auto compression_wall_start = std::chrono::steady_clock::now();
            const auto value = compressor->compress(
                {device_input.data(), device_input.size()},
                {compressed_device->data(), compressed_device->size()});
            const auto compression_wall_stop = std::chrono::steady_clock::now();
            transfer_bytes = value.bytes_written;
            compression_samples.push_back(
                {index,
                 input.size(),
                 value.bytes_written,
                 value.elapsed,
                 compression_wall_stop - compression_wall_start});
        }
        transfer_samples.push_back(
            measure_download(index,
                             compressed ? *compressed_device : device_input,
                             transfer_bytes,
                             *host_output));
        const auto end_stop = std::chrono::steady_clock::now();
        const auto elapsed = end_stop - end_start;
        end_to_end_samples.push_back(
            {index, input.size(), transfer_bytes, elapsed, elapsed});
    }

    auto transfer = make_measurement_series(std::move(transfer_samples));
    auto end_to_end = make_measurement_series(std::move(end_to_end_samples));
    ScenarioResult result{
        .scenario = std::string{scenario},
        .input_bytes = input.size(),
        .output_bytes = transfer_bytes,
        .warmups = warmups,
        .iterations = request.iterations,
        .cache_state = request.cache_state,
        .verified = true,
        .report_raw_samples = request.report_raw_samples,
        .measurements = {},
        .metadata =
            {
                {"codec", request.codec},
                {"device_id", std::to_string(request.device_id)},
                {"cache_eviction_bytes", std::to_string(cache.eviction_bytes())},
                {"cache_provisioning", std::string{cache.description()}},
                {"preparation_included", "false"},
                {"transfer_reduction_ratio",
                 std::to_string(static_cast<double>(input.size()) /
                                static_cast<double>(transfer_bytes))},
            },
    };
    if (compressed) {
        auto compression = make_measurement_series(std::move(compression_samples));
        result.measurements.push_back(make_timing_series(
            "compression", TimingDomain::gpu_event, compression, true));
        result.measurements.push_back(make_timing_series(
            "compression", TimingDomain::host_wall, compression, false));
    }
    result.measurements.push_back(
        make_timing_series("transfer", TimingDomain::gpu_event, transfer, true));
    result.measurements.push_back(
        make_timing_series("transfer", TimingDomain::host_wall, transfer, false));
    result.measurements.push_back(
        make_timing_series("end_to_end", TimingDomain::host_wall, end_to_end, false));
    return result;
}

} // namespace squeezebench
