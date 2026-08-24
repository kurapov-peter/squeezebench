#include "benchmark/scenarios/compressed_host.hpp"

#include "benchmark/cache_provisioner.hpp"
#include "benchmark/input.hpp"
#include "benchmark/measurement.hpp"
#include "codecs/lz4_record.hpp"
#include "executors/openmp_executor.hpp"

#if SQUEEZEBENCH_HAS_HIPCOMP
#include "codecs/hipcomp_lz4_record.hpp"
#include "hip_resources.hpp"
#elif SQUEEZEBENCH_HAS_NVCOMP
#include "codecs/nvcomp_lz4_record.hpp"
#include "cuda_resources.hpp"
#else
#error "compressed-host scenario requires a GPU codec backend"
#endif

#include "benchmark/gpu_cache_provisioner.hpp"
#include "benchmark/gpu_timing.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace squeezebench {
namespace {

#if SQUEEZEBENCH_HAS_HIPCOMP
using SelectedGpuBackend = HipBackend;
using GpuStream = HipStream;
using GpuDeviceBuffer = HipDeviceBuffer;
using GpuPinnedBuffer = HipPinnedBuffer;
using GpuEventTimer = HipEventTimer;
using SelectedGpuCacheProvisioner = GpuCacheProvisioner<HipBackend>;
using GpuRecordDecompressor = HipcompLz4RecordDecompressor;
using GpuNativeStream = hipStream_t;
void set_gpu_device(int device) {
    check_hip(hipSetDevice(device));
}
#else
using SelectedGpuBackend = CudaBackend;
using GpuStream = CudaStream;
using GpuDeviceBuffer = CudaDeviceBuffer;
using GpuPinnedBuffer = CudaPinnedBuffer;
using GpuEventTimer = CudaEventTimer;
using SelectedGpuCacheProvisioner = GpuCacheProvisioner<CudaBackend>;
using GpuRecordDecompressor = NvcompLz4RecordDecompressor;
using GpuNativeStream = cudaStream_t;
void set_gpu_device(int device) {
    check_cuda(cudaSetDevice(device));
}
#endif

MeasurementSample measure_host_to_device(std::size_t iteration,
                                         GpuNativeStream stream,
                                         InputBuffer host_source,
                                         OutputBuffer device_destination,
                                         GpuEventTimer& timer) {
    const auto timing = measure_gpu_operation<SelectedGpuBackend>(stream, timer, [&] {
        SelectedGpuBackend::copy_host_to_device_async(
            device_destination.data(), host_source.data(), host_source.size(), stream);
    });
    return {
        iteration, host_source.size(), host_source.size(), timing.device, timing.wall};
}

MeasurementSample measure_device_to_host(std::size_t iteration,
                                         GpuNativeStream stream,
                                         InputBuffer device_source,
                                         OutputBuffer host_destination,
                                         GpuEventTimer& timer) {
    const auto timing = measure_gpu_operation<SelectedGpuBackend>(stream, timer, [&] {
        SelectedGpuBackend::copy_device_to_host_async(host_destination.data(),
                                                      device_source.data(),
                                                      device_source.size(),
                                                      stream);
    });
    return {iteration,
            device_source.size(),
            device_source.size(),
            timing.device,
            timing.wall};
}

struct PreparedRecord {
    CompressedRecord record;
    GpuPinnedBuffer pinned_payload;

    explicit PreparedRecord(CompressedRecord value)
        : record{std::move(value)}, pinned_payload{record.payload().size()} {
        std::memcpy(
            pinned_payload.data(), record.payload().data(), record.payload().size());
    }

    CompressedRecordView view() const {
        return {
            {pinned_payload.data(), pinned_payload.size()},
            record.chunks(),
            record.uncompressed_size(),
        };
    }
};

MeasurementSample measure_cpu_decompression(std::size_t iteration,
                                            CpuLz4RecordDecompressor& decompressor,
                                            CompressedRecordView record,
                                            OutputBuffer output) {
    const auto wall_start = std::chrono::steady_clock::now();
    const auto value = decompressor.decompress(record, output);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration,
            value.bytes_written,
            value.bytes_written,
            value.elapsed,
            wall_stop - wall_start};
}

MeasurementSample measure_gpu_decompression(std::size_t iteration,
                                            GpuRecordDecompressor& decompressor,
                                            CompressedRecordView record,
                                            OutputBuffer output) {
    const auto wall_start = std::chrono::steady_clock::now();
    const auto value = decompressor.decompress(record, output);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {iteration,
            value.bytes_written,
            value.bytes_written,
            value.elapsed,
            wall_stop - wall_start};
}

MeasurementSample measure_record_upload(std::size_t iteration,
                                        GpuNativeStream stream,
                                        GpuRecordDecompressor& decompressor,
                                        CompressedRecordView record,
                                        GpuEventTimer& timer) {
    const auto wall_start = std::chrono::steady_clock::now();
    timer.start(stream);
    decompressor.upload(record);
    const auto device_time = timer.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    const auto bytes = decompressor.transfer_size();
    return {iteration, bytes, bytes, device_time, wall_stop - wall_start};
}

void append_measurements(ScenarioResult& result,
                         const char* name,
                         TimingDomain device_domain,
                         const MeasurementSeries& measurements) {
    result.measurements.push_back(
        make_timing_series(name, device_domain, measurements, true));
    result.measurements.push_back(
        make_timing_series(name, TimingDomain::host_wall, measurements, false));
}

ScenarioResult make_result(std::string_view scenario,
                           const BenchmarkRequest& request,
                           const PreparedRecord& prepared,
                           std::size_t warmups,
                           const CacheProvisioner& cache,
                           std::size_t workers,
                           std::vector<ScenarioMetadata> metadata) {
    metadata.push_back({"codec", request.codec});
    metadata.push_back({"chunk_size", std::to_string(request.chunk_size)});
    metadata.push_back({"workers", std::to_string(workers)});
    metadata.push_back({"device_id", std::to_string(request.device_id)});
    metadata.push_back(
        {"record_payload_bytes", std::to_string(prepared.record.payload().size())});
    metadata.push_back(
        {"record_metadata_bytes", std::to_string(prepared.record.metadata_size())});
    metadata.push_back(
        {"record_compression_ratio",
         std::to_string(static_cast<double>(prepared.record.uncompressed_size()) /
                        static_cast<double>(prepared.record.payload().size()))});
    metadata.push_back({"cache_provisioning", std::string{cache.description()}});
    metadata.push_back(
        {"cache_eviction_bytes", std::to_string(cache.eviction_bytes())});
    metadata.push_back({"record_generation_included", "false"});

    return {
        .scenario = std::string{scenario},
        .input_bytes = prepared.record.payload().size(),
        .output_bytes = prepared.record.uncompressed_size(),
        .warmups = warmups,
        .iterations = request.iterations,
        .cache_state = request.cache_state,
        .verified = true,
        .report_raw_samples = request.report_raw_samples,
        .measurements = {},
        .metadata = std::move(metadata),
    };
}

} // namespace

ScenarioResult run_compressed_host_scenario(std::string_view scenario,
                                            const BenchmarkRequest& request) {
    if (request.codec != "lz4") {
        throw std::invalid_argument(
            "compressed-host scenarios currently support only lz4");
    }
    if (request.iterations <= 5) {
        throw std::invalid_argument("--iterations must be greater than 5");
    }

    const auto input = read_input_file(request.input_path);
    PreparedRecord prepared{Lz4RecordBuilder{request.chunk_size}.build(input)};
    const auto record = prepared.view();
    const auto warmups =
        request.cache_state == CacheState::cold ? std::size_t{0} : request.warmups;

    set_gpu_device(request.device_id);
    GpuStream stream;
    GpuDeviceBuffer device_output{record.uncompressed_size};
    GpuEventTimer transfer_timer;

    if (scenario == "compressed-host-cpu-decompress-to-gpu") {
        OpenMpExecutor executor{request.workers};
        CpuLz4RecordDecompressor decompressor{executor.worker_count()};
        const auto output_size = decompressor.decompressed_size(record);
        GpuPinnedBuffer host_output{output_size};
        auto cache = make_cpu_cache_provisioner(request.cache_state, executor);

        static_cast<void>(
            decompressor.decompress(record, {host_output.data(), host_output.size()}));
        static_cast<void>(
            measure_host_to_device(0,
                                   stream,
                                   {host_output.data(), host_output.size()},
                                   {device_output.data(), device_output.size()},
                                   transfer_timer));
        GpuPinnedBuffer validation{output_size};
        static_cast<void>(measure_device_to_host(0,
                                                 stream,
                                                 {device_output.data(), output_size},
                                                 {validation.data(), validation.size()},
                                                 transfer_timer));
        if (!std::equal(input.begin(), input.end(), validation.data())) {
            throw std::runtime_error("CPU decompression scenario validation failed");
        }

        for (std::size_t index = 0; index < warmups; ++index) {
            static_cast<void>(decompressor.decompress(
                record, {host_output.data(), host_output.size()}));
            static_cast<void>(
                measure_host_to_device(index,
                                       stream,
                                       {host_output.data(), host_output.size()},
                                       {device_output.data(), device_output.size()},
                                       transfer_timer));
        }

        std::vector<MeasurementSample> decompression_samples;
        std::vector<MeasurementSample> transfer_samples;
        std::vector<MeasurementSample> end_to_end_samples;
        decompression_samples.reserve(request.iterations);
        transfer_samples.reserve(request.iterations);
        end_to_end_samples.reserve(request.iterations);
        for (std::size_t index = 0; index < request.iterations; ++index) {
            cache->provision();
            const auto end_start = std::chrono::steady_clock::now();
            decompression_samples.push_back(measure_cpu_decompression(
                index, decompressor, record, {host_output.data(), host_output.size()}));
            transfer_samples.push_back(
                measure_host_to_device(index,
                                       stream,
                                       {host_output.data(), host_output.size()},
                                       {device_output.data(), device_output.size()},
                                       transfer_timer));
            const auto end_stop = std::chrono::steady_clock::now();
            const auto elapsed = end_stop - end_start;
            end_to_end_samples.push_back(
                {index, output_size, output_size, elapsed, elapsed});
        }

        auto result = make_result(scenario,
                                  request,
                                  prepared,
                                  warmups,
                                  *cache,
                                  executor.worker_count(),
                                  {{"compressed_host_memory", "pinned"},
                                   {"decompressed_host_memory", "pinned"}});
        auto decompression = make_measurement_series(std::move(decompression_samples));
        auto transfer = make_measurement_series(std::move(transfer_samples));
        auto end_to_end = make_measurement_series(std::move(end_to_end_samples));
        append_measurements(
            result, "cpu_decompression", TimingDomain::cpu_codec, decompression);
        append_measurements(
            result, "host_to_device", TimingDomain::gpu_event, transfer);
        result.measurements.push_back(make_timing_series(
            "end_to_end", TimingDomain::host_wall, end_to_end, false));
        return result;
    }

    if (scenario == "compressed-host-to-gpu-decompress") {
        GpuRecordDecompressor decompressor{stream, request.device_id};
        const auto output_size = decompressor.decompressed_size(record);
        SelectedGpuCacheProvisioner cache{
            request.cache_state, request.device_id, stream};
        GpuEventTimer upload_timer;

        static_cast<void>(decompressor.decompress(
            record, {device_output.data(), device_output.size()}));
        GpuPinnedBuffer validation{output_size};
        static_cast<void>(measure_device_to_host(0,
                                                 stream,
                                                 {device_output.data(), output_size},
                                                 {validation.data(), validation.size()},
                                                 transfer_timer));
        if (!std::equal(input.begin(), input.end(), validation.data())) {
            throw std::runtime_error("GPU decompression scenario validation failed");
        }

        for (std::size_t index = 0; index < warmups; ++index) {
            static_cast<void>(measure_record_upload(
                index, stream, decompressor, record, upload_timer));
            static_cast<void>(decompressor.decompress(
                record, {device_output.data(), device_output.size()}));
        }

        std::vector<MeasurementSample> upload_samples;
        std::vector<MeasurementSample> decompression_samples;
        std::vector<MeasurementSample> end_to_end_samples;
        upload_samples.reserve(request.iterations);
        decompression_samples.reserve(request.iterations);
        end_to_end_samples.reserve(request.iterations);
        for (std::size_t index = 0; index < request.iterations; ++index) {
            cache.provision();
            const auto end_start = std::chrono::steady_clock::now();
            upload_samples.push_back(measure_record_upload(
                index, stream, decompressor, record, upload_timer));
            decompression_samples.push_back(measure_gpu_decompression(
                index,
                decompressor,
                record,
                {device_output.data(), device_output.size()}));
            const auto end_stop = std::chrono::steady_clock::now();
            const auto elapsed = end_stop - end_start;
            end_to_end_samples.push_back(
                {index, output_size, output_size, elapsed, elapsed});
        }

        auto result = make_result(
            scenario,
            request,
            prepared,
            warmups,
            cache,
            0,
            {{"compressed_host_memory", "pinned"},
             {"record_transfer_bytes", std::to_string(decompressor.transfer_size())}});
        auto upload = make_measurement_series(std::move(upload_samples));
        auto decompression = make_measurement_series(std::move(decompression_samples));
        auto end_to_end = make_measurement_series(std::move(end_to_end_samples));
        append_measurements(
            result, "compressed_host_to_device", TimingDomain::gpu_event, upload);
        append_measurements(
            result, "gpu_decompression", TimingDomain::gpu_event, decompression);
        result.measurements.push_back(make_timing_series(
            "end_to_end", TimingDomain::host_wall, end_to_end, false));
        return result;
    }

    throw std::invalid_argument("unsupported compressed-host scenario");
}

} // namespace squeezebench
