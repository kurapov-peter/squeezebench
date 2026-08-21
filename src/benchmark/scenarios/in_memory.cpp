#include "benchmark/runner.hpp"

#include "benchmark/input.hpp"
#include "benchmark/measurement.hpp"
#include "benchmark/scenarios/in_memory_backend.hpp"

#include <stdexcept>
#include <string>

namespace squeezebench {
namespace {

const char* device_name(Device device) {
    return device == Device::cpu ? "cpu" : "gpu";
}

TimingDomain codec_domain(Device device) {
    return device == Device::cpu ? TimingDomain::cpu_codec : TimingDomain::gpu_event;
}

void append_operation_measurements(ScenarioResult& result,
                                   const char* operation,
                                   const MeasurementSeries& measurements,
                                   Device device) {
    result.measurements.push_back(
        make_timing_series(operation, codec_domain(device), measurements, true));
    result.measurements.push_back(
        make_timing_series(operation, TimingDomain::host_wall, measurements, false));
}

} // namespace

ScenarioResult run_in_memory_scenario(std::string_view scenario,
                                      const BenchmarkRequest& request) {
    if (request.iterations <= 5) {
        throw std::invalid_argument(
            "--iterations must be greater than 5 for a nonparametric interval");
    }
    const auto input = read_input_file(request.input_path);
    CodecOperation operation;
    if (scenario == "in-memory-compress") {
        operation = CodecOperation::compress;
    } else if (scenario == "in-memory-decompress") {
        operation = CodecOperation::decompress;
    } else if (scenario == "in-memory-roundtrip") {
        operation = CodecOperation::roundtrip;
    } else {
        throw std::invalid_argument("unknown in-memory scenario");
    }
    return request.device == Device::cpu ? run_cpu(request, operation, input)
                                         : run_gpu(request, operation, input);
}

ScenarioResult make_in_memory_result(std::string_view scenario,
                                     const BenchmarkRequest& request,
                                     std::size_t input_bytes,
                                     std::size_t output_bytes,
                                     std::size_t warmups,
                                     std::size_t workers,
                                     std::string cache_provisioning,
                                     std::size_t cache_eviction_bytes,
                                     std::string codec_timer,
                                     std::chrono::nanoseconds timer_resolution,
                                     std::chrono::nanoseconds timer_overhead,
                                     std::optional<MeasurementSeries> compression,
                                     std::optional<MeasurementSeries> decompression,
                                     bool verified) {
    ScenarioResult result{
        .scenario = std::string{scenario},
        .input_bytes = input_bytes,
        .output_bytes = output_bytes,
        .warmups = warmups,
        .iterations = request.iterations,
        .cache_state = request.cache_state,
        .verified = verified,
        .report_raw_samples = request.report_raw_samples,
        .measurements = {},
        .metadata =
            {
                {"codec", request.codec},
                {"device", device_name(request.device)},
                {"chunk_size", std::to_string(request.chunk_size)},
                {"workers", std::to_string(workers)},
                {"device_id", std::to_string(request.device_id)},
                {"cache_provisioning", std::move(cache_provisioning)},
                {"cache_eviction_bytes", std::to_string(cache_eviction_bytes)},
                {"codec_timer", std::move(codec_timer)},
                {"wall_timer_resolution_ns", std::to_string(timer_resolution.count())},
                {"wall_timer_overhead_ns", std::to_string(timer_overhead.count())},
                {"allocation_in_measured_interval", "false"},
                {"host_device_transfer_in_codec_interval", "false"},
            },
    };
    if (compression) {
        append_operation_measurements(
            result, "compression", *compression, request.device);
    }
    if (decompression) {
        append_operation_measurements(
            result, "decompression", *decompression, request.device);
    }
    return result;
}

} // namespace squeezebench
