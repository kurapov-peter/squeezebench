#pragma once

#include "benchmark/statistics.hpp"
#include "codec.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace squeezebench {

enum class CacheState {
    warm,
    cold,
};

struct MeasurementSample {
    std::size_t iteration;
    std::size_t bytes_processed;
    std::size_t output_bytes;
    std::chrono::nanoseconds codec_time;
    std::chrono::nanoseconds wall_time;
};

struct MeasurementSeries {
    std::vector<MeasurementSample> samples;
    SampleSummary codec_time;
    SampleSummary wall_time;
    double aggregate_codec_throughput_MBps;
    double aggregate_wall_throughput_MBps;
};

enum class TimingDomain {
    host_wall,
    cpu_codec,
    gpu_event,
};

struct TimingSample {
    std::size_t iteration;
    std::optional<std::chrono::nanoseconds> start_offset;
    std::chrono::nanoseconds duration;
    std::size_t bytes_processed;
    std::size_t output_bytes;
};

struct TimingSeries {
    std::string name;
    TimingDomain domain;
    std::vector<TimingSample> samples;
    SampleSummary summary;
    double aggregate_throughput_MBps;
};

struct ScenarioMetadata {
    std::string name;
    std::string value;
};

struct ScenarioResult {
    std::string scenario;
    std::size_t input_bytes;
    std::size_t output_bytes;
    std::size_t warmups;
    std::size_t iterations;
    CacheState cache_state;
    bool verified;
    bool report_raw_samples;
    std::vector<TimingSeries> measurements;
    std::vector<ScenarioMetadata> metadata;
};

struct BenchmarkRequest {
    std::string codec;
    Device device = Device::cpu;
    std::string input_path;
    std::size_t chunk_size = default_chunk_size;
    std::size_t workers = 0;
    int device_id = 0;
    std::size_t warmups = 5;
    std::size_t iterations = 100;
    CacheState cache_state = CacheState::warm;
    bool report_raw_samples = true;
};

ScenarioResult run_in_memory_scenario(std::string_view scenario,
                                      const BenchmarkRequest& request);
ScenarioResult run_scenario(std::string_view scenario, const BenchmarkRequest& request);
void print_result(const ScenarioResult& result);

} // namespace squeezebench
