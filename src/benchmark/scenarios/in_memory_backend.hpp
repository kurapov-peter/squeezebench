#pragma once

#include "benchmark/runner.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>

namespace squeezebench {

enum class CodecOperation {
    compress,
    decompress,
    roundtrip,
};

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
                                     bool verified);

ScenarioResult run_cpu(const BenchmarkRequest& request,
                       CodecOperation operation,
                       std::span<const std::byte> input);
ScenarioResult run_gpu(const BenchmarkRequest& request,
                       CodecOperation operation,
                       std::span<const std::byte> input);

} // namespace squeezebench
