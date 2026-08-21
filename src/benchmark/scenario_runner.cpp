#include "benchmark/runner.hpp"

#include "benchmark/scenarios/compressed_host.hpp"
#include "benchmark/scenarios/gpu_buffer.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace squeezebench {
namespace {

const char* timing_domain_name(TimingDomain domain) {
    switch (domain) {
    case TimingDomain::host_wall:
        return "host_wall";
    case TimingDomain::cpu_codec:
        return "cpu_codec";
    case TimingDomain::gpu_event:
        return "gpu_event";
    }
    return "unknown";
}

const char* cache_state_name(CacheState state) {
    return state == CacheState::warm ? "warm" : "cold";
}

void print_series(const TimingSeries& series, bool raw) {
    const auto prefix = std::string{"measurement."} + series.name + "." +
                        timing_domain_name(series.domain);
    const auto& summary = series.summary;
    std::cout << prefix << ".samples=" << summary.count << '\n'
              << prefix << ".ns.min=" << summary.minimum << '\n'
              << prefix << ".ns.q1=" << summary.first_quartile << '\n'
              << prefix << ".ns.median=" << summary.median << '\n'
              << prefix << ".ns.q3=" << summary.third_quartile << '\n'
              << prefix << ".ns.p95=" << summary.percentile_95 << '\n'
              << prefix << ".ns.p99=" << summary.percentile_99 << '\n'
              << prefix << ".ns.max=" << summary.maximum << '\n'
              << prefix << ".ns.arithmetic_mean=" << summary.arithmetic_mean << '\n'
              << prefix << ".ns.sample_stddev=" << summary.sample_standard_deviation
              << '\n'
              << prefix
              << ".aggregate_throughput_MBps=" << series.aggregate_throughput_MBps
              << '\n';
    if (summary.median_confidence_interval) {
        std::cout << prefix << ".ns.median_ci95.lower="
                  << summary.median_confidence_interval->lower << '\n'
                  << prefix << ".ns.median_ci95.upper="
                  << summary.median_confidence_interval->upper << '\n';
    }
    if (raw) {
        for (const auto& sample : series.samples) {
            const auto sample_prefix =
                prefix + ".sample." + std::to_string(sample.iteration);
            std::cout << sample_prefix << ".bytes_processed=" << sample.bytes_processed
                      << '\n'
                      << sample_prefix << ".output_bytes=" << sample.output_bytes
                      << '\n'
                      << sample_prefix << ".duration_ns=" << sample.duration.count()
                      << '\n';
            if (sample.start_offset) {
                std::cout << sample_prefix
                          << ".start_offset_ns=" << sample.start_offset->count()
                          << '\n';
            }
        }
    }
}

} // namespace

ScenarioResult run_scenario(std::string_view scenario,
                            const BenchmarkRequest& request) {
    if (scenario.starts_with("in-memory-")) {
        return run_in_memory_scenario(scenario, request);
    }
    if (scenario == "gpu-buffer-to-host" || scenario == "gpu-buffer-compress-to-host") {
        return run_gpu_buffer_scenario(scenario, request);
    }
    if (scenario == "compressed-host-cpu-decompress-to-gpu" ||
        scenario == "compressed-host-to-gpu-decompress") {
        return run_compressed_host_scenario(scenario, request);
    }
    throw std::invalid_argument("scenario has no runner");
}

void print_result(const ScenarioResult& result) {
    std::cout << std::setprecision(12) << "scenario=" << result.scenario << '\n'
              << "input_bytes=" << result.input_bytes << '\n'
              << "output_bytes=" << result.output_bytes << '\n'
              << "warmups=" << result.warmups << '\n'
              << "iterations=" << result.iterations << '\n'
              << "cache_state=" << cache_state_name(result.cache_state) << '\n'
              << "verified=" << (result.verified ? "true" : "false") << '\n'
              << "outlier_policy=none_removed\n"
              << "distribution_assumption=none\n"
              << "confidence_interval=exact_nonparametric_median_95_percent\n";
    for (const auto& item : result.metadata) {
        std::cout << "metadata." << item.name << '=' << item.value << '\n';
    }
    for (const auto& series : result.measurements) {
        print_series(series, result.report_raw_samples);
    }
}

} // namespace squeezebench
