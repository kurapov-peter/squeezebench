#include "benchmark/measurement.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace squeezebench {

MeasurementSeries make_measurement_series(std::vector<MeasurementSample> samples) {
    if (samples.empty()) {
        throw std::invalid_argument("at least one measured iteration is required");
    }

    std::vector<std::chrono::nanoseconds> codec_times;
    std::vector<std::chrono::nanoseconds> wall_times;
    codec_times.reserve(samples.size());
    wall_times.reserve(samples.size());
    long double total_bytes = 0.0L;
    long double total_codec_ns = 0.0L;
    long double total_wall_ns = 0.0L;
    for (const auto& sample : samples) {
        codec_times.push_back(sample.codec_time);
        wall_times.push_back(sample.wall_time);
        total_bytes += static_cast<long double>(sample.bytes_processed);
        total_codec_ns += static_cast<long double>(sample.codec_time.count());
        total_wall_ns += static_cast<long double>(sample.wall_time.count());
    }

    const auto throughput = [total_bytes](long double nanoseconds) {
        return nanoseconds > 0.0L
                   ? static_cast<double>(total_bytes * 1'000.0L / nanoseconds)
                   : std::numeric_limits<double>::infinity();
    };

    return MeasurementSeries{
        .samples = std::move(samples),
        .codec_time = summarize(codec_times),
        .wall_time = summarize(wall_times),
        .aggregate_codec_throughput_MBps = throughput(total_codec_ns),
        .aggregate_wall_throughput_MBps = throughput(total_wall_ns),
    };
}

TimingSeries make_timing_series(std::string name,
                                TimingDomain domain,
                                const MeasurementSeries& measurements,
                                bool use_codec_time) {
    std::vector<TimingSample> samples;
    std::vector<std::chrono::nanoseconds> durations;
    samples.reserve(measurements.samples.size());
    durations.reserve(measurements.samples.size());
    for (const auto& source : measurements.samples) {
        const auto duration = use_codec_time ? source.codec_time : source.wall_time;
        samples.push_back({
            .iteration = source.iteration,
            .start_offset = std::nullopt,
            .duration = duration,
            .bytes_processed = source.bytes_processed,
            .output_bytes = source.output_bytes,
        });
        durations.push_back(duration);
    }
    return {
        .name = std::move(name),
        .domain = domain,
        .samples = std::move(samples),
        .summary = summarize(durations),
        .aggregate_throughput_MBps = use_codec_time
                                         ? measurements.aggregate_codec_throughput_MBps
                                         : measurements.aggregate_wall_throughput_MBps,
    };
}

std::pair<std::chrono::nanoseconds, std::chrono::nanoseconds>
characterize_steady_clock() {
    using Clock = std::chrono::steady_clock;
    const auto resolution = std::chrono::ceil<std::chrono::nanoseconds>(
        std::chrono::duration<long double, Clock::period>{1});

    auto overhead = std::chrono::nanoseconds::max();
    for (std::size_t iteration = 0; iteration < 10'000; ++iteration) {
        const auto start = Clock::now();
        const auto stop = Clock::now();
        overhead = std::min(
            overhead,
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start));
    }
    return {resolution, overhead};
}

} // namespace squeezebench
