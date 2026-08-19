#pragma once

#include "benchmark/runner.hpp"

#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace squeezebench {

MeasurementSeries make_measurement_series(std::vector<MeasurementSample> samples);

TimingSeries make_timing_series(std::string name,
                                TimingDomain domain,
                                const MeasurementSeries& measurements,
                                bool use_codec_time);

std::pair<std::chrono::nanoseconds, std::chrono::nanoseconds>
characterize_steady_clock();

} // namespace squeezebench
