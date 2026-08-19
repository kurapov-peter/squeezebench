#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <vector>

namespace squeezebench {

struct ConfidenceInterval {
    double lower;
    double upper;
    double confidence;
};

struct SampleSummary {
    std::size_t count;
    double minimum;
    double first_quartile;
    double median;
    double third_quartile;
    double percentile_95;
    double percentile_99;
    double maximum;
    double arithmetic_mean;
    double sample_standard_deviation;
    std::optional<ConfidenceInterval> median_confidence_interval;
};

SampleSummary summarize(const std::vector<std::chrono::nanoseconds>& samples,
                        double confidence = 0.95);

} // namespace squeezebench
