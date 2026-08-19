#include "benchmark/statistics.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace squeezebench {
namespace {

double percentile(const std::vector<double>& sorted, double probability) {
    const auto position = probability * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    const auto fraction = position - static_cast<double>(lower);
    return sorted[lower] + fraction * (sorted[upper] - sorted[lower]);
}

std::optional<ConfidenceInterval>
median_confidence_interval(const std::vector<double>& sorted, double confidence) {
    const auto count = sorted.size();
    if (count <= 5) {
        return std::nullopt;
    }

    const auto alpha = 1.0 - confidence;
    long double cumulative = 0.0L;
    std::size_t lower_rank = 0;
    for (std::size_t k = 0; k < count / 2; ++k) {
        const auto log_probability =
            std::lgammal(static_cast<long double>(count + 1)) -
            std::lgammal(static_cast<long double>(k + 1)) -
            std::lgammal(static_cast<long double>(count - k + 1)) -
            static_cast<long double>(count) * std::log(2.0L);
        cumulative += std::exp(log_probability);
        if (2.0L * cumulative <= alpha) {
            lower_rank = k + 1;
        } else {
            break;
        }
    }

    if (lower_rank == 0 || lower_rank >= count) {
        return std::nullopt;
    }
    return ConfidenceInterval{
        sorted[lower_rank - 1], sorted[count - lower_rank], confidence};
}

} // namespace

SampleSummary summarize(const std::vector<std::chrono::nanoseconds>& samples,
                        double confidence) {
    if (samples.empty()) {
        throw std::invalid_argument("cannot summarize an empty sample set");
    }
    if (!(confidence > 0.0 && confidence < 1.0)) {
        throw std::invalid_argument("confidence must be between zero and one");
    }

    std::vector<double> sorted;
    sorted.reserve(samples.size());
    for (const auto sample : samples) {
        sorted.push_back(static_cast<double>(sample.count()));
    }
    std::ranges::sort(sorted);

    const auto mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) /
                      static_cast<double>(sorted.size());
    double squared_deviations = 0.0;
    for (const auto value : sorted) {
        const auto difference = value - mean;
        squared_deviations += difference * difference;
    }
    const auto standard_deviation =
        sorted.size() > 1 ? std::sqrt(squared_deviations / (sorted.size() - 1)) : 0.0;

    return SampleSummary{
        .count = sorted.size(),
        .minimum = sorted.front(),
        .first_quartile = percentile(sorted, 0.25),
        .median = percentile(sorted, 0.50),
        .third_quartile = percentile(sorted, 0.75),
        .percentile_95 = percentile(sorted, 0.95),
        .percentile_99 = percentile(sorted, 0.99),
        .maximum = sorted.back(),
        .arithmetic_mean = mean,
        .sample_standard_deviation = standard_deviation,
        .median_confidence_interval = median_confidence_interval(sorted, confidence),
    };
}

} // namespace squeezebench
