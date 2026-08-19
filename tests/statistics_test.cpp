#include "benchmark/statistics.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <vector>

namespace {

using namespace std::chrono_literals;

TEST(Statistics, SummarizesCostsAndMedianConfidenceInterval) {
    const std::vector<std::chrono::nanoseconds> samples{
        1ns, 2ns, 3ns, 4ns, 5ns, 6ns, 7ns, 8ns, 9ns, 10ns};

    const auto summary = squeezebench::summarize(samples);

    EXPECT_EQ(summary.count, 10);
    EXPECT_DOUBLE_EQ(summary.minimum, 1.0);
    EXPECT_DOUBLE_EQ(summary.maximum, 10.0);
    EXPECT_DOUBLE_EQ(summary.median, 5.5);
    EXPECT_DOUBLE_EQ(summary.arithmetic_mean, 5.5);
    EXPECT_NEAR(summary.sample_standard_deviation, 3.0276503540974917, 1e-12);
    ASSERT_TRUE(summary.median_confidence_interval.has_value());
    EXPECT_DOUBLE_EQ(summary.median_confidence_interval->lower, 2.0);
    EXPECT_DOUBLE_EQ(summary.median_confidence_interval->upper, 9.0);
}

TEST(Statistics, DoesNotRemoveOutliers) {
    const std::vector<std::chrono::nanoseconds> samples{
        1ns, 1ns, 1ns, 1ns, 1ns, 1ns, 1ns, 1ns, 1ns, 1000ns};

    const auto summary = squeezebench::summarize(samples);

    EXPECT_EQ(summary.count, samples.size());
    EXPECT_DOUBLE_EQ(summary.maximum, 1000.0);
    EXPECT_NEAR(summary.arithmetic_mean, 100.9, 1e-12);
}

TEST(Statistics, RejectsEmptySamples) {
    EXPECT_THROW(squeezebench::summarize({}), std::invalid_argument);
}

} // namespace
