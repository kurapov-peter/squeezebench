#include "scenario/scenario.hpp"
#include "squeezebench_config.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

namespace {

TEST(ScenarioCatalog, ContainsExpectedScenarios) {
    const auto all = squeezebench::scenarios();

    EXPECT_EQ(all.size(), 7);
    EXPECT_TRUE(squeezebench::find_scenario("in-memory-compress").runnable);
    EXPECT_TRUE(squeezebench::find_scenario("in-memory-decompress").runnable);
    EXPECT_TRUE(squeezebench::find_scenario("in-memory-roundtrip").runnable);
}

TEST(ScenarioCatalog, ReportsGpuAvailabilityFromBuild) {
    const bool gpu_transfer_available =
        SQUEEZEBENCH_HAS_HIPCOMP != 0 || SQUEEZEBENCH_HAS_NVCOMP != 0;
    const bool gpu_compression_available = SQUEEZEBENCH_HAS_HIPCOMP != 0;

    EXPECT_EQ(squeezebench::find_scenario("gpu-buffer-to-host").runnable,
              gpu_transfer_available);
    EXPECT_EQ(squeezebench::find_scenario("gpu-buffer-compress-to-host").runnable,
              gpu_compression_available);
}

TEST(ScenarioCatalog, ReportsSharedFormatScenarioAvailability) {
    const auto& cpu =
        squeezebench::find_scenario("compressed-host-cpu-decompress-to-gpu");
    const auto& gpu = squeezebench::find_scenario("compressed-host-to-gpu-decompress");

    const bool available =
        SQUEEZEBENCH_HAS_LZ4 != 0 &&
        (SQUEEZEBENCH_HAS_HIPCOMP != 0 || SQUEEZEBENCH_HAS_NVCOMP != 0);
    EXPECT_EQ(cpu.runnable, available);
    EXPECT_EQ(gpu.runnable, available);
    EXPECT_EQ(cpu.blocked_reason.empty(), available);
    EXPECT_EQ(gpu.blocked_reason.empty(), available);
}

TEST(ScenarioCatalog, RejectsUnknownScenario) {
    EXPECT_THROW(squeezebench::find_scenario("missing"), std::invalid_argument);
}

} // namespace
