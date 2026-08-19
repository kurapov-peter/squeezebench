#include "executors/openmp_executor.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

TEST(OpenMpExecutor, VisitsEveryItemExactlyOnce) {
    squeezebench::OpenMpExecutor executor{4};
    ASSERT_GT(executor.worker_count(), 0);
    ASSERT_LE(executor.worker_count(), 4);

    std::vector<int> visits(1000);
    std::vector<int> worker_visits(executor.worker_count());
    executor.for_each(visits.size(), [&](std::size_t index, std::size_t worker) {
        ++visits[index];
        ++worker_visits[worker];
    });

    for (const auto count : visits) {
        EXPECT_EQ(count, 1);
    }
    for (const auto count : worker_visits) {
        EXPECT_GT(count, 0);
    }
}

TEST(OpenMpExecutor, RejectsUnrepresentableWorkerCount) {
    EXPECT_THROW(
        squeezebench::OpenMpExecutor{
            static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1},
        std::invalid_argument);
}

} // namespace
