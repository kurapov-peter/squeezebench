#include "benchmark/gpu_resources.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>

namespace {

struct FakeBackend {
    using Stream = int;
    using Event = int;

    static inline int create_calls = 0;
    static inline int destroy_calls = 0;
    static inline int fail_on_create = 0;

    static void reset(int failure = 0) {
        create_calls = 0;
        destroy_calls = 0;
        fail_on_create = failure;
    }

    static void create_event(Event* event) {
        ++create_calls;
        if (create_calls == fail_on_create) {
            throw std::runtime_error{"event creation failed"};
        }
        *event = create_calls;
    }
    static void destroy_event(Event) noexcept {
        ++destroy_calls;
    }
    static void record_event(Event, Stream) {}
    static void synchronize_event(Event) {}
    static std::chrono::nanoseconds elapsed(Event, Event) {
        return std::chrono::nanoseconds{1};
    }
};

TEST(GpuEventTimer, DestroysBothEventsAfterSuccessfulConstruction) {
    FakeBackend::reset();
    {
        squeezebench::BasicGpuEventTimer<FakeBackend> timer;
        timer.start(0);
        EXPECT_EQ(timer.stop(0), std::chrono::nanoseconds{1});
    }
    EXPECT_EQ(FakeBackend::destroy_calls, 2);
}

TEST(GpuEventTimer, DestroysFirstEventWhenSecondCreationFails) {
    FakeBackend::reset(2);
    EXPECT_THROW((squeezebench::BasicGpuEventTimer<FakeBackend>{}), std::runtime_error);
    EXPECT_EQ(FakeBackend::destroy_calls, 1);
}

} // namespace
