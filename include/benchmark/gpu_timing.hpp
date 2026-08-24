#pragma once

#include "gpu_resources.hpp"

#include <chrono>
#include <utility>

namespace squeezebench {

struct GpuOperationTiming {
    std::chrono::nanoseconds device;
    std::chrono::nanoseconds wall;
};

template <class Backend, class Operation>
GpuOperationTiming measure_gpu_operation(typename Backend::Stream stream,
                                         BasicGpuEventTimer<Backend>& timer,
                                         Operation&& operation) {
    const auto wall_start = std::chrono::steady_clock::now();
    timer.start(stream);
    std::forward<Operation>(operation)();
    const auto device_time = timer.stop(stream);
    const auto wall_stop = std::chrono::steady_clock::now();
    return {device_time, wall_stop - wall_start};
}

} // namespace squeezebench
