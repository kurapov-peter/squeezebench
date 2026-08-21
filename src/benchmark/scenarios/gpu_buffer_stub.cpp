#include "benchmark/scenarios/gpu_buffer.hpp"

#include <stdexcept>

namespace squeezebench {

ScenarioResult run_gpu_buffer_scenario(std::string_view, const BenchmarkRequest&) {
    throw std::runtime_error(
        "GPU buffer scenarios require a build with hipCOMP enabled");
}

} // namespace squeezebench
