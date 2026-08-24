#include "benchmark/scenarios/gpu_buffer.hpp"

#include "benchmark/scenarios/gpu_buffer_backend.hpp"
#include "cuda_resources.hpp"

namespace squeezebench {

ScenarioResult run_gpu_buffer_scenario(std::string_view scenario,
                                       const BenchmarkRequest& request) {
    return run_gpu_buffer_scenario_for<CudaBackend>(scenario, request);
}

} // namespace squeezebench
