#include "benchmark/scenarios/in_memory_backend.hpp"

#include <stdexcept>

namespace squeezebench {

ScenarioResult
run_gpu(const BenchmarkRequest&, CodecOperation, std::span<const std::byte>) {
    throw std::runtime_error("this build does not include a GPU runner");
}

} // namespace squeezebench
