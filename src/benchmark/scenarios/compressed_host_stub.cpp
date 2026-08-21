#include "benchmark/scenarios/compressed_host.hpp"

#include <stdexcept>

namespace squeezebench {

ScenarioResult run_compressed_host_scenario(std::string_view, const BenchmarkRequest&) {
    throw std::runtime_error(
        "compressed-host scenarios require LZ4 and hipCOMP support");
}

} // namespace squeezebench
