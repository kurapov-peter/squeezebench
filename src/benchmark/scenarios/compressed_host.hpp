#pragma once

#include "benchmark/runner.hpp"

#include <string_view>

namespace squeezebench {

ScenarioResult run_compressed_host_scenario(std::string_view scenario,
                                            const BenchmarkRequest& request);

} // namespace squeezebench
