#pragma once

#include "benchmark/runner.hpp"

#include <string>

namespace squeezebench {

struct CliCommand {
    bool list_codecs = false;
    bool list_scenarios = false;
    std::string scenario = "in-memory-roundtrip";
    BenchmarkRequest benchmark;
};

CliCommand parse_cli(int argc, char** argv);
void print_codecs();
void print_scenarios();

} // namespace squeezebench
