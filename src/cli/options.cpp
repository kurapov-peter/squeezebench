#include "cli/options.hpp"

#include "codec_registry.hpp"
#include "scenario/scenario.hpp"

#include <cxxopts.hpp>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace squeezebench {
namespace {

Device parse_device(const std::string& value) {
    if (value == "cpu") {
        return Device::cpu;
    }
    if (value == "gpu") {
        return Device::gpu;
    }
    throw std::invalid_argument("device must be 'cpu' or 'gpu'");
}

CacheState parse_cache_state(const std::string& value) {
    if (value == "warm") {
        return CacheState::warm;
    }
    if (value == "cold") {
        return CacheState::cold;
    }
    throw std::invalid_argument("cache state must be 'warm' or 'cold'");
}

const char* device_name(Device device) {
    return device == Device::cpu ? "cpu" : "gpu";
}

} // namespace

CliCommand parse_cli(int argc, char** argv) {
    cxxopts::Options parser{"squeezebench", "Run a registered codec once"};
    parser.add_options()("c,codec", "Codec name", cxxopts::value<std::string>())(
        "d,device",
        "Codec device: cpu or gpu",
        cxxopts::value<std::string>()->default_value("cpu"))(
        "i,input", "Input file", cxxopts::value<std::string>())(
        "chunk-size",
        "Uncompressed chunk size in bytes",
        cxxopts::value<std::size_t>()->default_value(std::to_string(
            default_chunk_size)))("workers",
                                  "CPU worker count; zero uses the OpenMP maximum",
                                  cxxopts::value<std::size_t>()->default_value("0"))(
        "device-id", "GPU device ID", cxxopts::value<int>()->default_value("0"))(
        "warmups",
        "Unmeasured warm-up iterations (warm cache only)",
        cxxopts::value<std::size_t>()->default_value("5"))(
        "iterations",
        "Individually measured iterations",
        cxxopts::value<std::size_t>()->default_value("100"))(
        "cache-state",
        "Cache regime: warm or cold",
        cxxopts::value<std::string>()->default_value("warm"))(
        "summary-only", "Do not print individual raw samples")(
        "scenario",
        "Scenario name",
        cxxopts::value<std::string>()->default_value("in-memory-roundtrip"))(
        "list-scenarios", "List scenarios and their execution status")(
        "list-codecs", "List registered codecs")("h,help", "Show help");

    const auto parsed = parser.parse(argc, argv);
    if (parsed.count("help") != 0) {
        std::cout << parser.help() << '\n';
        std::exit(0);
    }

    CliCommand command;
    command.list_codecs = parsed.count("list-codecs") != 0;
    command.list_scenarios = parsed.count("list-scenarios") != 0;
    command.scenario = parsed["scenario"].as<std::string>();
    if (command.list_codecs || command.list_scenarios) {
        return command;
    }
    if (command.scenario.starts_with("in-memory-") &&
        (parsed.count("codec") == 0 || parsed.count("input") == 0)) {
        throw std::invalid_argument("in-memory scenarios require --codec and --input");
    }
    if ((command.scenario == "gpu-buffer-to-host" ||
         command.scenario == "gpu-buffer-compress-to-host") &&
        parsed.count("input") == 0) {
        throw std::invalid_argument(command.scenario + " requires --input");
    }
    if (command.scenario == "gpu-buffer-compress-to-host" &&
        parsed.count("codec") == 0) {
        throw std::invalid_argument("gpu-buffer-compress-to-host requires --codec");
    }
    if ((command.scenario == "compressed-host-cpu-decompress-to-gpu" ||
         command.scenario == "compressed-host-to-gpu-decompress") &&
        (parsed.count("input") == 0 || parsed.count("codec") == 0)) {
        throw std::invalid_argument(
            "compressed-host scenarios require --input and --codec");
    }

    if (parsed.count("codec") != 0) {
        command.benchmark.codec = parsed["codec"].as<std::string>();
    }
    if (parsed.count("input") != 0) {
        command.benchmark.input_path = parsed["input"].as<std::string>();
    }
    command.benchmark.device = parse_device(parsed["device"].as<std::string>());
    command.benchmark.chunk_size = parsed["chunk-size"].as<std::size_t>();
    command.benchmark.workers = parsed["workers"].as<std::size_t>();
    command.benchmark.device_id = parsed["device-id"].as<int>();
    command.benchmark.warmups = parsed["warmups"].as<std::size_t>();
    command.benchmark.iterations = parsed["iterations"].as<std::size_t>();
    command.benchmark.cache_state =
        parse_cache_state(parsed["cache-state"].as<std::string>());
    command.benchmark.report_raw_samples = parsed.count("summary-only") == 0;
    return command;
}

void print_scenarios() {
    for (const auto& scenario : scenarios()) {
        std::cout << scenario.name << '\t'
                  << (scenario.runnable ? "runnable" : "blocked") << '\t'
                  << scenario.description << '\n';
        if (!scenario.runnable) {
            std::cout << "  blocked: " << scenario.blocked_reason << '\n';
        }
    }
}

void print_codecs() {
    for (const auto& descriptor : CodecRegistry::instance().codecs()) {
        std::cout << descriptor.name << '\t' << device_name(descriptor.device) << '\n';
    }
}

} // namespace squeezebench
