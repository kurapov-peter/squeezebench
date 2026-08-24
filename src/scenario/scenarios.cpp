#include "scenario/scenario.hpp"
#include "squeezebench_config.hpp"

#include <array>
#include <stdexcept>
#include <string>

namespace squeezebench {
namespace {

constexpr bool gpu_transfer_available =
    SQUEEZEBENCH_HAS_HIPCOMP != 0 || SQUEEZEBENCH_HAS_NVCOMP != 0;
constexpr std::string_view gpu_transfer_blocked_reason =
    gpu_transfer_available ? std::string_view{}
                           : std::string_view{"HIP or CUDA support is not enabled"};
constexpr bool gpu_compression_available = SQUEEZEBENCH_HAS_HIPCOMP != 0;
constexpr std::string_view gpu_compression_blocked_reason =
    gpu_compression_available
        ? std::string_view{}
        : std::string_view{"hipCOMP compression support is not enabled"};
constexpr bool shared_record_available =
    SQUEEZEBENCH_HAS_LZ4 != 0 &&
    (SQUEEZEBENCH_HAS_HIPCOMP != 0 || SQUEEZEBENCH_HAS_NVCOMP != 0);
constexpr std::string_view shared_record_blocked_reason =
    shared_record_available
        ? std::string_view{}
        : std::string_view{"LZ4 and either hipCOMP or nvCOMP support are required"};

constexpr std::array scenario_descriptors{
    ScenarioDescriptor{
        "in-memory-compress",
        "Compress a file preloaded into memory",
        true,
        {},
    },
    ScenarioDescriptor{
        "in-memory-decompress",
        "Decompress a file preloaded into memory",
        true,
        {},
    },
    ScenarioDescriptor{
        "in-memory-roundtrip",
        "Compress then decompress preloaded data and verify it",
        true,
        {},
    },
    ScenarioDescriptor{
        "gpu-buffer-to-host",
        "Load input into GPU memory during preparation, then copy it to host",
        gpu_transfer_available,
        gpu_transfer_blocked_reason,
    },
    ScenarioDescriptor{
        "gpu-buffer-compress-to-host",
        "Load input into GPU memory, then compress and copy it to host",
        gpu_compression_available,
        gpu_compression_blocked_reason,
    },
    ScenarioDescriptor{
        "compressed-host-cpu-decompress-to-gpu",
        "Decompress a compressed host buffer on CPU, then copy the full-size buffer to "
        "GPU",
        shared_record_available,
        shared_record_blocked_reason,
    },
    ScenarioDescriptor{
        "compressed-host-to-gpu-decompress",
        "Copy a compressed host buffer to GPU, then decompress it on GPU",
        shared_record_available,
        shared_record_blocked_reason,
    },
};

} // namespace

std::span<const ScenarioDescriptor> scenarios() {
    return scenario_descriptors;
}

const ScenarioDescriptor& find_scenario(std::string_view name) {
    for (const auto& scenario : scenario_descriptors) {
        if (scenario.name == name) {
            return scenario;
        }
    }
    throw std::invalid_argument("unknown scenario: " + std::string{name});
}

} // namespace squeezebench
