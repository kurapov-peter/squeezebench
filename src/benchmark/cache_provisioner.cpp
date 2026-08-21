#include "benchmark/cache_provisioner.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace squeezebench {
namespace {

std::size_t parse_cache_size(const std::string& value) {
    if (value.empty()) {
        return 0;
    }
    std::size_t multiplier = 1;
    if (value.back() == 'K') {
        multiplier = 1024;
    } else if (value.back() == 'M') {
        multiplier = 1024 * 1024;
    }
    try {
        return std::stoull(value) * multiplier;
    } catch (...) {
        return 0;
    }
}

std::size_t last_level_cache_size() {
    namespace fs = std::filesystem;
    const fs::path root{"/sys/devices/system/cpu/cpu0/cache"};
    std::size_t largest = 0;
    std::error_code error;
    for (const auto& entry : fs::directory_iterator(root, error)) {
        if (error || !entry.is_directory()) {
            continue;
        }
        std::ifstream type_file{entry.path() / "type"};
        std::ifstream size_file{entry.path() / "size"};
        std::string type;
        std::string size;
        type_file >> type;
        size_file >> size;
        if (type == "Data" || type == "Unified") {
            largest = std::max(largest, parse_cache_size(size));
        }
    }
    return largest;
}

class CpuCacheProvisioner final : public CacheProvisioner {
  public:
    CpuCacheProvisioner(CacheState state, const OpenMpExecutor& executor)
        : executor_{executor}, cold_{state == CacheState::cold} {
        if (cold_) {
            const auto minimum = std::size_t{64} * 1024 * 1024;
            eviction_.resize(std::max(minimum, last_level_cache_size() * 2));
        }
    }

    void provision() override {
        if (!cold_) {
            return;
        }
        const auto lines = eviction_.size() / 64;
        std::vector<unsigned long long> checksums(executor_.worker_count());
        executor_.for_each(lines, [&](std::size_t line, std::size_t worker) {
            const auto offset = line * 64;
            const auto value = static_cast<unsigned char>(
                std::to_integer<unsigned char>(eviction_[offset]) + 1);
            eviction_[offset] = static_cast<std::byte>(value);
            checksums[worker] += value;
        });
        unsigned long long checksum = 0;
        for (const auto partial : checksums) {
            checksum += partial;
        }
        sink_ = sink_ ^ checksum;
    }

    std::size_t eviction_bytes() const override {
        return eviction_.size();
    }
    std::string_view description() const override {
        return cold_ ? "LLC eviction buffer touched before each operation"
                     : "warm-up operations; no explicit eviction";
    }

  private:
    const OpenMpExecutor& executor_;
    bool cold_;
    std::vector<std::byte> eviction_;
    static inline volatile std::uint64_t sink_ = 0;
};

} // namespace

std::unique_ptr<CacheProvisioner>
make_cpu_cache_provisioner(CacheState state, const OpenMpExecutor& executor) {
    return std::make_unique<CpuCacheProvisioner>(state, executor);
}

} // namespace squeezebench
