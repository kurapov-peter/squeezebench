#pragma once

#include "benchmark/runner.hpp"
#include "executors/openmp_executor.hpp"

#include <cstddef>
#include <memory>
#include <string_view>

namespace squeezebench {

class CacheProvisioner {
  public:
    virtual ~CacheProvisioner() = default;
    virtual void provision() = 0;
    [[nodiscard]] virtual std::size_t eviction_bytes() const = 0;
    [[nodiscard]] virtual std::string_view description() const = 0;
};

std::unique_ptr<CacheProvisioner>
make_cpu_cache_provisioner(CacheState state, const OpenMpExecutor& executor);

} // namespace squeezebench
