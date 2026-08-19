#pragma once

#include <omp.h>

#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace squeezebench {

class OpenMpExecutor {
  public:
    // Zero requests the maximum team size permitted by the OpenMP runtime.
    explicit OpenMpExecutor(std::size_t requested_workers = 0) {
        const auto requested = requested_workers == 0
                                   ? static_cast<std::size_t>(omp_get_max_threads())
                                   : requested_workers;
        if (requested == 0 ||
            requested > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid OpenMP worker count");
        }

        omp_set_dynamic(0);
#pragma omp parallel num_threads(static_cast<int>(requested))
        {
#pragma omp single
            workers_ = static_cast<std::size_t>(omp_get_num_threads());
        }
        assert(workers_ > 0 && "OpenMP created an empty worker team");
    }

    [[nodiscard]] std::size_t worker_count() const noexcept {
        return workers_;
    }

    template <typename Function>
    void for_each(std::size_t count, Function&& function) const {
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(workers_))
        for (std::size_t index = 0; index < count; ++index) {
            function(index, static_cast<std::size_t>(omp_get_thread_num()));
        }
    }

  private:
    std::size_t workers_ = 0;
};

} // namespace squeezebench
