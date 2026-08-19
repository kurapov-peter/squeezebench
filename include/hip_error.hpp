#pragma once

#include <hip/hip_runtime.h>

#include <source_location>
#include <stdexcept>

namespace squeezebench {

class HipError : public std::runtime_error {
  public:
    HipError(hipError_t error, std::source_location location);

    [[nodiscard]] hipError_t error() const noexcept {
        return error_;
    }

  private:
    hipError_t error_;
};

inline void check_hip(hipError_t error,
                      std::source_location location = std::source_location::current()) {
    if (error != hipSuccess) {
        throw HipError{error, location};
    }
}

} // namespace squeezebench
