#pragma once

#include <cuda_runtime_api.h>

#include <source_location>
#include <stdexcept>

namespace squeezebench {

class CudaError : public std::runtime_error {
  public:
    CudaError(cudaError_t error, std::source_location location);
    [[nodiscard]] cudaError_t error() const noexcept {
        return error_;
    }

  private:
    cudaError_t error_;
};

inline void
check_cuda(cudaError_t error,
           std::source_location location = std::source_location::current()) {
    if (error != cudaSuccess) {
        throw CudaError{error, location};
    }
}

} // namespace squeezebench
