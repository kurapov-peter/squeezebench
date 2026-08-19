#include "cuda_error.hpp"

#include <sstream>

namespace squeezebench {
namespace {

std::string make_message(cudaError_t error, std::source_location location) {
    std::ostringstream message;
    message << location.file_name() << ':' << location.line() << " in "
            << location.function_name() << ": CUDA error " << static_cast<int>(error)
            << ": " << cudaGetErrorString(error);
    return message.str();
}

} // namespace

CudaError::CudaError(cudaError_t error, std::source_location location)
    : std::runtime_error{make_message(error, location)}, error_{error} {}

} // namespace squeezebench
