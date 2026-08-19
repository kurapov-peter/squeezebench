#include "hip_error.hpp"

#include <sstream>

namespace squeezebench {
namespace {

std::string make_message(hipError_t error, std::source_location location) {
    std::ostringstream message;
    message << location.file_name() << ':' << location.line() << " in "
            << location.function_name() << ": HIP error " << static_cast<int>(error)
            << ": " << hipGetErrorString(error);
    return message.str();
}

} // namespace

HipError::HipError(hipError_t error, std::source_location location)
    : std::runtime_error{make_message(error, location)}, error_{error} {}

} // namespace squeezebench
