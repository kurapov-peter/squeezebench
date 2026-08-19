#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace squeezebench {

std::vector<std::byte> read_input_file(const std::string& path);

} // namespace squeezebench
