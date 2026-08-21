#include "benchmark/input.hpp"

#include <fstream>
#include <stdexcept>

namespace squeezebench {

std::vector<std::byte> read_input_file(const std::string& path) {
    std::ifstream input{path, std::ios::binary | std::ios::ate};
    if (!input) {
        throw std::runtime_error("cannot open input file: " + path);
    }
    const auto end = input.tellg();
    if (end <= 0) {
        throw std::runtime_error("input file is empty: " + path);
    }
    std::vector<std::byte> data(static_cast<std::size_t>(end));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(end));
    if (!input) {
        throw std::runtime_error("cannot read input file: " + path);
    }
    return data;
}

} // namespace squeezebench
