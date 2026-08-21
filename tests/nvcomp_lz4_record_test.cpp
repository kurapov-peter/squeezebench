#include "codecs/lz4_record.hpp"
#include "codecs/nvcomp_lz4_record.hpp"
#include "benchmark/cuda_resources.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace {

#define REQUIRE_CUDA_GPU()                                                             \
    do {                                                                               \
        int count = 0;                                                                 \
        const auto error = cudaGetDeviceCount(&count);                                 \
        if (error != cudaSuccess || count == 0) {                                      \
            if (std::getenv("SQUEEZEBENCH_REQUIRE_CUDA") != nullptr) {                 \
                FAIL() << "CUDA GPU required, cudaGetDeviceCount returned "            \
                       << cudaGetErrorString(error) << ", count=" << count;            \
            }                                                                          \
            GTEST_SKIP() << "No CUDA GPU is visible";                                  \
        }                                                                              \
    } while (false)

std::vector<std::byte> make_input() {
    std::vector<std::byte> input(squeezebench::default_chunk_size * 4 + 19);
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<std::byte>((index / 41) % 251);
    }
    return input;
}

TEST(NvcompLz4RecordDecompressor, DecompressesCpuBuiltRecord) {
    REQUIRE_CUDA_GPU();

    const auto input = make_input();
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::CudaStream stream;
    squeezebench::NvcompLz4RecordDecompressor decompressor{stream};
    const auto output_size = decompressor.decompressed_size(record.view());
    squeezebench::CudaDeviceBuffer device_output{output_size};

    const auto result = decompressor.decompress(
        record.view(), {device_output.data(), device_output.size()});

    EXPECT_EQ(result.bytes_written, input.size());
    EXPECT_GE(result.elapsed.count(), 0);
    std::vector<std::byte> output(output_size);
    squeezebench::check_cuda(cudaMemcpy(
        output.data(), device_output.data(), output.size(), cudaMemcpyDeviceToHost));
    EXPECT_EQ(output, input);
}

TEST(NvcompLz4RecordDecompressor, SupportsExplicitReupload) {
    REQUIRE_CUDA_GPU();

    const auto input = make_input();
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::CudaStream stream;
    squeezebench::NvcompLz4RecordDecompressor decompressor{stream};
    const auto output_size = decompressor.decompressed_size(record.view());
    squeezebench::CudaDeviceBuffer output{output_size};

    decompressor.upload(record.view());
    squeezebench::check_cuda(cudaStreamSynchronize(stream));
    EXPECT_NO_THROW(
        decompressor.decompress(record.view(), {output.data(), output.size()}));
}

TEST(NvcompLz4RecordDecompressor, RejectsSmallOutput) {
    REQUIRE_CUDA_GPU();

    const auto input = make_input();
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::CudaStream stream;
    squeezebench::NvcompLz4RecordDecompressor decompressor{stream};
    const auto output_size = decompressor.decompressed_size(record.view());
    squeezebench::CudaDeviceBuffer output{output_size - 1};

    EXPECT_THROW(decompressor.decompress(record.view(), {output.data(), output.size()}),
                 std::length_error);
}

} // namespace
