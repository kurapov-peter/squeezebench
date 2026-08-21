#include "codecs/hipcomp_lz4_record.hpp"
#include "codecs/lz4_record.hpp"
#include "benchmark/hip_resources.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

namespace {

bool gpu_available() {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

std::vector<std::byte> make_input() {
    std::vector<std::byte> input(squeezebench::default_chunk_size * 3 + 17);
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<std::byte>((index / 37) % 251);
    }
    return input;
}

TEST(HipcompLz4RecordDecompressor, DecompressesCpuBuiltRecord) {
    if (!gpu_available()) {
        GTEST_SKIP() << "No HIP GPU is visible";
    }

    const auto input = make_input();
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::HipStream stream;
    squeezebench::HipcompLz4RecordDecompressor decompressor{stream};

    const auto output_size = decompressor.decompressed_size(record.view());
    ASSERT_EQ(output_size, input.size());
    EXPECT_GE(decompressor.transfer_size(), record.payload().size());
    squeezebench::DeviceBuffer device_output{output_size};

    const auto result = decompressor.decompress(
        record.view(), {device_output.data(), device_output.size()});
    EXPECT_EQ(result.bytes_written, input.size());
    EXPECT_GE(result.elapsed.count(), 0);

    std::vector<std::byte> output(output_size);
    squeezebench::check_hip(hipMemcpy(
        output.data(), device_output.data(), output.size(), hipMemcpyDeviceToHost));
    EXPECT_EQ(output, input);
}

TEST(HipcompLz4RecordDecompressor, SupportsExplicitReupload) {
    if (!gpu_available()) {
        GTEST_SKIP() << "No HIP GPU is visible";
    }

    const auto input = make_input();
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::HipStream stream;
    squeezebench::HipcompLz4RecordDecompressor decompressor{stream};
    const auto output_size = decompressor.decompressed_size(record.view());
    squeezebench::DeviceBuffer output{output_size};

    decompressor.upload(record.view());
    squeezebench::check_hip(hipStreamSynchronize(stream));
    EXPECT_NO_THROW(
        decompressor.decompress(record.view(), {output.data(), output.size()}));
}

TEST(HipcompLz4RecordDecompressor, RejectsSmallOutput) {
    if (!gpu_available()) {
        GTEST_SKIP() << "No HIP GPU is visible";
    }

    const auto input = make_input();
    const auto record = squeezebench::Lz4RecordBuilder{}.build(input);
    squeezebench::HipStream stream;
    squeezebench::HipcompLz4RecordDecompressor decompressor{stream};
    const auto output_size = decompressor.decompressed_size(record.view());
    squeezebench::DeviceBuffer output{output_size - 1};

    EXPECT_THROW(decompressor.decompress(record.view(), {output.data(), output.size()}),
                 std::length_error);
}

} // namespace
