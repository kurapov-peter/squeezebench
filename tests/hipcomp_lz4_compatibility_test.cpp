#include "benchmark/hip_resources.hpp"

#include <gtest/gtest.h>

#include <hipcomp/lz4.h>
#include <lz4.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <ranges>
#include <vector>

namespace {

using squeezebench::check_hip;
using squeezebench::HipStream;

class Allocation {
  public:
    explicit Allocation(std::size_t size) : size_{size} {
        check_hip(hipMalloc(&data_, size));
    }
    ~Allocation() {
        static_cast<void>(hipFree(data_));
    }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    void* data() {
        return data_;
    }
    const void* data() const {
        return data_;
    }
    std::size_t size() const {
        return size_;
    }

  private:
    void* data_{};
    std::size_t size_;
};

template <typename T> class ManagedArray {
  public:
    explicit ManagedArray(std::size_t count) : count_{count} {
        check_hip(hipMallocManaged(&data_, count * sizeof(T)));
    }
    ~ManagedArray() {
        static_cast<void>(hipFree(data_));
    }
    T& operator[](std::size_t index) {
        return data_[index];
    }
    const T& operator[](std::size_t index) const {
        return data_[index];
    }
    T* data() {
        return data_;
    }
    std::size_t size() const {
        return count_;
    }

  private:
    T* data_{};
    std::size_t count_;
};

bool gpu_available() {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

std::vector<std::vector<std::uint8_t>> make_inputs() {
    const std::vector<std::size_t> sizes{
        32 * 1024, 64 * 1024, 64 * 1024 + 1, 128 * 1024 - 1};
    std::vector<std::vector<std::uint8_t>> inputs;
    std::mt19937 generator{0x5eed};
    for (std::size_t index = 0; index < sizes.size(); ++index) {
        std::vector<std::uint8_t> input(sizes[index]);
        if (index % 2 == 0) {
            for (std::size_t byte = 0; byte < input.size(); ++byte) {
                input[byte] = static_cast<std::uint8_t>((byte / 64) % 251);
            }
        } else {
            std::generate(input.begin(), input.end(), [&] {
                return static_cast<std::uint8_t>(generator());
            });
        }
        inputs.push_back(std::move(input));
    }
    return inputs;
}

hipcompBatchedLZ4Opts_t options() {
    return hipcompBatchedLZ4Opts_t{HIPCOMP_TYPE_UCHAR};
}

TEST(HipcompLz4Compatibility, DecompressesLiblz4RawBlocks) {
    if (!gpu_available()) {
        GTEST_SKIP() << "No HIP GPU is visible";
    }

    const auto inputs = make_inputs();
    const auto count = inputs.size();
    HipStream stream;
    std::vector<std::vector<std::uint8_t>> compressed(count);
    std::vector<std::unique_ptr<Allocation>> device_compressed;
    std::vector<std::unique_ptr<Allocation>> device_output;
    ManagedArray<const void*> compressed_ptrs{count};
    ManagedArray<void*> output_ptrs{count};
    ManagedArray<std::size_t> compressed_sizes{count};
    ManagedArray<std::size_t> output_capacities{count};
    ManagedArray<std::size_t> actual_sizes{count};
    ManagedArray<hipcompStatus_t> statuses{count};

    std::size_t max_output_size = 0;
    for (std::size_t index = 0; index < count; ++index) {
        compressed[index].resize(LZ4_compressBound(inputs[index].size()));
        const auto size =
            LZ4_compress_default(reinterpret_cast<const char*>(inputs[index].data()),
                                 reinterpret_cast<char*>(compressed[index].data()),
                                 inputs[index].size(),
                                 compressed[index].size());
        ASSERT_GT(size, 0);
        compressed[index].resize(static_cast<std::size_t>(size));

        device_compressed.push_back(
            std::make_unique<Allocation>(compressed[index].size()));
        device_output.push_back(std::make_unique<Allocation>(inputs[index].size()));
        check_hip(hipMemcpyAsync(device_compressed.back()->data(),
                                 compressed[index].data(),
                                 compressed[index].size(),
                                 hipMemcpyHostToDevice,
                                 stream));
        compressed_ptrs[index] = device_compressed.back()->data();
        output_ptrs[index] = device_output.back()->data();
        compressed_sizes[index] = compressed[index].size();
        output_capacities[index] = inputs[index].size();
        statuses[index] = hipcompErrorInternal;
        max_output_size = std::max(max_output_size, inputs[index].size());
    }

    std::size_t temporary_size = 0;
    ASSERT_EQ(
        hipcompBatchedLZ4DecompressGetTempSize(count, max_output_size, &temporary_size),
        hipcompSuccess);
    Allocation temporary{std::max<std::size_t>(temporary_size, 1)};
    ASSERT_EQ(hipcompBatchedLZ4DecompressAsync(compressed_ptrs.data(),
                                               compressed_sizes.data(),
                                               output_capacities.data(),
                                               actual_sizes.data(),
                                               count,
                                               temporary.data(),
                                               temporary_size,
                                               output_ptrs.data(),
                                               statuses.data(),
                                               stream),
              hipcompSuccess);
    check_hip(hipStreamSynchronize(stream));

    for (std::size_t index = 0; index < count; ++index) {
        EXPECT_EQ(statuses[index], hipcompSuccess) << "chunk " << index;
        EXPECT_EQ(actual_sizes[index], inputs[index].size()) << "chunk " << index;
        std::vector<std::uint8_t> output(inputs[index].size());
        check_hip(hipMemcpy(output.data(),
                            device_output[index]->data(),
                            output.size(),
                            hipMemcpyDeviceToHost));
        EXPECT_EQ(output, inputs[index]) << "chunk " << index;
    }
}

TEST(HipcompLz4Compatibility, Liblz4DecompressesHipcompRawBlocks) {
    if (!gpu_available()) {
        GTEST_SKIP() << "No HIP GPU is visible";
    }

    const auto inputs = make_inputs();
    const auto count = inputs.size();
    const auto max_input_size = std::ranges::max(
        inputs | std::views::transform([](const auto& input) { return input.size(); }));
    HipStream stream;
    std::size_t temporary_size = 0;
    std::size_t maximum_compressed_size = 0;
    ASSERT_EQ(hipcompBatchedLZ4CompressGetTempSize(
                  count, max_input_size, options(), &temporary_size),
              hipcompSuccess);
    ASSERT_EQ(hipcompBatchedLZ4CompressGetMaxOutputChunkSize(
                  max_input_size, options(), &maximum_compressed_size),
              hipcompSuccess);

    std::vector<std::unique_ptr<Allocation>> device_input;
    std::vector<std::unique_ptr<Allocation>> device_compressed;
    ManagedArray<const void*> input_ptrs{count};
    ManagedArray<void*> compressed_ptrs{count};
    ManagedArray<std::size_t> input_sizes{count};
    ManagedArray<std::size_t> compressed_sizes{count};
    for (std::size_t index = 0; index < count; ++index) {
        device_input.push_back(std::make_unique<Allocation>(inputs[index].size()));
        device_compressed.push_back(
            std::make_unique<Allocation>(maximum_compressed_size));
        check_hip(hipMemcpyAsync(device_input.back()->data(),
                                 inputs[index].data(),
                                 inputs[index].size(),
                                 hipMemcpyHostToDevice,
                                 stream));
        input_ptrs[index] = device_input.back()->data();
        compressed_ptrs[index] = device_compressed.back()->data();
        input_sizes[index] = inputs[index].size();
    }

    Allocation temporary{std::max<std::size_t>(temporary_size, 1)};
    ASSERT_EQ(hipcompBatchedLZ4CompressAsync(input_ptrs.data(),
                                             input_sizes.data(),
                                             max_input_size,
                                             count,
                                             temporary.data(),
                                             temporary_size,
                                             compressed_ptrs.data(),
                                             compressed_sizes.data(),
                                             options(),
                                             stream),
              hipcompSuccess);
    check_hip(hipStreamSynchronize(stream));

    for (std::size_t index = 0; index < count; ++index) {
        ASSERT_GT(compressed_sizes[index], 0) << "chunk " << index;
        std::vector<std::uint8_t> compressed(compressed_sizes[index]);
        check_hip(hipMemcpy(compressed.data(),
                            device_compressed[index]->data(),
                            compressed.size(),
                            hipMemcpyDeviceToHost));
        std::vector<std::uint8_t> output(inputs[index].size());
        const auto size =
            LZ4_decompress_safe(reinterpret_cast<const char*>(compressed.data()),
                                reinterpret_cast<char*>(output.data()),
                                compressed.size(),
                                output.size());
        ASSERT_EQ(size, static_cast<int>(inputs[index].size())) << "chunk " << index;
        EXPECT_EQ(output, inputs[index]) << "chunk " << index;
    }
}

} // namespace
