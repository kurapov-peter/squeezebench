#include "codec_registry.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>

namespace {

class CpuCodec final : public squeezebench::Compressor {
  public:
    static squeezebench::CodecDescriptor descriptor() {
        return {"test-codec", squeezebench::Device::cpu};
    }

    std::size_t max_compressed_size(std::size_t input_size) override {
        return input_size;
    }

    squeezebench::CodecIterationResult compress(squeezebench::InputBuffer,
                                                squeezebench::OutputBuffer) override {
        return {0, std::chrono::nanoseconds{0}};
    }
};

class GpuCodec final : public squeezebench::Decompressor {
  public:
    static squeezebench::CodecDescriptor descriptor() {
        return {"test-codec", squeezebench::Device::gpu};
    }

    std::size_t decompressed_size(squeezebench::InputBuffer input) override {
        return input.size();
    }

    squeezebench::CodecIterationResult decompress(squeezebench::InputBuffer,
                                                  squeezebench::OutputBuffer) override {
        return {0, std::chrono::nanoseconds{0}};
    }
};

SQUEEZEBENCH_REGISTER_CODEC(CpuCodec,
                            [](const squeezebench::CodecConfiguration&)
                                -> std::unique_ptr<squeezebench::Compressor> {
                                return std::make_unique<CpuCodec>();
                            })
SQUEEZEBENCH_REGISTER_CODEC(GpuCodec,
                            squeezebench::CompressorFactory{},
                            [](const squeezebench::CodecConfiguration&)
                                -> std::unique_ptr<squeezebench::Decompressor> {
                                return std::make_unique<GpuCodec>();
                            })

bool contains(const std::vector<squeezebench::CodecDescriptor>& codecs,
              squeezebench::CodecDescriptor descriptor) {
    return std::ranges::find(codecs, descriptor) != codecs.end();
}

} // namespace

TEST(CodecRegistry, DiscoversAndCreatesDirectionalCodecs) {
    const auto codecs = squeezebench::CodecRegistry::instance().codecs();

    EXPECT_TRUE(contains(codecs, CpuCodec::descriptor()));
    EXPECT_TRUE(contains(codecs, GpuCodec::descriptor()));

    auto compressor = squeezebench::CodecRegistry::instance().create_compressor(
        CpuCodec::descriptor(), squeezebench::CpuCodecConfiguration{});
    auto decompressor = squeezebench::CodecRegistry::instance().create_decompressor(
        GpuCodec::descriptor(), squeezebench::GpuCodecConfiguration{});
    EXPECT_EQ(compressor->max_compressed_size(42), 42);
    EXPECT_EQ(compressor->compress({}, {}).bytes_written, 0);
    EXPECT_EQ(decompressor->decompressed_size({}), 0);
    EXPECT_EQ(decompressor->decompress({}, {}).bytes_written, 0);
}

TEST(CodecRegistry, RejectsUnsupportedDirection) {
    EXPECT_THROW(
        static_cast<void>(squeezebench::CodecRegistry::instance().create_decompressor(
            CpuCodec::descriptor(), squeezebench::CpuCodecConfiguration{})),
        std::invalid_argument);
}

TEST(CodecRegistry, RejectsDuplicateDescriptor) {
    const auto size_before = squeezebench::CodecRegistry::instance().codecs().size();
    const squeezebench::CodecRegistrar duplicate{
        CpuCodec::descriptor(),
        [](const squeezebench::CodecConfiguration&)
            -> std::unique_ptr<squeezebench::Compressor> {
            return std::make_unique<CpuCodec>();
        }};
    EXPECT_FALSE(duplicate.registered());
    EXPECT_EQ(squeezebench::CodecRegistry::instance().codecs().size(), size_before);
}

TEST(CodecRegistry, RejectsMissingCodec) {
    EXPECT_THROW(
        static_cast<void>(squeezebench::CodecRegistry::instance().create_compressor(
            {"missing", squeezebench::Device::cpu},
            squeezebench::CpuCodecConfiguration{})),
        std::invalid_argument);
}
