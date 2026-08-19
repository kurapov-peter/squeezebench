#pragma once

#include "codec.hpp"

#include <functional>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace squeezebench {

struct CpuCodecConfiguration {
    std::size_t chunk_size = default_chunk_size;
    std::size_t worker_count = 0;
};

struct NativeStream {
    void* handle = nullptr;
};

struct GpuCodecConfiguration {
    std::size_t chunk_size = default_chunk_size;
    int device_id = 0;
    NativeStream stream;
};

using CodecConfiguration = std::variant<CpuCodecConfiguration, GpuCodecConfiguration>;
using CompressorFactory =
    std::function<std::unique_ptr<Compressor>(const CodecConfiguration&)>;
using DecompressorFactory =
    std::function<std::unique_ptr<Decompressor>(const CodecConfiguration&)>;

struct CodecRegistration {
    CodecDescriptor descriptor;
    CompressorFactory compressor;
    DecompressorFactory decompressor;
};

class CodecRegistry {
  public:
    static CodecRegistry& instance();

    bool register_codec(CodecRegistration registration);
    [[nodiscard]] std::vector<CodecDescriptor> codecs() const;
    [[nodiscard]] std::unique_ptr<Compressor>
    create_compressor(CodecDescriptor descriptor,
                      const CodecConfiguration& configuration) const;
    [[nodiscard]] std::unique_ptr<Decompressor>
    create_decompressor(CodecDescriptor descriptor,
                        const CodecConfiguration& configuration) const;

  private:
    std::vector<CodecRegistration> registrations_;
};

class CodecRegistrar {
  public:
    explicit CodecRegistrar(CodecDescriptor descriptor,
                            CompressorFactory compressor = {},
                            DecompressorFactory decompressor = {})
        : registered_{CodecRegistry::instance().register_codec(
              {descriptor, std::move(compressor), std::move(decompressor)})} {}

    [[nodiscard]] bool registered() const noexcept {
        return registered_;
    }

  private:
    bool registered_;
};

} // namespace squeezebench

#define SQUEEZEBENCH_DETAIL_CONCAT_IMPL(left, right) left##right
#define SQUEEZEBENCH_DETAIL_CONCAT(left, right)                                        \
    SQUEEZEBENCH_DETAIL_CONCAT_IMPL(left, right)

// Put this in a codec's implementation file. The codec is registered only when
// that file is part of the configured build and loaded into the process.
#define SQUEEZEBENCH_REGISTER_CODEC(codec_type, ...)                                   \
    namespace {                                                                        \
    [[maybe_unused]] const ::squeezebench::CodecRegistrar                              \
        SQUEEZEBENCH_DETAIL_CONCAT(squeezebench_codec_registrar_,                      \
                                   __LINE__){codec_type::descriptor(), __VA_ARGS__};   \
    }
