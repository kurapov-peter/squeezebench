#include "codec_registry.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace squeezebench {

CodecRegistry& CodecRegistry::instance() {
    static CodecRegistry registry;
    return registry;
}

bool CodecRegistry::register_codec(CodecRegistration registration) {
    const auto duplicate = std::ranges::find(
        registrations_, registration.descriptor, &CodecRegistration::descriptor);
    if (duplicate != registrations_.end()) {
        return false;
    }

    registrations_.push_back(std::move(registration));
    return true;
}

std::vector<CodecDescriptor> CodecRegistry::codecs() const {
    std::vector<CodecDescriptor> descriptors;
    descriptors.reserve(registrations_.size());
    std::ranges::transform(registrations_,
                           std::back_inserter(descriptors),
                           &CodecRegistration::descriptor);
    return descriptors;
}

std::unique_ptr<Compressor>
CodecRegistry::create_compressor(CodecDescriptor descriptor,
                                 const CodecConfiguration& configuration) const {
    const auto registration =
        std::ranges::find(registrations_, descriptor, &CodecRegistration::descriptor);
    if (registration == registrations_.end()) {
        throw std::invalid_argument("codec is not registered");
    }
    if (!registration->compressor) {
        throw std::invalid_argument("codec does not support compression");
    }
    return registration->compressor(configuration);
}

std::unique_ptr<Decompressor>
CodecRegistry::create_decompressor(CodecDescriptor descriptor,
                                   const CodecConfiguration& configuration) const {
    const auto registration =
        std::ranges::find(registrations_, descriptor, &CodecRegistration::descriptor);
    if (registration == registrations_.end()) {
        throw std::invalid_argument("codec is not registered");
    }
    if (!registration->decompressor) {
        throw std::invalid_argument("codec does not support decompression");
    }
    return registration->decompressor(configuration);
}

} // namespace squeezebench
