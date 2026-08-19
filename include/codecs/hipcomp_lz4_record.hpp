#pragma once

#include "codec.hpp"
#include "compressed_record.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <memory>

namespace squeezebench {

class HipcompLz4RecordDecompressor {
  public:
    explicit HipcompLz4RecordDecompressor(hipStream_t stream, int device_id = 0);
    ~HipcompLz4RecordDecompressor();

    HipcompLz4RecordDecompressor(const HipcompLz4RecordDecompressor&) = delete;
    HipcompLz4RecordDecompressor&
    operator=(const HipcompLz4RecordDecompressor&) = delete;
    HipcompLz4RecordDecompressor(HipcompLz4RecordDecompressor&&) noexcept;
    HipcompLz4RecordDecompressor& operator=(HipcompLz4RecordDecompressor&&) noexcept;

    [[nodiscard]] std::size_t decompressed_size(CompressedRecordView record);
    CodecIterationResult decompress(CompressedRecordView record,
                                    OutputBuffer device_output);

    // Reuploads a prepared record payload. This is separate from decompression
    // so scenarios can place the transfer inside their own timing boundary.
    void upload(CompressedRecordView record);

    [[nodiscard]] std::size_t transfer_size() const noexcept;

  private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

} // namespace squeezebench
