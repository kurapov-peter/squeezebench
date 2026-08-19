#pragma once

#include "codec.hpp"
#include "compressed_record.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

namespace squeezebench {

class NvcompLz4RecordDecompressor {
  public:
    explicit NvcompLz4RecordDecompressor(cudaStream_t stream, int device_id = 0);
    ~NvcompLz4RecordDecompressor();

    NvcompLz4RecordDecompressor(const NvcompLz4RecordDecompressor&) = delete;
    NvcompLz4RecordDecompressor& operator=(const NvcompLz4RecordDecompressor&) = delete;
    NvcompLz4RecordDecompressor(NvcompLz4RecordDecompressor&&) noexcept;
    NvcompLz4RecordDecompressor& operator=(NvcompLz4RecordDecompressor&&) noexcept;

    [[nodiscard]] std::size_t decompressed_size(CompressedRecordView record);
    CodecIterationResult decompress(CompressedRecordView record,
                                    OutputBuffer device_output);
    void upload(CompressedRecordView record);
    [[nodiscard]] std::size_t transfer_size() const noexcept;

  private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

} // namespace squeezebench
