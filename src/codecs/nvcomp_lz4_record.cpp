#include "codecs/nvcomp_lz4_record.hpp"

#include "cuda_error.hpp"

#include <nvcomp/lz4.h>
#include <nvcomp/version.h>

#if NVCOMP_VER_MAJOR < 5
#error "SqueezeBench nvCOMP support requires nvCOMP 5 or newer"
#endif

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace squeezebench {
namespace {

class Allocation {
  public:
    explicit Allocation(std::size_t size) : size_{size} {
        check_cuda(cudaMalloc(&data_, std::max<std::size_t>(size, 1)));
    }
    ~Allocation() {
        static_cast<void>(cudaFree(data_));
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

void check_nvcomp(nvcompStatus_t status, const char* operation) {
    if (status != nvcompSuccess) {
        throw std::runtime_error(std::string{operation} + " failed with status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

void validate_record(CompressedRecordView record) {
    if (record.payload.empty() || record.chunks.empty() ||
        record.uncompressed_size == 0) {
        throw std::invalid_argument("compressed record must not be empty");
    }
    std::size_t output_offset = 0;
    for (const auto& chunk : record.chunks) {
        if (chunk.payload_offset % 4 != 0 || chunk.compressed_size == 0 ||
            chunk.output_size == 0 || chunk.payload_offset > record.payload.size() ||
            chunk.compressed_size > record.payload.size() - chunk.payload_offset ||
            chunk.output_offset != output_offset ||
            chunk.output_size >
                std::numeric_limits<std::size_t>::max() - output_offset) {
            throw std::invalid_argument("invalid compressed record layout");
        }
        output_offset += chunk.output_size;
    }
    if (output_offset != record.uncompressed_size) {
        throw std::invalid_argument("compressed record chunks do not cover the output");
    }
}

} // namespace

class NvcompLz4RecordDecompressor::Implementation {
  public:
    Implementation(cudaStream_t stream, int device_id)
        : stream_{stream}, device_id_{device_id} {
        check_cuda(cudaSetDevice(device_id_));
        check_cuda(cudaEventCreate(&start_));
        check_cuda(cudaEventCreate(&stop_));
    }

    ~Implementation() {
        static_cast<void>(cudaEventDestroy(stop_));
        static_cast<void>(cudaEventDestroy(start_));
    }

    std::size_t decompressed_size(CompressedRecordView record) {
        validate_record(record);
        prepared_payload_ = record.payload.data();
        prepared_payload_size_ = record.payload.size();
        prepared_chunks_ = record.chunks.data();
        prepared_chunk_count_ = record.chunks.size();
        output_size_ = record.uncompressed_size;

        payload_ = std::make_unique<Allocation>(record.payload.size());
        const auto pointer_bytes = record.chunks.size() * sizeof(void*);
        const auto size_bytes = record.chunks.size() * sizeof(std::size_t);
        input_ptrs_ = std::make_unique<Allocation>(pointer_bytes);
        output_ptrs_ = std::make_unique<Allocation>(pointer_bytes);
        compressed_sizes_ = std::make_unique<Allocation>(size_bytes);
        output_sizes_ = std::make_unique<Allocation>(size_bytes);
        actual_sizes_ = std::make_unique<Allocation>(size_bytes);
        statuses_ =
            std::make_unique<Allocation>(record.chunks.size() * sizeof(nvcompStatus_t));

        host_input_ptrs_.resize(record.chunks.size());
        host_output_ptrs_.resize(record.chunks.size());
        host_compressed_sizes_.resize(record.chunks.size());
        host_output_sizes_.resize(record.chunks.size());
        host_actual_sizes_.resize(record.chunks.size());
        host_statuses_.resize(record.chunks.size());
        max_output_chunk_size_ = 0;
        for (std::size_t index = 0; index < record.chunks.size(); ++index) {
            host_input_ptrs_[index] = static_cast<const std::byte*>(payload_->data()) +
                                      record.chunks[index].payload_offset;
            host_compressed_sizes_[index] = record.chunks[index].compressed_size;
            host_output_sizes_[index] = record.chunks[index].output_size;
            max_output_chunk_size_ =
                std::max(max_output_chunk_size_, host_output_sizes_[index]);
        }

        std::size_t temporary_size = 0;
        check_nvcomp(nvcompBatchedLZ4DecompressGetTempSizeAsync(record.chunks.size(),
                                                                max_output_chunk_size_,
                                                                decompression_options(),
                                                                &temporary_size,
                                                                output_size_),
                     "nvcompBatchedLZ4DecompressGetTempSizeAsync");
        temporary_ = std::make_unique<Allocation>(temporary_size);
        upload(record);
        check_cuda(cudaStreamSynchronize(stream_));
        return output_size_;
    }

    void upload(CompressedRecordView record) {
        if (!is_prepared_for(record)) {
            static_cast<void>(decompressed_size(record));
            return;
        }
        check_cuda(cudaMemcpyAsync(payload_->data(),
                                   record.payload.data(),
                                   record.payload.size(),
                                   cudaMemcpyHostToDevice,
                                   stream_));
        copy_to_device(*input_ptrs_, host_input_ptrs_);
        copy_to_device(*compressed_sizes_, host_compressed_sizes_);
        copy_to_device(*output_sizes_, host_output_sizes_);
    }

    CodecIterationResult decompress(CompressedRecordView record, OutputBuffer output) {
        if (!is_prepared_for(record)) {
            static_cast<void>(decompressed_size(record));
        }
        if (output.size() < output_size_) {
            throw std::length_error("nvCOMP record output buffer is too small");
        }
        for (std::size_t index = 0; index < record.chunks.size(); ++index) {
            host_output_ptrs_[index] =
                output.data() + record.chunks[index].output_offset;
        }
        copy_to_device(*output_ptrs_, host_output_ptrs_);

        check_cuda(cudaEventRecord(start_, stream_));
        check_nvcomp(nvcompBatchedLZ4DecompressAsync(
                         reinterpret_cast<const void* const*>(input_ptrs_->data()),
                         static_cast<const std::size_t*>(compressed_sizes_->data()),
                         static_cast<const std::size_t*>(output_sizes_->data()),
                         static_cast<std::size_t*>(actual_sizes_->data()),
                         record.chunks.size(),
                         temporary_->data(),
                         temporary_->size(),
                         static_cast<void* const*>(output_ptrs_->data()),
                         decompression_options(),
                         static_cast<nvcompStatus_t*>(statuses_->data()),
                         stream_),
                     "nvcompBatchedLZ4DecompressAsync");
        check_cuda(cudaEventRecord(stop_, stream_));
        check_cuda(cudaEventSynchronize(stop_));

        float milliseconds = 0;
        check_cuda(cudaEventElapsedTime(&milliseconds, start_, stop_));
        copy_to_host(host_actual_sizes_, *actual_sizes_);
        copy_to_host(host_statuses_, *statuses_);
        for (std::size_t index = 0; index < record.chunks.size(); ++index) {
            if (host_statuses_[index] != nvcompSuccess ||
                host_actual_sizes_[index] != record.chunks[index].output_size) {
                throw std::runtime_error(
                    "nvCOMP record decompression validation failed");
            }
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double, std::milli>{milliseconds});
        return {output_size_, elapsed};
    }

    std::size_t transfer_size() const noexcept {
        return prepared_payload_size_ +
               prepared_chunk_count_ * (sizeof(void*) + 2 * sizeof(std::size_t));
    }

  private:
    template <typename T>
    void copy_to_device(Allocation& destination, const std::vector<T>& source) {
        check_cuda(cudaMemcpyAsync(destination.data(),
                                   source.data(),
                                   source.size() * sizeof(T),
                                   cudaMemcpyHostToDevice,
                                   stream_));
    }

    template <typename T>
    void copy_to_host(std::vector<T>& destination, const Allocation& source) {
        check_cuda(cudaMemcpy(destination.data(),
                              source.data(),
                              destination.size() * sizeof(T),
                              cudaMemcpyDeviceToHost));
    }

    bool is_prepared_for(CompressedRecordView record) const {
        return prepared_payload_ == record.payload.data() &&
               prepared_payload_size_ == record.payload.size() &&
               prepared_chunks_ == record.chunks.data() &&
               prepared_chunk_count_ == record.chunks.size() &&
               output_size_ == record.uncompressed_size;
    }

    static nvcompBatchedLZ4DecompressOpts_t decompression_options() {
        auto options = nvcompBatchedLZ4DecompressDefaultOpts;
        options.data_type = NVCOMP_TYPE_UCHAR;
        return options;
    }

    cudaStream_t stream_;
    int device_id_;
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
    const std::byte* prepared_payload_ = nullptr;
    std::size_t prepared_payload_size_ = 0;
    const CompressedChunk* prepared_chunks_ = nullptr;
    std::size_t prepared_chunk_count_ = 0;
    std::size_t output_size_ = 0;
    std::size_t max_output_chunk_size_ = 0;
    std::unique_ptr<Allocation> payload_;
    std::unique_ptr<Allocation> input_ptrs_;
    std::unique_ptr<Allocation> output_ptrs_;
    std::unique_ptr<Allocation> compressed_sizes_;
    std::unique_ptr<Allocation> output_sizes_;
    std::unique_ptr<Allocation> actual_sizes_;
    std::unique_ptr<Allocation> statuses_;
    std::unique_ptr<Allocation> temporary_;
    std::vector<const void*> host_input_ptrs_;
    std::vector<void*> host_output_ptrs_;
    std::vector<std::size_t> host_compressed_sizes_;
    std::vector<std::size_t> host_output_sizes_;
    std::vector<std::size_t> host_actual_sizes_;
    std::vector<nvcompStatus_t> host_statuses_;
};

NvcompLz4RecordDecompressor::NvcompLz4RecordDecompressor(cudaStream_t stream,
                                                         int device_id)
    : implementation_{std::make_unique<Implementation>(stream, device_id)} {}

NvcompLz4RecordDecompressor::~NvcompLz4RecordDecompressor() = default;
NvcompLz4RecordDecompressor::NvcompLz4RecordDecompressor(
    NvcompLz4RecordDecompressor&&) noexcept = default;
NvcompLz4RecordDecompressor& NvcompLz4RecordDecompressor::operator=(
    NvcompLz4RecordDecompressor&&) noexcept = default;

std::size_t
NvcompLz4RecordDecompressor::decompressed_size(CompressedRecordView record) {
    return implementation_->decompressed_size(record);
}

CodecIterationResult
NvcompLz4RecordDecompressor::decompress(CompressedRecordView record,
                                        OutputBuffer device_output) {
    return implementation_->decompress(record, device_output);
}

void NvcompLz4RecordDecompressor::upload(CompressedRecordView record) {
    implementation_->upload(record);
}

std::size_t NvcompLz4RecordDecompressor::transfer_size() const noexcept {
    return implementation_->transfer_size();
}

} // namespace squeezebench
