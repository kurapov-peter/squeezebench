# GPU-aided compression benchmarking

## Goals
The goal is to construct a benchmarking tool (named squeezebench) that can help answer the following questions with data (these are examples):
* Does it make sense to compress model weights before sending them to the gpu (with on-device decompression)?
* Which models can benefit from weights compression?
* How well does the optimizer state (during training) compress?
* Does it make sense to compress the GPU buffers for checkpoint-restore?
* How fast does the on-device decompression needs to be to justify compressed weigths?

## Scenarios the benchmark addresses & data collected
We want to assess multiple scenarios like, e.g.:
* Compressed weights are sent to an inference node, the host sends them over p2p dma to gpu as a single blob (e.g. fastsafetensors), gpu decompresses and moves tensors around;
* Uncompressed weigths are sent to an inference node, the host cpu compresses weights, sends them over p2p dma to gpu as a single blob, gpu decompresses and moves tensors around;
* Uncompressed weights are sent to an inference node, the host cpu compresses tensors one by one and mmaps them with direct_io (e.g., default vllm weight loader), a thread pool copies tensors to a staging buffer on gpu, gpu decompresses, moves tensors;
* A GPU job is being checkpointed, gpu compresses buffers, sends them to cpu. On restore, gpu decompresses;
* A GPU needs to share optimizer state with another gpu, gpu compresses the optimizer state and sends it, the reciever gpu decompresses;
and compare them to no-compression cases.

For each such scenario we want the benchmark to provide relevant data:
* compression ratio for concrete weights or optimizer state on real data for a specific lossless compression algorithm on both cpu and gpu.
* compression speed (performance: absolute time to compress and throughput) for concrete real data on both device types.
* decompression speed (perfrormance: absolute time to decompress and throughput) for concrete real data on both device types.
* real measured links throughput and latency cpu<->gpu, gpu<->gpu (e.g. fio).

The minimal version should include lz4, snappy, zlib, zstd, and nvcomp/hipcomp for the gpu side.

## Measument
The measuments need to be stable, reproducible, and use the right tools and precision:
* Proper system provisioning (performance mode, gpu frequency, pinned numa, current number of threads used).
* Flushed caches between runs.
* The right API used (steady clock, gpu-runtime API for timing compression/decompression kernels, no copying involved unless measuring link throughput).
* Runs variation on the iterations reported (sigmas).

The measument environment should match that of the real-case scenario:
* For inference/restore cold-start scenarios, no caches are expected to be warm.
* For checkpointing scenarios, buffers could have been touched.

## Benchmark infrastructure
The benchmark should allow for extension. These should be easy:
* Adding a new compression/decompression codec.
* Adding a new gpu vendor and/or gpu compression library.

The benchmark should be standalone -- no direct dependency on an inference framework. The applicability of the results is driven by the valid inputs.
MIT licence.

## Deliverable and acceptance
Accepted inputs: weights in forms of safetensors or GGUF, optimizer states in framework-specific formats (from PyTorch/JAX/TF) and general blobs of data that can be sampled from a gpu process for checkpointing (likely training or hpc).
The benchmark is built against the native target it runs on and discovers gpu libraries (nvcomp or hipcomp-core). The latter are optional.
