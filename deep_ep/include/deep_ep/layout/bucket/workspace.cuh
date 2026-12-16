#pragma once

#include <deep_ep/layout/bucket/all_gather.cuh>
#include <deep_ep/layout/bucket/all_reduce.cuh>
#include <deep_ep/layout/common/barrier.cuh>
#include <deep_ep/layout/common/copy_engine.cuh>
#include <deep_ep/layout/bucket/chunk.cuh>
#include <deep_ep/layout/bucket/reduce_scatter.cuh>
#include <deep_ep/layout/bucket/ring_send_recv.cuh>
#include <deep_ep/layout/bucket/send_recv.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>

namespace deep_ep::layout {

struct alignas(kNumRDMAAlignmentBytes) BucketSignals {
    BarrierSignals barrier;
    CopyEngineSignals copy_engine;
    AllGatherSignals all_gather;
    ReduceScatterSignals reduce_scatter;
    AllReduceSignals all_reduce;
    RingSendRecvSignals ring_send_recv;
    SendRecvSignals send_recv;
};
EP_STATIC_ASSERT(sizeof(BucketSignals) * kNumMaxContexts <= kNumMaxSignalBytes, "Too many signals");

struct alignas(kNumRDMAAlignmentBytes) BucketWorkspace {
    BucketSignals signals[kNumMaxContexts];
};

// Place `ChunkStorage` at offset 0 of the relaxed-ordering data window, followed by user storage.
EP_STATIC_ASSERT(sizeof(ChunkStorage) % kNumAllocationAlignmentBytes == 0, "Invalid chunk storage alignment");

__forceinline__ __host__ __device__ void* get_bucket_storage_ptr(void* buffer) {
    return buffer != nullptr ? math::advance_ptr(buffer, sizeof(ChunkStorage)) : nullptr;
}

__forceinline__ __host__ __device__ ChunkStorage& get_bucket_chunk_storage(void* storage) {
    return *math::advance_ptr<ChunkStorage>(storage, -static_cast<int64_t>(sizeof(ChunkStorage)));
}

}  // namespace deep_ep::layout
