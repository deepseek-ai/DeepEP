#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>

#include <deep_ep/impls/ep/combine_utils.cuh>
#include <deep_ep/impls/ep/combine_sentinel_register.cuh>


namespace deep_ep::ep {

template <bool kUseSentinelCombine, bool kUseExpandedLayout, bool kAllowMultipleReduction,
          int kNumSMs, int kNumWarps,
          // TODO: merge these two variables into one (ensure the whole file does not contain "scaleup")
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int64_t kNumTimeoutCycles,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16),
          int kNumRanks = kNumScaleoutRanks == 1 ? kNumScaleupRanks : kNumScaleoutRanks,
          bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>()>
__device__ __forceinline__ void
combine_sentinel_reduce_epilogue(nv_bfloat16* combined_x,
                             float* combined_topk_weights,
                             topk_idx_t* combined_topk_idx,
                             void* recv_buffer,
                             void* bias_0, void* bias_1,
                             const int num_combined_tokens,
                             const int scaleout_rank_idx, const int scaleup_rank_idx) {
    constexpr int kNumExpertsPerScaleout = kNumExperts / kNumScaleoutRanks;
    constexpr int kNumExpertsPerRank = kNumExperts / (kNumScaleupRanks * kNumScaleoutRanks);
    EP_STATIC_ASSERT(kNumExperts % (kNumScaleupRanks * kNumScaleoutRanks) == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(not kUseSentinelCombine or (kNumScaleoutRanks == 1 and not kUseExpandedLayout),
                     "Payload Sentinel combine requires a single NVLink domain and unexpanded input");

    // Tiny batches retain cooperative source polling: register-only input
    // staging helps throughput but does not shorten their producer-bound span.
    if constexpr (kUseSentinelCombine and kNumMaxTokensPerRank >= 16 and
                  kNumTokensInLayout <= 8 and kNumWarps <= 16) {
        constexpr bool kDirectRegisterStore = kNumMaxTokensPerRank >= 256;
        constexpr int kRegisterSliceHidden = kDirectRegisterStore ? 512 : 256;
        combine_sentinel_register_epilogue<kRegisterSliceHidden, kDirectRegisterStore,
            kNumSMs, kNumWarps, kNumScaleupRanks,
            kHidden, kNumMaxTokensPerRank, kNumExperts, kNumTopk, kAllowMultipleReduction, kNumTimeoutCycles>(
            combined_x, combined_topk_weights, combined_topk_idx, recv_buffer,
            bias_0, bias_1, num_combined_tokens, scaleup_rank_idx);
        return;
    }

    // Divide long tokens into independent hidden slices. Small batches then
    // have enough work to use multiple SMs for each token. The ordinary path
    // retains its original one-warp-per-token layout.
    constexpr int kNumHiddenSlices = []() constexpr {
        if constexpr (not kUseSentinelCombine)
            return 1;
        constexpr int min_slices = kHidden % 1024 == 0 ? 4 : 1;
        for (int n = kHidden / 256; n >= min_slices; --n)
            if (kHidden % (n * 256) == 0 and n * kNumMaxTokensPerRank <= kNumSMs * 3)
                return n;
        return min_slices;
    }();
    constexpr int kSliceHidden = kHidden / kNumHiddenSlices;
    constexpr int kNumSliceBytes = kSliceHidden * sizeof(nv_bfloat16);
    EP_STATIC_ASSERT(kSliceHidden % 256 == 0, "Invalid Sentinel hidden slice");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    constexpr int kNumSentinelSourceWarps = kNumTokensInLayout < 4 ? kNumTokensInLayout : 4;
    constexpr int kNumSentinelGroupWarps = kNumSentinelSourceWarps + 1;
    constexpr int kNumSentinelStorageSlots = kNumTokensInLayout + 1;
    constexpr int kNumGroupsByWarps = kNumWarps / kNumSentinelGroupWarps;
    constexpr int kNumGroupsByMemory = kNumWarps * kNumHiddenBytes / (kNumSentinelStorageSlots * kNumSliceBytes);
    constexpr int kNumGroupsByResources = kNumGroupsByWarps < kNumGroupsByMemory ? kNumGroupsByWarps : kNumGroupsByMemory;
    // Named barrier 0 is reserved for full-CTA synchronization.
    constexpr int kNumSentinelGroups = kNumGroupsByResources < 15 ? kNumGroupsByResources : 15;
    EP_STATIC_ASSERT(not kUseSentinelCombine or kNumSentinelGroups > 0,
                     "Insufficient warps for cooperative Sentinel reduction");
    const auto sentinel_group_idx = warp_idx / kNumSentinelGroupWarps;
    const auto sentinel_warp_idx = warp_idx % kNumSentinelGroupWarps;
    const auto logical_worker_idx =
        kUseSentinelCombine ? sentinel_group_idx : warp_idx;
    const auto num_logical_workers =
        kUseSentinelCombine ? kNumSentinelGroups : kNumWarps;
    const auto global_worker_idx =
        logical_worker_idx * kNumSMs + sm_idx;
    const bool is_output_warp =
        not kUseSentinelCombine or sentinel_warp_idx == 0;

    // Load buffers from scale-out or scale-up ranks
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto comm_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto comm_buffer = layout::BufferLayout<false>(
        comm_token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, recv_buffer);

    // Store buffers
    const auto output_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto output_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, combined_x);
    const auto smem_token_layout = layout::TokenLayout(kNumSliceBytes, 0, 0, false);
    const auto smem_buffer = layout::BufferLayout<false>(
        smem_token_layout,
        kUseSentinelCombine ? kNumSentinelGroups * kNumSentinelStorageSlots : kNumWarps,
        1, smem);
    const auto output_smem_idx = kUseSentinelCombine ?
        sentinel_group_idx * kNumSentinelStorageSlots + kNumTokensInLayout : warp_idx;
    const auto tma_buffer = smem_buffer.get_rank_buffer(output_smem_idx).get_token_buffer(0);

    // Bias layout
    const auto bias_0_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, bias_0);
    const auto bias_1_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, bias_1);

    // Will block until the main combine kernel has finished and all data are visible
    // NOTES: PDL is used, please do not use `__ldg`
    cudaGridDependencySynchronize();
    if constexpr (kUseSentinelCombine) {
        if (warp_idx >= kNumSentinelGroups * kNumSentinelGroupWarps)
            return;
    }

    // Read from buffers and do reduction
    for (int work_idx = global_worker_idx; work_idx < num_combined_tokens * kNumHiddenSlices;
         work_idx += num_logical_workers * kNumSMs) {
        const int token_idx = work_idx / kNumHiddenSlices;
        const int hidden_slice = work_idx % kNumHiddenSlices;
        const int hidden_byte_offset = hidden_slice * kNumSliceBytes;
        // Preprocess all indices
        int stored_dst_rank_idx = -1, stored_dst_expert_idx = -1;
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        if (lane_idx < kNumTopk) {
            stored_dst_expert_idx = static_cast<int>(combined_topk_idx[token_idx * kNumTopk + lane_idx]);
            stored_dst_rank_idx = stored_dst_expert_idx >= 0 ?
                stored_dst_expert_idx / (kNumScaleoutRanks == 1 ? kNumExpertsPerRank : kNumExpertsPerScaleout) : -1;
        }
        __syncwarp();

        // Sort valid top-k indices to front
        const auto [should_deduplicate, deduplicate_key] = [&]() -> std::pair<bool, int> {
            if constexpr (kUseExpandedLayout and not kAllowMultipleReduction) {
                // Activations are never reduced before
                return {false, 0};
            } else if constexpr (kNumScaleoutRanks != 1 and not kUseExpandedLayout and not kAllowMultipleReduction) {
                // Hybrid mode without expanded layout and multiple reduction. Should deduplicate on a per-rank basis
                return {true, stored_dst_expert_idx >= 0 ? stored_dst_expert_idx / kNumExpertsPerRank : -1};
            } else {
                // Should deduplicate on a per-rank (for non-hybrid mode) or a per-scale-rank (for hybrid mode) basis
                return {true, stored_dst_rank_idx};
            }
        }();
        auto reduce_valid_mask = should_deduplicate ?
            ptx::gather(ptx::deduplicate(deduplicate_key, lane_idx) and stored_dst_rank_idx >= 0) :
            ptx::gather(stored_dst_rank_idx >= 0);
        int topk_slot_idx[kNumTokensInLayout];
        compute_topk_slots(
            topk_slot_idx, reduce_valid_mask,
            [=](const int& idx) {
                return kUseRankLayout ? ptx::exchange(stored_dst_rank_idx, idx) : idx;
            }
        );

        const auto write_topk_weights = [&]() {
            if (combined_topk_weights == nullptr or hidden_slice != 0)
                return;
            const auto master_lane_idx = ptx::get_master_lane_idx(ptx::match(stored_dst_rank_idx));
            if (lane_idx < kNumTopk) {
                float value = 0;
                if (stored_dst_rank_idx >= 0) {
                    const auto dst_ptr = comm_buffer
                        .get_rank_buffer(kUseRankLayout ? stored_dst_rank_idx : master_lane_idx)
                        .get_token_buffer(token_idx).get_topk_weights_ptr() + lane_idx;
                    if constexpr (kUseSentinelCombine) {
                        comm::timeout_while<kNumTimeoutCycles>([&](const bool& last) {
                            value = __int_as_float(ptx::ld_acquire_sys(reinterpret_cast<const int*>(dst_ptr)));
                            if (not isnan(value))
                                return true;
                            if (last)
                                printf("DeepEP Sentinel combine weight timeout, rank %d, token %d\n", scaleup_rank_idx, token_idx);
                            return false;
                        });
                    } else {
                        value = *dst_ptr;
                    }
                }
                combined_topk_weights[token_idx * kNumTopk + lane_idx] = value;
            }
            __syncwarp();
        };

        // Iterate over per-hidden-chunk stage
        using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(nv_bfloat16)>::vec_t;
        constexpr int kHiddenVec = kNumSliceBytes / sizeof(combine_vec_t);
        constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
        if constexpr (kUseSentinelCombine) {
            // Source warps stage one hidden slice. A source warp may handle
            // more than one source, allowing multiple independent groups per
            // CTA without changing the source reduction order or arithmetic.
            EP_STATIC_ASSERT(sizeof(combine_vec_t) == sizeof(int4),
                             "Sentinel polling requires 16-byte vectors");
            if (sentinel_warp_idx > 0) {
                for (int source_idx = sentinel_warp_idx - 1; source_idx < kNumTokensInLayout;
                     source_idx += kNumSentinelSourceWarps) {
                    const auto source_smem_idx =
                        sentinel_group_idx * kNumSentinelStorageSlots +
                        source_idx;
                    auto staged_vecs = static_cast<combine_vec_t*>(
                        smem_buffer.get_rank_buffer(source_smem_idx)
                            .get_token_buffer(0).get_base_ptr());
                    const auto source_slot_idx =
                        topk_slot_idx[source_idx];
                    const auto sentinel = ptx::dispatch_sentinel();
                    for (int vec_idx = lane_idx; vec_idx < kHiddenVec;
                         vec_idx += 32) {
                        combine_vec_t value = {};
                        if (source_slot_idx >= 0) {
                            const auto src_vecs = static_cast<const int4*>(
                                comm_buffer.get_rank_buffer(source_slot_idx)
                                    .get_token_buffer(token_idx).get_base_ptr());
                            comm::timeout_while<kNumTimeoutCycles>(
                                [&] (const bool& is_last_check) {
                                    value = ptx::ld_global_v4_u32(
                                        src_vecs + hidden_slice * kHiddenVec + vec_idx);
                                    if (not ptx::equal(value, sentinel))
                                        return true;
                                    if (is_last_check) {
                                        printf("DeepEP cooperative payload Sentinel "
                                               "combine timeout, "
                                               "rank: %d/%d, token: %d, "
                                               "slot: %d, vector: %d\n",
                                               scaleup_rank_idx, kNumScaleupRanks,
                                               token_idx, source_slot_idx, vec_idx);
                                    }
                                    return false;
                                });
                        }
                        staged_vecs[vec_idx] = value;
                    }
                }
            } else {
                // Overlap the metadata tail with all payload source polls.
                write_topk_weights();
            }

            ptx::named_barrier<kNumSentinelGroupWarps * 32>(
                sentinel_group_idx + 1);
            if (sentinel_warp_idx == 0) {
                int staged_slot_idx[kNumTokensInLayout];
                #pragma unroll
                for (int slot = 0; slot < kNumTokensInLayout; ++ slot)
                    staged_slot_idx[slot] =
                        topk_slot_idx[slot] >= 0 ? slot : -1;
                combine_reduce<kHiddenVec, kUnrollFactor, kNumTokensInLayout, false, true>(
                    lane_idx, staged_slot_idx,
                    static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                    /* Shared source */ [=](const int& slot_idx) {
                        const auto source_smem_idx =
                            sentinel_group_idx * kNumSentinelStorageSlots + max(slot_idx, 0);
                        return static_cast<combine_vec_t*>(
                            smem_buffer.get_rank_buffer(source_smem_idx)
                                .get_token_buffer(0).get_base_ptr());
                    },
                    /* Wait output buffer release */ [=]() {
                        ptx::tma_store_wait();
                        __syncwarp();
                    },
                    /* Bias 0 */ bias_0 == nullptr ?
                        nullptr : (static_cast<combine_vec_t*>(bias_0_buffer.get_token_buffer(token_idx).get_base_ptr()) + hidden_slice * kHiddenVec),
                    /* Bias 1 */ bias_1 == nullptr ?
                        nullptr : (static_cast<combine_vec_t*>(bias_1_buffer.get_token_buffer(token_idx).get_base_ptr()) + hidden_slice * kHiddenVec)
                );
            }
            ptx::named_barrier<kNumSentinelGroupWarps * 32>(
                sentinel_group_idx + 1);
        } else {
            combine_reduce<kHiddenVec, kUnrollFactor, kNumTokensInLayout>(
                lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                /* Get source base */ [=](const int& slot_idx) {
                    return static_cast<combine_vec_t*>(
                        comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_base_ptr()) + hidden_slice * kHiddenVec;
                },
                /* Wait buffer release */ [=]() {
                    ptx::tma_store_wait();
                    __syncwarp();
                },
                /* Bias 0 */ bias_0 == nullptr ?
                    nullptr : (static_cast<combine_vec_t*>(bias_0_buffer.get_token_buffer(token_idx).get_base_ptr()) + hidden_slice * kHiddenVec),
                /* Bias 1 */ bias_1 == nullptr ?
                    nullptr : (static_cast<combine_vec_t*>(bias_1_buffer.get_token_buffer(token_idx).get_base_ptr()) + hidden_slice * kHiddenVec)
            );
        }
        if (is_output_warp)
            ptx::tma_store_fence();
        __syncwarp();

        // Issue TMA copy
        if (is_output_warp and ptx::elect_one_sync()) {
            ptx::tma_store_1d(math::advance_ptr(output_buffer.get_token_buffer(token_idx).get_base_ptr(), hidden_byte_offset),
                              tma_buffer.get_base_ptr(), kNumSliceBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();

        if constexpr (not kUseSentinelCombine)
            write_topk_weights();
    }
}

}  // namespace deep_ep::ep
