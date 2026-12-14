#pragma once

#include <cstdint>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>

#include <deep_ep/impls/ep/combine_utils.cuh>


namespace deep_ep::ep {

template <bool kUseExpandedLayout, bool kAllowMultipleReduction,
          bool kOutputFP32,
          bool kDirectStore,
          int kNumSMs, int kNumWarps,
          // TODO: merge these two variables into one (ensure the whole file does not contain "scaleup")
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16),
          int kNumRanks = kNumScaleoutRanks == 1 ? kNumScaleupRanks : kNumScaleoutRanks,
          bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>()>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_reduce_epilogue_impl(void* combined_x,
                             float* combined_topk_weights,
                             topk_idx_t* combined_topk_idx,
                             void* recv_buffer,
                             void* bias_0, void* bias_1,
                             const int num_combined_tokens,
                             const int scaleout_rank_idx, const int scaleup_rank_idx) {
    constexpr int kNumExpertsPerScaleout = kNumExperts / kNumScaleoutRanks;
    constexpr int kNumExpertsPerRank = kNumExperts / (kNumScaleupRanks * kNumScaleoutRanks);
    constexpr int kNumOutputBytes = kHidden * (kOutputFP32 ? sizeof(float) : sizeof(nv_bfloat16));
    EP_STATIC_ASSERT(kNumExperts % (kNumScaleupRanks * kNumScaleoutRanks) == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(kNumHiddenBytes % 128 == 0, "Invalid hidden bytes");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto num_ctas = kDirectStore ? static_cast<int>(gridDim.x) : kNumSMs;
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * num_ctas + sm_idx;
    const int num_total_warps = kNumWarps * num_ctas;

    // Load buffers from scale-out or scale-up ranks
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto comm_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto comm_buffer = layout::BufferLayout<false>(
        comm_token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, recv_buffer);

    // Store buffers
    const auto output_token_layout = layout::TokenLayout(kNumOutputBytes, 0, 0, false);
    const auto output_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, combined_x);
    const auto tma_buffer = layout::BufferLayout<false>(output_token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);

    // Bias layout
    const auto bias_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto bias_0_buffer = layout::BufferLayout<false>(bias_token_layout, 1, num_combined_tokens, bias_0);
    const auto bias_1_buffer = layout::BufferLayout<false>(bias_token_layout, 1, num_combined_tokens, bias_1);

    // Will block until the main combine kernel has finished and all data are visible
    // NOTES: PDL is used, please do not use `__ldg`
    cudaGridDependencySynchronize();

    auto prepare_topk = [&](const int& token_idx, int (&topk_slot_idx)[kNumTokensInLayout],
                            int& stored_dst_rank_idx) -> int {
        stored_dst_rank_idx = -1;
        int stored_dst_expert_idx = -1;
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        if (lane_idx < kNumTopk) {
            stored_dst_expert_idx = static_cast<int>(combined_topk_idx[token_idx * kNumTopk + lane_idx]);
            stored_dst_rank_idx = stored_dst_expert_idx >= 0 ?
                stored_dst_expert_idx / (kNumScaleoutRanks == 1 ? kNumExpertsPerRank : kNumExpertsPerScaleout) : -1;
        }
        __syncwarp();

        const auto [should_deduplicate, deduplicate_key] = [&]() -> std::pair<bool, int> {
            if constexpr (kUseExpandedLayout and not kAllowMultipleReduction) {
                return {false, 0};
            } else if constexpr (kNumScaleoutRanks != 1 and not kUseExpandedLayout and not kAllowMultipleReduction) {
                return {true, stored_dst_expert_idx >= 0 ? stored_dst_expert_idx / kNumExpertsPerRank : -1};
            } else {
                return {true, stored_dst_rank_idx};
            }
        }();
        const auto reduce_valid_mask = should_deduplicate ?
            ptx::gather(ptx::deduplicate(deduplicate_key, lane_idx) and stored_dst_rank_idx >= 0) :
            ptx::gather(stored_dst_rank_idx >= 0);
        compute_topk_slots(
            topk_slot_idx, reduce_valid_mask,
            [=](const int& idx) {
                return kUseRankLayout ? ptx::exchange(stored_dst_rank_idx, idx) : idx;
            }
        );
        return __popc(reduce_valid_mask);
    };

    auto write_topk_weights = [&](const int& token_idx, const int& stored_dst_rank_idx) {
        if (combined_topk_weights != nullptr) {
            const auto master_lane_idx = ptx::get_master_lane_idx(ptx::match(stored_dst_rank_idx));
            if (lane_idx < kNumTopk) {
                float value = 0;
                if (stored_dst_rank_idx >= 0) {
                    const auto dst_ptr = comm_buffer
                        .get_rank_buffer(kUseRankLayout ? stored_dst_rank_idx : master_lane_idx)
                        .get_token_buffer(token_idx).get_topk_weights_ptr() + lane_idx;
                    value = *dst_ptr;
                }
                combined_topk_weights[token_idx * kNumTopk + lane_idx] = value;
            }
            if constexpr (not kDirectStore)
                __syncwarp();
        }
    };

    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);
    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();

    if constexpr (kDirectStore) {
        auto run_chunked = [&]<typename chunk_vec_t, int kChunkVec, int kChunkUnroll, int kNumChunks>() {
            const int total_tasks = num_combined_tokens * kNumChunks;
            for (int task_idx = global_warp_idx; task_idx < total_tasks; task_idx += num_total_warps) {
                const int token_idx = task_idx / kNumChunks;
                const int chunk_idx = task_idx % kNumChunks;

                int stored_dst_rank_idx = -1;
                int topk_slot_idx[kNumTokensInLayout];
                const int num_valid_slots = prepare_topk(token_idx, topk_slot_idx, stored_dst_rank_idx);

                const int hidden_bf16_byte_offset = chunk_idx * (kChunkVec * static_cast<int>(sizeof(chunk_vec_t)));
                const int hidden_out_byte_offset = hidden_bf16_byte_offset * (kOutputFP32 ? 2 : 1);
                combine_reduce_direct<kChunkVec, kChunkUnroll, kNumTokensInLayout, kOutputFP32, chunk_vec_t>(
                    lane_idx, topk_slot_idx, num_valid_slots,
                    math::advance_ptr<chunk_vec_t>(output_buffer.get_token_buffer(token_idx).get_base_ptr(), hidden_out_byte_offset),
                    [=](const int& slot_idx) {
                        return math::advance_ptr<chunk_vec_t>(
                            comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_base_ptr(),
                            hidden_bf16_byte_offset);
                    },
                    bias_0 == nullptr ? nullptr : math::advance_ptr<chunk_vec_t>(
                        bias_0_buffer.get_token_buffer(token_idx).get_base_ptr(), hidden_bf16_byte_offset),
                    bias_1 == nullptr ? nullptr : math::advance_ptr<chunk_vec_t>(
                        bias_1_buffer.get_token_buffer(token_idx).get_base_ptr(), hidden_bf16_byte_offset)
                );
                if (chunk_idx == 0)
                    write_topk_weights(token_idx, stored_dst_rank_idx);
            }
        };

        constexpr int kNumChunks128 = kNumHiddenBytes / 128;
        constexpr int kVecChunkVec = 32;
        constexpr int kNumVecChunks = kHiddenVec / kVecChunkVec;
        constexpr int kStageChunkVec = kUnrollFactor * 32;
        constexpr int kNumStageChunks = kHiddenVec / kStageChunkVec;

        if (num_combined_tokens <= num_total_warps / kNumChunks128) {
            run_chunked.template operator()<uint32_t, 32, 1, kNumChunks128>();
        } else if (num_combined_tokens <= num_total_warps / kNumVecChunks) {
            run_chunked.template operator()<combine_vec_t, kVecChunkVec, 1, kNumVecChunks>();
        } else if (kNumStageChunks > 1 and num_combined_tokens < num_total_warps / 2) {
            run_chunked.template operator()<combine_vec_t, kStageChunkVec, kUnrollFactor, kNumStageChunks>();
        } else {
            run_chunked.template operator()<combine_vec_t, kHiddenVec, kUnrollFactor, 1>();
        }
    } else {
        for (int token_idx = global_warp_idx; token_idx < num_combined_tokens; token_idx += kNumWarps * kNumSMs) {
            int stored_dst_rank_idx = -1;
            int topk_slot_idx[kNumTokensInLayout];
            prepare_topk(token_idx, topk_slot_idx, stored_dst_rank_idx);

            combine_reduce<kHiddenVec, kUnrollFactor, kNumTokensInLayout, kOutputFP32>(
                lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                /* Get source base */ [=](const int& slot_idx) {
                    return static_cast<combine_vec_t*>(
                        comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_base_ptr());
                },
                /* Wait buffer release */ [=]() {
                    ptx::tma_store_wait_read();
                    __syncwarp();
                },
                /* Bias 0 */ bias_0 == nullptr ?
                    nullptr : static_cast<combine_vec_t*>(bias_0_buffer.get_token_buffer(token_idx).get_base_ptr()),
                /* Bias 1 */ bias_1 == nullptr ?
                    nullptr : static_cast<combine_vec_t*>(bias_1_buffer.get_token_buffer(token_idx).get_base_ptr())
            );
            ptx::tma_store_fence();
            __syncwarp();

            if (ptx::elect_one_sync()) {
                ptx::tma_store_1d(output_buffer.get_token_buffer(token_idx).get_base_ptr(),
                                  tma_buffer.get_base_ptr(), kNumOutputBytes);
                ptx::tma_store_commit();
            }
            __syncwarp();

            write_topk_weights(token_idx, stored_dst_rank_idx);
        }
    }
}

}  // namespace deep_ep::ep
