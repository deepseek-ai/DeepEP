#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/impls/ep/combine_utils.cuh>

namespace deep_ep::ep {

template <int kRequestedSliceHidden, bool kDirectStore,
          int kNumSMs, int kNumWarps, int kNumRanks,
          int kHidden, int kNumMaxTokensPerRank, int kNumExperts, int kNumTopk,
          bool kAllowMultipleReduction, int64_t kNumTimeoutCycles>
__device__ __forceinline__ void combine_sentinel_register_epilogue(
    nv_bfloat16* combined_x, float* combined_topk_weights,
    topk_idx_t* combined_topk_idx, void* recv_buffer, void* bias_0, void* bias_1,
    const int num_combined_tokens, const int rank_idx) {
    constexpr int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr int kSliceHidden = kHidden % kRequestedSliceHidden == 0 ? kRequestedSliceHidden : 256;
    constexpr int kSliceBytes = kSliceHidden * sizeof(nv_bfloat16);
    constexpr int kNumSlices = kHidden / kSliceHidden;
    constexpr int kSliceVec = kSliceBytes / sizeof(int4);
    constexpr int kVectorsPerLane = kSliceVec / 32;
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>();
    constexpr int kNumSources = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>();
    EP_STATIC_ASSERT(kSliceHidden % 256 == 0 and kHidden % kSliceHidden == 0, "Invalid hidden slice");
    EP_STATIC_ASSERT(kNumSources * kVectorsPerLane <= 64, "Readiness mask exceeds 64 bits");

    const int sm_idx = static_cast<int>(blockIdx.x);
    const int warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto inputs = layout::BufferLayout<false>(token_layout, kNumSources, kNumMaxTokensPerRank, recv_buffer);
    const auto output_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto outputs = layout::BufferLayout<false>(output_layout, 1, num_combined_tokens, combined_x);
    const auto slice_layout = layout::TokenLayout(kSliceBytes, 0, 0, false);
    const auto staging = layout::BufferLayout<false>(slice_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);
    const auto bias_0_layout = layout::BufferLayout<false>(output_layout, 1, num_combined_tokens, bias_0);
    const auto bias_1_layout = layout::BufferLayout<false>(output_layout, 1, num_combined_tokens, bias_1);
    const auto sentinel = ptx::dispatch_sentinel();

    cudaGridDependencySynchronize();
    for (int work = warp_idx * kNumSMs + sm_idx; work < num_combined_tokens * kNumSlices;
         work += kNumWarps * kNumSMs) {
        const int token = work / kNumSlices, slice = work % kNumSlices;
        int expert = -1, rank = -1;
        if (lane_idx < kNumTopk) {
            expert = static_cast<int>(combined_topk_idx[token * kNumTopk + lane_idx]);
            rank = expert >= 0 ? expert / kNumExpertsPerRank : -1;
        }
        __syncwarp();
        const auto mask = ptx::gather(ptx::deduplicate(rank, lane_idx) and rank >= 0);
        int slots[kNumSources];
        compute_topk_slots(slots, mask, [=](const int& idx) {
            return kUseRankLayout ? ptx::exchange(rank, idx) : idx;
        });

        // Issue independent reads before inspecting any returned vector.
        int4 values[kNumSources][kVectorsPerLane];
        #pragma unroll
        for (int source = 0; source < kNumSources; ++source) {
            const auto ptr = static_cast<const int4*>(inputs.get_rank_buffer(max(slots[source], 0))
                .get_token_buffer(token).get_base_ptr()) + slice * kSliceVec;
            #pragma unroll
            for (int j = 0; j < kVectorsPerLane; ++j)
                values[source][j] = slots[source] >= 0 ? ptx::ld_global_v4_u32(ptr + j * 32 + lane_idx) : int4{};
        }
        unsigned long long pending = 0;
        #pragma unroll
        for (int source = 0; source < kNumSources; ++source) {
            #pragma unroll
            for (int j = 0; j < kVectorsPerLane; ++j)
                if (ptx::equal(values[source][j], sentinel))
                    pending |= 1ull << (source * kVectorsPerLane + j);
        }
        // Ready vectors stay in registers. Clock reads and retries are only on
        // the slow path; reload only vectors whose readiness bit remains set.
        if (pending != 0) {
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& last) {
                #pragma unroll
                for (int source = 0; source < kNumSources; ++source) {
                    const auto ptr = static_cast<const int4*>(inputs.get_rank_buffer(max(slots[source], 0))
                        .get_token_buffer(token).get_base_ptr()) + slice * kSliceVec;
                    #pragma unroll
                    for (int j = 0; j < kVectorsPerLane; ++j) {
                        const auto bit = 1ull << (source * kVectorsPerLane + j);
                        if (pending & bit) {
                            values[source][j] = ptx::ld_global_v4_u32(ptr + j * 32 + lane_idx);
                            if (not ptx::equal(values[source][j], sentinel))
                                pending &= ~bit;
                        }
                    }
                }
                if (last and pending)
                    printf("DeepEP register Sentinel timeout: rank %d token %d slice %d pending %llu\n", rank_idx, token, slice, pending);
                return pending == 0;
            });
        }

        int4 result[kVectorsPerLane];
        const bool bf16_bypass = bias_0 == nullptr and bias_1 == nullptr and
            (kNumSources <= 2 or slots[2] < 0);
        if (bf16_bypass) {
            #pragma unroll
            for (int j = 0; j < kVectorsPerLane; ++j) {
                result[j] = values[0][j];
                if constexpr (kNumSources > 1) {
                    auto a = reinterpret_cast<nv_bfloat162*>(&result[j]);
                    auto b = reinterpret_cast<nv_bfloat162*>(&values[1][j]);
                    #pragma unroll
                    for (int element = 0; element < 4; ++element)
                        a[element] += b[element];
                }
            }
        } else {
            float2 reduced[kVectorsPerLane][4] = {};
            const auto add_bias = [&](const void* base) {
                const auto ptr = static_cast<const int4*>(base) + slice * kSliceVec;
                #pragma unroll
                for (int j = 0; j < kVectorsPerLane; ++j) {
                    auto value = ptx::ldg(ptr + j * 32 + lane_idx);
                    auto bf16 = reinterpret_cast<nv_bfloat162*>(&value);
                    #pragma unroll
                    for (int element = 0; element < 4; ++element)
                        ptx::accumulate(reduced[j][element], bf16[element]);
                }
            };
            if (bias_0 != nullptr) add_bias(bias_0_layout.get_token_buffer(token).get_base_ptr());
            if (bias_1 != nullptr) add_bias(bias_1_layout.get_token_buffer(token).get_base_ptr());
            #pragma unroll
            for (int source = 0; source < kNumSources; ++source) {
                #pragma unroll
                for (int j = 0; j < kVectorsPerLane; ++j) {
                    auto bf16 = reinterpret_cast<nv_bfloat162*>(&values[source][j]);
                    #pragma unroll
                    for (int element = 0; element < 4; ++element)
                        ptx::accumulate(reduced[j][element], bf16[element]);
                }
            }
            #pragma unroll
            for (int j = 0; j < kVectorsPerLane; ++j) {
                auto bf16 = reinterpret_cast<nv_bfloat162*>(&result[j]);
                #pragma unroll
                for (int element = 0; element < 4; ++element)
                    bf16[element] = __float22bfloat162_rn(reduced[j][element]);
            }
        }

        const auto dst = static_cast<int4*>(outputs.get_token_buffer(token).get_base_ptr()) + slice * kSliceVec;
        if constexpr (kDirectStore) {
            #pragma unroll
            for (int j = 0; j < kVectorsPerLane; ++j) {
                auto ptr = dst + j * 32 + lane_idx;
                const auto& v = result[j];
                asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                    :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
        } else {
            ptx::tma_store_wait();
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < kVectorsPerLane; ++j)
                static_cast<int4*>(staging.get_base_ptr())[j * 32 + lane_idx] = result[j];
            ptx::tma_store_fence();
            __syncwarp();
            if (ptx::elect_one_sync()) {
                ptx::tma_store_1d(dst, staging.get_base_ptr(), kSliceBytes);
                ptx::tma_store_commit();
            }
            __syncwarp();
        }

        if (combined_topk_weights != nullptr and slice == 0) {
            const auto master = ptx::get_master_lane_idx(ptx::match(rank));
            if (lane_idx < kNumTopk) {
                float weight = 0;
                if (rank >= 0) {
                    const auto ptr = inputs.get_rank_buffer(kUseRankLayout ? rank : master)
                        .get_token_buffer(token).get_topk_weights_ptr() + lane_idx;
                    weight = __int_as_float(ptx::ld_acquire_sys(reinterpret_cast<const int*>(ptr)));
                    if (isnan(weight)) {
                        comm::timeout_while<kNumTimeoutCycles>([&](const bool& last) {
                            weight = __int_as_float(ptx::ld_acquire_sys(reinterpret_cast<const int*>(ptr)));
                            if (not isnan(weight)) return true;
                            if (last) printf("DeepEP register Sentinel weight timeout: rank %d token %d\n", rank_idx, token);
                            return false;
                        });
                    }
                }
                combined_topk_weights[token * kNumTopk + lane_idx] = weight;
            }
            __syncwarp();
        }
    }
}

}  // namespace deep_ep::ep
