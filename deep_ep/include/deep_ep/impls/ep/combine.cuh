#pragma once

#include <nccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/counter.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/impls/ep/epilogue_ready.cuh>

#include <deep_ep/impls/ep/combine_utils.cuh>

namespace deep_ep::ep {

template <bool kUseCFTCounted,
          bool kIsScaleupNVLink, bool kUseSentinelCombine,
          bool kUseExpandedLayout, bool kAllowMultipleReduction,
          int kNumSMs, int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
          int kNumCounterGroups = 0,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16),
          bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          typename team_t = std::conditional_t<kIsScaleupNVLink, ncclTeamTagLsa, ncclTeamTagWorld>>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_impl(nv_bfloat16* x,
             float* topk_weights,
             int* src_metadata, topk_idx_t* combined_topk_idx,
             int* psum_num_recv_tokens_per_scaleup_rank,
             const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
             void* buffer, void* workspace,
             const uint32_t* counted_scaleup_le_ids,
             const int rank_idx,
             int num_reduced_tokens,
             const int num_combined_tokens, const int num_epilogue_blocks) {
    EP_STATIC_ASSERT(kNumCounterGroups == (kUseCFTCounted ? 8 : 0), "Counted arrivals require eight groups");
    EP_STATIC_ASSERT(not kUseCFTCounted or kIsScaleupNVLink, "Counted arrivals require NVLink");
    EP_STATIC_ASSERT(not kUseSentinelCombine or (kIsScaleupNVLink and not kUseExpandedLayout),
                     "Payload Sentinel combine requires direct NVLink and unexpanded input");
    EP_STATIC_ASSERT(not (kUseCFTCounted and kUseSentinelCombine), "Arrival protocols are mutually exclusive");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = (ptx::get_warp_idx() + rank_idx) % kNumWarps;
    const auto lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;
    if constexpr (kUseCFTCounted) {
        EP_STATIC_ASSERT(kIsScaleupNVLink, "Counted direct combine requires NVLink scaleup");
        EP_STATIC_ASSERT(not kDoExpandedSend, "Counted direct combine does not support expanded send-all mode");
    }

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumRanks - 1);

    // Buffer layouts
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);
    const auto recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, buffer);
    const auto send_buffer = layout::BufferLayout<false>(
        token_layout, kNumRanks,
        kNumMaxTokensPerRank * (kDoExpandedSend ? kNumTopk : 1),
        recv_buffer.get_buffer_end_ptr());
    const auto counted_send_buffer = layout::BufferLayout<false>(
        token_layout, kIsScaleupNVLink ? 0 : kNumRanks,
        kNumMaxTokensPerRank * (kDoExpandedSend ? kNumTopk : 1),
        recv_buffer.get_buffer_end_ptr());
    const auto counter_layout = layout::CounterLayout(
        math::advance_ptr(
            buffer,
            math::align<int64_t>(
                math::ptr_diff(counted_send_buffer.get_buffer_end_ptr(), buffer),
                layout::CounterLayout::kCounterStrideBytes)),
        (kNumCounterGroups > 0 ? kNumRanks * kNumCounterGroups : kNumRanks));
    const auto token_bytes = static_cast<uint64_t>(token_layout.get_num_bytes<false>());

    // Init TMA
    ptx::arrival_phase phase = 0;
    ptx::arrival_phase fabric_phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    const auto fabric_mbarrier_base_offset = math::align<int64_t>(
        kNumWarps * token_layout.get_num_bytes<true>(),
        ptx::kFabricMBarrierAlignBytes);
    auto fabric_mbarrier_ptr =
        math::advance_ptr<ptx::fabric_mbarrier>(smem, fabric_mbarrier_base_offset) + warp_idx;
    if (ptx::elect_one_sync()) {
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
        if constexpr (kUseCFTCounted) {
            ptx::fabric_mbarrier_init(fabric_mbarrier_ptr, 1);
        }
    }
    __syncwarp();

    // Expanding send mode must not be backward
    if constexpr (kDoExpandedSend)
        EP_DEVICE_ASSERT(topk_weights == nullptr);

    // Gin handle
    // We treat each warp as a "channel"
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumWarps>(sm_idx, warp_idx);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Reset only in the CTA that publishes the all-ranks barrier signals.
    // Make every reset visible before any thread in this CTA signals a peer.
    if constexpr (kUseCFTCounted) {
        if (sm_idx == 0) {
            for (int src_rank_idx = thread_idx; src_rank_idx < counter_layout.num_scaleup_ranks; src_rank_idx += kNumThreads) {
                ptx::st_relaxed_sys(counter_layout.get_counter_ptr(src_rank_idx), uint64_t{0});
            }
            __syncthreads();
        }
    }

    // Poison the local receive payloads before the cross-rank entry barrier.
    // The payload itself is the completion signal: senders only issue data
    // stores, while the dependent epilogue polls each 16-byte vector.
    if constexpr (kUseSentinelCombine) {
        const auto num_vecs_per_token =
            token_layout.get_num_bytes<false>() / sizeof(int4);
        auto poison_vecs = static_cast<int4*>(tma_buffer.get_base_ptr());
        const auto sentinel = ptx::dispatch_sentinel();
        for (int vec_idx = lane_idx; vec_idx < num_vecs_per_token;
             vec_idx += 32)
            poison_vecs[vec_idx] = sentinel;
        ptx::tma_store_fence();
        __syncwarp();

        const auto num_global_warps = kNumSMs * kNumWarps;
        const auto num_slots_to_poison =
            static_cast<int64_t>(kNumTokensInLayout) *
            num_combined_tokens;
        for (int64_t slot_idx = global_warp_idx;
             slot_idx < num_slots_to_poison;
             slot_idx += num_global_warps) {
            const auto source_idx = slot_idx % kNumTokensInLayout;
            const auto token_idx = slot_idx / kNumTokensInLayout;
            const auto dst_ptr = recv_buffer
                .get_rank_buffer(source_idx)
                .get_token_buffer(token_idx)
                .get_base_ptr();
            if (ptx::elect_one_sync())
                ptx::tma_store_1d(
                    dst_ptr, tma_buffer.get_base_ptr(),
                    token_layout.get_num_bytes<false>());
            ptx::tma_store_commit();
            ptx::tma_store_wait();
        }
        __syncwarp();
        cooperative_groups::this_grid().sync();
    }

    // Full barrier to ensure the remote buffer is available
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    if constexpr (kUseCFTCounted)
        cudaTriggerProgrammaticLaunchCompletion();

    if constexpr (kNumCounterGroups > 0) {
        if (sm_idx == 0)
            publish_epilogue_ready<false>(workspace_layout.signals.combine_epilogue_ready, num_epilogue_blocks);
    }

    int pending_fabric_bytes = 0;
    uint64_t* pending_local_counter_ptr = nullptr;
    const auto flush_pending_counted_send = [&]() {
        if constexpr (kUseCFTCounted) {
            if (pending_local_counter_ptr != nullptr) {
                ptx::tma_store_wait();
                ptx::red_add_gpu(pending_local_counter_ptr, token_bytes);
                pending_local_counter_ptr = nullptr;
            }
            if (pending_fabric_bytes > 0) {
                // Complete the queued fabric writes before reusing the source buffer.
                ptx::fabric_submit();
                ptx::fabric_mbarrier_arrive_relaxed_parity(fabric_mbarrier_ptr, pending_fabric_bytes);
                while (not ptx::fabric_mbarrier_try_wait_parity(fabric_mbarrier_ptr, fabric_phase & 1)) {}
                fabric_phase ^= 1;
                pending_fabric_bytes = 0;
            }
        }
    };

    const auto issue_counted_store = [&](const int& dst_rank_idx, const layout::TokenLayout& dst_token_buffer, int dst_token_idx) {
        if constexpr (kUseCFTCounted) {
            constexpr int kGroupWidth = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumCounterGroups > 0 ? kNumCounterGroups : 1);
            const auto counter_ptr = counter_layout.get_counter_ptr(kNumCounterGroups > 0 ? rank_idx * kNumCounterGroups + dst_token_idx / kGroupWidth : rank_idx);
            if (dst_rank_idx == rank_idx) {
                ptx::tma_store_1d(dst_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), static_cast<int>(token_bytes));
                ptx::tma_store_commit();
                pending_local_counter_ptr = counter_ptr;
            } else {
                const auto remote_le_id = counted_scaleup_le_ids[dst_rank_idx];
                ptx::fabric_try_put_counted(
                    remote_le_id,
                    static_cast<uint64_t>(gin.get_sym_offset(dst_token_buffer.get_base_ptr())),
                    static_cast<uint64_t>(gin.get_sym_offset(counter_ptr)),
                    tma_buffer.get_base_ptr(),
                    static_cast<int>(token_bytes),
                    fabric_mbarrier_ptr);
                pending_fabric_bytes += static_cast<int>(token_bytes);
            }
        }
    };

    // Do TMA writes into the remote buffers
    int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumSMs * kNumWarps);
    const int token_start_idx = num_tokens_per_warp * global_warp_idx;
    const int token_end_idx = min(token_start_idx + num_tokens_per_warp, num_reduced_tokens);
    for (int i = token_start_idx; i < token_end_idx; ++ i) {
        if constexpr (kUseCFTCounted) {
            if (ptx::elect_one_sync())
                flush_pending_counted_send();
            __syncwarp();
        }

        // The master slot index during dispatch
        constexpr int kMetadataStride = 2 + kNumTopk;
        const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
        const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
        const int src_rank_idx = src_rank_topk_idx / kNumTopk;
        const int src_topk_idx = src_rank_topk_idx % kNumTopk;

        // Directly to the remote or via RDMA
        const bool nvlink_bypass = gin.is_nvlink_accessible<team_t>(src_rank_idx);
        auto counted_token_buffer = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx).get_token_buffer(src_token_idx);
        layout::TokenLayout master_token_buffer = [=]() {
            // NVLink bypass
            if (nvlink_bypass) {
                auto token_buffer = counted_token_buffer;
                token_buffer.set_base_ptr(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
                return token_buffer;
            }

            // Use RDMA
            return send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx);
        }();

        // Hidden requirements
        EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");
        using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(nv_bfloat16)>::vec_t;
        constexpr int kHiddenVec = kHidden * sizeof(nv_bfloat16) / sizeof(combine_vec_t);

        // Read source indices for expand mode
        int stored_topk_slot_idx = -1;
        if constexpr (kUseExpandedLayout) {
            if (lane_idx < kNumTopk)
                stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
            __syncwarp();
        }

        // 3 cases:
        //  - no expand + no reduce, or expand + no reduce
        //  - expand + reduce
        //  - expand + send all
        auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
        auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
        if (no_local_reduce) {
            int token_idx_in_tensor = i;
            if constexpr (kUseExpandedLayout)
                token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

            // No reduce
            if (ptx::elect_one_sync()) {
                const auto load_ptr =
                    math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                ptx::tma_store_wait();
                ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
            }
            __syncwarp();
            if constexpr (kUseCFTCounted) {
                if (topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + i * kNumTopk + lane_idx);
                    }
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = value;
                }
                ptx::tma_store_fence();
                __syncwarp();
                if (ptx::elect_one_sync()) {
                    flush_pending_counted_send();
                    issue_counted_store(src_rank_idx, counted_token_buffer, src_token_idx);
                }
                __syncwarp();
            } else {
                if (ptx::elect_one_sync()) {
                    ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                    ptx::tma_store_commit();
                }
                __syncwarp();
            }
        } else if constexpr (kAllowMultipleReduction) {
            // Do local reduction
            // Sort valid top-k indices to front
            int topk_slot_idx[kNumTopk];
            compute_topk_slots(
                topk_slot_idx, reduce_valid_mask,
                [=](const int& idx) {
                    return ptx::exchange(stored_topk_slot_idx, idx);
                }
            );

            // Reduce into shared memory
            constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
            combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks)>(
                lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                /* Get source base */ [=](const int& slot_idx) {
                    return math::advance_ptr<combine_vec_t>(
                        x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                },
                /* Wait buffer release */ [=]() {
                    ptx::tma_store_wait();
                    __syncwarp();
                }
            );
            if constexpr (kUseCFTCounted) {
                if (topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + i * kNumTopk + lane_idx);
                    }
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = value;
                }
                ptx::tma_store_fence();
                __syncwarp();
                if (ptx::elect_one_sync()) {
                    flush_pending_counted_send();
                    issue_counted_store(src_rank_idx, counted_token_buffer, src_token_idx);
                }
            } else {
                ptx::tma_store_fence();
                __syncwarp();

                // Issue TMA stores
                if (ptx::elect_one_sync()) {
                    ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                    ptx::tma_store_commit();
                }
            }
            __syncwarp();
        } else {
            // No local reduction, send all data (expanded send)
            #pragma unroll
            for (int k = 0; k < kNumTopk; ++ k) {
                const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                if (slot_idx >= 0) {
                    const auto src_token_ptr = math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                    const auto token_buffer = recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
                    if (ptx::elect_one_sync()) {
                        // Load
                        ptx::tma_store_wait();
                        ptx::tma_load_1d(tma_buffer.get_base_ptr(), src_token_ptr, mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                        if (nvlink_bypass) {
                            // Write into the same position
                            ptx::tma_store_1d(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx),
                                              tma_buffer.get_base_ptr(), kNumHiddenBytes);
                            ptx::tma_store_commit();
                        } else {
                            // Write to the RDMA send buffer
                            const auto send_token_buffer =
                                send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx * kNumTopk + k);
                            ptx::tma_store_1d(send_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                            ptx::tma_store_commit();
                            ptx::tma_store_wait();

                            // Issue RDMA
                            gin.put<team_t>(token_buffer.get_base_ptr(), send_token_buffer.get_base_ptr(),
                                            kNumHiddenBytes, src_rank_idx);
                        }
                    }
                    __syncwarp();
                }
            }
        }

        if constexpr (not kUseCFTCounted) {
            // Write topk weights
            if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
                float value = 0;
                if constexpr (kUseExpandedLayout) {
                    if (stored_topk_slot_idx >= 0)
                        value = __ldg(topk_weights + stored_topk_slot_idx);
                } else {
                    value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
                }
                master_token_buffer.get_topk_weights_ptr()[lane_idx] = value;
            }
            __syncwarp();

            // Wait send buffer's TMA store and issue RDMA send
            // NOTES: `kDoExpandedSend` mode has already issued
            if (not kDoExpandedSend and not nvlink_bypass and ptx::elect_one_sync()) {
                ptx::tma_store_wait();
                const auto dst_ptr = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx)
                    .get_token_buffer(src_token_idx).get_base_ptr();
                gin.put<team_t>(dst_ptr, master_token_buffer.get_base_ptr(),
                                master_token_buffer.get_num_bytes<false>(), src_rank_idx);
            }
        }
    }

    if constexpr (kUseCFTCounted) {
        if (ptx::elect_one_sync())
            flush_pending_counted_send();
        __syncwarp();

    } else if constexpr (not kUseSentinelCombine) {
        // Final barrier to ensure data arrival
        comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                          kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag1, true, true, false>(
            gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
    } else {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

}  // namespace deep_ep::ep
