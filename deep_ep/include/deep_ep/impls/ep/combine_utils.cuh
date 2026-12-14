#pragma once

#include <stdexcept>


namespace deep_ep::ep {

template <bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr bool use_rank_layout() {
    if constexpr (not kAllowMultipleReduction)
        return false;
    return kNumRanks <= kNumTopk;
}

template <bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr int get_num_tokens_in_layout() {
    return use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>() ? kNumRanks : kNumTopk;
}

template <int kLength, int kMaxUnrollFactor, int kWarpSize = 32>
constexpr int get_max_unroll_factor() {
    for (int i = kMaxUnrollFactor; i >= 1; -- i)
        if (kLength % (kWarpSize * i) == 0)
            return i;
    throw std::logic_error("Invalid length, cannot find unrolling factor");
}

// Determine the vector type for combine loads/stores based on hidden size alignment
template <int kHiddenBytes>
struct CombineVecTraits {
    // On SM100+, use `longlong4_t` (32 bytes) if hidden is aligned, otherwise fall back to `int4` (16 bytes)
    // NOTES: we observe some performance degrade with `longlong4_t`, temporarily disable it
    using vec_t = std::conditional_t<kHiddenBytes % (32 * sizeof(int4)) == 0, int4, int2>;
};

template <int kNumValidTopk, typename fetch_func_t>
__device__ __forceinline__
void compute_topk_slots(int (&topk_slot_idx)[kNumValidTopk], uint32_t mask,
                        const fetch_func_t& fetch_func) {
    #pragma unroll
    for (int k = 0; k < kNumValidTopk; ++ k) {
        const int lowest_idx = __ffs(mask) - 1;
        // Here we perform the exchange unconditionally to avoid `BRA.DIV`
        const auto fetched = fetch_func(lowest_idx);
        mask &= mask - 1;
        topk_slot_idx[k] = lowest_idx >= 0 ? fetched : -1;
    }
}

template <int kHiddenVec, int kUnrollFactor, int kNumExpectedTopk, bool kOutputFP32, int kNumValidTopk,
          typename vec_t, typename get_src_buffer_ptr_func_t, typename wait_buffer_func_t>
__device__ __forceinline__
void combine_reduce(const int& lane_idx, int (&topk_slot_idx)[kNumValidTopk],
                    vec_t* dst_buffer_ptr,
                    const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func,
                    const wait_buffer_func_t& wait_buffer_func,
                    vec_t* bias_0 = nullptr, vec_t* bias_1 = nullptr) {
    constexpr int kNumElemsPerVec = sizeof(vec_t) / sizeof(nv_bfloat16);
    EP_STATIC_ASSERT(kNumElemsPerVec % 2 == 0, "Invalid number of elements");
    EP_STATIC_ASSERT(kHiddenVec % (kUnrollFactor * 32) == 0, "Invalid unrolling");

    // We use BF16 add as much as possible, as casting is slow
    const bool enable_hadd_bypass =
        not kOutputFP32 and
        (bias_0 == nullptr and bias_1 == nullptr) and
        (kNumValidTopk <= 2 or topk_slot_idx[2] < 0);
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");

    if (enable_hadd_bypass) {
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            // Read values 0
            const auto slot_0 = topk_slot_idx[0];
            const auto src_base_ptr_0 = get_src_buffer_ptr_func(slot_0);
            vec_t values_0[kUnrollFactor] = {};
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                values_0[j] = ptx::ldg_with_ge_pred(
                    src_base_ptr_0 + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), slot_0, 0);
            }

            // Read values 1
            vec_t values_1[kUnrollFactor] = {};
            const auto slot_1 = kNumValidTopk == 1 ? -1 : topk_slot_idx[1];
            const auto src_base_ptr_1 = get_src_buffer_ptr_func(slot_1);
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                values_1[j] = ptx::ldg_with_ge_pred(
                    src_base_ptr_1 + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), slot_1, 0);
            }

            // Wait buffer releases for the first write
            if (i == 0)
                wait_buffer_func();

            // Reduce into shared memory
            const auto bf162_view_0 = reinterpret_cast<nv_bfloat162*>(values_0);
            const auto bf162_view_1 = reinterpret_cast<nv_bfloat162*>(values_1);
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                #pragma unroll
                for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
                    bf162_view_0[j * (kNumElemsPerVec / 2) + l] += bf162_view_1[j * (kNumElemsPerVec / 2) + l];
                dst_buffer_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx] = values_0[j];
            }
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            // Add bias
            alignas(vec_t) float2 reduced[kUnrollFactor * kNumElemsPerVec / 2] = {};
            const auto add_bias = [&](const vec_t* base_ptr) {
                // Read
                vec_t values[kUnrollFactor];
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j)
                    values[j] = ptx::ldg(base_ptr + i * (kUnrollFactor * 32) + j * 32 + lane_idx);

                // Reduce
                const auto bf162_view = reinterpret_cast<nv_bfloat162*>(values);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
                    ptx::accumulate(reduced[j], bf162_view[j]);
            };
            bias_0 != nullptr ? add_bias(bias_0) : void();
            bias_1 != nullptr ? add_bias(bias_1) : void();

            #pragma unroll
            for (int k = 0; k < kNumValidTopk; ++ k) {
                // We have a limitation on `k` to reduce the branch instruction count
                if (k >= kNumExpectedTopk and topk_slot_idx[k] < 0)
                    break;

                // Read values
                const auto src_base_ptr = get_src_buffer_ptr_func(topk_slot_idx[k]);
                vec_t values[kUnrollFactor] = {};
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j) {
                    values[j] = ptx::ldg_with_ge_pred(
                        src_base_ptr + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), topk_slot_idx[k], 0);
                }

                // Reduce
                const auto bf162_view = reinterpret_cast<nv_bfloat162*>(values);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
                    ptx::accumulate(reduced[j], bf162_view[j]);
            }

            // Wait buffer releases for the first write
            if (i == 0)
                wait_buffer_func();

            // Store FP32 accumulators directly, or round to BF16
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                const auto dst_idx = i * (kUnrollFactor * 32) + j * 32 + lane_idx;
                if constexpr (kOutputFP32) {
                    constexpr int kNumVecs = sizeof(float) / sizeof(nv_bfloat16);
                    const auto values = reinterpret_cast<const vec_t*>(reduced + j * (kNumElemsPerVec / 2));
                    const auto dst = dst_buffer_ptr + dst_idx * kNumVecs;
                    #pragma unroll
                    for (int k = 0; k < kNumVecs; ++ k)
                        dst[k] = values[k];
                } else {
                    vec_t casted_value;
                    auto bf162_view = reinterpret_cast<nv_bfloat162*>(&casted_value);
                    #pragma unroll
                    for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
                        bf162_view[l] = __float22bfloat162_rn(reduced[j * (kNumElemsPerVec / 2) + l]);
                    dst_buffer_ptr[dst_idx] = casted_value;
                }
            }
        }
    }
}

template <bool kOutputFP32, int kUnrollFactor, int kNumElemsPerVec, typename vec_t>
__device__ __forceinline__
void store_combine_direct_vec(vec_t* dst_buffer_ptr, const int& dst_idx, const float2* reduced_j) {
    if constexpr (kOutputFP32) {
        if constexpr (sizeof(vec_t) == 4) {
            reinterpret_cast<float2*>(dst_buffer_ptr)[dst_idx] = reduced_j[0];
        } else {
            constexpr int kNumFloat4 = (kNumElemsPerVec * sizeof(float)) / sizeof(float4);
            const auto dst_f4 = reinterpret_cast<float4*>(dst_buffer_ptr) + dst_idx * kNumFloat4;
            #pragma unroll
            for (int f = 0; f < kNumFloat4; ++ f)
                dst_f4[f] = make_float4(reduced_j[2 * f].x, reduced_j[2 * f].y,
                                        reduced_j[2 * f + 1].x, reduced_j[2 * f + 1].y);
        }
    } else {
        vec_t casted_value;
        auto bf162_view = reinterpret_cast<nv_bfloat162*>(&casted_value);
        #pragma unroll
        for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
            bf162_view[l] = __float22bfloat162_rn(reduced_j[l]);
        dst_buffer_ptr[dst_idx] = casted_value;
    }
}

template <typename vec_t>
__device__ __forceinline__ vec_t ldg_na_coherent(const vec_t* ptr) {
#if defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)
    if constexpr (sizeof(vec_t) == 16) {
        int4 ret;
        asm volatile(
            "ld.L1::no_allocate.global.v4.s32 {%0, %1, %2, %3}, [%4];\n\t"
            : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
            : "l"(ptr));
        return reinterpret_cast<const vec_t&>(ret);
    } else if constexpr (sizeof(vec_t) == 8) {
        int2 ret;
        asm volatile(
            "ld.L1::no_allocate.global.v2.s32 {%0, %1}, [%2];\n\t"
            : "=r"(ret.x), "=r"(ret.y)
            : "l"(ptr));
        return reinterpret_cast<const vec_t&>(ret);
    } else if constexpr (sizeof(vec_t) == 4) {
        uint32_t ret;
        asm volatile(
            "ld.L1::no_allocate.global.u32 %0, [%1];\n\t"
            : "=r"(ret)
            : "l"(ptr));
        return reinterpret_cast<const vec_t&>(ret);
    }
#endif
    return *ptr;
}

template <int kBase, int kBatch, int kUnrollFactor, int kNumValidTopk,
          typename vec_t, typename get_src_buffer_ptr_func_t>
__device__ __forceinline__
void accumulate_slot_batches(const int& lane_idx, const int& iter_i,
                             const int (&topk_slot_idx)[kNumValidTopk],
                             const int& num_valid_slots,
                             float2 (&reduced)[kUnrollFactor * (sizeof(vec_t) / sizeof(nv_bfloat16)) / 2],
                             const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func) {
    if constexpr (kBase < kNumValidTopk) {
        if (kBase >= num_valid_slots)
            return;

        constexpr int kThisBatch = (kBase + kBatch <= kNumValidTopk) ? kBatch : (kNumValidTopk - kBase);
        constexpr int kNumElemsPerVec = sizeof(vec_t) / sizeof(nv_bfloat16);
        vec_t batch_vals[kThisBatch][kUnrollFactor];
        #pragma unroll
        for (int b = 0; b < kThisBatch; ++ b) {
            const int slot = topk_slot_idx[kBase + b];
            if (kBase + b < num_valid_slots) {
                const auto src_base_ptr = get_src_buffer_ptr_func(slot);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j)
                    batch_vals[b][j] = ldg_na_coherent(src_base_ptr + iter_i * (kUnrollFactor * 32) + j * 32 + lane_idx);
            }
        }
        #pragma unroll
        for (int b = 0; b < kThisBatch; ++ b) {
            if (kBase + b < num_valid_slots) {
                const auto bf162_view = reinterpret_cast<const nv_bfloat162*>(batch_vals[b]);
                #pragma unroll
                for (int l = 0; l < kUnrollFactor * kNumElemsPerVec / 2; ++ l)
                    ptx::accumulate(reduced[l], bf162_view[l]);
            }
        }
        accumulate_slot_batches<kBase + kBatch, kBatch, kUnrollFactor, kNumValidTopk, vec_t>(
            lane_idx, iter_i, topk_slot_idx, num_valid_slots, reduced, get_src_buffer_ptr_func);
    }
}

template <int kHiddenVec, int kUnrollFactor, int kNumValidTopk, bool kOutputFP32,
          typename vec_t, typename get_src_buffer_ptr_func_t>
__device__ __forceinline__
void combine_reduce_direct(const int& lane_idx,
                           const int (&topk_slot_idx)[kNumValidTopk],
                           const int& num_valid_slots,
                           vec_t* dst_buffer_ptr,
                           const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func,
                           const vec_t* bias_0 = nullptr,
                           const vec_t* bias_1 = nullptr) {
    constexpr int kNumElemsPerVec = sizeof(vec_t) / sizeof(nv_bfloat16);
    EP_STATIC_ASSERT(kNumElemsPerVec % 2 == 0, "Invalid number of elements");
    EP_STATIC_ASSERT(kHiddenVec % (kUnrollFactor * 32) == 0, "Invalid unrolling");
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");

    // Fast path for empty/masked tokens with no bias
    if (num_valid_slots == 0 and bias_0 == nullptr and bias_1 == nullptr) {
        const vec_t zero_vec = {};
        const float2 zero_f2[kNumElemsPerVec / 2] = {};
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                const int dst_idx = i * (kUnrollFactor * 32) + j * 32 + lane_idx;
                if constexpr (kOutputFP32) {
                    store_combine_direct_vec<true, kUnrollFactor, kNumElemsPerVec>(dst_buffer_ptr, dst_idx, zero_f2);
                } else {
                    dst_buffer_ptr[dst_idx] = zero_vec;
                }
            }
        }
        return;
    }

    // Fast path for 1-2 valid slots without FP32 output or bias
    if (not kOutputFP32 and bias_0 == nullptr and bias_1 == nullptr and num_valid_slots <= 2) {
        const auto slot_0 = topk_slot_idx[0];
        const auto src_base_ptr_0 = get_src_buffer_ptr_func(slot_0);
        if (num_valid_slots == 1) {
            #pragma unroll 1
            for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
                vec_t values_0[kUnrollFactor];
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j)
                    values_0[j] = ldg_na_coherent(src_base_ptr_0 + i * (kUnrollFactor * 32) + j * 32 + lane_idx);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j) {
                    const auto bf162_view = reinterpret_cast<nv_bfloat162*>(&values_0[j]);
                    const nv_bfloat162 zero_bf162 = {};
                    #pragma unroll
                    for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
                        bf162_view[l] += zero_bf162;
                    dst_buffer_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx] = values_0[j];
                }
            }
        } else {
            const auto slot_1 = kNumValidTopk == 1 ? -1 : topk_slot_idx[1];
            const auto src_base_ptr_1 = get_src_buffer_ptr_func(slot_1);
            #pragma unroll 1
            for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
                vec_t values_0[kUnrollFactor];
                vec_t values_1[kUnrollFactor];
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j) {
                    const int idx = i * (kUnrollFactor * 32) + j * 32 + lane_idx;
                    values_0[j] = ldg_na_coherent(src_base_ptr_0 + idx);
                    values_1[j] = ldg_na_coherent(src_base_ptr_1 + idx);
                }
                const auto bf162_view_0 = reinterpret_cast<nv_bfloat162*>(values_0);
                const auto bf162_view_1 = reinterpret_cast<const nv_bfloat162*>(values_1);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j) {
                    #pragma unroll
                    for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
                        bf162_view_0[j * (kNumElemsPerVec / 2) + l] += bf162_view_1[j * (kNumElemsPerVec / 2) + l];
                    dst_buffer_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx] = values_0[j];
                }
            }
        }
        return;
    }

    // Batch multiple valid slot loads to increase memory-level parallelism
    constexpr int kBatch = (kUnrollFactor == 1 and sizeof(vec_t) == 4) ? 8 :
                           (kUnrollFactor == 1 and sizeof(vec_t) == 8) ? 4 : 2;
    #pragma unroll 1
    for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
        alignas(vec_t) float2 reduced[kUnrollFactor * kNumElemsPerVec / 2] = {};
        const auto add_bias = [&](const vec_t* base_ptr) {
            vec_t values[kUnrollFactor];
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j)
                values[j] = base_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx];
            const auto bf162_view = reinterpret_cast<const nv_bfloat162*>(values);
            #pragma unroll
            for (int l = 0; l < kUnrollFactor * kNumElemsPerVec / 2; ++ l)
                ptx::accumulate(reduced[l], bf162_view[l]);
        };
        if (bias_0 != nullptr)
            add_bias(bias_0);
        if (bias_1 != nullptr)
            add_bias(bias_1);

        accumulate_slot_batches<0, kBatch, kUnrollFactor, kNumValidTopk, vec_t>(
            lane_idx, i, topk_slot_idx, num_valid_slots, reduced, get_src_buffer_ptr_func);

        #pragma unroll
        for (int j = 0; j < kUnrollFactor; ++ j) {
            const int dst_idx = i * (kUnrollFactor * 32) + j * 32 + lane_idx;
            store_combine_direct_vec<kOutputFP32, kUnrollFactor, kNumElemsPerVec>(
                dst_buffer_ptr, dst_idx, reduced + j * (kNumElemsPerVec / 2));
        }
    }
}

}  // namespace deep_ep::ep
