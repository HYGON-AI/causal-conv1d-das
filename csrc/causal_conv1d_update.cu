/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAException.h>  // For C10_CUDA_CHECK and C10_CUDA_KERNEL_LAUNCH_CHECK

#include "causal_conv1d.h"
#include "causal_conv1d_common.h"
#include "static_switch.h"

template<int kNThreads_, int kWidth_, typename input_t_, typename weight_t_, typename index_t_,
         int kDecodeTokens_ = 0>
struct Causal_conv1d_update_kernel_traits {
    using input_t = input_t_;
    using weight_t = weight_t_;
    using index_t = index_t_;
    static constexpr int kNThreads = kNThreads_;
    static constexpr int kWidth = kWidth_;
    // Zero selects the dynamic path; otherwise this is the token bucket capacity.
    static constexpr int kDecodeTokens = kDecodeTokens_;
    static constexpr int kNBytes = sizeof(input_t);
    static_assert(kNBytes == 2 || kNBytes == 4);
};

// Decode tensors often have contiguous tokens/weights within each channel.
// A packed access avoids issuing one strided memory instruction per element.
// Check the actual address as sliced tensors need not retain vector alignment.
template<int kElements, typename T>
__device__ __forceinline__ void load_update_values(const T *ptr, size_t stride, T (&values)[kElements]) {
    constexpr int kVecBytes = kElements * sizeof(T) < 16 ? kElements * sizeof(T) : 16;
    if constexpr (kElements == 2 || kElements == 4 || kElements == 8 || kElements == 16) {
        constexpr int kVecElements = kVecBytes / sizeof(T);
        using vec_t = typename BytesToType<kVecBytes>::Type;
        if (stride == 1 && reinterpret_cast<uintptr_t>(ptr) % kVecBytes == 0) {
            #pragma unroll
            for (int i = 0; i < kElements / kVecElements; ++i) {
                vec_t packed = reinterpret_cast<const vec_t *>(ptr)[i];
                const T *elements = reinterpret_cast<const T *>(&packed);
                #pragma unroll
                for (int j = 0; j < kVecElements; ++j) { values[i * kVecElements + j] = elements[j]; }
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < kElements; ++i) { values[i] = ptr[i * stride]; }
}

template<int kElements, typename T>
__device__ __forceinline__ void store_update_values(T *ptr, size_t stride, const T (&values)[kElements]) {
    constexpr int kVecBytes = kElements * sizeof(T) < 16 ? kElements * sizeof(T) : 16;
    if constexpr (kElements == 2 || kElements == 4 || kElements == 8 || kElements == 16) {
        constexpr int kVecElements = kVecBytes / sizeof(T);
        using vec_t = typename BytesToType<kVecBytes>::Type;
        if (stride == 1 && reinterpret_cast<uintptr_t>(ptr) % kVecBytes == 0) {
            #pragma unroll
            for (int i = 0; i < kElements / kVecElements; ++i) {
                vec_t packed;
                T *elements = reinterpret_cast<T *>(&packed);
                #pragma unroll
                for (int j = 0; j < kVecElements; ++j) { elements[j] = values[i * kVecElements + j]; }
                reinterpret_cast<vec_t *>(ptr)[i] = packed;
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < kElements; ++i) { ptr[i * stride] = values[i]; }
}

template<typename Ktraits, bool kIsCircularBuffer>
__global__ __launch_bounds__(Ktraits::kNThreads)
void causal_conv1d_update_kernel(ConvParamsBaseT<typename Ktraits::index_t> params) {
    constexpr int kWidth = Ktraits::kWidth;
    constexpr int kNThreads = Ktraits::kNThreads;
    constexpr int kDecodeTokens = Ktraits::kDecodeTokens;
    constexpr int kUnroll = kDecodeTokens > 0 ? kDecodeTokens : 2;
    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;

    const int tidx = threadIdx.x;
    const int batch_id = blockIdx.x;
    const int channel_id = blockIdx.y * kNThreads + tidx;
    if (channel_id >= params.dim) return;

    input_t *x = reinterpret_cast<input_t *>(params.x_ptr) + batch_id * params.x_batch_stride
        + channel_id * params.x_c_stride;
    input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + batch_id * params.out_batch_stride
        + channel_id * params.out_c_stride;

    // If params.conv_state_batch_indices is set, then the conv state is gathered from the conv state tensor
    // along the batch axis. Otherwise, the conv state coordinate is the same as the batch id.
    const int conv_state_batch_coord = params.conv_state_indices_ptr == nullptr
        ? batch_id
        : params.conv_state_indices_ptr[batch_id];

    // Skip padding tokens.
    if (conv_state_batch_coord < 0 || conv_state_batch_coord == params.pad_slot_id) {
        #pragma unroll 2
        for (int i = 0; i < params.seqlen; ++i) {
            out[i * params.out_l_stride] = input_t(0.f);
        }
        return;
    }
    input_t *conv_state = reinterpret_cast<input_t *>(params.conv_state_ptr)
        + conv_state_batch_coord * params.conv_state_batch_stride
        + channel_id * params.conv_state_c_stride;
    weight_t *weight = reinterpret_cast<weight_t *>(params.weight_ptr) + channel_id * params.weight_c_stride;
    float bias_val = params.bias_ptr == nullptr ? 0.f : float(reinterpret_cast<weight_t *>(params.bias_ptr)[channel_id]);

    // The usual decode state has exactly width - 1 entries. Short sequences
    // use a bounded, unrolled loop; the final bucket can be only partly full.
    const int state_len = kDecodeTokens > 0 ? kWidth - 1 : params.conv_state_len;
    const int advance_len = kDecodeTokens == 1 ? 1 : params.seqlen;
    const int loop_len = kDecodeTokens > 0 ? kDecodeTokens : advance_len;
    int cache_seqlen = kIsCircularBuffer ? params.cache_seqlens[batch_id] % state_len : 0;
    int update_idx = cache_seqlen - (kWidth - 1);
    update_idx = update_idx < 0 ? update_idx + state_len : update_idx;

    float weight_vals[kWidth] = {0};
    weight_t values[kWidth];
    load_update_values(weight, params.weight_width_stride, values);
    #pragma unroll
    for (int i = 0; i < kWidth; ++i) { weight_vals[i] = float(values[i]); }

    input_t input_vals[kDecodeTokens > 0 ? kDecodeTokens : 1];
    input_t output_vals[kDecodeTokens > 0 ? kDecodeTokens : 1];
    if constexpr (kDecodeTokens > 0) {
        if (advance_len == kDecodeTokens) {
            load_update_values(x, params.x_l_stride, input_vals);
        } else {
            #pragma unroll
            for (int i = 0; i < kDecodeTokens; ++i) {
                if (i < advance_len) { input_vals[i] = x[i * params.x_l_stride]; }
            }
        }
    }

    float x_vals[kWidth] = {0};
    if constexpr (!kIsCircularBuffer) {
        #pragma unroll 2
        for (int i = 0; i < state_len - advance_len - (kWidth - 1); ++i) {
            conv_state[i * params.conv_state_l_stride] = conv_state[(i + advance_len) * params.conv_state_l_stride];
        }
        #pragma unroll
        for (int i = 0; i < kWidth - 1; ++i) {
            input_t state_val = conv_state[(state_len - (kWidth - 1) + i) * params.conv_state_l_stride];
            if (i < advance_len + (kWidth - 1) && state_len - advance_len - (kWidth - 1) + i >= 0) {
                conv_state[(state_len - advance_len - (kWidth - 1) + i) * params.conv_state_l_stride] = state_val;
            }
            x_vals[i] = float(state_val);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kWidth - 1; ++i, update_idx = update_idx + 1 >= state_len ? update_idx + 1 - state_len : update_idx + 1) {
            input_t state_val = conv_state[update_idx * params.conv_state_l_stride];
            x_vals[i] = float(state_val);
        }
    }
    #pragma unroll kUnroll
    for (int i = 0; i < loop_len; ++i) {
        if constexpr (kDecodeTokens > 0) { if (i >= advance_len) break; }
        input_t x_val;
        if constexpr (kDecodeTokens > 0) { x_val = input_vals[i]; }
        else { x_val = x[i * params.x_l_stride]; }
        if constexpr (!kIsCircularBuffer) {
            if (i < advance_len && state_len - advance_len + i >= 0) {
                conv_state[(state_len - advance_len + i) * params.conv_state_l_stride] = x_val;
            }
        } else {
            // Earlier writes are overwritten within this same invocation.
            // The convolution history already lives in registers.
            if (i >= advance_len - state_len) {
                conv_state[update_idx * params.conv_state_l_stride] = x_val;
            }
            ++update_idx;
            update_idx = update_idx >= state_len ? update_idx - state_len : update_idx;
        }
        x_vals[kWidth - 1] = float(x_val);
        float out_val = bias_val;
        #pragma unroll
        for (int j = 0; j < kWidth; ++j) { out_val += weight_vals[j] * x_vals[j]; }
        if (params.silu_activation) { out_val = out_val / (1 + expf(-out_val)); }
        if constexpr (kDecodeTokens > 0) { output_vals[i] = input_t(out_val); }
        else { out[i * params.out_l_stride] = input_t(out_val); }
        // Shift the input buffer by 1
        #pragma unroll
        for (int i = 0; i < kWidth - 1; ++i) { x_vals[i] = x_vals[i + 1]; }
    }
    if constexpr (kDecodeTokens > 0) {
        if (advance_len == kDecodeTokens) {
            store_update_values(out, params.out_l_stride, output_vals);
        } else {
            #pragma unroll
            for (int i = 0; i < kDecodeTokens; ++i) {
                if (i < advance_len) { out[i * params.out_l_stride] = output_vals[i]; }
            }
        }
    }
}

template<int kNThreads, int kWidth, typename input_t, typename weight_t, typename index_t,
         int kDecodeTokens = 0>
void causal_conv1d_update_launch(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    using Ktraits = Causal_conv1d_update_kernel_traits<kNThreads, kWidth, input_t, weight_t, index_t, kDecodeTokens>;
    dim3 grid(params.batch, (params.dim + kNThreads - 1) / kNThreads);
    auto kernel = params.cache_seqlens == nullptr
        ? &causal_conv1d_update_kernel<Ktraits, false>
        : &causal_conv1d_update_kernel<Ktraits, true>;
    kernel<<<grid, Ktraits::kNThreads, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int kWidth, typename input_t, typename weight_t, typename index_t>
void causal_conv1d_update_dispatch(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    if (params.conv_state_len == kWidth - 1) {
        if (params.seqlen == 1) return causal_conv1d_update_launch<64, kWidth, input_t, weight_t, index_t, 1>(params, stream);
        if (params.seqlen > 1 && params.seqlen <= 4) return causal_conv1d_update_launch<64, kWidth, input_t, weight_t, index_t, 4>(params, stream);
        if (params.seqlen > 4 && params.seqlen <= 8) return causal_conv1d_update_launch<64, kWidth, input_t, weight_t, index_t, 8>(params, stream);
        if (params.seqlen > 8 && params.seqlen <= 16) return causal_conv1d_update_launch<64, kWidth, input_t, weight_t, index_t, 16>(params, stream);
    }
    causal_conv1d_update_launch<64, kWidth, input_t, weight_t, index_t>(params, stream);
}

template<typename input_t, typename weight_t, typename index_t>
void causal_conv1d_update_cuda(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    if (params.width == 2) {
        causal_conv1d_update_dispatch<2, input_t, weight_t, index_t>(params, stream);
    } else if (params.width == 3) {
        causal_conv1d_update_dispatch<3, input_t, weight_t, index_t>(params, stream);
    } else if (params.width == 4) {
        causal_conv1d_update_dispatch<4, input_t, weight_t, index_t>(params, stream);
    }
}

#define INSTANTIATE_UPDATE(input_t, weight_t) \
    template void causal_conv1d_update_cuda<input_t, weight_t, uint32_t>( \
        ConvParamsBaseT<uint32_t> &params, cudaStream_t stream); \
    template void causal_conv1d_update_cuda<input_t, weight_t, int64_t>( \
        ConvParamsBaseT<int64_t> &params, cudaStream_t stream)

INSTANTIATE_UPDATE(float, float);
INSTANTIATE_UPDATE(at::Half, float);
INSTANTIATE_UPDATE(at::BFloat16, float);
INSTANTIATE_UPDATE(float, at::Half);
INSTANTIATE_UPDATE(at::Half, at::Half);
INSTANTIATE_UPDATE(at::BFloat16, at::Half);
INSTANTIATE_UPDATE(float, at::BFloat16);
INSTANTIATE_UPDATE(at::Half, at::BFloat16);
INSTANTIATE_UPDATE(at::BFloat16, at::BFloat16);

#undef INSTANTIATE_UPDATE
