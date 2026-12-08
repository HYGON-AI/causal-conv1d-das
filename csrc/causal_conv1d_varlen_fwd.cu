#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include "causal_conv1d.h"
#include "causal_conv1d_common.h"
#include "static_switch.h"

namespace {

template <typename T>
__device__ __forceinline__ float to_float(T val) { return static_cast<float>(val); }
template <> __device__ __forceinline__ float to_float<at::Half>(at::Half val) { return __half2float(val); }
template <> __device__ __forceinline__ float to_float<at::BFloat16>(at::BFloat16 val) { return static_cast<float>(val); }

template <typename T>
__device__ __forceinline__ T from_float(float val) { return static_cast<T>(val); }
template <> __device__ __forceinline__ at::Half from_float<at::Half>(float val) { return __float2half(val); }
template <> __device__ __forceinline__ at::BFloat16 from_float<at::BFloat16>(float val) { return static_cast<at::BFloat16>(val); }

template<int kNThreads_, int kWidth_, int kBlockM_, int kBlockN_, typename input_t_, typename weight_t_, typename index_t_>
struct Causal_conv1d_varlen_fwd_kernel_traits {
    using input_t = input_t_;
    using weight_t = weight_t_;
    using index_t = index_t_;
    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kNThreads = kNThreads_;
    static constexpr int kWidth = kWidth_;
    static constexpr int kNBytes = sizeof(input_t);
    static_assert(kNBytes == 2 || kNBytes == 4);
    static constexpr int kNElts = kNBytes == 4 ? 4 : 8;
    static_assert(kWidth <= kNElts);
    using vec_t = typename BytesToType<kNBytes * kNElts>::Type;
};


template <typename Ktraits, bool kHasCache, bool kHasInitialStates>
__global__ __launch_bounds__(256, 1)
void causal_conv1d_fwd_kernel_hcu(ConvParamsBaseT<typename Ktraits::index_t> params) {
    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;
    using index_t = typename Ktraits::index_t;
    constexpr int kWidth = Ktraits::kWidth;
    constexpr int kNThreads = Ktraits::kNThreads;
    constexpr int kBlockM = Ktraits::kBlockM;
    constexpr int kBlockN = Ktraits::kBlockN;

    int batch_idx = blockIdx.x;
    int chunk_idx = blockIdx.y;
    int feat_block = blockIdx.z;

    int tid = threadIdx.x;
    int feat = feat_block * kBlockN + tid;
    bool feat_valid = feat < params.dim;

    if ((batch_idx == params.pad_slot_id) || (!feat_valid)) return;

    int2 read_query_2 = ((int2*)(params.query_start_loc_ptr + batch_idx))[0];
    int seq_start = read_query_2.x;
    int seq_end = read_query_2.y;
    int seqlen = seq_end - seq_start;
    int token_offset = kBlockM * chunk_idx;
    int segment_len = min(kBlockM, seqlen - token_offset);
    if (segment_len <= 0) return;

    int cache_idx = params.conv_state_indices_ptr != nullptr ? params.conv_state_indices_ptr[index_t(batch_idx) * params.conv_state_indices_stride] : batch_idx;
    if (cache_idx == params.pad_slot_id) return;

    input_t* conv_states_ptr = reinterpret_cast<input_t*>(params.initial_states_ptr) + index_t(cache_idx) * params.initial_states_batch_stride + index_t(feat) * params.initial_states_c_stride;
    input_t* x_ptr = reinterpret_cast<input_t*>(params.x_ptr) + index_t(feat) * params.x_c_stride;
    weight_t* w_ptr = reinterpret_cast<weight_t*>(params.weight_ptr) + index_t(feat) * params.weight_c_stride;
    input_t* out_ptr = reinterpret_cast<input_t*>(params.out_ptr) + index_t(feat) * params.out_c_stride + (index_t(seq_start) + token_offset) * params.out_l_stride;

    // Reuse
    int state_len = params.conv_state_len;
    index_t stride_istate_token = params.initial_states_l_stride;
    index_t stride_x_token = params.x_l_stride;
    index_t stride_w_width = params.weight_width_stride;
    index_t stride_o_token = params.out_l_stride;

    float col0 = 0.0f, col1 = 0.0f, col2 = 0.0f, col3 = 0.0f;
    bool load_init_state = kHasInitialStates ? params.has_initial_state_ptr[batch_idx] : false;

    if (chunk_idx == 0) {
        if (load_init_state) {
            if constexpr (kWidth == 2) {
                col0 = to_float(conv_states_ptr[(state_len - 1) * stride_istate_token]);
            } else if constexpr (kWidth == 3) {
                col1 = to_float(conv_states_ptr[(state_len - 1) * stride_istate_token]);
                col0 = to_float(conv_states_ptr[(state_len - 2) * stride_istate_token]);
            } else if constexpr (kWidth == 4) {
                col2 = to_float(conv_states_ptr[(state_len - 1) * stride_istate_token]);
                col1 = to_float(conv_states_ptr[(state_len - 2) * stride_istate_token]);
                col0 = to_float(conv_states_ptr[(state_len - 3) * stride_istate_token]);
            }
        }

        // Update conv_state cache
        if constexpr (kHasCache) {
            if (state_len <= seqlen) {
                int start_pos = seqlen - state_len;
                for (int s = 0; s < state_len; s++) {
                    int x_idx = seq_start + start_pos + s;
                    input_t val = input_t(0);
                    if (x_idx < seq_end) {
                        val = x_ptr[x_idx * stride_x_token];
                    }
                    conv_states_ptr[s * stride_istate_token] = val;
                }
            } else {
                if (load_init_state) {
                    int shift = seqlen;
                    for (int s = 0; s < state_len - shift; s++) {
                        conv_states_ptr[s * stride_istate_token] = conv_states_ptr[(s + shift) * stride_istate_token];
                    }
                    for (int s = 0; s < shift; s++) {
                        int x_idx = seq_start + s;
                        input_t val = input_t(0);
                        if (x_idx < seq_end) {
                            val = x_ptr[x_idx * stride_x_token];
                        }
                        conv_states_ptr[(state_len - shift + s) * stride_istate_token] = val;
                    }
                } else {
                    int zeros_prefix = state_len - seqlen;
                    for (int s = 0; s < zeros_prefix; s++) {
                        conv_states_ptr[s * stride_istate_token] = input_t(0);
                    }
                    for (int s = 0; s < seqlen; s++) {
                        int x_idx = seq_start + s;
                        input_t val = input_t(0);
                        if (x_idx < seq_end) {
                            val = x_ptr[x_idx * stride_x_token];
                        }
                        conv_states_ptr[(zeros_prefix + s) * stride_istate_token] = val;
                    }
                }
            }
        }
    } else {
        // chunk_idx > 0: read prior tokens from x
        if constexpr (kWidth == 2) {
            col0 = to_float(x_ptr[(seq_start + token_offset - 1) * stride_x_token]);
        } else if constexpr (kWidth == 3) {
            col1 = to_float(x_ptr[(seq_start + token_offset - 1) * stride_x_token]);
            col0 = to_float(x_ptr[(seq_start + token_offset - 2) * stride_x_token]);
        } else if constexpr (kWidth == 4) {
            col2 = to_float(x_ptr[(seq_start + token_offset - 1) * stride_x_token]);
            col1 = to_float(x_ptr[(seq_start + token_offset - 2) * stride_x_token]);
            col0 = to_float(x_ptr[(seq_start + token_offset - 3) * stride_x_token]);
        }
    }

    // Load bias
    float acc_bias = params.bias_ptr != nullptr ? to_float(reinterpret_cast<weight_t *>(params.bias_ptr)[feat]) : 0.0f;

    // Load weights
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if constexpr (kWidth >= 2) {
        w0 = to_float(w_ptr[0 * stride_w_width]);
        w1 = to_float(w_ptr[1 * stride_w_width]);
    }
    if constexpr (kWidth >= 3) {
        w2 = to_float(w_ptr[2 * stride_w_width]);
    }
    if constexpr (kWidth >= 4) {
        w3 = to_float(w_ptr[3 * stride_w_width]);
    }

    // Main convolution loop
    for (int t = 0; t < segment_len; t++) {
        float acc = acc_bias;

        // Load current token
        float cur_x = 0.0f;
        cur_x = to_float(x_ptr[(seq_start + token_offset + t) * stride_x_token]);

        if constexpr (kWidth == 2) {
            acc += col0 * w0;
            acc += cur_x * w1;
            col0 = cur_x;
        } else if constexpr (kWidth == 3) {
            acc += col0 * w0;
            acc += col1 * w1;
            acc += cur_x * w2;
            col0 = col1;
            col1 = cur_x;
        } else if constexpr (kWidth == 4) {
            acc += col0 * w0;
            acc += col1 * w1;
            acc += col2 * w2;
            acc += cur_x * w3;
            col0 = col1;
            col1 = col2;
            col2 = cur_x;
        }

        acc = params.silu_activation ? acc / (1.0f + expf(-acc)) : acc;

        out_ptr[t * stride_o_token] = from_float<input_t>(acc);
    }
}

template<int kNThreads_, int kWidth_, int kBlockM_, int kNBytesPerLoad_, typename input_t_, typename weight_t_, typename index_t_>
struct Causal_conv1d_channellast_varlen_fwd_kernel_traits {
    using input_t = input_t_;
    using weight_t = weight_t_;
    using index_t = index_t_;
    static constexpr int kNThreads = kNThreads_;
    static constexpr int kWidth = kWidth_;
    static constexpr int kBlockM = kBlockM_;
    static constexpr int kNBytes = sizeof(input_t);
    static_assert(kNBytes == 2 || kNBytes == 4);
    static constexpr int kNBytesPerLoad = kNBytesPerLoad_;
    static_assert(kNBytesPerLoad == 4 || kNBytesPerLoad == 8 || kNBytesPerLoad == 16);
    static constexpr int kNElts = kNBytesPerLoad / kNBytes;
    static constexpr int kBlockN = kNThreads * kNElts;
    using vec_t = typename BytesToType<kNBytesPerLoad>::Type;
};

template<typename Ktraits, bool kHasCache, bool kHasInitialStates>
__global__ __launch_bounds__(Ktraits::kNThreads)
void causal_conv1d_channellast_varlen_fwd_kernel(ConvParamsBaseT<typename Ktraits::index_t> params) {
    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;
    using index_t = typename Ktraits::index_t;
    using vec_t = typename Ktraits::vec_t;
    constexpr int kWidth = Ktraits::kWidth;
    constexpr int kNElts = Ktraits::kNElts;
    constexpr int kBlockM = Ktraits::kBlockM;
    constexpr int kBlockN = Ktraits::kBlockN;

    const int batch_id = blockIdx.x;
    const int chunk_l_id = blockIdx.y;
    const int chunk_c_id = blockIdx.z;
    const int tidx = threadIdx.x;
    const int channel_id = chunk_c_id * kBlockN + tidx * kNElts;
    // Channel-last inputs have dim divisible by 8, so each vector is entirely in range.
    if (batch_id == params.pad_slot_id || channel_id >= params.dim) return;

    const int seq_start = params.query_start_loc_ptr[batch_id];
    const int seq_end = params.query_start_loc_ptr[batch_id + 1];
    const int seqlen = seq_end - seq_start;
    const int token_offset = chunk_l_id * kBlockM;
    const int segment_len = min(kBlockM, seqlen - token_offset);
    if (segment_len <= 0) return;

    const int cache_idx = params.conv_state_indices_ptr == nullptr ? batch_id
        : params.conv_state_indices_ptr[index_t(batch_id) * params.conv_state_indices_stride];
    if (cache_idx == params.pad_slot_id) return;

    input_t *x = reinterpret_cast<input_t *>(params.x_ptr) + index_t(channel_id) * params.x_c_stride;
    input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + index_t(channel_id) * params.out_c_stride
        + (index_t(seq_start) + token_offset) * params.out_l_stride;
    weight_t *weight = reinterpret_cast<weight_t *>(params.weight_ptr) + index_t(channel_id) * params.weight_c_stride;
    input_t *conv_states = !kHasCache ? nullptr : reinterpret_cast<input_t *>(params.initial_states_ptr)
        + index_t(cache_idx) * params.initial_states_batch_stride + index_t(channel_id) * params.initial_states_c_stride;
    const int state_len = params.conv_state_len;
    const bool load_initial_state = kHasCache && kHasInitialStates && params.has_initial_state_ptr[batch_id];

    // Keep the sliding window in registers, with kNElts consecutive channels per thread.
    float x_vals[kWidth][kNElts] = {0};
    if (chunk_l_id == 0) {
        if (load_initial_state) {
            #pragma unroll
            for (int w = 0; w < kWidth - 1; ++w) {
                #pragma unroll
                for (int i = 0; i < kNElts; ++i) {
                    x_vals[w][i] = float(conv_states[index_t(i) * params.initial_states_c_stride
                        + index_t(state_len - (kWidth - 1) + w) * params.initial_states_l_stride]);
                }
            }
        }

        // Only the first chunk updates the cache. Cache channels can have arbitrary strides.
        if constexpr (kHasCache) {
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) {
                input_t *state = conv_states + index_t(i) * params.initial_states_c_stride;
                input_t *x_channel = x + index_t(i) * params.x_c_stride;
                if (seqlen < state_len) {
                    for (int s = 0; s < state_len - seqlen; ++s) {
                        state[index_t(s) * params.initial_states_l_stride] = load_initial_state
                            ? state[index_t(s + seqlen) * params.initial_states_l_stride] : input_t(0.f);
                    }
                }
                const int state_start = state_len > seqlen ? state_len - seqlen : 0;
                for (int s = state_start; s < state_len; ++s) {
                    state[index_t(s) * params.initial_states_l_stride] =
                        x_channel[index_t(seq_end - state_len + s) * params.x_l_stride];
                }
            }
        }
    } else {
        // Later chunks load their history from x, independently of the in-place cache update.
        #pragma unroll
        for (int w = 0; w < kWidth - 1; ++w) {
            input_t x_vals_load[kNElts];
            reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(
                x + (index_t(seq_start) + token_offset - (kWidth - 1) + w) * params.x_l_stride);
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) { x_vals[w][i] = float(x_vals_load[i]); }
        }
    }

    float bias_vals[kNElts];
    float weight_vals[kWidth][kNElts];
    #pragma unroll
    for (int i = 0; i < kNElts; ++i) {
        bias_vals[i] = params.bias_ptr == nullptr ? 0.f : float(reinterpret_cast<weight_t *>(params.bias_ptr)[channel_id + i]);
        #pragma unroll
        for (int w = 0; w < kWidth; ++w) {
            weight_vals[w][i] = float(weight[index_t(i) * params.weight_c_stride + index_t(w) * params.weight_width_stride]);
        }
    }

    for (int l = 0; l < segment_len; ++l) {
        input_t x_vals_load[kNElts];
        reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(
            x + (index_t(seq_start) + token_offset + l) * params.x_l_stride);
        #pragma unroll
        for (int i = 0; i < kNElts; ++i) { x_vals[kWidth - 1][i] = float(x_vals_load[i]); }

        input_t out_vals_store[kNElts];
        #pragma unroll
        for (int i = 0; i < kNElts; ++i) {
            float out_val = bias_vals[i];
            #pragma unroll
            for (int w = 0; w < kWidth; ++w) { out_val += weight_vals[w][i] * x_vals[w][i]; }
            if (params.silu_activation) { out_val = out_val / (1 + expf(-out_val)); }
            out_vals_store[i] = input_t(out_val);
        }
        *reinterpret_cast<vec_t *>(out + index_t(l) * params.out_l_stride) = reinterpret_cast<vec_t *>(out_vals_store)[0];

        #pragma unroll
        for (int w = 0; w < kWidth - 1; ++w) {
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) { x_vals[w][i] = x_vals[w + 1][i]; }
        }
    }
}

} // anonymous namespace


template<int kNThreads, int kWidth, typename input_t, typename weight_t, typename index_t>
void causal_conv1d_varlen_fwd_launch(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    BOOL_SWITCH(params.initial_states_ptr != nullptr, kHasCache, [&] {
        BOOL_SWITCH(params.has_initial_state_ptr != nullptr, kHasInitialStates, [&] {
            using Ktraits = Causal_conv1d_varlen_fwd_kernel_traits<kNThreads, kWidth, 64/* kBlockM */, 256/* kBlockN */, input_t, weight_t, index_t>;
            const int n_chunks_L = (params.max_seqlen + Ktraits::kBlockM - 1) / Ktraits::kBlockM;
            const int n_chunks_C = (params.dim + Ktraits::kBlockN - 1) / Ktraits::kBlockN;
            
            dim3 grid(params.batch, n_chunks_L, n_chunks_C);
            dim3 block(Ktraits::kNThreads);

            auto kernel = &causal_conv1d_fwd_kernel_hcu<Ktraits, kHasCache, kHasInitialStates>;
            kernel<<<grid, Ktraits::kNThreads, 0, stream>>>(params);
        
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    });
}


template<typename input_t, typename weight_t, typename index_t>
void causal_conv1d_varlen_fwd_cuda(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    if (params.width == 2) {
        causal_conv1d_varlen_fwd_launch<256, 2, input_t, weight_t, index_t>(params, stream);
    } else if (params.width == 3) {
        causal_conv1d_varlen_fwd_launch<256, 3, input_t, weight_t, index_t>(params, stream);
    } else if (params.width == 4) {
        causal_conv1d_varlen_fwd_launch<256, 4, input_t, weight_t, index_t>(params, stream);
    }
}

template<int kNThreads, int kWidth, int kNBytesPerLoad, typename input_t, typename weight_t, typename index_t>
void causal_conv1d_channellast_varlen_fwd_launch(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    BOOL_SWITCH(params.initial_states_ptr != nullptr, kHasCache, [&] {
        BOOL_SWITCH(params.has_initial_state_ptr != nullptr, kHasInitialStates, [&] {
            using Ktraits = Causal_conv1d_channellast_varlen_fwd_kernel_traits<kNThreads, kWidth, 64, kNBytesPerLoad, input_t, weight_t, index_t>;
            const int n_chunks_L = (params.max_seqlen + Ktraits::kBlockM - 1) / Ktraits::kBlockM;
            const int n_chunks_C = (params.dim + Ktraits::kBlockN - 1) / Ktraits::kBlockN;
            dim3 grid(params.batch, n_chunks_L, n_chunks_C);
            auto kernel = &causal_conv1d_channellast_varlen_fwd_kernel<Ktraits, kHasCache, kHasInitialStates>;
            kernel<<<grid, Ktraits::kNThreads, 0, stream>>>(params);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    });
}

template<int kNBytesPerLoad, typename input_t, typename weight_t, typename index_t>
void causal_conv1d_channellast_varlen_fwd_dispatch(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    constexpr int kNElts = kNBytesPerLoad / sizeof(input_t);
    // Sliced tensors may have unaligned data pointers or token strides.
    if (params.x_c_stride != 1 || params.out_c_stride != 1
        || params.x_l_stride % kNElts != 0 || params.out_l_stride % kNElts != 0
        || reinterpret_cast<uintptr_t>(params.x_ptr) % kNBytesPerLoad != 0
        || reinterpret_cast<uintptr_t>(params.out_ptr) % kNBytesPerLoad != 0) {
        causal_conv1d_varlen_fwd_cuda<input_t, weight_t, index_t>(params, stream);
        return;
    }
    if (params.width == 2) {
        causal_conv1d_channellast_varlen_fwd_launch<256, 2, kNBytesPerLoad, input_t, weight_t, index_t>(params, stream);
    } else if (params.width == 3) {
        causal_conv1d_channellast_varlen_fwd_launch<256, 3, kNBytesPerLoad, input_t, weight_t, index_t>(params, stream);
    } else if (params.width == 4) {
        causal_conv1d_channellast_varlen_fwd_launch<256, 4, kNBytesPerLoad, input_t, weight_t, index_t>(params, stream);
    }
}

template<typename input_t, typename weight_t, typename index_t>
void causal_conv1d_varlen_channellast_fwd_cuda(ConvParamsBaseT<index_t> &params, cudaStream_t stream) {
    if (params.dim >= 2048) {
        causal_conv1d_channellast_varlen_fwd_dispatch<16, input_t, weight_t, index_t>(params, stream);
    } else if (params.dim >= 1024) {
        causal_conv1d_channellast_varlen_fwd_dispatch<8, input_t, weight_t, index_t>(params, stream);
    } else if (params.dim >= 512) {
        causal_conv1d_channellast_varlen_fwd_dispatch<4, input_t, weight_t, index_t>(params, stream);
    } else {
        causal_conv1d_varlen_fwd_cuda<input_t, weight_t, index_t>(params, stream);
    }
}

#define INSTANTIATE_VARLEN_FWD(input_t, weight_t) \
    template void causal_conv1d_varlen_fwd_cuda<input_t, weight_t, uint32_t>( \
        ConvParamsBaseT<uint32_t> &params, cudaStream_t stream); \
    template void causal_conv1d_varlen_fwd_cuda<input_t, weight_t, int64_t>( \
        ConvParamsBaseT<int64_t> &params, cudaStream_t stream); \
    template void causal_conv1d_varlen_channellast_fwd_cuda<input_t, weight_t, uint32_t>( \
        ConvParamsBaseT<uint32_t> &params, cudaStream_t stream); \
    template void causal_conv1d_varlen_channellast_fwd_cuda<input_t, weight_t, int64_t>( \
        ConvParamsBaseT<int64_t> &params, cudaStream_t stream)

INSTANTIATE_VARLEN_FWD(float, float);
INSTANTIATE_VARLEN_FWD(at::Half, float);
INSTANTIATE_VARLEN_FWD(at::BFloat16, float);
INSTANTIATE_VARLEN_FWD(float, at::Half);
INSTANTIATE_VARLEN_FWD(at::Half, at::Half);
INSTANTIATE_VARLEN_FWD(at::BFloat16, at::Half);
INSTANTIATE_VARLEN_FWD(float, at::BFloat16);
INSTANTIATE_VARLEN_FWD(at::Half, at::BFloat16);
INSTANTIATE_VARLEN_FWD(at::BFloat16, at::BFloat16);

#undef INSTANTIATE_VARLEN_FWD
