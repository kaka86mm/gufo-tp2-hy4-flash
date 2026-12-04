// Expert-grouped MoE projections for prefill.
//
// The routed MMQ path reads one expert matrix per (token, expert) pair: with a
// 128-token chunk that is ~4 pairs per expert, i.e. 4x the weight traffic. These
// kernels group the pairs by expert, and one long-lived block walks every
// output row of an expert so its matrix is streamed exactly once per chunk and
// reused across all activations routed to that expert.
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#include "qfn_mmq_prelude.h"
#include "qfn_mmq.h"
namespace qfn_mmq {
#include "common.hpp"
#include "vecdotq.hpp"
}  // namespace qfn_mmq

namespace {

constexpr int kMaxGroup = 256; // pairs per expert (8k pairs / 512 experts)
constexpr int kBatch = 8;      // accumulators per pass

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffffffffffULL, v, off);
  return v;
}

__global__ void build_groups_kernel(const std::int32_t* __restrict__ ids,
                                    std::int32_t* __restrict__ gidx,
                                    std::uint32_t* __restrict__ gcnt,
                                    int n_pairs, int max_tok) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  const int e = ids[i];
  if (e < 0) return;
  const std::uint32_t slot = atomicAdd(&gcnt[e], 1u);
  if (static_cast<int>(slot) < max_tok) gidx[e * max_tok + slot] = i;
}

template <bool kQ4>
__global__ void moe_grouped_rows_kernel(
    const char* __restrict__ W, const qfn_mmq::block_q8_1* __restrict__ xq,
    const std::int32_t* __restrict__ gidx,
    const std::uint32_t* __restrict__ gcnt, float* __restrict__ out,
    int rows, int nblocks, int input_stride, int act_div) {
  const int e = blockIdx.x;
  int n = static_cast<int>(gcnt[e]);
  if (n <= 0) return;
  if (n > kMaxGroup) n = kMaxGroup;
  // Match llama.cpp MMVQ's per-type lane mapping exactly: Q4_K advances two
  // values per lane step, Q6_K only one.
  constexpr int qi = kQ4 ? QI4_K : QI6_K;
  constexpr int vdr = kQ4 ? VDR_Q4_K_Q8_1_MMVQ : VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr int kQK = 256;  // QK_K
  constexpr int kQK8 = 32;  // QK8_1
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int nwarps = blockDim.x / 32;
  const int iqs = vdr * (lane % (qi / vdr));
  const std::size_t block_bytes =
      kQ4 ? sizeof(qfn_mmq::block_q4_K) : sizeof(qfn_mmq::block_q6_K);
  for (int r = warp; r < rows; r += nwarps) {
    const char* wrow =
        W + (static_cast<std::size_t>(e) * rows + r) * nblocks * block_bytes;
    for (int t0 = 0; t0 < n; t0 += kBatch) {
      const int tn = n - t0 < kBatch ? n - t0 : kBatch;
      float acc[kBatch];
#pragma unroll
      for (int i = 0; i < kBatch; ++i) acc[i] = 0.0F;
      for (int kb = lane / (qi / vdr); kb < nblocks; kb += blocks_per_iter) {
#pragma unroll
        for (int t = 0; t < kBatch; ++t) {
          if (t >= tn) break;
          const int pair = gidx[e * kMaxGroup + t0 + t];
          const qfn_mmq::block_q8_1* y =
              xq + static_cast<std::size_t>(pair / act_div) * input_stride +
              kb * (kQK / kQK8);
          if constexpr (kQ4) {
            acc[t] += qfn_mmq::vec_dot_q4_K_q8_1(wrow, y, kb, iqs);
          } else {
            acc[t] += qfn_mmq::vec_dot_q6_K_q8_1(wrow, y, kb, iqs);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < kBatch; ++t) {
        if (t >= tn) break;
        const float v = WarpSum(acc[t]);
        const int pair = gidx[e * kMaxGroup + t0 + t];
        if (lane == 0) out[static_cast<std::size_t>(pair) * rows + r] = v;
      }
    }
  }
}

}  // namespace

extern "C" int hy4_moe_build_groups(const std::int32_t* ids,
                                    std::int32_t* gidx, std::uint32_t* gcnt,
                                    int n_pairs, int experts,
                                    hipStream_t stream) {
  if (ids == nullptr || gidx == nullptr || gcnt == nullptr || n_pairs <= 0 ||
      experts <= 0) {
    return 0;
  }
  (void)hipMemsetAsync(gcnt, 0, sizeof(std::uint32_t) * experts, stream);
  build_groups_kernel<<<(n_pairs + 127) / 128, 128, 0, stream>>>(
      ids, gidx, gcnt, n_pairs, kMaxGroup);
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    std::fprintf(stderr, "hy4_moe_build_groups: %s (pairs=%d experts=%d)\n",
                 hipGetErrorString(err), n_pairs, experts);
    return 0;
  }
  return 1;
}

extern "C" int hy4_moe_grouped_ffn(const void* W, int q4,
                                   const void* xq_f32, void* xq_out,
                                   const std::int32_t* ids,
                                   std::int32_t* gidx, std::uint32_t* gcnt,
                                   float* out, int rows, int K, int n_pairs,
                                   int experts, int pairs_per_token,
                                   int n_act_rows, int act_div,
                                   hipStream_t stream) {
  if (W == nullptr || xq_f32 == nullptr || ids == nullptr || gidx == nullptr ||
      gcnt == nullptr || out == nullptr || rows <= 0 || K <= 0 ||
      n_pairs <= 0 || experts <= 0 || pairs_per_token <= 0) {
    std::fprintf(stderr,
                 "hy4_moe_grouped_ffn: bad args W=%p x=%p ids=%p gidx=%p "
                 "gcnt=%p out=%p rows=%d K=%d pairs=%d experts=%d ppt=%d\n",
                 W, xq_f32, ids, static_cast<void*>(gidx),
                 static_cast<void*>(gcnt), out, rows, K, n_pairs, experts,
                 pairs_per_token);
    return 0;
  }
  const int input_stride = ((K + 511) / 512) * 512 / 32;
  if (n_act_rows <= 0) n_act_rows = n_pairs;
  if (n_act_rows > n_pairs) n_act_rows = n_pairs;
  const int qrc = qfn_mmq_quantize_q8_1(static_cast<const float*>(xq_f32),
                                        xq_out, n_act_rows, K, stream);
  if (qrc != 0) {
    std::fprintf(stderr, "hy4_moe_grouped_ffn: quantize rc=%d K=%d rows=%d\n",
                 qrc, K, n_act_rows);
    return 0;
  }
  if (hy4_moe_build_groups(ids, gidx, gcnt, n_pairs, experts, stream) == 0) {
    std::fprintf(stderr,
                 "hy4_moe_grouped_ffn: build_groups failed pairs=%d experts=%d "
                 "rows=%d K=%d\n",
                 n_pairs, experts, rows, K);
    return 0;
  }
  const int nblocks = K / 256;
  const dim3 grid(experts, 1, 1);
  if (q4 != 0) {
    moe_grouped_rows_kernel<true><<<grid, 256, 0, stream>>>(
        static_cast<const char*>(W),
        static_cast<const qfn_mmq::block_q8_1*>(xq_out), gidx, gcnt, out, rows,
        nblocks, input_stride, act_div);
  } else {
    moe_grouped_rows_kernel<false><<<grid, 256, 0, stream>>>(
        static_cast<const char*>(W),
        static_cast<const qfn_mmq::block_q8_1*>(xq_out), gidx, gcnt, out, rows,
        nblocks, input_stride, act_div);
  }
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    std::fprintf(stderr,
                 "hy4_moe_grouped_ffn<q4=%d>: launch failed: %s (rows=%d K=%d "
                 "pairs=%d n=%d)\n",
                 q4, hipGetErrorString(err), rows, K, n_pairs, n_act_rows);
    return 0;
  }
  return 1;
}

// ---------------------------------------------------------------------------
// DFly2 attentive correction: the gated block read.
//
// One block per head: the head's absorbed query scores the block's own keys,
// the sink and relative bias enter one softmax, and the value read is gated by
// tanh(gate_w [h;e] + gate_bias[slot]).  Previously this lived on the host:
// every slot copied the query, all block keys and the 32x6144 gate matrix back
// to the CPU and copied the result forward again, which dominated the B6 draft
// phase.  All operands stay on device here.

namespace {

constexpr int kDflyBlockThreads = 256;

__device__ __forceinline__ float DflyBlockReduce(float v, float* red) {
  const int tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  return red[0];
}

__global__ void dfly_corr_block_kernel(
    const float* __restrict__ qabs, const float* __restrict__ keys,
    float* __restrict__ att, const float* __restrict__ sink,
    const float* __restrict__ rel_bias, const float* __restrict__ gate_w,
    const float* __restrict__ gate_bias, const float* __restrict__ inputs,
    int block_slots, int heads, int latent, int kv_lora, int hidden2,
    float scale) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[kDflyBlockThreads];
  __shared__ float scores[16];
  __shared__ float gate_s;
  const float* qh = qabs + static_cast<std::size_t>(h) * latent;

  for (int j = 0; j < block_slots; ++j) {
    const float* kj = keys + static_cast<std::size_t>(j) * latent;
    float dot = 0.0F;
    for (int d = tid; d < latent; d += blockDim.x) dot += qh[d] * kj[d];
    dot = DflyBlockReduce(dot, red);
    if (tid == 0) {
      // Slot distance j -> block_slots-1-j, as the reference's table.
      scores[j] = dot * scale +
                  rel_bias[static_cast<std::size_t>(h) * 16 +
                           (block_slots - 1 - j)];
    }
    __syncthreads();
  }

  if (tid == 0) {
    float mx = sink[h];
    for (int j = 0; j < block_slots; ++j) mx = fmaxf(mx, scores[j]);
    float sum = __expf(sink[h] - mx);
    for (int j = 0; j < block_slots; ++j) {
      scores[j] = __expf(scores[j] - mx);
      sum += scores[j];
    }
    const float inv = 1.0F / sum;
    for (int j = 0; j < block_slots; ++j) scores[j] *= inv;
    float a = 0.0F;
    for (int d = 0; d < hidden2; ++d) {
      a += gate_w[static_cast<std::size_t>(h) * hidden2 + d] * inputs[d];
    }
    gate_s = tanhf(a + gate_bias[static_cast<std::size_t>(h) * 16 +
                                (block_slots - 1)]);
  }
  __syncthreads();

  float* out = att + static_cast<std::size_t>(h) * kv_lora;
  for (int d = tid; d < kv_lora; d += blockDim.x) {
    float v = 0.0F;
    for (int j = 0; j < block_slots; ++j) {
      v += scores[j] * keys[static_cast<std::size_t>(j) * latent + d];
    }
    out[d] += v * gate_s;
  }
}

}  // namespace

extern "C" int hy4_dfly_corr_block(const float* qabs, const float* keys,
                                   float* att, const float* sink,
                                   const float* rel_bias, const float* gate_w,
                                   const float* gate_bias, const float* inputs,
                                   std::uint32_t block_slots,
                                   std::uint32_t heads, std::uint32_t latent,
                                   std::uint32_t kv_lora,
                                   std::uint32_t hidden2, float scale) {
  if (qabs == nullptr || keys == nullptr || att == nullptr ||
      sink == nullptr || rel_bias == nullptr || gate_w == nullptr ||
      gate_bias == nullptr || inputs == nullptr || block_slots == 0 ||
      block_slots > 16 || heads == 0 || latent == 0 || kv_lora == 0 ||
      kv_lora > latent || hidden2 == 0) {
    return 0;
  }
  dfly_corr_block_kernel<<<heads, kDflyBlockThreads>>>(
      qabs, keys, att, sink, rel_bias, gate_w, gate_bias, inputs,
      static_cast<int>(block_slots), static_cast<int>(heads),
      static_cast<int>(latent), static_cast<int>(kv_lora),
      static_cast<int>(hidden2), scale);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
