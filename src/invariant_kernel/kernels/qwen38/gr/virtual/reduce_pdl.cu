// Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
// SPDX-License-Identifier: MIT
//
// Deterministic ascending FP32 split-K reducer for GR wide shapes with PDL.

#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float4 ld_global_v4_f32(const float4* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float lo, float hi) {
  // PTX cvt.rn.bf16x2.f32 d, a, b packs a into d[31:16] and b into d[15:0].
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ void st_global_v2_u32(uint2* p, uint2 v) {
  asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

template <int SPLIT_K, bool PACKED_OUT>
__global__ void gr_split_k_reduce_pdl_kernel(
    const float4* __restrict__ ws,
    uint2* __restrict__ out,
    int64_t total_vec,
    int n4,
    int out_stride4) {
  const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vec_idx >= total_vec) return;
  uint2* out_ptr = out + (PACKED_OUT ? vec_idx : (vec_idx / n4) * out_stride4 + (vec_idx % n4));
  const float4* ws_ptr = ws + vec_idx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  float4 vals[SPLIT_K];
#pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {
    vals[s] = ld_global_v4_f32(ws_ptr + static_cast<int64_t>(s) * total_vec);
  }
  float4 acc = vals[0];
#pragma unroll
  for (int s = 1; s < SPLIT_K; ++s) {
    acc.x = __fadd_rn(acc.x, vals[s].x);
    acc.y = __fadd_rn(acc.y, vals[s].y);
    acc.z = __fadd_rn(acc.z, vals[s].z);
    acc.w = __fadd_rn(acc.w, vals[s].w);
  }
  const uint2 packed{f32x2_to_bf16x2_rn(acc.x, acc.y), f32x2_to_bf16x2_rn(acc.z, acc.w)};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  st_global_v2_u32(out_ptr, packed);
}

template <int SPLIT_K, bool PACKED_OUT>
static inline int launch_impl(
    const float4* ws, uint2* out, int64_t total_vec, int n4, int out_stride4, cudaStream_t stream) {
  constexpr int kThreads = 128;
  const unsigned int blocks = static_cast<unsigned int>((total_vec + kThreads - 1) / kThreads);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks, 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(
      &cfg, gr_split_k_reduce_pdl_kernel<SPLIT_K, PACKED_OUT>, ws, out, total_vec, n4, out_stride4));
}

}  // namespace

extern "C" int launch_gr_split_k_reduce_pdl(
    const float* ws, void* out_bf16, int m, int n, int out_stride, int split_k, int64_t stream_ptr) {
  if (m <= 0 || n <= 0) return 0;
  if (!ws || !out_bf16 || (n & 3) || (out_stride & 3) || out_stride < n) return 1;
  if ((reinterpret_cast<uintptr_t>(ws) & 15u) || (reinterpret_cast<uintptr_t>(out_bf16) & 7u)) return 1;
  const int n4 = n >> 2;
  const int out_stride4 = out_stride >> 2;
  const int64_t total_vec = static_cast<int64_t>(m) * n4;
  const auto* ws_v4 = reinterpret_cast<const float4*>(ws);
  auto* out_v2 = reinterpret_cast<uint2*>(out_bf16);
  auto stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr));
  if (split_k == 10) {
    return out_stride == n ? launch_impl<10, true>(ws_v4, out_v2, total_vec, n4, out_stride4, stream)
                           : launch_impl<10, false>(ws_v4, out_v2, total_vec, n4, out_stride4, stream);
  }
  if (split_k == 8) {
    return out_stride == n ? launch_impl<8, true>(ws_v4, out_v2, total_vec, n4, out_stride4, stream)
                           : launch_impl<8, false>(ws_v4, out_v2, total_vec, n4, out_stride4, stream);
  }
  return 1;
}
