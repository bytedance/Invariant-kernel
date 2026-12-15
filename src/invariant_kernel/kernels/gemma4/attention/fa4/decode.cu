// Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
// Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
// SPDX-License-Identifier: BSD-3-Clause
//
// This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
//
// Original file was released under the BSD 3-Clause License, with the full
// license text available at src/invariant_kernel/kernels/gemma4/attention/fa4/LICENSE.flash-attention.
//
// This modified file is released under the same license.

// Phase-specific BF16 attention. Scalar recurrence follows pinned FA4b19.
// Warp MMA mapping independently follows the PTX m16n8k16 operand contract.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float ex2(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float ex2_noftz(float x) {
  float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float lg2(float x) {
  float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float rcp(float x) {
  float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ int sw(int row, int col, int width=512) {
  return row*width+(col^((row&(width==32?3:7))*8));
}
__device__ __forceinline__ uint32_t pair16(uint16_t a, uint16_t b) {
  return uint32_t(a) | (uint32_t(b) << 16);
}
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1,
                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int THREADS, bool CHECK_BOUNDS>
__device__ __forceinline__ void cp_async_tile(
    const uint16_t* __restrict__ gbase, int64_t stride1, uint16_t* __restrict__ sbase,
    int tile_tok_base, int nk, int tid) {
  constexpr int TOK_PER_STEP = THREADS / 64;
  constexpr int STEPS = 32 / TOK_PER_STEP;
  const int r0 = tid >> 6;
  const int col = (tid & 63) * 8;
  const uint16_t* gptr = gbase + int64_t(r0) * stride1 + col;
  #pragma unroll
  for (int s = 0; s < STEPS; ++s) {
    const int row = s * TOK_PER_STEP + r0;
    const uint32_t sd = uint32_t(__cvta_generic_to_shared(
        sbase + row * 512 + (col ^ ((row & 7) * 8))));
    if constexpr (CHECK_BOUNDS) {
      const int bytes = (tile_tok_base + row < nk) ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sd), "l"(gptr), "r"(bytes));
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(gptr));
    }
    gptr += int64_t(TOK_PER_STEP) * stride1;
  }
}

// Mode 0: legacy debug partials (partial0/1 [256] + plse0/1)
// Mode 1: direct single-split output (BF16 direct_out + FP32 direct_lse)
// Mode 2: fused multi-split output (contiguous D=512 partial0 + split-contiguous plse0)
template <int NUM_WARPS, int SLOTS, int MODE>
__global__ __launch_bounds__(NUM_WARPS * 32) void phase_decode_opt(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    float* __restrict__ partial0, float* __restrict__ partial1,
    float* __restrict__ plse0, float* __restrict__ plse1,
    uint16_t* __restrict__ direct_out, float* __restrict__ direct_lse,
    const int* __restrict__ table, const int* __restrict__ usedq,
    const int* __restrict__ usedk,
    int B, int Qcap, int Kcap, int page, int table_width, int region,
    int64_t ks0, int64_t ks1, int64_t ks2,
    int64_t vs0, int64_t vs1, int64_t vs2) {
  constexpr int NUM_THREADS = NUM_WARPS * 32;
  constexpr int M_PER_WARP = 32 / NUM_WARPS;
  const int tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, t=lane%4;
  const int qi=blockIdx.x/2, kh=blockIdx.x%2, batch=blockIdx.y, split=blockIdx.z;
  const int nq=usedq?usedq[batch]:Qcap, nk=usedk?usedk[batch]:Kcap;
  const int pos=nk-nq+qi, begin=split*region;
  const int visible=pos+1;
  const int end=min(min(nk,visible),begin+region);
  const int64_t rowbase=((int64_t(split)*B+batch)*Qcap+qi)*16+kh*8;
  if(qi>=nq || begin>=end) {
    if constexpr (MODE == 1) {
      uint4* out_v4 = reinterpret_cast<uint4*>(direct_out + ((int64_t(batch)*Qcap+qi)*16+kh*8)*512);
      const uint4 z = make_uint4(0, 0, 0, 0);
      for (int i = tid; i < 8 * 512 / 8; i += NUM_THREADS) out_v4[i] = z;
      if (tid < 8) direct_lse[(int64_t(batch)*Qcap+qi)*16+kh*8+tid] = -INFINITY;
    } else if constexpr (MODE == 2) {
      if (tid < 8) {
        const int64_t row = (int64_t(batch)*Qcap+qi)*16+kh*8+tid;
        plse0[row * gridDim.z + split] = -INFINITY;
      }
    } else {
      for(int i=tid;i<8*512;i+=NUM_THREADS) {
        const int d=i%512;
        (d<256?partial0:partial1)[(rowbase+i/512)*256+d%256]=0.f;
      }
      if(tid<8) {
        const int64_t ix=((int64_t(split)*B+batch)*16+kh*8+tid)*Qcap+qi;
        plse0[ix]=-INFINITY;plse1[ix]=-INFINITY;
      }
    }
    return;
  }
  extern __shared__ __align__(16) unsigned char memory[];
  auto sq=reinterpret_cast<uint16_t*>(memory);
  auto kv_slots=sq+8*512;
  auto sp=kv_slots+SLOTS*32*512;
  auto score=reinterpret_cast<float*>(sp+8*32);
  auto maxima=score+8*36; auto sums=maxima+8; auto alpha=sums+8; auto inverse=alpha+8;
  for(int i=tid;i<8*512/8;i+=NUM_THREADS)
    reinterpret_cast<uint4*>(sq)[i^((i/64)&7)]=reinterpret_cast<const uint4*>(Q+((int64_t(batch)*Qcap+qi)*16+kh*8)*512)[i];
  if(tid<8) { maxima[tid]=-INFINITY; sums[tid]=0.f; }
  float acc[M_PER_WARP][4]={};
  const int page_shift = table ? (__ffs(page) - 1) : 0;
  const int page_mask = page - 1;
  const int first = begin / 32;
  const int last = (end - 1) / 32;
  const uint16_t* __restrict__ K_kh = K + int64_t(kh) * ks2;
  const uint16_t* __restrict__ V_kh = V + int64_t(kh) * vs2;
  const int* __restrict__ tbl_b = table ? (table + int64_t(batch) * table_width) : nullptr;
  auto get_kv_ptrs = [&](int tile_idx, const uint16_t*& kp, const uint16_t*& vp) __attribute__((always_inline)) {
    const int tok0 = tile_idx * 32;
    const int outer = tbl_b ? tbl_b[tok0 >> page_shift] : batch;
    const int inner = tbl_b ? (tok0 & page_mask) : tok0;
    kp = K_kh + int64_t(outer) * ks0 + int64_t(inner) * ks1;
    vp = V_kh + int64_t(outer) * vs0 + int64_t(inner) * vs1;
  };
  int sK = 0, sV = 1, sFree = 2;
  {
    const uint16_t *kp0, *vp0;
    get_kv_ptrs(last, kp0, vp0);
    cp_async_tile<NUM_THREADS, true>(kp0, ks1, kv_slots + sK * (32 * 512), last * 32, nk, tid);
    asm volatile("cp.async.commit_group;");
    cp_async_tile<NUM_THREADS, true>(vp0, vs1, kv_slots + sV * (32 * 512), last * 32, nk, tid);
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
  }
  for(int tile=last;tile>=first;--tile) {
    const bool has_next = (tile > first);
    const uint16_t *kp_next = nullptr, *vp_next = nullptr;
    if (has_next) {
      get_kv_ptrs(tile - 1, kp_next, vp_next);
      cp_async_tile<NUM_THREADS, false>(kp_next, ks1, kv_slots + sFree * (32 * 512), 0, nk, tid);
      asm volatile("cp.async.commit_group;");
    }
    uint16_t* sk = kv_slots + sK * (32 * 512);
    uint16_t* sv = kv_slots + sV * (32 * 512);
    if(warp<2) {
    float dots[4]={};
    const int r=warp*16+g;
    #pragma unroll
    for(int k=0;k<512;k+=16) {
      uint32_t aa[4], bb[2];
      uint32_t ap=uint32_t(__cvta_generic_to_shared(sk+sw(warp*16+lane%16,k+(lane/16)*8)));
      uint32_t bp=uint32_t(__cvta_generic_to_shared(sq+sw(lane%8,k+((lane/8)%2)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(aa[0]),"=r"(aa[1]),"=r"(aa[2]),"=r"(aa[3]) : "r"(ap));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
          : "=r"(bb[0]),"=r"(bb[1]) : "r"(bp));
      mma(dots,aa[0],aa[1],aa[2],aa[3],bb[0],bb[1]);
    }
    score[(t*2)*36+r]=dots[0]; score[(t*2+1)*36+r]=dots[1];
    score[(t*2)*36+r+8]=dots[2]; score[(t*2+1)*36+r+8]=dots[3];
    }
    if(tid<64) {
      asm volatile("bar.sync 1, 64;");
      const int h=tid/8, c=tid%8;
      constexpr float scale=1.4426950408889634f; // Gemma Q is already scaled; attention scale1
      float values[4], maximum=maxima[h];
      #pragma unroll
      for(int j=0;j<4;++j) {
        int col=c+j*8;
        values[j]=(tile*32+col<end)?score[h*36+col]:-INFINITY;
        maximum=fmaxf(maximum,values[j]);
      }
      maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,4,8));
      maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,2,8));
      maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,1,8));
      float safe=maximum==-INFINITY?0.f:maximum;
      float a=0.f;
      if(tile!=last) {
        float change=__fmul_rn(__fsub_rn(maxima[h],safe),scale);
        a=ex2(change);
        if(change>=-8.f) { maximum=maxima[h]; safe=maximum; a=1.f; }
      }
      float bias=__fsub_rn(0.f,__fmul_rn(safe,scale));
      #pragma unroll
      for(int j=0;j<4;++j) {
        values[j]=ex2(__fmaf_rn(values[j],scale,bias));
        sp[sw(h,c+j*8,32)]=__bfloat16_as_ushort(__float2bfloat16_rn(values[j]));
      }
      // FA4 fadd_reduce: eight serial chains; old sum joins chain0 first.
      float sum=values[0];
      if(tile!=last) sum=__fadd_rn(c==0?__fmul_rn(sums[h],a):0.f,sum);
      #pragma unroll
      for(int j=1;j<4;++j) sum=__fadd_rn(sum,values[j]);
      sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2,8));
      sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,4,8));
      sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1,8));
      // All lanes must finish reading the old shared statistics before overwrite.
      __syncwarp();
      if(c==0) { maxima[h]=maximum; sums[h]=sum; alpha[h]=a; }
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    if (has_next) {
      cp_async_tile<NUM_THREADS, false>(vp_next, vs1, kv_slots + sK * (32 * 512), 0, nk, tid);
      asm volatile("cp.async.commit_group;");
    }
    if (tile != last) {
      const float a0 = alpha[t * 2];
      const float a1 = alpha[t * 2 + 1];
      #pragma unroll
      for (int m = 0; m < M_PER_WARP; ++m) {
        acc[m][0] = __fmul_rn(acc[m][0], a0);
        acc[m][1] = __fmul_rn(acc[m][1], a1);
        acc[m][2] = __fmul_rn(acc[m][2], a0);
        acc[m][3] = __fmul_rn(acc[m][3], a1);
      }
    }
    #pragma unroll
    for(int m=0;m<M_PER_WARP;++m) {
      const int d_base = warp * (M_PER_WARP * 16) + m * 16;
      #pragma unroll
      for(int k=0;k<32;k+=16) {
        uint32_t aa[4], bb[2];
        uint32_t ap=uint32_t(__cvta_generic_to_shared(sv+sw(k+lane%8+(lane/16)*8,d_base+((lane/8)%2)*8)));
        uint32_t bp=uint32_t(__cvta_generic_to_shared(sp+sw(lane%8,k+((lane/8)%2)*8,32)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(aa[0]),"=r"(aa[1]),"=r"(aa[2]),"=r"(aa[3]) : "r"(ap));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(bb[0]),"=r"(bb[1]) : "r"(bp));
        mma(acc[m],aa[0],aa[1],aa[2],aa[3],bb[0],bb[1]);
      }
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      int oldK = sK; sK = sFree; sFree = sV; sV = oldK;
    }
  }
  if(tid<8) {
    const float s = sums[tid];
    const float m = maxima[tid];
    const bool valid_row = (m != -INFINITY) && (s > 0.f);
    inverse[tid] = valid_row ? rcp(s) : 0.f;
    float lse_val = -INFINITY;
    if (valid_row) {
      float logsum = __fmaf_rn(m, 1.4426950408889634f, lg2(s));
      lse_val = __fmul_rn(logsum, 0.6931471805599453f);
    }
    if constexpr (MODE == 1) {
      direct_lse[(int64_t(batch)*Qcap+qi)*16+kh*8+tid] = lse_val;
    } else if constexpr (MODE == 2) {
      const int64_t row = (int64_t(batch)*Qcap+qi)*16+kh*8+tid;
      plse0[row * gridDim.z + split] = lse_val;
    } else {
      const int64_t ix=((int64_t(split)*B+batch)*16+kh*8+tid)*Qcap+qi;
      plse0[ix] = lse_val; plse1[ix] = lse_val;
    }
  }
  __syncthreads();
  const float inv0 = inverse[t * 2];
  const float inv1 = inverse[t * 2 + 1];
  if constexpr (MODE == 1) {
    uint16_t* s_out = kv_slots;
    #pragma unroll
    for(int m=0;m<M_PER_WARP;++m) {
      const int d = warp*(M_PER_WARP*16)+m*16+g;
      float v0 = __fmul_rn(acc[m][0], inv0); if (v0 == 0.f) v0 = 0.f;
      float v1 = __fmul_rn(acc[m][1], inv1); if (v1 == 0.f) v1 = 0.f;
      float v2 = __fmul_rn(acc[m][2], inv0); if (v2 == 0.f) v2 = 0.f;
      float v3 = __fmul_rn(acc[m][3], inv1); if (v3 == 0.f) v3 = 0.f;
      s_out[(t*2)*520 + d]       = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
      s_out[(t*2+1)*520 + d]     = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
      s_out[(t*2)*520 + d + 8]   = __bfloat16_as_ushort(__float2bfloat16_rn(v2));
      s_out[(t*2+1)*520 + d + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(v3));
    }
    __syncthreads();
    uint4* out_v4 = reinterpret_cast<uint4*>(direct_out + ((int64_t(batch)*Qcap+qi)*16+kh*8)*512);
    const uint4* s_v4 = reinterpret_cast<const uint4*>(s_out);
    #pragma unroll
    for (int i = tid; i < 8 * 64; i += NUM_THREADS) {
      const int h = i >> 6;
      const int c = i & 63;
      out_v4[i] = s_v4[h * 65 + c];
    }
  } else if constexpr (MODE == 2) {
    float* s_out = reinterpret_cast<float*>(kv_slots);
    #pragma unroll
    for(int m=0;m<M_PER_WARP;++m) {
      const int d = warp*(M_PER_WARP*16)+m*16+g;
      s_out[(t*2)*520 + d]       = __fmul_rn(acc[m][0], inv0);
      s_out[(t*2+1)*520 + d]     = __fmul_rn(acc[m][1], inv1);
      s_out[(t*2)*520 + d + 8]   = __fmul_rn(acc[m][2], inv0);
      s_out[(t*2+1)*520 + d + 8] = __fmul_rn(acc[m][3], inv1);
    }
    __syncthreads();
    float4* p_v4 = reinterpret_cast<float4*>(partial0 + (rowbase * 512));
    const float4* s_v4 = reinterpret_cast<const float4*>(s_out);
    #pragma unroll
    for (int i = tid; i < 8 * 128; i += NUM_THREADS) {
      const int h = i >> 7;
      const int c = i & 127;
      p_v4[i] = s_v4[h * 130 + c];
    }
  } else {
    #pragma unroll
    for(int m=0;m<M_PER_WARP;++m) {
      int d=warp*(M_PER_WARP*16)+m*16+g;
      float* partial=d<256?partial0:partial1;
      d%=256;
      partial[(rowbase+t*2)*256+d]=__fmul_rn(acc[m][0],inv0);
      partial[(rowbase+t*2+1)*256+d]=__fmul_rn(acc[m][1],inv1);
      partial[(rowbase+t*2)*256+d+8]=__fmul_rn(acc[m][2],inv0);
      partial[(rowbase+t*2+1)*256+d+8]=__fmul_rn(acc[m][3],inv1);
    }
  }
}

template <int MODE>
__global__ __launch_bounds__(256, 1) void phase_decode_batch4(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    float* __restrict__ partial0, float* __restrict__ plse0,
    uint16_t* __restrict__ direct_out, float* __restrict__ direct_lse,
    const int* __restrict__ table, const int* __restrict__ usedq,
    const int* __restrict__ usedk,
    int B, int Qcap, int Kcap, int page, int table_width, int region,
    int64_t ks0, int64_t ks1, int64_t ks2,
    int64_t vs0, int64_t vs1, int64_t vs2) {
  constexpr int NUM_THREADS = 256;
  constexpr int M_PER_WARP = 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int qi = blockIdx.x >> 1, kh = blockIdx.x & 1, batch = blockIdx.y, split = blockIdx.z;
  const int nq = usedq ? usedq[batch] : Qcap;
  const int nk = usedk ? usedk[batch] : Kcap;
  const int pos = nk - nq + qi, begin = split * region;
  const int visible = pos + 1;
  const int end = min(min(nk, visible), begin + region);
  const int64_t rowbase = ((int64_t(split) * B + batch) * Qcap + qi) * 16 + kh * 8;
  if (qi >= nq || begin >= end) {
    if constexpr (MODE == 1) {
      uint4* out_v4 = reinterpret_cast<uint4*>(direct_out + ((int64_t(batch) * Qcap + qi) * 16 + kh * 8) * 512);
      const uint4 z = make_uint4(0, 0, 0, 0);
      for (int i = tid; i < 8 * 512 / 8; i += NUM_THREADS) out_v4[i] = z;
      if (tid < 8) direct_lse[(int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid] = -INFINITY;
    } else {
      if (tid < 8) {
        const int64_t row = (int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid;
        plse0[row * gridDim.z + split] = -INFINITY;
      }
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char memory[];
  auto sq = reinterpret_cast<uint16_t*>(memory);
  auto kv_slots = sq + 8 * 512;
  auto sp = kv_slots + 6 * 32 * 512;
  auto scores = reinterpret_cast<float*>(sp + 4 * 8 * 32);
  auto maxima = scores + 4 * 8 * 36;
  auto sums = maxima + 8;
  auto alpha = sums + 8;       // [4 * 8]
  auto inverse = alpha + 32;

  for (int i = tid; i < 8 * 512 / 8; i += NUM_THREADS) {
    reinterpret_cast<uint4*>(sq)[i ^ ((i / 64) & 7)] =
        reinterpret_cast<const uint4*>(Q + ((int64_t(batch) * Qcap + qi) * 16 + kh * 8) * 512)[i];
  }
  if (tid < 8) { maxima[tid] = -INFINITY; sums[tid] = 0.f; }

  float acc[M_PER_WARP][4] = {};
  const int page_shift = table ? (__ffs(page) - 1) : 0;
  const int page_mask = page - 1;
  const int first = begin / 32;
  const int last = (end - 1) / 32;
  const uint16_t* __restrict__ K_kh = K + int64_t(kh) * ks2;
  const uint16_t* __restrict__ V_kh = V + int64_t(kh) * vs2;
  const int* __restrict__ tbl_b = table ? (table + int64_t(batch) * table_width) : nullptr;
  auto get_kv_ptrs = [&](int tile_idx, const uint16_t*& kp, const uint16_t*& vp) __attribute__((always_inline)) {
    const int tok0 = tile_idx * 32;
    const int outer = tbl_b ? tbl_b[tok0 >> page_shift] : batch;
    const int inner = tbl_b ? (tok0 & page_mask) : tok0;
    kp = K_kh + int64_t(outer) * ks0 + int64_t(inner) * ks1;
    vp = V_kh + int64_t(outer) * vs0 + int64_t(inner) * vs1;
  };
  auto mod6 = [](int x) __attribute__((always_inline)) { return x >= 6 ? (x - 6) : x; };

  // Prologue: load first batch K[0..n0-1] into slots 0..n0-1, plus V[0..min(1,n0-1)] into slots 4..5.
  {
    const int n0 = min(4, last - first + 1);
    const uint16_t *kp, *vp;
    get_kv_ptrs(last, kp, vp);
    cp_async_tile<NUM_THREADS, true>(kp, ks1, kv_slots + 0 * (32 * 512), last * 32, nk, tid);
    const uint16_t *vp0 = vp, *vp1 = nullptr;
    for (int j = 1; j < n0; ++j) {
      get_kv_ptrs(last - j, kp, vp);
      cp_async_tile<NUM_THREADS, false>(kp, ks1, kv_slots + j * (32 * 512), 0, nk, tid);
      if (j == 1) vp1 = vp;
    }
    asm volatile("cp.async.commit_group;");
    cp_async_tile<NUM_THREADS, true>(vp0, vs1, kv_slots + 4 * (32 * 512), last * 32, nk, tid);
    if (n0 >= 2) {
      cp_async_tile<NUM_THREADS, false>(vp1, vs1, kv_slots + 5 * (32 * 512), 0, nk, tid);
    }
    asm volatile("cp.async.commit_group;");
  }

  // Wait for sq store, cache all 32 K-slices of Q in registers while prologue K/V cp.async runs!
  __syncthreads();
  uint32_t qb[32][2];
  {
    const int r_q = lane & 7;
    const int k_sub = ((lane >> 3) & 1) * 8;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
      uint32_t bp = uint32_t(__cvta_generic_to_shared(sq + sw(r_q, ki * 16 + k_sub)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
          : "=r"(qb[ki][0]), "=r"(qb[ki][1]) : "r"(bp));
    }
  }
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncthreads();

  int ring = 0;
  for (int b_tile = last; b_tile >= first; b_tile -= 4) {
    const int n_b = min(4, b_tile - first + 1);
    const bool has_next = (b_tile - 4 >= first);
    const int next_n = has_next ? min(4, (b_tile - 4) - first + 1) : 0;
    const int k_slot[4] = {ring, mod6(ring + 1), mod6(ring + 2), mod6(ring + 3)};
    const int v_slot[4] = {mod6(ring + 4), mod6(ring + 5), ring, mod6(ring + 1)};

    // 4-way parallel QK512 across all 8 warps (4 warp-pairs).
    const int pair = warp >> 1;
    const int subw = warp & 1;
    if (pair < n_b) {
      uint16_t* sk = kv_slots + k_slot[pair] * (32 * 512);
      float* sc = scores + pair * (8 * 36);
      float dots[4] = {};
      const int r = subw * 16 + g;
      const int k_r = subw * 16 + (lane & 15);
      const int k_c = (lane >> 4) * 8;
      #pragma unroll
      for (int ki = 0; ki < 32; ++ki) {
        uint32_t aa[4];
        uint32_t ap = uint32_t(__cvta_generic_to_shared(sk + sw(k_r, ki * 16 + k_c)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(aa[0]), "=r"(aa[1]), "=r"(aa[2]), "=r"(aa[3]) : "r"(ap));
        mma(dots, aa[0], aa[1], aa[2], aa[3], qb[ki][0], qb[ki][1]);
      }
      sc[(t * 2) * 36 + r] = dots[0];
      sc[(t * 2 + 1) * 36 + r] = dots[1];
      sc[(t * 2) * 36 + r + 8] = dots[2];
      sc[(t * 2 + 1) * 36 + r + 8] = dots[3];
    }
    __syncthreads();

    // k_slot[0..3] are now free! Issue V[2..3] into v_slot[2..3] (= k_slot[0..1]),
    // and next K[0..1] into k_slot[2..3] while softmax(0..n_b-1) runs in warps 0..1!
    if (n_b >= 3) {
      const uint16_t *kp_tmp, *vp2;
      get_kv_ptrs(b_tile - 2, kp_tmp, vp2);
      cp_async_tile<NUM_THREADS, false>(vp2, vs1, kv_slots + v_slot[2] * (32 * 512), 0, nk, tid);
      if (n_b == 4) {
        const uint16_t* vp3;
        get_kv_ptrs(b_tile - 3, kp_tmp, vp3);
        cp_async_tile<NUM_THREADS, false>(vp3, vs1, kv_slots + v_slot[3] * (32 * 512), 0, nk, tid);
      }
      asm volatile("cp.async.commit_group;");
    }
    if (has_next) {
      const uint16_t *kn0, *kn1, *vp_u;
      get_kv_ptrs(b_tile - 4, kn0, vp_u);
      cp_async_tile<NUM_THREADS, false>(kn0, ks1, kv_slots + k_slot[2] * (32 * 512), 0, nk, tid);
      if (next_n >= 2) {
        get_kv_ptrs(b_tile - 5, kn1, vp_u);
        cp_async_tile<NUM_THREADS, false>(kn1, ks1, kv_slots + k_slot[3] * (32 * 512), 0, nk, tid);
      }
      asm volatile("cp.async.commit_group;");
    }

    auto run_softmax_k = [&](int k_idx, int tile_idx) __attribute__((always_inline)) {
      if (tid < 64) {
        const int h = tid >> 3, c = tid & 7;
        constexpr float scale = 1.4426950408889634f;
        const float* sc_row = scores + k_idx * (8 * 36) + h * 36;
        uint16_t* sp_cur = sp + k_idx * (8 * 32);
        float* alpha_cur = alpha + k_idx * 8;
        float values[4], maximum = maxima[h];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int col = c + j * 8;
          values[j] = (tile_idx * 32 + col < end) ? sc_row[col] : -INFINITY;
          maximum = fmaxf(maximum, values[j]);
        }
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 4, 8));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2, 8));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1, 8));
        float safe = maximum == -INFINITY ? 0.f : maximum;
        float a = 0.f;
        if (tile_idx != last) {
          float change = __fmul_rn(__fsub_rn(maxima[h], safe), scale);
          a = ex2(change);
          if (change >= -8.f) { maximum = maxima[h]; safe = maximum; a = 1.f; }
        }
        float bias = __fsub_rn(0.f, __fmul_rn(safe, scale));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          values[j] = ex2(__fmaf_rn(values[j], scale, bias));
          sp_cur[sw(h, c + j * 8, 32)] = __bfloat16_as_ushort(__float2bfloat16_rn(values[j]));
        }
        float sum = values[0];
        if (tile_idx != last) sum = __fadd_rn(c == 0 ? __fmul_rn(sums[h], a) : 0.f, sum);
        #pragma unroll
        for (int j = 1; j < 4; ++j) sum = __fadd_rn(sum, values[j]);
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 2, 8));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 4, 8));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 1, 8));
        __syncwarp();
        if (c == 0) { maxima[h] = maximum; sums[h] = sum; alpha_cur[h] = a; }
      }
    };

    auto run_pv_k = [&](int k_idx, int tile_idx) __attribute__((always_inline)) {
      uint16_t* sp_cur = sp + k_idx * (8 * 32);
      const float* alpha_cur = alpha + k_idx * 8;
      uint16_t* sv = kv_slots + v_slot[k_idx] * (32 * 512);
      if (tile_idx != last) {
        const float a0 = alpha_cur[t * 2];
        const float a1 = alpha_cur[t * 2 + 1];
        #pragma unroll
        for (int m = 0; m < M_PER_WARP; ++m) {
          acc[m][0] = __fmul_rn(acc[m][0], a0);
          acc[m][1] = __fmul_rn(acc[m][1], a1);
          acc[m][2] = __fmul_rn(acc[m][2], a0);
          acc[m][3] = __fmul_rn(acc[m][3], a1);
        }
      }
      #pragma unroll
      for (int m = 0; m < M_PER_WARP; ++m) {
        const int d_base = warp * (M_PER_WARP * 16) + m * 16;
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
          uint32_t aa[4], bb[2];
          uint32_t ap = uint32_t(__cvta_generic_to_shared(sv + sw(k + lane % 8 + (lane / 16) * 8, d_base + ((lane / 8) % 2) * 8)));
          uint32_t bp = uint32_t(__cvta_generic_to_shared(sp_cur + sw(lane % 8, k + ((lane / 8) % 2) * 8, 32)));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
              : "=r"(aa[0]), "=r"(aa[1]), "=r"(aa[2]), "=r"(aa[3]) : "r"(ap));
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
              : "=r"(bb[0]), "=r"(bb[1]) : "r"(bp));
          mma(acc[m], aa[0], aa[1], aa[2], aa[3], bb[0], bb[1]);
        }
      }
    };

    run_softmax_k(0, b_tile);
    if (n_b >= 2) run_softmax_k(1, b_tile - 1);
    if (n_b >= 3) run_softmax_k(2, b_tile - 2);
    if (n_b == 4) run_softmax_k(3, b_tile - 3);

    if (has_next) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();

    run_pv_k(0, b_tile);
    if (n_b >= 2) run_pv_k(1, b_tile - 1);
    if (n_b >= 3) run_pv_k(2, b_tile - 2);
    if (n_b == 4) run_pv_k(3, b_tile - 3);

    if (has_next) {
      __syncthreads();
      if (next_n >= 3) {
        const uint16_t *kn2, *kn3, *vp_u;
        get_kv_ptrs(b_tile - 6, kn2, vp_u);
        cp_async_tile<NUM_THREADS, false>(kn2, ks1, kv_slots + mod6(ring + 4) * (32 * 512), 0, nk, tid);
        if (next_n >= 4) {
          get_kv_ptrs(b_tile - 7, kn3, vp_u);
          cp_async_tile<NUM_THREADS, false>(kn3, ks1, kv_slots + mod6(ring + 5) * (32 * 512), 0, nk, tid);
        }
        asm volatile("cp.async.commit_group;");
      }
      ring = mod6(ring + 2);
      const uint16_t *kp_u, *vn0, *vn1;
      get_kv_ptrs(b_tile - 4, kp_u, vn0);
      cp_async_tile<NUM_THREADS, false>(vn0, vs1, kv_slots + mod6(ring + 4) * (32 * 512), 0, nk, tid);
      if (next_n >= 2) {
        get_kv_ptrs(b_tile - 5, kp_u, vn1);
        cp_async_tile<NUM_THREADS, false>(vn1, vs1, kv_slots + mod6(ring + 5) * (32 * 512), 0, nk, tid);
      }
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
    }
  }

  if (tid < 8) {
    const float s = sums[tid];
    const float m = maxima[tid];
    const bool valid_row = (m != -INFINITY) && (s > 0.f);
    inverse[tid] = valid_row ? rcp(s) : 0.f;
    float lse_val = -INFINITY;
    if (valid_row) {
      float logsum = __fmaf_rn(m, 1.4426950408889634f, lg2(s));
      lse_val = __fmul_rn(logsum, 0.6931471805599453f);
    }
    if constexpr (MODE == 1) {
      direct_lse[(int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid] = lse_val;
    } else {
      const int64_t row = (int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid;
      plse0[row * gridDim.z + split] = lse_val;
    }
  }
  __syncthreads();
  const float inv0 = inverse[t * 2];
  const float inv1 = inverse[t * 2 + 1];
  if constexpr (MODE == 1) {
    uint16_t* s_out = kv_slots;
    #pragma unroll
    for (int m = 0; m < M_PER_WARP; ++m) {
      const int d = warp * (M_PER_WARP * 16) + m * 16 + g;
      float v0 = __fmul_rn(acc[m][0], inv0); if (v0 == 0.f) v0 = 0.f;
      float v1 = __fmul_rn(acc[m][1], inv1); if (v1 == 0.f) v1 = 0.f;
      float v2 = __fmul_rn(acc[m][2], inv0); if (v2 == 0.f) v2 = 0.f;
      float v3 = __fmul_rn(acc[m][3], inv1); if (v3 == 0.f) v3 = 0.f;
      s_out[(t * 2) * 520 + d]       = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
      s_out[(t * 2 + 1) * 520 + d]     = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
      s_out[(t * 2) * 520 + d + 8]   = __bfloat16_as_ushort(__float2bfloat16_rn(v2));
      s_out[(t * 2 + 1) * 520 + d + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(v3));
    }
    __syncthreads();
    uint4* out_v4 = reinterpret_cast<uint4*>(direct_out + ((int64_t(batch) * Qcap + qi) * 16 + kh * 8) * 512);
    const uint4* s_v4 = reinterpret_cast<const uint4*>(s_out);
    #pragma unroll
    for (int i = tid; i < 8 * 64; i += NUM_THREADS) {
      const int h = i >> 6;
      const int c = i & 63;
      out_v4[i] = s_v4[h * 65 + c];
    }
  } else {
    float* s_out = reinterpret_cast<float*>(kv_slots);
    #pragma unroll
    for (int m = 0; m < M_PER_WARP; ++m) {
      const int d = warp * (M_PER_WARP * 16) + m * 16 + g;
      s_out[(t * 2) * 520 + d]       = __fmul_rn(acc[m][0], inv0);
      s_out[(t * 2 + 1) * 520 + d]     = __fmul_rn(acc[m][1], inv1);
      s_out[(t * 2) * 520 + d + 8]   = __fmul_rn(acc[m][2], inv0);
      s_out[(t * 2 + 1) * 520 + d + 8] = __fmul_rn(acc[m][3], inv1);
    }
    __syncthreads();
    float4* p_v4 = reinterpret_cast<float4*>(partial0 + (rowbase * 512));
    const float4* s_v4 = reinterpret_cast<const float4*>(s_out);
    #pragma unroll
    for (int i = tid; i < 8 * 128; i += NUM_THREADS) {
      const int h = i >> 7;
      const int c = i & 127;
      p_v4[i] = s_v4[h * 130 + c];
    }
  }
}

template <int MODE>
__global__ __launch_bounds__(128, 2) void phase_decode_batch2(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    float* __restrict__ partial0, float* __restrict__ plse0,
    uint16_t* __restrict__ direct_out, float* __restrict__ direct_lse,
    const int* __restrict__ table, const int* __restrict__ usedq,
    const int* __restrict__ usedk,
    int B, int Qcap, int Kcap, int page, int table_width, int region,
    int64_t ks0, int64_t ks1, int64_t ks2,
    int64_t vs0, int64_t vs1, int64_t vs2) {
  constexpr int NUM_THREADS = 128;
  constexpr int M_PER_WARP = 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int qi = blockIdx.x >> 1, kh = blockIdx.x & 1, batch = blockIdx.y, split = blockIdx.z;
  const int nq = usedq ? usedq[batch] : Qcap;
  const int nk = usedk ? usedk[batch] : Kcap;
  const int pos = nk - nq + qi, begin = split * region;
  const int visible = pos + 1;
  const int end = min(min(nk, visible), begin + region);
  const int64_t rowbase = ((int64_t(split) * B + batch) * Qcap + qi) * 16 + kh * 8;
  if (qi >= nq || begin >= end) {
    if constexpr (MODE == 1) {
      uint4* out_v4 = reinterpret_cast<uint4*>(direct_out + ((int64_t(batch) * Qcap + qi) * 16 + kh * 8) * 512);
      const uint4 z = make_uint4(0, 0, 0, 0);
      for (int i = tid; i < 8 * 512 / 8; i += NUM_THREADS) out_v4[i] = z;
      if (tid < 8) direct_lse[(int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid] = -INFINITY;
    } else {
      if (tid < 8) {
        const int64_t row = (int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid;
        plse0[row * gridDim.z + split] = -INFINITY;
      }
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char memory[];
  auto sq = reinterpret_cast<uint16_t*>(memory);
  auto kv_slots = sq + 8 * 512;
  auto sp = kv_slots + 3 * 32 * 512;
  auto scores = reinterpret_cast<float*>(sp + 2 * 8 * 32);
  auto maxima = scores + 2 * 8 * 36;
  auto sums = maxima + 8;
  auto alpha = sums + 8;       // [2 * 8]
  auto inverse = alpha + 16;

  for (int i = tid; i < 8 * 512 / 8; i += NUM_THREADS) {
    reinterpret_cast<uint4*>(sq)[i ^ ((i / 64) & 7)] =
        reinterpret_cast<const uint4*>(Q + ((int64_t(batch) * Qcap + qi) * 16 + kh * 8) * 512)[i];
  }
  if (tid < 8) { maxima[tid] = -INFINITY; sums[tid] = 0.f; }

  float acc[M_PER_WARP][4] = {};
  const int page_shift = table ? (__ffs(page) - 1) : 0;
  const int page_mask = page - 1;
  const int first = begin / 32;
  const int last = (end - 1) / 32;
  const uint16_t* __restrict__ K_kh = K + int64_t(kh) * ks2;
  const uint16_t* __restrict__ V_kh = V + int64_t(kh) * vs2;
  const int* __restrict__ tbl_b = table ? (table + int64_t(batch) * table_width) : nullptr;
  auto get_kv_ptrs = [&](int tile_idx, const uint16_t*& kp, const uint16_t*& vp) __attribute__((always_inline)) {
    const int tok0 = tile_idx * 32;
    const int outer = tbl_b ? tbl_b[tok0 >> page_shift] : batch;
    const int inner = tbl_b ? (tok0 & page_mask) : tok0;
    kp = K_kh + int64_t(outer) * ks0 + int64_t(inner) * ks1;
    vp = V_kh + int64_t(outer) * vs0 + int64_t(inner) * vs1;
  };
  auto mod3 = [](int x) __attribute__((always_inline)) { return x >= 3 ? (x - 3) : x; };

  {
    const int n0 = min(2, last - first + 1);
    const uint16_t *kp0, *vp0, *kp1, *vp1;
    get_kv_ptrs(last, kp0, vp0);
    cp_async_tile<NUM_THREADS, true>(kp0, ks1, kv_slots + 0 * (32 * 512), last * 32, nk, tid);
    if (n0 == 2) {
      get_kv_ptrs(last - 1, kp1, vp1);
      cp_async_tile<NUM_THREADS, false>(kp1, ks1, kv_slots + 1 * (32 * 512), 0, nk, tid);
    }
    asm volatile("cp.async.commit_group;");
    cp_async_tile<NUM_THREADS, true>(vp0, vs1, kv_slots + 2 * (32 * 512), last * 32, nk, tid);
    asm volatile("cp.async.commit_group;");
  }

  __syncthreads();
  uint32_t qb[32][2];
  {
    const int r_q = lane & 7;
    const int k_sub = ((lane >> 3) & 1) * 8;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
      uint32_t bp = uint32_t(__cvta_generic_to_shared(sq + sw(r_q, ki * 16 + k_sub)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
          : "=r"(qb[ki][0]), "=r"(qb[ki][1]) : "r"(bp));
    }
  }
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncthreads();

  int ring = 0;
  for (int b_tile = last; b_tile >= first; b_tile -= 2) {
    const int n_b = min(2, b_tile - first + 1);
    const bool has_next = (b_tile - 2 >= first);
    const int next_n = has_next ? min(2, (b_tile - 2) - first + 1) : 0;
    const int k0 = ring, k1 = mod3(ring + 1), v0 = mod3(ring + 2);

    const int pair = warp >> 1;
    const int subw = warp & 1;
    if (pair < n_b) {
      uint16_t* sk = kv_slots + (pair == 0 ? k0 : k1) * (32 * 512);
      float* sc = scores + pair * (8 * 36);
      float dots[4] = {};
      const int r = subw * 16 + g;
      const int k_r = subw * 16 + (lane & 15);
      const int k_c = (lane >> 4) * 8;
      #pragma unroll
      for (int ki = 0; ki < 32; ++ki) {
        uint32_t aa[4];
        uint32_t ap = uint32_t(__cvta_generic_to_shared(sk + sw(k_r, ki * 16 + k_c)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(aa[0]), "=r"(aa[1]), "=r"(aa[2]), "=r"(aa[3]) : "r"(ap));
        mma(dots, aa[0], aa[1], aa[2], aa[3], qb[ki][0], qb[ki][1]);
      }
      sc[(t * 2) * 36 + r] = dots[0];
      sc[(t * 2 + 1) * 36 + r] = dots[1];
      sc[(t * 2) * 36 + r + 8] = dots[2];
      sc[(t * 2 + 1) * 36 + r + 8] = dots[3];
    }
    __syncthreads();

    if (n_b == 2) {
      const uint16_t *kp_tmp, *vp1;
      get_kv_ptrs(b_tile - 1, kp_tmp, vp1);
      cp_async_tile<NUM_THREADS, false>(vp1, vs1, kv_slots + k0 * (32 * 512), 0, nk, tid);
      asm volatile("cp.async.commit_group;");
    }
    if (has_next) {
      const uint16_t *kn0, *vp_u;
      get_kv_ptrs(b_tile - 2, kn0, vp_u);
      cp_async_tile<NUM_THREADS, false>(kn0, ks1, kv_slots + k1 * (32 * 512), 0, nk, tid);
      asm volatile("cp.async.commit_group;");
    }

    auto run_softmax_k = [&](int k_idx, int tile_idx) __attribute__((always_inline)) {
      if (tid < 64) {
        const int h = tid >> 3, c = tid & 7;
        constexpr float scale = 1.4426950408889634f;
        const float* sc_row = scores + k_idx * (8 * 36) + h * 36;
        uint16_t* sp_cur = sp + k_idx * (8 * 32);
        float* alpha_cur = alpha + k_idx * 8;
        float values[4], maximum = maxima[h];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int col = c + j * 8;
          values[j] = (tile_idx * 32 + col < end) ? sc_row[col] : -INFINITY;
          maximum = fmaxf(maximum, values[j]);
        }
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 4, 8));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2, 8));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1, 8));
        float safe = maximum == -INFINITY ? 0.f : maximum;
        float a = 0.f;
        if (tile_idx != last) {
          float change = __fmul_rn(__fsub_rn(maxima[h], safe), scale);
          a = ex2(change);
          if (change >= -8.f) { maximum = maxima[h]; safe = maximum; a = 1.f; }
        }
        float bias = __fsub_rn(0.f, __fmul_rn(safe, scale));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          values[j] = ex2(__fmaf_rn(values[j], scale, bias));
          sp_cur[sw(h, c + j * 8, 32)] = __bfloat16_as_ushort(__float2bfloat16_rn(values[j]));
        }
        float sum = values[0];
        if (tile_idx != last) sum = __fadd_rn(c == 0 ? __fmul_rn(sums[h], a) : 0.f, sum);
        #pragma unroll
        for (int j = 1; j < 4; ++j) sum = __fadd_rn(sum, values[j]);
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 2, 8));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 4, 8));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 1, 8));
        __syncwarp();
        if (c == 0) { maxima[h] = maximum; sums[h] = sum; alpha_cur[h] = a; }
      }
    };

    auto run_pv_k = [&](int k_idx, int sv_slot, int tile_idx) __attribute__((always_inline)) {
      uint16_t* sp_cur = sp + k_idx * (8 * 32);
      const float* alpha_cur = alpha + k_idx * 8;
      uint16_t* sv = kv_slots + sv_slot * (32 * 512);
      if (tile_idx != last) {
        const float a0 = alpha_cur[t * 2];
        const float a1 = alpha_cur[t * 2 + 1];
        #pragma unroll
        for (int m = 0; m < M_PER_WARP; ++m) {
          acc[m][0] = __fmul_rn(acc[m][0], a0);
          acc[m][1] = __fmul_rn(acc[m][1], a1);
          acc[m][2] = __fmul_rn(acc[m][2], a0);
          acc[m][3] = __fmul_rn(acc[m][3], a1);
        }
      }
      #pragma unroll
      for (int m = 0; m < M_PER_WARP; ++m) {
        const int d_base = warp * (M_PER_WARP * 16) + m * 16;
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
          uint32_t aa[4], bb[2];
          uint32_t ap = uint32_t(__cvta_generic_to_shared(sv + sw(k + lane % 8 + (lane / 16) * 8, d_base + ((lane / 8) % 2) * 8)));
          uint32_t bp = uint32_t(__cvta_generic_to_shared(sp_cur + sw(lane % 8, k + ((lane / 8) % 2) * 8, 32)));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
              : "=r"(aa[0]), "=r"(aa[1]), "=r"(aa[2]), "=r"(aa[3]) : "r"(ap));
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
              : "=r"(bb[0]), "=r"(bb[1]) : "r"(bp));
          mma(acc[m], aa[0], aa[1], aa[2], aa[3], bb[0], bb[1]);
        }
      }
    };

    run_softmax_k(0, b_tile);
    if (n_b == 2) run_softmax_k(1, b_tile - 1);

    if (has_next) {
      asm volatile("cp.async.wait_group 2;" ::: "memory");
    } else if (n_b == 2) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();

    run_pv_k(0, v0, b_tile);
    if (n_b == 2) {
      if (has_next) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
      }
      __syncthreads();
      if (has_next && next_n == 2) {
        const uint16_t *kn1, *vp_u;
        get_kv_ptrs(b_tile - 3, kn1, vp_u);
        cp_async_tile<NUM_THREADS, false>(kn1, ks1, kv_slots + v0 * (32 * 512), 0, nk, tid);
        asm volatile("cp.async.commit_group;");
      }
      run_pv_k(1, k0, b_tile - 1);
    }
    if (has_next) {
      __syncthreads();
      const uint16_t *kp_u, *vn0;
      get_kv_ptrs(b_tile - 2, kp_u, vn0);
      cp_async_tile<NUM_THREADS, false>(vn0, vs1, kv_slots + k0 * (32 * 512), 0, nk, tid);
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      ring = k1;
    }
  }

  if (tid < 8) {
    const float s = sums[tid];
    const float m = maxima[tid];
    const bool valid_row = (m != -INFINITY) && (s > 0.f);
    inverse[tid] = valid_row ? rcp(s) : 0.f;
    float lse_val = -INFINITY;
    if (valid_row) {
      float logsum = __fmaf_rn(m, 1.4426950408889634f, lg2(s));
      lse_val = __fmul_rn(logsum, 0.6931471805599453f);
    }
    if constexpr (MODE == 1) {
      direct_lse[(int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid] = lse_val;
    } else {
      const int64_t row = (int64_t(batch) * Qcap + qi) * 16 + kh * 8 + tid;
      plse0[row * gridDim.z + split] = lse_val;
    }
  }
  __syncthreads();
  const float inv0 = inverse[t * 2];
  const float inv1 = inverse[t * 2 + 1];
  if constexpr (MODE == 1) {
    uint16_t* s_out = kv_slots;
    #pragma unroll
    for (int m = 0; m < M_PER_WARP; ++m) {
      const int d = warp * (M_PER_WARP * 16) + m * 16 + g;
      float v0 = __fmul_rn(acc[m][0], inv0); if (v0 == 0.f) v0 = 0.f;
      float v1 = __fmul_rn(acc[m][1], inv1); if (v1 == 0.f) v1 = 0.f;
      float v2 = __fmul_rn(acc[m][2], inv0); if (v2 == 0.f) v2 = 0.f;
      float v3 = __fmul_rn(acc[m][3], inv1); if (v3 == 0.f) v3 = 0.f;
      s_out[(t * 2) * 520 + d]       = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
      s_out[(t * 2 + 1) * 520 + d]     = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
      s_out[(t * 2) * 520 + d + 8]   = __bfloat16_as_ushort(__float2bfloat16_rn(v2));
      s_out[(t * 2 + 1) * 520 + d + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(v3));
    }
    __syncthreads();
    uint4* out_v4 = reinterpret_cast<uint4*>(direct_out + ((int64_t(batch) * Qcap + qi) * 16 + kh * 8) * 512);
    const uint4* s_v4 = reinterpret_cast<const uint4*>(s_out);
    #pragma unroll
    for (int i = tid; i < 8 * 64; i += NUM_THREADS) {
      const int h = i >> 6;
      const int c = i & 63;
      out_v4[i] = s_v4[h * 65 + c];
    }
  } else {
    float* s_out = reinterpret_cast<float*>(kv_slots);
    #pragma unroll
    for (int m = 0; m < M_PER_WARP; ++m) {
      const int d = warp * (M_PER_WARP * 16) + m * 16 + g;
      s_out[(t * 2) * 520 + d]       = __fmul_rn(acc[m][0], inv0);
      s_out[(t * 2 + 1) * 520 + d]     = __fmul_rn(acc[m][1], inv1);
      s_out[(t * 2) * 520 + d + 8]   = __fmul_rn(acc[m][2], inv0);
      s_out[(t * 2 + 1) * 520 + d + 8] = __fmul_rn(acc[m][3], inv1);
    }
    __syncthreads();
    float4* p_v4 = reinterpret_cast<float4*>(partial0 + (rowbase * 512));
    const float4* s_v4 = reinterpret_cast<const float4*>(s_out);
    #pragma unroll
    for (int i = tid; i < 8 * 128; i += NUM_THREADS) {
      const int h = i >> 7;
      const int c = i & 127;
      p_v4[i] = s_v4[h * 130 + c];
    }
  }
}

template <int WARPS>
__global__ __launch_bounds__(WARPS * 32) void phase_merge_d512_mt(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows) {
  static_assert(WARPS >= 2, "need at least 2 warps");
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d_col = blockIdx.y * 32 + lane;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * 512 + d_col;
  const int64_t part_step = int64_t(rows) * 512;

  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  // 64 splits per chunk => 16 KB double buffer + 256B scales; cuts barriers in half vs 32.
  __shared__ __align__(16) float s_part[2][64][32];
  __shared__ __align__(16) float s_old[2][64];
  __shared__ __align__(16) float s_new[2][64];
  __shared__ uint64_t s_valid[2];
  __shared__ float s_lse_cache[512];
  __shared__ float s_max;

  const bool cache_lse = (splits <= 512);
  if (cache_lse) {
    for (int s = tid; s < splits; s += WARPS * 32) {
      const uint32_t dst = uint32_t(__cvta_generic_to_shared(&s_lse_cache[s]));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(plse_row + s));
    }
  }

  const int num_chunks = (splits + 63) >> 6;
  float lse_max = -INFINITY;

  // Issue cp.async for up to 64 splits into s_part[buf] across all warps.
  auto issue_chunk_all = [&](int buf, int s_base) __attribute__((always_inline)) {
    const int n_rem = min(64, splits - s_base);
    for (int s = warp; s < n_rem; s += WARPS) {
      const uint32_t dst = uint32_t(__cvta_generic_to_shared(&s_part[buf][s][lane]));
      const float* src = part_col + int64_t(s_base + s) * part_step;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src));
    }
    asm volatile("cp.async.commit_group;");
  };

  auto compute_scales_from = [&](int buf, int s_base, bool from_smem) __attribute__((always_inline)) {
    if (warp == 1) {
      uint64_t valid64 = 0ull;
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int off = half * 32;
        const int sg = s_base + off + lane;
        const float lv = (sg < splits) ? (from_smem ? s_lse_cache[sg] : plse_row[sg]) : -INFINITY;
        float m_k = (lane == 0) ? fmaxf(lse_max, lv) : lv;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          float up = __shfl_up_sync(0xffffffff, m_k, d);
          if (lane >= d) m_k = fmaxf(up, m_k);
        }
        float m_prev = __shfl_up_sync(0xffffffff, m_k, 1);
        if (lane == 0) m_prev = lse_max;
        const uint32_t mask = __ballot_sync(0xffffffff, lv != -INFINITY);
        float os = 0.f, ns = 0.f;
        if (lv != -INFINITY) {
          os = ex2_noftz(__fmul_rn(__fsub_rn(m_prev, m_k), LOG2_E));
          ns = ex2_noftz(__fmul_rn(__fsub_rn(lv, m_k), LOG2_E));
        }
        s_old[buf][off + lane] = os;
        s_new[buf][off + lane] = ns;
        valid64 |= (uint64_t(mask) << (half * 32));
        lse_max = __shfl_sync(0xffffffff, m_k, 31);
      }
      if (lane == 0) {
        s_valid[buf] = valid64;
        if (s_base + 64 >= splits && blockIdx.y == 0) {
          s_max = lse_max;
        }
      }
    }
  };

  // Prologue: load chunk 0 (+ s_lse_cache if <=512) and compute chunk 0 scales.
  issue_chunk_all(0, 0);
  if (cache_lse) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    compute_scales_from(0, 0, true);
    __syncthreads();
  } else {
    compute_scales_from(0, 0, false);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
  }

  float acc = 0.f;
  float den = 0.f;

  for (int c = 0; c < num_chunks; ++c) {
    const int buf = c & 1;
    const int next_s = (c + 1) * 64;
    if (c + 1 < num_chunks) {
      if constexpr (WARPS > 2) {
        if (warp >= 2) {
          const int n_rem = min(64, splits - next_s);
          for (int s = warp - 2; s < n_rem; s += (WARPS - 2)) {
            const uint32_t dst = uint32_t(__cvta_generic_to_shared(&s_part[buf ^ 1][s][lane]));
            const float* src = part_col + int64_t(next_s + s) * part_step;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src));
          }
        }
        asm volatile("cp.async.commit_group;");
      }
      compute_scales_from(buf ^ 1, next_s, cache_lse);
    }

    if (warp == 0) {
      const uint64_t mask = s_valid[buf];
      if (mask == 0xffffffffffffffffull) {
        #pragma unroll 4
        for (int k = 0; k < 64; k += 4) {
          const float4 os4 = *reinterpret_cast<const float4*>(&s_old[buf][k]);
          const float4 ns4 = *reinterpret_cast<const float4*>(&s_new[buf][k]);
          const float v0 = s_part[buf][k + 0][lane];
          const float v1 = s_part[buf][k + 1][lane];
          const float v2 = s_part[buf][k + 2][lane];
          const float v3 = s_part[buf][k + 3][lane];
          acc = __fmaf_rn(acc, os4.x, __fmul_rn(v0, ns4.x));
          den = __fmaf_rn(den, os4.x, ns4.x);
          acc = __fmaf_rn(acc, os4.y, __fmul_rn(v1, ns4.y));
          den = __fmaf_rn(den, os4.y, ns4.y);
          acc = __fmaf_rn(acc, os4.z, __fmul_rn(v2, ns4.z));
          den = __fmaf_rn(den, os4.z, ns4.z);
          acc = __fmaf_rn(acc, os4.w, __fmul_rn(v3, ns4.w));
          den = __fmaf_rn(den, os4.w, ns4.w);
        }
      } else if (mask != 0ull) {
        const int n_k = min(64, splits - c * 64);
        for (int k = 0; k < n_k; ++k) {
          if (mask & (1ull << k)) {
            const float os = s_old[buf][k];
            const float ns = s_new[buf][k];
            acc = __fmaf_rn(acc, os, __fmul_rn(s_part[buf][k][lane], ns));
            den = __fmaf_rn(den, os, ns);
          }
        }
      }
    }

    if (c + 1 < num_chunks) {
      if constexpr (WARPS == 2) {
        issue_chunk_all(buf ^ 1, next_s);
      }
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
  }

  if (warp == 0) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    output[int64_t(row) * 512 + d_col] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(acc, inv)));
    if (blockIdx.y == 0 && lane == 0) {
      float res_lse = -INFINITY;
      if (den > 0.f) {
        res_lse = __fadd_rn(s_max, __fmul_rn(log2f(den), LN2));
      }
      lse[row] = res_lse;
    }
  }
}

template <int THREADS, int VEC>
__global__ __launch_bounds__(THREADS) void phase_merge_d512(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = (blockIdx.y * THREADS + tid) * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * 512 + d_base;
  const int64_t part_step = int64_t(rows) * 512;

  float maximum = -INFINITY;
  float den = 0.f;
  float acc[VEC];
  #pragma unroll
  for (int v = 0; v < VEC; ++v) acc[v] = 0.f;

  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  constexpr int CHUNK = (VEC == 4) ? 4 : 8;
  for (int s_base = 0; s_base < splits; s_base += 32) {
    const float lse_w = (s_base + lane < splits) ? plse_row[s_base + lane] : -INFINITY;
    const int n_in_32 = min(32, splits - s_base);
    if (n_in_32 == 32) {
      for (int s0 = 0; s0 < 32; s0 += CHUNK) {
        float lses[CHUNK];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          lses[k] = __shfl_sync(0xffffffff, lse_w, s0 + k);
        }
        float p_buf[CHUNK][VEC];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          if constexpr (VEC == 4) {
            float4 tmp = *reinterpret_cast<const float4*>(part_col + int64_t(s_base + s0 + k) * part_step);
            p_buf[k][0] = tmp.x; p_buf[k][1] = tmp.y; p_buf[k][2] = tmp.z; p_buf[k][3] = tmp.w;
          } else {
            p_buf[k][0] = part_col[int64_t(s_base + s0 + k) * part_step];
          }
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          if (lses[k] != -INFINITY) {
            const float local_lse = lses[k];
            const float new_max = fmaxf(maximum, local_lse);
            const float old_scale = ex2_noftz(__fmul_rn(__fsub_rn(maximum, new_max), LOG2_E));
            const float new_scale = ex2_noftz(__fmul_rn(__fsub_rn(local_lse, new_max), LOG2_E));
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
              acc[v] = __fmaf_rn(acc[v], old_scale, __fmul_rn(p_buf[k][v], new_scale));
            }
            den = __fmaf_rn(den, old_scale, new_scale);
            maximum = new_max;
          }
        }
      }
    } else {
      for (int s0 = 0; s0 < n_in_32; s0 += CHUNK) {
        const int rem = min(CHUNK, n_in_32 - s0);
        float lses[CHUNK];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          lses[k] = __shfl_sync(0xffffffff, lse_w, s0 + k);
        }
        float p_buf[CHUNK][VEC];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          if (k < rem && lses[k] != -INFINITY) {
            if constexpr (VEC == 4) {
              float4 tmp = *reinterpret_cast<const float4*>(part_col + int64_t(s_base + s0 + k) * part_step);
              p_buf[k][0] = tmp.x; p_buf[k][1] = tmp.y; p_buf[k][2] = tmp.z; p_buf[k][3] = tmp.w;
            } else {
              p_buf[k][0] = part_col[int64_t(s_base + s0 + k) * part_step];
            }
          }
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          if (k < rem && lses[k] != -INFINITY) {
            const float local_lse = lses[k];
            const float new_max = fmaxf(maximum, local_lse);
            const float old_scale = ex2_noftz(__fmul_rn(__fsub_rn(maximum, new_max), LOG2_E));
            const float new_scale = ex2_noftz(__fmul_rn(__fsub_rn(local_lse, new_max), LOG2_E));
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
              acc[v] = __fmaf_rn(acc[v], old_scale, __fmul_rn(p_buf[k][v], new_scale));
            }
            den = __fmaf_rn(den, old_scale, new_scale);
            maximum = new_max;
          }
        }
      }
    }
  }

  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  uint16_t* __restrict__ out_row = output + int64_t(row) * 512 + d_base;
  if constexpr (VEC == 4) {
    uint16_t bv[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
      bv[v] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(acc[v], inv)));
    }
    *reinterpret_cast<uint2*>(out_row) = *reinterpret_cast<const uint2*>(bv);
  } else {
    *out_row = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(acc[0], inv)));
  }
  if (blockIdx.y == 0 && tid == 0) {
    float res_lse = -INFINITY;
    if (den > 0.f) {
      res_lse = __fadd_rn(maximum, __fmul_rn(log2f(den), LN2));
    }
    lse[row] = res_lse;
  }
}

static constexpr int kSmem3Slot = 8*512*2 + 3*32*512*2 + 8*32*2 + (8*36 + 32)*4;
static constexpr int kSmem3SlotB2 = 8*512*2 + 3*32*512*2 + 2*8*32*2 + (2*8*36 + 40)*4;
static constexpr int kSmem6Slot = 8*512*2 + 6*32*512*2 + 4*8*32*2 + (4*8*36 + 56)*4;

extern "C" int launch_phase_decode(
    const void* q,const void* k,const void* v,float* p0,float* p1,float* l0,float* l1,
    const int* table,const int* uq,const int* uk,
    int B,int Q,int K,int page,int tw,int region,
    int64_t ks0,int64_t ks1,int64_t ks2,int64_t vs0,int64_t vs1,int64_t vs2,void* stream) {
  phase_decode_opt<4, 3, 0><<<dim3(Q*2,B,(K+region-1)/region),128,kSmem3Slot,static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(q),static_cast<const uint16_t*>(k),static_cast<const uint16_t*>(v),
      p0,p1,l0,l1,nullptr,nullptr,table,uq,uk,B,Q,K,page,tw,region,ks0,ks1,ks2,vs0,vs1,vs2);
  return int(cudaGetLastError());
}

extern "C" int launch_phase_decode_fast(
    const void* q,const void* k,const void* v,float* p0,float* l0,
    void* direct_out,float* direct_lse,
    const int* table,const int* uq,const int* uk,
    int B,int Q,int K,int page,int tw,int region,
    int64_t ks0,int64_t ks1,int64_t ks2,int64_t vs0,int64_t vs1,int64_t vs2,
    int mode, int num_warps, void* stream) {
  int splits = (K + region - 1) / region;
  dim3 grid(Q * 2, B, splits);
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  const uint16_t* qp = static_cast<const uint16_t*>(q);
  const uint16_t* kp = static_cast<const uint16_t*>(k);
  const uint16_t* vp = static_cast<const uint16_t*>(v);
  uint16_t* dout = static_cast<uint16_t*>(direct_out);
  if (mode == 1) {
    if (num_warps == 16) {
      phase_decode_batch4<1><<<grid, 256, kSmem6Slot, cs>>>(
          qp, kp, vp, nullptr, nullptr, dout, direct_lse,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    } else if (num_warps == 2) {
      phase_decode_batch2<1><<<grid, 128, kSmem3SlotB2, cs>>>(
          qp, kp, vp, nullptr, nullptr, dout, direct_lse,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    } else if (num_warps == 8) {
      phase_decode_opt<8, 3, 1><<<grid, 256, kSmem3Slot, cs>>>(
          qp, kp, vp, nullptr, nullptr, nullptr, nullptr, dout, direct_lse,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    } else {
      phase_decode_opt<4, 3, 1><<<grid, 128, kSmem3Slot, cs>>>(
          qp, kp, vp, nullptr, nullptr, nullptr, nullptr, dout, direct_lse,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    }
  } else {
    if (num_warps == 16) {
      phase_decode_batch4<2><<<grid, 256, kSmem6Slot, cs>>>(
          qp, kp, vp, p0, l0, nullptr, nullptr,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    } else if (num_warps == 2) {
      phase_decode_batch2<2><<<grid, 128, kSmem3SlotB2, cs>>>(
          qp, kp, vp, p0, l0, nullptr, nullptr,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    } else if (num_warps == 8) {
      phase_decode_opt<8, 3, 2><<<grid, 256, kSmem3Slot, cs>>>(
          qp, kp, vp, p0, nullptr, l0, nullptr, nullptr, nullptr,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    } else {
      phase_decode_opt<4, 3, 2><<<grid, 128, kSmem3Slot, cs>>>(
          qp, kp, vp, p0, nullptr, l0, nullptr, nullptr, nullptr,
          table, uq, uk, B, Q, K, page, tw, region, ks0, ks1, ks2, vs0, vs1, vs2);
    }
    int rows = B * Q * 16;
    if (rows <= 64 && splits > 2) {
      phase_merge_d512_mt<4><<<dim3(rows, 16, 1), 128, 0, cs>>>(
          p0, l0, dout, direct_lse, splits, rows);
    } else if (rows <= 32) {
      phase_merge_d512<32, 1><<<dim3(rows, 16, 1), 32, 0, cs>>>(
          p0, l0, dout, direct_lse, splits, rows);
    } else if (rows <= 256 && splits > 32) {
      phase_merge_d512<128, 1><<<dim3(rows, 4, 1), 128, 0, cs>>>(
          p0, l0, dout, direct_lse, splits, rows);
    } else {
      phase_merge_d512<128, 4><<<dim3(rows, 1, 1), 128, 0, cs>>>(
          p0, l0, dout, direct_lse, splits, rows);
    }
  }
  return int(cudaGetLastError());
}

template <int VEC>
__device__ __forceinline__ void merge_load_vec(const float* p, float dst[VEC]) {
  if constexpr (VEC == 4) {
    float4 tmp = *reinterpret_cast<const float4*>(p);
    dst[0] = tmp.x; dst[1] = tmp.y; dst[2] = tmp.z; dst[3] = tmp.w;
  } else if constexpr (VEC == 2) {
    float2 tmp = *reinterpret_cast<const float2*>(p);
    dst[0] = tmp.x; dst[1] = tmp.y;
  } else {
    dst[0] = *p;
  }
}

__device__ __forceinline__ uint16_t merge_bf16_bits(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

template <int VEC>
__device__ __forceinline__ void merge_store_bf16_vec(uint16_t* out_row, const float acc[VEC], float inv) {
  if constexpr (VEC == 4) {
    uint16_t bv[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) bv[v] = merge_bf16_bits(__fmul_rn(acc[v], inv));
    *reinterpret_cast<uint2*>(out_row) = *reinterpret_cast<const uint2*>(bv);
  } else if constexpr (VEC == 2) {
    uint16_t bv[2];
    bv[0] = merge_bf16_bits(__fmul_rn(acc[0], inv));
    bv[1] = merge_bf16_bits(__fmul_rn(acc[1], inv));
    *reinterpret_cast<uint32_t*>(out_row) = *reinterpret_cast<const uint32_t*>(bv);
  } else {
    *out_row = merge_bf16_bits(__fmul_rn(acc[0], inv));
  }
}

// Ordered exact-tree merge for (rows, splits, 512) layout written by DecodeSm100.
template <int MAX_SP>
__global__ __launch_bounds__(128) void phase_merge_fast_1cta(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = tid * 4;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float lse_w = (lane >= fold_k0 && lane < splits) ? plse_row[lane] : -INFINITY;
  bool valid_w = (lse_w != -INFINITY);
  float pmax = lse_w;
  #pragma unroll
  for (int off = 1; off < MAX_SP; off <<= 1) {
    float up = __shfl_up_sync(0xffffffff, pmax, off);
    if (lane >= off) pmax = fmaxf(pmax, up);
  }
  float cmax = fmaxf(prev_max_cur, pmax);
  float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
  if (lane == 0) prev_m_k = prev_max_cur;
  float os_w = 1.0f, ns_w = 0.0f;
  if (valid_w) {
    os_w = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
    ns_w = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
  }

  float p_buf[MAX_SP][4];
  unsigned vmask = __ballot_sync(0xffffffff, valid_w);
  #pragma unroll
  for (int k = 0; k < MAX_SP; ++k) {
    if ((vmask >> k) & 1u) {
      merge_load_vec<4>(part_col + int64_t(k) * 512, p_buf[k]);
    }
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float den = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    merge_load_vec<4>(part_col, acc);
  }
  #pragma unroll
  for (int k = 0; k < MAX_SP; ++k) {
    if ((vmask >> k) & 1u) {
      float ok = __shfl_sync(0xffffffff, os_w, k);
      float nk = __shfl_sync(0xffffffff, ns_w, k);
      #pragma unroll
      for (int v = 0; v < 4; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(p_buf[k][v], nk));
      den = __fmaf_rn(den, ok, nk);
    }
  }
  float maximum = __shfl_sync(0xffffffff, cmax, splits - 1);
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  merge_store_bf16_vec<4>(output + int64_t(row) * 512 + d_base, acc, inv);
  if (tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(maximum, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int VEC, int MAX_SP>
__global__ __launch_bounds__(32) void phase_merge_fast_1w(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const int lane = threadIdx.x & 31;
  const int d_base = (blockIdx.y * 32 + lane) * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float lse_w = (lane >= fold_k0 && lane < splits) ? plse_row[lane] : -INFINITY;
  bool valid_w = (lse_w != -INFINITY);
  float pmax = lse_w;
  #pragma unroll
  for (int off = 1; off < MAX_SP; off <<= 1) {
    float up = __shfl_up_sync(0xffffffff, pmax, off);
    if (lane >= off) pmax = fmaxf(pmax, up);
  }
  float cmax = fmaxf(prev_max_cur, pmax);
  float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
  if (lane == 0) prev_m_k = prev_max_cur;
  float os_w = 1.0f, ns_w = 0.0f;
  if (valid_w) {
    os_w = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
    ns_w = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
  }

  float p_buf[MAX_SP][VEC];
  unsigned vmask = __ballot_sync(0xffffffff, valid_w);
  #pragma unroll
  for (int k = 0; k < MAX_SP; ++k) {
    if ((vmask >> k) & 1u) {
      merge_load_vec<VEC>(part_col + int64_t(k) * 512, p_buf[k]);
    }
  }
  float acc[VEC];
  float den = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    merge_load_vec<VEC>(part_col, acc);
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }
  #pragma unroll
  for (int k = 0; k < MAX_SP; ++k) {
    if ((vmask >> k) & 1u) {
      float ok = __shfl_sync(0xffffffff, os_w, k);
      float nk = __shfl_sync(0xffffffff, ns_w, k);
      #pragma unroll
      for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(p_buf[k][v], nk));
      den = __fmaf_rn(den, ok, nk);
    }
  }
  float maximum = __shfl_sync(0xffffffff, cmax, splits - 1);
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  merge_store_bf16_vec<VEC>(output + int64_t(row) * 512 + d_base, acc, inv);
  if (blockIdx.y == 0 && lane == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(maximum, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y>
__global__ __launch_bounds__(128 / GRID_Y) void phase_merge_fast_chunked(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  constexpr int NTHR = 128 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int d_base = (blockIdx.y * NTHR + tid) * 4;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;

  __shared__ float s_ok[256];
  __shared__ float s_nk[256];
  __shared__ unsigned s_vmask[8];
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float den = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    merge_load_vec<4>(part_col, acc);
  }

  for (int c_base = 0; c_base < splits; c_base += 256) {
    const int c_end = min(256, splits - c_base);
    if (warp_id == 0) {
      for (int s_off = 0; s_off < c_end; s_off += 32) {
        const int sp = c_base + s_off + lane;
        const float lse_w = (sp >= fold_k0 && sp < splits) ? plse_row[sp] : -INFINITY;
        const bool valid_w = (lse_w != -INFINITY);
        float pmax = lse_w;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
          float up = __shfl_up_sync(0xffffffff, pmax, off);
          if (lane >= off) pmax = fmaxf(pmax, up);
        }
        float cmax = fmaxf(prev_max_cur, pmax);
        float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
        if (lane == 0) prev_m_k = prev_max_cur;
        prev_max_cur = __shfl_sync(0xffffffff, cmax, 31);
        if (valid_w) {
          s_ok[s_off + lane] = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
          s_nk[s_off + lane] = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
        }
        unsigned vm = __ballot_sync(0xffffffff, valid_w);
        if (lane == 0) s_vmask[s_off >> 5] = vm;
      }
    }
    if constexpr (NTHR > 32) __syncthreads();
    else __syncwarp();

    for (int w = 0; w < (c_end + 31) >> 5; ++w) {
      unsigned vm = s_vmask[w];
      if (!vm) continue;
      const int base_k = w * 32;
      if (vm == 0xffffffffu) {
        #pragma unroll
        for (int s4 = 0; s4 < 32; s4 += 4) {
          float pb[4][4];
          const int s0 = c_base + base_k + s4;
          #pragma unroll
          for (int k = 0; k < 4; ++k) merge_load_vec<4>(part_col + int64_t(s0 + k) * 512, pb[k]);
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float ok = s_ok[base_k + s4 + k];
            const float nk = s_nk[base_k + s4 + k];
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      } else if (c_base + base_k == 0 && fold_k0 == 16 && vm == 0xffff0000u) {
        #pragma unroll
        for (int s4 = 16; s4 < 32; s4 += 4) {
          float pb[4][4];
          #pragma unroll
          for (int k = 0; k < 4; ++k) merge_load_vec<4>(part_col + int64_t(s4 + k) * 512, pb[k]);
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float ok = s_ok[s4 + k];
            const float nk = s_nk[s4 + k];
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      } else if (c_base + base_k == 0 && fold_k0 == 8 && (vm == 0xffffff00u || vm == 0xff00u)) {
        const int lim = (vm == 0xffffff00u) ? 32 : 16;
        for (int s4 = 8; s4 < lim; s4 += 4) {
          float pb[4][4];
          #pragma unroll
          for (int k = 0; k < 4; ++k) merge_load_vec<4>(part_col + int64_t(s4 + k) * 512, pb[k]);
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float ok = s_ok[s4 + k];
            const float nk = s_nk[s4 + k];
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      } else {
        for (int k = 0; k < 32; ++k) {
          if ((vm >> k) & 1u) {
            float pb[4];
            merge_load_vec<4>(part_col + int64_t(c_base + base_k + k) * 512, pb);
            const float ok = s_ok[base_k + k];
            const float nk = s_nk[base_k + k];
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[v], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      }
    }
    if constexpr (NTHR > 32) __syncthreads();
  }

  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  merge_store_bf16_vec<4>(output + int64_t(row) * 512 + d_base, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

__device__ __forceinline__ void merge_cp_async_16(uint32_t sd, const void* gsrc, int bytes, bool use_cg) {
  if (use_cg) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sd), "l"(gsrc), "r"(bytes));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(sd), "l"(gsrc), "r"(bytes));
  }
}

__global__ __launch_bounds__(128) void phase_merge_fast_cpasync3_w4_s32(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d_col0 = blockIdx.y * 32;
  const int d_base = d_col0 + lane;
  const int s_local = tid >> 3;
  const int col4 = (tid & 7) << 2;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_row = partial + int64_t(row) * splits * 512 + d_col0;

  __shared__ float s_ok[256];
  __shared__ float s_nk[256];
  __shared__ float s_wmax[4];
  __shared__ unsigned s_vmask[8];
  __shared__ float sP[3][32][36];
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float den = 0.f;
  float acc = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    if (warp == 0) acc = __ldg(part_row + lane);
  }

  auto issue_w = [&](int c_base, int w, int buf) {
    const int sp0 = c_base + w * 32 + s_local;
    const int sp1 = sp0 + 16;
    const uint32_t sd0 = uint32_t(__cvta_generic_to_shared(&sP[buf][s_local][col4]));
    const uint32_t sd1 = uint32_t(__cvta_generic_to_shared(&sP[buf][s_local + 16][col4]));
    const bool v0 = (sp0 >= fold_k0 && sp0 < splits);
    const bool v1 = (sp1 >= fold_k0 && sp1 < splits);
    merge_cp_async_16(sd0, v0 ? static_cast<const void*>(part_row + int64_t(sp0) * 512 + col4) : static_cast<const void*>(part_row), v0 ? 16 : 0, true);
    merge_cp_async_16(sd1, v1 ? static_cast<const void*>(part_row + int64_t(sp1) * 512 + col4) : static_cast<const void*>(part_row), v1 ? 16 : 0, true);
    asm volatile("cp.async.commit_group;\n");
  };

  for (int c_base = 0; c_base < splits; c_base += 256) {
    const int c_end = min(256, splits - c_base);
    const int n_w = (c_end + 31) >> 5;
    issue_w(c_base, 0, 0);
    if (n_w > 1) issue_w(c_base, 1, 1);

    const int n_sub = (c_end > 128) ? 2 : 1;
    for (int sub = 0; sub < n_sub; ++sub) {
      const int sp = c_base + sub * 128 + tid;
      const float lse_w = (sp >= fold_k0 && sp < splits) ? plse_row[sp] : -INFINITY;
      const bool valid_w = (lse_w != -INFINITY);
      float pmax = lse_w;
      #pragma unroll
      for (int off = 1; off <= 16; off <<= 1) {
        float up = __shfl_up_sync(0xffffffff, pmax, off);
        if (lane >= off) pmax = fmaxf(pmax, up);
      }
      if (lane == 31) s_wmax[warp] = pmax;
      unsigned vm_w = __ballot_sync(0xffffffff, valid_w);
      if (lane == 0) s_vmask[sub * 4 + warp] = vm_w;
      if (sub == 0 && n_sub == 1) {
        if (n_w > 1) { asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
      }
      __syncthreads();
      float wb = prev_max_cur;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u < warp) wb = fmaxf(wb, s_wmax[u]);
      }
      float next_pm = wb;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u >= warp) next_pm = fmaxf(next_pm, s_wmax[u]);
      }
      prev_max_cur = next_pm;
      const float cmax = fmaxf(wb, pmax);
      float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
      if (lane == 0) prev_m_k = wb;
      if (valid_w) {
        s_ok[sub * 128 + tid] = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
        s_nk[sub * 128 + tid] = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
      }
      if (sub == 0 && n_sub == 2) __syncthreads();
    }

    if (n_sub == 2) {
      if (n_w > 1) { asm volatile("cp.async.wait_group 1;\n"); }
      else { asm volatile("cp.async.wait_group 0;\n"); }
    }
    __syncthreads();

    for (int w = 0; w < n_w; ++w) {
      if (w + 2 < n_w) {
        issue_w(c_base, w + 2, (w + 2) % 3);
      }
      if (warp == 0) {
        const int cur = w % 3;
        const unsigned vm = s_vmask[w];
        const int bk = w * 32;
        if (vm == 0xffffffffu) {
          #pragma unroll
          for (int k = 0; k < 32; ++k) {
            const float ok = s_ok[bk + k];
            const float nk = s_nk[bk + k];
            const float pv = sP[cur][k][lane];
            acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (c_base == 0 && w == 0 && fold_k0 == 16 && vm == 0xffff0000u) {
          #pragma unroll
          for (int k = 16; k < 32; ++k) {
            const float ok = s_ok[k];
            const float nk = s_nk[k];
            const float pv = sP[cur][k][lane];
            acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (c_base == 0 && w == 0 && fold_k0 == 8 && vm == 0xffffff00u) {
          #pragma unroll
          for (int k = 8; k < 32; ++k) {
            const float ok = s_ok[k];
            const float nk = s_nk[k];
            const float pv = sP[cur][k][lane];
            acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (vm) {
          for (int k = 0; k < 32; ++k) {
            if ((vm >> k) & 1u) {
              const float ok = s_ok[bk + k];
              const float nk = s_nk[bk + k];
              const float pv = sP[cur][k][lane];
              acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
              den = __fmaf_rn(den, ok, nk);
            }
          }
        }
      }
      if (w + 1 < n_w) {
        if (w + 2 < n_w) { asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
      }
      if (w + 1 < n_w || c_base + 256 < splits) {
        __syncthreads();
      }
    }
  }
  if (warp == 0) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    output[int64_t(row) * 512 + d_base] = merge_bf16_bits(__fmul_rn(acc, inv));
    if (blockIdx.y == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

__global__ __launch_bounds__(256) void phase_merge_fast_cpasync3_d64_w8_s32(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d_col0 = blockIdx.y * 64;
  const int s_local = tid >> 4;
  const int col4 = (tid & 15) << 2;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_row = partial + int64_t(row) * splits * 512 + d_col0;

  __shared__ float s_ok[256];
  __shared__ float s_nk[256];
  __shared__ float s_wmax[8];
  __shared__ unsigned s_vmask[8];
  __shared__ float sP[3][32][68];
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float den = 0.f;
  float acc = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    if (warp < 2) acc = __ldg(part_row + warp * 32 + lane);
  }

  auto issue_w = [&](int c_base, int w, int buf) {
    const int sp0 = c_base + w * 32 + s_local;
    const int sp1 = sp0 + 16;
    const uint32_t sd0 = uint32_t(__cvta_generic_to_shared(&sP[buf][s_local][col4]));
    const uint32_t sd1 = uint32_t(__cvta_generic_to_shared(&sP[buf][s_local + 16][col4]));
    const bool v0 = (sp0 >= fold_k0 && sp0 < splits);
    const bool v1 = (sp1 >= fold_k0 && sp1 < splits);
    merge_cp_async_16(sd0, v0 ? static_cast<const void*>(part_row + int64_t(sp0) * 512 + col4) : static_cast<const void*>(part_row), v0 ? 16 : 0, true);
    merge_cp_async_16(sd1, v1 ? static_cast<const void*>(part_row + int64_t(sp1) * 512 + col4) : static_cast<const void*>(part_row), v1 ? 16 : 0, true);
    asm volatile("cp.async.commit_group;\n");
  };

  for (int c_base = 0; c_base < splits; c_base += 256) {
    const int c_end = min(256, splits - c_base);
    const int n_w = (c_end + 31) >> 5;
    issue_w(c_base, 0, 0);
    if (n_w > 1) issue_w(c_base, 1, 1);

    const int sp = c_base + tid;
    const float lse_w = (sp >= fold_k0 && sp < splits) ? plse_row[sp] : -INFINITY;
    const bool valid_w = (lse_w != -INFINITY);
    float pmax = lse_w;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      float up = __shfl_up_sync(0xffffffff, pmax, off);
      if (lane >= off) pmax = fmaxf(pmax, up);
    }
    if (lane == 31) s_wmax[warp] = pmax;
    unsigned vm_w = __ballot_sync(0xffffffff, valid_w);
    if (lane == 0) s_vmask[warp] = vm_w;

    if (n_w > 1) { asm volatile("cp.async.wait_group 1;\n"); }
    else { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();

    float wb = prev_max_cur;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < warp) wb = fmaxf(wb, s_wmax[u]);
    }
    float next_pm = wb;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u >= warp) next_pm = fmaxf(next_pm, s_wmax[u]);
    }
    prev_max_cur = next_pm;
    const float cmax = fmaxf(wb, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = wb;
    if (valid_w) {
      s_ok[tid] = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
      s_nk[tid] = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
    }
    __syncthreads();

    const int d_off = warp * 32 + lane;
    for (int w = 0; w < n_w; ++w) {
      if (w + 2 < n_w) {
        issue_w(c_base, w + 2, (w + 2) % 3);
      }
      if (warp < 2) {
        const int cur = w % 3;
        const unsigned vm = s_vmask[w];
        const int bk = w * 32;
        if (vm == 0xffffffffu) {
          #pragma unroll
          for (int k = 0; k < 32; ++k) {
            const float ok = s_ok[bk + k];
            const float nk = s_nk[bk + k];
            const float pv = sP[cur][k][d_off];
            acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (c_base == 0 && w == 0 && fold_k0 == 16 && vm == 0xffff0000u) {
          #pragma unroll
          for (int k = 16; k < 32; ++k) {
            const float ok = s_ok[k];
            const float nk = s_nk[k];
            const float pv = sP[cur][k][d_off];
            acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (c_base == 0 && w == 0 && fold_k0 == 8 && vm == 0xffffff00u) {
          #pragma unroll
          for (int k = 8; k < 32; ++k) {
            const float ok = s_ok[k];
            const float nk = s_nk[k];
            const float pv = sP[cur][k][d_off];
            acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (vm) {
          for (int k = 0; k < 32; ++k) {
            if ((vm >> k) & 1u) {
              const float ok = s_ok[bk + k];
              const float nk = s_nk[bk + k];
              const float pv = sP[cur][k][d_off];
              acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
              den = __fmaf_rn(den, ok, nk);
            }
          }
        }
      }
      if (w + 1 < n_w) {
        if (w + 2 < n_w) { asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
      }
      if (w + 1 < n_w || c_base + 256 < splits) {
        __syncthreads();
      }
    }
  }
  if (warp < 2) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    output[int64_t(row) * 512 + d_col0 + warp * 32 + lane] = merge_bf16_bits(__fmul_rn(acc, inv));
    if (blockIdx.y == 0 && warp == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

template <int GRID_Y, int S_UNROLL = 32>
__global__ __launch_bounds__(32) void phase_merge_fast_direct(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  constexpr int D_CTA = 512 / GRID_Y;
  constexpr int VEC = (D_CTA >= 32) ? (D_CTA / 32) : 1;
  const int lane = threadIdx.x;
  const int d_off = (D_CTA >= 32) ? (lane * VEC) : (lane & (D_CTA - 1));
  const bool active_col = (D_CTA >= 32) ? true : (lane < D_CTA);
  const int d_base = blockIdx.y * D_CTA + d_off;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;

  __shared__ float s_ok[256];
  __shared__ float s_nk[256];
  __shared__ unsigned s_vmask[8];
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float den = 0.f;
  float acc[VEC];
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    if (active_col) {
      if constexpr (VEC == 1) acc[0] = __ldg(part_col);
      else if constexpr (VEC == 2) { float2 v2 = __ldg(reinterpret_cast<const float2*>(part_col)); acc[0] = v2.x; acc[1] = v2.y; }
      else { float4 v4 = __ldg(reinterpret_cast<const float4*>(part_col)); acc[0] = v4.x; acc[1] = v4.y; acc[2] = v4.z; acc[3] = v4.w; }
    } else {
      #pragma unroll
      for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
    }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }

  for (int c_base = 0; c_base < splits; c_base += 256) {
    const int c_end = min(256, splits - c_base);
    for (int s_off = 0; s_off < c_end; s_off += 32) {
      const int sp = c_base + s_off + lane;
      const float lse_w = (sp >= fold_k0 && sp < splits) ? plse_row[sp] : -INFINITY;
      const bool valid_w = (lse_w != -INFINITY);
      float pmax = lse_w;
      #pragma unroll
      for (int off = 1; off <= 16; off <<= 1) {
        float up = __shfl_up_sync(0xffffffff, pmax, off);
        if (lane >= off) pmax = fmaxf(pmax, up);
      }
      float cmax = fmaxf(prev_max_cur, pmax);
      float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
      if (lane == 0) prev_m_k = prev_max_cur;
      prev_max_cur = __shfl_sync(0xffffffff, cmax, 31);
      if (valid_w) {
        s_ok[s_off + lane] = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
        s_nk[s_off + lane] = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
      }
      unsigned vm = __ballot_sync(0xffffffff, valid_w);
      if (lane == 0) s_vmask[s_off >> 5] = vm;
    }
    __syncwarp();

    for (int w = 0; w < (c_end + 31) >> 5; ++w) {
      unsigned vm = s_vmask[w];
      if (!vm) continue;
      const int base_k = w * 32;
      if (vm == 0xffffffffu) {
        #pragma unroll
        for (int s0_off = 0; s0_off < 32; s0_off += S_UNROLL) {
          float pb[S_UNROLL][VEC];
          const int s0 = c_base + base_k + s0_off;
          if (active_col) {
            #pragma unroll
            for (int k = 0; k < S_UNROLL; ++k) {
              const float* src = part_col + int64_t(s0 + k) * 512;
              if constexpr (VEC == 1) pb[k][0] = __ldg(src);
              else if constexpr (VEC == 2) { float2 v2 = __ldg(reinterpret_cast<const float2*>(src)); pb[k][0] = v2.x; pb[k][1] = v2.y; }
              else { float4 v4 = __ldg(reinterpret_cast<const float4*>(src)); pb[k][0] = v4.x; pb[k][1] = v4.y; pb[k][2] = v4.z; pb[k][3] = v4.w; }
            }
          }
          #pragma unroll
          for (int k = 0; k < S_UNROLL; ++k) {
            const float ok = s_ok[base_k + s0_off + k];
            const float nk = s_nk[base_k + s0_off + k];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      } else {
        for (int k = 0; k < 32; ++k) {
          if ((vm >> k) & 1u) {
            const float* src = part_col + int64_t(c_base + base_k + k) * 512;
            float pb[VEC];
            if (active_col) {
              if constexpr (VEC == 1) pb[0] = __ldg(src);
              else if constexpr (VEC == 2) { float2 v2 = __ldg(reinterpret_cast<const float2*>(src)); pb[0] = v2.x; pb[1] = v2.y; }
              else { float4 v4 = __ldg(reinterpret_cast<const float4*>(src)); pb[0] = v4.x; pb[1] = v4.y; pb[2] = v4.z; pb[3] = v4.w; }
            }
            const float ok = s_ok[base_k + k];
            const float nk = s_nk[base_k + k];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[v], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  if (active_col) {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
      output[int64_t(row) * 512 + d_base + v] = merge_bf16_bits(__fmul_rn(acc[v], inv));
    }
  }
  if (blockIdx.y == 0 && lane == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, int VEC>
__global__ __launch_bounds__((512 / GRID_Y) / VEC) void phase_merge_fast_le4(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 512 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = blockIdx.y * D_CTA + tid * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const float fold_max = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  const float lse_w = (lane >= fold_k0 && lane < splits) ? __ldg(plse_row + lane) : -INFINITY;
  float pb[4][VEC];
  if (fold_k0 == 0 && splits == 4) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      merge_load_vec<VEC>(part_col + int64_t(k) * 512, pb[k]);
    }
  } else {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if ((k == 0 && fold_k0 >= 2 && fold_max != -INFINITY) || (k >= fold_k0 && k < splits)) {
        merge_load_vec<VEC>(part_col + int64_t(k) * 512, pb[k]);
      }
    }
  }
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  const bool valid_w = (lse_w != -INFINITY);
  unsigned vm = __ballot_sync(0xffffffff, valid_w);
  float prev_max_cur = fold_max, den = 0.f;
  float acc[VEC];
  if (fold_k0 >= 2 && fold_max != -INFINITY) {
    den = __ldg(plse_row + 1);
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = pb[0][v];
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }
  if (vm == 0xfu && fold_k0 == 0) {
    float pmax = lse_w;
    float up1 = __shfl_up_sync(0xffffffff, pmax, 1); if (lane >= 1) pmax = fmaxf(pmax, up1);
    float up2 = __shfl_up_sync(0xffffffff, pmax, 2); if (lane >= 2) pmax = fmaxf(pmax, up2);
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 3);
    const float os_w = (cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E));
    const float ns_w = (lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E));
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float ok = __shfl_sync(0xffffffff, os_w, k);
      const float nk = __shfl_sync(0xffffffff, ns_w, k);
      #pragma unroll
      for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
      den = __fmaf_rn(den, ok, nk);
    }
  } else if (vm) {
    float pmax = lse_w;
    float up1 = __shfl_up_sync(0xffffffff, pmax, 1); if (lane >= 1) pmax = fmaxf(pmax, up1);
    float up2 = __shfl_up_sync(0xffffffff, pmax, 2); if (lane >= 2) pmax = fmaxf(pmax, up2);
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 3);
    const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if ((vm >> k) & 1u) {
        const float ok = __shfl_sync(0xffffffff, os_w, k);
        const float nk = __shfl_sync(0xffffffff, ns_w, k);
        #pragma unroll
        for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
        den = __fmaf_rn(den, ok, nk);
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  merge_store_bf16_vec<VEC>(output + int64_t(row) * 512 + d_base, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, int VEC, int CHUNK>
__global__ __launch_bounds__((512 / GRID_Y) / VEC) void phase_merge_fast_le16(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 512 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = blockIdx.y * D_CTA + tid * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const float lse_w = (lane >= fold_k0 && lane < splits) ? __ldg(plse_row + lane) : -INFINITY;
  const bool valid_w = (lse_w != -INFINITY);
  unsigned vm = __ballot_sync(0xffffffff, valid_w);
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY, den = 0.f;
  float acc[VEC];
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    merge_load_vec<VEC>(part_col, acc);
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }
  if (vm) {
    float pmax = lse_w;
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
      float up = __shfl_up_sync(0xffffffff, pmax, off);
      if (lane >= off) pmax = fmaxf(pmax, up);
    }
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 15);
    const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    if (vm == 0xffffu && splits == 16) {
      #pragma unroll
      for (int s0 = 0; s0 < 16; s0 += CHUNK) {
        float pb[CHUNK][VEC];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 512, pb[k]);
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, s0 + k);
          const float nk = __shfl_sync(0xffffffff, ns_w, s0 + k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    } else if (vm == 0x00ffu && splits == 8) {
      #pragma unroll
      for (int s0 = 0; s0 < 8; s0 += CHUNK) {
        float pb[CHUNK][VEC];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 512, pb[k]);
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, s0 + k);
          const float nk = __shfl_sync(0xffffffff, ns_w, s0 + k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    } else if (fold_k0 == 8 && splits == 16 && vm == 0xff00u) {
      #pragma unroll
      for (int s0 = 8; s0 < 16; s0 += CHUNK) {
        float pb[CHUNK][VEC];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 512, pb[k]);
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, s0 + k);
          const float nk = __shfl_sync(0xffffffff, ns_w, s0 + k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[k][v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    } else {
      for (int k = 0; k < 16; ++k) {
        if ((vm >> k) & 1u) {
          float pb[VEC];
          merge_load_vec<VEC>(part_col + int64_t(k) * 512, pb);
          const float ok = __shfl_sync(0xffffffff, os_w, k);
          const float nk = __shfl_sync(0xffffffff, ns_w, k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  merge_store_bf16_vec<VEC>(output + int64_t(row) * 512 + d_base, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, int VEC, int CHUNK>
__global__ __launch_bounds__((512 / GRID_Y) / VEC) void phase_merge_fast_swpipe(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 512 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = blockIdx.y * D_CTA + tid * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY, den = 0.f;
  float acc[VEC];
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    merge_load_vec<VEC>(part_col, acc);
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }
  for (int s0 = 0; s0 < splits; s0 += 32) {
    const int sp = s0 + lane;
    const float lse_w = (sp >= fold_k0 && sp < splits) ? __ldg(plse_row + sp) : -INFINITY;
    const bool valid_w = (lse_w != -INFINITY);
    unsigned vm = __ballot_sync(0xffffffff, valid_w);
    if (!vm) continue;
    float pmax = lse_w;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      float up = __shfl_up_sync(0xffffffff, pmax, off);
      if (lane >= off) pmax = fmaxf(pmax, up);
    }
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 31);
    const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    if (vm == 0xffffffffu) {
      float pbA[CHUNK][VEC];
      #pragma unroll
      for (int k = 0; k < CHUNK; ++k) {
        merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 512, pbA[k]);
      }
      #pragma unroll
      for (int s4 = 0; s4 < 32; s4 += CHUNK) {
        float pbB[CHUNK][VEC];
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            merge_load_vec<VEC>(part_col + int64_t(s0 + s4 + CHUNK + k) * 512, pbB[k]);
          }
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, s4 + k);
          const float nk = __shfl_sync(0xffffffff, ns_w, s4 + k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pbA[k][v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) pbA[k][v] = pbB[k][v];
          }
        }
      }
    } else if (s0 == 0 && fold_k0 == 16 && vm == 0xffff0000u) {
      float pbA[CHUNK][VEC];
      #pragma unroll
      for (int k = 0; k < CHUNK; ++k) {
        merge_load_vec<VEC>(part_col + int64_t(16 + k) * 512, pbA[k]);
      }
      #pragma unroll
      for (int s4 = 16; s4 < 32; s4 += CHUNK) {
        float pbB[CHUNK][VEC];
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            merge_load_vec<VEC>(part_col + int64_t(s4 + CHUNK + k) * 512, pbB[k]);
          }
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, s4 + k);
          const float nk = __shfl_sync(0xffffffff, ns_w, s4 + k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pbA[k][v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) pbA[k][v] = pbB[k][v];
          }
        }
      }
    } else if (s0 == 0 && fold_k0 == 8 && vm == 0xffffff00u && (24 % CHUNK == 0)) {
      float pbA[CHUNK][VEC];
      #pragma unroll
      for (int k = 0; k < CHUNK; ++k) {
        merge_load_vec<VEC>(part_col + int64_t(8 + k) * 512, pbA[k]);
      }
      #pragma unroll
      for (int s4 = 8; s4 < 32; s4 += CHUNK) {
        float pbB[CHUNK][VEC];
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            merge_load_vec<VEC>(part_col + int64_t(s4 + CHUNK + k) * 512, pbB[k]);
          }
        }
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, s4 + k);
          const float nk = __shfl_sync(0xffffffff, ns_w, s4 + k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pbA[k][v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) pbA[k][v] = pbB[k][v];
          }
        }
      }
    } else {
      for (int k = 0; k < 32; ++k) {
        if ((vm >> k) & 1u) {
          float pb[VEC];
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 512, pb);
          const float ok = __shfl_sync(0xffffffff, os_w, k);
          const float nk = __shfl_sync(0xffffffff, ns_w, k);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) acc[v] = __fmaf_rn(acc[v], ok, __fmul_rn(pb[v], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  merge_store_bf16_vec<VEC>(output + int64_t(row) * 512 + d_base, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y>
__global__ __launch_bounds__(32) void phase_merge_fast_reg_direct(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  constexpr int D_CTA = 512 / GRID_Y;
  const int lane = threadIdx.x;
  const bool active_col = (D_CTA >= 32) ? true : (lane < D_CTA);
  const int d_base = blockIdx.y * D_CTA + (active_col ? lane : 0);
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY, den = 0.f, acc = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    if (active_col) acc = __ldg(part_col);
  }
  for (int s0 = 0; s0 < splits; s0 += 32) {
    const int sp = s0 + lane;
    const float lse_w = (sp >= fold_k0 && sp < splits) ? __ldg(plse_row + sp) : -INFINITY;
    const bool valid_w = (lse_w != -INFINITY);
    unsigned vm = __ballot_sync(0xffffffff, valid_w);
    if (!vm) continue;
    float pmax = lse_w;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      float up = __shfl_up_sync(0xffffffff, pmax, off);
      if (lane >= off) pmax = fmaxf(pmax, up);
    }
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 31);
    const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    if (vm == 0xffffffffu) {
      float pb[32];
      if (active_col) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) pb[k] = __ldg(part_col + int64_t(s0 + k) * 512);
      }
      #pragma unroll
      for (int k = 0; k < 32; ++k) {
        const float ok = __shfl_sync(0xffffffff, os_w, k);
        const float nk = __shfl_sync(0xffffffff, ns_w, k);
        if (active_col) acc = __fmaf_rn(acc, ok, __fmul_rn(pb[k], nk));
        den = __fmaf_rn(den, ok, nk);
      }
    } else {
      for (int k = 0; k < 32; ++k) {
        if ((vm >> k) & 1u) {
          const float pv = active_col ? __ldg(part_col + int64_t(s0 + k) * 512) : 0.0f;
          const float ok = __shfl_sync(0xffffffff, os_w, k);
          const float nk = __shfl_sync(0xffffffff, ns_w, k);
          if (active_col) acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  if (active_col) output[int64_t(row) * 512 + d_base] = merge_bf16_bits(__fmul_rn(acc, inv));
  if (blockIdx.y == 0 && lane == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

__global__ __launch_bounds__(32) void phase_merge_fast_le4_par16(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int lane = threadIdx.x;
  const int col4 = lane & 7;
  const int sp = lane >> 3;
  const int d_base = blockIdx.y * 32 + col4 * 4;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const float fold_max = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  const float lse_w = (lane >= fold_k0 && lane < splits) ? __ldg(plse_row + lane) : -INFINITY;
  float pb[4] = {0.f, 0.f, 0.f, 0.f};
  if ((sp == 0 && fold_k0 >= 2 && fold_max != -INFINITY) || (sp >= fold_k0 && sp < splits)) {
    merge_load_vec<4>(part_col + int64_t(sp) * 512, pb);
  }
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  const bool valid_w = (lse_w != -INFINITY);
  unsigned vm = __ballot_sync(0xffffffff, valid_w);
  float prev_max_cur = fold_max, den = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (fold_k0 >= 2 && fold_max != -INFINITY && sp == 0) {
    den = __ldg(plse_row + 1);
    #pragma unroll
    for (int v = 0; v < 4; ++v) acc[v] = pb[v];
  }
  if (vm) {
    float pmax = lse_w;
    float up1 = __shfl_up_sync(0xffffffff, pmax, 1); if (lane >= 1) pmax = fmaxf(pmax, up1);
    float up2 = __shfl_up_sync(0xffffffff, pmax, 2); if (lane >= 2) pmax = fmaxf(pmax, up2);
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 3);
    const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float ok = __shfl_sync(0xffffffff, os_w, k);
      const float nk = __shfl_sync(0xffffffff, ns_w, k);
      const int src_lane = k * 8 + col4;
      const float pv0 = __shfl_sync(0xffffffff, pb[0], src_lane);
      const float pv1 = __shfl_sync(0xffffffff, pb[1], src_lane);
      const float pv2 = __shfl_sync(0xffffffff, pb[2], src_lane);
      const float pv3 = __shfl_sync(0xffffffff, pb[3], src_lane);
      if ((vm >> k) & 1u) {
        acc[0] = __fmaf_rn(acc[0], ok, __fmul_rn(pv0, nk));
        acc[1] = __fmaf_rn(acc[1], ok, __fmul_rn(pv1, nk));
        acc[2] = __fmaf_rn(acc[2], ok, __fmul_rn(pv2, nk));
        acc[3] = __fmaf_rn(acc[3], ok, __fmul_rn(pv3, nk));
        den = __fmaf_rn(den, ok, nk);
      }
    }
  }
  if (sp == 0) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    merge_store_bf16_vec<4>(output + int64_t(row) * 512 + d_base, acc, inv);
    if (blockIdx.y == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

__device__ __forceinline__ void mpipe_cp_async_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.u32 p, %2, 0;\n"
      "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
      "}\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(int(pred)) : "memory");
}

template <int GRID_Y, int THREADS, int STAGES>
__global__ __launch_bounds__(THREADS) void phase_merge_fast_mpipe(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 512 / GRID_Y;
  constexpr int VEC_T = D_CTA / 4;
  constexpr int COMP_WARPS = D_CTA / 32;
  static_assert(THREADS == 32 * VEC_T, "THREADS * 4 must equal 32 * D_CTA");
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int sp_local = tid / VEC_T;
  const int col4 = tid & (VEC_T - 1);
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_cta = partial + int64_t(row) * splits * 512 + blockIdx.y * D_CTA;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  __shared__ __align__(16) float sP[STAGES][32][D_CTA];
  __shared__ float sOs[1024];
  __shared__ float sNs[1024];
  __shared__ unsigned sVm[32];
  __shared__ int sActive[32];
  __shared__ int sNumActive;
  __shared__ float sFinalMax;

  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  if (wid == 0) {
    float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
    int n_act = 0;
    for (int s0 = 0; s0 < splits; s0 += 32) {
      const int sp = s0 + lane;
      const float lse_w = (sp >= fold_k0 && sp < splits) ? __ldg(plse_row + sp) : -INFINITY;
      const bool valid_w = (lse_w != -INFINITY);
      unsigned vm = __ballot_sync(0xffffffff, valid_w);
      if (vm) {
        float pmax = lse_w;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
          float up = __shfl_up_sync(0xffffffff, pmax, off);
          if (lane >= off) pmax = fmaxf(pmax, up);
        }
        float cmax = fmaxf(prev_max_cur, pmax);
        float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
        if (lane == 0) prev_m_k = prev_max_cur;
        prev_max_cur = __shfl_sync(0xffffffff, cmax, 31);
        const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
        const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
        if (sp < 1024) {
          sOs[sp] = os_w;
          sNs[sp] = ns_w;
        }
        if (lane == 0) {
          const int cidx = s0 >> 5;
          sVm[cidx] = vm;
          sActive[n_act++] = cidx;
        }
      }
    }
    if (lane == 0) {
      sNumActive = n_act;
      sFinalMax = prev_max_cur;
    }
  }
  __syncthreads();

  const int n_act = sNumActive;
  float acc = 0.f, den = 0.f;
  if (fold_k0 >= 2 && wid < COMP_WARPS) {
    const float fold_max = __ldg(plse_row);
    if (fold_max != -INFINITY) {
      den = __ldg(plse_row + 1);
      acc = __ldg(part_cta + wid * 32 + lane);
    }
  }

  auto issue_chunk = [&](int act_idx) {
    const int slot = act_idx % STAGES;
    const int cidx = sActive[act_idx];
    const int s0 = cidx << 5;
    const unsigned vm = sVm[cidx];
    const bool pred = ((vm >> sp_local) & 1u) != 0u;
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sP[slot][sp_local][col4 * 4]));
    const void* gaddr = part_cta + int64_t(s0 + sp_local) * 512 + col4 * 4;
    mpipe_cp_async_16(saddr, gaddr, pred);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  for (int st = 0; st < STAGES - 1 && st < n_act; ++st) {
    issue_chunk(st);
  }

  for (int idx = 0; idx < n_act; ++idx) {
    if (idx + STAGES - 1 < n_act) {
      issue_chunk(idx + STAGES - 1);
    }
    const int rem = n_act - 1 - idx;
    if constexpr (STAGES >= 3) {
      if (rem >= 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      else if (rem == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    } else {
      if (rem >= 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    if (wid < COMP_WARPS) {
      const int cur = idx % STAGES;
      const int cidx = sActive[idx];
      const int s0 = cidx << 5;
      const unsigned vm = sVm[cidx];
      const int col = wid * 32 + lane;
      const float os_w = sOs[s0 + lane];
      const float ns_w = sNs[s0 + lane];
      if (vm == 0xffffffffu) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
          const float ok = __shfl_sync(0xffffffff, os_w, k);
          const float nk = __shfl_sync(0xffffffff, ns_w, k);
          acc = __fmaf_rn(acc, ok, __fmul_rn(sP[cur][k][col], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      } else {
        for (int k = 0; k < 32; ++k) {
          if ((vm >> k) & 1u) {
            const float ok = __shfl_sync(0xffffffff, os_w, k);
            const float nk = __shfl_sync(0xffffffff, ns_w, k);
            acc = __fmaf_rn(acc, ok, __fmul_rn(sP[cur][k][col], nk));
            den = __fmaf_rn(den, ok, nk);
          }
        }
      }
    }
    __syncthreads();
  }

  if (wid < COMP_WARPS) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    const int col = wid * 32 + lane;
    output[int64_t(row) * 512 + blockIdx.y * D_CTA + col] = merge_bf16_bits(__fmul_rn(acc, inv));
    if (blockIdx.y == 0 && tid == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(sFinalMax, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

template <int GRID_Y, int CHUNK>
__global__ __launch_bounds__(32) void phase_merge_fast_lds_c8(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 512 / GRID_Y;
  const int lane = threadIdx.x;
  const int d_base = blockIdx.y * D_CTA + lane;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  __shared__ float sOs[32];
  __shared__ float sNs[32];
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY, den = 0.f, acc = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    acc = __ldg(part_col);
  }
  for (int s0 = 0; s0 < splits; s0 += 32) {
    const int sp = s0 + lane;
    const float lse_w = (sp >= fold_k0 && sp < splits) ? __ldg(plse_row + sp) : -INFINITY;
    const bool valid_w = (lse_w != -INFINITY);
    unsigned vm = __ballot_sync(0xffffffff, valid_w);
    if (!vm) continue;
    float pmax = lse_w;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      float up = __shfl_up_sync(0xffffffff, pmax, off);
      if (lane >= off) pmax = fmaxf(pmax, up);
    }
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 31);
    sOs[lane] = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    sNs[lane] = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    __syncwarp();
    if (vm == 0xffffffffu) {
      #pragma unroll
      for (int b = 0; b < 32; b += CHUNK) {
        float pb[CHUNK];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) pb[k] = __ldg(part_col + int64_t(s0 + b + k) * 512);
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = sOs[b + k];
          const float nk = sNs[b + k];
          acc = __fmaf_rn(acc, ok, __fmul_rn(pb[k], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    } else if (s0 == 0 && fold_k0 == 16 && vm == 0xffff0000u) {
      #pragma unroll
      for (int b = 16; b < 32; b += CHUNK) {
        float pb[CHUNK];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) pb[k] = __ldg(part_col + int64_t(b + k) * 512);
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = sOs[b + k];
          const float nk = sNs[b + k];
          acc = __fmaf_rn(acc, ok, __fmul_rn(pb[k], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    } else if (s0 == 0 && fold_k0 == 8 && vm == 0xffffff00u) {
      #pragma unroll
      for (int b = 8; b < 32; b += CHUNK) {
        float pb[CHUNK];
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) pb[k] = __ldg(part_col + int64_t(b + k) * 512);
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
          const float ok = sOs[b + k];
          const float nk = sNs[b + k];
          acc = __fmaf_rn(acc, ok, __fmul_rn(pb[k], nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    } else {
      for (int k = 0; k < 32; ++k) {
        if ((vm >> k) & 1u) {
          const float pv = __ldg(part_col + int64_t(s0 + k) * 512);
          const float ok = sOs[k];
          const float nk = sNs[k];
          acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  output[int64_t(row) * 512 + d_base] = merge_bf16_bits(__fmul_rn(acc, inv));
  if (blockIdx.y == 0 && lane == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

__global__ __launch_bounds__(32) void phase_merge_fast_le4_par8(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int lane = threadIdx.x;
  const int col8 = lane & 7;
  const int sp = lane >> 3;
  const int d_base = blockIdx.y * 64 + col8 * 8;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 512 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const float fold_max = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  const float lse_w = (lane >= fold_k0 && lane < splits) ? __ldg(plse_row + lane) : -INFINITY;
  float pb0[4] = {0.f, 0.f, 0.f, 0.f};
  float pb1[4] = {0.f, 0.f, 0.f, 0.f};
  if ((sp == 0 && fold_k0 >= 2 && fold_max != -INFINITY) || (sp >= fold_k0 && sp < splits)) {
    merge_load_vec<4>(part_col + int64_t(sp) * 512, pb0);
    merge_load_vec<4>(part_col + int64_t(sp) * 512 + 4, pb1);
  }
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;
  const bool valid_w = (lse_w != -INFINITY);
  unsigned vm = __ballot_sync(0xffffffff, valid_w);
  float prev_max_cur = fold_max, den = 0.f;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  if (fold_k0 >= 2 && fold_max != -INFINITY && sp == 0) {
    den = __ldg(plse_row + 1);
    #pragma unroll
    for (int v = 0; v < 4; ++v) { acc0[v] = pb0[v]; acc1[v] = pb1[v]; }
  }
  if (vm) {
    float pmax = lse_w;
    float up1 = __shfl_up_sync(0xffffffff, pmax, 1); if (lane >= 1) pmax = fmaxf(pmax, up1);
    float up2 = __shfl_up_sync(0xffffffff, pmax, 2); if (lane >= 2) pmax = fmaxf(pmax, up2);
    float cmax = fmaxf(prev_max_cur, pmax);
    float prev_m_k = __shfl_up_sync(0xffffffff, cmax, 1);
    if (lane == 0) prev_m_k = prev_max_cur;
    prev_max_cur = __shfl_sync(0xffffffff, cmax, 3);
    const float os_w = valid_w ? ((cmax == prev_m_k) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(prev_m_k, cmax), LOG2_E))) : 1.0f;
    const float ns_w = valid_w ? ((lse_w == cmax) ? 1.0f : ex2_noftz(__fmul_rn(__fsub_rn(lse_w, cmax), LOG2_E))) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float ok = __shfl_sync(0xffffffff, os_w, k);
      const float nk = __shfl_sync(0xffffffff, ns_w, k);
      const int src_lane = k * 8 + col8;
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float pv0 = __shfl_sync(0xffffffff, pb0[v], src_lane);
        const float pv1 = __shfl_sync(0xffffffff, pb1[v], src_lane);
        if ((vm >> k) & 1u) {
          acc0[v] = __fmaf_rn(acc0[v], ok, __fmul_rn(pv0, nk));
          acc1[v] = __fmaf_rn(acc1[v], ok, __fmul_rn(pv1, nk));
        }
      }
      if ((vm >> k) & 1u) den = __fmaf_rn(den, ok, nk);
    }
  }
  if (sp == 0) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    merge_store_bf16_vec<4>(output + int64_t(row) * 512 + d_base, acc0, inv);
    merge_store_bf16_vec<4>(output + int64_t(row) * 512 + d_base + 4, acc1, inv);
    if (blockIdx.y == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

template <typename KernelFn>
static inline int launch_merge_pdl_helper(
    KernelFn kern, dim3 grid, dim3 block, cudaStream_t cs, int pdl,
    const float* p0, const float* l0, uint16_t* dout, float* lse, int splits, int rows, int fold_k0) {
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = cs;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    void* args[] = {
        (void*)&p0, (void*)&l0, (void*)&dout, (void*)&lse, (void*)&splits, (void*)&rows, (void*)&fold_k0
    };
    return int(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(kern), args));
  }
  kern<<<grid, block, 0, cs>>>(p0, l0, dout, lse, splits, rows, fold_k0);
  return int(cudaGetLastError());
}

extern "C" int launch_phase_merge_fast(
    int mode, int use_m6, int pdl,
    const float* p0, const float* l0, void* out, float* lse,
    int splits, int rows, int fold_k0, void* stream) {
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  uint16_t* dout = static_cast<uint16_t*>(out);
  if (mode == 10 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<4, 4>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 11 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<4, 4, 4>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 12 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<2, 4, 8>, dim3(rows, 2), dim3(64), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 13) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<4, 4, 8>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 14) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<4, 4, 4>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 15) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<8, 2, 8>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_reg_direct<16>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 17 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<2, 4>, dim3(rows, 2), dim3(64), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 18 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<1, 4>, dim3(rows, 1), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 19 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<8, 2>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 20) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<16, 1, 8>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 21) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<16, 1, 16>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 22 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4_par16, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 23 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<16, 1>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 30) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<4, 4, 16>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 31) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<8, 2, 16>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 33 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<8, 2, 8>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 34 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<1, 4, 8>, dim3(rows, 1), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 36) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<1, 4, 8>, dim3(rows, 1), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 24 && splits <= 1024) {
    return launch_merge_pdl_helper(
        phase_merge_fast_mpipe<16, 256, 2>, dim3(rows, 16), dim3(256), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 25 && splits <= 1024) {
    return launch_merge_pdl_helper(
        phase_merge_fast_mpipe<16, 256, 3>, dim3(rows, 16), dim3(256), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 26 && splits <= 1024) {
    return launch_merge_pdl_helper(
        phase_merge_fast_mpipe<8, 512, 2>, dim3(rows, 8), dim3(512), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 27 && splits <= 1024) {
    return launch_merge_pdl_helper(
        phase_merge_fast_mpipe<8, 512, 3>, dim3(rows, 8), dim3(512), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 28) {
    return launch_merge_pdl_helper(
        phase_merge_fast_lds_c8<16, 8>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 37) {
    return launch_merge_pdl_helper(
        phase_merge_fast_cpasync3_w4_s32, dim3(rows, 16), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 38) {
    return launch_merge_pdl_helper(
        phase_merge_fast_cpasync3_d64_w8_s32, dim3(rows, 8), dim3(256), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 39) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<2, 4, 8>, dim3(rows, 2), dim3(64), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 40) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<2, 4, 16>, dim3(rows, 2), dim3(64), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 41) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<8, 2, 4>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 42 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4_par8, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (use_m6) {
    return launch_merge_pdl_helper(
        phase_merge_fast_direct<16, 32>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 6 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_1w<2, 4>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 8) {
    return launch_merge_pdl_helper(
        phase_merge_fast_chunked<2>, dim3(rows, 2), dim3(64), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 9) {
    return launch_merge_pdl_helper(
        phase_merge_fast_chunked<4>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_1cta<4>, dim3(rows, 1), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  if (splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_1cta<16>, dim3(rows, 1), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
  }
  return launch_merge_pdl_helper(
      phase_merge_fast_chunked<1>, dim3(rows, 1), dim3(128), cs, pdl, p0, l0, dout, lse, splits, rows, fold_k0);
}

extern "C" int configure_phase_decode() {
  int err = 0;
  err |= int(cudaFuncSetAttribute(phase_decode_opt<4, 3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3Slot));
  err |= int(cudaFuncSetAttribute(phase_decode_opt<4, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3Slot));
  err |= int(cudaFuncSetAttribute(phase_decode_opt<4, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3Slot));
  err |= int(cudaFuncSetAttribute(phase_decode_opt<8, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3Slot));
  err |= int(cudaFuncSetAttribute(phase_decode_opt<8, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3Slot));
  err |= int(cudaFuncSetAttribute(phase_decode_batch2<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3SlotB2));
  err |= int(cudaFuncSetAttribute(phase_decode_batch2<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3SlotB2));
  err |= int(cudaFuncSetAttribute(phase_decode_batch4<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem6Slot));
  err |= int(cudaFuncSetAttribute(phase_decode_batch4<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem6Slot));
  return err;
}
