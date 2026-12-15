// Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
// Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
// SPDX-License-Identifier: BSD-3-Clause
//
// This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
//
// Original file was released under the BSD 3-Clause License, with the full
// license text available at src/invariant_kernel/kernels/qwen35/fa4/LICENSE.flash-attention.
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
__device__ __forceinline__ float lg2(float x) {
  float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float rcp(float x) {
  float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ int sw(int row, int col, int width=256) {
  return row*width+(col^((row&7)*8));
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

__global__ __launch_bounds__(128) void phase_decode(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* partial, float* plse, const int* table, const int* usedq, const int* usedk,
    int B, int Qcap, int Kcap, int page, int table_width, int region,
    int64_t ks0, int64_t ks1, int64_t ks2,
    int64_t vs0, int64_t vs1, int64_t vs2) {
  const int tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, t=lane%4;
  const int qi=blockIdx.x/2, kh=blockIdx.x%2, batch=blockIdx.y, split=blockIdx.z;
  const int nq=usedq?usedq[batch]:Qcap, nk=usedk?usedk[batch]:Kcap;
  const int pos=nk-nq+qi, begin=split*region;
  const int end=min(min(nk,pos+1),begin+region);
  const int64_t rowbase=((int64_t(split)*B+batch)*Qcap+qi)*16+kh*8;
  if(qi>=nq || begin>=end) {
    for(int i=tid;i<8*256;i+=128) partial[(rowbase+i/256)*256+i%256]=0.f;
    if(tid<8) plse[((int64_t(split)*B+batch)*16+kh*8+tid)*Qcap+qi]=-INFINITY;
    return;
  }
  extern __shared__ __align__(16) unsigned char memory[];
  auto sq=reinterpret_cast<uint16_t*>(memory);
  auto sk=sq+8*256; auto sv=sk+64*256; auto sp=sv+64*256;
  auto score=reinterpret_cast<float*>(sp+8*64);
  auto maxima=score+8*68; auto sums=maxima+8; auto alpha=sums+8; auto inverse=alpha+8;
  for(int i=tid;i<8*256/8;i+=128)
    reinterpret_cast<uint4*>(sq)[i^((i/32)&7)]=reinterpret_cast<const uint4*>(Q+((int64_t(batch)*Qcap+qi)*16+kh*8)*256)[i];
  if(tid<8) { maxima[tid]=-INFINITY; sums[tid]=0.f; }
  float acc[4][4]={};
  __syncthreads();
  int last=(end-1)/64;
  for(int tile=last;tile>=begin/64;--tile) {
    const int page_shift=__ffs(page)-1;
    const int outer=table?table[batch*table_width+((tile*64)>>page_shift)]:batch;
    const int inner=table?((tile*64)&(page-1)):tile*64;
    const uint16_t* kbase=K+outer*ks0+inner*ks1+kh*ks2;
    const uint16_t* vbase=V+outer*vs0+inner*vs1+kh*vs2;
    // Vectorized global loads; physical cache strides never alter logical K.
    for(int i=tid;i<64*256/8;i+=128) {
      int token=tile*64+i/32, dim=(i%32)*8;
      const uint16_t* kg=kbase+(i/32)*ks1+dim;
      const uint16_t* vg=vbase+(i/32)*vs1+dim;
      uint32_t kd=uint32_t(__cvta_generic_to_shared(sk+sw(i/32,dim)));
      uint32_t vd=uint32_t(__cvta_generic_to_shared(sv+sw(i/32,dim)));
      int bytes=token<nk?16:0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(kd),"l"(kg),"r"(bytes));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(vd),"l"(vg),"r"(bytes));
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float dots[4]={};
    const int r=warp*16+g;
    #pragma unroll
    for(int k=0;k<256;k+=16) {
      uint32_t aa[4], bb[2];
      uint32_t ap=uint32_t(__cvta_generic_to_shared(sk+sw(warp*16+lane%16,k+(lane/16)*8)));
      uint32_t bp=uint32_t(__cvta_generic_to_shared(sq+sw(lane%8,k+((lane/8)%2)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(aa[0]),"=r"(aa[1]),"=r"(aa[2]),"=r"(aa[3]) : "r"(ap));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
          : "=r"(bb[0]),"=r"(bb[1]) : "r"(bp));
      mma(dots,aa[0],aa[1],aa[2],aa[3],bb[0],bb[1]);
    }
    score[(t*2)*68+r]=dots[0]; score[(t*2+1)*68+r]=dots[1];
    score[(t*2)*68+r+8]=dots[2]; score[(t*2+1)*68+r+8]=dots[3];
    __syncthreads();
    if(tid<64) {
      const int h=tid/8, c=tid%8;
      constexpr float scale=0.09016844005556021f; // FP32(log2(e)/16)
      float values[8], maximum=maxima[h];
      #pragma unroll
      for(int j=0;j<8;++j) {
        int col=c+j*8;
        values[j]=(tile*64+col<end)?score[h*68+col]:-INFINITY;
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
      for(int j=0;j<8;++j) {
        values[j]=ex2(__fmaf_rn(values[j],scale,bias));
        sp[sw(h,c+j*8,64)]=__bfloat16_as_ushort(__float2bfloat16_rn(values[j]));
      }
      // FA4 fadd_reduce: eight serial chains; old sum joins chain0 first.
      float sum=values[0];
      if(tile!=last) sum=__fadd_rn(c==0?__fmul_rn(sums[h],a):0.f,sum);
      #pragma unroll
      for(int j=1;j<8;++j) sum=__fadd_rn(sum,values[j]);
      sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2,8));
      sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,4,8));
      sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1,8));
      // All lanes must finish reading the old shared statistics before overwrite.
      __syncwarp();
      if(c==0) { maxima[h]=maximum; sums[h]=sum; alpha[h]=a; }
    }
    __syncthreads();
    #pragma unroll
    for(int m=0;m<4;++m) {
      if(tile!=last) {
        acc[m][0]=__fmul_rn(acc[m][0],alpha[t*2]);
        acc[m][1]=__fmul_rn(acc[m][1],alpha[t*2+1]);
        acc[m][2]=__fmul_rn(acc[m][2],alpha[t*2]);
        acc[m][3]=__fmul_rn(acc[m][3],alpha[t*2+1]);
      }
      int d=warp*64+m*16+g;
      #pragma unroll
      for(int k=0;k<64;k+=16) {
        uint32_t aa[4], bb[2];
        uint32_t ap=uint32_t(__cvta_generic_to_shared(sv+sw(k+lane%8+(lane/16)*8,warp*64+m*16+((lane/8)%2)*8)));
        uint32_t bp=uint32_t(__cvta_generic_to_shared(sp+sw(lane%8,k+((lane/8)%2)*8,64)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(aa[0]),"=r"(aa[1]),"=r"(aa[2]),"=r"(aa[3]) : "r"(ap));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(bb[0]),"=r"(bb[1]) : "r"(bp));
        mma(acc[m],aa[0],aa[1],aa[2],aa[3],bb[0],bb[1]);
      }
    }
    __syncthreads();
  }
  if(tid<8) {
    inverse[tid]=rcp(sums[tid]);
    float logsum=__fmaf_rn(maxima[tid],0.09016844005556021f,lg2(sums[tid]));
    plse[((int64_t(split)*B+batch)*16+kh*8+tid)*Qcap+qi]=__fmul_rn(logsum,0.6931471805599453f);
  }
  __syncthreads();
  #pragma unroll
  for(int m=0;m<4;++m) {
    int d=warp*64+m*16+g;
    partial[(rowbase+t*2)*256+d]=__fmul_rn(acc[m][0],inverse[t*2]);
    partial[(rowbase+t*2+1)*256+d]=__fmul_rn(acc[m][1],inverse[t*2+1]);
    partial[(rowbase+t*2)*256+d+8]=__fmul_rn(acc[m][2],inverse[t*2]);
    partial[(rowbase+t*2+1)*256+d+8]=__fmul_rn(acc[m][3],inverse[t*2+1]);
  }
}

extern "C" int launch_phase_decode(
    const void* q,const void* k,const void* v,float* p,float* l,
    const int* table,const int* uq,const int* uk,
    int B,int Q,int K,int page,int tw,int region,
    int64_t ks0,int64_t ks1,int64_t ks2,int64_t vs0,int64_t vs1,int64_t vs2,void* stream) {
  phase_decode<<<dim3(Q*2,B,(K+region-1)/region),128,72960,static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(q),static_cast<const uint16_t*>(k),static_cast<const uint16_t*>(v),
      p,l,table,uq,uk,B,Q,K,page,tw,region,ks0,ks1,ks2,vs0,vs1,vs2);
  return int(cudaGetLastError());
}

extern "C" int configure_phase_decode() {
  return int(cudaFuncSetAttribute(phase_decode,cudaFuncAttributeMaxDynamicSharedMemorySize,72960));
}

// Fast ordered exact-tree merge for (rows, splits, 256) layout written by Sm100Decode,
// with optional fused BF16 output gate: out = BF16(BF16(attn) * BF16(sigmoid(gate))).
__device__ __forceinline__ float ex2_noftz(float x) {
  float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}

__device__ __forceinline__ uint16_t merge_bf16_bits(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t gate_sigmoid_bf16_bits(uint16_t g_bits) {
  uint16_t res;
  asm(
    "{\n\t"
    "  .reg .f32 f, r16, r17, r20, r21, r22, r23, r24, r26, r27, r28;\n\t"
    "  .reg .b32 r25;\n\t"
    "  cvt.f32.bf16 f, %1;\n\t"
    "  fma.rn.f32 r16, f, 0fBBBB989D, 0f3F000000;\n\t"
    "  cvt.sat.f32.f32 r17, r16;\n\t"
    "  fma.rm.f32 r20, r17, 0f437C0000, 0f4B400001;\n\t"
    "  add.rn.f32 r21, r20, 0fCB40007F;\n\t"
    "  neg.f32 r22, r21;\n\t"
    "  fma.rn.f32 r23, f, 0fBFB8AA3B, r22;\n\t"
    "  fma.rn.f32 r24, f, 0fB2A57060, r23;\n\t"
    "  mov.b32 r25, r20;\n\t"
    "  shl.b32 r25, r25, 23;\n\t"
    "  ex2.approx.ftz.f32 r26, r24;\n\t"
    "  fma.rn.f32 r27, r26, r25, 0f3F800000;\n\t"
    "  rcp.rn.f32 r28, r27;\n\t"
    "  cvt.rn.bf16.f32 %0, r28;\n\t"
    "}"
    : "=h"(res) : "h"(g_bits));
  return res;
}

__device__ __forceinline__ uint16_t mul_bf16_bits(uint16_t a, uint16_t b) {
  uint16_t res;
  asm("mul.rn.bf16 %0, %1, %2;" : "=h"(res) : "h"(a), "h"(b));
  return res;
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

template <int VEC, bool HAS_GATE>
__device__ __forceinline__ void merge_store_bf16_vec(
    uint16_t* out_row, const uint16_t* gate_row, const float acc[VEC], float inv) {
  if constexpr (VEC == 4) {
    uint16_t bv[4];
    uint16_t gv[4];
    if constexpr (HAS_GATE) {
      *reinterpret_cast<uint2*>(gv) = *reinterpret_cast<const uint2*>(gate_row);
    }
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
      uint16_t x = merge_bf16_bits(__fmul_rn(acc[v], inv));
      bv[v] = HAS_GATE ? mul_bf16_bits(x, gate_sigmoid_bf16_bits(gv[v])) : x;
    }
    *reinterpret_cast<uint2*>(out_row) = *reinterpret_cast<const uint2*>(bv);
  } else if constexpr (VEC == 2) {
    uint16_t bv[2];
    uint16_t gv[2];
    if constexpr (HAS_GATE) {
      *reinterpret_cast<uint32_t*>(gv) = *reinterpret_cast<const uint32_t*>(gate_row);
    }
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
      uint16_t x = merge_bf16_bits(__fmul_rn(acc[v], inv));
      bv[v] = HAS_GATE ? mul_bf16_bits(x, gate_sigmoid_bf16_bits(gv[v])) : x;
    }
    *reinterpret_cast<uint32_t*>(out_row) = *reinterpret_cast<const uint32_t*>(bv);
  } else {
    uint16_t x = merge_bf16_bits(__fmul_rn(acc[0], inv));
    *out_row = HAS_GATE ? mul_bf16_bits(x, gate_sigmoid_bf16_bits(*gate_row)) : x;
  }
}

__device__ __forceinline__ void merge_cp_async_16(uint32_t sd, const void* gsrc, int bytes, bool use_cg) {
  if (use_cg) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sd), "l"(gsrc), "r"(bytes));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(sd), "l"(gsrc), "r"(bytes));
  }
}

template <int MAX_SP, bool HAS_GATE>
__global__ __launch_bounds__(64) void phase_merge_fast_1cta(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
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
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 256 + d_base;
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
      merge_load_vec<4>(part_col + int64_t(k) * 256, p_buf[k]);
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
  float maximum = __shfl_sync(0xffffffff, cmax, MAX_SP - 1);
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  const int64_t out_off = int64_t(row) * 256 + d_base;
  merge_store_bf16_vec<4, HAS_GATE>(
      output + out_off, HAS_GATE ? (gate + out_off) : nullptr, acc, inv);
  if (tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(maximum, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, int VEC, bool HAS_GATE>
__global__ __launch_bounds__((256 / GRID_Y) / VEC) void phase_merge_fast_le4(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 256 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = blockIdx.y * D_CTA + tid * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 256 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const float fold_max = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  const float lse_w = (lane >= fold_k0 && lane < splits) ? __ldg(plse_row + lane) : -INFINITY;
  float pb[4][VEC];
  if (fold_k0 == 0 && splits == 4) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      merge_load_vec<VEC>(part_col + int64_t(k) * 256, pb[k]);
    }
  } else {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if ((k == 0 && fold_k0 >= 2 && fold_max != -INFINITY) || (k >= fold_k0 && k < splits)) {
        merge_load_vec<VEC>(part_col + int64_t(k) * 256, pb[k]);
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
  const int64_t out_off = int64_t(row) * 256 + d_base;
  merge_store_bf16_vec<VEC, HAS_GATE>(
      output + out_off, HAS_GATE ? (gate + out_off) : nullptr, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, bool HAS_GATE>
__global__ __launch_bounds__(32) void phase_merge_fast_le4_par(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 256 / GRID_Y;
  constexpr int ELEMS = D_CTA / 8;  // 4 for GRID_Y=8, 8 for GRID_Y=4
  const int lane = threadIdx.x;
  const int col8 = lane & 7;
  const int sp = lane >> 3;
  const int d_base = blockIdx.y * D_CTA + col8 * ELEMS;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 256 + d_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const float fold_max = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  const float lse_w = (lane >= fold_k0 && lane < splits) ? __ldg(plse_row + lane) : -INFINITY;
  float pb0[4] = {0.f, 0.f, 0.f, 0.f};
  float pb1[4] = {0.f, 0.f, 0.f, 0.f};
  if ((sp == 0 && fold_k0 >= 2 && fold_max != -INFINITY) || (sp >= fold_k0 && sp < splits)) {
    merge_load_vec<4>(part_col + int64_t(sp) * 256, pb0);
    if constexpr (ELEMS == 8) {
      merge_load_vec<4>(part_col + int64_t(sp) * 256 + 4, pb1);
    }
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
    for (int v = 0; v < 4; ++v) {
      acc0[v] = pb0[v];
      if constexpr (ELEMS == 8) acc1[v] = pb1[v];
    }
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
        if ((vm >> k) & 1u) acc0[v] = __fmaf_rn(acc0[v], ok, __fmul_rn(pv0, nk));
        if constexpr (ELEMS == 8) {
          const float pv1 = __shfl_sync(0xffffffff, pb1[v], src_lane);
          if ((vm >> k) & 1u) acc1[v] = __fmaf_rn(acc1[v], ok, __fmul_rn(pv1, nk));
        }
      }
      if ((vm >> k) & 1u) den = __fmaf_rn(den, ok, nk);
    }
  }
  if (sp == 0) {
    const float inv = (den > 0.f) ? (1.f / den) : 0.f;
    const int64_t out_off = int64_t(row) * 256 + d_base;
    merge_store_bf16_vec<4, HAS_GATE>(
        output + out_off, HAS_GATE ? (gate + out_off) : nullptr, acc0, inv);
    if constexpr (ELEMS == 8) {
      merge_store_bf16_vec<4, HAS_GATE>(
          output + out_off + 4, HAS_GATE ? (gate + out_off + 4) : nullptr, acc1, inv);
    }
    if (blockIdx.y == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

template <int GRID_Y, int VEC, int CHUNK, bool HAS_GATE>
__global__ __launch_bounds__((256 / GRID_Y) / VEC) void phase_merge_fast_le16(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 256 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = blockIdx.y * D_CTA + tid * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 256 + d_base;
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
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 256, pb[k]);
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
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 256, pb[k]);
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
          merge_load_vec<VEC>(part_col + int64_t(k) * 256, pb);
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
  const int64_t out_off = int64_t(row) * 256 + d_base;
  merge_store_bf16_vec<VEC, HAS_GATE>(
      output + out_off, HAS_GATE ? (gate + out_off) : nullptr, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, int VEC, int CHUNK, bool HAS_GATE>
__global__ __launch_bounds__((256 / GRID_Y) / VEC) void phase_merge_fast_swpipe(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  constexpr int D_CTA = 256 / GRID_Y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int d_base = blockIdx.y * D_CTA + tid * VEC;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 256 + d_base;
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
        merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 256, pbA[k]);
      }
      #pragma unroll
      for (int s4 = 0; s4 < 32; s4 += CHUNK) {
        float pbB[CHUNK][VEC];
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            merge_load_vec<VEC>(part_col + int64_t(s0 + s4 + CHUNK + k) * 256, pbB[k]);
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
        merge_load_vec<VEC>(part_col + int64_t(16 + k) * 256, pbA[k]);
      }
      #pragma unroll
      for (int s4 = 16; s4 < 32; s4 += CHUNK) {
        float pbB[CHUNK][VEC];
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            merge_load_vec<VEC>(part_col + int64_t(s4 + CHUNK + k) * 256, pbB[k]);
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
        merge_load_vec<VEC>(part_col + int64_t(8 + k) * 256, pbA[k]);
      }
      #pragma unroll
      for (int s4 = 8; s4 < 32; s4 += CHUNK) {
        float pbB[CHUNK][VEC];
        if (s4 + CHUNK < 32) {
          #pragma unroll
          for (int k = 0; k < CHUNK; ++k) {
            merge_load_vec<VEC>(part_col + int64_t(s4 + CHUNK + k) * 256, pbB[k]);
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
          merge_load_vec<VEC>(part_col + int64_t(s0 + k) * 256, pb);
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
  const int64_t out_off = int64_t(row) * 256 + d_base;
  merge_store_bf16_vec<VEC, HAS_GATE>(
      output + out_off, HAS_GATE ? (gate + out_off) : nullptr, acc, inv);
  if (blockIdx.y == 0 && tid == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int GRID_Y, bool HAS_GATE>
__global__ __launch_bounds__(32) void phase_merge_fast_reg_direct(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  constexpr int D_CTA = 256 / GRID_Y;
  const int lane = threadIdx.x;
  const bool active_col = (D_CTA >= 32) ? true : (lane < D_CTA);
  const int d_base = blockIdx.y * D_CTA + (active_col ? lane : 0);
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_col = partial + int64_t(row) * splits * 256 + d_base;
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
        for (int k = 0; k < 32; ++k) pb[k] = __ldg(part_col + int64_t(s0 + k) * 256);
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
          const float pv = active_col ? __ldg(part_col + int64_t(s0 + k) * 256) : 0.0f;
          const float ok = __shfl_sync(0xffffffff, os_w, k);
          const float nk = __shfl_sync(0xffffffff, ns_w, k);
          if (active_col) acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
          den = __fmaf_rn(den, ok, nk);
        }
      }
    }
  }
  const float inv = (den > 0.f) ? (1.f / den) : 0.f;
  if (active_col) {
    const int64_t out_off = int64_t(row) * 256 + d_base;
    uint16_t x = merge_bf16_bits(__fmul_rn(acc, inv));
    output[out_off] = HAS_GATE ? mul_bf16_bits(x, gate_sigmoid_bf16_bits(__ldg(gate + out_off))) : x;
  }
  if (blockIdx.y == 0 && lane == 0) {
    lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
  }
}

template <int D_CTA, bool HAS_GATE>
__global__ __launch_bounds__(128) void phase_merge_fast_cpasync3_w4_s32(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ output,
    float* __restrict__ lse,
    int splits, int rows, int fold_k0) {
  static_assert(D_CTA == 16 || D_CTA == 32);
  const int row = blockIdx.x;
  if (row >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n");
#endif
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d_col0 = blockIdx.y * D_CTA;
  const int d_base = d_col0 + lane;
  constexpr int LOG2_VEC4 = (D_CTA == 16) ? 2 : 3;
  const int s_local = tid >> LOG2_VEC4;
  const int col4 = (tid & ((D_CTA >> 2) - 1)) << 2;
  const float* __restrict__ plse_row = plse + int64_t(row) * splits;
  const float* __restrict__ part_row = partial + int64_t(row) * splits * 256 + d_col0;

  __shared__ float s_ok[256];
  __shared__ float s_nk[256];
  __shared__ float s_wmax[4];
  __shared__ unsigned s_vmask[8];
  __shared__ float sP[3][32][D_CTA + 4];
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr float LN2 = 0.6931471805599453f;

  float prev_max_cur = (fold_k0 >= 2) ? __ldg(plse_row) : -INFINITY;
  float den = 0.f;
  float acc = 0.f;
  if (fold_k0 >= 2 && prev_max_cur != -INFINITY) {
    den = __ldg(plse_row + 1);
    if (warp == 0 && lane < D_CTA) acc = __ldg(part_row + lane);
  }

  auto issue_w = [&](int c_base, int w, int buf) {
    const int sp0 = c_base + w * 32 + s_local;
    const uint32_t sd0 = uint32_t(__cvta_generic_to_shared(&sP[buf][s_local][col4]));
    const bool v0 = (sp0 >= fold_k0 && sp0 < splits);
    merge_cp_async_16(sd0, v0 ? static_cast<const void*>(part_row + int64_t(sp0) * 256 + col4) : static_cast<const void*>(part_row), v0 ? 16 : 0, true);
    if constexpr (D_CTA == 32) {
      const int sp1 = sp0 + 16;
      const uint32_t sd1 = uint32_t(__cvta_generic_to_shared(&sP[buf][s_local + 16][col4]));
      const bool v1 = (sp1 >= fold_k0 && sp1 < splits);
      merge_cp_async_16(sd1, v1 ? static_cast<const void*>(part_row + int64_t(sp1) * 256 + col4) : static_cast<const void*>(part_row), v1 ? 16 : 0, true);
    }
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
      __syncthreads();
    }

    for (int w = 0; w < n_w; ++w) {
      if (w + 2 < n_w) {
        issue_w(c_base, w + 2, (w + 2) % 3);
      }
      if (warp == 0) {
        const int cur = w % 3;
        const unsigned vm = s_vmask[w];
        const int bk = w * 32;
        const bool active = (lane < D_CTA);
        if (vm == 0xffffffffu) {
          #pragma unroll
          for (int k = 0; k < 32; ++k) {
            const float ok = s_ok[bk + k];
            const float nk = s_nk[bk + k];
            const float pv = active ? sP[cur][k][lane] : 0.f;
            if (active) acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (c_base == 0 && w == 0 && fold_k0 == 16 && vm == 0xffff0000u) {
          #pragma unroll
          for (int k = 16; k < 32; ++k) {
            const float ok = s_ok[k];
            const float nk = s_nk[k];
            const float pv = active ? sP[cur][k][lane] : 0.f;
            if (active) acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (c_base == 0 && w == 0 && fold_k0 == 8 && vm == 0xffffff00u) {
          #pragma unroll
          for (int k = 8; k < 32; ++k) {
            const float ok = s_ok[k];
            const float nk = s_nk[k];
            const float pv = active ? sP[cur][k][lane] : 0.f;
            if (active) acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
            den = __fmaf_rn(den, ok, nk);
          }
        } else if (vm) {
          for (int k = 0; k < 32; ++k) {
            if ((vm >> k) & 1u) {
              const float ok = s_ok[bk + k];
              const float nk = s_nk[bk + k];
              const float pv = active ? sP[cur][k][lane] : 0.f;
              if (active) acc = __fmaf_rn(acc, ok, __fmul_rn(pv, nk));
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
    if (lane < D_CTA) {
      const float inv = (den > 0.f) ? (1.f / den) : 0.f;
      const int64_t out_off = int64_t(row) * 256 + d_base;
      uint16_t x = merge_bf16_bits(__fmul_rn(acc, inv));
      output[out_off] = HAS_GATE ? mul_bf16_bits(x, gate_sigmoid_bf16_bits(__ldg(gate + out_off))) : x;
    }
    if (blockIdx.y == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

template <bool HAS_GATE>
__global__ __launch_bounds__(256) void phase_merge_fast_cpasync3_d64_w8_s32(
    const float* __restrict__ partial,
    const float* __restrict__ plse,
    const uint16_t* __restrict__ gate,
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
  const float* __restrict__ part_row = partial + int64_t(row) * splits * 256 + d_col0;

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
    merge_cp_async_16(sd0, v0 ? static_cast<const void*>(part_row + int64_t(sp0) * 256 + col4) : static_cast<const void*>(part_row), v0 ? 16 : 0, true);
    merge_cp_async_16(sd1, v1 ? static_cast<const void*>(part_row + int64_t(sp1) * 256 + col4) : static_cast<const void*>(part_row), v1 ? 16 : 0, true);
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
    const int64_t out_off = int64_t(row) * 256 + d_col0 + warp * 32 + lane;
    uint16_t x = merge_bf16_bits(__fmul_rn(acc, inv));
    output[out_off] = HAS_GATE ? mul_bf16_bits(x, gate_sigmoid_bf16_bits(__ldg(gate + out_off))) : x;
    if (blockIdx.y == 0 && warp == 0 && lane == 0) {
      lse[row] = (den > 0.f) ? __fadd_rn(prev_max_cur, __fmul_rn(log2f(den), LN2)) : -INFINITY;
    }
  }
}

template <typename KernelFn>
static inline int launch_merge_pdl_helper(
    KernelFn kern, dim3 grid, dim3 block, cudaStream_t cs, int pdl,
    const float* p0, const float* l0, const uint16_t* dgate, uint16_t* dout,
    float* lse, int splits, int rows, int fold_k0) {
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
        (void*)&p0, (void*)&l0, (void*)&dgate, (void*)&dout, (void*)&lse,
        (void*)&splits, (void*)&rows, (void*)&fold_k0
    };
    return int(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(kern), args));
  }
  kern<<<grid, block, 0, cs>>>(p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  return int(cudaGetLastError());
}

template <bool HAS_GATE>
static inline int dispatch_phase_merge_fast(
    int mode, int use_m6, int pdl,
    const float* p0, const float* l0, const uint16_t* dgate, uint16_t* dout, float* lse,
    int splits, int rows, int fold_k0, cudaStream_t cs) {
  (void)use_m6;
  if (mode == 10 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<2, 4, HAS_GATE>, dim3(rows, 2), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 17 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<1, 4, HAS_GATE>, dim3(rows, 1), dim3(64), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 19 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<4, 2, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 23 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4<8, 1, HAS_GATE>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 42 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4_par<8, HAS_GATE>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 43 && splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le4_par<4, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 11 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<4, 2, 4, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 12 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<2, 4, 8, HAS_GATE>, dim3(rows, 2), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 33 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<8, 1, 8, HAS_GATE>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 34 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<1, 4, 8, HAS_GATE>, dim3(rows, 1), dim3(64), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 35 && splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_le16<4, 2, 8, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 13) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<2, 4, 8, HAS_GATE>, dim3(rows, 2), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 14) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<2, 4, 4, HAS_GATE>, dim3(rows, 2), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 15) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<4, 2, 8, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_reg_direct<8, HAS_GATE>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 29) {
    return launch_merge_pdl_helper(
        phase_merge_fast_reg_direct<16, HAS_GATE>, dim3(rows, 16), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 20) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<8, 1, 8, HAS_GATE>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 21) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<8, 1, 16, HAS_GATE>, dim3(rows, 8), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 30) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<2, 4, 16, HAS_GATE>, dim3(rows, 2), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 31) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<4, 2, 16, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 36) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<1, 4, 8, HAS_GATE>, dim3(rows, 1), dim3(64), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 41) {
    return launch_merge_pdl_helper(
        phase_merge_fast_swpipe<4, 2, 4, HAS_GATE>, dim3(rows, 4), dim3(32), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 37) {
    return launch_merge_pdl_helper(
        phase_merge_fast_cpasync3_w4_s32<32, HAS_GATE>, dim3(rows, 8), dim3(128), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 44) {
    return launch_merge_pdl_helper(
        phase_merge_fast_cpasync3_w4_s32<16, HAS_GATE>, dim3(rows, 16), dim3(128), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (mode == 38) {
    return launch_merge_pdl_helper(
        phase_merge_fast_cpasync3_d64_w8_s32<HAS_GATE>, dim3(rows, 4), dim3(256), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (splits <= 4) {
    return launch_merge_pdl_helper(
        phase_merge_fast_1cta<4, HAS_GATE>, dim3(rows, 1), dim3(64), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  if (splits <= 16) {
    return launch_merge_pdl_helper(
        phase_merge_fast_1cta<16, HAS_GATE>, dim3(rows, 1), dim3(64), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
  }
  return launch_merge_pdl_helper(
      phase_merge_fast_swpipe<1, 4, 8, HAS_GATE>, dim3(rows, 1), dim3(64), cs, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0);
}

extern "C" int launch_phase_merge_fast(
    int mode, int use_m6, int pdl,
    const float* p0, const float* l0, const void* gate, void* out, float* lse,
    int splits, int rows, int fold_k0, void* stream) {
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  const uint16_t* dgate = static_cast<const uint16_t*>(gate);
  uint16_t* dout = static_cast<uint16_t*>(out);
  if (dgate != nullptr) {
    return dispatch_phase_merge_fast<true>(mode, use_m6, pdl, p0, l0, dgate, dout, lse, splits, rows, fold_k0, cs);
  }
  return dispatch_phase_merge_fast<false>(mode, use_m6, pdl, p0, l0, nullptr, dout, lse, splits, rows, fold_k0, cs);
}

// PDL-overlapped BF16 output gate epilogue for single-CTA SM100 decode variants
// (variant=0 / variant=4). Gate loads and 12-inst PTX sigmoid execute before
// griddepcontrol.wait so they overlap completely with DecodeSm100's tail.
__global__ __launch_bounds__(256) void phase_output_gate_pdl(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    int64_t n_elems) {
  const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
  const int64_t vec_count = n_elems >> 3;
  if (idx < vec_count) {
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate) + idx);
    uint16_t g_arr[8];
    *reinterpret_cast<uint4*>(g_arr) = gv;
    uint16_t sig[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sig[j] = gate_sigmoid_bf16_bits(g_arr[j]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n");
#endif
    const uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    uint16_t x_arr[8];
    *reinterpret_cast<uint4*>(x_arr) = xv;
    uint16_t o_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_arr[j] = mul_bf16_bits(x_arr[j], sig[j]);
    reinterpret_cast<uint4*>(out)[idx] = *reinterpret_cast<const uint4*>(o_arr);
  } else if (idx == vec_count && (n_elems & 7)) {
    const int64_t base = vec_count << 3;
    const int rem = int(n_elems - base);
    uint16_t sig[8];
    for (int j = 0; j < rem; ++j) sig[j] = gate_sigmoid_bf16_bits(__ldg(gate + base + j));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n");
#endif
    for (int j = 0; j < rem; ++j) out[base + j] = mul_bf16_bits(x[base + j], sig[j]);
  }
}

extern "C" int launch_phase_output_gate_pdl(
    const void* x, const void* gate, void* out, int64_t n_elems, int pdl, void* stream) {
  if (n_elems <= 0) return 0;
  const uint16_t* dx = static_cast<const uint16_t*>(x);
  const uint16_t* dg = static_cast<const uint16_t*>(gate);
  uint16_t* dout = static_cast<uint16_t*>(out);
  const int64_t n_vecs = (n_elems + 7) >> 3;
  const unsigned int blocks = static_cast<unsigned int>((n_vecs + 255) >> 8);
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(blocks, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = cs;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    void* args[] = {(void*)&dx, (void*)&dg, (void*)&dout, (void*)&n_elems};
    return int(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(phase_output_gate_pdl), args));
  }
  phase_output_gate_pdl<<<blocks, 256, 0, cs>>>(dx, dg, dout, n_elems);
  return int(cudaGetLastError());
}
