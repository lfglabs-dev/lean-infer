// Native Blackwell sm_121a (GB10) GPU-resident engine for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
// Contract: SPEC_CARDS/MISTRAL5_NANO.md. Compiled SDK-free by cuda/embed.py via Clang + PTX 9.0 sm_121a target.
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(t, b) __attribute__((launch_bounds(t, b)))

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long size_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned uint4 __attribute__((ext_vector_type(4)));
typedef float float4 __attribute__((ext_vector_type(4)));
struct __align__(8) float2 { float x, y; };

struct Idx3 { int x, y, z; };
#define SREG(r) (Idx3{ __nvvm_read_ptx_sreg_##r##_x(), __nvvm_read_ptx_sreg_##r##_y(), __nvvm_read_ptx_sreg_##r##_z() })
#define blockIdx  SREG(ctaid)
#define threadIdx SREG(tid)
#define blockDim  SREG(ntid)
#define gridDim   SREG(nctaid)
#define __syncthreads() __nvvm_barrier_sync(0)
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")

DEV float fabsf(float x) { return __builtin_fabsf(x); }
DEV float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
DEV float fminf(float a, float b) { return __builtin_fminf(a, b); }
DEV float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
DEV float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }

DEV float rsqrtf_exact(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r * fmaf(-0.5f * x, r * r, 1.5f);
}

DEV float expf_exact(float x) {
    x = x < -104.f ? -104.f : (x > 88.7f ? 88.7f : x);
    float j = __builtin_rintf(x * 1.44269504f);
    j = fminf(fmaxf(j, -150.f), 127.f);
    float r = fmaf(j, -0.693147182f, x);
    r = fmaf(j, 1.90465421e-9f, r);
    float p = fmaf(fmaf(fmaf(fmaf(fmaf(1.38888889e-3f, r, 8.33333333e-3f), r, 4.16666667e-2f), r, 1.66666667e-1f), r, 0.5f), r, 1.0f);
    p = fmaf(p, r, 1.0f);
    int k = (int)j, a = k >> 1, b = k - a;
    return p * __builtin_bit_cast(float, (uint32_t)(a + 127) << 23) * __builtin_bit_cast(float, (uint32_t)(b + 127) << 23);
}

DEV float log1pf_pos(float x) {
    float u = 1.f + x;
    if (u == 1.f) return x;
    if (u > 1e30f) return __nvvm_lg2_approx_f(u) * 0.693147181f;
    int e = (__builtin_bit_cast(int, u) - 0x3f3504f3) >> 23;
    float m = __builtin_bit_cast(float, __builtin_bit_cast(int, u) - (e << 23));
    float s = (m - 1.f) / (m + 1.f), z = s * s;
    float l = fmaf(fmaf(fmaf(fmaf(0.222222222f, z, 0.285714286f), z, 0.4f), z, 0.666666667f), z, 2.f) * s + (float)e * 0.693147181f;
    return l * (x / (u - 1.f));
}

DEV float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf_exact(x);
    return log1pf_pos(expf_exact(x));
}

DEV float sigm(float x) { return 1.0f / (1.0f + expf_exact(-x)); }
DEV float siluf(float x) { return x * sigm(x); }
DEV float tanhf_exact(float x) {
    float ax = fabsf(x);
    if (ax > 10.0f) return x >= 0.0f ? 1.0f : -1.0f;
    float e2 = expf_exact(-2.0f * ax);
    float t = (1.0f - e2) / (1.0f + e2);
    return x >= 0.0f ? t : -t;
}
DEV float gelu_tanh(float x) {
    float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf_exact(c));
}

DEV uint16_t f32_to_bf16(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
DEV float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, ((uint32_t)b) << 16);
}
DEV float bf16_round(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}
DEV uint16_t f32_to_f16(float x) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
DEV float f16_to_f32(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

DEV uint8_t f32_to_e4m3(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    uint16_t p;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p) : "f"(0.0f), "f"(x));
    return (uint8_t)(p & 0xffu);
}

DEV void e4m3x2_to_f32x2(uint16_t b2, float &f0, float &f1) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
    f0 = f16_to_f32((uint16_t)(h2 & 0xffffu));
    f1 = f16_to_f32((uint16_t)(h2 >> 16));
}

DEV float e4m3_to_f32(uint8_t b) {
    uint32_t h2;
    uint16_t b2 = (uint16_t)b;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
    return f16_to_f32((uint16_t)(h2 & 0xffffu));
}

DEV float ue8m0_to_f32(uint8_t ue) {
    return ue == 0 ? 0.0f : __builtin_bit_cast(float, ((uint32_t)ue) << 23);
}

DEV uint8_t ue8m0_from_amax(float amax, float floor_val, float &inv_scale) {
    float a = fmaxf(amax, floor_val);
    uint32_t bits = __builtin_bit_cast(uint32_t, a * (1.0f / 448.0f));
    int exp_i = (int)((bits >> 23) & 0xffu);
    int mant = (int)(bits & 0x7fffffu);
    int rup = (mant != 0) && ((exp_i != 0) || (mant > 0x400000));
    int ue = exp_i + rup;
    if (ue > 254) ue = 254;
    inv_scale = (ue == 0) ? 0.0f : __builtin_bit_cast(float, (uint32_t)(254 - ue) << 23);
    return (uint8_t)ue;
}

// Unpack 4 packed E2M1 nibbles (in uint16_t: n0 | n1<<4 | n2<<8 | n3<<12) into sm_121a mxf8f6f4 container (c << 2 in each byte).
DEV uint32_t pack4_e2m1_mxf8f6f4(uint16_t u16) {
    uint32_t lo = ((uint32_t)u16 & 0x0f0fu) << 2;
    uint32_t hi = ((uint32_t)u16 & 0xf0f0u) >> 2;
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

// Exact E2M1 single nibble (0..15) -> float (0.5 * signed int8 LUT via prmt.b32)
DEV float e2m1_nib_to_f32(uint32_t nib) {
    uint32_t mag = nib & 7u;
    uint32_t pos;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0c080604u), "r"(mag));
    float v = (float)(pos & 0xffu) * 0.5f;
    return (nib & 8u) ? -v : v;
}

// Hardware sm_121a 2x E2M1 packed byte -> 2x float32 (low nibble -> f0, high nibble -> f1)
DEV void e2m1x2_to_f32x2(uint8_t byte, float &f0, float &f1) {
    uint16_t b16 = (uint16_t)byte;
    uint32_t h2;
    asm("{ .reg .b8 x8; cvt.u8.u16 x8, %1; cvt.rn.f16x2.e2m1x2 %0, x8; }" : "=r"(h2) : "h"(b16));
    f0 = f16_to_f32((uint16_t)(h2 & 0xffffu));
    f1 = f16_to_f32((uint16_t)(h2 >> 16));
}

DEV float shfl_xor_f32(float v, int mask) {
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "r"(mask));
    return r;
}

DEV int shfl_xor_i32(int v, int mask) {
    int r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(v), "r"(mask));
    return r;
}

DEV float warp_sum(float v) {
    v += shfl_xor_f32(v, 16);
    v += shfl_xor_f32(v, 8);
    v += shfl_xor_f32(v, 4);
    v += shfl_xor_f32(v, 2);
    v += shfl_xor_f32(v, 1);
    return v;
}

DEV void warp_sum4(float &v0, float &v1, float &v2, float &v3) {
    UNROLL for (int msk = 16; msk >= 1; msk >>= 1) {
        v0 += shfl_xor_f32(v0, msk);
        v1 += shfl_xor_f32(v1, msk);
        v2 += shfl_xor_f32(v2, msk);
        v3 += shfl_xor_f32(v3, msk);
    }
}

DEV float warp_max(float v) {
    v = fmaxf(v, shfl_xor_f32(v, 16));
    v = fmaxf(v, shfl_xor_f32(v, 8));
    v = fmaxf(v, shfl_xor_f32(v, 4));
    v = fmaxf(v, shfl_xor_f32(v, 2));
    v = fmaxf(v, shfl_xor_f32(v, 1));
    return v;
}

// Sums that several blocks add to are kept as integers in steps of 2^-32: a sum of floats would depend on which block comes first,
// and with it the text. Up to 128 values may go into one sum (at most 80 do: 10 experts per token, 8 blocks each). A value that is not
// finite or not below 2^15 counts as 2^55. The others add less than 2^54 in size, so a sum with such a value lies between 2^54 and 2^63,
// which from_fixed reads as NaN, and a sum without one lies below 2^54.
DEV void add_fixed(int64_t *p, float v) {
    int64_t q;
    asm("cvt.rni.s64.f32 %0, %1;" : "=l"(q) : "f"(v * 4294967296.0f));
    if (!(fabsf(v) < 32768.0f)) q = 1ll << 55;
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %0; red.global.add.u64 [g], %1; }" : : "l"(p), "l"(q) : "memory");
}

DEV float from_fixed(int64_t q) {
    float v;
    asm("cvt.rn.f32.s64 %0, %1;" : "=f"(v) : "l"(q));
    return q > (1ll << 54) ? __builtin_nanf("") : v * 2.3283064365386963e-10f;
}

// Shared-memory address (32 bits) of a generic pointer
DEV uint32_t shared_addr(const void *p) { uint32_t a; asm("{ .reg .b64 q; cvta.to.shared.u64 q, %1; cvt.u32.u64 %0, q; }" : "=r"(a) : "l"(p)); return a; }
DEV void cp16(void *dst, const void *src) {
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %1; cp.async.cg.shared.global [%0], [g], 16; }" : : "r"(shared_addr(dst)), "l"(src) : "memory");
}
DEV void cp16z(void *dst, const void *src, int bytes) { // zeros if bytes is 0
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %1; cp.async.cg.shared.global [%0], [g], 16, %2; }" : : "r"(shared_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
DEV void cp4z(void *dst, const void *src, int bytes) {
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %1; cp.async.ca.shared.global [%0], [g], 4, %2; }" : : "r"(shared_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
#define cp_commit() asm volatile("cp.async.commit_group;" : : : "memory")
#define cp_wait(n) asm volatile("cp.async.wait_group " #n ";" : : : "memory")
// With two tiles loaded ahead: wait for all but the newest one. The last tile has no newer one, only an empty group, which counts as
// complete (PTX ISA, cp.async.wait_group): the tile itself could then be the one group still allowed to be pending.
#define cp_wait_ahead(last) do { if (last) cp_wait(0); else cp_wait(1); } while (0)

// Loads that stay where they are written: the compiler would move plain ones back to where the value is used
DEV float load1(const float *p) { float v; asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %1; ld.global.f32 %0, [g]; }" : "=f"(v) : "l"(p)); return v; }
DEV float4 load4(const float *p) {
    float4 v;
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %4; ld.global.v4.f32 {%0, %1, %2, %3}, [g]; }" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// Bit i: whether `x` holds in lane i of this warp.
DEV uint32_t ballot(int x) {
    uint32_t bits;
    asm volatile("{ .reg .pred p; setp.ne.s32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(bits) : "r"(x));
    return bits;
}

DEV int atomic_add_i32(int *p, int v) {
    return __nvvm_atom_add_gen_i(p, v);
}

struct __align__(16) M5SlotPos {
    int32_t slot;
    int32_t pos;
    int32_t seq_len;
    int32_t pad;
};

DEV float cta_sum_256(float v, float *smem) {
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) smem[w] = v;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (w == 0) {
        tot += shfl_xor_f32(tot, 4);
        tot += shfl_xor_f32(tot, 2);
        tot += shfl_xor_f32(tot, 1);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// Quantize a 3072-float row held as 12 strided registers per thread? No, for contiguous block-32 MXFP8:
// With 256 threads and dim D (divisible by 32): each warp (32 lanes) quantizes one 32-element block at a time!
DEV void quant_smem_to_mxfp8(const float *smem_row, uint8_t *out_q, uint8_t *out_s, int D) {
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    int nblk = D >> 5;
    for (int b = w; b < nblk; b += 8) {
        float val = smem_row[b * 32 + lane];
        float amax = warp_max(fabsf(val));
        float inv_s;
        uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
        out_q[b * 32 + lane] = f32_to_e4m3(val * inv_s);
        if (lane == 0) out_s[b] = ue;
    }
}

extern "C" {

// 1. Token / visual embedding -> replicate across 3 Wide-Residual streams [M, 3, 3072]
__global__ void k_m5_embed_streams(const uint16_t *tok_emb_bf16, const int32_t *d_tokens,
                                   const float *vis_emb, const int32_t *vis_map,
                                   float *streams, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int v_idx = vis_map ? vis_map[m] : -1;
    int32_t tok = d_tokens[m];
    if (tok < 0 || tok >= 262144) tok = 0;
    const uint16_t *erow = tok_emb_bf16 + (size_t)tok * 3072;
    const float *vrow = (v_idx >= 0 && vis_emb) ? (vis_emb + (size_t)v_idx * 3072) : nullptr;
    float *s0 = streams + (size_t)(m * 3 + 0) * 3072;
    float *s1 = streams + (size_t)(m * 3 + 1) * 3072;
    float *s2 = streams + (size_t)(m * 3 + 2) * 3072;
    for (int d = tid; d < 3072; d += 256) {
        float v = vrow ? bf16_round(vrow[d]) : bf16_to_f32(erow[d]);
        s0[d] = v;
        s1[d] = v;
        s2[d] = v;
    }
}

// 2. Fused Wide-Residual Write (+ optional reversible rank-1 orthogonal projection) + Dual Read + RMSNorm + MXFP8 Quant
__global__ void k_m5_wide_write_read(float *streams,
                                     const float *update, const float *extra_update,
                                     const float *write_logit, const float *ret_logit,
                                     const float *u_dir, const float *d_alpha,
                                     const float *read_logit1, const float *norm_w1,
                                     float *out_f1, uint8_t *out_q1, uint8_t *out_s1,
                                     const float *read_logit2, const float *norm_w2,
                                     float *out_f2, uint8_t *out_q2, uint8_t *out_s2,
                                     int do_write, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[16];
    __shared__ float smem_y[3072];

    float *s0 = streams + (size_t)(m * 3 + 0) * 3072;
    float *s1 = streams + (size_t)(m * 3 + 1) * 3072;
    float *s2 = streams + (size_t)(m * 3 + 2) * 3072;

    if (do_write) {
        const float *u0 = update + (size_t)m * 3072;
        const float *ue = extra_update ? (extra_update + (size_t)m * 3072) : nullptr;
        float up[12];
        UNROLL for (int i = 0; i < 12; ++i) {
            int d = tid + i * 256;
            up[i] = u0[d] + (ue ? ue[d] : 0.0f);
        }
        if (u_dir && d_alpha) {
            float alpha = d_alpha[m];
            if (alpha != 0.0f) {
                float dp = 0.0f;
                UNROLL for (int i = 0; i < 12; ++i) dp = fmaf(up[i], u_dir[tid + i * 256], dp);
                float scale = cta_sum_256(dp, smem_red) * alpha;
                UNROLL for (int i = 0; i < 12; ++i) up[i] = fmaf(-scale, u_dir[tid + i * 256], up[i]);
            }
        }
        float w0 = 2.0f * sigm(write_logit[0]);
        float w1 = 2.0f * sigm(write_logit[1]);
        float w2 = 2.0f * sigm(write_logit[2]);
        float r0 = 1.0f - 0.1f * sigm(-ret_logit[0]);
        float r1 = 1.0f - 0.1f * sigm(-ret_logit[1]);
        float r2 = 1.0f - 0.1f * sigm(-ret_logit[2]);
        UNROLL for (int i = 0; i < 12; ++i) {
            int d = tid + i * 256;
            s0[d] = bf16_round(fmaf(up[i], w0, s0[d] * r0));
            s1[d] = bf16_round(fmaf(up[i], w1, s1[d] * r1));
            s2[d] = bf16_round(fmaf(up[i], w2, s2[d] * r2));
        }
    }

    if (read_logit1 && norm_w1) {
        float f0 = bf16_round(sigm(read_logit1[0]));
        float f1 = bf16_round(sigm(read_logit1[1]));
        float f2 = bf16_round(sigm(read_logit1[2]));
        float mix[12];
        float sq = 0.0f;
        UNROLL for (int i = 0; i < 12; ++i) {
            int d = tid + i * 256;
            float v = fmaf(f2, s2[d], fmaf(f1, s1[d], f0 * s0[d]));
            mix[i] = v;
            sq = fmaf(v, v, sq);
        }
        float rms = rsqrtf_exact(cta_sum_256(sq, smem_red) * (1.0f / 3072.0f) + 1e-5f);
        UNROLL for (int i = 0; i < 12; ++i) {
            int d = tid + i * 256;
            float y = bf16_round(mix[i] * rms * bf16_round(norm_w1[d]));
            smem_y[d] = y;
            if (out_f1) out_f1[(size_t)m * 3072 + d] = y;
        }
        __syncthreads();
        if (out_q1 && out_s1) {
            quant_smem_to_mxfp8(smem_y, out_q1 + (size_t)m * 3072, out_s1 + (size_t)m * 96, 3072);
        }
        __syncthreads();
    }

    if (read_logit2 && norm_w2) {
        float f0 = bf16_round(sigm(read_logit2[0]));
        float f1 = bf16_round(sigm(read_logit2[1]));
        float f2 = bf16_round(sigm(read_logit2[2]));
        float mix[12];
        float sq = 0.0f;
        UNROLL for (int i = 0; i < 12; ++i) {
            int d = tid + i * 256;
            float v = fmaf(f2, s2[d], fmaf(f1, s1[d], f0 * s0[d]));
            mix[i] = v;
            sq = fmaf(v, v, sq);
        }
        float rms = rsqrtf_exact(cta_sum_256(sq, smem_red) * (1.0f / 3072.0f) + 1e-5f);
        UNROLL for (int i = 0; i < 12; ++i) {
            int d = tid + i * 256;
            float y = bf16_round(mix[i] * rms * bf16_round(norm_w2[d]));
            smem_y[d] = y;
            if (out_f2) out_f2[(size_t)m * 3072 + d] = y;
        }
        __syncthreads();
        if (out_q2 && out_s2) {
            quant_smem_to_mxfp8(smem_y, out_q2 + (size_t)m * 3072, out_s2 + (size_t)m * 96, 3072);
        }
    }
}

// 3. Single-stream RMSNorm (+ optional residual add onto x_inout) + optional MXFP8 quantize (D <= 3072, D % 32 == 0)
__global__ void k_m5_rmsnorm_q(float *x_inout, const float *res_add, const float *res_add2,
                               const float *norm_w, float *out_f,
                               uint8_t *out_q, uint8_t *out_s,
                               int D, float eps, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[16];
    __shared__ float smem_y[3072];

    float *xrow = x_inout + (size_t)m * D;
    const float *r1 = res_add ? (res_add + (size_t)m * D) : nullptr;
    const float *r2 = res_add2 ? (res_add2 + (size_t)m * D) : nullptr;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = xrow[d];
        if (r1 || r2) {
            v = bf16_round(v + (r1 ? r1[d] : 0.0f) + (r2 ? r2[d] : 0.0f));
            xrow[d] = v;
        }
        sq = fmaf(v, v, sq);
    }
    float rms = rsqrtf_exact(cta_sum_256(sq, smem_red) / (float)D + eps);
    for (int d = tid; d < D; d += 256) {
        float y = bf16_round(xrow[d] * rms * bf16_round(norm_w[d]));
        smem_y[d] = y;
        if (out_f) out_f[(size_t)m * D + d] = y;
    }
    __syncthreads();
    if (out_q && out_s) {
        quant_smem_to_mxfp8(smem_y, out_q + (size_t)m * D, out_s + (size_t)m * (D >> 5), D);
    }
}

// 3b. RMSNorm of the experts' sum [M, 768], which the W2 kernels leave as integers (see add_fixed)
__global__ void k_m5_moe_norm(const int64_t *sum, const float *norm_w, float *out_f, float eps, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[16];
    float x[3], sq = 0.0f;
    UNROLL for (int k = 0; k < 3; ++k) {
        x[k] = from_fixed(sum[(size_t)m * 768 + k * 256 + tid]);
        sq = fmaf(x[k], x[k], sq);
    }
    float rms = rsqrtf_exact(cta_sum_256(sq, smem_red) / 768.0f + eps);
    UNROLL for (int k = 0; k < 3; ++k)
        out_f[(size_t)m * 768 + k * 256 + tid] = bf16_round(x[k] * rms * bf16_round(norm_w[k * 256 + tid]));
}

// 4. Mean-subtracted LayerNorm (with weight & bias) + optional MXFP8 quantize (for DSA indexer.q_input_norm)
__global__ void k_m5_layernorm_q(const float *x_in, const float *ln_w, const float *ln_b,
                                 float *out_f, uint8_t *out_q, uint8_t *out_s,
                                 int D, float eps, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[16];
    __shared__ float smem_y[3072];

    const float *xrow = x_in + (size_t)m * D;
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += xrow[d];
    float mean = cta_sum_256(sum, smem_red) / (float)D;
    float vsq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float c = xrow[d] - mean;
        vsq = fmaf(c, c, vsq);
    }
    float inv_std = rsqrtf_exact(cta_sum_256(vsq, smem_red) / (float)D + eps);
    for (int d = tid; d < D; d += 256) {
        float y = bf16_round(fmaf((xrow[d] - mean) * inv_std, bf16_round(ln_w[d]), bf16_round(ln_b[d])));
        smem_y[d] = y;
        if (out_f) out_f[(size_t)m * D + d] = y;
    }
    __syncthreads();
    if (out_q && out_s) {
        quant_smem_to_mxfp8(smem_y, out_q + (size_t)m * D, out_s + (size_t)m * (D >> 5), D);
    }
}

// 5. Fused MTP input concat + dual Megatron RMSNorm ([RMSNorm_e(emb(tok)) || RMSNorm_h(target_h)]) -> MXFP8 [M, 6144]
__global__ void k_m5_mtp_concat_norm_q(const uint16_t *tok_emb_bf16, const int32_t *d_tokens,
                                       const float *target_h,
                                       const float *norm_e_w, const float *norm_h_w,
                                       uint8_t *out_q, uint8_t *out_s, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[16];
    __shared__ float smem_y[6144];

    int32_t tok = d_tokens[m];
    if (tok < 0 || tok >= 262144) tok = 0;
    const uint16_t *erow = tok_emb_bf16 + (size_t)tok * 3072;
    const float *hrow = target_h + (size_t)m * 3072;

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int d = tid; d < 3072; d += 256) {
        float ve = bf16_to_f32(erow[d]);
        float vh = hrow[d];
        sq_e = fmaf(ve, ve, sq_e);
        sq_h = fmaf(vh, vh, sq_h);
    }
    float rms_e = rsqrtf_exact(cta_sum_256(sq_e, smem_red) * (1.0f / 3072.0f) + 1e-5f);
    float rms_h = rsqrtf_exact(cta_sum_256(sq_h, smem_red) * (1.0f / 3072.0f) + 1e-5f);

    for (int d = tid; d < 3072; d += 256) {
        smem_y[d] = bf16_round(bf16_to_f32(erow[d]) * rms_e * bf16_round(norm_e_w[d]));
        smem_y[3072 + d] = bf16_round(hrow[d] * rms_h * bf16_round(norm_h_w[d]));
    }
    __syncthreads();
    quant_smem_to_mxfp8(smem_y, out_q + (size_t)m * 6144, out_s + (size_t)m * 192, 6144);
}

// 6. Clamped ReLU^2 + MXFP8 quantize (for Dense FFN & Shared Expert w1 -> w2):
//    c = bf16(16 * tanh(x / 16)); y = c > 0 ? bf16(c * c) : 0.
__global__ void k_m5_clamped_relu2_q(const float *x_in, uint8_t *out_q, uint8_t *out_s, int D, int M) {
    int m = blockIdx.x;
    int blk_base = blockIdx.y * 8; // 8 blocks of 32 = 256 elements per CTA
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    int b = blk_base + w;
    int nblk = D >> 5;
    if (m >= M || b >= nblk) return;
    int col = b * 32 + lane;
    float x = x_in[(size_t)m * D + col];
    float c = bf16_round(16.0f * tanhf_exact(x * 0.0625f));
    float y = (c > 0.0f) ? bf16_round(c * c) : 0.0f;
    float amax = warp_max(fabsf(y));
    float inv_s;
    uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
    out_q[(size_t)m * D + col] = f32_to_e4m3(y * inv_s);
    if (lane == 0) out_s[(size_t)m * nblk + b] = ue;
}

// 7. Warp-Coalesced MXFP8 x MXFP8 Decode/Verify GEMV (M = 1..4):
//    256 threads = 32 groups of 8 lanes -> 32 output rows per CTA, 128-byte coalesced weight loads!
__global__ __launch_bounds__(256, 3) void k_m5_gemv_mxfp8(
    const uint8_t *w_e4m3, const uint8_t *w_ue8m0,
    const uint8_t *x_e4m3, const uint8_t *x_ue8m0,
    float *y_out, int N, int K, int M) {
    __shared__ float smem_x[4][1024];

    int tid = threadIdx.x;
    int grp = tid >> 3;   // 0..31
    int sub = tid & 7;    // 0..7 (each loads uint4 = 16 bytes -> 128 bytes across 8 lanes!)
    int row = blockIdx.x * 32 + grp;
    int k_blks = K >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        int tile_k = (K - k0 < 1024) ? (K - k0) : 1024;
        for (int m = 0; m < M; ++m) {
            const uint8_t *xm = x_e4m3 + (size_t)m * K + k0;
            const uint8_t *xs = x_ue8m0 + (size_t)m * k_blks + (k0 >> 5);
            for (int c = tid; c < tile_k; c += 256) {
                smem_x[m][c] = e4m3_to_f32(xm[c]) * ue8m0_to_f32(xs[c >> 5]);
            }
        }
        __syncthreads();

        if (row < N) {
            const uint8_t *wr = w_e4m3 + (size_t)row * K + k0;
            const uint8_t *ws = w_ue8m0 + (size_t)row * k_blks + (k0 >> 5);
            for (int c = sub * 16; c < tile_k; c += 128) {
                uint4 w16 = *(const uint4 *)(wr + c);
                float sc = ue8m0_to_f32(ws[c >> 5]);
                uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                UNROLL for (int u = 0; u < 4; ++u) {
                    uint32_t wd = words[u];
                    float f0, f1, f2, f3;
                    e4m3x2_to_f32x2((uint16_t)(wd & 0xffffu), f0, f1);
                    e4m3x2_to_f32x2((uint16_t)(wd >> 16), f2, f3);
                    int xc = c + u * 4;
                    p0 = fmaf(f3, smem_x[0][xc + 3], fmaf(f2, smem_x[0][xc + 2], fmaf(f1, smem_x[0][xc + 1], fmaf(f0, smem_x[0][xc], p0))));
                    if (M > 1) p1 = fmaf(f3, smem_x[1][xc + 3], fmaf(f2, smem_x[1][xc + 2], fmaf(f1, smem_x[1][xc + 1], fmaf(f0, smem_x[1][xc], p1))));
                    if (M > 2) p2 = fmaf(f3, smem_x[2][xc + 3], fmaf(f2, smem_x[2][xc + 2], fmaf(f1, smem_x[2][xc + 1], fmaf(f0, smem_x[2][xc], p2))));
                    if (M > 3) p3 = fmaf(f3, smem_x[3][xc + 3], fmaf(f2, smem_x[3][xc + 2], fmaf(f1, smem_x[3][xc + 1], fmaf(f0, smem_x[3][xc], p3))));
                }
                acc0 = fmaf(p0, sc, acc0);
                if (M > 1) acc1 = fmaf(p1, sc, acc1);
                if (M > 2) acc2 = fmaf(p2, sc, acc2);
                if (M > 3) acc3 = fmaf(p3, sc, acc3);
            }
        }
        __syncthreads();
    }

    UNROLL for (int msk = 4; msk >= 1; msk >>= 1) {
        acc0 += shfl_xor_f32(acc0, msk);
        if (M > 1) acc1 += shfl_xor_f32(acc1, msk);
        if (M > 2) acc2 += shfl_xor_f32(acc2, msk);
        if (M > 3) acc3 += shfl_xor_f32(acc3, msk);
    }
    if (sub == 0 && row < N) {
        y_out[(size_t)0 * N + row] = bf16_round(acc0);
        if (M > 1) y_out[(size_t)1 * N + row] = bf16_round(acc1);
        if (M > 2) y_out[(size_t)2 * N + row] = bf16_round(acc2);
        if (M > 3) y_out[(size_t)3 * N + row] = bf16_round(acc3);
    }
}

// 8. Native sm_121a Tensor Core MXFP8 x MXFP8 GEMM (QMMA.SF.16832.F32.E4M3.E4M3.E8):
//    Tile BM=64, BN=64, BK=128 (+16B SMEM padding = zero bank conflicts, 128B DRAM cache line, 16 MMAs/barrier!)
__global__ __launch_bounds__(256, 2) void k_m5_gemm_mxfp8_tc(
    const uint8_t *w_e4m3, const uint8_t *w_ue8m0,
    const uint8_t *x_e4m3, const uint8_t *x_ue8m0,
    float *y_out, int N, int K, int M) {
    __shared__ __align__(16) uint8_t smem_a[64][144];
    __shared__ __align__(16) uint8_t smem_b[64][144];
    __shared__ uint8_t smem_as[64][4];
    __shared__ uint8_t smem_bs[64][4];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;   // 0..7
    int t = lane & 3;    // 0..3

    int wm = (warp >> 2) * 32; // 0 or 32 (2 warps along M)
    int wn = (warp & 3) * 16;  // 0, 16, 32, 48 (4 warps along N)

    int pid = blockIdx.y * gridDim.x + blockIdx.x;
    int num_m = gridDim.y;
    int grp_id = pid / (num_m * 8);
    int first_n = grp_id * 8;
    int gs_n = (gridDim.x - first_n < 8) ? (gridDim.x - first_n) : 8;
    int bn0 = (first_n + (pid % gs_n)) * 64;
    int bm0 = ((pid % (num_m * gs_n)) / gs_n) * 64;
    int k_blks = K >> 5;

    float d[2][2][4];
    UNROLL for (int im = 0; im < 2; ++im)
        UNROLL for (int in_i = 0; in_i < 2; ++in_i)
            UNROLL for (int r = 0; r < 4; ++r) d[im][in_i][r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            int r_ld = idx >> 3;         // 0..63
            int c_ld = (idx & 7) * 16;   // 0..112
            uint4 za = {0, 0, 0, 0};
            if (bm0 + r_ld < M) za = *(const uint4 *)(x_e4m3 + (size_t)(bm0 + r_ld) * K + k0 + c_ld);
            *(uint4 *)(&smem_a[r_ld][c_ld]) = za;

            uint4 zb = {0, 0, 0, 0};
            if (bn0 + r_ld < N) zb = *(const uint4 *)(w_e4m3 + (size_t)(bn0 + r_ld) * K + k0 + c_ld);
            *(uint4 *)(&smem_b[r_ld][c_ld]) = zb;
        }
        if (tid < 64) {
            *(uint32_t *)(&smem_as[tid][0]) = (bm0 + tid < M) ? *(const uint32_t *)(x_ue8m0 + (size_t)(bm0 + tid) * k_blks + (k0 >> 5)) : 0x7f7f7f7fu;
        } else if (tid < 128) {
            int sr = tid - 64;
            *(uint32_t *)(&smem_bs[sr][0])  = (bn0 + sr < N)  ? *(const uint32_t *)(w_ue8m0 + (size_t)(bn0 + sr) * k_blks + (k0 >> 5))  : 0x7f7f7f7fu;
        }
        __syncthreads();

        UNROLL for (int ks = 0; ks < 4; ++ks) {
            int kb = ks * 32;
            uint32_t a_reg[2][4];
            uint32_t sfa[2];
            UNROLL for (int im = 0; im < 2; ++im) {
                int mr = wm + im * 16;
                a_reg[im][0] = *(const uint32_t *)(&smem_a[mr + g][kb + t * 4]);
                a_reg[im][1] = *(const uint32_t *)(&smem_a[mr + g + 8][kb + t * 4]);
                a_reg[im][2] = *(const uint32_t *)(&smem_a[mr + g][kb + t * 4 + 16]);
                a_reg[im][3] = *(const uint32_t *)(&smem_a[mr + g + 8][kb + t * 4 + 16]);
                sfa[im] = (t == 0) ? smem_as[mr + g][ks] : ((t == 1) ? smem_as[mr + g + 8][ks] : 127u);
            }
            UNROLL for (int in_i = 0; in_i < 2; ++in_i) {
                int nr = wn + in_i * 8;
                uint32_t b0 = *(const uint32_t *)(&smem_b[nr + g][kb + t * 4]);
                uint32_t b1 = *(const uint32_t *)(&smem_b[nr + g][kb + t * 4 + 16]);
                uint32_t sfb = (t == 0) ? smem_bs[nr + g][ks] : 127u;
                UNROLL for (int im = 0; im < 2; ++im) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d[im][in_i][0]), "+f"(d[im][in_i][1]), "+f"(d[im][in_i][2]), "+f"(d[im][in_i][3])
                        : "r"(a_reg[im][0]), "r"(a_reg[im][1]), "r"(a_reg[im][2]), "r"(a_reg[im][3]),
                          "r"(b0), "r"(b1), "r"(sfa[im]), "r"(sfb)
                    );
                }
            }
        }
        __syncthreads();
    }

    UNROLL for (int im = 0; im < 2; ++im) {
        UNROLL for (int in_i = 0; in_i < 2; ++in_i) {
            int m0 = bm0 + wm + im * 16 + g;
            int m1 = m0 + 8;
            int n0 = bn0 + wn + in_i * 8 + t * 2;
            if (m0 < M) {
                if (n0 < N)     y_out[(size_t)m0 * N + n0]     = bf16_round(d[im][in_i][0]);
                if (n0 + 1 < N) y_out[(size_t)m0 * N + n0 + 1] = bf16_round(d[im][in_i][1]);
            }
            if (m1 < M) {
                if (n0 < N)     y_out[(size_t)m1 * N + n0]     = bf16_round(d[im][in_i][2]);
                if (n0 + 1 < N) y_out[(size_t)m1 * N + n0 + 1] = bf16_round(d[im][in_i][3]);
            }
        }
    }
}

// 8b. Dual-Pipe 128B-Coalesced Hardware cvt.rn.f16x2.e2m1x2 Decode/Verify GEMV (M = 1..4):
//     Uses CUDA FP32 cores with ZERO smem_w and ZERO Tensor Core contention so stream `s_moe` overlaps 100% on Tensor Cores!
__global__ __launch_bounds__(256, 3) void k_m5_gemv_mxfp4(
    const uint8_t *w_e2m1, const uint8_t *w_ue8m0,
    const uint8_t *x_e4m3, const uint8_t *x_ue8m0,
    float *y_out, int N, int K, int M) {
    __shared__ float smem_x[4][1024];

    int tid = threadIdx.x;
    int grp = tid >> 3;   // 0..31 rows per CTA
    int sub = tid & 7;    // 0..7 (8 lanes * 16B uint4 = 128 contiguous weight bytes = exact 128B DRAM cache line!)
    int row = blockIdx.x * 32 + grp;
    int k_blks = K >> 5;
    int k_bytes = K >> 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        int tile_k = (K - k0 < 1024) ? (K - k0) : 1024;
        int tile_blks = tile_k >> 5;
        for (int m = 0; m < M; ++m) {
            const uint8_t *xm = x_e4m3 + (size_t)m * K + k0;
            const uint8_t *xs = x_ue8m0 + (size_t)m * k_blks + (k0 >> 5);
            for (int c = tid; c < tile_k; c += 256) {
                smem_x[m][c] = e4m3_to_f32(xm[c]) * ue8m0_to_f32(xs[c >> 5]);
            }
        }
        __syncthreads();

        if (row < N) {
            const uint8_t *wr = w_e2m1 + (size_t)row * k_bytes + (k0 >> 1);
            const uint8_t *ws = w_ue8m0 + (size_t)row * k_blks + (k0 >> 5);
            for (int blk = sub; blk < tile_blks; blk += 8) {
                uint4 w16 = *(const uint4 *)(wr + blk * 16);
                float sc = ue8m0_to_f32(ws[blk]);
                uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                int x_base = blk * 32;
                UNROLL for (int u = 0; u < 4; ++u) {
                    uint32_t wd = words[u];
                    UNROLL for (int b = 0; b < 4; ++b) {
                        float wf0, wf1;
                        e2m1x2_to_f32x2((uint8_t)((wd >> (b * 8)) & 0xffu), wf0, wf1);
                        int xc = x_base + u * 8 + b * 2;
                        p0 = fmaf(wf1, smem_x[0][xc + 1], fmaf(wf0, smem_x[0][xc], p0));
                        if (M > 1) p1 = fmaf(wf1, smem_x[1][xc + 1], fmaf(wf0, smem_x[1][xc], p1));
                        if (M > 2) p2 = fmaf(wf1, smem_x[2][xc + 1], fmaf(wf0, smem_x[2][xc], p2));
                        if (M > 3) p3 = fmaf(wf1, smem_x[3][xc + 1], fmaf(wf0, smem_x[3][xc], p3));
                    }
                }
                acc0 = fmaf(p0, sc, acc0);
                if (M > 1) acc1 = fmaf(p1, sc, acc1);
                if (M > 2) acc2 = fmaf(p2, sc, acc2);
                if (M > 3) acc3 = fmaf(p3, sc, acc3);
            }
        }
        __syncthreads();
    }

    UNROLL for (int msk = 4; msk >= 1; msk >>= 1) {
        acc0 += shfl_xor_f32(acc0, msk);
        if (M > 1) acc1 += shfl_xor_f32(acc1, msk);
        if (M > 2) acc2 += shfl_xor_f32(acc2, msk);
        if (M > 3) acc3 += shfl_xor_f32(acc3, msk);
    }
    if (sub == 0 && row < N) {
        y_out[(size_t)0 * N + row] = bf16_round(acc0);
        if (M > 1) y_out[(size_t)1 * N + row] = bf16_round(acc1);
        if (M > 2) y_out[(size_t)2 * N + row] = bf16_round(acc2);
        if (M > 3) y_out[(size_t)3 * N + row] = bf16_round(acc3);
    }
}

// 8c. Bank-Conflict-Free Small/Medium-Batch Tensor Core MXFP4 x MXFP8 GEMMs:
//     - k_m5_gemm_mxfp4_m8  (M = 2..8  MTP Verify!): BN=64, BM=8,  BK=128 (6.5 KiB SMEM -> 6 CTAs/SM, M=2..8 in M=1 time!)
//     - k_m5_gemm_mxfp4_m16 (M = 9..16 Parallel c8!): BN=64, BM=16, BK=128 (7.6 KiB SMEM -> 6 CTAs/SM!)
// AHEAD: 0 or 2 tiles of 128 columns loaded before they are needed. Matrices of few rows run in few blocks, which then wait for memory
// most of the time (4096 x 3072 on a GB10: 83 us with 0, 51 with 2). With many blocks the larger buffers cost more than they save.
extern "C++" { template <int AHEAD> DEV void gemm_mxfp4_m8(
    const uint8_t *w_e2m1, const uint8_t *w_ue8m0,
    const uint8_t *x_e4m3, const uint8_t *x_ue8m0,
    float *y_out, int N, int K, int M) {
    __shared__ __align__(16) uint8_t smem_w[AHEAD + 1][64][80];
    __shared__ __align__(16) uint8_t smem_ws[AHEAD + 1][64][4];
    __shared__ __align__(16) uint8_t smem_x[AHEAD + 1][8][144];
    __shared__ __align__(16) uint8_t smem_xs[AHEAD + 1][8][4];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int bn0 = blockIdx.x * 64;
    int k_blks = K >> 5;
    int k_bytes = K >> 1;
    int r_lo = warp * 16 + g;
    int r_hi = r_lo + 8;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    const int nk = K >> 7;
    for (int k = -AHEAD; k < nk; ++k) {
        if (AHEAD ? k >= 0 : k > 0) {
            if (AHEAD) cp_wait_ahead(k == nk - 1);
            __syncthreads();
        }
        const int kn = k + AHEAD;
        if (kn < nk) {
            const int sn = kn % (AHEAD + 1);
            UNROLL for (int p = 0; p < 2; ++p) {
                const int rw = p * 32 + (tid >> 2), cw = (tid & 3) * 16;
                cp16(&smem_w[sn][rw][cw], w_e2m1 + (size_t)(bn0 + rw) * k_bytes + kn * 64 + cw);
            }
            if (tid < 64) {
                const int rx = tid >> 3, cx = (tid & 7) * 16;
                cp16z(&smem_x[sn][rx][cx], x_e4m3 + (size_t)rx * K + kn * 128 + cx, rx < M ? 16 : 0);
                cp4z(smem_ws[sn][tid], w_ue8m0 + (size_t)(bn0 + tid) * k_blks + kn * 4, 4);
            } else if (tid < 72) {
                cp4z(smem_xs[sn][tid - 64], x_ue8m0 + (size_t)(tid - 64) * k_blks + kn * 4, tid - 64 < M ? 4 : 0);
            }
        }
        cp_commit();
        if (k < 0) continue;
        if (!AHEAD) {
            cp_wait(0);
            __syncthreads();
        }

        const int s = k % (AHEAD + 1);
        UNROLL for (int ks = 0; ks < 4; ++ks) {
            int kbw = ks * 16;
            int kbx = ks * 32;
            uint32_t a0 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][r_lo][kbw + t * 2]));
            uint32_t a1 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][r_hi][kbw + t * 2]));
            uint32_t a2 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][r_lo][kbw + t * 2 + 8]));
            uint32_t a3 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][r_hi][kbw + t * 2 + 8]));
            uint32_t sfa = (t == 0) ? smem_ws[s][r_lo][ks] : ((t == 1) ? smem_ws[s][r_hi][ks] : 127u);

            uint32_t b0 = *(const uint32_t *)(&smem_x[s][g][kbx + t * 4]);
            uint32_t b1 = *(const uint32_t *)(&smem_x[s][g][kbx + t * 4 + 16]);
            uint32_t sfb = (t == 0) ? smem_xs[s][g][ks] : 127u;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
        }
    }

    int n0 = bn0 + r_lo, n1 = bn0 + r_hi;
    int m0 = t * 2;
    if (m0 < M) {
        if (n0 < N) y_out[(size_t)m0 * N + n0] = bf16_round(acc0);
        if (n1 < N) y_out[(size_t)m0 * N + n1] = bf16_round(acc2);
    }
    if (m0 + 1 < M) {
        if (n0 < N) y_out[(size_t)(m0 + 1) * N + n0] = bf16_round(acc1);
        if (n1 < N) y_out[(size_t)(m0 + 1) * N + n1] = bf16_round(acc3);
    }
}
} // extern "C++"
__global__ __launch_bounds__(128, 6) void k_m5_gemm_mxfp4_m8(const uint8_t *w, const uint8_t *ws, const uint8_t *x, const uint8_t *xs, float *y, int N, int K, int M) {
    gemm_mxfp4_m8<0>(w, ws, x, xs, y, N, K, M);
}
__global__ __launch_bounds__(128, 4) void k_m5_gemm_mxfp4_m8_small(const uint8_t *w, const uint8_t *ws, const uint8_t *x, const uint8_t *xs, float *y, int N, int K, int M) {
    gemm_mxfp4_m8<2>(w, ws, x, xs, y, N, K, M);
}

__global__ __launch_bounds__(128, 6) void k_m5_gemm_mxfp4_m16(
    const uint8_t *w_e2m1, const uint8_t *w_ue8m0,
    const uint8_t *x_e4m3, const uint8_t *x_ue8m0,
    float *y_out, int N, int K, int M) {
    __shared__ __align__(16) uint8_t smem_w[64][80];
    __shared__ uint8_t smem_ws[64][4];
    __shared__ __align__(16) uint8_t smem_x[16][144];
    __shared__ uint8_t smem_xs[16][4];

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..3 -> 16 rows/warp = 64 rows/CTA
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3
    int bn0 = blockIdx.x * 64;
    int k_blks = K >> 5;
    int k_bytes = K >> 1;
    int r_lo = warp * 16 + g;
    int r_hi = r_lo + 8;

    float acc[2][4];
    UNROLL for (int im = 0; im < 2; ++im)
        UNROLL for (int r = 0; r < 4; ++r) acc[im][r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < 64 * 4; idx += 128) {
            int rw = idx >> 2;
            int cw = (idx & 3) * 16;
            uint4 zw = {0, 0, 0, 0};
            if (bn0 + rw < N) zw = *(const uint4 *)(w_e2m1 + (size_t)(bn0 + rw) * k_bytes + (k0 >> 1) + cw);
            *(uint4 *)(&smem_w[rw][cw]) = zw;
        }
        int rx = tid >> 3;
        int cx = (tid & 7) * 16;
        uint4 zx = {0, 0, 0, 0};
        if (rx < M) zx = *(const uint4 *)(x_e4m3 + (size_t)rx * K + k0 + cx);
        *(uint4 *)(&smem_x[rx][cx]) = zx;

        if (tid < 64) {
            *(uint32_t *)(&smem_ws[tid][0]) = (bn0 + tid < N)
                ? *(const uint32_t *)(w_ue8m0 + (size_t)(bn0 + tid) * k_blks + (k0 >> 5))
                : 0x7f7f7f7fu;
        } else if (tid < 80) {
            int sr = tid - 64;
            *(uint32_t *)(&smem_xs[sr][0]) = (sr < M)
                ? *(const uint32_t *)(x_ue8m0 + (size_t)sr * k_blks + (k0 >> 5))
                : 0x7f7f7f7fu;
        }
        __syncthreads();

        UNROLL for (int ks = 0; ks < 4; ++ks) {
            int kbw = ks * 16;
            int kbx = ks * 32;
            uint32_t a0 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_lo][kbw + t * 2]));
            uint32_t a1 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_hi][kbw + t * 2]));
            uint32_t a2 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_lo][kbw + t * 2 + 8]));
            uint32_t a3 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_hi][kbw + t * 2 + 8]));
            uint32_t sfa = (t == 0) ? smem_ws[r_lo][ks] : ((t == 1) ? smem_ws[r_hi][ks] : 127u);

            UNROLL for (int im = 0; im < 2; ++im) {
                int mr = im * 8 + g;
                uint32_t b0 = *(const uint32_t *)(&smem_x[mr][kbx + t * 4]);
                uint32_t b1 = *(const uint32_t *)(&smem_x[mr][kbx + t * 4 + 16]);
                uint32_t sfb = (t == 0) ? smem_xs[mr][ks] : 127u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(acc[im][0]), "+f"(acc[im][1]), "+f"(acc[im][2]), "+f"(acc[im][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );
            }
        }
        __syncthreads();
    }

    int n0 = bn0 + r_lo, n1 = bn0 + r_hi;
    UNROLL for (int im = 0; im < 2; ++im) {
        int m0 = im * 8 + t * 2;
        if (m0 < M) {
            if (n0 < N) y_out[(size_t)m0 * N + n0] = bf16_round(acc[im][0]);
            if (n1 < N) y_out[(size_t)m0 * N + n1] = bf16_round(acc[im][2]);
        }
        if (m0 + 1 < M) {
            if (n0 < N) y_out[(size_t)(m0 + 1) * N + n0] = bf16_round(acc[im][1]);
            if (n1 < N) y_out[(size_t)(m0 + 1) * N + n1] = bf16_round(acc[im][3]);
        }
    }
}

// 8d. MXFP4 x MXFP8 product of M > 16 tokens: tiles of 128 weight rows, 128 tokens and 64 columns. The next tile is loaded while one is
//     computed, and two blocks share a processor, because this kernel waits for shared memory and registers, not for the tensor cores
//     (70 of about 220 TFLOPS on a GB10). N must be a multiple of 128 and K of 128.
__global__ __launch_bounds__(256, 2) void k_m5_gemm_mxfp4_tc(
    const uint8_t *w_e2m1, const uint8_t *w_ue8m0,
    const uint8_t *x_e4m3, const uint8_t *x_ue8m0,
    float *y_out, int N, int K, int M) {
    __shared__ __align__(16) uint8_t smem_w[2][128][48]; // rows are longer than 32 and 64 bytes to avoid bank conflicts
    __shared__ __align__(16) uint8_t smem_x[2][128][80];
    __shared__ __align__(16) uint8_t smem_ws[3][128][4]; // scales of 128 columns, two tiles
    __shared__ __align__(16) uint8_t smem_xs[3][128][4];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;   // 0..7
    int t = lane & 3;    // 0..3

    int wn = (warp >> 2) * 64; // 0 or 64 (2 warps along N = 128 weight rows)
    int wm = (warp & 3) * 32;  // 0, 32, 64, 96 (4 warps along M = 128 token rows)

    int pid = blockIdx.y * gridDim.x + blockIdx.x;
    int num_m = gridDim.y;
    int grp_id = pid / (num_m * 8);
    int first_n = grp_id * 8;
    int gs_n = (gridDim.x - first_n < 8) ? (gridDim.x - first_n) : 8;
    int bn0 = (first_n + (pid % gs_n)) * 128;
    int bm0 = ((pid % (num_m * gs_n)) / gs_n) * 128;
    int k_blks = K >> 5;
    int k_bytes = K >> 1;
    int nk = K >> 6;

    float d[4][4][4];
    UNROLL for (int in_i = 0; in_i < 4; ++in_i)
        UNROLL for (int im = 0; im < 4; ++im)
            UNROLL for (int r = 0; r < 4; ++r) d[in_i][im][r] = 0.0f;

    int rw = tid >> 1, cw = (tid & 1) * 16;
    int rx = tid >> 2, cx = (tid & 3) * 16; // rows 0..63 and 64..127
    int rs = tid & 127;
    for (int k = -1; k < nk; ++k) {
        if (k >= 0) {
            cp_wait(0);
            __syncthreads();
        }
        int kn = k + 1;
        if (kn < nk) {
            int s = kn & 1;
            cp16(&smem_w[s][rw][cw], w_e2m1 + (size_t)(bn0 + rw) * k_bytes + kn * 32 + cw);
            UNROLL for (int p = 0; p < 2; ++p) {
                int r = p * 64 + rx;
                cp16z(&smem_x[s][r][cx], x_e4m3 + (size_t)(bm0 + r) * K + kn * 64 + cx, bm0 + r < M ? 16 : 0);
            }
            if (!(kn & 1)) {
                int q = (kn >> 1) % 3;
                if (tid < 128) cp4z(smem_ws[q][rs], w_ue8m0 + (size_t)(bn0 + rs) * k_blks + kn * 2, 4);
                else           cp4z(smem_xs[q][rs], x_ue8m0 + (size_t)(bm0 + rs) * k_blks + kn * 2, bm0 + rs < M ? 4 : 0);
            }
        }
        cp_commit();
        if (k < 0) continue;

        int s = k & 1, q = (k >> 1) % 3;
        UNROLL for (int ks = 0; ks < 2; ++ks) {
            int kbw = ks * 16;
            int kbx = ks * 32;
            int kbs = (k & 1) * 2 + ks;
            uint32_t b[4][2], sfb[4];
            UNROLL for (int im = 0; im < 4; ++im) {
                int mr = wm + im * 8;
                b[im][0] = *(const uint32_t *)(&smem_x[s][mr + g][kbx + t * 4]);
                b[im][1] = *(const uint32_t *)(&smem_x[s][mr + g][kbx + t * 4 + 16]);
                sfb[im] = (t == 0) ? smem_xs[q][mr + g][kbs] : 127u;
            }
            UNROLL for (int in_i = 0; in_i < 4; ++in_i) {
                int nr = wn + in_i * 16;
                uint32_t a0 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][nr + g][kbw + t * 2]));
                uint32_t a1 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][nr + g + 8][kbw + t * 2]));
                uint32_t a2 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][nr + g][kbw + t * 2 + 8]));
                uint32_t a3 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[s][nr + g + 8][kbw + t * 2 + 8]));
                uint32_t sfa = (t < 2) ? smem_ws[q][nr + g + t * 8][kbs] : 127u;
                UNROLL for (int im = 0; im < 4; ++im) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d[in_i][im][0]), "+f"(d[in_i][im][1]), "+f"(d[in_i][im][2]), "+f"(d[in_i][im][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[im][0]), "r"(b[im][1]), "r"(sfa), "r"(sfb[im])
                    );
                }
            }
        }
    }

    UNROLL for (int in_i = 0; in_i < 4; ++in_i) {
        UNROLL for (int im = 0; im < 4; ++im) {
            int n0 = bn0 + wn + in_i * 16 + g;
            int n1 = n0 + 8;
            int m0 = bm0 + wm + im * 8 + t * 2;
            if (m0 < M) {
                y_out[(size_t)m0 * N + n0] = bf16_round(d[in_i][im][0]);
                y_out[(size_t)m0 * N + n1] = bf16_round(d[in_i][im][2]);
            }
            if (m0 + 1 < M) {
                y_out[(size_t)(m0 + 1) * N + n0] = bf16_round(d[in_i][im][1]);
                y_out[(size_t)(m0 + 1) * N + n1] = bf16_round(d[in_i][im][3]);
            }
        }
    }
}

// 9b. Native sm_121a BF16 Tensor Core GEMM (m16n8k16.f32.bf16.bf16.f32) for M > 8, K % 32 == 0:
//     Tile BM=64, BN=64, BK=32 (+8-elem SMEM pad = 0 bank conflicts!), 256 threads (8 warps in 2x4 grid)
__global__ __launch_bounds__(256, 4) void k_m5_gemm_bf16_tc(
    const uint16_t *w_bf16, const float *x_in, float *y_out,
    int N, int K, int M, int accum) {
    __shared__ __align__(16) uint16_t smem_a[64][40];
    __shared__ __align__(16) uint16_t smem_b[64][40];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int wm = (warp >> 2) * 32;
    int wn = (warp & 3) * 16;
    int pid = blockIdx.y * gridDim.x + blockIdx.x;
    int num_m = gridDim.y;
    int grp_id = pid / (num_m * 8);
    int first_n = grp_id * 8;
    int gs_n = (gridDim.x - first_n < 8) ? (gridDim.x - first_n) : 8;
    int bn0 = (first_n + (pid % gs_n)) * 64;
    int bm0 = ((pid % (num_m * gs_n)) / gs_n) * 64;

    float d[2][2][4];
    UNROLL for (int im = 0; im < 2; ++im)
        UNROLL for (int in_i = 0; in_i < 2; ++in_i)
            UNROLL for (int r = 0; r < 4; ++r) d[im][in_i][r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int r_ld = tid >> 2;      // 0..63
        int c_ld = (tid & 3) * 8; // 0, 8, 16, 24

        uint4 ua = {0, 0, 0, 0};
        if (bm0 + r_ld < M) {
            const float *xp = x_in + (size_t)(bm0 + r_ld) * K + k0 + c_ld;
            uint16_t b0 = f32_to_bf16(xp[0]), b1 = f32_to_bf16(xp[1]);
            uint16_t b2 = f32_to_bf16(xp[2]), b3 = f32_to_bf16(xp[3]);
            uint16_t b4 = f32_to_bf16(xp[4]), b5 = f32_to_bf16(xp[5]);
            uint16_t b6 = f32_to_bf16(xp[6]), b7 = f32_to_bf16(xp[7]);
            ua.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
            ua.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
            ua.z = (uint32_t)b4 | ((uint32_t)b5 << 16);
            ua.w = (uint32_t)b6 | ((uint32_t)b7 << 16);
        }
        *(uint4 *)(&smem_a[r_ld][c_ld]) = ua;

        uint4 ub = {0, 0, 0, 0};
        if (bn0 + r_ld < N) ub = *(const uint4 *)(w_bf16 + (size_t)(bn0 + r_ld) * K + k0 + c_ld);
        *(uint4 *)(&smem_b[r_ld][c_ld]) = ub;
        __syncthreads();

        UNROLL for (int ks = 0; ks < 2; ++ks) {
            int kb = ks * 16;
            uint32_t a_reg[2][4];
            UNROLL for (int im = 0; im < 2; ++im) {
                int mr = wm + im * 16;
                a_reg[im][0] = *(const uint32_t *)(&smem_a[mr + g][kb + t * 2]);
                a_reg[im][1] = *(const uint32_t *)(&smem_a[mr + g + 8][kb + t * 2]);
                a_reg[im][2] = *(const uint32_t *)(&smem_a[mr + g][kb + t * 2 + 8]);
                a_reg[im][3] = *(const uint32_t *)(&smem_a[mr + g + 8][kb + t * 2 + 8]);
            }
            UNROLL for (int in_i = 0; in_i < 2; ++in_i) {
                int nr = wn + in_i * 8;
                uint32_t b0 = *(const uint32_t *)(&smem_b[nr + g][kb + t * 2]);
                uint32_t b1 = *(const uint32_t *)(&smem_b[nr + g][kb + t * 2 + 8]);
                UNROLL for (int im = 0; im < 2; ++im) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[im][in_i][0]), "+f"(d[im][in_i][1]), "+f"(d[im][in_i][2]), "+f"(d[im][in_i][3])
                        : "r"(a_reg[im][0]), "r"(a_reg[im][1]), "r"(a_reg[im][2]), "r"(a_reg[im][3]),
                          "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    UNROLL for (int im = 0; im < 2; ++im) {
        UNROLL for (int in_i = 0; in_i < 2; ++in_i) {
            int m0 = bm0 + wm + im * 16 + g;
            int m1 = m0 + 8;
            int n0 = bn0 + wn + in_i * 8 + t * 2;
            if (m0 < M) {
                if (n0 < N)     { size_t i = (size_t)m0 * N + n0;     y_out[i] = bf16_round(accum ? (y_out[i] + d[im][in_i][0]) : d[im][in_i][0]); }
                if (n0 + 1 < N) { size_t i = (size_t)m0 * N + n0 + 1; y_out[i] = bf16_round(accum ? (y_out[i] + d[im][in_i][1]) : d[im][in_i][1]); }
            }
            if (m1 < M) {
                if (n0 < N)     { size_t i = (size_t)m1 * N + n0;     y_out[i] = bf16_round(accum ? (y_out[i] + d[im][in_i][2]) : d[im][in_i][2]); }
                if (n0 + 1 < N) { size_t i = (size_t)m1 * N + n0 + 1; y_out[i] = bf16_round(accum ? (y_out[i] + d[im][in_i][3]) : d[im][in_i][3]); }
            }
        }
    }
}

// 9c. The same product, bit for bit, for few tokens. With M <= 16 k_m5_gemm_bf16_tc has one block per 64 weight rows, so most processors
//     idle while each block waits for 32 columns at a time. Here: blocks of 16 weight rows and 16 tokens that load 256 columns at once.
__global__ __launch_bounds__(64, 2) void k_m5_gemm_bf16_few(
    const uint16_t *w_bf16, const float *x_in, float *y_out,
    int N, int K, int M, int accum) {
    enum { COLS = 256, LOADS = 16 }; // 16 rows x 256 floats and 16 rows x 256 weights: 16 + 8 loads of 16 bytes per thread
    __shared__ __align__(16) uint16_t smem_x[16][COLS + 8];
    __shared__ __align__(16) uint16_t smem_w[16][COLS + 8];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn = (tid >> 5) * 8; // two warps: 8 weight rows each, all 16 tokens
    const int bn0 = blockIdx.x * 16, bm0 = blockIdx.y * 16;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < K; k0 += COLS) {
        uint4 x[LOADS], w[LOADS / 2];
        UNROLL for (int j = 0; j < LOADS; ++j) {
            const int e = j * 64 + tid, row = e >> 6, col = (e & 63) * 4;
            x[j] = uint4{0, 0, 0, 0};
            if (bm0 + row < M && k0 + col < K) x[j] = *(const uint4 *)(x_in + (size_t)(bm0 + row) * K + k0 + col);
        }
        UNROLL for (int j = 0; j < LOADS / 2; ++j) {
            const int e = j * 64 + tid, row = e >> 5, col = (e & 31) * 8;
            w[j] = uint4{0, 0, 0, 0};
            if (bn0 + row < N && k0 + col < K) w[j] = *(const uint4 *)(w_bf16 + (size_t)(bn0 + row) * K + k0 + col);
        }
        UNROLL for (int j = 0; j < LOADS; ++j) {
            const int e = j * 64 + tid;
            const uint32_t u[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
            uint32_t *to = (uint32_t *)&smem_x[e >> 6][(e & 63) * 4];
            UNROLL for (int h = 0; h < 2; ++h)
                to[h] = (uint32_t)f32_to_bf16(__builtin_bit_cast(float, u[h * 2])) | (uint32_t)f32_to_bf16(__builtin_bit_cast(float, u[h * 2 + 1])) << 16;
        }
        UNROLL for (int j = 0; j < LOADS / 2; ++j) {
            const int e = j * 64 + tid;
            *(uint4 *)&smem_w[e >> 5][(e & 31) * 8] = w[j];
        }
        __syncthreads();
        for (int c = 0; c < COLS && k0 + c < K; c += 16) {
            const uint32_t a0 = *(const uint32_t *)&smem_x[g][c + t * 2], a1 = *(const uint32_t *)&smem_x[g + 8][c + t * 2];
            const uint32_t a2 = *(const uint32_t *)&smem_x[g][c + t * 2 + 8], a3 = *(const uint32_t *)&smem_x[g + 8][c + t * 2 + 8];
            const uint32_t b0 = *(const uint32_t *)&smem_w[wn + g][c + t * 2], b1 = *(const uint32_t *)&smem_w[wn + g][c + t * 2 + 8];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        const int m = bm0 + g + (i >> 1) * 8, n = bn0 + wn + t * 2 + (i & 1);
        if (m < M && n < N) {
            float *y = y_out + (size_t)m * N + n;
            *y = bf16_round(accum ? *y + d[i] : d[i]);
        }
    }
}

// 9. Barrier-Free Warp-Per-Row Exact BF16 Linear Projection (8 rows/CTA x 32 lanes/row, 512B coalesced loads, 0 SMEM, 0 barriers!)
//    y[M, N] = x[M, K] @ w_bf16[N, K]^T (+ optional residual add onto y when accum != 0)
__global__ __launch_bounds__(256, 3) void k_m5_linear_bf16(
    const uint16_t *w_bf16, const float *x_in, float *y_out,
    int N, int K, int M, int accum) {
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..7 rows per CTA (2x CTA count for N=96/132/512/768!)
    int lane = tid & 31;  // 0..31 (32 * 16B = 512 contiguous bytes = 4 exact 128B DRAM cache lines per step!)
    int row = blockIdx.x * 8 + warp;
    int m_base = blockIdx.y * 8;
    int m_cnt = (M - m_base < 8) ? (M - m_base) : 8;
    if (m_cnt <= 0 || row >= N) return;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint16_t *wr = w_bf16 + (size_t)row * K;

    for (int c = lane * 8; c < K; c += 256) {
        if (c + 8 <= K) {
            uint64_t w_lo = *(const uint64_t *)(wr + c);
            uint64_t w_hi = *(const uint64_t *)(wr + c + 4);
            uint32_t u[4] = { (uint32_t)w_lo, (uint32_t)(w_lo >> 32), (uint32_t)w_hi, (uint32_t)(w_hi >> 32) };
            float wf[8];
            UNROLL for (int j = 0; j < 4; ++j) {
                wf[j * 2 + 0] = bf16_to_f32((uint16_t)(u[j] & 0xffffu));
                wf[j * 2 + 1] = bf16_to_f32((uint16_t)(u[j] >> 16));
            }
            UNROLL for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const float *xp = x_in + (size_t)(m_base + m) * K + c;
                    acc[m] = fmaf(wf[3], xp[3], fmaf(wf[2], xp[2], fmaf(wf[1], xp[1], fmaf(wf[0], xp[0], acc[m]))));
                    acc[m] = fmaf(wf[7], xp[7], fmaf(wf[6], xp[6], fmaf(wf[5], xp[5], fmaf(wf[4], xp[4], acc[m]))));
                }
            }
        } else {
            UNROLL for (int j = 0; j < 8; ++j) {
                if (c + j < K) {
                    float wv = bf16_to_f32(wr[c + j]);
                    UNROLL for (int m = 0; m < 8; ++m) {
                        if (m < m_cnt) acc[m] = fmaf(wv, x_in[(size_t)(m_base + m) * K + c + j], acc[m]);
                    }
                }
            }
        }
    }

    UNROLL for (int m = 0; m < 8; ++m) {
        if (m < m_cnt) {
            float v = warp_sum(acc[m]);
            if (lane == 0) {
                size_t idx = (size_t)(m_base + m) * N + row;
                y_out[idx] = bf16_round(accum ? (y_out[idx] + v) : v);
            }
        }
    }
}

// 10. GDP Causal Conv1d (K=4, SiLU) across T contiguous tokens of a sequence (or B independent 1-token slots when seq_mode == 0)!
//     qkv_gate_in: [M, 18432] (0..3071=q, 3072..12287=k, 12288..16895=v, 16896..18431=wo_gate)
//     conv_w_bf16: [16896, 4]
//     conv_state_bf16: [num_slots, 16896, 3]
//     When snap_conv != nullptr (M = 1..4 verify), snapshots conv_state after each step t into snap_conv[t, 16896, 3]!
__global__ void k_m5_gdp_conv(const float *qkv_gate_in, const uint16_t *conv_w_bf16,
                              uint16_t *conv_state_bf16, uint16_t *snap_conv,
                              const M5SlotPos *d_pos, float *qkv_conv_out,
                              int M, int seq_mode) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 16896) return;

    const uint16_t *cw = conv_w_bf16 + (size_t)ch * 4;
    float w0 = bf16_to_f32(cw[0]), w1 = bf16_to_f32(cw[1]), w2 = bf16_to_f32(cw[2]), w3 = bf16_to_f32(cw[3]);

    if (seq_mode) {
        int slot = d_pos[0].slot;
        uint16_t *st = conv_state_bf16 + ((size_t)slot * 16896 + ch) * 3;
        float s0 = bf16_to_f32(st[0]), s1 = bf16_to_f32(st[1]), s2 = bf16_to_f32(st[2]);
        for (int t = 0; t < M; ++t) {
            float x = bf16_round(qkv_gate_in[(size_t)t * 18432 + ch]);
            float acc = fmaf(w3, x, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
            qkv_conv_out[(size_t)t * 16896 + ch] = bf16_round(siluf(acc));
            s0 = s1; s1 = s2; s2 = x;
            if (snap_conv) {
                uint16_t *sp = snap_conv + ((size_t)t * 16896 + ch) * 3;
                sp[0] = f32_to_bf16(s0);
                sp[1] = f32_to_bf16(s1);
                sp[2] = f32_to_bf16(s2);
            }
        }
        st[0] = f32_to_bf16(s0);
        st[1] = f32_to_bf16(s1);
        st[2] = f32_to_bf16(s2);
    } else {
        for (int m = 0; m < M; ++m) {
            int slot = d_pos[m].slot;
            uint16_t *st = conv_state_bf16 + ((size_t)slot * 16896 + ch) * 3;
            float s0 = bf16_to_f32(st[0]), s1 = bf16_to_f32(st[1]), s2 = bf16_to_f32(st[2]);
            float x = bf16_round(qkv_gate_in[(size_t)m * 18432 + ch]);
            float acc = fmaf(w3, x, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
            qkv_conv_out[(size_t)m * 16896 + ch] = bf16_round(siluf(acc));
            uint16_t u1 = f32_to_bf16(s1), u2 = f32_to_bf16(s2), ux = f32_to_bf16(x);
            st[0] = u1;
            st[1] = u2;
            st[2] = ux;
            if (snap_conv) {
                uint16_t *sp = snap_conv + ((size_t)m * 16896 + ch) * 3;
                sp[0] = u1;
                sp[1] = u2;
                sp[2] = ux;
            }
        }
    }
}

// 10b. 2D Parallel GDP Causal Conv1d (K=4, SiLU) for Prefill (seq_mode == 1, M > 8):
//      Grid: ((16896+255)/256 = 66, M), Block: 256 -> 135,168 parallel CTAs at M=2048 (0 serial token loop!)
__global__ void k_m5_gdp_conv_prefill(const float *qkv_gate_in, const uint16_t *conv_w_bf16,
                                      const uint16_t *conv_state_bf16, const M5SlotPos *d_pos,
                                      float *qkv_conv_out, int M) {
    int ch = blockIdx.x * 256 + threadIdx.x;
    int t  = blockIdx.y;
    if (ch >= 16896 || t >= M) return;

    const uint16_t *cw = conv_w_bf16 + (size_t)ch * 4;
    float w0 = bf16_to_f32(cw[0]), w1 = bf16_to_f32(cw[1]), w2 = bf16_to_f32(cw[2]), w3 = bf16_to_f32(cw[3]);

    int slot = d_pos[0].slot;
    const uint16_t *st = conv_state_bf16 + ((size_t)slot * 16896 + ch) * 3;

    float s0 = (t >= 3) ? bf16_round(qkv_gate_in[(size_t)(t - 3) * 18432 + ch]) : bf16_to_f32(st[t]);
    float s1 = (t >= 2) ? bf16_round(qkv_gate_in[(size_t)(t - 2) * 18432 + ch]) : bf16_to_f32(st[t + 1]);
    float s2 = (t >= 1) ? bf16_round(qkv_gate_in[(size_t)(t - 1) * 18432 + ch]) : bf16_to_f32(st[t + 2]);
    float x  = bf16_round(qkv_gate_in[(size_t)t * 18432 + ch]);

    float acc = fmaf(w3, x, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
    qkv_conv_out[(size_t)t * 16896 + ch] = bf16_round(siluf(acc));
}

// 10c. Commit final 3 tokens into conv_state_bf16 after k_m5_gdp_conv_prefill completes (M >= 3)!
__global__ void k_m5_gdp_conv_state(const float *qkv_gate_in, uint16_t *conv_state_bf16,
                                    const M5SlotPos *d_pos, int M) {
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 16896 || M < 3) return;
    int slot = d_pos[0].slot;
    uint16_t *st = conv_state_bf16 + ((size_t)slot * 16896 + ch) * 3;
    st[0] = f32_to_bf16(qkv_gate_in[(size_t)(M - 3) * 18432 + ch]);
    st[1] = f32_to_bf16(qkv_gate_in[(size_t)(M - 2) * 18432 + ch]);
    st[2] = f32_to_bf16(qkv_gate_in[(size_t)(M - 1) * 18432 + ch]);
}

// 11. GDP 3-Householder Register-Resident Recurrence + RMSNormGated(group=64, norm_before_gate=False) + MXFP8 Quantize!
//     Grid: (24 heads, seq_mode ? 1 : M), Block: 128 threads (iv = tid & 63, khalf = tid >> 6).
//     Each thread holds 64 FP32 state elements S[iv, khalf*64 + 0..63] in registers across all T tokens!
__global__ __launch_bounds__(128, 2) void k_m5_gdp_recurrence(
    const float *qkv_conv, const float *qkv_gate_raw, const float *decay_beta,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    float *ssm_state, float *snap_ssm, const M5SlotPos *d_pos,
    uint8_t *out_q, uint8_t *out_s, int M, int seq_mode) {
    int h = blockIdx.x; // 0..23
    int tid = threadIdx.x;
    int iv = tid & 63;    // 0..63
    int khalf = tid >> 6; // 0 or 1

    __shared__ float smem_vec[128];
    __shared__ float smem_part[2][64];
    __shared__ float smem_red[4];
    __shared__ float smem_out[64];

    int m_start, m_end;
    if (seq_mode) {
        m_start = 0;
        m_end   = M;
    } else {
        m_start = blockIdx.y;
        if (m_start >= M) return;
        int plen = d_pos[m_start].pad;
        if (plen < 0) return;
        m_end = m_start + (plen > 0 ? plen : 1);
        if (m_end > M) m_end = M;
    }
    if (m_start >= m_end) return;

    int slot = d_pos[m_start].slot;
    float *st_base = ssm_state + ((size_t)slot * 24 + h) * (64 * 128);

    float s_reg[64];
    UNROLL for (int j = 0; j < 64; j += 4) { // 16 bytes at a time: every access of a warp touches 32 cache lines
        const float4 v = load4(st_base + iv * 128 + khalf * 64 + j);
        s_reg[j] = v.x; s_reg[j + 1] = v.y; s_reg[j + 2] = v.z; s_reg[j + 3] = v.w;
    }
    const int zero = (tid & 31) - shfl_xor_i32(tid & 31, 0); // always 0, see k_m5_gdp_rec_prefill

    float neg_exp_a = -expf_exact(a_log[h]);
    float dt_b = dt_bias[h];
    float on_w = bf16_round(o_norm_w[h * 64 + iv]);

    for (int t = m_start; t < m_end; ++t) {
        const float *conv_t = qkv_conv + (size_t)t * 16896;
        const float *db_t   = decay_beta + (size_t)t * 96 + zero;
        // Everything this token needs, asked for at once: one wait for memory instead of one per step
        const float dt_in = load1(db_t + h), q_elem = load1(conv_t + h * 128 + tid);
        const float gate = load1(qkv_gate_raw + (size_t)t * 18432 + 16896 + h * 64 + iv);
        float k_in[3], v_ins[3], b_in[3];
        UNROLL for (int r = 0; r < 3; ++r) {
            k_in[r]  = load1(conv_t + 3072 + (h * 3 + r) * 128 + tid);
            v_ins[r] = load1(conv_t + 12288 + (h * 3 + r) * 64 + iv);
            b_in[r]  = load1(db_t + 24 + h * 3 + r);
        }

        // 1) Exponential decay
        float g = neg_exp_a * softplusf(dt_in + dt_b);
        float eg = expf_exact(g);
        UNROLL for (int j = 0; j < 64; ++j) s_reg[j] *= eg;

        // 2) 3 sequential Householder rank-1 updates (head-major k[24, 3, 128], v[24, 3, 64], beta[24, 3])
        UNROLL for (int r = 0; r < 3; ++r) {
            float kv_elem = k_in[r];
            float ksq = warp_sum(kv_elem * kv_elem);
            if ((tid & 31) == 0) smem_red[tid >> 5] = ksq;
            __syncthreads();
            float k_inv = rsqrtf_exact(smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3] + 1e-6f);
            smem_vec[tid] = kv_elem * k_inv;
            __syncthreads();

            float dot_h = 0.0f;
            UNROLL for (int j = 0; j < 64; ++j) dot_h = fmaf(s_reg[j], smem_vec[khalf * 64 + j], dot_h);
            smem_part[khalf][iv] = dot_h;
            __syncthreads();

            float sk = smem_part[0][iv] + smem_part[1][iv];
            float v_in = v_ins[r];
            float beta = sigm(b_in[r]);
            float v_upd = (v_in - sk) * beta;
            UNROLL for (int j = 0; j < 64; ++j) s_reg[j] = fmaf(v_upd, smem_vec[khalf * 64 + j], s_reg[j]);
            __syncthreads();
        }

        // 3) Readout with L2-normalized q * 128^-0.5
        float qsq = warp_sum(q_elem * q_elem);
        if ((tid & 31) == 0) smem_red[tid >> 5] = qsq;
        __syncthreads();
        float q_scale = rsqrtf_exact(smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3] + 1e-6f) * 0.0883883476f;
        smem_vec[tid] = q_elem * q_scale;
        __syncthreads();

        float out_h = 0.0f;
        UNROLL for (int j = 0; j < 64; ++j) out_h = fmaf(s_reg[j], smem_vec[khalf * 64 + j], out_h);
        smem_part[khalf][iv] = out_h;
        __syncthreads();

        // 4) RMSNormGated(group=64, eps=1e-5, norm_before_gate=False) + MXFP8 quantize (2 blocks of 32 per head!)
        if (khalf == 0) {
            float raw_o = bf16_round(smem_part[0][iv] + smem_part[1][iv]);
            float gated = raw_o * siluf(gate);
            float gsq = warp_sum(gated * gated);
            if ((iv & 31) == 0) smem_red[iv >> 5] = gsq;
        }
        __syncthreads();
        if (khalf == 0) {
            float raw_o = bf16_round(smem_part[0][iv] + smem_part[1][iv]);
            float gated = raw_o * siluf(gate);
            float rms = rsqrtf_exact((smem_red[0] + smem_red[1]) * (1.0f / 64.0f) + 1e-5f);
            float y = bf16_round(gated * rms * on_w);
            smem_out[iv] = y;
            // Warp 0 (iv=0..31) and Warp 1 (iv=32..63) each form an exact 32-element MXFP8 block!
            float amax = warp_max(fabsf(y));
            float inv_s;
            uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
            out_q[(size_t)t * 1536 + h * 64 + iv] = f32_to_e4m3(y * inv_s);
            if ((iv & 31) == 0) out_s[(size_t)t * 48 + h * 2 + (iv >> 5)] = ue;
        }
        __syncthreads();

        if (snap_ssm) {
            float *sp = snap_ssm + ((size_t)t * 24 + h) * (64 * 128);
            UNROLL for (int j = 0; j < 64; j += 4) *(float4 *)(sp + iv * 128 + khalf * 64 + j) = (float4){ s_reg[j], s_reg[j + 1], s_reg[j + 2], s_reg[j + 3] };
        }
    }

    UNROLL for (int j = 0; j < 64; j += 4)
        *(float4 *)(st_base + iv * 128 + khalf * 64 + j) = (float4){ s_reg[j], s_reg[j + 1], s_reg[j + 2], s_reg[j + 3] };
}

// 11a. 2D Parallel Pre-Normalization & Decay/Beta Prep for GDP Prefill (Grid: (24 heads, M), Block: 128 = 4 warps!):
//      Normalizes q[128]*128^-0.5 and k[0..2, 128] in-place inside qkv_conv, and computes eg & beta in-place inside decay_beta!
//      Eliminates all transcendentals & norm reductions from the sequential recurrence loop across all 16 v-tiles!
__global__ void k_m5_gdp_prep_prefill(
    float *qkv_conv, float *decay_beta,
    const float *a_log, const float *dt_bias, int M) {
    int h = blockIdx.x; // 0..23
    int t = blockIdx.y; // 0..M-1
    if (h >= 24 || t >= M) return;
    int tid = threadIdx.x; // 0..127 (4 warps: warp 0 = q, warps 1..3 = k_0, k_1, k_2!)
    int w = tid >> 5;
    int lane = tid & 31;

    float *conv_t = qkv_conv + (size_t)t * 16896;
    float *vec = (w == 0) ? (conv_t + h * 128) : (conv_t + 3072 + (h * 3 + (w - 1)) * 128);
    float4 v4 = *(const float4 *)(vec + lane * 4);
    float sq = warp_sum(fmaf(v4.w, v4.w, fmaf(v4.z, v4.z, fmaf(v4.y, v4.y, v4.x * v4.x))));
    float sc = rsqrtf_exact(sq + 1e-6f);
    if (w == 0) sc *= 0.0883883476f;
    *(float4 *)(vec + lane * 4) = (float4){ v4.x * sc, v4.y * sc, v4.z * sc, v4.w * sc };

    if (tid == 0) {
        float *db_t = decay_beta + (size_t)t * 96;
        float g = -expf_exact(a_log[h]) * softplusf(db_t[h] + dt_bias[h]);
        db_t[h] = expf_exact(g);
        db_t[24 + h * 3 + 0] = sigm(db_t[24 + h * 3 + 0]);
        db_t[24 + h * 3 + 1] = sigm(db_t[24 + h * 3 + 1]);
        db_t[24 + h * 3 + 2] = sigm(db_t[24 + h * 3 + 2]);
    }
}

// 11b. Barrier-Free 4-Row/Warp GDP 3-Householder Prefill Recurrence (seq_mode == 1, M > 8):
//      Grid: (24 heads, 4 v-tiles = 96 CTAs!), Block: 128 threads (4 warps x 4 iv rows/warp = 16 iv rows/CTA!).
//      4x fewer q/k loads & 4x higher ILP with ZERO transcendentals & ZERO barriers!
struct RecIn { float4 k[3], v[3], q; float beta[3], eg; }; // what one lane needs of one token
DEV void rec_load(RecIn &x, const float *qkv_conv, const float *decay_beta, int t, int h, int iv_base, int k0, int zero) {
    const float *conv_t = qkv_conv + (size_t)t * 16896;
    const float *db_t   = decay_beta + (size_t)t * 96 + zero;
    x.eg = load1(db_t + h);
    UNROLL for (int r = 0; r < 3; ++r) {
        x.k[r] = load4(conv_t + 3072 + (h * 3 + r) * 128 + k0);
        x.beta[r] = load1(db_t + 24 + h * 3 + r);
        x.v[r] = load4(conv_t + 12288 + (h * 3 + r) * 64 + iv_base);
    }
    x.q = load4(conv_t + h * 128 + k0);
}

__global__ __launch_bounds__(128, 4) void k_m5_gdp_rec_prefill(
    const float *qkv_conv, const float *decay_beta,
    const float *a_log, const float *dt_bias,
    float *ssm_state, const M5SlotPos *d_pos,
    float *raw_out, int M) {
    (void)a_log; (void)dt_bias;
    int h = blockIdx.x; // 0..23
    int tid = threadIdx.x;
    int w = tid >> 5;   // 0..3
    int lane = tid & 31;// 0..31
    int iv_base = blockIdx.y * 16 + w * 4; // 0..60
    int k0 = lane * 4;

    int slot = d_pos[0].slot;
    float *st_base = ssm_state + (((size_t)slot * 24 + h) * 64 + iv_base) * 128;
    float4 s[4];
    UNROLL for (int u = 0; u < 4; ++u) {
        s[u] = *(const float4 *)(st_base + u * 128 + k0);
    }

    // Tokens come strictly one after the other, and waiting for memory took longer than the arithmetic: load one token ahead
    // Always 0, but the assembler cannot know: it would keep numbers that are equal in all lanes in uniform registers, and wait for each
    // right after its load
    const int zero = lane - shfl_xor_i32(lane, 0);
    RecIn next;
    rec_load(next, qkv_conv, decay_beta, 0, h, iv_base, k0, zero);
    for (int t = 0; t < M; ++t) {
        const RecIn x = next;
        if (t + 1 < M) rec_load(next, qkv_conv, decay_beta, t + 1, h, iv_base, k0, zero);
        const float eg = x.eg;
        UNROLL for (int u = 0; u < 4; ++u) {
            s[u].x *= eg; s[u].y *= eg; s[u].z *= eg; s[u].w *= eg;
        }

        UNROLL for (int r = 0; r < 3; ++r) {
            const float4 kv = x.k[r];
            const float beta = x.beta[r], vp[4] = { x.v[r].x, x.v[r].y, x.v[r].z, x.v[r].w };
            float sk0 = fmaf(s[0].w, kv.w, fmaf(s[0].z, kv.z, fmaf(s[0].y, kv.y, s[0].x * kv.x)));
            float sk1 = fmaf(s[1].w, kv.w, fmaf(s[1].z, kv.z, fmaf(s[1].y, kv.y, s[1].x * kv.x)));
            float sk2 = fmaf(s[2].w, kv.w, fmaf(s[2].z, kv.z, fmaf(s[2].y, kv.y, s[2].x * kv.x)));
            float sk3 = fmaf(s[3].w, kv.w, fmaf(s[3].z, kv.z, fmaf(s[3].y, kv.y, s[3].x * kv.x)));
            warp_sum4(sk0, sk1, sk2, sk3);
            float sk[4] = { sk0, sk1, sk2, sk3 };
            UNROLL for (int u = 0; u < 4; ++u) {
                float v_upd = (vp[u] - sk[u]) * beta;
                s[u].x = fmaf(v_upd, kv.x, s[u].x);
                s[u].y = fmaf(v_upd, kv.y, s[u].y);
                s[u].z = fmaf(v_upd, kv.z, s[u].z);
                s[u].w = fmaf(v_upd, kv.w, s[u].w);
            }
        }

        const float4 qv = x.q;
        float ro0 = fmaf(s[0].w, qv.w, fmaf(s[0].z, qv.z, fmaf(s[0].y, qv.y, s[0].x * qv.x)));
        float ro1 = fmaf(s[1].w, qv.w, fmaf(s[1].z, qv.z, fmaf(s[1].y, qv.y, s[1].x * qv.x)));
        float ro2 = fmaf(s[2].w, qv.w, fmaf(s[2].z, qv.z, fmaf(s[2].y, qv.y, s[2].x * qv.x)));
        float ro3 = fmaf(s[3].w, qv.w, fmaf(s[3].z, qv.z, fmaf(s[3].y, qv.y, s[3].x * qv.x)));
        warp_sum4(ro0, ro1, ro2, ro3);
        if (lane == 0) {
            float *dst = raw_out + (size_t)t * 1536 + h * 64 + iv_base;
            dst[0] = bf16_round(ro0);
            dst[1] = bf16_round(ro1);
            dst[2] = bf16_round(ro2);
            dst[3] = bf16_round(ro3);
        }
    }

    UNROLL for (int u = 0; u < 4; ++u) {
        *(float4 *)(st_base + u * 128 + k0) = s[u];
    }
}

// 11c. Fused GDP RMSNormGated(group=64) + MXFP8 Quantize for Prefill (Grid: (M, 6), Block: 256 = 4 heads/CTA!)
__global__ void k_m5_gdp_gate_q(
    const float *raw_out, const float *qkv_gate_raw, const float *o_norm_w,
    uint8_t *out_q, uint8_t *out_s, int M) {
    int t = blockIdx.x;
    if (t >= M) return;
    int tid = threadIdx.x;
    int h_sub = tid >> 6;          // 0..3 (4 heads per CTA)
    int h = blockIdx.y * 4 + h_sub;// 0..23
    int iv = tid & 63;             // 0..63
    int w_in_h = (tid >> 5) & 1;   // 0 or 1
    int lane = tid & 31;

    __shared__ float smem_gsq[4][2];

    float raw_o = raw_out[(size_t)t * 1536 + h * 64 + iv];
    float gate  = qkv_gate_raw[(size_t)t * 18432 + 16896 + h * 64 + iv];
    float gated = raw_o * siluf(gate);
    float gsq   = warp_sum(gated * gated);
    if (lane == 0) smem_gsq[h_sub][w_in_h] = gsq;
    __syncthreads();

    float rms = rsqrtf_exact((smem_gsq[h_sub][0] + smem_gsq[h_sub][1]) * (1.0f / 64.0f) + 1e-5f);
    float y = bf16_round(gated * rms * bf16_round(o_norm_w[h * 64 + iv]));
    float amax = warp_max(fabsf(y));
    float inv_s;
    uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
    out_q[(size_t)t * 1536 + h * 64 + iv] = f32_to_e4m3(y * inv_s);
    if (lane == 0) out_s[(size_t)t * 48 + h * 2 + w_in_h] = ue;
}

// 12. DSA KV Cache + Indexer Key/Query Prep:
//     - Writes K[256], V[256] into either FP8 cache (512 B + 4 B UE8M0 group-128 scales) or BF16 cache (mtp_layers.0).
//     - Applies LayerNorm(128, eps=1e-6) to indexer wk[128], quantizes to E4M3[128] + UE8M0 k_scale (floor=1e-10).
//     - Quantizes indexer q[4, 128] per-head to E4M3 + UE8M0 q_scale (floor=1e-10) and scales weights_out[4].
__global__ void k_m5_dsa_cache_write(
    const float *qkv_in, const float *idx_q_in, const float *idx_kw_in,
    const float *k_norm_w, const float *k_norm_b,
    uint8_t *kv_fp8, uint8_t *kv_scales, uint16_t *kv_bf16,
    uint8_t *idx_k_fp8, uint8_t *idx_k_scale,
    uint8_t *idx_q_fp8, float *idx_w_out,
    const M5SlotPos *d_pos, int max_ctx, int is_fp8_kv, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..127 (4 warps)
    __shared__ float smem_red[4], smem_sq[4], smem_max[4]; // one per sum: a warp may write the next while another still reads the last

    int slot = d_pos[m].slot;
    int pos  = d_pos[m].pos;
    if (pos < 0 || pos >= max_ctx) return;

    const float *qkv = qkv_in + (size_t)m * 4608;
    const float *k_src = qkv + 4096; // 256
    const float *v_src = qkv + 4352; // 256

    // 1) Write MQA KV cache at (slot, pos)
    size_t row_off = (size_t)slot * max_ctx + pos;
    if (is_fp8_kv) {
        // 4 groups of 128: g=0(K0..127), g=1(K128..255), g=2(V0..127), g=3(V128..255), 1 warp (32 threads x 4) per group!
        int g = tid >> 5, lane = tid & 31;
        const float *src = (g < 2) ? (k_src + g * 128) : (v_src + (g - 2) * 128);
        float v[4];
        float amax = 0.0f;
        UNROLL for (int i = 0; i < 4; ++i) {
            v[i] = bf16_round(src[lane * 4 + i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
        amax = warp_max(amax);
        float inv_s;
        uint8_t ue = ue8m0_from_amax(amax, 1e-10f, inv_s);
        uint8_t *dst = kv_fp8 + row_off * 512 + g * 128 + lane * 4;
        UNROLL for (int i = 0; i < 4; ++i) dst[i] = f32_to_e4m3(v[i] * inv_s);
        if (lane == 0) kv_scales[row_off * 4 + g] = ue;
    } else {
        uint16_t *dst = kv_bf16 + row_off * 512;
        for (int i = tid; i < 256; i += 128) {
            dst[i]       = f32_to_bf16(k_src[i]);
            dst[256 + i] = f32_to_bf16(v_src[i]);
        }
    }

    // 2) Indexer K LayerNorm(128, eps=1e-6) + UE8M0 FP8 cache write (128 threads = 1 elem/thread)
    const float *kw = idx_kw_in + (size_t)m * 132;
    float kv_val = kw[tid];
    float ksum = warp_sum(kv_val);
    if ((tid & 31) == 0) smem_red[tid >> 5] = ksum;
    __syncthreads();
    float kmean = (smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3]) * (1.0f / 128.0f);
    float kc = kv_val - kmean;
    float kvsq = warp_sum(kc * kc);
    if ((tid & 31) == 0) smem_sq[tid >> 5] = kvsq;
    __syncthreads();
    float kinv = rsqrtf_exact((smem_sq[0] + smem_sq[1] + smem_sq[2] + smem_sq[3]) * (1.0f / 128.0f) + 1e-6f);
    float kn = bf16_round(fmaf(kc * kinv, bf16_round(k_norm_w[tid]), bf16_round(k_norm_b[tid])));
    float kamax = warp_max(fabsf(kn));
    if ((tid & 31) == 0) smem_max[tid >> 5] = kamax;
    __syncthreads();
    float kmax_all = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
    float k_inv_s;
    uint8_t k_ue = ue8m0_from_amax(kmax_all, 1e-10f, k_inv_s);
    idx_k_fp8[row_off * 128 + tid] = f32_to_e4m3(kn * k_inv_s);
    if (tid == 0) idx_k_scale[row_off] = k_ue;

    // 3) Indexer Q per-head UE8M0 FP8 quantize (4 heads x 128d, 1 warp = 32 lanes x 4 elems per head!)
    int h = tid >> 5, lane = tid & 31;
    const float *qh = idx_q_in + (size_t)m * 512 + h * 128;
    float qv[4];
    float qamax = 0.0f;
    UNROLL for (int i = 0; i < 4; ++i) {
        qv[i] = qh[lane * 4 + i];
        qamax = fmaxf(qamax, fabsf(qv[i]));
    }
    qamax = warp_max(qamax);
    float q_inv_s;
    uint8_t q_ue = ue8m0_from_amax(qamax, 1e-10f, q_inv_s);
    uint8_t *qdst = idx_q_fp8 + (size_t)m * 512 + h * 128 + lane * 4;
    UNROLL for (int i = 0; i < 4; ++i) qdst[i] = f32_to_e4m3(qv[i] * q_inv_s);
    if (lane == 0) {
        // weights_scale = 128^-0.5 * 4^-0.5 = 1 / 22.627416998f = 0.04419417382f
        idx_w_out[(size_t)m * 4 + h] = kw[128 + h] * ue8m0_to_f32(q_ue) * 0.04419417382f;
    }
}

// 13. DSA Indexer Causal Scoring:
//     score(m, s) = k_scale[s] * sum_{h=0..3} w_out[m, h] * max(0, dot(q_fp8[m, h], k_fp8[s])) for s <= pos
__global__ __launch_bounds__(256, 4) void k_m5_dsa_scores(
    const uint8_t *idx_q_fp8, const float *idx_w_out,
    const uint8_t *idx_k_fp8, const uint8_t *idx_k_scale,
    const M5SlotPos *d_pos, float *scores_out,
    int max_ctx, int score_stride, int M) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = d_pos[m].slot;
    int seq_len = d_pos[m].seq_len;
    if (seq_len <= 2048) return; // Fast path: all s < seq_len are in top-2048!

    __shared__ float smem_q[4][128];
    __shared__ float smem_w[4];

    int tid = threadIdx.x;
    if (tid < 4) smem_w[tid] = idx_w_out[(size_t)m * 4 + tid];
    for (int i = tid; i < 512; i += 256) {
        smem_q[i >> 7][i & 127] = e4m3_to_f32(idx_q_fp8[(size_t)m * 512 + i]);
    }
    __syncthreads();

    // 256 threads = 16 keys per CTA (16 lanes per key, 8 E4M3 elements per lane!)
    int k_grp = tid >> 4;  // 0..15
    int k_lane = tid & 15; // 0..15
    int s = blockIdx.x * 16 + k_grp;
    if (s >= seq_len) return;

    size_t koff = ((size_t)slot * max_ctx + s) * 128 + k_lane * 8;
    uint64_t k8 = *(const uint64_t *)(idx_k_fp8 + koff);
    uint32_t klo = (uint32_t)k8, khi = (uint32_t)(k8 >> 32);
    float kf[8];
    e4m3x2_to_f32x2((uint16_t)(klo & 0xffffu), kf[0], kf[1]);
    e4m3x2_to_f32x2((uint16_t)(klo >> 16),     kf[2], kf[3]);
    e4m3x2_to_f32x2((uint16_t)(khi & 0xffffu), kf[4], kf[5]);
    e4m3x2_to_f32x2((uint16_t)(khi >> 16),     kf[6], kf[7]);

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    int c0 = k_lane * 8;
    UNROLL for (int j = 0; j < 8; ++j) {
        float kv = kf[j];
        d0 = fmaf(smem_q[0][c0 + j], kv, d0);
        d1 = fmaf(smem_q[1][c0 + j], kv, d1);
        d2 = fmaf(smem_q[2][c0 + j], kv, d2);
        d3 = fmaf(smem_q[3][c0 + j], kv, d3);
    }
    UNROLL for (int msk = 8; msk >= 1; msk >>= 1) {
        d0 += shfl_xor_f32(d0, msk);
        d1 += shfl_xor_f32(d1, msk);
        d2 += shfl_xor_f32(d2, msk);
        d3 += shfl_xor_f32(d3, msk);
    }
    if (k_lane == 0) {
        float ks = ue8m0_to_f32(idx_k_scale[(size_t)slot * max_ctx + s]);
        float tot = smem_w[0] * fmaxf(0.0f, d0) + smem_w[1] * fmaxf(0.0f, d1) +
                    smem_w[2] * fmaxf(0.0f, d2) + smem_w[3] * fmaxf(0.0f, d3);
        scores_out[(size_t)m * score_stride + s] = tot * ks;
    }
}

// Convert IEEE-754 float to sortable uint32 (monotonic bijection for non-NaN floats)
DEV uint32_t f32_to_sortable(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

// 14. Exact GPU 4-Pass Radix Top-2048 Selector over scores_out[m, 0..seq_len-1] (runs in < 20 us at 64K!)
__global__ void k_m5_dsa_topk(const float *scores_out, const M5SlotPos *d_pos,
                              int32_t *topk_idx, int score_stride, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int seq_len = d_pos[m].seq_len;
    int32_t *out_row = topk_idx + (size_t)m * 2048;

    if (seq_len <= 2048) {
        for (int i = tid; i < 2048; i += 256) out_row[i] = (i < seq_len) ? i : -1;
        return;
    }

    __shared__ int hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ uint32_t s_gt[8], s_eq[8];

    const float *sc = scores_out + (size_t)m * score_stride;
    if (tid == 0) { s_prefix = 0u; s_rem = 2048; }
    __syncthreads();

    // 4-byte top-down radix select (8 bits per pass = exact 32-bit sortable threshold!)
    for (int pass = 0; pass < 4; ++pass) {
        hist[tid] = 0;
        __syncthreads();

        int shift = 24 - pass * 8;
        uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        uint32_t pref = s_prefix;

        for (int i = tid; i < seq_len; i += 256) {
            uint32_t su = f32_to_sortable(sc[i]);
            if ((su & mask) == pref) {
                uint32_t bucket = (su >> shift) & 0xffu;
                __nvvm_atom_add_gen_i(&hist[bucket], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = hist[b];
                if (c >= rem) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    // Collect in rising order all indices above the threshold and the first `s_rem` equal to it: the attention sums in this order
    uint32_t thresh = s_prefix;
    int ties = s_rem, gt_seen = 0, eq_seen = 0;
    int warp = tid >> 5, lane = tid & 31;
    uint32_t before = (1u << lane) - 1u;
    for (int base = 0; base < seq_len; base += 256) {
        int i = base + tid;
        uint32_t su = (i < seq_len) ? f32_to_sortable(sc[i]) : 0u;
        int gt = i < seq_len && su > thresh, eq = i < seq_len && su == thresh;
        uint32_t bg = ballot(gt), be = ballot(eq);
        if (lane == 0) { s_gt[warp] = bg; s_eq[warp] = be; }
        __syncthreads();
        int g = gt_seen + __builtin_popcount(bg & before), e = eq_seen + __builtin_popcount(be & before);
        UNROLL for (int w = 0; w < 8; ++w) {
            int cg = __builtin_popcount(s_gt[w]), ce = __builtin_popcount(s_eq[w]);
            if (w < warp) { g += cg; e += ce; }
            gt_seen += cg;
            eq_seen += ce;
        }
        if (gt || (eq && e < ties)) {
            int pos = g + (e < ties ? e : ties);
            if (pos < 2048) out_row[pos] = i;
        }
        __syncthreads();
    }
}

// 15. DSA Sparse MQA NoPE Attention (16 Q heads x 1 KV head, head_dim = 256, scale = 0.0625f) + MXFP8 Output Quantize!
//     Grid: (16 Q heads, M), Block: 128 threads (4 warps; each warp processes every 4th key s, 8 dims/lane = 256 dims!)
__global__ __launch_bounds__(128, 4) void k_m5_dsa_mqa(
    const float *qkv_in, const int32_t *topk_idx,
    const uint8_t *kv_fp8, const uint8_t *kv_scales, const uint16_t *kv_bf16,
    const M5SlotPos *d_pos, uint8_t *out_q, uint8_t *out_s,
    int max_ctx, int is_fp8_kv, int M) {
    int h = blockIdx.x; // 0..15
    int m = blockIdx.y; // 0..M-1
    if (m >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..3
    int lane = tid & 31;  // 0..31 (each lane owns 8 contiguous dims: d0 = lane * 8 .. lane * 8 + 7)
    int d0 = lane * 8;

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4][256];

    int slot = d_pos[m].slot;
    int seq_len = d_pos[m].seq_len;
    int L = seq_len < 2048 ? seq_len : 2048;

    const float *q_ptr = qkv_in + (size_t)m * 4608 + h * 256 + d0;
    float q[8];
    UNROLL for (int j = 0; j < 8; ++j) q[j] = bf16_round(q_ptr[j]) * 0.0625f;

    float m_i = -1e30f, l_i = 0.0f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t *idx_row = topk_idx + (size_t)m * 2048;
    size_t slot_base = (size_t)slot * max_ctx;

    for (int t = warp; t < L; t += 4) {
        int s = (seq_len <= 2048) ? t : idx_row[t];
        if (s < 0 || s >= max_ctx) continue;
        size_t r_off = slot_base + s;

        float kf[8], vf[8];
        if (is_fp8_kv) {
            int half_idx = d0 >> 7; // 0 for 0..127, 1 for 128..255
            float ks = ue8m0_to_f32(kv_scales[r_off * 4 + half_idx]);
            float vs = ue8m0_to_f32(kv_scales[r_off * 4 + 2 + half_idx]);
            uint64_t kb8 = *(const uint64_t *)(kv_fp8 + r_off * 512 + d0);
            uint64_t vb8 = *(const uint64_t *)(kv_fp8 + r_off * 512 + 256 + d0);
            uint32_t klo = (uint32_t)kb8, khi = (uint32_t)(kb8 >> 32);
            uint32_t vlo = (uint32_t)vb8, vhi = (uint32_t)(vb8 >> 32);
            e4m3x2_to_f32x2((uint16_t)(klo & 0xffffu), kf[0], kf[1]);
            e4m3x2_to_f32x2((uint16_t)(klo >> 16),     kf[2], kf[3]);
            e4m3x2_to_f32x2((uint16_t)(khi & 0xffffu), kf[4], kf[5]);
            e4m3x2_to_f32x2((uint16_t)(khi >> 16),     kf[6], kf[7]);
            e4m3x2_to_f32x2((uint16_t)(vlo & 0xffffu), vf[0], vf[1]);
            e4m3x2_to_f32x2((uint16_t)(vlo >> 16),     vf[2], vf[3]);
            e4m3x2_to_f32x2((uint16_t)(vhi & 0xffffu), vf[4], vf[5]);
            e4m3x2_to_f32x2((uint16_t)(vhi >> 16),     vf[6], vf[7]);
            UNROLL for (int j = 0; j < 8; ++j) { kf[j] *= ks; vf[j] *= vs; }
        } else {
            const uint16_t *kb = kv_bf16 + r_off * 512 + d0;
            const uint16_t *vb = kv_bf16 + r_off * 512 + 256 + d0;
            UNROLL for (int j = 0; j < 8; ++j) {
                kf[j] = bf16_to_f32(kb[j]);
                vf[j] = bf16_to_f32(vb[j]);
            }
        }

        float dot = 0.0f;
        UNROLL for (int j = 0; j < 8; ++j) dot = fmaf(q[j], kf[j], dot);
        dot = warp_sum(dot);

        float m_new = fmaxf(m_i, dot);
        float alpha = expf_exact(m_i - m_new);
        float p     = expf_exact(dot - m_new);
        l_i = l_i * alpha + p;
        UNROLL for (int j = 0; j < 8; ++j) o[j] = fmaf(p, vf[j], o[j] * alpha);
        m_i = m_new;
    }

    if (lane == 0) { smem_m[warp] = m_i; smem_l[warp] = l_i; }
    UNROLL for (int j = 0; j < 8; ++j) smem_o[warp][d0 + j] = o[j];
    __syncthreads();

    // Combine 4 warps and quantize 256-dim head output into 8 MXFP8 blocks of 32!
    float m_max = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
    float w0 = expf_exact(smem_m[0] - m_max);
    float w1 = expf_exact(smem_m[1] - m_max);
    float w2 = expf_exact(smem_m[2] - m_max);
    float w3 = expf_exact(smem_m[3] - m_max);
    float denom = smem_l[0] * w0 + smem_l[1] * w1 + smem_l[2] * w2 + smem_l[3] * w3;
    float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    // 4 warps quantize 8 blocks of 32 (2 blocks per warp!)
    for (int b = warp; b < 8; b += 4) {
        int col = b * 32 + lane;
        float val = (smem_o[0][col] * w0 + smem_o[1][col] * w1 + smem_o[2][col] * w2 + smem_o[3][col] * w3) * inv_l;
        val = bf16_round(val);
        float amax = warp_max(fabsf(val));
        float inv_s;
        uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
        out_q[(size_t)m * 4096 + h * 256 + col] = f32_to_e4m3(val * inv_s);
        if (lane == 0) out_s[(size_t)m * 128 + h * 8 + b] = ue;
    }
}

// 15b. Native sm_121a BF16 Tensor Core MQA KV-Sharing DSA Sparse Attention for Prefill & High-Batch (M > 8):
//      Grid: (1, M), Block: 128 threads (4 warps x 64 dims/warp; all 16 MQA Q heads share 1 KV fetch on m16n8k16 Tensor Cores!)
__global__ __launch_bounds__(128, 2) void k_m5_dsa_mqa_batch(
    const float *qkv_in, const int32_t *topk_idx,
    const uint8_t *kv_fp8, const uint8_t *kv_scales, const uint16_t *kv_bf16,
    const M5SlotPos *d_pos, uint8_t *out_q, uint8_t *out_s,
    int max_ctx, int is_fp8_kv, int M) {
    int m = blockIdx.y;
    if (m >= M) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..3 (each warp owns 64 head dims: d_base = warp * 64!)
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3
    int d0 = lane * 8;    // 0..248
    int d_base = warp * 64;

    __shared__ __align__(16) union {
        uint16_t kv[32][264];
        uint16_t vt[256][40];
        float    out[16][264];
    } u_smem;
    __shared__ float smem_s[4][16][32];
    __shared__ __align__(16) uint16_t smem_p[16][40];
    __shared__ int smem_valid[32];

    int slot = d_pos[m].slot;
    int seq_len = d_pos[m].seq_len;
    int L = seq_len < 2048 ? seq_len : 2048;

    // 1) Load Q[16, 256] * 0.0625f into persistent Tensor Core registers q_reg[4][4]
    const float *q_base = qkv_in + (size_t)m * 4608;
    for (int idx = tid; idx < 16 * 256; idx += 128) {
        u_smem.kv[idx >> 8][idx & 255] = f32_to_bf16(bf16_round(q_base[idx]) * 0.0625f);
    }
    __syncthreads();

    uint32_t q_reg[4][4];
    UNROLL for (int ks = 0; ks < 4; ++ks) {
        int kb = d_base + ks * 16;
        q_reg[ks][0] = *(const uint32_t *)(&u_smem.kv[g][kb + t * 2]);
        q_reg[ks][1] = *(const uint32_t *)(&u_smem.kv[g + 8][kb + t * 2]);
        q_reg[ks][2] = *(const uint32_t *)(&u_smem.kv[g][kb + t * 2 + 8]);
        q_reg[ks][3] = *(const uint32_t *)(&u_smem.kv[g + 8][kb + t * 2 + 8]);
    }
    __syncthreads();

    float o_acc[8][4];
    UNROLL for (int in_d = 0; in_d < 8; ++in_d)
        UNROLL for (int r = 0; r < 4; ++r) o_acc[in_d][r] = 0.0f;
    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;

    const int32_t *idx_row = topk_idx + (size_t)m * 2048;
    size_t slot_base = (size_t)slot * max_ctx;

    for (int t0 = 0; t0 < L; t0 += 32) {
        int cnt = (L - t0 < 32) ? (L - t0) : 32;
        if (tid < 32) {
            int s = (tid < cnt) ? ((seq_len <= 2048) ? (t0 + tid) : idx_row[t0 + tid]) : -1;
            smem_valid[tid] = (s >= 0 && s < max_ctx) ? s : -1;
        }
        __syncthreads();

        // 2) Load 32 keys K[0..31, 0..255] into u_smem.kv
        for (int jk = warp; jk < 32; jk += 4) {
            int s = smem_valid[jk];
            uint4 zk = {0, 0, 0, 0};
            if (s >= 0) {
                size_t r_off = slot_base + s;
                if (is_fp8_kv) {
                    float ks = ue8m0_to_f32(kv_scales[r_off * 4 + (d0 >> 7)]);
                    uint64_t kb8 = *(const uint64_t *)(kv_fp8 + r_off * 512 + d0);
                    uint32_t klo = (uint32_t)kb8, khi = (uint32_t)(kb8 >> 32);
                    float kf[8];
                    e4m3x2_to_f32x2((uint16_t)(klo & 0xffffu), kf[0], kf[1]);
                    e4m3x2_to_f32x2((uint16_t)(klo >> 16),     kf[2], kf[3]);
                    e4m3x2_to_f32x2((uint16_t)(khi & 0xffffu), kf[4], kf[5]);
                    e4m3x2_to_f32x2((uint16_t)(khi >> 16),     kf[6], kf[7]);
                    uint16_t b0 = f32_to_bf16(kf[0] * ks), b1 = f32_to_bf16(kf[1] * ks);
                    uint16_t b2 = f32_to_bf16(kf[2] * ks), b3 = f32_to_bf16(kf[3] * ks);
                    uint16_t b4 = f32_to_bf16(kf[4] * ks), b5 = f32_to_bf16(kf[5] * ks);
                    uint16_t b6 = f32_to_bf16(kf[6] * ks), b7 = f32_to_bf16(kf[7] * ks);
                    zk = (uint4){ (uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16),
                                  (uint32_t)b4 | ((uint32_t)b5 << 16), (uint32_t)b6 | ((uint32_t)b7 << 16) };
                } else {
                    zk = *(const uint4 *)(kv_bf16 + r_off * 512 + d0);
                }
            }
            *(uint4 *)(&u_smem.kv[jk][d0]) = zk;
        }
        __syncthreads();

        // 3) Tensor Core Q[16, 64] @ K[32, 64]^T -> smem_s[warp][16][32]
        float sp[4][4];
        UNROLL for (int jn = 0; jn < 4; ++jn)
            UNROLL for (int r = 0; r < 4; ++r) sp[jn][r] = 0.0f;
        UNROLL for (int ks = 0; ks < 4; ++ks) {
            int kb = d_base + ks * 16;
            UNROLL for (int jn = 0; jn < 4; ++jn) {
                uint32_t b0 = *(const uint32_t *)(&u_smem.kv[jn * 8 + g][kb + t * 2]);
                uint32_t b1 = *(const uint32_t *)(&u_smem.kv[jn * 8 + g][kb + t * 2 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(sp[jn][0]), "+f"(sp[jn][1]), "+f"(sp[jn][2]), "+f"(sp[jn][3])
                    : "r"(q_reg[ks][0]), "r"(q_reg[ks][1]), "r"(q_reg[ks][2]), "r"(q_reg[ks][3]),
                      "r"(b0), "r"(b1)
                );
            }
        }
        UNROLL for (int jn = 0; jn < 4; ++jn) {
            smem_s[warp][g][jn * 8 + t * 2 + 0]     = sp[jn][0];
            smem_s[warp][g][jn * 8 + t * 2 + 1]     = sp[jn][1];
            smem_s[warp][g + 8][jn * 8 + t * 2 + 0] = sp[jn][2];
            smem_s[warp][g + 8][jn * 8 + t * 2 + 1] = sp[jn][3];
        }
        __syncthreads();

        // 4) Online Softmax across 32 keys (exact 4-lane subgroup reduction via shfl_xor 2 & 1!)
        {
            float sc0[8], sc1[8];
            float rmax0 = -1e30f, rmax1 = -1e30f;
            UNROLL for (int jn = 0; jn < 4; ++jn) {
                int c0 = jn * 8 + t * 2, c1 = c0 + 1;
                int v0 = smem_valid[c0] >= 0, v1 = smem_valid[c1] >= 0;
                sc0[jn * 2 + 0] = v0 ? (smem_s[0][g][c0] + smem_s[1][g][c0] + smem_s[2][g][c0] + smem_s[3][g][c0]) : -1e30f;
                sc0[jn * 2 + 1] = v1 ? (smem_s[0][g][c1] + smem_s[1][g][c1] + smem_s[2][g][c1] + smem_s[3][g][c1]) : -1e30f;
                sc1[jn * 2 + 0] = v0 ? (smem_s[0][g+8][c0] + smem_s[1][g+8][c0] + smem_s[2][g+8][c0] + smem_s[3][g+8][c0]) : -1e30f;
                sc1[jn * 2 + 1] = v1 ? (smem_s[0][g+8][c1] + smem_s[1][g+8][c1] + smem_s[2][g+8][c1] + smem_s[3][g+8][c1]) : -1e30f;
                rmax0 = fmaxf(rmax0, fmaxf(sc0[jn * 2 + 0], sc0[jn * 2 + 1]));
                rmax1 = fmaxf(rmax1, fmaxf(sc1[jn * 2 + 0], sc1[jn * 2 + 1]));
            }
            rmax0 = fmaxf(rmax0, shfl_xor_f32(rmax0, 2)); rmax0 = fmaxf(rmax0, shfl_xor_f32(rmax0, 1));
            rmax1 = fmaxf(rmax1, shfl_xor_f32(rmax1, 2)); rmax1 = fmaxf(rmax1, shfl_xor_f32(rmax1, 1));

            float mn0 = fmaxf(m_i0, rmax0), mn1 = fmaxf(m_i1, rmax1);
            float al0 = expf_exact(m_i0 - mn0), al1 = expf_exact(m_i1 - mn1);
            UNROLL for (int in_d = 0; in_d < 8; ++in_d) {
                o_acc[in_d][0] *= al0; o_acc[in_d][1] *= al0;
                o_acc[in_d][2] *= al1; o_acc[in_d][3] *= al1;
            }

            float ps0 = 0.0f, ps1 = 0.0f;
            UNROLL for (int jn = 0; jn < 4; ++jn) {
                int c0 = jn * 8 + t * 2, c1 = c0 + 1;
                int v0 = smem_valid[c0] >= 0, v1 = smem_valid[c1] >= 0;
                float p00 = v0 ? expf_exact(sc0[jn * 2 + 0] - mn0) : 0.0f;
                float p01 = v1 ? expf_exact(sc0[jn * 2 + 1] - mn0) : 0.0f;
                float p10 = v0 ? expf_exact(sc1[jn * 2 + 0] - mn1) : 0.0f;
                float p11 = v1 ? expf_exact(sc1[jn * 2 + 1] - mn1) : 0.0f;
                ps0 += p00 + p01;
                ps1 += p10 + p11;
                if (warp == 0) {
                    smem_p[g][c0]     = f32_to_bf16(p00); smem_p[g][c1]     = f32_to_bf16(p01);
                    smem_p[g + 8][c0] = f32_to_bf16(p10); smem_p[g + 8][c1] = f32_to_bf16(p11);
                }
            }
            ps0 += shfl_xor_f32(ps0, 2); ps0 += shfl_xor_f32(ps0, 1);
            ps1 += shfl_xor_f32(ps1, 2); ps1 += shfl_xor_f32(ps1, 1);
            l_i0 = l_i0 * al0 + ps0; m_i0 = mn0;
            l_i1 = l_i1 * al1 + ps1; m_i1 = mn1;
        }

        // 5) Load 32 values V[0..31, 0..255] transposed into u_smem.vt[256][40]
        for (int jk = warp; jk < 32; jk += 4) {
            int s = smem_valid[jk];
            if (s >= 0) {
                size_t r_off = slot_base + s;
                if (is_fp8_kv) {
                    float vs = ue8m0_to_f32(kv_scales[r_off * 4 + 2 + (d0 >> 7)]);
                    uint64_t vb8 = *(const uint64_t *)(kv_fp8 + r_off * 512 + 256 + d0);
                    uint32_t vlo = (uint32_t)vb8, vhi = (uint32_t)(vb8 >> 32);
                    float vf[8];
                    e4m3x2_to_f32x2((uint16_t)(vlo & 0xffffu), vf[0], vf[1]);
                    e4m3x2_to_f32x2((uint16_t)(vlo >> 16),     vf[2], vf[3]);
                    e4m3x2_to_f32x2((uint16_t)(vhi & 0xffffu), vf[4], vf[5]);
                    e4m3x2_to_f32x2((uint16_t)(vhi >> 16),     vf[6], vf[7]);
                    UNROLL for (int j = 0; j < 8; ++j) u_smem.vt[d0 + j][jk] = f32_to_bf16(vf[j] * vs);
                } else {
                    const uint16_t *vb = kv_bf16 + r_off * 512 + 256 + d0;
                    UNROLL for (int j = 0; j < 8; ++j) u_smem.vt[d0 + j][jk] = vb[j];
                }
            } else {
                UNROLL for (int j = 0; j < 8; ++j) u_smem.vt[d0 + j][jk] = 0;
            }
        }
        __syncthreads();

        // 6) Tensor Core P[16, 32] @ V[32, 64] -> o_acc[8][4]
        UNROLL for (int ks = 0; ks < 2; ++ks) {
            int kb = ks * 16;
            uint32_t pa0 = *(const uint32_t *)(&smem_p[g][kb + t * 2]);
            uint32_t pa1 = *(const uint32_t *)(&smem_p[g + 8][kb + t * 2]);
            uint32_t pa2 = *(const uint32_t *)(&smem_p[g][kb + t * 2 + 8]);
            uint32_t pa3 = *(const uint32_t *)(&smem_p[g + 8][kb + t * 2 + 8]);
            UNROLL for (int in_d = 0; in_d < 8; ++in_d) {
                int vd = d_base + in_d * 8 + g;
                uint32_t vb0 = *(const uint32_t *)(&u_smem.vt[vd][kb + t * 2]);
                uint32_t vb1 = *(const uint32_t *)(&u_smem.vt[vd][kb + t * 2 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[in_d][0]), "+f"(o_acc[in_d][1]), "+f"(o_acc[in_d][2]), "+f"(o_acc[in_d][3])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
                );
            }
        }
        __syncthreads();
    }

    // 7) Normalize O / l_i -> bf16_round -> MXFP8 block-32 quantize
    float inv0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    float inv1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    UNROLL for (int in_d = 0; in_d < 8; ++in_d) {
        int col = d_base + in_d * 8 + t * 2;
        u_smem.out[g][col + 0]     = bf16_round(o_acc[in_d][0] * inv0);
        u_smem.out[g][col + 1]     = bf16_round(o_acc[in_d][1] * inv0);
        u_smem.out[g + 8][col + 0] = bf16_round(o_acc[in_d][2] * inv1);
        u_smem.out[g + 8][col + 1] = bf16_round(o_acc[in_d][3] * inv1);
    }
    __syncthreads();

    for (int hb = warp; hb < 16 * 8; hb += 4) {
        int h = hb >> 3, b = hb & 7;
        float val = u_smem.out[h][b * 32 + lane];
        float amax = warp_max(fabsf(val));
        float inv_s;
        uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
        out_q[(size_t)m * 4096 + h * 256 + b * 32 + lane] = f32_to_e4m3(val * inv_s);
        if (lane == 0) out_s[(size_t)m * 128 + hb] = ue;
    }
}

// 16. Latent MoE Router (512 experts, score-biased top-10 normalized sigmoid * 3.16f) + Latent MXFP8 Quantize!
__global__ void k_m5_moe_route_quant(
    const float *logits, const float *router_biases, const float *lat_in,
    int32_t *top_ids, float *top_weights,
    uint8_t *lat_q, uint8_t *lat_s, int64_t *routed_out_zero,
    float router_tau, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255 (2 experts per thread)

    __shared__ float s_scores[512];
    __shared__ float s_keys[512];
    __shared__ int   s_win_id[10];
    __shared__ float s_win_sc[10];
    __shared__ float s_best_v[8];
    __shared__ int   s_best_i[8];

    const float *lg = logits + (size_t)m * 512;
    for (int e = tid; e < 512; e += 256) {
        float sc = sigm(lg[e]);
        s_scores[e] = sc;
        s_keys[e] = sc + router_biases[e];
    }
    // Also zero routed_out [M, 768] and quantize lat_in [M, 768] -> MXFP8 (24 blocks of 32!)
    int64_t *ro = routed_out_zero + (size_t)m * 768;
    for (int d = tid; d < 768; d += 256) ro[d] = 0;

    int w = tid >> 5, lane = tid & 31;
    const float *lr = lat_in + (size_t)m * 768;
    for (int b = w; b < 24; b += 8) {
        float val = bf16_round(lr[b * 32 + lane]);
        float amax = warp_max(fabsf(val));
        float inv_s;
        uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
        lat_q[(size_t)m * 768 + b * 32 + lane] = f32_to_e4m3(val * inv_s);
        if (lane == 0) lat_s[(size_t)m * 24 + b] = ue;
    }
    __syncthreads();

    // Select exact top-10 across 512 keys
    UNROLL for (int k = 0; k < 10; ++k) {
        int e0 = tid * 2, e1 = e0 + 1;
        float k0 = s_keys[e0], k1 = s_keys[e1];
        float bv = (k0 >= k1) ? k0 : k1;
        int   bi = (k0 >= k1) ? e0 : e1;
        UNROLL for (int msk = 16; msk >= 1; msk >>= 1) {
            float ov = shfl_xor_f32(bv, msk);
            int   oi = shfl_xor_i32(bi, msk);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_best_v[w] = bv; s_best_i[w] = bi; }
        __syncthreads();
        if (w == 0) {
            bv = (lane < 8) ? s_best_v[lane] : -1e30f;
            bi = (lane < 8) ? s_best_i[lane] : 512;
            UNROLL for (int msk = 4; msk >= 1; msk >>= 1) {
                float ov = shfl_xor_f32(bv, msk);
                int   oi = shfl_xor_i32(bi, msk);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win_id[k] = bi;
                s_win_sc[k] = s_scores[bi];
                s_keys[bi] = -1e30f;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_sc = 0.0f;
        int active_k = 10;
        for (int k = 0; k < 10; ++k) sum_sc += s_win_sc[k];
        if (router_tau > 0.0f && sum_sc > 0.0f) {
            float cum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                cum += s_win_sc[k];
                if (cum >= router_tau * sum_sc) { active_k = k + 1; sum_sc = cum; break; }
            }
        }
        float norm = (sum_sc > 0.0f) ? (3.16f / sum_sc) : 0.0f;
        for (int k = 0; k < 10; ++k) {
            if (k < active_k) {
                top_ids[m * 10 + k] = s_win_id[k];
                top_weights[m * 10 + k] = s_win_sc[k] * norm;
            } else {
                top_ids[m * 10 + k] = -1;
                top_weights[m * 10 + k] = 0.0f;
            }
        }
    }
}

// 17. Build Compact Active Expert Dispatch Table on Device (CUDA-Graph safe: fixed max_active = 512 / M*10!)
__global__ void k_m5_moe_build_dispatch(
    const int32_t *top_ids, const float *top_weights,
    int32_t *exp_counts, int32_t *exp_offsets, int32_t *active_eids, int32_t *d_num_active,
    int32_t *pair_tok, float *pair_w, int M) {
    int tid = threadIdx.x; // 256 threads
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_nact;

    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    if (tid == 0) s_nact = 0;
    __syncthreads();

    int total = M * 10;
    for (int i = tid; i < total; i += 256) {
        int e = top_ids[i];
        if (e >= 0 && e < 512) __nvvm_atom_add_gen_i(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0, na = 0;
        for (int e = 0; e < 512; ++e) {
            int c = s_cnt[e];
            s_off[e] = run;
            s_cur[e] = run;
            exp_counts[e] = c;
            exp_offsets[e] = run;
            if (c > 0) active_eids[na++] = e;
            run += c;
        }
        exp_offsets[512] = run;
        for (int i = na; i < 512; ++i) active_eids[i] = -1;
        *d_num_active = na;
        s_nact = na;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = top_ids[i];
        if (e >= 0 && e < 512) {
            int slot = __nvvm_atom_add_gen_i(&s_cur[e], 1);
            pair_tok[slot] = i / 10;
            pair_w[slot] = top_weights[i];
        }
    }
    (void)s_nact;
}

// 18. High-Occupancy Decode/Parallel Tensor Core Routed Expert W1 (M <= 16, NT = 1 = 8 tokens/tile, 6 CTAs/SM!):
//     Grid: (64 row-tiles of 64 = 4096 rows, max_active_slots), Block: 128 threads (4 warps, 16 rows/warp).
//     BK=128 (+16B padded SMEM = 0 bank conflicts, 8.4 KiB SMEM, ~46 regs -> 6 CTAs/SM = full LPDDR5X latency hiding!)
__global__ __launch_bounds__(128, 6) void k_m5_moe_w1_tc(
    const uint8_t *all_w1_w, const uint8_t *all_w1_s,
    const uint8_t *lat_q, const uint8_t *lat_s,
    const int32_t *active_eids, const int32_t *exp_offsets, const int32_t *exp_counts,
    const int32_t *pair_tok,
    float *interm_f32, uint8_t *interm_q, uint8_t *interm_s, int quant_interm) {
    int a_idx = blockIdx.y;
    int eid = active_eids[a_idx];
    if (eid < 0) return;
    int p_start = exp_offsets[eid];
    int m_cnt   = exp_counts[eid];
    if (m_cnt <= 0) return;

    __shared__ __align__(16) uint8_t smem_w[64][80];
    __shared__ uint8_t smem_ws[64][4];
    __shared__ __align__(16) uint8_t smem_x[8][144];
    __shared__ uint8_t smem_xs[8][4];
    __shared__ float smem_act[8][64];

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..3 -> 16 rows each = 64 rows!
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3
    int row_tile = blockIdx.x * 64;
    int r_lo = warp * 16 + g;
    int r_hi = r_lo + 8;

    const uint8_t *w1_w = all_w1_w + (size_t)eid * (4096 * 384);
    const uint8_t *w1_s = all_w1_s + (size_t)eid * (4096 * 24);

    for (int m0 = 0; m0 < m_cnt; m0 += 8) {
        int mb = (m_cnt - m0 < 8) ? (m_cnt - m0) : 8;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

        // K = 768 = 6 chunks of 128 elements (64 weight bytes/row, +16B SMEM pad = 0 bank conflicts!)
        for (int kc = 0; kc < 6; ++kc) {
            int k0_b  = kc * 64;
            int k0_el = kc * 128;
            int k0_sc = kc * 4;

            for (int idx = tid; idx < 64 * 4; idx += 128) {
                int rw = idx >> 2;
                int cw = (idx & 3) * 16;
                *(uint4 *)(&smem_w[rw][cw]) = *(const uint4 *)(w1_w + (size_t)(row_tile + rw) * 384 + k0_b + cw);
            }
            if (tid < 64) {
                *(uint32_t *)(&smem_ws[tid][0]) = *(const uint32_t *)(w1_s + (size_t)(row_tile + tid) * 24 + k0_sc);
            }

            if (tid < 64) {
                int rx = tid >> 3;
                int cx = (tid & 7) * 16;
                uint4 zx = {0, 0, 0, 0};
                if (rx < mb) zx = *(const uint4 *)(lat_q + (size_t)pair_tok[p_start + m0 + rx] * 768 + k0_el + cx);
                *(uint4 *)(&smem_x[rx][cx]) = zx;
            } else if (tid < 72) {
                int rx = tid - 64;
                *(uint32_t *)(&smem_xs[rx][0]) = (rx < mb)
                    ? *(const uint32_t *)(lat_s + (size_t)pair_tok[p_start + m0 + rx] * 24 + k0_sc)
                    : 0x7f7f7f7fu;
            }
            __syncthreads();

            UNROLL for (int ks = 0; ks < 4; ++ks) {
                int kbw = ks * 16;
                int kbx = ks * 32;
                uint32_t a0 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_lo][kbw + t * 2]));
                uint32_t a1 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_hi][kbw + t * 2]));
                uint32_t a2 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_lo][kbw + t * 2 + 8]));
                uint32_t a3 = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[r_hi][kbw + t * 2 + 8]));
                uint32_t sfa = (t == 0) ? smem_ws[r_lo][ks] : ((t == 1) ? smem_ws[r_hi][ks] : 127u);

                uint32_t b0 = *(const uint32_t *)(&smem_x[g][kbx + t * 4]);
                uint32_t b1 = *(const uint32_t *)(&smem_x[g][kbx + t * 4 + 16]);
                uint32_t sfb = (t == 0) ? smem_xs[g][ks] : 127u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );
            }
            __syncthreads();
        }

        float acc[4] = { acc0, acc1, acc2, acc3 };
        int rows[4] = { g, g, g + 8, g + 8 };
        int cols[4] = { t * 2, t * 2 + 1, t * 2, t * 2 + 1 };
        int do_q = quant_interm && (quant_interm == 2 || m_cnt >= 5);
        int do_f = (!quant_interm || (quant_interm == 1 && m_cnt <= 4)) && (interm_f32 != nullptr);

        UNROLL for (int q = 0; q < 4; ++q) {
            float c = bf16_round(16.0f * tanhf_exact(acc[q] * 0.0625f));
            float y = (c > 0.0f) ? bf16_round(c * c) : 0.0f;
            int tok_i = cols[q];
            int r_local = warp * 16 + rows[q];
            if (tok_i < mb) {
                if (do_q) smem_act[tok_i][r_local] = y;
                if (do_f) interm_f32[(size_t)(p_start + m0 + tok_i) * 4096 + row_tile + r_local] = y;
            }
        }
        if (do_q) {
            __syncthreads();
            for (int r = warp >> 1; r < mb; r += 2) {
                int b_sub = warp & 1;
                float v = smem_act[r][b_sub * 32 + lane];
                float amax = warp_max(fabsf(v));
                float inv_s;
                uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
                size_t p_idx = (size_t)(p_start + m0 + r);
                interm_q[p_idx * 4096 + row_tile + b_sub * 32 + lane] = f32_to_e4m3(v * inv_s);
                if (lane == 0) interm_s[p_idx * 128 + blockIdx.x * 2 + b_sub] = ue;
            }
            __syncthreads();
        }
    }
}

// 18b. Single-Sweep 128-Row x 64-Token Bank-Conflict-Free Prefill Routed Expert W1 (M > 16):
//      Grid: (32 row-tiles of 128 = 4096 rows, max_active_slots), Block: 256 threads (4 row-warps x 32 rows x 2 token-warps x NT=4 = 64 tokens/sweep!).
//      The next tile is loaded while one is computed. Without any arithmetic it takes as long: weights are read at about 110 GB/s here.
__global__ __launch_bounds__(256, 2) void k_m5_moe_w1_prefill_tc(
    const uint8_t *all_w1_w, const uint8_t *all_w1_s,
    const uint8_t *lat_q, const uint8_t *lat_s,
    const int32_t *active_eids, const int32_t *exp_offsets, const int32_t *exp_counts,
    const int32_t *pair_tok,
    float *interm_f32, uint8_t *interm_q, uint8_t *interm_s, int quant_interm) {
    int a_idx = blockIdx.y;
    int eid = active_eids[a_idx];
    if (eid < 0) return;
    int p_start = exp_offsets[eid];
    int m_cnt   = exp_counts[eid];
    if (m_cnt <= 0) return;

    enum { AHEAD = 1 }; // tiles of 64 columns loaded before they are needed: this kernel waits for memory, not for arithmetic
    __shared__ __align__(16) uint8_t smem_w[3][128][80]; // two tiles each: memory delivers 64 bytes at a time
    __shared__ __align__(16) uint8_t smem_ws[3][128][4]; // scales of two tiles each
    __shared__ __align__(16) uint8_t smem_x[AHEAD + 1][64][80];
    __shared__ __align__(16) uint8_t smem_xs[3][64][4];
    __shared__ float smem_act[8][128];

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int w_row = warp & 3;  // 0..3 -> 32 rows each = 128 rows!
    int w_tok = warp >> 2; // 0 or 1 -> 2 token groups of 8 = 16 tokens per `it`!
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_tile = blockIdx.x * 128;

    const uint8_t *w1_w = all_w1_w + (size_t)eid * (4096 * 384);
    const uint8_t *w1_s = all_w1_s + (size_t)eid * (4096 * 24);

    for (int m0 = 0; m0 < m_cnt; m0 += 64) {
        int mb = (m_cnt - m0 < 64) ? (m_cnt - m0) : 64;
        int nt16 = (mb + 15) >> 4;

        float acc[2][4][4];
        UNROLL for (int ir = 0; ir < 2; ++ir)
            UNROLL for (int it = 0; it < 4; ++it)
                UNROLL for (int q = 0; q < 4; ++q) acc[ir][it][q] = 0.0f;

        int rw = tid >> 2, cw = (tid & 3) * 16;
        int rx = tid >> 2, cx = (tid & 3) * 16;
        int xtok = rx < mb ? pair_tok[p_start + m0 + rx] : 0;
        int rs = tid - 128;
        int stok = (rs >= 0 && rs < mb) ? pair_tok[p_start + m0 + rs] : 0;
        for (int kc = -AHEAD; kc < 12; ++kc) {
            if (kc >= 0) {
                cp_wait(0); // all but the AHEAD - 1 newest tiles are there
                __syncthreads();
            }
            int kn = kc + AHEAD;
            if (kn < 12) {
                int sn = kn % (AHEAD + 1);
                if (rx < nt16 * 16) cp16z(&smem_x[sn][rx][cx], lat_q + (size_t)xtok * 768 + kn * 64 + cx, rx < mb ? 16 : 0);
                if (!(kn & 1)) {
                    int qn = (kn >> 1) % 3;
                    UNROLL for (int p = 0; p < 2; ++p)
                        cp16(&smem_w[qn][p * 64 + rw][cw], w1_w + (size_t)(row_tile + p * 64 + rw) * 384 + kn * 32 + cw);
                    if (rs < 0) cp4z(smem_ws[qn][tid], w1_s + (size_t)(row_tile + tid) * 24 + kn * 2, 4);
                    else if (rs < nt16 * 16) cp4z(smem_xs[qn][rs], lat_s + (size_t)stok * 24 + kn * 2, rs < mb ? 4 : 0);
                }
            }
            cp_commit();
            if (kc < 0) continue;

            int sl = kc % (AHEAD + 1), sq = (kc >> 1) % 3, so = (kc & 1) * 2;
            UNROLL for (int ks = 0; ks < 2; ++ks) {
                int kbw = (kc & 1) * 32 + ks * 16;
                int kbx = ks * 32;
                uint32_t a_reg[2][4], sfa[2];
                UNROLL for (int ir = 0; ir < 2; ++ir) {
                    int rl = w_row * 32 + ir * 16 + g, rh = rl + 8;
                    a_reg[ir][0] = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[sq][rl][kbw + t * 2]));
                    a_reg[ir][1] = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[sq][rh][kbw + t * 2]));
                    a_reg[ir][2] = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[sq][rl][kbw + t * 2 + 8]));
                    a_reg[ir][3] = pack4_e2m1_mxf8f6f4(*(const uint16_t *)(&smem_w[sq][rh][kbw + t * 2 + 8]));
                    sfa[ir] = (t == 0) ? smem_ws[sq][rl][so + ks] : ((t == 1) ? smem_ws[sq][rh][so + ks] : 127u);
                }

                UNROLL for (int it = 0; it < 4; ++it) {
                    if (it < nt16) {
                        int rg = it * 16 + w_tok * 8 + g;
                        uint32_t b0 = *(const uint32_t *)(&smem_x[sl][rg][kbx + t * 4]);
                        uint32_t b1 = *(const uint32_t *)(&smem_x[sl][rg][kbx + t * 4 + 16]);
                        uint32_t sfb = (t == 0) ? smem_xs[sq][rg][so + ks] : 127u;
                        UNROLL for (int ir = 0; ir < 2; ++ir) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                                : "+f"(acc[ir][it][0]), "+f"(acc[ir][it][1]), "+f"(acc[ir][it][2]), "+f"(acc[ir][it][3])
                                : "r"(a_reg[ir][0]), "r"(a_reg[ir][1]), "r"(a_reg[ir][2]), "r"(a_reg[ir][3]),
                                  "r"(b0), "r"(b1), "r"(sfa[ir]), "r"(sfb)
                            );
                        }
                    }
                }
            }
        }
        __syncthreads(); // the next 64 tokens start by overwriting the first buffers

        int rows[4] = { g, g, g + 8, g + 8 };
        int cols[4] = { t * 2, t * 2 + 1, t * 2, t * 2 + 1 };
        int do_q = quant_interm && (quant_interm == 2 || m_cnt >= 5);
        int do_f = (!quant_interm || (quant_interm == 1 && m_cnt <= 4)) && (interm_f32 != nullptr);

        UNROLL for (int it = 0; it < 4; ++it) {
            if (it < nt16) {
                UNROLL for (int wt_pass = 0; wt_pass < 2; ++wt_pass) {
                    int sub_m0 = m0 + it * 16 + wt_pass * 8;
                    if (sub_m0 < m0 + mb) {
                        int sub_mb = (m0 + mb - sub_m0 < 8) ? (m0 + mb - sub_m0) : 8;
                        if (w_tok == wt_pass) {
                            UNROLL for (int ir = 0; ir < 2; ++ir) {
                                UNROLL for (int q = 0; q < 4; ++q) {
                                    float c = bf16_round(16.0f * tanhf_exact(acc[ir][it][q] * 0.0625f));
                                    float y = (c > 0.0f) ? bf16_round(c * c) : 0.0f;
                                    int tok_i = cols[q];
                                    int r_local = w_row * 32 + ir * 16 + rows[q];
                                    if (tok_i < sub_mb) {
                                        if (do_q) smem_act[tok_i][r_local] = y;
                                        if (do_f) interm_f32[(size_t)(p_start + sub_m0 + tok_i) * 4096 + row_tile + r_local] = y;
                                    }
                                }
                            }
                        }
                        if (do_q) {
                            __syncthreads();
                            for (int blk_i = warp; blk_i < sub_mb * 4; blk_i += 8) {
                                int r = blk_i >> 2;
                                int b_sub = blk_i & 3;
                                float v = smem_act[r][b_sub * 32 + lane];
                                float amax = warp_max(fabsf(v));
                                float inv_s;
                                uint8_t ue = ue8m0_from_amax(amax, 0.0f, inv_s);
                                size_t p_idx = (size_t)(p_start + sub_m0 + r);
                                interm_q[p_idx * 4096 + row_tile + b_sub * 32 + lane] = f32_to_e4m3(v * inv_s);
                                if (lane == 0) interm_s[p_idx * 128 + blockIdx.x * 4 + b_sub] = ue;
                            }
                            __syncthreads();
                        }
                    }
                }
            }
        }
    }
}

// 19. Activation-Sparse Routed Expert W2 for Decode / MTP Verify (M = 1..4):
//     Exploits ~88% exact clamped-ReLU^2 zeros on lossless kpair-major MXFP4 [2048, 768] + [128, 768] UE8M0 scales!
//     Grid: (8 K-splits of 256 kpairs, max_active_slots), Block: 192 threads (6 warps x 4 rows/thread = all 768 output rows coalesced!)
__global__ __launch_bounds__(192, 4) void k_m5_moe_w2_sparse(
    const uint8_t *all_w2_w, const uint8_t *all_w2_s,
    const float *interm_f32,
    const int32_t *active_eids, const int32_t *exp_offsets, const int32_t *exp_counts,
    const int32_t *pair_tok, const float *pair_w,
    int64_t *routed_out) {
    int ks    = blockIdx.x; // 0..7
    int a_idx = blockIdx.y;
    int eid = active_eids[a_idx];
    if (eid < 0) return;
    int p_start = exp_offsets[eid];
    int m_cnt   = exp_counts[eid];
    if (m_cnt <= 0 || m_cnt > 4) return; // m_cnt > 4 handled by k_m5_moe_w2_tc!

    __shared__ uint16_t s_nz_kp[256];
    __shared__ uint32_t s_nz[8];

    int tid = threadIdx.x; // 0..191
    int warp = tid >> 5, lane = tid & 31;

    int kp_begin = ks * 256;

    // Scan 256 kpairs in this K-split for any non-zero activation across the 1..4 tokens
    for (int w = warp; w < 8; w += 6) {
        int kp = kp_begin + w * 32 + lane;
        int nz = 0;
        for (int m = 0; m < m_cnt; ++m) {
            const float *ar = interm_f32 + (size_t)(p_start + m) * 4096 + kp * 2;
            if (ar[0] != 0.0f || ar[1] != 0.0f) { nz = 1; break; }
        }
        uint32_t bits = ballot(nz);
        if (lane == 0) s_nz[w] = bits;
    }
    __syncthreads();

    // List them in rising order: the order of the sum below must not depend on which thread is first
    int nnz = 0;
    for (int w = 0; w < 8; ++w) {
        uint32_t bits = s_nz[w];
        if (w % 6 == warp && ((bits >> lane) & 1u))
            s_nz_kp[nnz + __builtin_popcount(bits & ((1u << lane) - 1u))] = (uint16_t)(kp_begin + w * 32 + lane);
        nnz += __builtin_popcount(bits);
    }
    if (nnz == 0) return;
    __syncthreads();

    const uint8_t *w2_w = all_w2_w + (size_t)eid * (2048 * 768);
    const uint8_t *w2_s = all_w2_s + (size_t)eid * (128 * 768);

    int r4 = tid * 4; // 4 contiguous output rows [r4 .. r4+3], covering 0..767 across 192 threads!
    float acc[4][4];
    UNROLL for (int m = 0; m < 4; ++m)
        UNROLL for (int j = 0; j < 4; ++j) acc[m][j] = 0.0f;

    int cur_kb = -1;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int idx = 0; idx < nnz; ++idx) {
        int kp = (int)s_nz_kp[idx];
        int kb = kp >> 4;
        if (kb != cur_kb) {
            cur_kb = kb;
            uint32_t s4 = *(const uint32_t *)(w2_s + (size_t)kb * 768 + r4);
            sc[0] = ue8m0_to_f32((uint8_t)(s4 & 0xffu));
            sc[1] = ue8m0_to_f32((uint8_t)((s4 >> 8) & 0xffu));
            sc[2] = ue8m0_to_f32((uint8_t)((s4 >> 16) & 0xffu));
            sc[3] = ue8m0_to_f32((uint8_t)(s4 >> 24));
        }
        uint32_t p4 = *(const uint32_t *)(w2_w + (size_t)kp * 768 + r4);
        float w_ev[4], w_od[4];
        UNROLL for (int j = 0; j < 4; ++j) {
            float f0, f1;
            e2m1x2_to_f32x2((uint8_t)((p4 >> (j * 8)) & 0xffu), f0, f1);
            w_ev[j] = f0 * sc[j];
            w_od[j] = f1 * sc[j];
        }
        UNROLL for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float *ar = interm_f32 + (size_t)(p_start + m) * 4096 + kp * 2;
                float x0 = ar[0], x1 = ar[1];
                UNROLL for (int j = 0; j < 4; ++j) {
                    acc[m][j] = fmaf(w_od[j], x1, fmaf(w_ev[j], x0, acc[m][j]));
                }
            }
        }
    }

    UNROLL for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            int tok = pair_tok[p_start + m];
            float rw = pair_w[p_start + m];
            int64_t *dst = routed_out + (size_t)tok * 768 + r4;
            UNROLL for (int j = 0; j < 4; ++j) {
                add_fixed(dst + j, acc[m][j] * rw);
            }
        }
    }
}

// 20. Single-Sweep 128-Row x 64-Token Bank-Conflict-Free Tensor Core Routed Expert W2 (m_cnt >= 5, or all active experts in prefill!):
//     Grid: (6 row-tiles of 128 = 768 rows, max_active_slots), Block: 256 threads (4 row-warps x 32 rows x 2 token-warps x NT=4 = 64 tokens/sweep!)
//     Exact 128B DRAM cache lines (`smem_w_kp[32][144]`), 2x fewer global `interm_q` reads, zero bank conflicts!
__global__ __launch_bounds__(256, 2) void k_m5_moe_w2_tc(
    const uint8_t *all_w2_w, const uint8_t *all_w2_s,
    const uint8_t *interm_q, const uint8_t *interm_s,
    const int32_t *active_eids, const int32_t *exp_offsets, const int32_t *exp_counts,
    const int32_t *pair_tok, const float *pair_w,
    int64_t *routed_out, int min_mcnt, int max_cnt) {
    int a_idx = blockIdx.y;
    int eid = active_eids[a_idx];
    if (eid < 0) return;
    int p_start = exp_offsets[eid];
    int m_cnt   = exp_counts[eid];
    if (m_cnt < min_mcnt || m_cnt > max_cnt) return;

    enum { AHEAD = 2 }; // as in k_m5_moe_w1_prefill_tc
    __shared__ __align__(16) uint8_t smem_w_kp[AHEAD + 1][32][144];
    __shared__ __align__(16) uint8_t smem_ws[AHEAD + 1][2][128];
    __shared__ __align__(16) uint8_t smem_x[AHEAD + 1][64][80];
    __shared__ __align__(16) uint8_t smem_xs[3][64][4]; // scales of two tiles each

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int w_row = warp & 3;  // 0..3 -> 32 rows each = 128 rows!
    int w_tok = warp >> 2; // 0 or 1 -> 16 tokens per `it`!
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r_tile = blockIdx.x * 128;

    const uint8_t *w2_w = all_w2_w + (size_t)eid * (2048 * 768);
    const uint8_t *w2_s = all_w2_s + (size_t)eid * (128 * 768);

    for (int m0 = 0; m0 < m_cnt; m0 += 64) {
        int mb = (m_cnt - m0 < 64) ? (m_cnt - m0) : 64;
        int nt16 = (mb + 15) >> 4;

        float acc[2][4][4];
        UNROLL for (int ir = 0; ir < 2; ++ir)
            UNROLL for (int it = 0; it < 4; ++it)
                UNROLL for (int q = 0; q < 4; ++q) acc[ir][it][q] = 0.0f;

        int rx = tid >> 2, cx = (tid & 3) * 16;
        int kp_l = tid >> 3, rc_l = (tid & 7) * 16; // 32 pairs of columns, 128 rows
        for (int kc = -AHEAD; kc < 64; ++kc) {
            if (kc >= 0) {
                cp_wait_ahead(kc == 63);
                __syncthreads();
            }
            int kn = kc + AHEAD;
            if (kn < 64) {
                int sn = kn % (AHEAD + 1);
                cp16(&smem_w_kp[sn][kp_l][rc_l], w2_w + (size_t)(kn * 32 + kp_l) * 768 + r_tile + rc_l);
                if (rx < nt16 * 16) cp16z(&smem_x[sn][rx][cx], interm_q + (size_t)(p_start + m0 + rx) * 4096 + kn * 64 + cx, rx < mb ? 16 : 0);
                if (tid < 64) cp4z(&smem_ws[sn][tid >> 5][(tid & 31) * 4], w2_s + (size_t)(kn * 2 + (tid >> 5)) * 768 + r_tile + (tid & 31) * 4, 4);
                else if (!(kn & 1) && tid - 64 < nt16 * 16)
                    cp4z(smem_xs[(kn >> 1) % 3][tid - 64], interm_s + (size_t)(p_start + m0 + tid - 64) * 128 + kn * 2, tid - 64 < mb ? 4 : 0);
            }
            cp_commit();
            if (kc < 0) continue;

            int sl = kc % (AHEAD + 1), sq = (kc >> 1) % 3, so = (kc & 1) * 2;
            UNROLL for (int ks = 0; ks < 2; ++ks) {
                int kp_b = ks * 16;
                int x_off = ks * 32;
                uint32_t a_reg[2][4], sfa[2];
                UNROLL for (int ir = 0; ir < 2; ++ir) {
                    int rl = w_row * 32 + ir * 16 + g, rh = rl + 8;
                    uint16_t u_lo0 = (uint16_t)smem_w_kp[sl][kp_b + t * 2][rl]     | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 1][rl] << 8);
                    uint16_t u_hi0 = (uint16_t)smem_w_kp[sl][kp_b + t * 2][rh]     | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 1][rh] << 8);
                    uint16_t u_lo1 = (uint16_t)smem_w_kp[sl][kp_b + t * 2 + 8][rl] | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 9][rl] << 8);
                    uint16_t u_hi1 = (uint16_t)smem_w_kp[sl][kp_b + t * 2 + 8][rh] | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 9][rh] << 8);
                    a_reg[ir][0] = pack4_e2m1_mxf8f6f4(u_lo0);
                    a_reg[ir][1] = pack4_e2m1_mxf8f6f4(u_hi0);
                    a_reg[ir][2] = pack4_e2m1_mxf8f6f4(u_lo1);
                    a_reg[ir][3] = pack4_e2m1_mxf8f6f4(u_hi1);
                    sfa[ir] = (t == 0) ? smem_ws[sl][ks][rl] : ((t == 1) ? smem_ws[sl][ks][rh] : 127u);
                }

                UNROLL for (int it = 0; it < 4; ++it) {
                    if (it < nt16) {
                        int rg = it * 16 + w_tok * 8 + g;
                        uint32_t b0 = *(const uint32_t *)(&smem_x[sl][rg][x_off + t * 4]);
                        uint32_t b1 = *(const uint32_t *)(&smem_x[sl][rg][x_off + t * 4 + 16]);
                        uint32_t sfb = (t == 0) ? smem_xs[sq][rg][so + ks] : 127u;
                        UNROLL for (int ir = 0; ir < 2; ++ir) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                                : "+f"(acc[ir][it][0]), "+f"(acc[ir][it][1]), "+f"(acc[ir][it][2]), "+f"(acc[ir][it][3])
                                : "r"(a_reg[ir][0]), "r"(a_reg[ir][1]), "r"(a_reg[ir][2]), "r"(a_reg[ir][3]),
                                  "r"(b0), "r"(b1), "r"(sfa[ir]), "r"(sfb)
                            );
                        }
                    }
                }
            }
        }
        __syncthreads(); // the next 64 tokens start by overwriting the first buffers

        int rows[4] = { g, g, g + 8, g + 8 };
        int cols[4] = { t * 2, t * 2 + 1, t * 2, t * 2 + 1 };
        UNROLL for (int it = 0; it < 4; ++it) {
            if (it < nt16) {
                int sub_m0 = m0 + it * 16;
                int sub_mb = (mb - it * 16 < 16) ? (mb - it * 16) : 16;
                UNROLL for (int ir = 0; ir < 2; ++ir) {
                    UNROLL for (int q = 0; q < 4; ++q) {
                        int tok_i = w_tok * 8 + cols[q];
                        if (tok_i < sub_mb) {
                            int tok = pair_tok[p_start + sub_m0 + tok_i];
                            float rw = pair_w[p_start + sub_m0 + tok_i];
                            int out_r = r_tile + w_row * 32 + ir * 16 + rows[q];
                            add_fixed(routed_out + (size_t)tok * 768 + out_r, bf16_round(acc[ir][it][q]) * rw);
                        }
                    }
                }
            }
        }
    }
}

// 20b. The same for experts with more than 64 tokens, 128 at a time. Reading the weights takes most of a round, and every round reads them.
//      512 threads, one block per processor: 4 groups of 32 rows x 4 groups of 8 tokens, 4 times. (The same for W1 was slower than 64 tokens at a time.)
__global__ __launch_bounds__(512, 1) void k_m5_moe_w2_wide(
    const uint8_t *all_w2_w, const uint8_t *all_w2_s,
    const uint8_t *interm_q, const uint8_t *interm_s,
    const int32_t *active_eids, const int32_t *exp_offsets, const int32_t *exp_counts,
    const int32_t *pair_tok, const float *pair_w,
    int64_t *routed_out) {
    int a_idx = blockIdx.y;
    int eid = active_eids[a_idx];
    if (eid < 0) return;
    int p_start = exp_offsets[eid];
    int m_cnt   = exp_counts[eid];
    if (m_cnt <= 64) return; // k_m5_moe_w2_tc

    enum { AHEAD = 2 };
    __shared__ __align__(16) uint8_t smem_w_kp[AHEAD + 1][32][144];
    __shared__ __align__(16) uint8_t smem_ws[AHEAD + 1][2][128];
    __shared__ __align__(16) uint8_t smem_x[AHEAD + 1][128][80];
    __shared__ __align__(16) uint8_t smem_xs[3][128][4]; // scales of two tiles each

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..15
    int w_row = warp & 3;  // 0..3 -> 32 rows each = 128 rows!
    int w_tok = warp >> 2; // 0..3 -> 32 tokens per `it`
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r_tile = blockIdx.x * 128;

    const uint8_t *w2_w = all_w2_w + (size_t)eid * (2048 * 768);
    const uint8_t *w2_s = all_w2_s + (size_t)eid * (128 * 768);

    for (int m0 = 0; m0 < m_cnt; m0 += 128) {
        int mb = (m_cnt - m0 < 128) ? (m_cnt - m0) : 128;
        int nt32 = (mb + 31) >> 5;

        float acc[2][4][4];
        UNROLL for (int ir = 0; ir < 2; ++ir)
            UNROLL for (int it = 0; it < 4; ++it)
                UNROLL for (int q = 0; q < 4; ++q) acc[ir][it][q] = 0.0f;

        int rx = tid >> 2, cx = (tid & 3) * 16;
        int kp_l = tid >> 3, rc_l = (tid & 7) * 16; // 32 pairs of columns, 128 rows
        for (int kc = -AHEAD; kc < 64; ++kc) {
            if (kc >= 0) {
                cp_wait_ahead(kc == 63);
                __syncthreads();
            }
            int kn = kc + AHEAD;
            if (kn < 64) {
                int sn = kn % (AHEAD + 1);
                if (tid < 256) cp16(&smem_w_kp[sn][kp_l][rc_l], w2_w + (size_t)(kn * 32 + kp_l) * 768 + r_tile + rc_l);
                if (rx < nt32 * 32) cp16z(&smem_x[sn][rx][cx], interm_q + (size_t)(p_start + m0 + rx) * 4096 + kn * 64 + cx, rx < mb ? 16 : 0);
                if (tid < 64) cp4z(&smem_ws[sn][tid >> 5][(tid & 31) * 4], w2_s + (size_t)(kn * 2 + (tid >> 5)) * 768 + r_tile + (tid & 31) * 4, 4);
                else if (!(kn & 1) && tid - 64 < nt32 * 32)
                    cp4z(smem_xs[(kn >> 1) % 3][tid - 64], interm_s + (size_t)(p_start + m0 + tid - 64) * 128 + kn * 2, tid - 64 < mb ? 4 : 0);
            }
            cp_commit();
            if (kc < 0) continue;

            int sl = kc % (AHEAD + 1), sq = (kc >> 1) % 3, so = (kc & 1) * 2;
            UNROLL for (int ks = 0; ks < 2; ++ks) {
                int kp_b = ks * 16;
                int x_off = ks * 32;
                uint32_t a_reg[2][4], sfa[2];
                UNROLL for (int ir = 0; ir < 2; ++ir) {
                    int rl = w_row * 32 + ir * 16 + g, rh = rl + 8;
                    uint16_t u_lo0 = (uint16_t)smem_w_kp[sl][kp_b + t * 2][rl]     | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 1][rl] << 8);
                    uint16_t u_hi0 = (uint16_t)smem_w_kp[sl][kp_b + t * 2][rh]     | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 1][rh] << 8);
                    uint16_t u_lo1 = (uint16_t)smem_w_kp[sl][kp_b + t * 2 + 8][rl] | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 9][rl] << 8);
                    uint16_t u_hi1 = (uint16_t)smem_w_kp[sl][kp_b + t * 2 + 8][rh] | ((uint16_t)smem_w_kp[sl][kp_b + t * 2 + 9][rh] << 8);
                    a_reg[ir][0] = pack4_e2m1_mxf8f6f4(u_lo0);
                    a_reg[ir][1] = pack4_e2m1_mxf8f6f4(u_hi0);
                    a_reg[ir][2] = pack4_e2m1_mxf8f6f4(u_lo1);
                    a_reg[ir][3] = pack4_e2m1_mxf8f6f4(u_hi1);
                    sfa[ir] = (t == 0) ? smem_ws[sl][ks][rl] : ((t == 1) ? smem_ws[sl][ks][rh] : 127u);
                }

                UNROLL for (int it = 0; it < 4; ++it) {
                    if (it < nt32) {
                        int rg = it * 32 + w_tok * 8 + g;
                        uint32_t b0 = *(const uint32_t *)(&smem_x[sl][rg][x_off + t * 4]);
                        uint32_t b1 = *(const uint32_t *)(&smem_x[sl][rg][x_off + t * 4 + 16]);
                        uint32_t sfb = (t == 0) ? smem_xs[sq][rg][so + ks] : 127u;
                        UNROLL for (int ir = 0; ir < 2; ++ir) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                                : "+f"(acc[ir][it][0]), "+f"(acc[ir][it][1]), "+f"(acc[ir][it][2]), "+f"(acc[ir][it][3])
                                : "r"(a_reg[ir][0]), "r"(a_reg[ir][1]), "r"(a_reg[ir][2]), "r"(a_reg[ir][3]),
                                  "r"(b0), "r"(b1), "r"(sfa[ir]), "r"(sfb)
                            );
                        }
                    }
                }
            }
        }
        __syncthreads(); // the next round starts by overwriting the first buffers

        int rows[4] = { g, g, g + 8, g + 8 };
        int cols[4] = { t * 2, t * 2 + 1, t * 2, t * 2 + 1 };
        UNROLL for (int it = 0; it < 4; ++it) {
            if (it < nt32) {
                int sub_m0 = m0 + it * 32;
                int sub_mb = (mb - it * 32 < 32) ? (mb - it * 32) : 32;
                UNROLL for (int ir = 0; ir < 2; ++ir) {
                    UNROLL for (int q = 0; q < 4; ++q) {
                        int tok_i = w_tok * 8 + cols[q];
                        if (tok_i < sub_mb) {
                            int tok = pair_tok[p_start + sub_m0 + tok_i];
                            float rw = pair_w[p_start + sub_m0 + tok_i];
                            int out_r = r_tile + w_row * 32 + ir * 16 + rows[q];
                            add_fixed(routed_out + (size_t)tok * 768 + out_r, bf16_round(acc[ir][it][q]) * rw);
                        }
                    }
                }
            }
        }
    }
}

// 21. 2-Bit Group-64 Q2 Screening Head (SDK-free Clang port of screen.cu: 2048 CTAs x 256 threads, M = 1..8)
DEV uint32_t q2_dequant_f16x2(uint32_t pair, uint32_t scale_h2, uint32_t off_h2) {
    uint32_t bits = 0x64006400u | (pair & 3u) | ((pair & 12u) << 14u);
    uint32_t base = 0x64006400u;
    uint32_t code, res;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(code) : "r"(bits), "r"(base));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(res) : "r"(code), "r"(scale_h2), "r"(off_h2));
    return res;
}

DEV uint32_t lo_dup_h2(uint32_t h2) { uint32_t lo = h2 & 0xffffu; return lo | (lo << 16); }
DEV uint32_t hi_dup_h2(uint32_t h2) { uint32_t hi = h2 >> 16;     return hi | (hi << 16); }

__global__ __launch_bounds__(256, 2) void k_m5_q2_screen(
    const float *hidden_f32, const uint32_t *codes, const uint32_t *scales,
    float *approx_logits, int rows) {
    __shared__ __align__(16) uint16_t act[8][520];
    int tid = threadIdx.x, lane = tid & 31;
    int row = lane >> 2, pair = lane & 3;
    int tile = blockIdx.x * 8 + (tid >> 5); // 0..16383 -> 16384 * 16 = 262144 vocab!
    const uint32_t *packed = codes + (size_t)tile * 48 * 64 + lane;
    const uint32_t *params = scales + (size_t)tile * 48 * 16 + row;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    for (int step = 0; step < 6; ++step) {
        for (int item = tid; item < 8 * 512; item += 256) {
            int sample = item >> 9, col = item & 511;
            act[sample][col] = (sample < rows) ? f32_to_f16(hidden_f32[(size_t)sample * 3072 + step * 512 + col]) : 0;
        }
        __syncthreads();

        UNROLL for (int grp = 0; grp < 8; ++grp) {
            int idx = step * 8 + grp;
            uint32_t low  = params[idx * 16];
            uint32_t high = params[idx * 16 + 8];
            uint32_t sc_lo = lo_dup_h2(low),  of_lo = hi_dup_h2(low);
            uint32_t sc_hi = lo_dup_h2(high), of_hi = hi_dup_h2(high);
            UNROLL for (int sub = 0; sub < 2; ++sub) {
                uint32_t word = packed[idx * 64 + sub * 32];
                UNROLL for (int part = 0; part < 2; ++part) {
                    uint32_t bits = word >> (part * 16);
                    uint32_t a0 = q2_dequant_f16x2(bits,       sc_lo, of_lo);
                    uint32_t a1 = q2_dequant_f16x2(bits >> 4,  sc_hi, of_hi);
                    uint32_t a2 = q2_dequant_f16x2(bits >> 8,  sc_lo, of_lo);
                    uint32_t a3 = q2_dequant_f16x2(bits >> 12, sc_hi, of_hi);
                    int col = grp * 64 + sub * 32 + part * 16 + 2 * pair;
                    uint32_t b0 = *(const uint32_t *)(&act[row][col]);
                    uint32_t b1 = *(const uint32_t *)(&act[row][col + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    int tok = tile * 16 + row;
    if (2 * pair < rows) {
        approx_logits[(size_t)(2 * pair) * 262144 + tok]     = acc0;
        approx_logits[(size_t)(2 * pair) * 262144 + tok + 8] = acc2;
    }
    if (2 * pair + 1 < rows) {
        approx_logits[(size_t)(2 * pair + 1) * 262144 + tok]     = acc1;
        approx_logits[(size_t)(2 * pair + 1) * 262144 + tok + 8] = acc3;
    }
}

// 22. Exact Rescore of Q2-Screened Candidates + Exact Greedy Argmax (256 candidates within margin 12.0 of Q2 best!)
//     Pass 1 (`k_m5_q2_candidates`): finds row max & collects up to 2048 candidate token IDs with approx >= best - 11.0f.
//     Pass 2 (`k_m5_rescore_argmax`): computes exact MXFP8 dot product on every candidate and picks exact argmax!
__global__ void k_m5_q2_candidates(const float *approx_logits, int32_t *cand_ids, int32_t *cand_cnt, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float smem_max[8];
    __shared__ float s_best;
    __shared__ int s_cnt;

    const float *row = approx_logits + (size_t)m * 262144;
    float mx = -1e30f;
    // 16 numbers per thread and round: one at a time, waiting for memory took ten times as long as the comparisons
    for (int i = tid * 4; i < 262144; i += 4096) {
        float4 v[4];
        UNROLL for (int u = 0; u < 4; ++u) v[u] = load4(row + i + u * 1024);
        UNROLL for (int u = 0; u < 4; ++u) mx = fmaxf(mx, fmaxf(fmaxf(v[u].x, v[u].y), fmaxf(v[u].z, v[u].w)));
    }
    int w = tid >> 5, lane = tid & 31;
    mx = warp_max(mx);
    if (lane == 0) smem_max[w] = mx;
    __syncthreads();
    if (tid == 0) {
        float b = smem_max[0];
        for (int k = 1; k < 8; ++k) b = fmaxf(b, smem_max[k]);
        s_best = b;
        s_cnt = 0;
    }
    __syncthreads();

    // Take every token within the margin. If that is more than 2048, narrow it: which tokens are left must not depend on which thread is
    // first. At margin 0 (thousands of equal maxima) each thread takes at most 8, and 8 * 256 = 2048 always fit.
    int32_t *out = cand_ids + (size_t)m * 2048;
    for (float margin = 11.0f;; margin = margin > 8.0f ? 7.0f : margin > 0.5f ? margin * 0.5f : 0.0f) {
        float cutoff = s_best - margin;
        int left = margin > 0.0f ? 1024 : 8;
        for (int i = tid * 4; i < 262144 && left > 0; i += 4096) {
            float4 v[4];
            UNROLL for (int u = 0; u < 4; ++u) v[u] = load4(row + i + u * 1024);
            UNROLL for (int u = 0; u < 4; ++u) {
                if (!(fmaxf(fmaxf(v[u].x, v[u].y), fmaxf(v[u].z, v[u].w)) >= cutoff)) continue;
                const float x[4] = { v[u].x, v[u].y, v[u].z, v[u].w };
                for (int j = 0; j < 4; ++j) {
                    if (x[j] >= cutoff && left > 0) {
                        int pos = __nvvm_atom_add_gen_i(&s_cnt, 1);
                        if (pos < 2048) out[pos] = i + u * 1024 + j;
                        --left;
                    }
                }
            }
        }
        __syncthreads();
        int n = s_cnt; // read by all threads before one of them clears it
        __syncthreads();
        if (n <= 2048) break;
        if (tid == 0) s_cnt = 0;
        __syncthreads();
    }
    if (tid == 0) cand_cnt[m] = s_cnt;
}

// 32-CTA-per-row parallel candidate rescore (`Grid = (32, M)`) + 32-way pick -> cuts Q2 LM Head from 5.2ms to 1.2ms!
__global__ void k_m5_rescore_argmax(
    const uint8_t *lm_w, const uint8_t *lm_s, const float *hidden_f32,
    const int32_t *cand_ids, const int32_t *cand_cnt,
    float *part_val, int32_t *part_idx, int M) {
    int p_id = blockIdx.x; // 0..31
    int m    = blockIdx.y; // 0..M-1
    if (m >= M) return;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;

    __shared__ float smem_h[3072];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];

    const float *hr = hidden_f32 + (size_t)m * 3072;
    for (int d = tid; d < 3072; d += 256) smem_h[d] = hr[d];
    __syncthreads();

    int n_cand = cand_cnt[m];
    const int32_t *cids = cand_ids + (size_t)m * 2048;
    float best_v = -1e30f;
    int   best_i = 262144;

    // 32 CTAs x 8 warps = 256 warps evaluate 256 candidates in parallel!
    for (int c = p_id * 8 + warp; c < n_cand; c += 256) {
        int tok = cids[c];
        const uint8_t *wr = lm_w + (size_t)tok * 3072;
        const uint8_t *ws = lm_s + (size_t)tok * 96;
        float dot = 0.0f;
        for (int b = 0; b < 96; ++b) {
            float wv = e4m3_to_f32(wr[b * 32 + lane]) * ue8m0_to_f32(ws[b]);
            dot = fmaf(wv, smem_h[b * 32 + lane], dot);
        }
        dot = warp_sum(dot);
        if (dot > best_v || (dot == best_v && tok < best_i)) {
            best_v = dot;
            best_i = tok;
        }
    }

    if (lane == 0) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? s_wv[lane] : -1e30f;
        int   bi = (lane < 8) ? s_wi[lane] : 262144;
        UNROLL for (int msk = 4; msk >= 1; msk >>= 1) {
            float ov = shfl_xor_f32(bv, msk);
            int   oi = shfl_xor_i32(bi, msk);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_val[m * 32 + p_id] = bv;
            part_idx[m * 32 + p_id] = bi;
        }
    }
}

__global__ void k_m5_rescore_pick(const float *part_val, const int32_t *part_idx, int32_t *out_best_tok, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x; // 0..31
    float bv = part_val[m * 32 + lane];
    int   bi = part_idx[m * 32 + lane];
    UNROLL for (int msk = 16; msk >= 1; msk >>= 1) {
        float ov = shfl_xor_f32(bv, msk);
        int   oi = shfl_xor_i32(bi, msk);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_best_tok[m] = (bi < 262144) ? bi : 0;
}

// 23. Full Exact Argmax over [M, N] float logits (used when full MXFP8 logits are computed!)
__global__ void k_m5_argmax_full(const float *logits, int32_t *out_tok, int N, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];

    const float *row = logits + (size_t)m * N;
    float bv = -1e30f;
    int   bi = 0;
    for (int i = tid; i < N; i += 256) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    UNROLL for (int msk = 16; msk >= 1; msk >>= 1) {
        float ov = shfl_xor_f32(bv, msk);
        int   oi = shfl_xor_i32(bi, msk);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? s_wv[lane] : -1e30f;
        bi = (lane < 8) ? s_wi[lane] : N;
        UNROLL for (int msk = 4; msk >= 1; msk >>= 1) {
            float ov = shfl_xor_f32(bv, msk);
            int   oi = shfl_xor_i32(bi, msk);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_tok[m] = bi;
    }
}

// 24. Fast MTP 40,704-Token Shortlist Draft Head (6.5x less bandwidth than 262K vocab!):
//     Pass 1 (`k_m5_mtp_shortlist_part`): 128 CTAs evaluate 40,704 shortlisted rows of lm_head -> partial max + exp sum!
//     Pass 2 (`k_m5_mtp_shortlist_pick`): reduces 128 partials -> (best_token_id, softmax_prob)!
__global__ __launch_bounds__(256, 3) void k_m5_mtp_shortlist_part(
    const uint8_t *lm_w, const uint8_t *lm_s, const int32_t *shortlist_ids,
    const uint8_t *x_q, const uint8_t *x_s,
    float *part_max_v, int32_t *part_max_id, float *part_lse, int n_short, int M) {
    int m = blockIdx.y;
    if (m >= M) return;
    int tid = threadIdx.x;
    int grp = tid >> 3; // 0..31 rows per step
    int sub = tid & 7;  // 0..7 (16 B per lane = 128 B coalesced!)

    __shared__ float smem_x[3072];
    __shared__ float s_mv[32];
    __shared__ int   s_mi[32];
    __shared__ float s_lse[32];

    const uint8_t *xq = x_q + (size_t)m * 3072;
    const uint8_t *xs = x_s + (size_t)m * 96;
    for (int d = tid; d < 3072; d += 256) smem_x[d] = e4m3_to_f32(xq[d]) * ue8m0_to_f32(xs[d >> 5]);
    __syncthreads();

    float loc_max = -1e30f;
    int   loc_id  = 0;
    float loc_sum = 0.0f;

    int total_steps = (n_short + 31) >> 5;
    for (int st = blockIdx.x; st < total_steps; st += gridDim.x) {
        int s_idx = st * 32 + grp;
        if (s_idx < n_short) {
            int tok = shortlist_ids[s_idx];
            const uint8_t *wr = lm_w + (size_t)tok * 3072;
            const uint8_t *ws = lm_s + (size_t)tok * 96;
            float acc = 0.0f;
            for (int c = sub * 16; c < 3072; c += 128) {
                uint4 w16 = *(const uint4 *)(wr + c);
                float sc = ue8m0_to_f32(ws[c >> 5]);
                uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
                float p = 0.0f;
                UNROLL for (int u = 0; u < 4; ++u) {
                    float f0, f1, f2, f3;
                    e4m3x2_to_f32x2((uint16_t)(words[u] & 0xffffu), f0, f1);
                    e4m3x2_to_f32x2((uint16_t)(words[u] >> 16),     f2, f3);
                    int xc = c + u * 4;
                    p = fmaf(f3, smem_x[xc + 3], fmaf(f2, smem_x[xc + 2], fmaf(f1, smem_x[xc + 1], fmaf(f0, smem_x[xc], p))));
                }
                acc = fmaf(p, sc, acc);
            }
            acc += shfl_xor_f32(acc, 4);
            acc += shfl_xor_f32(acc, 2);
            acc += shfl_xor_f32(acc, 1);
            if (sub == 0) {
                float m_new = fmaxf(loc_max, acc);
                loc_sum = loc_sum * expf_exact(loc_max - m_new) + expf_exact(acc - m_new);
                if (acc > loc_max) loc_id = tok;
                loc_max = m_new;
            }
        }
    }

    if (sub == 0) { s_mv[grp] = loc_max; s_mi[grp] = loc_id; s_lse[grp] = loc_sum; }
    __syncthreads();

    if (tid < 32) {
        float bv = s_mv[tid];
        int   bi = s_mi[tid];
        float bs = s_lse[tid];
        float mx = warp_max(bv);
        float tot_s = warp_sum(bs * expf_exact(bv - mx));
        UNROLL for (int msk = 16; msk >= 1; msk >>= 1) {
            float ov = shfl_xor_f32(bv, msk);
            int   oi = shfl_xor_i32(bi, msk);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tid == 0) {
            int out_i = m * gridDim.x + blockIdx.x;
            part_max_v[out_i]  = bv;
            part_max_id[out_i] = bi;
            part_lse[out_i]    = tot_s;
        }
    }
}

__global__ void k_m5_mtp_shortlist_pick(
    const float *part_max_v, const int32_t *part_max_id, const float *part_lse,
    int32_t *out_tok, float *out_prob, int n_parts, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 128 threads
    int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_v[4], s_s[4];
    __shared__ int   s_i[4];

    float bv = (tid < n_parts) ? part_max_v[m * n_parts + tid] : -1e30f;
    int   bi = (tid < n_parts) ? part_max_id[m * n_parts + tid] : 0;
    float bs = (tid < n_parts) ? part_lse[m * n_parts + tid] : 0.0f;

    float wmx = warp_max(bv);
    float wsm = warp_sum(bs * expf_exact(bv - wmx));
    UNROLL for (int msk = 16; msk >= 1; msk >>= 1) {
        float ov = shfl_xor_f32(bv, msk);
        int   oi = shfl_xor_i32(bi, msk);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; s_s[warp] = wsm; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 4) ? s_v[lane] : -1e30f;
        bi = (lane < 4) ? s_i[lane] : 0;
        bs = (lane < 4) ? s_s[lane] : 0.0f;
        float gmx = fmaxf(fmaxf(s_v[0], s_v[1]), fmaxf(s_v[2], s_v[3]));
        float gsm = warp_sum(bs * expf_exact(bv - gmx));
        UNROLL for (int msk = 2; msk >= 1; msk >>= 1) {
            float ov = shfl_xor_f32(bv, msk);
            int   oi = shfl_xor_i32(bi, msk);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            out_tok[m] = bi;
            if (out_prob) out_prob[m] = (gsm > 0.0f) ? (1.0f / gsm) : 0.0f;
        }
    }
}

// 25. Pixtral Vision Kernels:
//     - k_m5_vit_rope2d: Interleaved 2D RoPE (theta = 10000.0, 16 heads x 128d) on Q and K in wqkv [N_p, 6144]
//     - k_m5_vit_attn: Bidirectional full FlashAttention over N_p patches (16 heads x 128d)
//     - k_m5_vit_swiglu: SiLU(w1) * w3 on [N_p, 12288] -> [N_p, 6144]
//     - k_m5_vit_merge2x2: Channel-major 2x2 spatial gather [N_p, 2048] -> [N_p/4, 8192]
//     - k_m5_vit_gelu: tanh-approximate GELU on [N_m, 3072]
__global__ void k_m5_vit_rope2d(float *wqkv, const int32_t *patch_rc, int N_p) {
    int p = blockIdx.x;
    if (p >= N_p) return;
    int tid = threadIdx.x; // 0..511 -> 16 heads * 64 complex pairs = 1024 pairs
    int r = patch_rc[p * 2 + 0];
    int c = patch_rc[p * 2 + 1];
    float *q_base = wqkv + (size_t)p * 6144;
    float *k_base = q_base + 2048;

    for (int idx = tid; idx < 1024; idx += 256) {
        int h = idx >> 6;
        int m = idx & 63; // 0..31 -> row freq 2*m; 32..63 -> col freq 2*(m-32)+1
        int freq_i = (m < 32) ? (2 * m) : (2 * (m - 32) + 1);
        float coord = (m < 32) ? (float)r : (float)c;
        // theta^(-2*freq_i / 128) = exp(-log(10000) * (2*freq_i / 128))
        float inv_freq = expf_exact(-9.210340372f * ((float)(2 * freq_i) * (1.0f / 128.0f)));
        float ang = coord * inv_freq;
        // Compute sin/cos accurately via standard range reduction
        float j = __builtin_rintf(ang * 0.159154943f); // 1 / (2*pi)
        float a = fmaf(j, -6.283185307f, ang);
        // Reduce a in [-pi, pi] to [-pi/2, pi/2]
        float sign_c = 1.0f;
        if (a > 1.570796327f)  { a = 3.141592654f - a; sign_c = -1.0f; }
        if (a < -1.570796327f) { a = -3.141592654f - a; sign_c = -1.0f; }
        float a2 = a * a;
        float sn = a * fmaf(a2, fmaf(a2, fmaf(a2, -0.0001984127f, 0.0083333333f), -0.1666666667f), 1.0f);
        float cs = sign_c * fmaf(a2, fmaf(a2, fmaf(a2, -0.0013888889f, 0.0416666667f), -0.5f), 1.0f);

        int off = h * 128 + m * 2;
        float qr = q_base[off], qi = q_base[off + 1];
        float kr = k_base[off], ki = k_base[off + 1];
        q_base[off]     = bf16_round(qr * cs - qi * sn);
        q_base[off + 1] = bf16_round(qr * sn + qi * cs);
        k_base[off]     = bf16_round(kr * cs - ki * sn);
        k_base[off + 1] = bf16_round(kr * sn + ki * cs);
    }
}

__global__ __launch_bounds__(128, 4) void k_m5_vit_attn(const float *wqkv, float *attn_out, int N_p) {
    int h = blockIdx.x; // 0..15
    int p = blockIdx.y; // 0..N_p-1
    if (p >= N_p) return;

    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int d0 = lane * 4; // 32 lanes x 4 = 128d!

    __shared__ float smem_m[4], smem_l[4], smem_o[4][128];

    const float *qp = wqkv + (size_t)p * 6144 + h * 128 + d0;
    float q0 = qp[0] * 0.0883883476f, q1 = qp[1] * 0.0883883476f;
    float q2 = qp[2] * 0.0883883476f, q3 = qp[3] * 0.0883883476f;

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int s = warp; s < N_p; s += 4) {
        const float *ks = wqkv + (size_t)s * 6144 + 2048 + h * 128 + d0;
        const float *vs = ks + 2048;
        float dot = fmaf(q3, ks[3], fmaf(q2, ks[2], fmaf(q1, ks[1], q0 * ks[0])));
        dot = warp_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = expf_exact(m_i - m_new);
        float pr    = expf_exact(dot - m_new);
        l_i = l_i * alpha + pr;
        o0 = fmaf(pr, vs[0], o0 * alpha);
        o1 = fmaf(pr, vs[1], o1 * alpha);
        o2 = fmaf(pr, vs[2], o2 * alpha);
        o3 = fmaf(pr, vs[3], o3 * alpha);
        m_i = m_new;
    }

    if (lane == 0) { smem_m[warp] = m_i; smem_l[warp] = l_i; }
    smem_o[warp][d0 + 0] = o0; smem_o[warp][d0 + 1] = o1;
    smem_o[warp][d0 + 2] = o2; smem_o[warp][d0 + 3] = o3;
    __syncthreads();

    if (warp == 0) {
        float mx = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float w0 = expf_exact(smem_m[0] - mx), w1 = expf_exact(smem_m[1] - mx);
        float w2 = expf_exact(smem_m[2] - mx), w3 = expf_exact(smem_m[3] - mx);
        float inv = 1.0f / (smem_l[0] * w0 + smem_l[1] * w1 + smem_l[2] * w2 + smem_l[3] * w3);
        float *dst = attn_out + (size_t)p * 2048 + h * 128 + d0;
        UNROLL for (int j = 0; j < 4; ++j) {
            int c = d0 + j;
            dst[j] = bf16_round((smem_o[0][c] * w0 + smem_o[1][c] * w1 + smem_o[2][c] * w2 + smem_o[3][c] * w3) * inv);
        }
    }
}

__global__ void k_m5_vit_swiglu(const float *w13, float *out, int N_p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N_p * 6144;
    if (idx >= tot) return;
    int r = idx / 6144, c = idx - r * 6144;
    const float *row = w13 + (size_t)r * 12288;
    out[idx] = bf16_round(siluf(row[c]) * row[6144 + c]);
}

// Channel-major 2x2 spatial gather: merged[m, d * 4 + p] = feat[merge_idx[m * 4 + p], d]
__global__ void k_m5_vit_merge2x2(const float *feat, const int32_t *merge_idx, float *merged_out, int N_m) {
    int m = blockIdx.x;
    if (m >= N_m) return;
    int tid = threadIdx.x;
    int p0 = merge_idx[m * 4 + 0], p1 = merge_idx[m * 4 + 1];
    int p2 = merge_idx[m * 4 + 2], p3 = merge_idx[m * 4 + 3];
    float *dst = merged_out + (size_t)m * 8192;
    for (int d = tid; d < 2048; d += 256) {
        dst[d * 4 + 0] = feat[(size_t)p0 * 2048 + d];
        dst[d * 4 + 1] = feat[(size_t)p1 * 2048 + d];
        dst[d * 4 + 2] = feat[(size_t)p2 * 2048 + d];
        dst[d * 4 + 3] = feat[(size_t)p3 * 2048 + d];
    }
}

__global__ void k_m5_vit_gelu(float *x, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) x[idx] = bf16_round(gelu_tanh(x[idx]));
}

} // extern "C"
