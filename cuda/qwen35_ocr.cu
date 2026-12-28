// LightOnOCR-3-4B (Qwen3_5ForConditionalGeneration: 32-layer 3:1 Gated DeltaNet + Full GQA
// Attention + dense SwiGLU, H=2560, I=9216, V=248320) NVFP4 + Hadamard-64 + dp4a/Tensor-Core
// + Lossless W=4 Speculative Verify + Hot-Swappable LoRA CUDA kernels.
// Freestanding Clang NVPTX (--cuda-device-only -nocudainc -nocudalib, sm_90+ PTX 8.0).
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(t, b) __attribute__((launch_bounds(t, b)))
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long size_t;
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));
typedef uint64_t ulonglong2 __attribute__((ext_vector_type(2)));
struct __align__(8) float2 { float x, y; };
struct Idx3 { int x, y, z; };
#define SREG(r) (Idx3{ __nvvm_read_ptx_sreg_##r##_x(), __nvvm_read_ptx_sreg_##r##_y(), __nvvm_read_ptx_sreg_##r##_z() })
#define blockIdx SREG(ctaid)
#define threadIdx SREG(tid)
#define __syncthreads() __nvvm_barrier_sync(0)
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")

DEV float sqrtf_rn(float x) { return __nvvm_sqrt_rn_f(x); }
DEV float fabsf_v(float x) { return __builtin_fabsf(x); }
DEV float rintf_v(float x) { return __builtin_rintf(x); }
DEV float fmaf_v(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
DEV float fmaxf_v(float a, float b) { return __builtin_fmaxf(a, b); }
DEV float fminf_v(float a, float b) { return __builtin_fminf(a, b); }
DEV int min_i(int a, int b) { return a < b ? a : b; }

DEV float expf_v(float x) {
    x = x < -104.f ? -104.f : x > 89.4f ? 89.4f : x;
    float j = rintf_v(x * 1.44269504f);
    j = fminf_v(fmaxf_v(j, -150.f), 129.f);
    float r = fmaf_v(j, -0.693147182f, x);
    r = fmaf_v(j, 1.90465421e-9f, r);
    float p = fmaf_v(fmaf_v(fmaf_v(fmaf_v(fmaf_v(1.38888889e-3f, r, 8.33333333e-3f), r, 4.16666667e-2f), r, 1.66666667e-1f), r, .5f), r, 1.f);
    p = fmaf_v(p, r, 1.f);
    int k = (int)j, a = k >> 1, b = k - a;
    return p * __builtin_bit_cast(float, (a + 127) << 23) * __builtin_bit_cast(float, (b + 127) << 23);
}

DEV float log1pf_v(float x) {
    float u = 1.f + x;
    if (u == 1.f) return x;
    if (u > 1e30f) return __nvvm_lg2_approx_f(u) * 0.693147181f;
    int e = (__builtin_bit_cast(int, u) - 0x3f3504f3) >> 23;
    float m = __builtin_bit_cast(float, __builtin_bit_cast(int, u) - (e << 23));
    float s = (m - 1.f) / (m + 1.f), z = s * s;
    float l = fmaf_v(fmaf_v(fmaf_v(fmaf_v(0.222222222f, z, 0.285714286f), z, 0.4f), z, 0.666666667f), z, 2.f) * s + (float)e * 0.693147181f;
    return l * (x / (u - 1.f));
}

DEV float sigmoid_v(float x) { return 1.f / (1.f + expf_v(-x)); }
DEV float silu_v(float x) { return x / (1.f + expf_v(-x)); }

DEV uint16_t f32_to_bf16(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

DEV float bf16_to_f32(uint16_t u) {
    return __builtin_bit_cast(float, (uint32_t)u << 16);
}

DEV int dp4_ss(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// 4 E2M1 nibbles in low 4 bits of each byte -> 4 signed int8 equal to exact 2 * E2M1 ({0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}).
DEV uint32_t e2m1x4_s8x4(uint32_t n) {
    uint32_t mag = n & 0x07070707u;
    uint32_t lo16 = (mag | (mag >> 4)) & 0x00ff00ffu;
    uint32_t sel = lo16 | (lo16 >> 8);
    uint32_t pos, neg;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0c080604u), "r"(sel));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0xfdfeff00u), "r"(0xf4f8fafcu), "r"(sel));
    uint32_t m = ((n & 0x08080808u) >> 3) * 0xffu;
    return (pos & ~m) | (neg & m);
}

DEV float ue4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 15u, m = b & 7u;
    return e ? (float)(8u + m) * __builtin_bit_cast(float, (e + 117u) << 23) : (float)m * (1.f / 512.f);
}

DEV float warp_sum(float v) {
    UNROLL for (int off = 16; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, v), o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o) : "r"(b), "r"(off));
        v += __builtin_bit_cast(float, o);
    }
    return v;
}

DEV float warp_max(float v) {
    UNROLL for (int off = 16; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, v), o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o) : "r"(b), "r"(off));
        v = fmaxf_v(v, __builtin_bit_cast(float, o));
    }
    return v;
}

// 80-byte quantized INT8 activation group of 64 weights in even/odd E2M1 nibble order (for M <= 4 dp4a).
struct __align__(16) OcrQA {
    uint32_t nb[16];
    float xs;
    float pad[3];
};

// 64-byte quantized FP4 E2M1 + block-16 UE4M3 activation group (for M > 4 native sm_121a OMMA.SF.16864 Tensor Cores).
struct __align__(16) OcrQA4 {
    uint32_t nb[8];
    uint32_t sf;
    float row_s;
    uint32_t pad[6];
};

DEV uint8_t f32_to_ue4m3(float x) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pair) : "f"(x), "f"(0.f));
    uint8_t b = (uint8_t)(pair & 0x7fu);
    return b == 0x7fu ? (uint8_t)0x7eu : b;
}

// Interleaved warp chunk address inside a 2432-byte nvfp4Tile super-tile (after k_ocr_repack_nvfp4).
DEV const uint8_t *ocr_chunk(const uint8_t *b, int r, int c) {
    return b + (r >> 5) * 1024 + c * 512 + (r & 31) * 16;
}

// Zero-CTA-barrier 1-warp (32-lane) orthonormal FWHT-64 (* 0.125f) + OcrQA / OcrQA4 packing!
// Thread `lane` (0..31) holds (v0 = x[lane], v1 = x[lane + 32]) -> (h0 = y[lane], h1 = y[lane + 32]).
DEV void fwht64_1warp(float v0, float v1, int lane, float &h0, float &h1) {
    UNROLL for (int len = 1; len <= 16; len <<= 1) {
        int b0 = __builtin_bit_cast(int, v0), b1 = __builtin_bit_cast(int, v1), p0, p1;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(p0) : "r"(b0), "r"(len));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(p1) : "r"(b1), "r"(len));
        float u0 = __builtin_bit_cast(float, p0);
        float u1 = __builtin_bit_cast(float, p1);
        v0 = (lane & len) ? (u0 - v0) : (v0 + u0);
        v1 = (lane & len) ? (u1 - v1) : (v1 + u1);
    }
    h0 = (v0 + v1) * 0.125f;
    h1 = (v0 - v1) * 0.125f;
}

DEV void pack_qa64_1warp(float h0, float h1, int lane, int8_t *sh_q64, OcrQA *qa_out) {
    float mx = warp_max(fmaxf_v(fabsf_v(h0), fabsf_v(h1)));
    float xs = (mx > 0.f) ? (mx * (1.f / 127.f)) : 1.f;
    float inv = (mx > 0.f) ? (1.f / xs) : 0.f;
    sh_q64[lane] = (int8_t)(int)rintf_v(fminf_v(fmaxf_v(h0 * inv, -127.f), 127.f));
    sh_q64[lane + 32] = (int8_t)(int)rintf_v(fminf_v(fmaxf_v(h1 * inv, -127.f), 127.f));
    asm volatile("bar.warp.sync -1;");
    if (lane < 16) {
        int tt = lane >> 1, o = lane & 1;
        uint32_t w = ((uint32_t)(uint8_t)sh_q64[8 * tt + 0 + o])
                   | ((uint32_t)(uint8_t)sh_q64[8 * tt + 2 + o] << 8)
                   | ((uint32_t)(uint8_t)sh_q64[8 * tt + 4 + o] << 16)
                   | ((uint32_t)(uint8_t)sh_q64[8 * tt + 6 + o] << 24);
        qa_out->nb[lane] = w;
        if (lane == 0) qa_out->xs = xs;
    }
    asm volatile("bar.warp.sync -1;");
}

DEV void pack_qa4_1warp(float h0, float h1, int lane, uint8_t *sh_b64, OcrQA4 *qa4_out) {
    float bm0 = fabsf_v(h0), bm1 = fabsf_v(h1);
    UNROLL for (int off = 8; off > 0; off >>= 1) {
        int b0 = __builtin_bit_cast(int, bm0), b1 = __builtin_bit_cast(int, bm1), o0, o1;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o0) : "r"(b0), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o1) : "r"(b1), "r"(off));
        bm0 = fmaxf_v(bm0, __builtin_bit_cast(float, o0));
        bm1 = fmaxf_v(bm1, __builtin_bit_cast(float, o1));
    }
    int bo0, bo1;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 31, -1;" : "=r"(bo0) : "r"(__builtin_bit_cast(int, bm0)));
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 31, -1;" : "=r"(bo1) : "r"(__builtin_bit_cast(int, bm1)));
    float gmax = fmaxf_v(fmaxf_v(bm0, __builtin_bit_cast(float, bo0)),
                         fmaxf_v(bm1, __builtin_bit_cast(float, bo1)));

    float row_s = (gmax > 0.f) ? (gmax * (1.f / (6.f * 448.f))) : 1.f;
    float inv_row = (gmax > 0.f) ? (1.f / row_s) : 0.f;
    uint8_t sf0 = f32_to_ue4m3((bm0 * inv_row) * (1.f / 6.f));
    uint8_t sf1 = f32_to_ue4m3((bm1 * inv_row) * (1.f / 6.f));
    float eff0 = row_s * ue4m3_to_f32(sf0);
    float eff1 = row_s * ue4m3_to_f32(sf1);
    float sc0 = (eff0 > 0.f) ? (h0 / eff0) : 0.f;
    float sc1 = (eff1 > 0.f) ? (h1 / eff1) : 0.f;

    int odd0, odd1;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 31, -1;" : "=r"(odd0) : "r"(__builtin_bit_cast(int, sc0)));
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 31, -1;" : "=r"(odd1) : "r"(__builtin_bit_cast(int, sc1)));
    if ((lane & 1) == 0) {
        uint16_t b0_out, b1_out;
        asm("{ .reg .b8 b8; cvt.rn.satfinite.e2m1x2.f32 b8, %2, %1; cvt.u16.u8 %0, b8; }"
            : "=h"(b0_out) : "f"(sc0), "f"(__builtin_bit_cast(float, odd0)));
        asm("{ .reg .b8 b8; cvt.rn.satfinite.e2m1x2.f32 b8, %2, %1; cvt.u16.u8 %0, b8; }"
            : "=h"(b1_out) : "f"(sc1), "f"(__builtin_bit_cast(float, odd1)));
        sh_b64[lane >> 1] = (uint8_t)(b0_out & 0xffu);
        sh_b64[16 + (lane >> 1)] = (uint8_t)(b1_out & 0xffu);
    }
    if ((lane & 15) == 0) {
        sh_b64[32 + (lane >> 4)] = sf0;
        sh_b64[34 + (lane >> 4)] = sf1;
    }
    asm volatile("bar.warp.sync -1;");
    if (lane < 8) {
        qa4_out->nb[lane] = ((const uint32_t *)sh_b64)[lane];
        if (lane == 0) {
            qa4_out->sf = *(const uint32_t *)(sh_b64 + 32);
            qa4_out->row_s = row_s;
        }
    }
    asm volatile("bar.warp.sync -1;");
}

struct OcrJob {
    const uint8_t *w;
    float *y;
    int rows;
    int groups;
    int mode; // 0 = store, 1 = residual add
};

struct OcrJobs {
    const OcrQA *q;
    int qstride;
    int n;
    int M;
    int first[4];
    OcrJob j[3];
};

template <int SEG, int NT> DEV void ocr_gemm_dp4a_body(OcrJobs J) {
    __shared__ float sh[SEG][64][NT];
    int b_idx = blockIdx.x;
    int ji = (J.n > 1 && b_idx >= J.first[1]) ? ((J.n > 2 && b_idx >= J.first[2]) ? 2 : 1) : 0;
    const OcrJob job = (ji == 0) ? J.j[0] : ((ji == 1) ? J.j[1] : J.j[2]);
    const int rt = b_idx - ((ji == 0) ? J.first[0] : ((ji == 1) ? J.first[1] : J.first[2]));
    const int r = threadIdx.x & 63, seg = threadIdx.x >> 6;
    const int row = rt * 64 + r;
    const int groups = job.groups;
    int mi[NT];
    float s[NT];
    UNROLL for (int m = 0; m < NT; ++m) {
        s[m] = 0.f;
        mi[m] = min_i(m, J.M - 1) * J.qstride;
    }

    if (row < job.rows) {
        const uint8_t *b0 = job.w + (size_t)rt * groups * 2432u;
        ulonglong2 cur0, cur1, nxt0, nxt1;
        uint32_t cms = 0, nms = 0;
        float cs2 = 0.f, ns2 = 0.f;
        if (seg < groups) {
            const uint8_t *b = b0 + (size_t)seg * 2432u;
            cur0 = *(const ulonglong2 *)ocr_chunk(b, r, 0);
            cur1 = *(const ulonglong2 *)ocr_chunk(b, r, 1);
            cms = ((const uint32_t *)(b + 2048u))[r];
            cs2 = ((const float *)(b + 2304u))[r >> 2];
        }
        for (int g = seg; g < groups; g += SEG) {
            int gn = g + SEG;
            if (gn < groups) {
                const uint8_t *bn = b0 + (size_t)gn * 2432u;
                nxt0 = *(const ulonglong2 *)ocr_chunk(bn, r, 0);
                nxt1 = *(const ulonglong2 *)ocr_chunk(bn, r, 1);
                nms = ((const uint32_t *)(bn + 2048u))[r];
                ns2 = ((const float *)(bn + 2304u))[r >> 2];
            }
            const uint64_t a[4] = { cur0.x, cur0.y, cur1.x, cur1.y };
            const uint32_t ms4 = cms;
            const float s2 = 0.5f * cs2;
            float acc[NT];
            UNROLL for (int m = 0; m < NT; ++m) acc[m] = 0.f;
            UNROLL for (int blk = 0; blk < 4; ++blk) {
                uint32_t v = (uint32_t)a[blk], z = (uint32_t)(a[blk] >> 32);
                uint32_t e0 = e2m1x4_s8x4(v & 0x0f0f0f0fu), o0 = e2m1x4_s8x4((v >> 4) & 0x0f0f0f0fu);
                uint32_t e1 = e2m1x4_s8x4(z & 0x0f0f0f0fu), o1 = e2m1x4_s8x4((z >> 4) & 0x0f0f0f0fu);
                float bsc = ue4m3_to_f32((uint8_t)(ms4 >> (8 * blk)));
                UNROLL for (int m = 0; m < NT; ++m) {
                    uint4 x = *(const uint4 *)(J.q[g + mi[m]].nb + 4 * blk);
                    int d = dp4_ss(o1, x.w, dp4_ss(e1, x.z, dp4_ss(o0, x.y, dp4_ss(e0, x.x, 0))));
                    acc[m] = fmaf_v((float)d, bsc, acc[m]);
                }
            }
            UNROLL for (int m = 0; m < NT; ++m) {
                s[m] = fmaf_v(s2 * J.q[g + mi[m]].xs, acc[m], s[m]);
            }
            cur0 = nxt0; cur1 = nxt1; cms = nms; cs2 = ns2;
        }
    }

    UNROLL for (int m = 0; m < NT; ++m) sh[seg][r][m] = s[m];
    __syncthreads();
    if (seg == 0 && row < job.rows) {
        UNROLL for (int m = 0; m < NT; ++m) {
            if (m < J.M) {
                float tot = 0.f;
                UNROLL for (int k = 0; k < SEG; ++k) tot += sh[k][r][m];
                size_t o = (size_t)m * job.rows + row;
                if (job.mode == 0) job.y[o] = tot;
                else job.y[o] += tot;
            }
        }
    }
}

struct OcrJobs4 {
    const OcrQA4 *q;
    int qstride;
    int n;
    int M;
    int first[4];
    OcrJob j[3];
};

// Native Blackwell sm_121a OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X multi-job prefill GEMM
// (BM = 32 tokens x 64 rows, LA=1 prefetch, bank-conflict-free shB, 8 CTAs/SM = 1024 threads/SM = 32 warps/SM!).
DEV void ocr_gemm_omma64_body(OcrJobs4 J) {
    enum { BM = 32 };
    __shared__ __align__(16) uint32_t shB[BM][12];
    __shared__ uint32_t shSfB[BM];
    __shared__ float shRs[BM];

    const int b_idx = blockIdx.y;
    const int ji = (J.n > 1 && b_idx >= J.first[1]) ? ((J.n > 2 && b_idx >= J.first[2]) ? 2 : 1) : 0;
    const OcrJob job = (ji == 0) ? J.j[0] : ((ji == 1) ? J.j[1] : J.j[2]);
    const int rt = b_idx - ((ji == 0) ? J.first[0] : ((ji == 1) ? J.first[1] : J.first[2]));
    const int m_base = blockIdx.x * BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int row0 = warp * 16 + r_sub, row1 = row0 + 8;
    const int sfa_row = warp * 16 + r_sub + 8 * (lane & 1);
    const int groups = job.groups;

    float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
    float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
    float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
    float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;

    const uint8_t *b0 = job.w + (size_t)rt * groups * 2432u;
    uint32_t a0 = ((const uint32_t *)ocr_chunk(b0, row0, 0))[t_sub];
    uint32_t a2 = ((const uint32_t *)ocr_chunk(b0, row0, 1))[t_sub];
    uint32_t a1 = ((const uint32_t *)ocr_chunk(b0, row1, 0))[t_sub];
    uint32_t a3 = ((const uint32_t *)ocr_chunk(b0, row1, 1))[t_sub];
    uint32_t sfa = ((const uint32_t *)(b0 + 2048u))[sfa_row];
    float ws0 = ((const float *)(b0 + 2304u))[row0 >> 2];
    float ws1 = ((const float *)(b0 + 2304u))[row1 >> 2];

    for (int g = 0; g < groups; ++g) {
        if (tid < BM * 2) {
            int tm = tid >> 1, half = tid & 1, gm = m_base + tm;
            if (gm < J.M) {
                const OcrQA4 *qp = J.q + (size_t)gm * J.qstride + g;
                *(uint4 *)(shB[tm] + 4 * half) = *(const uint4 *)(qp->nb + 4 * half);
                if (half == 0) { shSfB[tm] = qp->sf; shRs[tm] = qp->row_s; }
            } else {
                uint4 z4; z4.x = 0; z4.y = 0; z4.z = 0; z4.w = 0;
                *(uint4 *)(shB[tm] + 4 * half) = z4;
                if (half == 0) { shSfB[tm] = 0; shRs[tm] = 0.f; }
            }
        }
        uint32_t na0 = 0, na1 = 0, na2 = 0, na3 = 0, nsfa = 0;
        float nws0 = 0.f, nws1 = 0.f;
        if (g + 1 < groups) {
            const uint8_t *bn = b0 + (size_t)(g + 1) * 2432u;
            na0 = ((const uint32_t *)ocr_chunk(bn, row0, 0))[t_sub];
            na2 = ((const uint32_t *)ocr_chunk(bn, row0, 1))[t_sub];
            na1 = ((const uint32_t *)ocr_chunk(bn, row1, 0))[t_sub];
            na3 = ((const uint32_t *)ocr_chunk(bn, row1, 1))[t_sub];
            nsfa = ((const uint32_t *)(bn + 2048u))[sfa_row];
            nws0 = ((const float *)(bn + 2304u))[row0 >> 2];
            nws1 = ((const float *)(bn + 2304u))[row1 >> 2];
        }
        __syncthreads();

        #define LOCR_OMMA32_TILE(MT, A0, A1, A2, A3) do { \
            int bn_i = (MT) * 8 + r_sub; \
            uint32_t qb0 = shB[bn_i][t_sub], qb1 = shB[bn_i][4 + t_sub], sfb = shSfB[bn_i]; \
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f; \
            asm volatile( \
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 " \
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};" \
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) \
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0), "r"(qb1), \
                  "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), \
                  "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)); \
            int c0 = (MT) * 8 + 2 * t_sub; \
            float rs0 = shRs[c0], rs1 = shRs[c0 + 1]; \
            (A0) = fmaf_v(ws0 * rs0, d0, (A0)); \
            (A1) = fmaf_v(ws0 * rs1, d1, (A1)); \
            (A2) = fmaf_v(ws1 * rs0, d2, (A2)); \
            (A3) = fmaf_v(ws1 * rs1, d3, (A3)); \
        } while (0)
        LOCR_OMMA32_TILE(0, acc00, acc01, acc02, acc03);
        LOCR_OMMA32_TILE(1, acc10, acc11, acc12, acc13);
        LOCR_OMMA32_TILE(2, acc20, acc21, acc22, acc23);
        LOCR_OMMA32_TILE(3, acc30, acc31, acc32, acc33);
        #undef LOCR_OMMA32_TILE

        a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa; ws0 = nws0; ws1 = nws1;
        __syncthreads();
    }

    const float acc[4][4] = {
        {acc00, acc01, acc02, acc03},
        {acc10, acc11, acc12, acc13},
        {acc20, acc21, acc22, acc23},
        {acc30, acc31, acc32, acc33}
    };
    int gr0 = rt * 64 + row0, gr1 = rt * 64 + row1;
    UNROLL for (int mt = 0; mt < 4; ++mt) {
        int gm0 = m_base + mt * 8 + 2 * t_sub, gm1 = gm0 + 1;
        if (gr0 < job.rows) {
            if (gm0 < J.M) { size_t o = (size_t)gm0 * job.rows + gr0; if (job.mode == 0) job.y[o] = acc[mt][0]; else job.y[o] += acc[mt][0]; }
            if (gm1 < J.M) { size_t o = (size_t)gm1 * job.rows + gr0; if (job.mode == 0) job.y[o] = acc[mt][1]; else job.y[o] += acc[mt][1]; }
        }
        if (gr1 < job.rows) {
            if (gm0 < J.M) { size_t o = (size_t)gm0 * job.rows + gr1; if (job.mode == 0) job.y[o] = acc[mt][2]; else job.y[o] += acc[mt][2]; }
            if (gm1 < J.M) { size_t o = (size_t)gm1 * job.rows + gr1; if (job.mode == 0) job.y[o] = acc[mt][3]; else job.y[o] += acc[mt][3]; }
        }
    }
}

// Native Blackwell sm_121a Split-K (SEG = 8, 32 rows x 8 tokens/CTA, 512 threads, <= 64 regs = 2 CTAs/SM = 1024 threads/SM, 0 spills!)
// OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X 8-node tree decode GEMM (zero K-loop CTA barriers!).
DEV void ocr_gemm_omma8_s8_body(OcrJobs4 J) {
    __shared__ float sh_out[8][32][9];
    const int h_idx = blockIdx.x;
    const int b_idx = h_idx >> 1;
    const int half_r = (h_idx & 1) * 32;
    const int ji = (J.n > 1 && b_idx >= J.first[1]) ? ((J.n > 2 && b_idx >= J.first[2]) ? 2 : 1) : 0;
    const OcrJob job = (ji == 0) ? J.j[0] : ((ji == 1) ? J.j[1] : J.j[2]);
    const int rt = b_idx - ((ji == 0) ? J.first[0] : ((ji == 1) ? J.first[1] : J.first[2]));
    const int tid = threadIdx.x;
    const int seg = tid >> 6, ltid = tid & 63;
    const int warp = ltid >> 5, lane = ltid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int lrow0 = warp * 16 + r_sub, lrow1 = lrow0 + 8;
    const int row0 = half_r + lrow0, row1 = half_r + lrow1;
    const int sfa_row = half_r + warp * 16 + r_sub + 8 * (lane & 1);
    const int groups = job.groups;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const uint8_t *b0 = job.w + (size_t)rt * groups * 2432u;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, sfa = 0;
    float ws0 = 0.f, ws1 = 0.f;
    if (seg < groups) {
        const uint8_t *b = b0 + (size_t)seg * 2432u;
        a0 = ((const uint32_t *)ocr_chunk(b, row0, 0))[t_sub];
        a2 = ((const uint32_t *)ocr_chunk(b, row0, 1))[t_sub];
        a1 = ((const uint32_t *)ocr_chunk(b, row1, 0))[t_sub];
        a3 = ((const uint32_t *)ocr_chunk(b, row1, 1))[t_sub];
        sfa = ((const uint32_t *)(b + 2048u))[sfa_row];
        ws0 = ((const float *)(b + 2304u))[row0 >> 2];
        ws1 = ((const float *)(b + 2304u))[row1 >> 2];
    }

    for (int g = seg; g < groups; g += 8) {
        uint32_t na0 = 0, na1 = 0, na2 = 0, na3 = 0, nsfa = 0;
        float nws0 = 0.f, nws1 = 0.f;
        int gn = g + 8;
        if (gn < groups) {
            const uint8_t *bn = b0 + (size_t)gn * 2432u;
            na0 = ((const uint32_t *)ocr_chunk(bn, row0, 0))[t_sub];
            na2 = ((const uint32_t *)ocr_chunk(bn, row0, 1))[t_sub];
            na1 = ((const uint32_t *)ocr_chunk(bn, row1, 0))[t_sub];
            na3 = ((const uint32_t *)ocr_chunk(bn, row1, 1))[t_sub];
            nsfa = ((const uint32_t *)(bn + 2048u))[sfa_row];
            nws0 = ((const float *)(bn + 2304u))[row0 >> 2];
            nws1 = ((const float *)(bn + 2304u))[row1 >> 2];
        }
        uint32_t qb0 = 0, qb1 = 0, sfb = 0;
        float my_rs = 0.f;
        if (r_sub < J.M) {
            const OcrQA4 *qp = J.q + (size_t)r_sub * J.qstride + g;
            qb0 = qp->nb[t_sub]; qb1 = qp->nb[4 + t_sub]; sfb = qp->sf; my_rs = qp->row_s;
        }
        int b_rs = __builtin_bit_cast(int, my_rs), b_rs0, b_rs1;
        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, -1;" : "=r"(b_rs0) : "r"(b_rs), "r"(8 * t_sub));
        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, -1;" : "=r"(b_rs1) : "r"(b_rs), "r"(8 * t_sub + 4));
        float rs0 = __builtin_bit_cast(float, b_rs0), rs1 = __builtin_bit_cast(float, b_rs1);
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0), "r"(qb1),
              "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
              "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
        );
        acc0 = fmaf_v(ws0 * rs0, d0, acc0);
        acc1 = fmaf_v(ws0 * rs1, d1, acc1);
        acc2 = fmaf_v(ws1 * rs0, d2, acc2);
        acc3 = fmaf_v(ws1 * rs1, d3, acc3);

        a0 = na0; a1 = na1; a2 = na2; a3 = na3; sfa = nsfa; ws0 = nws0; ws1 = nws1;
    }

    int c0 = 2 * t_sub, c1 = c0 + 1;
    sh_out[seg][lrow0][c0] = acc0;
    sh_out[seg][lrow0][c1] = acc1;
    sh_out[seg][lrow1][c0] = acc2;
    sh_out[seg][lrow1][c1] = acc3;
    __syncthreads();

    if (tid < 256) {
        int lr = tid >> 3, m = tid & 7;
        int grw = rt * 64 + half_r + lr;
        if (grw < job.rows && m < J.M) {
            float tot = (sh_out[0][lr][m] + sh_out[1][lr][m]) + (sh_out[2][lr][m] + sh_out[3][lr][m])
                      + (sh_out[4][lr][m] + sh_out[5][lr][m]) + (sh_out[6][lr][m] + sh_out[7][lr][m]);
            size_t o = (size_t)m * job.rows + grw;
            if (job.mode == 0) job.y[o] = tot;
            else job.y[o] += tot;
        }
    }
}

extern "C" {

// 0. Repack nvfp4Tile super-tiles once at load time into 512B warp-coalesced chunk order.
// Grid: (num_tiles, 1, 1), Block: 64.
__global__ void k_ocr_repack_nvfp4(uint8_t *w, uint64_t total_tiles) {
    uint64_t tile = (uint64_t)blockIdx.y * 60000ull + (uint64_t)blockIdx.x;
    if (tile >= total_tiles) return;
    int r = threadIdx.x;
    uint8_t *b = w + tile * 2432ull;
    uint32_t a[8];
    UNROLL for (int i = 0; i < 8; ++i) a[i] = ((const uint32_t *)(b + r * 32))[i];
    __syncthreads();
    UNROLL for (int i = 0; i < 8; ++i) {
        uint8_t *dst = (uint8_t *)ocr_chunk(b, r, i >> 2) + (i & 3) * 4;
        *(uint32_t *)dst = a[i];
    }
}

// 1. Token embedding lookup (INT8 + F32 row scale) with GPU-direct multimodal visual override on token 248056.
__global__ void k_ocr_embed(
    const int8_t *embed_q, const float *embed_sc, const int *tok_ids,
    const float *vis_rows, int vis_offset, float *out_f32, int M, int H
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H, d = idx - m * H;
    int tid = tok_ids[m];
    if (vis_rows && tid == 248056) {
        out_f32[idx] = vis_rows[(size_t)(m + vis_offset) * H + d];
    } else {
        out_f32[idx] = (float)embed_q[(size_t)tid * H + d] * embed_sc[tid];
    }
}

// 2. Fused Qwen3_5RMSNorm ((1.0 + w) * x * rsqrt(mean(x^2) + eps)) + zero-CTA-barrier 1-warp FWHT-64 (* 0.125f)
// + optional OcrQA INT8 quantization (for M <= 4 dp4a) and/or OcrQA4 FP4 quantization (for M > 4 OMMA.SF.16864).
// Grid: (M, 1, 1), Block: 512 (16 warps = 16 groups of 64 per pass = 3 zero-barrier passes across H = 2560!).
__global__ __launch_bounds__(512, 2) void k_ocr_rmsnorm_p1_fwht64(
    const float *x, const float *w,
    float *y_raw_f32, OcrQA *qa_out, OcrQA4 *qa4_out,
    int dim, float eps
) {
    __shared__ float sm[16];
    __shared__ float sv[2560];
    __shared__ __align__(16) int8_t sh_q[16][64];
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *xm = x + (size_t)m * dim;
    float ss = 0.f;
    for (int i = tid; i < dim; i += 512) ss = fmaf_v(xm[i], xm[i], ss);
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 16) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s / (float)dim + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < dim; i += 512) {
        float v = xm[i] * inv * (1.f + w[i]);
        sv[i] = v;
        if (y_raw_f32) y_raw_f32[(size_t)m * dim + i] = v;
    }
    __syncthreads();

    const int n_groups = dim >> 6;
    for (int g = warp; g < n_groups; g += 16) {
        const float *gp = sv + g * 64;
        float h0, h1;
        fwht64_1warp(gp[lane], gp[lane + 32], lane, h0, h1);
        if (qa_out) {
            pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_out + (size_t)m * n_groups + g);
        }
        if (qa4_out) {
            pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_out + (size_t)m * n_groups + g);
        }
    }
}

// 3. Zero-CTA-barrier 8-warp Orthonormal FWHT-64 (* 0.125f) + optional OcrQA and/or OcrQA4 output.
// Grid: (((cols / 64) + 7) / 8, M, 1), Block: 256 (8 warps = 8 groups of 64 per CTA!).
__global__ void k_ocr_fwht64(
    const float *x, OcrQA *qa_out, OcrQA4 *qa4_out, int cols
) {
    __shared__ __align__(16) int8_t sh_q[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cg = blockIdx.x * 8 + warp, m = blockIdx.y;
    const int n_groups = cols >> 6;
    if (cg >= n_groups) return;
    const size_t o = (size_t)m * cols + cg * 64 + lane;
    float h0, h1;
    fwht64_1warp(x[o], x[o + 32], lane, h0, h1);
    if (qa_out) {
        pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_out + (size_t)m * n_groups + cg);
    }
    if (qa4_out) {
        pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_out + (size_t)m * n_groups + cg);
    }
}

// 4. Fused SwiGLU (silu(gate) * up) + zero-CTA-barrier 8-warp FWHT-64 (* 0.125f) + optional OcrQA and/or OcrQA4 output.
// Grid: (((cols / 64) + 7) / 8, M, 1), Block: 256 (8 warps = 8 groups of 64 per CTA!).
__global__ void k_ocr_swiglu_fwht64(
    const float *gate, const float *up,
    float *raw_f32, OcrQA *qa_out, OcrQA4 *qa4_out, int cols
) {
    __shared__ __align__(16) int8_t sh_q[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cg = blockIdx.x * 8 + warp, m = blockIdx.y;
    const int n_groups = cols >> 6;
    if (cg >= n_groups) return;
    const size_t o0 = (size_t)m * cols + cg * 64 + lane, o1 = o0 + 32;
    float v0 = silu_v(gate[o0]) * up[o0];
    float v1 = silu_v(gate[o1]) * up[o1];
    if (raw_f32) { raw_f32[o0] = v0; raw_f32[o1] = v1; }
    float h0, h1;
    fwht64_1warp(v0, v1, lane, h0, h1);
    if (qa_out) {
        pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_out + (size_t)m * n_groups + cg);
    }
    if (qa4_out) {
        pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_out + (size_t)m * n_groups + cg);
    }
}

// 5. Native Blackwell sm_121a OMMA.SF.16864 multi-job prefill GEMM (BM = 32, 128 threads, 8 CTAs/SM = 1024 threads/SM = 32 warps/SM!).
__global__ __launch_bounds__(128, 8) void k_ocr_gemm_omma64(OcrJobs4 J) {
    ocr_gemm_omma64_body(J);
}

// 6a. Hardware dp4a.s32.s32 + 512B warp-coalesced + LA=1 prefetched multi-matrix GEMV (M = 1, 256 threads = 4 segments x 64 rows).
__global__ __launch_bounds__(256, 3) void k_ocr_gemm_dp4a_1(OcrJobs J) {
    ocr_gemm_dp4a_body<4, 1>(J);
}

// 6b. Hardware dp4a.s32.s32 + 512B warp-coalesced + LA=1 prefetched 8-segment GEMV (M = 1, 512 threads for high-K / <= 160 CTA matrices).
__global__ __launch_bounds__(512, 2) void k_ocr_gemm_dp4a_8_1(OcrJobs J) {
    ocr_gemm_dp4a_body<8, 1>(J);
}

// 6c. Hardware dp4a.s32.s32 + 512B warp-coalesced + LA=1 prefetched 2-token GEMM (M = 2, 256 threads, 3 CTAs/SM).
__global__ __launch_bounds__(256, 3) void k_ocr_gemm_dp4a_2(OcrJobs J) {
    ocr_gemm_dp4a_body<4, 2>(J);
}

// 6d. Hardware dp4a.s32.s32 + 512B warp-coalesced + LA=1 prefetched multi-token batch verify (M = 3..4, 256 threads, 3 CTAs/SM).
__global__ __launch_bounds__(256, 3) void k_ocr_gemm_dp4a_4(OcrJobs J) {
    ocr_gemm_dp4a_body<4, 4>(J);
}

// 6e. Native Blackwell sm_121a Split-K (SEG=8, 32 rows/CTA, 512 threads) OMMA.SF.16864 8-node tree batch verify (M <= 8, 2 CTAs/SM, 0 spills!).
__global__ __launch_bounds__(512, 2) void k_ocr_gemm_omma8_s4(OcrJobs4 J) {
    ocr_gemm_omma8_s8_body(J);
}

// 7. Fused GDN (in_proj_a [32, 2560], in_proj_b [32, 2560]) BF16 projection for M >= 1 tokens.
__global__ void k_ocr_gdn_ab_bf16(
    const float *x_raw, const uint16_t *Wa, const uint16_t *Wb,
    float *ya, float *yb, int K
) {
    const int which = blockIdx.x, m = blockIdx.y;
    const int tid = threadIdx.x, row = tid >> 3, seg = tid & 7;
    const float *xm = x_raw + (size_t)m * K;
    const uint16_t *wr = (which == 0 ? Wa : Wb) + (size_t)row * K;
    float acc = 0.f;
    for (int c = seg * 8; c < K; c += 64) {
        uint64_t p0 = *(const uint64_t *)(wr + c);
        uint64_t p1 = *(const uint64_t *)(wr + c + 4);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p0 & 0xFFFFu)), xm[c], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p0 >> 16) & 0xFFFFu)), xm[c + 1], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p0 >> 32) & 0xFFFFu)), xm[c + 2], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p0 >> 48)), xm[c + 3], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p1 & 0xFFFFu)), xm[c + 4], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p1 >> 16) & 0xFFFFu)), xm[c + 5], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p1 >> 32) & 0xFFFFu)), xm[c + 6], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p1 >> 48)), xm[c + 7], acc);
    }
    UNROLL for (int off = 4; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, acc), o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o) : "r"(b), "r"(off));
        acc += __builtin_bit_cast(float, o);
    }
    if (seg == 0) {
        if (which == 0) ya[m * 32 + row] = acc;
        else yb[m * 32 + row] = acc;
    }
}

// 8. Qwen3_5GatedDeltaNet step with optional 3-slot intermediate state snapshots (for O(1) lossless W=4 speculative rollback!).
// When snap_base != NULL and M <= 4, for each m < M - 1 (m in 0..2), writes (conv_hist_after_m, rec_state_after_m)
// into snap_base + m * snap_total_stride + layer_gdn_offset!
// Grid: (32, 1, 1), Block: 512.
__global__ __launch_bounds__(512, 1) void k_ocr_gdn_step(
    const float *qkv_in, const float *conv_w, const float *a_in, const float *b_in, const float *z_in,
    const float *alog, const float *dt_bias, const float *norm_w,
    float *conv_hist, uint16_t *rec_state,
    uint8_t *snap_base, size_t snap_stride, size_t layer_hist_off, size_t layer_rec_off,
    float *out, int M, const int *d_ng_mode
) {
    __shared__ float q[2][128], k[2][128], vv[2][128], qk_ss[2][2][4];
    __shared__ float part_s[4][128], part_o[4][128], o_ss_sh[4];
    const int hv = blockIdx.x, hk = hv >> 1;
    const int j = threadIdx.x & 127, sg = threadIdx.x >> 7;

    float r[32];
    uint16_t *rj = rec_state + ((size_t)(hv * 4 + sg) * 32u) * 128u + j;
    UNROLL for (int i = 0; i < 32; ++i) r[i] = bf16_to_f32(rj[i * 128]);

    const float nea = -expf_v(alog[hv]), db = dt_bias[hv];

    // Hybrid MTP + N-gram Depth-3 8-node speculative tree modes (0 = pure MTP, 1 = 0->2->5->7, 2 = 0->1->5->7):
    static const int8_t k_par8_m[3][8] = {
        { -1,  0,  0,  1,  1,  1,  3,  3 },
        { -1,  0,  0,  1,  1,  2,  3,  5 },
        { -1,  0,  0,  1,  1,  1,  3,  5 }
    };
    static const int8_t k_c0_8_m[3][8] = {
        { -3, -2, -2, -1, -1, -1,  0,  0 },
        { -3, -2, -2, -1, -1, -1,  0,  0 },
        { -3, -2, -2, -1, -1, -1,  0,  0 }
    };
    static const int8_t k_c1_8_m[3][8] = {
        { -2, -1, -1,  0,  0,  0,  1,  1 },
        { -2, -1, -1,  0,  0,  0,  1,  2 },
        { -2, -1, -1,  0,  0,  0,  1,  1 }
    };
    const bool tree8 = (snap_base != nullptr && M == 8);
    int ngm = (tree8 && d_ng_mode) ? (*d_ng_mode) : 0;
    if (ngm < 0 || ngm > 2) ngm = 0;
    const int8_t *k_par8 = k_par8_m[ngm];
    const int8_t *k_c0_8 = k_c0_8_m[ngm];
    const int8_t *k_c1_8 = k_c1_8_m[ngm];

    for (int m = 0; m < M; ++m) {
        const int buf = m & 1;
        if (tree8 && m > 0) {
            int par = (int)k_par8[m];
            if (par != m - 1) {
                const uint16_t *sr = (const uint16_t *)(snap_base + (size_t)par * snap_stride + layer_rec_off)
                                   + ((size_t)(hv * 4 + sg) * 32u) * 128u + j;
                UNROLL for (int i = 0; i < 32; ++i) r[i] = bf16_to_f32(sr[i * 128]);
            }
        }
        float s_conv = 0.f;
        if (sg < 3) {
            int ch = (sg == 0 ? hk * 128 : sg == 1 ? (2048 + hk * 128) : (4096 + hv * 128)) + j;
            if (tree8) {
                int o0 = (int)k_c0_8[m], o1 = (int)k_c1_8[m], o2 = (int)k_par8[m];
                float x0 = (o0 < 0) ? conv_hist[(size_t)(o0 + 3) * 8192 + ch] : qkv_in[(size_t)o0 * 8192 + ch];
                float x1 = (o1 < 0) ? conv_hist[(size_t)(o1 + 3) * 8192 + ch] : qkv_in[(size_t)o1 * 8192 + ch];
                float x2 = (o2 < 0) ? conv_hist[(size_t)(o2 + 3) * 8192 + ch] : qkv_in[(size_t)o2 * 8192 + ch];
                float x3 = qkv_in[(size_t)m * 8192 + ch];
                s_conv = fmaf_v(x0, conv_w[ch * 4 + 0], s_conv);
                s_conv = fmaf_v(x1, conv_w[ch * 4 + 1], s_conv);
                s_conv = fmaf_v(x2, conv_w[ch * 4 + 2], s_conv);
                s_conv = fmaf_v(x3, conv_w[ch * 4 + 3], s_conv);
            } else {
                UNROLL for (int t = 0; t < 4; ++t) {
                    int o = m - 3 + t;
                    float xv = (o < 0) ? conv_hist[(size_t)(o + 3) * 8192 + ch] : qkv_in[(size_t)o * 8192 + ch];
                    s_conv = fmaf_v(xv, conv_w[ch * 4 + t], s_conv);
                }
            }
            s_conv = silu_v(s_conv);
            if (sg == 0) q[buf][j] = s_conv;
            else if (sg == 1) k[buf][j] = s_conv;
            else vv[buf][j] = s_conv;
        }
        float w_sq = (sg < 2) ? warp_sum(s_conv * s_conv) : 0.f;
        if (sg < 2 && (j & 31) == 0) qk_ss[buf][sg][j >> 5] = w_sq;
        __syncthreads();

        const float q_ss = qk_ss[buf][0][0] + qk_ss[buf][0][1] + qk_ss[buf][0][2] + qk_ss[buf][0][3];
        const float k_ss = qk_ss[buf][1][0] + qk_ss[buf][1][1] + qk_ss[buf][1][2] + qk_ss[buf][1][3];
        const float iq = (1.f / sqrtf_rn(128.f)) / sqrtf_rn(q_ss + 1e-6f);
        const float ik = 1.f / sqrtf_rn(k_ss + 1e-6f);
        const float beta = sigmoid_v(b_in[m * 32 + hv]);
        const float ax = a_in[m * 32 + hv] + db;
        const float sp = (ax > 20.f) ? ax : (ax < -20.f ? expf_v(ax) : log1pf_v(expf_v(ax)));
        const float decay = expf_v(nea * sp);

        float s = 0.f;
        UNROLL for (int i = 0; i < 32; ++i) {
            r[i] *= decay;
            s = fmaf_v(r[i], k[buf][sg * 32 + i] * ik, s);
        }
        part_s[sg][j] = s;
        __syncthreads();

        const float d = (vv[buf][j] - (part_s[0][j] + part_s[1][j] + part_s[2][j] + part_s[3][j])) * beta;
        float o = 0.f;
        UNROLL for (int i = 0; i < 32; ++i) {
            r[i] = fmaf_v(k[buf][sg * 32 + i] * ik, d, r[i]);
            o = fmaf_v(r[i], q[buf][sg * 32 + i] * iq, o);
        }
        part_o[sg][j] = o;
        __syncthreads();

        if (sg == 0) {
            float oj = part_o[0][j] + part_o[1][j] + part_o[2][j] + part_o[3][j];
            float o_wsq = warp_sum(oj * oj);
            if ((j & 31) == 0) o_ss_sh[j >> 5] = o_wsq;
            asm volatile("bar.sync 1, 128;");
            float o_ss = o_ss_sh[0] + o_ss_sh[1] + o_ss_sh[2] + o_ss_sh[3];
            float zv = z_in[((size_t)m * 32 + hv) * 128 + j];
            out[((size_t)m * 32 + hv) * 128 + j] = oj / sqrtf_rn(o_ss * (1.f / 128.f) + 1e-6f) * norm_w[j] * silu_v(zv);
        }

        if (snap_base && (tree8 ? (m < 8 && m != 6) : (m < M - 1 && m < 3))) {
            uint8_t *sb = snap_base + (size_t)m * snap_stride;
            uint16_t *s_rec = (uint16_t *)(sb + layer_rec_off) + ((size_t)(hv * 4 + sg) * 32u) * 128u + j;
            UNROLL for (int i = 0; i < 32; ++i) s_rec[i * 128] = f32_to_bf16(r[i]);
            if (sg == 2 || ((hv & 1) == 0 && sg < 2)) {
                int ch = (sg == 0 ? hk * 128 : sg == 1 ? (2048 + hk * 128) : (4096 + hv * 128)) + j;
                float *s_hist = (float *)(sb + layer_hist_off);
                if (tree8) {
                    int o1 = (int)k_c1_8[m], o2 = (int)k_par8[m];
                    s_hist[0 * 8192 + ch] = (o1 < 0) ? conv_hist[(size_t)(o1 + 3) * 8192 + ch] : qkv_in[(size_t)o1 * 8192 + ch];
                    s_hist[1 * 8192 + ch] = (o2 < 0) ? conv_hist[(size_t)(o2 + 3) * 8192 + ch] : qkv_in[(size_t)o2 * 8192 + ch];
                    s_hist[2 * 8192 + ch] = qkv_in[(size_t)m * 8192 + ch];
                } else {
                    UNROLL for (int t = 0; t < 3; ++t) {
                        int ho = m - 2 + t;
                        s_hist[(size_t)t * 8192 + ch] = (ho < 0) ? conv_hist[(size_t)(ho + 3) * 8192 + ch] : qkv_in[(size_t)ho * 8192 + ch];
                    }
                }
            }
        } else if (tree8 && m == 6) {
            // Write top-1 greedy chain end-node (0->1->3->6) directly into live d_gdn_state so 4-token accepts skip restore!
            UNROLL for (int i = 0; i < 32; ++i) rj[i * 128] = f32_to_bf16(r[i]);
            if (sg == 2 || ((hv & 1) == 0 && sg < 2)) {
                int ch = (sg == 0 ? hk * 128 : sg == 1 ? (2048 + hk * 128) : (4096 + hv * 128)) + j;
                conv_hist[0 * 8192 + ch] = qkv_in[1 * 8192 + ch];
                conv_hist[1 * 8192 + ch] = qkv_in[3 * 8192 + ch];
                conv_hist[2 * 8192 + ch] = qkv_in[6 * 8192 + ch];
            }
        }
    }

    if (!tree8) {
        UNROLL for (int i = 0; i < 32; ++i) rj[i * 128] = f32_to_bf16(r[i]);
        if (sg == 2 || ((hv & 1) == 0 && sg < 2)) {
            int ch = (sg == 0 ? hk * 128 : sg == 1 ? (2048 + hk * 128) : (4096 + hv * 128)) + j;
            float h0, h1, h2;
            if (M == 1) {
                h0 = conv_hist[1 * 8192 + ch];
                h1 = conv_hist[2 * 8192 + ch];
                h2 = qkv_in[ch];
            } else if (M == 2) {
                h0 = conv_hist[2 * 8192 + ch];
                h1 = qkv_in[0 * 8192 + ch];
                h2 = qkv_in[1 * 8192 + ch];
            } else {
                h0 = qkv_in[(size_t)(M - 3) * 8192 + ch];
                h1 = qkv_in[(size_t)(M - 2) * 8192 + ch];
                h2 = qkv_in[(size_t)(M - 1) * 8192 + ch];
            }
            conv_hist[0 * 8192 + ch] = h0;
            conv_hist[1 * 8192 + ch] = h1;
            conv_hist[2 * 8192 + ch] = h2;
        }
    }
}

// 8b. Parallel 24-layer GDN speculative snapshot restore (FP32 conv_hist + BF16 rec_state, 26.25 MiB read + 26.25 MiB write!).
// Grid: (32, 24, 1), Block: 512.
__global__ void k_ocr_gdn_restore_snap(uint8_t *gdn_state, const uint8_t *snap_slot) {
    size_t idx = ((size_t)blockIdx.y * 32u + (size_t)blockIdx.x) * 512u + (size_t)threadIdx.x;
    size_t stride = 24u * 32u * 512u;
    uint4 *dst = (uint4 *)gdn_state;
    const uint4 *src = (const uint4 *)snap_slot;
    for (size_t i = idx; i < 1720320u; i += stride) {
        dst[i] = src[i];
    }
}

// 8c. Bit-identical parallel prefill GDN stage 1: causal 4-tap conv1d + silu + L2 norm over all (64, M) blocks!
// Grid: (64, M, 1), Block: 128.
__global__ void k_ocr_gdn_conv_prefill(
    const float *qkv_in, const float *conv_w, const float *conv_hist,
    float *qk_scaled, float *vv_out
) {
    __shared__ float ss_sh[4];
    const int blk = blockIdx.x, m = blockIdx.y, j = threadIdx.x;
    const int ch = blk * 128 + j;
    float s_conv = 0.f;
    UNROLL for (int t = 0; t < 4; ++t) {
        int o = m - 3 + t;
        float xv = (o < 0) ? conv_hist[(size_t)(o + 3) * 8192 + ch] : qkv_in[(size_t)o * 8192 + ch];
        s_conv = fmaf_v(xv, conv_w[ch * 4 + t], s_conv);
    }
    s_conv = silu_v(s_conv);
    if (blk < 32) {
        float w_sq = warp_sum(s_conv * s_conv);
        if ((j & 31) == 0) ss_sh[j >> 5] = w_sq;
        __syncthreads();
        float ss = ss_sh[0] + ss_sh[1] + ss_sh[2] + ss_sh[3];
        float inv = (blk < 16)
            ? ((1.f / sqrtf_rn(128.f)) / sqrtf_rn(ss + 1e-6f))
            : (1.f / sqrtf_rn(ss + 1e-6f));
        qk_scaled[(size_t)m * 4096 + ch] = s_conv * inv;
    } else {
        vv_out[((size_t)m * 32 + (blk - 32)) * 128 + j] = s_conv;
    }
}

// 8d. Bit-identical 128-CTA prefill GDN stage 2: sequential recurrence split 4x across column blocks (jb = 0..3)
// preserving exact IEEE-754 FMA & 4-part summation order of k_ocr_gdn_step across all 48 GB10 SMs!
// Grid: (32, 4, 1), Block: 128.
__global__ __launch_bounds__(128, 4) void k_ocr_gdn_rec_prefill(
    const float *qk_scaled, const float *vv_in,
    const float *a_in, const float *b_in,
    const float *alog, const float *dt_bias,
    const float *qkv_in, float *conv_hist, uint16_t *rec_state,
    float *raw_out, int M
) {
    __shared__ float sh_q[2][128], sh_k[2][128];
    __shared__ float part_s[4][32], part_o[4][32];
    const int hv = blockIdx.x, hk = hv >> 1, jb = blockIdx.y;
    const int tid = threadIdx.x, sg = tid >> 5, jl = tid & 31, j = jb * 32 + jl;

    float r[32];
    uint16_t *rj = rec_state + ((size_t)(hv * 4 + sg) * 32u) * 128u + j;
    UNROLL for (int i = 0; i < 32; ++i) r[i] = bf16_to_f32(rj[i * 128]);

    const float nea = -expf_v(alog[hv]), db = dt_bias[hv];
    if (M > 0) {
        sh_q[0][tid] = qk_scaled[hk * 128 + tid];
        sh_k[0][tid] = qk_scaled[2048 + hk * 128 + tid];
    }
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        const int buf = m & 1, nbuf = buf ^ 1;
        if (m + 1 < M) {
            sh_q[nbuf][tid] = qk_scaled[(size_t)(m + 1) * 4096 + hk * 128 + tid];
            sh_k[nbuf][tid] = qk_scaled[(size_t)(m + 1) * 4096 + 2048 + hk * 128 + tid];
        }
        const float beta = sigmoid_v(b_in[m * 32 + hv]);
        const float ax = a_in[m * 32 + hv] + db;
        const float sp = (ax > 20.f) ? ax : (ax < -20.f ? expf_v(ax) : log1pf_v(expf_v(ax)));
        const float decay = expf_v(nea * sp);

        float s = 0.f;
        UNROLL for (int i = 0; i < 32; ++i) {
            r[i] *= decay;
            s = fmaf_v(r[i], sh_k[buf][sg * 32 + i], s);
        }
        part_s[sg][jl] = s;
        __syncthreads();

        const float d = (vv_in[((size_t)m * 32 + hv) * 128 + j]
                      - (part_s[0][jl] + part_s[1][jl] + part_s[2][jl] + part_s[3][jl])) * beta;
        float o = 0.f;
        UNROLL for (int i = 0; i < 32; ++i) {
            r[i] = fmaf_v(sh_k[buf][sg * 32 + i], d, r[i]);
            o = fmaf_v(r[i], sh_q[buf][sg * 32 + i], o);
        }
        part_o[sg][jl] = o;
        __syncthreads();

        if (sg == 0) {
            raw_out[((size_t)m * 32 + hv) * 128 + j] =
                part_o[0][jl] + part_o[1][jl] + part_o[2][jl] + part_o[3][jl];
        }
    }

    UNROLL for (int i = 0; i < 32; ++i) rj[i * 128] = f32_to_bf16(r[i]);
    if (M > 0 && (sg == 2 || ((hv & 1) == 0 && sg < 2))) {
        int ch = (sg == 0 ? hk * 128 : sg == 1 ? (2048 + hk * 128) : (4096 + hv * 128)) + j;
        float h0, h1, h2;
        if (M == 1) {
            h0 = conv_hist[1 * 8192 + ch];
            h1 = conv_hist[2 * 8192 + ch];
            h2 = qkv_in[ch];
        } else if (M == 2) {
            h0 = conv_hist[2 * 8192 + ch];
            h1 = qkv_in[0 * 8192 + ch];
            h2 = qkv_in[1 * 8192 + ch];
        } else {
            h0 = qkv_in[(size_t)(M - 3) * 8192 + ch];
            h1 = qkv_in[(size_t)(M - 2) * 8192 + ch];
            h2 = qkv_in[(size_t)(M - 1) * 8192 + ch];
        }
        conv_hist[0 * 8192 + ch] = h0;
        conv_hist[1 * 8192 + ch] = h1;
        conv_hist[2 * 8192 + ch] = h2;
    }
}

// 8e. Bit-identical parallel prefill GDN stage 3: output RMSNorm * silu(z) across all (32, M) heads!
// Grid: (32, M, 1), Block: 128.
__global__ void k_ocr_gdn_norm_prefill(
    float *out, const float *z_in, const float *norm_w
) {
    __shared__ float o_ss_sh[4];
    const int hv = blockIdx.x, m = blockIdx.y, j = threadIdx.x;
    const size_t idx = ((size_t)m * 32 + hv) * 128 + j;
    float oj = out[idx];
    float o_wsq = warp_sum(oj * oj);
    if ((j & 31) == 0) o_ss_sh[j >> 5] = o_wsq;
    __syncthreads();
    float o_ss = o_ss_sh[0] + o_ss_sh[1] + o_ss_sh[2] + o_ss_sh[3];
    out[idx] = oj / sqrtf_rn(o_ss * (1.f / 128.f) + 1e-6f) * norm_w[j] * silu_v(z_in[idx]);
}

// 9a. Full GQA Attention Prefill Prep (Grid: (20, M, 1), Block: 256).
__global__ void k_ocr_sa_prep_prefill(
    const float *qg, const float *k_in, const float *v_in,
    const float *qn, const float *kn, const float2 *rope,
    float *q_rot, float *kv_k, float *kv_v, int pos_base, float eps
) {
    __shared__ float sm[8];
    __shared__ float sx[256];
    const int hid = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int pos = pos_base + m;

    float v;
    const float *nw;
    if (hid < 16) {
        v = qg[((size_t)m * 16 + hid) * 512 + tid];
        nw = qn;
    } else {
        int hkv = hid - 16;
        v = k_in[((size_t)m * 4 + hkv) * 256 + tid];
        nw = kn;
    }
    float ss = warp_sum(v * v);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 256.f) + eps);
    }
    __syncthreads();
    v = v * sm[0] * (1.f + nw[tid]);
    sx[tid] = v;
    __syncthreads();

    if (tid < 64) {
        float2 cs = rope[(size_t)pos * 32 + (tid & 31)];
        v = (tid < 32) ? (sx[tid] * cs.x - sx[tid + 32] * cs.y) : (sx[tid] * cs.x + sx[tid - 32] * cs.y);
    }
    if (hid < 16) {
        q_rot[((size_t)m * 16 + hid) * 256 + tid] = v;
    } else {
        int hkv = hid - 16;
        size_t o = ((size_t)pos * 4 + hkv) * 256 + tid;
        kv_k[o] = v;
        kv_v[o] = v_in[((size_t)m * 4 + hkv) * 256 + tid];
    }
}

// 9b. Full GQA Attention Causal Prefill FlashAttention (Grid: (16, M, 1), Block: 256, 8-warp parallel over time!).
__global__ void k_ocr_sa_flash_prefill(
    const float *q_rot, const float *qg, const float *kv_k, const float *kv_v,
    float *out, int pos_base, float scale
) {
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    const int hq = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int hkv = hq >> 2, len = pos_base + m + 1;
    const float *qp = q_rot + ((size_t)m * 16 + hq) * 256;

    float q_reg[8];
    UNROLL for (int e = 0; e < 8; ++e) q_reg[e] = qp[lane + e * 32] * scale;

    float m_w = -1e30f, l_w = 0.f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int t = warp; t < len; t += 8) {
        const float *kp = kv_k + ((size_t)t * 4 + hkv) * 256;
        const float *vp = kv_v + ((size_t)t * 4 + hkv) * 256;
        float dot = 0.f;
        UNROLL for (int e = 0; e < 8; ++e) dot = fmaf_v(q_reg[e], kp[lane + e * 32], dot);
        float score = warp_sum(dot);
        float m_new = fmaxf_v(m_w, score);
        float alpha = expf_v(m_w - m_new);
        float p = expf_v(score - m_new);
        l_w = l_w * alpha + p;
        UNROLL for (int e = 0; e < 8; ++e) o_reg[e] = o_reg[e] * alpha + p * vp[lane + e * 32];
        m_w = m_new;
    }
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    UNROLL for (int e = 0; e < 8; ++e) s_o[warp][lane + e * 32] = o_reg[e];
    __syncthreads();

    float m_all = -1e30f;
    UNROLL for (int w = 0; w < 8; ++w) if (s_l[w] > 0.f) m_all = fmaxf_v(m_all, s_m[w]);
    float l_all = 0.f, out_v = 0.f;
    UNROLL for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.f) {
            float a = expf_v(s_m[w] - m_all);
            l_all += s_l[w] * a;
            out_v = fmaf_v(s_o[w][tid], a, out_v);
        }
    }
    float gate = qg[((size_t)m * 16 + hq) * 512 + 256 + tid];
    out[((size_t)m * 16 + hq) * 256 + tid] = (l_all > 0.f ? (out_v / l_all) : 0.f) * sigmoid_v(gate);
}

// 10a. CUDA-Graphed M-token (M = 1..8, linear, Depth-4 8-node tree, or MTP spine passes 10..13) FullAttention KV write.
__global__ void k_ocr_sa_kv_write_m(
    const float *k_in, const float *v_in, const float *kn,
    const float2 *rope, float *kv_k, float *kv_v, const int *d_pos, float eps, int tree_mode
) {
    static const uint8_t k_dep8[8] = { 0, 1, 1, 2, 2, 2, 3, 3 };
    __shared__ float sm[8];
    __shared__ float sk[256];
    const int hkv = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int base_pos = *d_pos;
    int rope_off = m, slot_off = m;
    if (tree_mode == 1) {
        rope_off = (int)k_dep8[m]; slot_off = m;
    } else if (tree_mode == 21) {
        rope_off = 1; slot_off = 1 + m;
    } else if (tree_mode >= 10) {
        rope_off = tree_mode - 10; slot_off = tree_mode - 10;
    }
    const int rope_pos = base_pos + rope_off;
    const int kv_slot = base_pos + slot_off;

    float v = k_in[((size_t)m * 4 + hkv) * 256 + tid];
    float ss = warp_sum(v * v);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 256.f) + eps);
    }
    __syncthreads();
    v = v * sm[0] * (1.f + kn[tid]);
    sk[tid] = v;
    __syncthreads();
    if (tid < 64) {
        float2 cs = rope[(size_t)rope_pos * 32 + (tid & 31)];
        v = (tid < 32) ? (sk[tid] * cs.x - sk[tid + 32] * cs.y) : (sk[tid] * cs.x + sk[tid - 32] * cs.y);
    }
    size_t o = ((size_t)kv_slot * 4 + hkv) * 256 + tid;
    kv_k[o] = v;
    kv_v[o] = v_in[((size_t)m * 4 + hkv) * 256 + tid];
}

// 10b. CUDA-Graphed M-token (M = 1..8, linear, 8-node tree, or parallel MTP passes 10..12) FullAttention decode.
// Grid: (16, M, 1), Block: 256.
__global__ void k_ocr_sa_decode_m(
    const float *qg, const float *qn, const float2 *rope,
    const float *kv_k, const float *kv_v, const int *d_pos,
    float *out, float eps, float scale, int tree_mode
) {
    static const uint8_t k_dep8[8] = { 0, 1, 1, 2, 2, 2, 3, 3 };
    static const uint8_t k_mask8_m[3][8] = {
        { 0x01u, 0x03u, 0x05u, 0x0Bu, 0x13u, 0x23u, 0x4Bu, 0x8Bu },
        { 0x01u, 0x03u, 0x05u, 0x0Bu, 0x13u, 0x25u, 0x4Bu, 0xA5u },
        { 0x01u, 0x03u, 0x05u, 0x0Bu, 0x13u, 0x23u, 0x4Bu, 0xA3u }
    };
    __shared__ float sm[8];
    __shared__ float sq[256];
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    const int hq = blockIdx.x, m = blockIdx.y, hkv = hq >> 2, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int base_pos = *d_pos;
    int rope_off = m, max_t = base_pos + m + 1;
    uint32_t anc_mask = (1u << (m + 1)) - 1u;
    if (tree_mode == 1) {
        int ngm = d_pos[6];
        if (ngm < 0 || ngm > 2) ngm = 0;
        rope_off = (int)k_dep8[m]; max_t = base_pos + 8; anc_mask = (uint32_t)k_mask8_m[ngm][m];
    } else if (tree_mode == 21) {
        rope_off = 1; max_t = base_pos + 3; anc_mask = (m == 0) ? 0x03u : 0x05u;
    } else if (tree_mode >= 10) {
        int d = tree_mode - 10;
        rope_off = d; max_t = base_pos + d + 1; anc_mask = (1u << (d + 1)) - 1u;
    }
    const int rope_pos = base_pos + rope_off;
    const float *qgm = qg + ((size_t)m * 16 + hq) * 512;

    float v = qgm[tid];
    float ss = warp_sum(v * v);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 256.f) + eps);
    }
    __syncthreads();
    v = v * sm[0] * (1.f + qn[tid]);
    sq[tid] = v;
    __syncthreads();
    if (tid < 64) {
        float2 cs = rope[(size_t)rope_pos * 32 + (tid & 31)];
        sq[tid] = (tid < 32) ? (v * cs.x - sq[tid + 32] * cs.y) : (v * cs.x + sq[tid - 32] * cs.y);
    }
    __syncthreads();

    float q_reg[8];
    UNROLL for (int e = 0; e < 8; ++e) q_reg[e] = sq[lane + e * 32] * scale;

    float m_w = -1e30f, l_w = 0.f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int t = warp; t < max_t; t += 8) {
        if (t >= base_pos && (((anc_mask >> (t - base_pos)) & 1u) == 0u)) continue;
        const float *kp = kv_k + ((size_t)t * 4 + hkv) * 256;
        const float *vp = kv_v + ((size_t)t * 4 + hkv) * 256;
        float dot = 0.f;
        UNROLL for (int e = 0; e < 8; ++e) dot = fmaf_v(q_reg[e], kp[lane + e * 32], dot);
        float score = warp_sum(dot);
        float m_new = fmaxf_v(m_w, score);
        float alpha = expf_v(m_w - m_new);
        float p = expf_v(score - m_new);
        l_w = l_w * alpha + p;
        UNROLL for (int e = 0; e < 8; ++e) o_reg[e] = o_reg[e] * alpha + p * vp[lane + e * 32];
        m_w = m_new;
    }
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    UNROLL for (int e = 0; e < 8; ++e) s_o[warp][lane + e * 32] = o_reg[e];
    __syncthreads();

    float m_all = -1e30f;
    UNROLL for (int w = 0; w < 8; ++w) if (s_l[w] > 0.f) m_all = fmaxf_v(m_all, s_m[w]);
    float l_all = 0.f, out_v = 0.f;
    UNROLL for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.f) {
            float a = expf_v(s_m[w] - m_all);
            l_all += s_l[w] * a;
            out_v = fmaf_v(s_o[w][tid], a, out_v);
        }
    }
    out[((size_t)m * 16 + hq) * 256 + tid] = (l_all > 0.f ? (out_v / l_all) : 0.f) * sigmoid_v(qgm[256 + tid]);
}

// 11a. Hot-Swappable LoRA Down-Projection: tmp[m, r] = scale * dot(x_raw_f32[m, 0..K-1], A_bf16[r, 0..K-1]).
__global__ void k_ocr_lora_down(
    const float *x_raw, const uint16_t *A_bf16, float *tmp, int K, int rank, float scale
) {
    __shared__ float sm[4];
    const int r = blockIdx.x, m = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *xm = x_raw + (size_t)m * K;
    const uint16_t *ar = A_bf16 + (size_t)r * K;
    float acc = 0.f;
    for (int c = tid * 4; c < K; c += 512) {
        uint64_t p = *(const uint64_t *)(ar + c);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p & 0xFFFFu)), xm[c], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p >> 16) & 0xFFFFu)), xm[c + 1], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p >> 32) & 0xFFFFu)), xm[c + 2], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p >> 48)), xm[c + 3], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        tmp[(size_t)m * rank + r] = (sm[0] + sm[1] + sm[2] + sm[3]) * scale;
    }
}

// 11b. Hot-Swappable LoRA Up-Projection Add: y[m, row] += dot(tmp[m, 0..rank-1], B_bf16[row, 0..rank-1]).
__global__ void k_ocr_lora_up(
    const float *tmp, const uint16_t *B_bf16, float *y, int N, int rank
) {
    __shared__ float sh_t[128];
    const int row = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y, tid = threadIdx.x;
    if (tid < rank) sh_t[tid] = tmp[(size_t)m * rank + tid];
    __syncthreads();
    if (row >= N) return;
    const uint16_t *br = B_bf16 + (size_t)row * rank;
    float acc = 0.f;
    int r = 0;
    for (; r + 3 < rank; r += 4) {
        uint64_t p = *(const uint64_t *)(br + r);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p & 0xFFFFu)), sh_t[r], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p >> 16) & 0xFFFFu)), sh_t[r + 1], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p >> 32) & 0xFFFFu)), sh_t[r + 2], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p >> 48)), sh_t[r + 3], acc);
    }
    for (; r < rank; ++r) acc = fmaf_v(bf16_to_f32(br[r]), sh_t[r], acc);
    y[(size_t)m * N + row] += acc;
}

// 11c. Fold ViT LoRA into BF16 ViT weight matrix at hot-swap time.
__global__ void k_ocr_vit_apply_lora(
    const uint16_t *W_base, const uint16_t *A_bf16, const uint16_t *B_bf16,
    uint16_t *W_dst, int N, int K, int rank, float scale
) {
    const int tid = threadIdx.x, lx = tid & 31, ly = tid >> 5;
    const int col = blockIdx.x * 32 + lx, row = blockIdx.y * 8 + ly;
    if (row >= N || col >= K) return;
    float acc = 0.f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf_v(bf16_to_f32(B_bf16[(size_t)row * rank + r]), bf16_to_f32(A_bf16[(size_t)r * K + col]), acc);
    }
    size_t idx = (size_t)row * K + col;
    W_dst[idx] = f32_to_bf16(fmaf_v(acc, scale, bf16_to_f32(W_base[idx])));
}

// 12a. Two-stage parallel argmax over M x V (V = 248,320) logits (< 6 us).
// Grid: (64, M, 1), Block: 256.
__global__ void k_ocr_argmax_part(const float *logits, int vocab, float *part_v, int *part_i) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int cta = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *lm = logits + (size_t)m * vocab;
    float bv = -1e30f;
    int bi = 0;
    for (int i = cta * 256 + tid; i < vocab; i += 64 * 256) {
        float v = lm[i];
        if (v > bv) { bv = v; bi = i; }
    }
    UNROLL for (int off = 16; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, bv), ov, oi;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov) : "r"(b), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi) : "r"(bi), "r"(off));
        float fv = __builtin_bit_cast(float, ov);
        if (fv > bv || (fv == bv && oi < bi)) { bv = fv; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -1e30f;
        bi = (lane < 8) ? si[lane] : 0;
        UNROLL for (int off = 4; off > 0; off >>= 1) {
            int b = __builtin_bit_cast(int, bv), ov, oi;
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov) : "r"(b), "r"(off));
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi) : "r"(bi), "r"(off));
            float fv = __builtin_bit_cast(float, ov);
            if (fv > bv || (fv == bv && oi < bi)) { bv = fv; bi = oi; }
        }
        if (lane == 0) { part_v[m * 64 + cta] = bv; part_i[m * 64 + cta] = bi; }
    }
}

// 12b. Pick greedy token IDs for M (1..8) rows into out_preds[0..M-1] (optionally mapped via head_ids + recording max logit in out_max_v).
// Grid: (M, 1, 1), Block: 64.
__global__ void k_ocr_argmax_pick(
    const float *part_v, const int *part_i, int *out_preds,
    const int *head_ids, float *out_max_v
) {
    __shared__ float sv[2];
    __shared__ int si[2];
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float bv = part_v[m * 64 + tid];
    int bi = part_i[m * 64 + tid];
    UNROLL for (int off = 16; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, bv), ov, oi;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov) : "r"(b), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi) : "r"(bi), "r"(off));
        float fv = __builtin_bit_cast(float, ov);
        if (fv > bv || (fv == bv && oi < bi)) { bv = fv; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        bool w1 = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0]));
        float best_v = w1 ? sv[1] : sv[0];
        int best_i = w1 ? si[1] : si[0];
        int mapped = head_ids ? head_ids[best_i] : best_i;
        if (out_preds) out_preds[m] = mapped;
        if (out_max_v) out_max_v[m] = best_v;
    }
}

// 13a. MTP Concat + Dual Qwen3_5RMSNorm ((1 + w_emb) on e_in [2560], (1 + w_hid) on h_in [2560]) + zero-barrier 1-warp FWHT-64 -> [M, 5120] QA / QA4.
// Grid: (M, 2, 1) [blockIdx.y = 0 -> e_in into cols 0..2559; blockIdx.y = 1 -> h_in into cols 2560..5119], Block: 512.
__global__ __launch_bounds__(512, 2) void k_ocr_mtp_concat_norm_fwht64(
    const float *e_in, const float *h_in,
    const float *w_emb, const float *w_hid,
    OcrQA *qa_5120, OcrQA4 *qa4_5120, float eps, int h_bcast0
) {
    __shared__ float sm[16];
    __shared__ float sv[2560];
    __shared__ __align__(16) int8_t sh_q[16][64];
    const int m = blockIdx.x, which = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float *xm = (which == 0)
        ? (e_in + (size_t)m * 2560)
        : (h_in + (size_t)(h_bcast0 ? 0 : m) * 2560);
    const float *w = (which == 0 ? w_emb : w_hid);

    float ss = 0.f;
    for (int i = tid; i < 2560; i += 512) ss = fmaf_v(xm[i], xm[i], ss);
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 16) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 2560.f) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < 2560; i += 512) sv[i] = xm[i] * inv * (1.f + w[i]);
    __syncthreads();

    const int g_off = which * 40;
    for (int g = warp; g < 40; g += 16) {
        const float *gp = sv + g * 64;
        float h0, h1;
        fwht64_1warp(gp[lane], gp[lane + 32], lane, h0, h1);
        if (qa_5120) {
            pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_5120 + (size_t)m * 80 + g_off + g);
        }
        if (qa4_5120) {
            pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_5120 + (size_t)m * 80 + g_off + g);
        }
    }
}

struct OcrCompactArgs {
    uint4 *kv_state;
    uint4 *d_h;
    uint4 *d_mtp_last_h;
    int *d_tok_ids;
    int max_pos;
    int kv_pos;
    int end_node;
    int has_mtp;
    int src1, src2, src3, pad0;
    int h_copy1, h_copy2, tok1, tok2;
    int tok3, pad1;
};

// 14. Single-launch tree KV + MTP hidden + token ID compaction across all 8 FullAttention layers (< 3 us, replaces 50+ cuMemcpy calls!).
// Grid: (16, 4, 1), Block: 256.
__global__ void k_ocr_tree_compact(OcrCompactArgs C) {
    const int bx = blockIdx.x, by = blockIdx.y, tid = threadIdx.x;
    if (by < 3) {
        int d = by + 1;
        int src = (d == 1) ? C.src1 : ((d == 2) ? C.src2 : C.src3);
        if (src >= 0) {
            size_t bank_base = (size_t)bx * (size_t)C.max_pos * 256u;
            C.kv_state[bank_base + (size_t)(C.kv_pos + d) * 256u + tid] =
                C.kv_state[bank_base + (size_t)(C.kv_pos + src) * 256u + tid];
        }
    } else {
        if (bx < 3 && C.has_mtp) {
            int idx = bx * 256 + tid;
            if (idx < 640) C.d_mtp_last_h[idx] = C.d_h[(size_t)C.end_node * 640u + idx];
        } else if (bx >= 3 && bx < 6 && C.h_copy1) {
            int idx = (bx - 3) * 256 + tid;
            if (idx < 640) C.d_h[640u + idx] = C.d_h[(size_t)C.src1 * 640u + idx];
        } else if (bx >= 6 && bx < 9 && C.h_copy2) {
            int idx = (bx - 6) * 256 + tid;
            if (idx < 640) C.d_h[1280u + idx] = C.d_h[(size_t)C.src2 * 640u + idx];
        } else if (bx == 9 && tid == 0) {
            if (C.src1 >= 0) C.d_tok_ids[1] = C.tok1;
            if (C.src2 >= 0) C.d_tok_ids[2] = C.tok2;
            if (C.src3 >= 0) C.d_tok_ids[3] = C.tok3;
        }
    }
}

DEV void ocr_top3_ins(float &v1, int &i1, float &v2, int &i2, float &v3, int &i3, float x, int y) {
    if (y == i1) return;
    if (x > v1 || (x == v1 && y < i1)) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = x; i1 = y; return; }
    if (y == i2) return;
    if (x > v2 || (x == v2 && y < i2)) { v3 = v2; i3 = i2; v2 = x; i2 = y; return; }
    if (y == i3) return;
    if (x > v3 || (x == v3 && y < i3)) { v3 = x; i3 = y; }
}

// 13b. Two-stage Top-3 parallel argmax for 16-node MTP tree branching (M = 1..3 rows, zero extra memory reads!).
// For row m, stores CTA top-1/2/3 into part_v[m*192 + 0..63 / 64..127 / 128..191].
// Grid: (64, M, 1), Block: 256.
__global__ void k_ocr_mtp_top2_part(const float *logits, int vocab, float *part_v, int *part_i) {
    __shared__ float sv1[8], sv2[8], sv3[8];
    __shared__ int si1[8], si2[8], si3[8];
    const int cta = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    logits += (size_t)m * vocab;
    part_v += (size_t)m * 192;
    part_i += (size_t)m * 192;
    float v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int i1 = 0, i2 = 1, i3 = 2;
    for (int i = cta * 256 + tid; i < vocab; i += 64 * 256) {
        float v = logits[i];
        if (v > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i; }
        else if (v > v2) { v3 = v2; i3 = i2; v2 = v; i2 = i; }
        else if (v > v3) { v3 = v; i3 = i; }
    }
    UNROLL for (int off = 16; off > 0; off >>= 1) {
        int b1 = __builtin_bit_cast(int, v1), b2 = __builtin_bit_cast(int, v2), b3 = __builtin_bit_cast(int, v3);
        int ov1, oi1, ov2, oi2, ov3, oi3;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov1) : "r"(b1), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi1) : "r"(i1), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov2) : "r"(b2), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi2) : "r"(i2), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov3) : "r"(b3), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi3) : "r"(i3), "r"(off));
        ocr_top3_ins(v1, i1, v2, i2, v3, i3, __builtin_bit_cast(float, ov1), oi1);
        ocr_top3_ins(v1, i1, v2, i2, v3, i3, __builtin_bit_cast(float, ov2), oi2);
        ocr_top3_ins(v1, i1, v2, i2, v3, i3, __builtin_bit_cast(float, ov3), oi3);
    }
    if (lane == 0) {
        sv1[warp] = v1; si1[warp] = i1;
        sv2[warp] = v2; si2[warp] = i2;
        sv3[warp] = v3; si3[warp] = i3;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
        int idx1 = 0, idx2 = 1, idx3 = 2;
        UNROLL for (int w = 0; w < 8; ++w) {
            ocr_top3_ins(b1, idx1, b2, idx2, b3, idx3, sv1[w], si1[w]);
            ocr_top3_ins(b1, idx1, b2, idx2, b3, idx3, sv2[w], si2[w]);
            ocr_top3_ins(b1, idx1, b2, idx2, b3, idx3, sv3[w], si3[w]);
        }
        part_v[cta] = b1;       part_i[cta] = idx1;
        part_v[64 + cta] = b2;  part_i[64 + cta] = idx2;
        part_v[128 + cta] = b3; part_i[128 + cta] = idx3;
    }
}

// 13c. MTP Top-3 Pick + Map via mtp_head_ids + Emit up to 3 tree slots + optional next-pass input buffer!
// Grid: (1, 1, 1), Block: 64.
__global__ void k_ocr_mtp_pick(
    const float *part_v, const int *part_i, const int *mtp_head_ids,
    int *d_slot1, int *d_slot2, int *d_slot3, int *ng_ctl, int pass_idx
) {
    __shared__ float sv1[64], sv2[64], sv3[64];
    __shared__ int si1[64], si2[64], si3[64];
    const int tid = threadIdx.x;
    sv1[tid] = part_v[tid];       si1[tid] = part_i[tid];
    sv2[tid] = part_v[64 + tid];  si2[tid] = part_i[64 + tid];
    sv3[tid] = part_v[128 + tid]; si3[tid] = part_i[128 + tid];
    __syncthreads();
    if (tid == 0) {
        float b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
        int idx1 = 0, idx2 = 1, idx3 = 2;
        for (int c = 0; c < 64; ++c) {
            ocr_top3_ins(b1, idx1, b2, idx2, b3, idx3, sv1[c], si1[c]);
            ocr_top3_ins(b1, idx1, b2, idx2, b3, idx3, sv2[c], si2[c]);
            ocr_top3_ins(b1, idx1, b2, idx2, b3, idx3, sv3[c], si3[c]);
        }
        int id1 = mtp_head_ids ? mtp_head_ids[idx1] : idx1;
        int id2 = mtp_head_ids ? mtp_head_ids[idx2] : idx2;
        int id3 = mtp_head_ids ? mtp_head_ids[idx3] : idx3;
        if (!ng_ctl) {
            if (d_slot1) *d_slot1 = id1;
            if (d_slot2) *d_slot2 = id2;
            if (d_slot3) *d_slot3 = id3;
        } else {
            int ng0 = ng_ctl[0], ng1 = ng_ctl[1], ng2 = ng_ctl[2], mode = ng_ctl[3];
            if (pass_idx == 0) {
                if (d_slot1) *d_slot1 = id1;
                if (ng0 >= 0 && ng0 != id1) {
                    if (d_slot2) *d_slot2 = ng0;
                    ng_ctl[3] = 1;
                } else {
                    if (d_slot2) *d_slot2 = id2;
                    ng_ctl[3] = (ng0 >= 0) ? 2 : 0;
                }
            } else if (pass_idx == 1) {
                if (d_slot1) *d_slot1 = id1;
                if (d_slot2) *d_slot2 = id2;
                if (mode == 1) {
                    if (d_slot3) *d_slot3 = (ng1 >= 0) ? ng1 : id3;
                } else if (mode == 2) {
                    if (ng1 >= 0 && ng1 != id1 && ng1 != id2) {
                        if (d_slot3) *d_slot3 = ng1;
                        ng_ctl[3] = 2;
                    } else {
                        if (d_slot3) *d_slot3 = id3;
                        ng_ctl[3] = (ng1 == id1) ? 3 : 0;
                    }
                } else {
                    if (d_slot3) *d_slot3 = id3;
                }
            } else {
                if (d_slot1) *d_slot1 = id1;
                if (mode == 1 || mode == 2) {
                    if (d_slot2) *d_slot2 = (ng2 >= 0) ? ng2 : id2;
                } else if (mode == 3) {
                    if (d_slot2) *d_slot2 = (ng2 >= 0 && ng2 != id1) ? ng2 : id2;
                    ng_ctl[3] = 0;
                } else {
                    if (d_slot2) *d_slot2 = id2;
                }
            }
        }
    }
}

} // extern "C"
