// Shared Qwen3-0.6B Dual-Backbone TEI Engine (`Qwen/Qwen3-Embedding-0.6B` + `tomaarsen/Qwen3-Reranker-0.6B-seq-cls`:
// 28-layer dense GQA 16/8, head_dim=128, H=1024, I=3072, V=151669, NeoX RoPE theta=1e6)
// H_64 FourOverSix nvfp4Tile + Blackwell sm_121a OMMA.SF.16864 Tensor Cores + Varlen Causal FlashAttention.
// Freestanding Clang NVPTX (--cuda-device-only -nocudainc -nocudalib, sm_90+ PTX 8.0 -> sm_121a PTX 9.0).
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

DEV float silu_v(float x) { return x / (1.f + expf_v(-x)); }

DEV int dp4_ss(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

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

DEV uint8_t f32_to_ue4m3(float x) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pair) : "f"(x), "f"(0.f));
    uint8_t b = (uint8_t)(pair & 0x7fu);
    return b == 0x7fu ? (uint8_t)0x7eu : b;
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

struct __align__(16) TeiQA {
    uint32_t nb[16];
    float xs;
    float pad[3];
};

struct __align__(16) TeiQA4 {
    uint32_t nb[8];
    uint32_t sf;
    float row_s;
    uint32_t pad[6];
};

DEV const uint8_t *tei_chunk(const uint8_t *b, int r, int c) {
    return b + (r >> 5) * 1024 + c * 512 + (r & 31) * 16;
}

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

DEV void pack_qa64_1warp(float h0, float h1, int lane, int8_t *sh_q64, TeiQA *qa_out) {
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

DEV void pack_qa4_1warp(float h0, float h1, int lane, uint8_t *sh_b64, TeiQA4 *qa4_out) {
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

struct TeiJob {
    const uint8_t *w;
    float *y;
    int rows;
    int groups;
    int mode;
    int fmt;
};

struct TeiJobs {
    const TeiQA *q;
    int qstride;
    int n;
    int M;
    int first[4];
    TeiJob j[3];
};

struct TeiJobs4 {
    const TeiQA4 *q;
    int qstride;
    int n;
    int M;
    int first[4];
    TeiJob j[3];
};

DEV void tei_gemm_dp4a_4_body(TeiJobs J) {
    enum { SEG = 4, NT = 4 };
    __shared__ float sh[SEG][64][NT];
    const int b_idx = blockIdx.x;
    const int m_base = blockIdx.y * NT;
    const int ji = (J.n > 1 && b_idx >= J.first[1]) ? ((J.n > 2 && b_idx >= J.first[2]) ? 2 : 1) : 0;
    const TeiJob job = (ji == 0) ? J.j[0] : ((ji == 1) ? J.j[1] : J.j[2]);
    const int rt = b_idx - ((ji == 0) ? J.first[0] : ((ji == 1) ? J.first[1] : J.first[2]));
    const int r = threadIdx.x & 63, seg = threadIdx.x >> 6;
    const int row = rt * 64 + r;
    const int groups = job.groups;
    int mi[NT];
    float s[NT];
    UNROLL for (int m = 0; m < NT; ++m) {
        s[m] = 0.f;
        int gm = m_base + m;
        mi[m] = min_i(gm, J.M - 1) * J.qstride;
    }

    if (row < job.rows) {
        if (job.fmt == 10) {
            const uint8_t *b0 = job.w + (size_t)rt * groups * 4352u;
            for (int g = seg; g < groups; g += SEG) {
                const uint8_t *b = b0 + (size_t)g * 4352u;
                uint4 w0 = *(const uint4 *)(b + 0u * 1024u + (size_t)r * 16u);
                uint4 w1 = *(const uint4 *)(b + 1u * 1024u + (size_t)r * 16u);
                uint4 w2 = *(const uint4 *)(b + 2u * 1024u + (size_t)r * 16u);
                uint4 w3 = *(const uint4 *)(b + 3u * 1024u + (size_t)r * 16u);
                float ws = ((const float *)(b + 4096u))[r];
                UNROLL for (int m = 0; m < NT; ++m) {
                    const TeiQA *qa = &J.q[g + mi[m]];
                    uint4 x0 = *(const uint4 *)(qa->nb + 0);
                    uint4 x1 = *(const uint4 *)(qa->nb + 4);
                    uint4 x2 = *(const uint4 *)(qa->nb + 8);
                    uint4 x3 = *(const uint4 *)(qa->nb + 12);
                    int d = dp4_ss(w0.w, x0.w, dp4_ss(w0.z, x0.z, dp4_ss(w0.y, x0.y, dp4_ss(w0.x, x0.x, 0))));
                    d = dp4_ss(w1.w, x1.w, dp4_ss(w1.z, x1.z, dp4_ss(w1.y, x1.y, dp4_ss(w1.x, x1.x, d))));
                    d = dp4_ss(w2.w, x2.w, dp4_ss(w2.z, x2.z, dp4_ss(w2.y, x2.y, dp4_ss(w2.x, x2.x, d))));
                    d = dp4_ss(w3.w, x3.w, dp4_ss(w3.z, x3.z, dp4_ss(w3.y, x3.y, dp4_ss(w3.x, x3.x, d))));
                    s[m] = fmaf_v((float)d, ws * qa->xs, s[m]);
                }
            }
        } else {
            const uint8_t *b0 = job.w + (size_t)rt * groups * 2432u;
            for (int g = seg; g < groups; g += SEG) {
                const uint8_t *b = b0 + (size_t)g * 2432u;
                ulonglong2 c0 = *(const ulonglong2 *)tei_chunk(b, r, 0);
                ulonglong2 c1 = *(const ulonglong2 *)tei_chunk(b, r, 1);
                uint32_t ms4 = ((const uint32_t *)(b + 2048u))[r];
                float s2 = 0.5f * ((const float *)(b + 2304u))[r >> 2];
                const uint64_t a[4] = { c0.x, c0.y, c1.x, c1.y };
                float acc[NT] = { 0.f, 0.f, 0.f, 0.f };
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
            }
        }
    }
    UNROLL for (int m = 0; m < NT; ++m) sh[seg][r][m] = s[m];
    __syncthreads();
    if (seg == 0 && row < job.rows) {
        UNROLL for (int m = 0; m < NT; ++m) {
            int gm = m_base + m;
            if (gm < J.M) {
                float tot = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
                size_t o = (size_t)gm * job.rows + row;
                if (job.mode == 0) job.y[o] = tot;
                else job.y[o] += tot;
            }
        }
    }
}

DEV void tei_gemm_omma64_body(TeiJobs4 J) {
    enum { BM = 32 };
    __shared__ __align__(16) uint32_t shB[BM][12];
    __shared__ uint32_t shSfB[BM];
    __shared__ float shRs[BM];

    const int b_idx = blockIdx.y;
    const int ji = (J.n > 1 && b_idx >= J.first[1]) ? ((J.n > 2 && b_idx >= J.first[2]) ? 2 : 1) : 0;
    const TeiJob job = (ji == 0) ? J.j[0] : ((ji == 1) ? J.j[1] : J.j[2]);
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
    uint32_t a0 = ((const uint32_t *)tei_chunk(b0, row0, 0))[t_sub];
    uint32_t a2 = ((const uint32_t *)tei_chunk(b0, row0, 1))[t_sub];
    uint32_t a1 = ((const uint32_t *)tei_chunk(b0, row1, 0))[t_sub];
    uint32_t a3 = ((const uint32_t *)tei_chunk(b0, row1, 1))[t_sub];
    uint32_t sfa = ((const uint32_t *)(b0 + 2048u))[sfa_row];
    float ws0 = ((const float *)(b0 + 2304u))[row0 >> 2];
    float ws1 = ((const float *)(b0 + 2304u))[row1 >> 2];

    for (int g = 0; g < groups; ++g) {
        if (tid < BM * 2) {
            int tm = tid >> 1, half = tid & 1, gm = m_base + tm;
            if (gm < J.M) {
                const TeiQA4 *qp = J.q + (size_t)gm * J.qstride + g;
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
            na0 = ((const uint32_t *)tei_chunk(bn, row0, 0))[t_sub];
            na2 = ((const uint32_t *)tei_chunk(bn, row0, 1))[t_sub];
            na1 = ((const uint32_t *)tei_chunk(bn, row1, 0))[t_sub];
            na3 = ((const uint32_t *)tei_chunk(bn, row1, 1))[t_sub];
            nsfa = ((const uint32_t *)(bn + 2048u))[sfa_row];
            nws0 = ((const float *)(bn + 2304u))[row0 >> 2];
            nws1 = ((const float *)(bn + 2304u))[row1 >> 2];
        }
        __syncthreads();

        #define LTEI_OMMA32_TILE(MT, A0, A1, A2, A3) do { \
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
        LTEI_OMMA32_TILE(0, acc00, acc01, acc02, acc03);
        LTEI_OMMA32_TILE(1, acc10, acc11, acc12, acc13);
        LTEI_OMMA32_TILE(2, acc20, acc21, acc22, acc23);
        LTEI_OMMA32_TILE(3, acc30, acc31, acc32, acc33);
        #undef LTEI_OMMA32_TILE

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

extern "C" {

// 0. Repack nvfp4Tile super-tiles once at load time into 512B warp-coalesced chunk order.
__global__ void k_tei_repack_nvfp4(uint8_t *w, uint64_t total_tiles) {
    uint64_t tile = (uint64_t)blockIdx.y * 60000ull + (uint64_t)blockIdx.x;
    if (tile >= total_tiles) return;
    int r = threadIdx.x;
    uint8_t *b = w + tile * 2432ull;
    uint32_t a[8];
    UNROLL for (int i = 0; i < 8; ++i) a[i] = ((const uint32_t *)(b + r * 32))[i];
    __syncthreads();
    UNROLL for (int i = 0; i < 8; ++i) {
        uint8_t *dst = (uint8_t *)tei_chunk(b, r, i >> 2) + (i & 3) * 4;
        *(uint32_t *)dst = a[i];
    }
}

// 1. Standard Qwen3RMSNorm (w * x * rsqrt(mean(x^2) + eps)) + 1-pass zero-barrier FWHT-64 across H = 1024.
// Grid: (M, 1, 1), Block: 512 (16 warps = 16 groups of 64 = 1024 in ONE pass!).
__global__ __launch_bounds__(512, 2) void k_tei_rmsnorm_fwht64(
    const float *x, const float *w,
    TeiQA *qa_out, TeiQA4 *qa4_out,
    int dim, float eps
) {
    __shared__ float sm[16];
    __shared__ float sv[1024];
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
    for (int i = tid; i < dim; i += 512) sv[i] = xm[i] * inv * w[i];
    __syncthreads();

    const int n_groups = dim >> 6;
    for (int g = warp; g < n_groups; g += 16) {
        const float *gp = sv + g * 64;
        float h0, h1;
        fwht64_1warp(gp[lane], gp[lane + 32], lane, h0, h1);
        if (qa_out) pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_out + (size_t)m * n_groups + g);
        if (qa4_out) pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_out + (size_t)m * n_groups + g);
    }
}

// 2. Zero-barrier 8-warp FWHT-64 + TeiQA / TeiQA4 output.
// Grid: (((cols / 64) + 7) / 8, M, 1), Block: 256.
__global__ void k_tei_fwht64(const float *x, TeiQA *qa_out, TeiQA4 *qa4_out, int cols) {
    __shared__ __align__(16) int8_t sh_q[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cg = blockIdx.x * 8 + warp, m = blockIdx.y;
    const int n_groups = cols >> 6;
    if (cg >= n_groups) return;
    const size_t o = (size_t)m * cols + cg * 64 + lane;
    float h0, h1;
    fwht64_1warp(x[o], x[o + 32], lane, h0, h1);
    if (qa_out) pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_out + (size_t)m * n_groups + cg);
    if (qa4_out) pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_out + (size_t)m * n_groups + cg);
}

// 3. Fused SwiGLU + zero-barrier 8-warp FWHT-64 + TeiQA / TeiQA4 output.
// Grid: (((cols / 64) + 7) / 8, M, 1), Block: 256.
__global__ void k_tei_swiglu_fwht64(
    const float *gate, const float *up, TeiQA *qa_out, TeiQA4 *qa4_out, int cols
) {
    __shared__ __align__(16) int8_t sh_q[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cg = blockIdx.x * 8 + warp, m = blockIdx.y;
    const int n_groups = cols >> 6;
    if (cg >= n_groups) return;
    const size_t o0 = (size_t)m * cols + cg * 64 + lane, o1 = o0 + 32;
    float h0, h1;
    fwht64_1warp(silu_v(gate[o0]) * up[o0], silu_v(gate[o1]) * up[o1], lane, h0, h1);
    if (qa_out) pack_qa64_1warp(h0, h1, lane, sh_q[warp], qa_out + (size_t)m * n_groups + cg);
    if (qa4_out) pack_qa4_1warp(h0, h1, lane, (uint8_t *)sh_q[warp], qa4_out + (size_t)m * n_groups + cg);
}

// 4a. Native Blackwell sm_121a OMMA.SF.16864 multi-job GEMM (BM = 32, 128 threads, 32 warps/SM!).
__global__ __launch_bounds__(128, 8) void k_tei_gemm_omma64(TeiJobs4 J) {
    tei_gemm_omma64_body(J);
}

// 4b. Hardware dp4a.s32.s32 multi-job GEMM for small M <= 4.
__global__ __launch_bounds__(256, 3) void k_tei_gemm_dp4a_4(TeiJobs J) {
    tei_gemm_dp4a_4_body(J);
}

// 5. Per-head Qwen3RMSNorm (head_dim = 128) + full-128d NeoX rotate_half RoPE (16 Q heads + 8 K heads).
// Grid: (24, M, 1), Block: 128.
__global__ void k_tei_qk_norm_rope(
    float *q, float *k, const float *qn, const float *kn,
    const float2 *rope, const int *pos_ids, float eps
) {
    __shared__ float sm[4];
    __shared__ float sx[128];
    const int hid = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int pos = pos_ids[m];

    float *vec = (hid < 16)
        ? (q + ((size_t)m * 16u + (size_t)hid) * 128u)
        : (k + ((size_t)m * 8u + (size_t)(hid - 16)) * 128u);
    const float *nw = (hid < 16) ? qn : kn;

    float v = vec[tid];
    float ss = warp_sum(v * v);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float inv = 1.f / sqrtf_rn(tot * (1.f / 128.f) + eps);
    v = v * inv * nw[tid];
    sx[tid] = v;
    __syncthreads();

    float2 cs = rope[(size_t)pos * 64u + (size_t)(tid & 63)];
    vec[tid] = (tid < 64)
        ? (sx[tid] * cs.x - sx[tid + 64] * cs.y)
        : (sx[tid] * cs.x + sx[tid - 64] * cs.y);
}

// 6. Ragged/Varlen Causal GQA FlashAttention (16 Q / 8 KV = 2:1 GQA, head_dim = 128, zero padding waste!).
// Grid: (16, M, 1), Block: 256 (8 warps parallel over time t in [seq_starts[m] .. m]).
__global__ void k_tei_varlen_causal_attn(
    const float *q, const float *k, const float *v,
    const int *seq_starts, float *out, float scale
) {
    __shared__ float s_m[8], s_l[8], s_o[8][128];
    const int hq = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int hkv = hq >> 1;
    const int t0 = seq_starts[m];
    const float *qp = q + ((size_t)m * 16u + (size_t)hq) * 128u;

    float q_reg[4];
    UNROLL for (int e = 0; e < 4; ++e) q_reg[e] = qp[lane + e * 32] * scale;

    float m_w = -1e30f, l_w = 0.f;
    float o_reg[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int t = t0 + warp; t <= m; t += 8) {
        const float *kp = k + ((size_t)t * 8u + (size_t)hkv) * 128u;
        const float *vp = v + ((size_t)t * 8u + (size_t)hkv) * 128u;
        float dot = 0.f;
        UNROLL for (int e = 0; e < 4; ++e) dot = fmaf_v(q_reg[e], kp[lane + e * 32], dot);
        float score = warp_sum(dot);
        float m_new = fmaxf_v(m_w, score);
        float alpha = expf_v(m_w - m_new);
        float p = expf_v(score - m_new);
        l_w = l_w * alpha + p;
        UNROLL for (int e = 0; e < 4; ++e) o_reg[e] = o_reg[e] * alpha + p * vp[lane + e * 32];
        m_w = m_new;
    }
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    UNROLL for (int e = 0; e < 4; ++e) s_o[warp][lane + e * 32] = o_reg[e];
    __syncthreads();

    if (tid < 128) {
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
        out[((size_t)m * 16u + (size_t)hq) * 128u + (size_t)tid] = (l_all > 0.f) ? (out_v / l_all) : 0.f;
    }
}

// 7. Last-token gather + Final Qwen3RMSNorm + either Reranker score.weight dot (mode=0) or 1024d L2-norm Embedding (mode=1).
// Grid: (B, 1, 1), Block: 256.
__global__ void k_tei_pool_head(
    const float *h_all, const int *last_indices,
    const float *norm_w, const float *score_w,
    float *out, int mode, int normalize, float eps
) {
    __shared__ float sm[8];
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *hm = h_all + (size_t)last_indices[b] * 1024u;

    float v0 = hm[tid], v1 = hm[tid + 256], v2 = hm[tid + 512], v3 = hm[tid + 768];
    float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 1024.f) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    v0 = v0 * inv_rms * norm_w[tid];
    v1 = v1 * inv_rms * norm_w[tid + 256];
    v2 = v2 * inv_rms * norm_w[tid + 512];
    v3 = v3 * inv_rms * norm_w[tid + 768];

    if (mode == 0) {
        float dp = fmaf_v(v0, score_w[tid],
                   fmaf_v(v1, score_w[tid + 256],
                   fmaf_v(v2, score_w[tid + 512], v3 * score_w[tid + 768])));
        dp = warp_sum(dp);
        if (lane == 0) sm[warp] = dp;
        __syncthreads();
        if (tid == 0) {
            out[b] = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        }
    } else {
        float inv_l2 = 1.f;
        if (normalize) {
            float l2s = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            if (lane == 0) sm[warp] = l2s;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? sm[lane] : 0.f;
                s = warp_sum(s);
                if (lane == 0) {
                    float nrm = sqrtf_rn(s);
                    sm[0] = (nrm > 1e-12f) ? (1.f / nrm) : 0.f;
                }
            }
            __syncthreads();
            inv_l2 = sm[0];
        }
        float *ob = out + (size_t)b * 1024u;
        ob[tid]       = v0 * inv_l2;
        ob[tid + 256] = v1 * inv_l2;
        ob[tid + 512] = v2 * inv_l2;
        ob[tid + 768] = v3 * inv_l2;
    }
}

} // extern "C"
