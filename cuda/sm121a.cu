// Blackwell sm_121a (GB10) native FP4 Tensor Core & hardware E2M1/UE4M3 PTX kernels.
// Compiled by cuda/embed.py via SDK-free Clang + PTX 9.0 sm_121a target header rewrite,
// and loaded dynamically when the runtime device reports compute capability 12.x.
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long size_t;
typedef unsigned uint4 __attribute__((ext_vector_type(4)));
struct Idx3 { int x, y, z; };
#define SREG(r) (Idx3{ __nvvm_read_ptx_sreg_##r##_x(), __nvvm_read_ptx_sreg_##r##_y(), __nvvm_read_ptx_sreg_##r##_z() })
#define blockIdx SREG(ctaid)
#define threadIdx SREG(tid)
#define __syncthreads() __nvvm_barrier_sync(0)
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")

DEV float fabsf(float x) { return __builtin_fabsf(x); }
DEV float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
DEV float fminf(float a, float b) { return __builtin_fminf(a, b); }
DEV float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
DEV float expf_sm(float x) {
    x = x < -104.f ? -104.f : x > 89.4f ? 89.4f : x;
    float j = __builtin_rintf(x * 1.44269504f);
    j = fminf(fmaxf(j, -150.f), 129.f);
    float r = fmaf(j, -0.693147182f, x);
    r = fmaf(j, 1.90465421e-9f, r);
    float p = fmaf(fmaf(fmaf(fmaf(fmaf(1.38888889e-3f, r, 8.33333333e-3f), r, 4.16666667e-2f), r, 1.66666667e-1f), r, .5f), r, 1.f);
    p = fmaf(p, r, 1.f);
    int k = (int)j, a = k >> 1, b = k - a;
    return p * __builtin_bit_cast(float, (a + 127) << 23) * __builtin_bit_cast(float, (b + 127) << 23);
}
DEV uint4 make_u4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { uint4 r; r.x = a; r.y = b; r.z = c; r.w = d; return r; }

// 64-byte aligned FP4 block-16 quantized activation group (64 E2M1 nibbles + 4 UE4M3 scales + FP32 group scale).
struct __align__(16) QA4 {
    uint32_t nb[8];
    uint32_t sf;
    float row_s;
    uint32_t pad[6];
};

struct Mat { const uint8_t *w; int rows, groups, bits; float off; };
struct Step { int pos, np, flush; };
struct Job { Mat m; const QA4 *q; int qstride; float *y; int ystride; const Step *ring; };
struct Jobs { int n, M; int first[5]; Job j[4]; };

enum { TK = 8, GN = 16, GW = GN + 2 };

DEV const uint8_t *chunk(const uint8_t *b, int r, int c, int row_bytes, int cs) {
    return b + (r >> 5) * 32 * row_bytes + c * 32 * cs + (r & 31) * cs;
}

DEV uint8_t f32_to_ue4m3(float x) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pair) : "f"(x), "f"(0.f));
    uint8_t b = (uint8_t)(pair & 0x7fu);
    return b == 0x7fu ? (uint8_t)0x7eu : b;
}

DEV float ue4m3_to_f32(uint8_t b) {
    unsigned e = (b >> 3) & 15u, m = b & 7u;
    return e ? (float)(8u + m) * __builtin_bit_cast(float, (e + 117u) << 23) : (float)m * (1.f / 512.f);
}

DEV void fwht8(float *v) {
    for (int l = 1; l < 8; l <<= 1)
        for (int i = 0; i < 8; i += 2 * l)
            for (int j = i; j < i + l; ++j) {
                float a = v[j], b = v[j + l];
                v[j] = a + b;
                v[j + l] = a - b;
            }
}

DEV void rotate64(float *v, int t, int g, float (*f)[64]) {
    fwht8(v);
    for (int i = 0; i < 8; ++i) f[g][8 * t + i] = v[i];
    __syncthreads();
    for (int i = 0; i < 8; ++i) v[i] = f[g][8 * i + t];
    fwht8(v);
    for (int i = 0; i < 8; ++i) f[g][8 * i + t] = v[i] * .125f;
    __syncthreads();
    for (int i = 0; i < 8; ++i) v[i] = f[g][8 * t + i];
}

struct FP4Shared {
    float f[8][64];
    float bmax[8][4][2];
    uint32_t nb[8][8];
    uint8_t sf[8][4];
};

DEV void quant_fp4_group(const float *v, int t, int g, FP4Shared &S, QA4 *out, bool on) {
    float bmax = 0.f;
    UNROLL for (int i = 0; i < 8; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    int blk = t >> 1, half = t & 1;
    if (on) S.bmax[g][blk][half] = bmax;
    __syncthreads();

    float gmax = 0.f;
    if (on) {
        UNROLL for (int b = 0; b < 4; ++b)
            gmax = fmaxf(gmax, fmaxf(S.bmax[g][b][0], S.bmax[g][b][1]));
    }
    float row_s = gmax > 0.f ? (gmax * (1.f / (6.f * 448.f))) : 1.f;
    float inv_row_s = gmax > 0.f ? (1.f / row_s) : 0.f;
    float blk_max = on ? fmaxf(S.bmax[g][blk][0], S.bmax[g][blk][1]) : 0.f;
    uint8_t sf_b = f32_to_ue4m3((blk_max * inv_row_s) * (1.f / 6.f));
    if (on && half == 0) S.sf[g][blk] = sf_b;
    float eff = row_s * ue4m3_to_f32(sf_b);
    float inv_eff = eff > 0.f ? (1.f / eff) : 0.f;

    uint32_t packed = 0;
    UNROLL for (int p = 0; p < 4; ++p) {
        float f0 = v[2 * p] * inv_eff, f1 = v[2 * p + 1] * inv_eff;
        uint16_t byte_out;
        asm("{ .reg .b8 b8; cvt.rn.satfinite.e2m1x2.f32 b8, %2, %1; cvt.u16.u8 %0, b8; }"
            : "=h"(byte_out) : "f"(f0), "f"(f1));
        packed |= ((uint32_t)(byte_out & 0xffu)) << (8 * p);
    }
    if (on) S.nb[g][t] = packed;
    __syncthreads();
    if (!on) return;
    out->nb[t] = S.nb[g][t];
    if (t == 0) {
        out->sf = (uint32_t)S.sf[g][0] | ((uint32_t)S.sf[g][1] << 8)
                | ((uint32_t)S.sf[g][2] << 16) | ((uint32_t)S.sf[g][3] << 24);
        out->row_s = row_s;
    }
}

extern "C" __global__ void k_quant_fp4(const float *x, int stride, int groups, QA4 *plain, QA4 *rot) {
    __shared__ FP4Shared S;
    int t = threadIdx.x & 7, g = threadIdx.x >> 3, m = blockIdx.y, gg = blockIdx.x * 8 + g;
    bool on = gg < groups;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) v[i] = on ? x[(size_t)m * stride + gg * 64 + 8 * t + i] : 0.f;
    if (plain) quant_fp4_group(v, t, g, S, plain + (size_t)m * groups + gg, on);
    if (rot) {
        __syncthreads();
        rotate64(v, t, g, S.f);
        quant_fp4_group(v, t, g, S, rot + (size_t)m * groups + gg, on);
    }
}

// Fused SwiGLU + optional FWHT-64 + NVFP4 (E2M1 + UE4M3) dynamic activation quantization for MoE down_proj prefill on sm_121a.
extern "C" __global__ void k_swiglu_fp4(const float *gate, const float *up, int stride, QA4 *out, int rot) {
    __shared__ FP4Shared S;
    int t = threadIdx.x & 7, g = threadIdx.x >> 3, m = blockIdx.x;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        size_t o = (size_t)m * stride + g * 64 + 8 * t + i;
        float gv = gate[o];
        v[i] = (gv / (1.f + expf_sm(-gv))) * up[o];
    }
    if (rot) rotate64(v, t, g, S.f);
    quant_fp4_group(v, t, g, S, out + (size_t)m * 8 + g, true);
}

// Native sm_121a OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X multi-job dense GEMM (BM = 32 tokens x 64 rows per CTA).
extern "C" __global__ void k_gemm_omma32(Jobs J) {
    enum { BM = 32 };
    __shared__ uint32_t shB[BM][8];
    __shared__ uint32_t shSfB[BM];
    __shared__ float shRs[BM];

    int b_idx = blockIdx.x, ji = 0;
    while (ji + 1 < J.n && b_idx >= J.first[ji + 1]) ++ji;
    const Job &j = J.j[ji];
    const int rt = b_idx - J.first[ji], m_base = blockIdx.y * BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int row0 = warp * 16 + r_sub, row1 = row0 + 8;

    float acc[BM / 8][4];
    UNROLL for (int mt = 0; mt < BM / 8; ++mt)
        UNROLL for (int i = 0; i < 4; ++i) acc[mt][i] = 0.f;

    const uint8_t *b0 = j.m.w + (size_t)rt * j.m.groups * 2432;
    const int groups = j.m.groups;

    for (int g = 0; g < groups; ++g) {
        const uint8_t *b = b0 + (size_t)g * 2432;
        for (int idx = tid; idx < BM * 2; idx += 128) {
            int tm = idx >> 1, half = idx & 1, gm = m_base + tm;
            if (gm < J.M) {
                const QA4 *qp = j.q + (size_t)gm * j.qstride + g;
                *(uint4 *)(shB[tm] + 4 * half) = *(const uint4 *)(qp->nb + 4 * half);
                if (half == 0) { shSfB[tm] = qp->sf; shRs[tm] = qp->row_s; }
            } else {
                *(uint4 *)(shB[tm] + 4 * half) = make_u4(0, 0, 0, 0);
                if (half == 0) { shSfB[tm] = 0; shRs[tm] = 0.f; }
            }
        }
        uint32_t a0 = ((const uint32_t *)chunk(b, row0, 0, 32, 16))[t_sub];
        uint32_t a2 = ((const uint32_t *)chunk(b, row0, 1, 32, 16))[t_sub];
        uint32_t a1 = ((const uint32_t *)chunk(b, row1, 0, 32, 16))[t_sub];
        uint32_t a3 = ((const uint32_t *)chunk(b, row1, 1, 32, 16))[t_sub];
        int sfa_row = warp * 16 + r_sub + 8 * (lane & 1);
        uint32_t sfa = ((const uint32_t *)(b + 2048))[sfa_row];
        float ws0 = ((const float *)(b + 2304))[row0 >> 2];
        float ws1 = ((const float *)(b + 2304))[row1 >> 2];
        __syncthreads();

        UNROLL for (int mt = 0; mt < BM / 8; ++mt) {
            int bn = mt * 8 + r_sub;
            uint32_t qb0 = shB[bn][t_sub];
            uint32_t qb1 = shB[bn][4 + t_sub];
            uint32_t sfb = shSfB[bn];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0), "r"(qb1),
                  "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                  "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
            );
            int c0 = mt * 8 + 2 * t_sub, c1 = c0 + 1;
            float rs0 = shRs[c0], rs1 = shRs[c1];
            acc[mt][0] = fmaf(ws0 * rs0, d0, acc[mt][0]);
            acc[mt][1] = fmaf(ws0 * rs1, d1, acc[mt][1]);
            acc[mt][2] = fmaf(ws1 * rs0, d2, acc[mt][2]);
            acc[mt][3] = fmaf(ws1 * rs1, d3, acc[mt][3]);
        }
        __syncthreads();
    }

    int gr0 = rt * 64 + row0, gr1 = rt * 64 + row1;
    size_t ring_off = j.ring ? (size_t)(j.ring->pos & 2047) : 0;
    UNROLL for (int mt = 0; mt < BM / 8; ++mt) {
        int gm0 = m_base + mt * 8 + 2 * t_sub, gm1 = gm0 + 1;
        if (gr0 < j.m.rows) {
            if (gm0 < J.M) j.y[(ring_off + (size_t)gm0) * j.ystride + gr0] = acc[mt][0];
            if (gm1 < J.M) j.y[(ring_off + (size_t)gm1) * j.ystride + gr0] = acc[mt][1];
        }
        if (gr1 < j.m.rows) {
            if (gm0 < J.M) j.y[(ring_off + (size_t)gm0) * j.ystride + gr1] = acc[mt][2];
            if (gm1 < J.M) j.y[(ring_off + (size_t)gm1) * j.ystride + gr1] = acc[mt][3];
        }
    }
}

// Native sm_121a OMMA.SF.16864 wide deduplicated MoE expert kernel (up to GN = 16 hits per item).
extern "C" __global__ void k_expertw_omma(const uint8_t *w, size_t pitch, int rows, int groups, float /*off*/,
                                          const int *items, const QA4 *q, int per_hit, float *y) {
    __shared__ uint32_t shB[GN][8];
    __shared__ uint32_t shSfB[GN];
    __shared__ float shRs[GN];

    const int *it = items + blockIdx.y * GW;
    const int n = it[1];
    if (!n) return;
    w += pitch * (size_t)it[0];

    const int rt = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int row0 = warp * 16 + r_sub, row1 = row0 + 8;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const uint8_t *b0 = w + (size_t)rt * groups * 2432;

    for (int g = 0; g < groups; ++g) {
        const uint8_t *b = b0 + (size_t)g * 2432;
        if (tid < GN * 2) {
            int tm = tid >> 1, half = tid & 1;
            if (tm < n) {
                int h = it[2 + tm];
                const QA4 *qp = q + (size_t)(per_hit ? h : h / TK) * groups + g;
                *(uint4 *)(shB[tm] + 4 * half) = *(const uint4 *)(qp->nb + 4 * half);
                if (half == 0) { shSfB[tm] = qp->sf; shRs[tm] = qp->row_s; }
            } else {
                *(uint4 *)(shB[tm] + 4 * half) = make_u4(0, 0, 0, 0);
                if (half == 0) { shSfB[tm] = 0; shRs[tm] = 0.f; }
            }
        }
        uint32_t a0 = ((const uint32_t *)chunk(b, row0, 0, 32, 16))[t_sub];
        uint32_t a2 = ((const uint32_t *)chunk(b, row0, 1, 32, 16))[t_sub];
        uint32_t a1 = ((const uint32_t *)chunk(b, row1, 0, 32, 16))[t_sub];
        uint32_t a3 = ((const uint32_t *)chunk(b, row1, 1, 32, 16))[t_sub];
        int sfa_row = warp * 16 + r_sub + 8 * (lane & 1);
        uint32_t sfa = ((const uint32_t *)(b + 2048))[sfa_row];
        float ws0 = ((const float *)(b + 2304))[row0 >> 2];
        float ws1 = ((const float *)(b + 2304))[row1 >> 2];
        __syncthreads();

        {
            uint32_t qb0 = shB[r_sub][t_sub], qb1 = shB[r_sub][4 + t_sub], sfb = shSfB[r_sub];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0), "r"(qb1),
                  "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                  "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
            );
            int c0 = 2 * t_sub, c1 = c0 + 1;
            acc0[0] = fmaf(ws0 * shRs[c0], d0, acc0[0]);
            acc0[1] = fmaf(ws0 * shRs[c1], d1, acc0[1]);
            acc0[2] = fmaf(ws1 * shRs[c0], d2, acc0[2]);
            acc0[3] = fmaf(ws1 * shRs[c1], d3, acc0[3]);
        }
        if (n > 8) {
            int bn = 8 + r_sub;
            uint32_t qb0 = shB[bn][t_sub], qb1 = shB[bn][4 + t_sub], sfb = shSfB[bn];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0), "r"(qb1),
                  "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                  "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
            );
            int c0 = 8 + 2 * t_sub, c1 = c0 + 1;
            acc1[0] = fmaf(ws0 * shRs[c0], d0, acc1[0]);
            acc1[1] = fmaf(ws0 * shRs[c1], d1, acc1[1]);
            acc1[2] = fmaf(ws1 * shRs[c0], d2, acc1[2]);
            acc1[3] = fmaf(ws1 * shRs[c1], d3, acc1[3]);
        }
        __syncthreads();
    }

    int gr0 = rt * 64 + row0, gr1 = rt * 64 + row1;
    int c0 = 2 * t_sub, c1 = c0 + 1;
    if (c0 < n) {
        size_t o = (size_t)it[2 + c0] * rows;
        if (gr0 < rows) y[o + gr0] = acc0[0];
        if (gr1 < rows) y[o + gr1] = acc0[2];
    }
    if (c1 < n) {
        size_t o = (size_t)it[2 + c1] * rows;
        if (gr0 < rows) y[o + gr0] = acc0[1];
        if (gr1 < rows) y[o + gr1] = acc0[3];
    }
    if (n > 8) {
        int d0 = 8 + c0, d1 = 8 + c1;
        if (d0 < n) {
            size_t o = (size_t)it[2 + d0] * rows;
            if (gr0 < rows) y[o + gr0] = acc1[0];
            if (gr1 < rows) y[o + gr1] = acc1[2];
        }
        if (d1 < n) {
            size_t o = (size_t)it[2 + d1] * rows;
            if (gr0 < rows) y[o + gr0] = acc1[1];
            if (gr1 < rows) y[o + gr1] = acc1[3];
        }
    }
}
