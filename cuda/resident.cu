// Kernels of the GPU-resident Qwen4-35B-A3B engine. Contract: SPEC_CARDS/CUDA_RESIDENT.md.
// The first block declares the part of the CUDA language used here, so that plain Clang builds this file without an SDK.
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(t, b) __attribute__((launch_bounds(t, b)))
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned long size_t; typedef long ptrdiff_t;
typedef unsigned uint4 __attribute__((ext_vector_type(4))); typedef float float4 __attribute__((ext_vector_type(4)));
struct __align__(8) float2 { float x, y; }; typedef unsigned long long ulonglong2 __attribute__((ext_vector_type(2)));
struct Idx3 { int x, y, z; };
#define SREG(r) (Idx3{ __nvvm_read_ptx_sreg_##r##_x(), __nvvm_read_ptx_sreg_##r##_y(), __nvvm_read_ptx_sreg_##r##_z() })
#define blockIdx SREG(ctaid)
#define threadIdx SREG(tid)
#define blockDim SREG(ntid)
#define __syncthreads() __nvvm_barrier_sync(0)
#define M1(n, e) __device__ __forceinline__ float n(float x) { return e; }
M1(sqrtf, __nvvm_sqrt_rn_f(x)) M1(fabsf, __builtin_fabsf(x)) M1(ceilf, __builtin_ceilf(x)) M1(rintf, __builtin_rintf(x))
__device__ __forceinline__ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ __forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ float2 make_float2(float a, float b) { float2 r; r.x = a; r.y = b; return r; }
__device__ __forceinline__ float4 make_float4(float a, float b, float c, float d) { float4 r; r.x = a; r.y = b; r.z = c; r.w = d; return r; }
__device__ __forceinline__ int atomicAdd(int *p, int v) { return __nvvm_atom_add_gen_i(p, v); }
// exp by 2^j * 2^f, |f| <= 1/2 after an exact two-step reduction
__device__ __forceinline__ float expf(float x) {
    x = x < -104.f ? -104.f : x > 89.4f ? 89.4f : x; // past both ends the result is 0 or infinity; NaN stays
    float j = __builtin_rintf(x * 1.44269504f); j = fminf(fmaxf(j, -150.f), 129.f);
    float r = fmaf(j, -0.693147182f, x); r = fmaf(j, 1.90465421e-9f, r);
    float p = fmaf(fmaf(fmaf(fmaf(fmaf(1.38888889e-3f, r, 8.33333333e-3f), r, 4.16666667e-2f), r, 1.66666667e-1f), r, .5f), r, 1.f); p = fmaf(p, r, 1.f);
    int k = (int)j, a = k >> 1, b = k - a; return p * __builtin_bit_cast(float, (a + 127) << 23) * __builtin_bit_cast(float, (b + 127) << 23);
}
// log(1 + x) for x >= 0, relative error of a few ulp also for tiny x
__device__ __forceinline__ float log1pf(float x) {
    float u = 1.f + x; if (u == 1.f) return x; if (u > 1e30f) return __nvvm_lg2_approx_f(u) * .693147181f;
    int e = (__builtin_bit_cast(int, u) - 0x3f3504f3) >> 23; float m = __builtin_bit_cast(float, __builtin_bit_cast(int, u) - (e << 23)), s = (m - 1.f) / (m + 1.f), z = s * s;
    float l = fmaf(fmaf(fmaf(fmaf(.222222222f, z, .285714286f), z, .4f), z, .666666667f), z, 2.f) * s + (float)e * .693147181f;
    return l * (x / (u - 1.f));
}
#undef M1

// GPU kernels for a resident Qwen4-35B-A3B forward pass. Weights keep the .linfer tile layout:
// 64 rows x 64 columns per tile, 8*bits bytes per row, then 64 binary16 row scales.
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll") // Clang otherwise keeps small arrays that a loop indexes in local memory
enum { H = 2048, HC = 4, HW = 8192, NE = 256, TK = 8, EI = 512, MAXM = 128, TB = 8, MAXPOS = 2048 };

DEV int dp4_us(unsigned a, unsigned b, int c) { int r; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV int dp4_ss1(unsigned x) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(0x01010101), "r"(0)); return r; }
DEV int dp4_ss(unsigned a, unsigned b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV float f16(uint16_t h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEV unsigned e2m1x4_s8x4(unsigned n) { // 4 E2M1 nibbles in low 4 bits of each byte -> 4 signed int8 (exact 2 * E2M1)
    unsigned mag = n & 0x07070707u, lo16 = (mag | (mag >> 4)) & 0x00ff00ffu, sel = lo16 | (lo16 >> 8), pos, neg;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0c080604u), "r"(sel));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0xfdfeff00u), "r"(0xf4f8fafcu), "r"(sel));
    unsigned m = ((n & 0x08080808u) >> 3) * 0xffu;
    return (pos & ~m) | (neg & m);
}
DEV float ue4m3_f32(uint8_t b) {
    unsigned e = (b >> 3) & 15u, m = b & 7u;
    return e ? (float)(8u + m) * __builtin_bit_cast(float, (e + 117u) << 23) : (float)m * (1.f / 512.f);
}
// 4n consecutive floats through 16-byte loads and stores; p must be 16-byte aligned.
DEV void ld4(float *v, const float *p, int n) { UNROLL for (int i = 0; i < n; i += 4) { float4 x = *(const float4 *)(p + i); v[i] = x.x; v[i + 1] = x.y; v[i + 2] = x.z; v[i + 3] = x.w; } }
DEV void st4(float *p, const float *v, int n) { UNROLL for (int i = 0; i < n; i += 4) *(float4 *)(p + i) = make_float4(v[i], v[i + 1], v[i + 2], v[i + 3]); }
DEV float sigm(float x) { return 1.f / (1.f + expf(-x)); }

// Quantized activations of one tensor of M rows, G groups each. Both weight orders are kept:
// pl[k + 8*h] holds bytes x[32h + 8b + k] for bit planes; nb[2t+o] holds x[8t + 2b + o] for nibbles.
struct __align__(16) QA { unsigned pl[16], nb[16]; float xs; int sum; float nrm; int pad; }; // 144 bytes per group; nrm: upper bound on the 2-norm of the dequantized group

struct Mat { const uint8_t *w; int rows, groups, bits; float off; }; // off: weight offset

// Resident tiles are interleaved so that each warp-wide load covers one contiguous span: rows 0-31,
// then 32-63; within a half, chunk c of all 32 rows is stored together (16-byte chunks, 8 for HQ3).
DEV const uint8_t *chunk(const uint8_t *b, int r, int c, int row_bytes, int cs) { return b + (r >> 5) * 32 * row_bytes + c * 32 * cs + (r & 31) * cs; }
#ifndef LA
#define LA 1 // groups requested ahead
#endif
struct Grp { ulonglong2 u[4]; }; // one row group of 64 weights as loaded
template <int bits> DEV void group_load(Grp &w, const uint8_t *b, int r) {
    if (bits == 4 || bits == 7) for (int c = 0; c < 2; ++c) w.u[c] = *(const ulonglong2 *)chunk(b, r, c, 32, 16);
    else if (bits == 8) for (int c = 0; c < 4; ++c) w.u[c] = *(const ulonglong2 *)chunk(b, r, c, 64, 16);
    else { w.u[0].x = *(const unsigned long long *)chunk(b, r, 0, 8 * bits, 8); w.u[0].y = *(const unsigned long long *)chunk(b, r, 1, 8 * bits, 8); w.u[1].x = bits == 3 ? *(const unsigned long long *)chunk(b, r, 2, 8 * bits, 8) : 0; }
}
// Products over 32 tokens request the activations of 8 tokens before they use them, so a warp waits for memory less often.
#define BATCHES UNROLL for (int o = 0; o < T; o += B)
// Accumulate one 64-weight group (row r of tile b) against T tokens.
template <int bits, int T> DEV void group_acc(const Grp &w, const QA *q, const int *mi, int *acc) {
    enum { B = T > 16 ? 8 : 1 };
    if (bits == 4) {
        const unsigned long long a[4] = { w.u[0].x, w.u[0].y, w.u[1].x, w.u[1].y };
        UNROLL for (int t = 0; t < 4; ++t) {
            unsigned v = (unsigned)a[t], z = (unsigned)(a[t] >> 32), lo = v & 0x0f0f0f0fu, hi = (v >> 4) & 0x0f0f0f0fu, lz = z & 0x0f0f0f0fu, hz = (z >> 4) & 0x0f0f0f0fu;
            BATCHES { uint4 x[B]; UNROLL for (int m = 0; m < B; ++m) x[m] = *(const uint4 *)(q[mi[o + m]].nb + 4 * t);
                UNROLL for (int m = 0; m < B; ++m) acc[o + m] = dp4_us(hz, x[m].w, dp4_us(lz, x[m].z, dp4_us(hi, x[m].y, dp4_us(lo, x[m].x, acc[o + m])))); }
        }
    } else if (bits == 8) { // repacked by k_repack8: word i lines up with pl[i]
        const ulonglong2 *u = w.u;
        UNROLL for (int i = 0; i < 8; i += 2) {
            unsigned long long a = u[i >> 1].x, e = u[i >> 1].y;
            BATCHES { uint4 x[B]; UNROLL for (int m = 0; m < B; ++m) x[m] = *(const uint4 *)(q[mi[o + m]].pl + 2 * i);
                UNROLL for (int m = 0; m < B; ++m) acc[o + m] = dp4_us((unsigned)(e >> 32), x[m].w, dp4_us((unsigned)e, x[m].z, dp4_us((unsigned)(a >> 32), x[m].y, dp4_us((unsigned)a, x[m].x, acc[o + m])))); }
        }
    } else {
        const unsigned long long a[3] = { w.u[0].x, w.u[0].y, w.u[1].x };
        UNROLL for (int h = 0; h < 2; ++h) {
            unsigned p0 = (unsigned)(a[0] >> (32 * h)), p1 = (unsigned)(a[1] >> (32 * h)), p2 = (unsigned)(a[2] >> (32 * h));
            UNROLL for (int k = 0; k < 8; k += 4) {
                unsigned v[4];
                UNROLL for (int i = 0; i < 4; ++i) { v[i] = ((p0 >> (k + i)) & 0x01010101u) | (((p1 >> (k + i)) & 0x01010101u) << 1); if (bits == 3) v[i] |= ((p2 >> (k + i)) & 0x01010101u) << 2; }
                BATCHES { uint4 x[B]; UNROLL for (int m = 0; m < B; ++m) x[m] = *(const uint4 *)(q[mi[o + m]].pl + k + 8 * h);
                    UNROLL for (int m = 0; m < B; ++m) acc[o + m] = dp4_us(v[3], x[m].w, dp4_us(v[2], x[m].z, dp4_us(v[1], x[m].y, dp4_us(v[0], x[m].x, acc[o + m])))); }
            }
        }
    }
}

template <int bits, int T> DEV void group_dot(const uint8_t *b, int r, const QA *q, const int *mi, int *acc) { Grp w; group_load<bits>(w, b, r); group_acc<bits, T>(w, q, mi, acc); }

template <int T> DEV void row_sum_nvfp4(const uint8_t *w, int groups, int row, int seg, int nseg,
                                        const QA *q, const int *mi, float *s) {
    enum { TST = 2432 };
    const int rt = row >> 6, r = row & 63;
    Grp cur[LA + 1]; unsigned cms[LA + 1]; float cs2[LA + 1];
    const uint8_t *b0 = w + (size_t)rt * groups * TST;
    UNROLL for (int i = 0; i < LA; ++i) {
        int g = seg + i * nseg;
        if (g < groups) {
            const uint8_t *b = b0 + (size_t)g * TST;
            group_load<7>(cur[i], b, r);
            cms[i] = ((const unsigned *)(b + 2048))[r];
            cs2[i] = ((const float *)(b + 2304))[r >> 2];
        }
    }
    for (int g = seg; g < groups; g += nseg) {
        const int gn = g + LA * nseg;
        if (gn < groups) {
            const uint8_t *b = b0 + (size_t)gn * TST;
            group_load<7>(cur[LA], b, r);
            cms[LA] = ((const unsigned *)(b + 2048))[r];
            cs2[LA] = ((const float *)(b + 2304))[r >> 2];
        }
        const unsigned long long a[4] = { cur[0].u[0].x, cur[0].u[0].y, cur[0].u[1].x, cur[0].u[1].y };
        const unsigned ms4 = cms[0];
        const float s2 = 0.5f * cs2[0];
        float acc[T];
        UNROLL for (int m = 0; m < T; ++m) acc[m] = 0.f;
        UNROLL for (int blk = 0; blk < 4; ++blk) {
            unsigned v = (unsigned)a[blk], z = (unsigned)(a[blk] >> 32);
            unsigned e0 = e2m1x4_s8x4(v & 0x0f0f0f0fu), o0 = e2m1x4_s8x4((v >> 4) & 0x0f0f0f0fu);
            unsigned e1 = e2m1x4_s8x4(z & 0x0f0f0f0fu), o1 = e2m1x4_s8x4((z >> 4) & 0x0f0f0f0fu);
            float bsc = ue4m3_f32((uint8_t)(ms4 >> (8 * blk)));
            UNROLL for (int m = 0; m < T; ++m) {
                uint4 x = *(const uint4 *)(q[g + mi[m]].nb + 4 * blk);
                int d = dp4_ss(o1, x.w, dp4_ss(e1, x.z, dp4_ss(o0, x.y, dp4_ss(e0, x.x, 0))));
                acc[m] = fmaf((float)d, bsc, acc[m]);
            }
        }
        UNROLL for (int i = 0; i < LA; ++i) { cur[i] = cur[i + 1]; cms[i] = cms[i + 1]; cs2[i] = cs2[i + 1]; }
        UNROLL for (int m = 0; m < T; ++m) s[m] = fmaf(s2 * q[g + mi[m]].xs, acc[m], s[m]);
    }
}

template <int bits, int T> DEV void row_sum(const uint8_t *w, int groups, float off, int row, int seg, int nseg,
                                     const QA *q, const int *mi, float *s, float *mag = nullptr) { // mag: sum of the absolute terms
    const int tst = 512 * bits + 128, rt = row >> 6, r = row & 63;
    // The next group is requested before the current one is used, so a row waits for memory about once.
    Grp cur[LA + 1]; uint16_t cs[LA + 1]; const uint8_t *b0 = w + (size_t)rt * groups * tst;
    UNROLL for (int i = 0; i < LA; ++i) { int g = seg + i * nseg; if (g < groups) { const uint8_t *b = b0 + (size_t)g * tst; group_load<bits>(cur[i], b, r); cs[i] = ((const uint16_t *)(b + 512 * bits))[r]; } }
    for (int g = seg; g < groups; g += nseg) {
        const int gn = g + LA * nseg;
        if (gn < groups) { const uint8_t *b = b0 + (size_t)gn * tst; group_load<bits>(cur[LA], b, r); cs[LA] = ((const uint16_t *)(b + 512 * bits))[r]; }
        int acc[T];
        UNROLL for (int m = 0; m < T; ++m) acc[m] = 0;
        group_acc<bits, T>(cur[0], q + g, mi, acc);
        float sc = f16(cs[0]);
        UNROLL for (int i = 0; i < LA; ++i) { cur[i] = cur[i + 1]; cs[i] = cs[i + 1]; }
        UNROLL for (int m = 0; m < T; ++m) { const QA *x = q + g + mi[m]; const float k = sc * x->xs, v = fmaf(off, (float)x->sum, (float)acc[m]); s[m] = fmaf(k, v, s[m]); if (mag) mag[m] += fabsf(k * v); }
    }
}

// Up to four matrices that share activations. Block = one 64-row tile row, up to 8 tokens, SEG segments.
// Per-step values live in device memory so that a recorded graph can be replayed unchanged.
struct Step { int pos, np, flush; }; // np updates are pending; flush folds them into the stored state
// Parallel chats (kernels with PC = 1): row m of the step is a token of chat rows[m].slot, and every state array holds one part per slot.
// The rows of one chat (its next token and drafts) follow each other: s.pos counts up, i = 0, 1, ..., and the first has their number in n, the others 0.
struct Row { Step s; int slot, i, n; };
enum { CR = 16, PR = 32 }; // rows of the rings that hold older inputs of the two convolutions: at least 3 + 8 and 9 + 8, so that no row, rejected or not, replaces one that this step or the next still reads
enum { SPEND = 24 }; // pending updates kept per slot
struct Job { Mat m; const QA *q; int qstride; float *y; int ystride; const Step *ring; }; // ring: y is offset by pos rows
struct Jobs { int n, M; int first[5]; Job j[4]; };
// NT tokens per block, fixed at compile time so accumulators stay in registers.
template <int SEG, int NT> __global__ void k_gemm(Jobs J) {
    __shared__ float sh[SEG][64][NT];
    int b = blockIdx.x, i = 0;
    while (i + 1 < J.n && b >= J.first[i + 1]) ++i;
    const Job &j = J.j[i];
    int rt = b - J.first[i], r = threadIdx.x & 63, seg = threadIdx.x >> 6, m0 = blockIdx.y * NT, mi[NT];
    int row = rt * 64 + r;
    float s[NT];
    UNROLL for (int m = 0; m < NT; ++m) { s[m] = 0.f; mi[m] = min(m0 + m, J.M - 1) * j.qstride; }
    if (row < j.m.rows) {
        if (j.m.bits == 8) row_sum<8, NT>(j.m.w, j.m.groups, j.m.off, row, seg, SEG, j.q, mi, s);
        else if (j.m.bits == 7) row_sum_nvfp4<NT>(j.m.w, j.m.groups, row, seg, SEG, j.q, mi, s);
        else if (j.m.bits == 2) row_sum<2, NT>(j.m.w, j.m.groups, j.m.off, row, seg, SEG, j.q, mi, s);
        else if (j.m.bits == 3) row_sum<3, NT>(j.m.w, j.m.groups, j.m.off, row, seg, SEG, j.q, mi, s);
        else row_sum<4, NT>(j.m.w, j.m.groups, j.m.off, row, seg, SEG, j.q, mi, s);
    }
    UNROLL for (int m = 0; m < NT; ++m) sh[seg][r][m] = s[m];
    __syncthreads();
    if (seg == 0 && row < j.m.rows)
        UNROLL for (int m = 0; m < NT; ++m) if (m0 + m < J.M) {
            float t = 0.f;
            UNROLL for (int k = 0; k < SEG; ++k) t += sh[k][r][m];
            j.y[(size_t)(m0 + m + (j.ring ? (j.ring->pos & 2047) : 0)) * j.ystride + row] = t;
        }
}

DEV uint4 make_u4(unsigned a, unsigned b, unsigned c, unsigned d) { uint4 r; r.x = a; r.y = b; r.z = c; r.w = d; return r; }

// Bit-exact Tensor Core multi-job GEMM for HQ8 (m16n8k32.u8.s8) and nvfp4Tile (m16n8k16.s8.s8).
// 128 threads = 4 warps = 64 rows per CTA, BM in {8, 16, 32} tokens per CTA.
template <int BM> __global__ void k_gemm_tc(Jobs J) {
    __shared__ unsigned shB[BM][16];
    __shared__ float shXs[BM], shSum[BM];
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

    const int groups = j.m.groups;
    if (j.m.bits == 8) {
        const uint8_t *b0 = j.m.w + (size_t)rt * groups * 4224;
        for (int g = 0; g < groups; ++g) {
            const uint8_t *b = b0 + (size_t)g * 4224;
            for (int idx = tid; idx < BM * 4; idx += 128) {
                int tm = idx >> 2, c4 = idx & 3, gm = m_base + tm;
                if (gm < J.M) {
                    const QA *qp = j.q + (size_t)gm * j.qstride + g;
                    *(uint4 *)(shB[tm] + 4 * c4) = *(const uint4 *)(qp->pl + 4 * c4);
                    if (c4 == 0) { shXs[tm] = qp->xs; shSum[tm] = (float)qp->sum; }
                } else {
                    *(uint4 *)(shB[tm] + 4 * c4) = make_u4(0, 0, 0, 0);
                    if (c4 == 0) { shXs[tm] = 0.f; shSum[tm] = 0.f; }
                }
            }
            unsigned a0_h0 = ((const unsigned *)chunk(b, row0, 0, 64, 16))[t_sub];
            unsigned a2_h0 = ((const unsigned *)chunk(b, row0, 1, 64, 16))[t_sub];
            unsigned a1_h0 = ((const unsigned *)chunk(b, row1, 0, 64, 16))[t_sub];
            unsigned a3_h0 = ((const unsigned *)chunk(b, row1, 1, 64, 16))[t_sub];
            unsigned a0_h1 = ((const unsigned *)chunk(b, row0, 2, 64, 16))[t_sub];
            unsigned a2_h1 = ((const unsigned *)chunk(b, row0, 3, 64, 16))[t_sub];
            unsigned a1_h1 = ((const unsigned *)chunk(b, row1, 2, 64, 16))[t_sub];
            unsigned a3_h1 = ((const unsigned *)chunk(b, row1, 3, 64, 16))[t_sub];
            float sc0 = f16(((const uint16_t *)(b + 4096))[row0]);
            float sc1 = f16(((const uint16_t *)(b + 4096))[row1]);
            __syncthreads();

            UNROLL for (int mt = 0; mt < BM / 8; ++mt) {
                int bn = mt * 8 + r_sub;
                unsigned b0_h0 = shB[bn][t_sub], b1_h0 = shB[bn][4 + t_sub];
                unsigned b0_h1 = shB[bn][8 + t_sub], b1_h1 = shB[bn][12 + t_sub];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0_h0), "r"(a1_h0), "r"(a2_h0), "r"(a3_h0), "r"(b0_h0), "r"(b1_h0)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0_h1), "r"(a1_h1), "r"(a2_h1), "r"(a3_h1), "r"(b0_h1), "r"(b1_h1)
                );
                int c0 = mt * 8 + 2 * t_sub, c1 = c0 + 1;
                float xs0 = shXs[c0], sm0 = shSum[c0], xs1 = shXs[c1], sm1 = shSum[c1];
                acc[mt][0] = fmaf(sc0 * xs0, fmaf(j.m.off, sm0, (float)d0), acc[mt][0]);
                acc[mt][1] = fmaf(sc0 * xs1, fmaf(j.m.off, sm1, (float)d1), acc[mt][1]);
                acc[mt][2] = fmaf(sc1 * xs0, fmaf(j.m.off, sm0, (float)d2), acc[mt][2]);
                acc[mt][3] = fmaf(sc1 * xs1, fmaf(j.m.off, sm1, (float)d3), acc[mt][3]);
            }
            __syncthreads();
        }
    } else {
        const uint8_t *b0 = j.m.w + (size_t)rt * groups * 2432;
        for (int g = 0; g < groups; ++g) {
            const uint8_t *b = b0 + (size_t)g * 2432;
            for (int idx = tid; idx < BM * 4; idx += 128) {
                int tm = idx >> 2, c4 = idx & 3, gm = m_base + tm;
                if (gm < J.M) {
                    const QA *qp = j.q + (size_t)gm * j.qstride + g;
                    *(uint4 *)(shB[tm] + 4 * c4) = *(const uint4 *)(qp->nb + 4 * c4);
                    if (c4 == 0) shXs[tm] = qp->xs;
                } else {
                    *(uint4 *)(shB[tm] + 4 * c4) = make_u4(0, 0, 0, 0);
                    if (c4 == 0) shXs[tm] = 0.f;
                }
            }
            unsigned ms0 = ((const unsigned *)(b + 2048))[row0];
            unsigned ms1 = ((const unsigned *)(b + 2048))[row1];
            float s2_0 = 0.5f * ((const float *)(b + 2304))[row0 >> 2];
            float s2_1 = 0.5f * ((const float *)(b + 2304))[row1 >> 2];
            __syncthreads();

            float gacc[BM / 8][4];
            UNROLL for (int mt = 0; mt < BM / 8; ++mt)
                UNROLL for (int i = 0; i < 4; ++i) gacc[mt][i] = 0.f;

            UNROLL for (int blk = 0; blk < 4; ++blk) {
                int ch = blk >> 1, woff = (blk & 1) * 2 + (t_sub >> 1), shift = (t_sub & 1) * 4;
                unsigned raw0 = ((const unsigned *)chunk(b, row0, ch, 32, 16))[woff];
                unsigned raw1 = ((const unsigned *)chunk(b, row1, ch, 32, 16))[woff];
                unsigned a0 = e2m1x4_s8x4((raw0 >> shift) & 0x0f0f0f0fu);
                unsigned a1 = e2m1x4_s8x4((raw1 >> shift) & 0x0f0f0f0fu);
                float bsc0 = ue4m3_f32((uint8_t)(ms0 >> (8 * blk)));
                float bsc1 = ue4m3_f32((uint8_t)(ms1 >> (8 * blk)));
                UNROLL for (int mt = 0; mt < BM / 8; ++mt) {
                    unsigned bv = shB[mt * 8 + r_sub][4 * blk + t_sub];
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                        : "r"(a0), "r"(a1), "r"(bv)
                    );
                    gacc[mt][0] = fmaf((float)d0, bsc0, gacc[mt][0]);
                    gacc[mt][1] = fmaf((float)d1, bsc0, gacc[mt][1]);
                    gacc[mt][2] = fmaf((float)d2, bsc1, gacc[mt][2]);
                    gacc[mt][3] = fmaf((float)d3, bsc1, gacc[mt][3]);
                }
            }
            UNROLL for (int mt = 0; mt < BM / 8; ++mt) {
                int c0 = mt * 8 + 2 * t_sub, c1 = c0 + 1;
                float xs0 = shXs[c0], xs1 = shXs[c1];
                acc[mt][0] = fmaf(s2_0 * xs0, gacc[mt][0], acc[mt][0]);
                acc[mt][1] = fmaf(s2_0 * xs1, gacc[mt][1], acc[mt][1]);
                acc[mt][2] = fmaf(s2_1 * xs0, gacc[mt][2], acc[mt][2]);
                acc[mt][3] = fmaf(s2_1 * xs1, gacc[mt][3], acc[mt][3]);
            }
            __syncthreads();
        }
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

// --- activation quantization ------------------------------------------------------------------
// One block handles 8 groups of 64 values, one thread per 8 values.
DEV void fwht8(float *v) {
    for (int l = 1; l < 8; l <<= 1) for (int i = 0; i < 8; i += 2 * l) for (int j = i; j < i + l; ++j) { float a = v[j], b = v[j + l]; v[j] = a + b; v[j + l] = a - b; }
}
// Quantize the 64 values in v (8 per thread, thread t holds v[8t..8t+7]) of group slot g.
DEV void quant_group(const float *v, int t, int g, float (*shm)[8], signed char (*shq)[64], QA *out, bool on = true) {
    float mx = 0.f;
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    if (on) shm[g][t] = mx;
    __syncthreads();
    mx = 0.f;
    if (on) for (int i = 0; i < 8; ++i) mx = fmaxf(mx, shm[g][i]);
    float xs = mx / 127.f, inv = xs > 0.f ? 1.f / xs : 0.f;
    if (xs == 0.f) xs = 1.f;
    if (on) for (int i = 0; i < 8; ++i) {
        float q = fminf(fmaxf(v[i] * inv, -128.f), 127.f);
        shq[g][8 * t + i] = (signed char)(q >= 0.f ? (int)(q + .5f) : (int)(q - .5f));
    }
    __syncthreads();
    if (!on) return;
    const signed char *x = shq[g];
    // Each thread writes words t and t+8 of both orders.
    for (int h = 0; h < 2; ++h) {
        int k = t; unsigned w = 0;
        for (int b = 0; b < 4; ++b) w |= (unsigned)(uint8_t)x[32 * h + 8 * b + k] << (8 * b);
        out->pl[k + 8 * h] = w;
        int n = t + 8 * h, tt = n >> 1, o = n & 1; w = 0;
        for (int b = 0; b < 4; ++b) w |= (unsigned)(uint8_t)x[8 * tt + 2 * b + o] << (8 * b);
        out->nb[n] = w;
    }
    if (t == 0) { int s = 0; const unsigned *xw = (const unsigned *)x; int e = 0; for (int i = 0; i < 16; ++i) { s += dp4_ss1(xw[i]); e = dp4_ss(xw[i], xw[i], e); } out->xs = xs; out->sum = s; out->nrm = sqrtf((float)e) * xs * 1.00001f; }
}
struct QShared { float f[8][64]; float mx[8][8]; __align__(4) signed char q[8][64]; };
DEV void rotate(float *v, int t, int g, float (*f)[64], bool on = true) {
    fwht8(v);
    if (on) for (int i = 0; i < 8; ++i) f[g][8 * t + i] = v[i];
    __syncthreads();
    if (on) for (int i = 0; i < 8; ++i) v[i] = f[g][8 * i + t];
    fwht8(v);
    if (on) for (int i = 0; i < 8; ++i) f[g][8 * i + t] = v[i] * .125f;
    __syncthreads();
    if (on) for (int i = 0; i < 8; ++i) v[i] = f[g][8 * t + i];
}
// Repack one tile per block in place and losslessly: HQ8 planes become bytes, then rows interleave.
template <int bits> __global__ void k_repack(uint8_t *w) {
    int r = threadIdx.x; enum { WD = bits == 7 ? 8 : 2 * bits, RB = bits == 7 ? 32 : 8 * bits, TST = bits == 7 ? 2432 : 512 * bits + 128 };
    uint8_t *b = w + (size_t)blockIdx.x * TST; unsigned a[WD];
    for (int i = 0; i < WD; ++i) a[i] = ((unsigned *)(b + r * RB))[i];
    if (bits == 8) {
        unsigned o[WD];
        for (int h = 0; h < 2; ++h) { // source word 2*plane + h
            unsigned v[8];
            for (int i = 0; i < 8; ++i) v[i] = a[(2 * i + h) % WD];
            for (int i = 0; i < 4; ++i) { unsigned x = ((v[i] >> 4) ^ v[i + 4]) & 0x0f0f0f0fu; v[i + 4] ^= x; v[i] ^= x << 4; }
            for (int i = 0; i < 8; i += (i & 1) ? 3 : 1) { unsigned x = ((v[i] >> 2) ^ v[i + 2]) & 0x33333333u; v[i + 2] ^= x; v[i] ^= x << 2; }
            for (int i = 0; i < 8; i += 2) { unsigned x = ((v[i] >> 1) ^ v[i + 1]) & 0x55555555u; v[i + 1] ^= x; v[i] ^= x << 1; }
            for (int k = 0; k < 8; ++k) o[(k + 8 * h) % WD] = v[k];
        }
        for (int i = 0; i < WD; ++i) a[i] = o[i];
    }
    __syncthreads();
    const int cs = bits <= 3 ? 8 : 16;
    for (int i = 0; i < WD; ++i) *(unsigned *)((uint8_t *)chunk(b, r, i * 4 / cs, RB, cs) + i * 4 % cs) = a[i];
}
// x: M rows of `cols`. plain and rot may each be null.
__global__ void k_quant(const float *x, int stride, int groups, QA *plain, QA *rot) {
    __shared__ QShared S;
    int t = threadIdx.x & 7, g = threadIdx.x >> 3, m = blockIdx.y, gg = blockIdx.x * 8 + g;
    float v[8];
    bool on = gg < groups;
    for (int i = 0; i < 8; ++i) v[i] = on ? x[(size_t)m * stride + gg * 64 + 8 * t + i] : 0.f;
    if (plain) quant_group(v, t, g, S.mx, S.q, plain + (size_t)m * groups + gg, on);
    if (rot) { __syncthreads(); rotate(v, t, g, S.f, on); quant_group(v, t, g, S.mx, S.q, rot + (size_t)m * groups + gg, on); }
}

// --- hyper-connections -------------------------------------------------------------------------
// norm: out = a * inv * (1 + w), per stream of `dim`; also quantizes (no rotation). Block = 1 stream.
__global__ void k_hnorm(const float *a, const float *w, int /*streams*/, int wstreams, float *out, QA *q, int rot, const Step *ring) {
    __shared__ float ss[256]; __shared__ QShared S[4];
    if (ring) out += (size_t)(ring->pos & 2047) * HW;
    int s = blockIdx.x, t = threadIdx.x; // 256 threads x 8 values = 2048
    float v[8], z = 0.f;
    const float *src = a + (size_t)s * H + 8 * t, *ww = w + (size_t)(s % wstreams) * H + 8 * t;
    for (int i = 0; i < 8; ++i) { v[i] = src[i]; z += v[i] * v[i]; }
    ss[t] = z;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (t < l) ss[t] += ss[t + l]; __syncthreads(); }
    float inv = 1.f / sqrtf(ss[0] / (float)H + 1e-6f);
    for (int i = 0; i < 8; ++i) { v[i] = v[i] * inv * (1.f + ww[i]); if (out) out[(size_t)s * H + 8 * t + i] = v[i]; }
    int gg = t >> 3, c = gg >> 3, g = gg & 7;
    if (rot) rotate(v, t & 7, g, S[c].f);
    if (q) quant_group(v, t & 7, g, S[c].mx, S[c].q, q + (size_t)s * 32 + gg);
}
// silu(x / HC), optionally rotate, then quantize 4 groups. One block per token, 32 threads.
__global__ void k_silu_quant(const float *x, QA *q, int had) {
    __shared__ QShared S;
    int m = blockIdx.x, t = threadIdx.x & 7, g = threadIdx.x >> 3;
    float v[8];
    for (int i = 0; i < 8; ++i) { float a = x[(size_t)m * 256 + g * 64 + 8 * t + i] * (1.f / HC); v[i] = a * sigm(a); }
    if (had) rotate(v, t, g, S.f);
    quant_group(v, t, g, S.mx, S.q, q + (size_t)m * 4 + g);
}
// mean over streams of sigmoid(up) * normed, then quantize plain and rotated. 256 threads per token.
__global__ void k_hmix(const float *nr, const float *up, float *out, float *tap, QA *plain, QA *rot) {
    __shared__ QShared S[4];
    int m = blockIdx.x, t = threadIdx.x, gg = t >> 3, c = gg >> 3, g = gg & 7;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        float a = 0.f;
        for (int s = 0; s < HC; ++s) { size_t o = ((size_t)m * HC + s) * H + 8 * t + i; a += sigm(up[o]) * nr[o]; }
        v[i] = a * (1.f / HC);
        if (out) out[(size_t)m * H + 8 * t + i] = v[i];
        if (tap) tap[(size_t)m * H + 8 * t + i] = v[i];
    }
    if (plain) quant_group(v, t & 7, g, S[c].mx, S[c].q, plain + (size_t)m * 32 + gg);
    if (rot) { __syncthreads(); rotate(v, t & 7, g, S[c].f); quant_group(v, t & 7, g, S[c].mx, S[c].q, rot + (size_t)m * 32 + gg); }
}
// Fused hyper block for few tokens. k_hdown: block = (tile row of down, 4 = inj; half stream), token.
// Each block norms its whole stream, quantizes it into shared memory and writes partial products.
// down has 4 or 8 bits, inj 8; neither is rotated.
enum { PS = 8 * 260 };
__global__ void k_hdown(const float *hy, const float *w, Mat down, Mat inj, float *nr, float *part) {
    __shared__ float ss[256], sh[4][64]; __shared__ QShared S[4]; __shared__ QA qa[16];
    int c = blockIdx.x & 7, rt = blockIdx.x >> 3, m = blockIdx.y, s = c >> 1, half = c & 1, t = threadIdx.x;
    const Mat &a = rt < 4 ? down : inj;
    const int r = t & 63, sg = t >> 6, row = (rt < 4 ? rt * 64 : 0) + r, tw = 512 * a.bits; const bool on = row < a.rows;
    float v[8], n[8], z = 0.f;
    const float *src = hy + ((size_t)m * HC + s) * H + 8 * t, *ww = w + s * H + 8 * t;
    // Everything this thread reads is requested before the first barrier, so it waits for memory about once.
    Grp wg[4]; uint16_t ws[4];
    if (on) UNROLL for (int k = 0; k < 4; ++k) {
        const uint8_t *b = a.w + ((size_t)(row >> 6) * a.groups + c * 16 + sg + 4 * k) * (tw + 128);
        if (a.bits == 4) group_load<4>(wg[k], b, r); else group_load<8>(wg[k], b, r);
        ws[k] = ((const uint16_t *)(b + tw))[r];
    }
    UNROLL for (int i = 0; i < 8; ++i) n[i] = ww[i];
    UNROLL for (int i = 0; i < 8; ++i) { v[i] = src[i]; z += v[i] * v[i]; }
    ss[t] = z;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (t < l) ss[t] += ss[t + l]; __syncthreads(); }
    float inv = 1.f / sqrtf(ss[0] / (float)H + 1e-6f);
    int gg = t >> 3; bool mine = (gg >> 4) == half;
    UNROLL for (int i = 0; i < 8; ++i) { v[i] = v[i] * inv * (1.f + n[i]); if (!rt && mine) nr[((size_t)m * HC + s) * H + 8 * t + i] = v[i]; }
    quant_group(v, t & 7, gg & 7, S[gg >> 3].mx, S[gg >> 3].q, &qa[gg & 15], mine);
    __syncthreads();
    float y = 0.f;
    if (on) UNROLL for (int k = 0; k < 4; ++k) {
        const QA &x = qa[sg + 4 * k]; int acc = 0; const int mi = 0;
        if (a.bits == 4) group_acc<4, 1>(wg[k], &x, &mi, &acc); else group_acc<8, 1>(wg[k], &x, &mi, &acc);
        y += f16(ws[k]) * x.xs * ((float)acc + a.off * (float)x.sum);
    }
    sh[sg][r] = y;
    __syncthreads();
    if (!sg && on) part[(size_t)m * PS + c * 260 + rt * 64 + r] = sh[0][r] + sh[1][r] + sh[2][r] + sh[3][r];
}
// k_hup: block = (output group, token), 256 threads = 4 streams x 64 rows. Finishes down, applies silu,
// up, sigmoid gate and stream mean, then quantizes the group plain and rotated. A 4-bit up is stored rotated.
template <int UB> __global__ void k_hup(const float *part, const float *nr, Mat up, int has_inj, float *inj, float *out, QA *plain, QA *rot) {
    __shared__ float f[256], a4[4][64]; __shared__ QShared S; __shared__ QA qa[4];
    int g = blockIdx.x, m = blockIdx.y, t = threadIdx.x, s = t >> 6, r = t & 63;
    const float *p = part + (size_t)m * PS;
    const int uw = 512 * UB; const uint8_t *ub = up.w + ((size_t)(s * (H / 64) + g) * up.groups) * (uw + 128);
    Grp wg[4]; uint16_t ws[4]; const float nv = nr[((size_t)m * HC + s) * H + g * 64 + r]; // requested first, as in k_hdown
    UNROLL for (int k = 0; k < 4; ++k) { group_load<UB>(wg[k], ub + k * (uw + 128), r); ws[k] = ((const uint16_t *)(ub + k * (uw + 128) + uw))[r]; }
    float x = 0.f;
    UNROLL for (int c = 0; c < 8; ++c) x += p[c * 260 + t];
    f[t] = x;
    if (!g && has_inj && t < HC) { float y = 0.f; UNROLL for (int c = 0; c < 8; ++c) y += p[c * 260 + 256 + t]; inj[m * HC + t] = y; }
    __syncthreads();
    float v[8]; bool on = t < 32;
    UNROLL for (int i = 0; i < 8; ++i) { float b = on ? f[8 * t + i] * (1.f / HC) : 0.f; v[i] = b * sigm(b); }
    if (UB == 4) rotate(v, t & 7, (t >> 3) & 3, S.f, on);
    quant_group(v, t & 7, (t >> 3) & 3, S.mx, S.q, &qa[(t >> 3) & 3], on);
    __syncthreads();
    float y = 0.f;
    UNROLL for (int k = 0; k < 4; ++k) { int acc = 0; const int mi = 0; group_acc<UB, 1>(wg[k], qa + k, &mi, &acc); y = fmaf(f16(ws[k]) * qa[k].xs, fmaf(up.off, (float)qa[k].sum, (float)acc), y); }
    a4[s][r] = sigm(y) * nv;
    __syncthreads();
    on = t < 8;
    UNROLL for (int i = 0; i < 8; ++i) {
        v[i] = on ? (a4[0][8 * t + i] + a4[1][8 * t + i] + a4[2][8 * t + i] + a4[3][8 * t + i]) * (1.f / HC) : 0.f;
        if (out && on) out[(size_t)m * H + g * 64 + 8 * t + i] = v[i];
    }
    __syncthreads();
    if (plain) quant_group(v, t & 7, 0, S.mx, S.q, plain + (size_t)m * 32 + g, on);
    if (rot) {
        __syncthreads();
        rotate(v, t & 7, 0, S.f, on);
        quant_group(v, t & 7, 0, S.mx, S.q, rot + (size_t)m * 32 + g, on);
    }
}
__global__ void k_inject(float *hy, const float *br, const float *inj, int M) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, m = id / H, i = id % H;
    if (m >= M) return;
    float b = br[(size_t)m * H + i];
    for (int s = 0; s < HC; ++s) hy[((size_t)m * HC + s) * H + i] += 2.f * sigm(inj[m * HC + s] * (1.f / HC)) * b;
}

// --- Gated DeltaNet ----------------------------------------------------------------------------
// One block per value head, 512 threads = 128 rows x 4 column segments. cv points at the first new
// row of the conv ring, so cv[-1..-3] are the history rows. The first np updates in pend (decay,
// k[128], d[128] per head and token) are applied to rec first. With defer, this call's updates are
// appended to pend and rec stays behind, so rejecting draft tokens only lowers the pending count and
// the 2 MB state is written only on a flush. The arithmetic does not depend on when flushes happen.
enum { PU = 260 }; // floats per pending update: decay, 3 unused, k[128], d[128]
template <int PC> DEV void deltanet_body(const float *cv, const float *cw, const float *a, const float *b, const float *z,
                           const float *alog, const float *dtb, const float *nw, float *rec, float *pend, const Step *st, int defer, float *out, int M, float *hist, QA *qout, int rot_out) {
    const Row *w0 = (const Row *)st + blockIdx.y; const Step c0 = PC ? w0->s : *st; const int np = c0.np, flush = c0.flush, base = flush ? 0 : np;
    if (PC && !w0->n) return; // the block of a chat's first row runs all its rows
    int y_off = 0;
    if (PC) { const int y = blockIdx.y; y_off = y; M = w0->n; cv += (size_t)y * HW; a += y * 32; b += y * 32; z += (size_t)y * 4096; out += (size_t)y * 4096; hist += (size_t)w0->slot * CR * HW; rec += (size_t)w0->slot * 32 * 128 * 128; pend += (size_t)w0->slot * SPEND * 32 * PU; }
    else cv += (size_t)(c0.pos & 2047) * HW;
    __shared__ float q[128], k[128], vv[128], part[4][128];
    __shared__ QShared QS;
    int hv = blockIdx.x, hk = hv >> 1, j = threadIdx.x & 127, sg = threadIdx.x >> 7;
    float r[32];
    float *rj = rec + ((size_t)hv * 128 + j) * 128 + sg * 32;
    ld4(r, rj, 32);
    float nea = -expf(alog[hv]), db = dtb[hv];
    for (int m = 0; m < np; ++m) {
        const float *u = pend + ((size_t)m * 32 + hv) * PU; float dc = u[0], d = u[132 + j], kv[32]; ld4(kv, u + 4 + sg * 32, 32);
        UNROLL for (int i = 0; i < 32; ++i) r[i] = fmaf(kv[i], d, r[i] * dc);
    }
    if (np && defer && flush) st4(rj, r, 32);
    __syncthreads(); // pend is rewritten below
    for (int m = 0; m < M; ++m) {
        if (sg < 3) {
            int ch = (sg == 0 ? hk * 128 : sg == 1 ? 2048 + hk * 128 : 4096 + hv * 128) + j;
            float s = 0.f;
            if (PC) { // older rows from this step or the slot's ring, then the new one, which is stored; two heads share q and k, one of them stores
                const float x = cv[(size_t)m * HW + ch];
                UNROLL for (int t = 0; t < 3; ++t) { const int o = m - 3 + t; s += (o < 0 ? hist[(size_t)((c0.pos + o) & (CR - 1)) * HW + ch] : cv[(size_t)o * HW + ch]) * cw[ch * 4 + t]; }
                s += x * cw[ch * 4 + 3]; if (sg == 2 || !(hv & 1)) hist[(size_t)((c0.pos + m) & (CR - 1)) * HW + ch] = x;
            } else UNROLL for (int t = 0; t < 4; ++t) s += cv[(ptrdiff_t)(m - 3 + t) * HW + ch] * cw[ch * 4 + t];
            s *= sigm(s);
            (sg == 0 ? q : sg == 1 ? k : vv)[j] = s;
            part[sg][j] = s * s;
        }
        __syncthreads();
        // Sum squares of q and k by a tree over 128 entries.
        for (int l = 64; l; l >>= 1) { if (sg < 2 && j < l) part[sg][j] += part[sg][j + l]; __syncthreads(); }
        float iq = (1.f / sqrtf(128.f)) / sqrtf(part[0][0] + 1e-6f), ik = 1.f / sqrtf(part[1][0] + 1e-6f);
        float beta = sigm(b[m * 32 + hv]), ax = a[m * 32 + hv] + db;
        float sp = ax > 20.f ? ax : ax < -20.f ? expf(ax) : log1pf(expf(ax)), decay = expf(nea * sp);
        __syncthreads();
        float s = 0.f;
        UNROLL for (int i = 0; i < 32; ++i) { r[i] *= decay; s += r[i] * (k[sg * 32 + i] * ik); }
        part[sg][j] = s;
        __syncthreads();
        float d = (vv[j] - (part[0][j] + part[1][j] + part[2][j] + part[3][j])) * beta, o = 0.f;
        if (defer) { float *u = pend + ((size_t)(base + m) * 32 + hv) * PU; if (!sg) { if (!j) u[0] = decay; u[4 + j] = k[j] * ik; u[132 + j] = d; } }
        UNROLL for (int i = 0; i < 32; ++i) { r[i] = fmaf(k[sg * 32 + i] * ik, d, r[i]); o += r[i] * (q[sg * 32 + i] * iq); }
        __syncthreads();
        part[sg][j] = o;
        __syncthreads();
        float oj = part[0][j] + part[1][j] + part[2][j] + part[3][j];
        __syncthreads();
        if (sg == 0) { part[0][j] = oj * oj; vv[j] = oj; }
        __syncthreads();
        for (int l = 64; l; l >>= 1) { if (sg == 0 && j < l) part[0][j] += part[0][j + l]; __syncthreads(); }
        if (sg == 0) {
            float fv = vv[j] / sqrtf(part[0][0] / 128.f + 1e-6f) * nw[j] * sigm(z[((size_t)m * 32 + hv) * 128 + j]);
            if (qout) vv[j] = fv;
            else out[((size_t)m * 32 + hv) * 128 + j] = fv;
        }
        __syncthreads();
        if (qout) {
            int tid = threadIdx.x, qt = tid & 7, qg = tid >> 3;
            bool on = tid < 16;
            float qv[8];
            UNROLL for (int i = 0; i < 8; ++i) qv[i] = on ? vv[qg * 64 + 8 * qt + i] : 0.f;
            if (rot_out) rotate(qv, qt, qg & 7, QS.f, on);
            quant_group(qv, qt, qg & 7, QS.mx, QS.q, qout + (size_t)(y_off + m) * 64 + hv * 2 + qg, on);
            __syncthreads();
        }
    }
    if (!defer) st4(rj, r, 32);
}

template <int PC> __global__ __launch_bounds__(512, 1) void k_deltanet(const float *cv, const float *cw, const float *a, const float *b, const float *z,
                           const float *alog, const float *dtb, const float *nw, float *rec, float *pend, const Step *st, int defer, float *out, int M, float *hist) {
    deltanet_body<PC>(cv, cw, a, b, z, alog, dtb, nw, rec, pend, st, defer, out, M, hist, nullptr, 0);
}

template <int PC> __global__ __launch_bounds__(512, 1) void k_deltanet_q(const float *cv, const float *cw, const float *a, const float *b, const float *z,
                           const float *alog, const float *dtb, const float *nw, float *rec, float *pend, const Step *st, int defer, float *out, int M, float *hist, QA *qout, int rot_out) {
    deltanet_body<PC>(cv, cw, a, b, z, alog, dtb, nw, rec, pend, st, defer, out, M, hist, qout, rot_out);
}

// --- attention -----------------------------------------------------------------------------------
DEV float inv_freq(int k) { return expf(-(float)(2 * k) / 64.f * 16.11809565f); }
// k: normalize and rotate, write K and V rows at pos. One block per (token, kv head), 256 threads.
// cos and sin of position / 1e7^(2k/64), k = 0..31
DEV void kv_body(const float *kr, const float *vr, const float *kn, float *Kc, float *Vc, int pos, size_t part, const float2 *rope) {
    __shared__ float x[256], ss[256];
    int m = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float v = kr[(size_t)m * 512 + h * 256 + i];
    ss[i] = v * v;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) ss[i] += ss[i + l]; __syncthreads(); }
    v = v / sqrtf(ss[0] / 256.f + 1e-6f) * (1.f + kn[i]);
    x[i] = v;
    __syncthreads();
    if (i < 64) {
        const float2 w = rope[pos * 32 + (i & 31)]; const float c = w.x, s = w.y;
        v = i < 32 ? x[i] * c - x[i + 32] * s : x[i] * c + x[i - 32] * s;
    }
    size_t o = ((part + pos) * 2 + h) * 256 + i;
    Kc[o] = v; Vc[o] = vr[(size_t)m * 512 + h * 256 + i];
}
template <int PC> __global__ void k_kv(const float *kr, const float *vr, const float *kn, float *Kc, float *Vc, const Step *st, const float2 *rope) {
    const Row *w0 = (const Row *)st + blockIdx.x;
    kv_body(kr, vr, kn, Kc, Vc, PC ? w0->s.pos : st->pos + blockIdx.x, PC ? (size_t)w0->slot * MAXPOS : 0, rope);
}
__global__ void k_kv_par(const float *kr, const float *vr, const float *kn, float *Kc, float *Vc, const Step *st, const float2 *rope, int maxpos) {
    const Row *w0 = (const Row *)st + blockIdx.x;
    kv_body(kr, vr, kn, Kc, Vc, w0->s.pos, (size_t)w0->slot * maxpos, rope);
}
// One block per (query head, token). Online 32-position tiled FlashAttention (zero MAXPOS shared-memory cap).
DEV void attn_body(const float *qg, const float *qn, const float *Kc, const float *Vc, float *out, int pos, const float2 *rope) {
    __shared__ float q[256], ss[256], sc[32];
    int hq = blockIdx.x, m = blockIdx.y, i = threadIdx.x, hk = hq >> 3, L = pos + 1;
    const float *qr = qg + ((size_t)m * 16 + hq) * 512;
    float v = qr[i];
    ss[i] = v * v;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) ss[i] += ss[i + l]; __syncthreads(); }
    q[i] = v = v / sqrtf(ss[0] / 256.f + 1e-6f) * (1.f + qn[i]);
    __syncthreads();
    if (i < 64) {
        const float2 w = rope[pos * 32 + (i & 31)]; const float c = w.x, s = w.y;
        v = i < 32 ? q[i] * c - q[i + 32] * s : q[i] * c + q[i - 32] * s;
    }
    __syncthreads();
    q[i] = v;
    __syncthreads();
    float mx = -1e30f, sum_e = 0.f, acc = 0.f;
    int lane = i & 7, p0 = i >> 3;
    for (int it = 0; it <= (L - 1) / 32; ++it) {
        int pBase = 32 * it, p = pBase + p0, cnt = L - pBase < 32 ? L - pBase : 32;
        float d = 0.f;
        if (p < L) { const float *kp = Kc + ((size_t)p * 2 + hk) * 256 + lane * 32; float kv[32]; ld4(kv, kp, 32); UNROLL for (int t = 0; t < 32; ++t) d += q[lane * 32 + t] * kv[t]; }
        ss[i] = d;
        __syncthreads();
        if (lane == 0 && p0 < cnt) { for (int t = 1; t < 8; ++t) d += ss[i + t]; sc[p0] = d * (1.f / 16.f); }
        __syncthreads();
        float tmx = mx, my_sc = i < cnt ? sc[i] : 0.f;
        for (int t = 0; t < cnt; ++t) tmx = fmaxf(tmx, sc[t]);
        float alpha = mx > -1e29f ? expf(mx - tmx) : 0.f;
        mx = tmx;
        __syncthreads();
        if (i < cnt) sc[i] = expf(my_sc - mx);
        __syncthreads();
        acc *= alpha; sum_e *= alpha;
        float te = 0.f;
        for (int t = 0; t < cnt; ++t) { float w = sc[t]; te += w; acc += w * Vc[((size_t)(pBase + t) * 2 + hk) * 256 + i]; }
        sum_e += te;
        __syncthreads();
    }
    out[((size_t)m * 16 + hq) * 256 + i] = acc * (1.f / sum_e) * sigm(qr[256 + i]);
}
template <int PC> __global__ void k_attn(const float *qg, const float *qn, const float *Kc, const float *Vc, float *out, const Step *st, int off, const float2 *rope) {
    const Row *w0 = (const Row *)st + blockIdx.y;
    const size_t part = PC ? (size_t)w0->slot * MAXPOS * 512 : 0;
    attn_body(qg, qn, Kc + part, Vc + part, out, PC ? w0->s.pos : st->pos + off + blockIdx.y, rope);
}
__global__ void k_attn_par(const float *qg, const float *qn, const float *Kc, const float *Vc, float *out, const Step *st, const float2 *rope, int maxpos) {
    const Row *w0 = (const Row *)st + blockIdx.y;
    const size_t part = (size_t)w0->slot * maxpos * 512;
    attn_body(qg, qn, Kc + part, Vc + part, out, w0->s.pos, rope);
}
// k_attn for prompt chunks: one block per (four query heads, token). Every sum keeps k_attn's order, so the results are the same bits.
enum { AQ = 4 };
__global__ void k_attnw(const float *qg, const float *qn, const float *Kc, const float *Vc, float *out, const Step *st, const float2 *rope) {
    const int pos = st->pos;
    __shared__ __align__(16) float q[AQ][256]; __shared__ float ss[AQ][256], sc[AQ][32];
    const int m = blockIdx.y, i = threadIdx.x, L = pos + m + 1, hk = blockIdx.x * AQ >> 3;
    const float *qr = qg + ((size_t)m * 16 + blockIdx.x * AQ) * 512;
    float v[AQ];
    UNROLL for (int n = 0; n < AQ; ++n) { v[n] = qr[n * 512 + i]; ss[n][i] = v[n] * v[n]; }
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) UNROLL for (int n = 0; n < AQ; ++n) ss[n][i] += ss[n][i + l]; __syncthreads(); }
    UNROLL for (int n = 0; n < AQ; ++n) q[n][i] = v[n] = v[n] / sqrtf(ss[n][0] / 256.f + 1e-6f) * (1.f + qn[i]);
    __syncthreads();
    if (i < 64) {
        const float2 w = rope[(pos + m) * 32 + (i & 31)]; const float c = w.x, s = w.y;
        UNROLL for (int n = 0; n < AQ; ++n) v[n] = i < 32 ? q[n][i] * c - q[n][i + 32] * s : q[n][i] * c + q[n][i - 32] * s;
    }
    __syncthreads();
    UNROLL for (int n = 0; n < AQ; ++n) q[n][i] = v[n];
    __syncthreads();
    float mx[AQ], sum_e[AQ], acc[AQ];
    UNROLL for (int n = 0; n < AQ; ++n) { mx[n] = -1e30f; sum_e[n] = 0.f; acc[n] = 0.f; }
    const int lane = i & 7, p0 = i >> 3;
    float ql[AQ][32]; UNROLL for (int n = 0; n < AQ; ++n) ld4(ql[n], q[n] + lane * 32, 32);
    const float *vp = Vc + hk * 256 + i;
    for (int it = 0; it <= (L - 1) / 32; ++it) {
        const int pBase = 32 * it, p = pBase + p0, cnt = L - pBase < 32 ? L - pBase : 32;
        float d[AQ]; UNROLL for (int n = 0; n < AQ; ++n) d[n] = 0.f;
        if (p < L) {
            float kv[32]; ld4(kv, Kc + ((size_t)p * 2 + hk) * 256 + lane * 32, 32);
            UNROLL for (int t = 0; t < 32; ++t) UNROLL for (int n = 0; n < AQ; ++n) d[n] += ql[n][t] * kv[t];
        }
        UNROLL for (int n = 0; n < AQ; ++n) ss[n][i] = d[n];
        __syncthreads();
        if (lane == 0 && p0 < cnt) UNROLL for (int n = 0; n < AQ; ++n) { UNROLL for (int t = 1; t < 8; ++t) d[n] += ss[n][i + t]; sc[n][p0] = d[n] * (1.f / 16.f); }
        __syncthreads();
        float tmx[AQ], alpha[AQ], my_sc[AQ];
        UNROLL for (int n = 0; n < AQ; ++n) {
            my_sc[n] = i < cnt ? sc[n][i] : 0.f;
            tmx[n] = mx[n];
            for (int t = 0; t < cnt; ++t) tmx[n] = fmaxf(tmx[n], sc[n][t]);
            alpha[n] = mx[n] > -1e29f ? expf(mx[n] - tmx[n]) : 0.f;
            mx[n] = tmx[n];
        }
        __syncthreads();
        if (i < cnt) UNROLL for (int n = 0; n < AQ; ++n) sc[n][i] = expf(my_sc[n] - mx[n]);
        __syncthreads();
        float te[AQ];
        UNROLL for (int n = 0; n < AQ; ++n) { acc[n] *= alpha[n]; sum_e[n] *= alpha[n]; te[n] = 0.f; }
        for (int t = 0; t < cnt; ++t) {
            const float x = vp[(size_t)(pBase + t) * 512];
            UNROLL for (int n = 0; n < AQ; ++n) { float w = sc[n][t]; te[n] += w; acc[n] += w * x; }
        }
        UNROLL for (int n = 0; n < AQ; ++n) sum_e[n] += te[n];
        __syncthreads();
    }
    UNROLL for (int n = 0; n < AQ; ++n) out[((size_t)m * 16 + blockIdx.x * AQ + n) * 256 + i] = acc[n] * (1.f / sum_e[n]) * sigm(qr[n * 512 + 256 + i]);
}

// --- INT8 64k+ QSA KV cache (520 B/token: int8[512] + float[2] scales) + fused QA epilogue ---
DEV void kv_body_i8(const float *kr, const float *vr, const float *kn, uint8_t *Kbuf, uint8_t *Vbuf,
                    int pos, size_t slot_off, size_t total_cap, const float2 *rope) {
    __shared__ float x[256], ss[256];
    int m = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float v = kr[(size_t)m * 512 + h * 256 + i];
    ss[i] = v * v;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) ss[i] += ss[i + l]; __syncthreads(); }
    v = v / sqrtf(ss[0] / 256.f + 1e-6f) * (1.f + kn[i]);
    x[i] = v;
    __syncthreads();
    if (i < 64) {
        const float2 w = rope[pos * 32 + (i & 31)]; const float c = w.x, s = w.y;
        v = i < 32 ? x[i] * c - x[i + 32] * s : x[i] * c + x[i - 32] * s;
    }
    __syncthreads();
    ss[i] = fabsf(v);
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) ss[i] = fmaxf(ss[i], ss[i + l]); __syncthreads(); }
    float ks = ss[0] * (1.f / 127.f), iks = ks > 0.f ? 1.f / ks : 0.f;
    float qk = fminf(fmaxf(rintf(v * iks), -127.f), 127.f);

    float vv = vr[(size_t)m * 512 + h * 256 + i];
    __syncthreads();
    ss[i] = fabsf(vv);
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) ss[i] = fmaxf(ss[i], ss[i + l]); __syncthreads(); }
    float vs = ss[0] * (1.f / 127.f), ivs = vs > 0.f ? 1.f / vs : 0.f;
    float qv = fminf(fmaxf(rintf(vv * ivs), -127.f), 127.f);

    size_t head_idx = (slot_off + (size_t)pos) * 2 + (size_t)h;
    signed char *Kq = (signed char *)Kbuf + head_idx * 256;
    signed char *Vq = (signed char *)Vbuf + head_idx * 256;
    Kq[i] = (signed char)(int)qk;
    Vq[i] = (signed char)(int)qv;
    if (i == 0) {
        ((float *)(Kbuf + total_cap * 512))[head_idx] = ks;
        ((float *)(Vbuf + total_cap * 512))[head_idx] = vs;
    }
}

__global__ void k_kv_i8(const float *kr, const float *vr, const float *kn, uint8_t *Kbuf, uint8_t *Vbuf,
                        const Step *st, const float2 *rope, int maxpos) {
    kv_body_i8(kr, vr, kn, Kbuf, Vbuf, st->pos + blockIdx.x, 0, (size_t)maxpos, rope);
}

__global__ void k_kv_par_i8(const float *kr, const float *vr, const float *kn, uint8_t *Kbuf, uint8_t *Vbuf,
                            const Step *st, const float2 *rope, int maxpos, int nslots) {
    const Row *w0 = (const Row *)st + blockIdx.x;
    kv_body_i8(kr, vr, kn, Kbuf, Vbuf, w0->s.pos, (size_t)w0->slot * (size_t)maxpos, (size_t)nslots * (size_t)maxpos, rope);
}

DEV void ld_i8_32(float *dst, const signed char *src, float sc) {
    uint4 u0 = *(const uint4 *)src, u1 = *(const uint4 *)(src + 16);
    const unsigned w[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
    UNROLL for (int k = 0; k < 8; ++k) {
        unsigned v = w[k];
        dst[4 * k + 0] = (float)(signed char)(v & 0xffu) * sc;
        dst[4 * k + 1] = (float)(signed char)((v >> 8) & 0xffu) * sc;
        dst[4 * k + 2] = (float)(signed char)((v >> 16) & 0xffu) * sc;
        dst[4 * k + 3] = (float)(signed char)(v >> 24) * sc;
    }
}

// 256 positions between two rounds of waiting: a thread scores a whole position, the running maximum is taken per group of 32 positions.
DEV void attn_body_i8(const float *qg, const float *qn, const uint8_t *Kbuf, const uint8_t *Vbuf,
                      float *out, int pos, size_t slot_off, size_t total_cap, const float2 *rope,
                      QA *qout, int rot_out) {
    enum { G = 8 }; // groups of 32 positions
    __shared__ __align__(16) float q[256], sc[256], sv[256];
    __shared__ float al[G], gm[G];
    __shared__ QShared QS;
    const int hq = blockIdx.x, m = blockIdx.y, i = threadIdx.x, hk = hq >> 3, L = pos + 1;
    const float *qr = qg + ((size_t)m * 16 + hq) * 512;
    float v = qr[i];
    sc[i] = v * v;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) sc[i] += sc[i + l]; __syncthreads(); }
    q[i] = v = v / sqrtf(sc[0] / 256.f + 1e-6f) * (1.f + qn[i]);
    __syncthreads();
    if (i < 64) {
        const float2 w = rope[pos * 32 + (i & 31)]; const float c = w.x, s = w.y;
        v = i < 32 ? q[i] * c - q[i + 32] * s : q[i] * c + q[i - 32] * s;
    }
    __syncthreads();
    q[i] = v;
    __syncthreads();

    const signed char *Kq_base = (const signed char *)Kbuf + (slot_off * 2 + (size_t)hk) * 256;
    const signed char *Vq_base = (const signed char *)Vbuf + (slot_off * 2 + (size_t)hk) * 256;
    const float *Ks_base = (const float *)(Kbuf + total_cap * 512) + slot_off * 2 + (size_t)hk;
    const float *Vs_base = (const float *)(Vbuf + total_cap * 512) + slot_off * 2 + (size_t)hk;

    float mx = -1e30f, sum = 0.f, acc = 0.f; // mx and sum: thread 0 only
    for (int pBase = 0; pBase < L; pBase += 256) {
        const int p = pBase + i, cnt = L - pBase < 256 ? L - pBase : 256, groups = (cnt + 31) / 32;
        float d = -__builtin_inff();
        if (p < L) {
            const float ks = Ks_base[(size_t)p * 2];
            for (int lane = 0; lane < 8; ++lane) {
                float kv[32], e = 0.f; ld_i8_32(kv, Kq_base + (size_t)p * 512 + lane * 32, ks);
                const float4 *ql = (const float4 *)(q + lane * 32);
                UNROLL for (int t = 0; t < 32; t += 4) { const float4 x = ql[t / 4]; e += x.x * kv[t]; e += x.y * kv[t + 1]; e += x.z * kv[t + 2]; e += x.w * kv[t + 3]; }
                d = lane ? d + e : e;
            }
            d *= 1.f / 16.f;
        }
        sc[i] = d;
        __syncthreads();
        if (i < G) { float x = -__builtin_inff(); for (int t = 0; t < 32; ++t) x = fmaxf(x, sc[i * 32 + t]); gm[i] = x; }
        __syncthreads();
        if (!i) for (int k = 0; k < groups; ++k) { const float old = mx; mx = fmaxf(mx, gm[k]); al[k] = old > -1e29f ? expf(old - mx) : 0.f; gm[k] = mx; }
        __syncthreads();
        if (p < L) { const float w = expf(d - gm[i / 32]); sc[i] = w; sv[i] = w * Vs_base[(size_t)p * 2]; } else sc[i] = 0.f;
        __syncthreads();
        if (i < G) { float te = 0.f; for (int t = 0; t < 32; ++t) te += sc[i * 32 + t]; gm[i] = te; }
        const signed char *vp = Vq_base + (size_t)pBase * 512 + i;
        for (int g = 0; g < groups; ++g) {
            acc *= al[g];
            const int n = cnt - 32 * g < 32 ? cnt - 32 * g : 32;
            for (int t = 0; t < n; ++t) acc += sv[32 * g + t] * (float)vp[(size_t)(32 * g + t) * 512];
        }
        __syncthreads();
        if (!i) for (int k = 0; k < groups; ++k) sum = sum * al[k] + gm[k];
        __syncthreads();
    }
    if (!i) gm[0] = sum;
    __syncthreads();
    float fv = acc * (1.f / gm[0]) * sigm(qr[256 + i]);
    if (qout) {
        q[i] = fv;
        __syncthreads();
        int qt = i & 7, qg = i >> 3;
        bool on = i < 32;
        float qv[8];
        UNROLL for (int k = 0; k < 8; ++k) qv[k] = on ? q[qg * 64 + 8 * qt + k] : 0.f;
        if (rot_out) rotate(qv, qt, qg & 7, QS.f, on);
        quant_group(qv, qt, qg & 7, QS.mx, QS.q, qout + (size_t)m * 64 + hq * 4 + qg, on);
    } else {
        out[((size_t)m * 16 + hq) * 256 + i] = fv;
    }
}

__global__ void k_attn_i8(const float *qg, const float *qn, const uint8_t *Kbuf, const uint8_t *Vbuf,
                          float *out, const Step *st, int off, const float2 *rope, int maxpos, QA *qout, int rot_out) {
    attn_body_i8(qg, qn, Kbuf, Vbuf, out, st->pos + off + blockIdx.y, 0, (size_t)maxpos, rope, qout, rot_out);
}

__global__ void k_attn_par_i8(const float *qg, const float *qn, const uint8_t *Kbuf, const uint8_t *Vbuf,
                              float *out, const Step *st, const float2 *rope, int maxpos, int nslots, QA *qout, int rot_out) {
    const Row *w0 = (const Row *)st + blockIdx.y;
    attn_body_i8(qg, qn, Kbuf, Vbuf, out, w0->s.pos, (size_t)w0->slot * (size_t)maxpos, (size_t)nslots * (size_t)maxpos, rope, qout, rot_out);
}

// k_attn_i8 for prompt chunks: one block per (key head with its 8 query heads, token), so that one read of the keys and values serves 8 queries.
// Every sum keeps k_attn_i8's order, so the results are the same bits. With few tokens k_attn_i8 is faster, because it keeps more blocks busy.
__global__ void k_attnw_i8(const float *qg, const float *qn, const uint8_t *Kbuf, const uint8_t *Vbuf,
                           float *out, const Step *st, const float2 *rope, int maxpos) {
    enum { N = 8, G = 8 }; // queries; groups of 32 positions between two waits; the running maximum is taken group by group, as in k_attn_i8
    __shared__ __align__(16) float q[N][256], sc[256][N], sv[256][N], al[G][N];
    __shared__ float gm[G][N], mxs[N], sum[N];
    const int i = threadIdx.x, hk = blockIdx.x, m = blockIdx.y, pos = st->pos + m, L = pos + 1;
    const float *qr = qg + ((size_t)m * 16 + hk * N) * 512;
    float v[N], g[N];
    UNROLL for (int n = 0; n < N; ++n) { v[n] = qr[n * 512 + i]; g[n] = qr[n * 512 + 256 + i]; sc[i][n] = v[n] * v[n]; }
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (i < l) UNROLL for (int n = 0; n < N; ++n) sc[i][n] += sc[i + l][n]; __syncthreads(); }
    UNROLL for (int n = 0; n < N; ++n) q[n][i] = v[n] = v[n] / sqrtf(sc[0][n] / 256.f + 1e-6f) * (1.f + qn[i]);
    __syncthreads();
    if (i < 64) {
        const float2 w = rope[pos * 32 + (i & 31)]; const float c = w.x, s = w.y;
        UNROLL for (int n = 0; n < N; ++n) v[n] = i < 32 ? q[n][i] * c - q[n][i + 32] * s : q[n][i] * c + q[n][i - 32] * s;
    }
    __syncthreads();
    UNROLL for (int n = 0; n < N; ++n) q[n][i] = v[n];
    if (i < N) { mxs[i] = -1e30f; sum[i] = 0.f; }
    __syncthreads();

    const signed char *Kq_base = (const signed char *)Kbuf + (size_t)hk * 256, *Vq_base = (const signed char *)Vbuf + (size_t)hk * 256;
    const float *Ks_base = (const float *)(Kbuf + (size_t)maxpos * 512) + hk, *Vs_base = (const float *)(Vbuf + (size_t)maxpos * 512) + hk;
    float acc[N]; UNROLL for (int n = 0; n < N; ++n) acc[n] = 0.f;
    for (int pBase = 0; pBase < L; pBase += 256) {
        const int p = pBase + i, cnt = L - pBase < 256 ? L - pBase : 256, groups = (cnt + 31) / 32;
        float d[N]; UNROLL for (int n = 0; n < N; ++n) d[n] = -__builtin_inff();
        if (p < L) {
            const float ks = Ks_base[(size_t)p * 2];
            for (int lane = 0; lane < 8; ++lane) {
                float kv[32], e[N]; ld_i8_32(kv, Kq_base + (size_t)p * 512 + lane * 32, ks);
                UNROLL for (int n = 0; n < N; ++n) {
                    const float4 *ql = (const float4 *)(q[n] + lane * 32); e[n] = 0.f;
                    UNROLL for (int t = 0; t < 32; t += 4) { const float4 x = ql[t / 4]; e[n] += x.x * kv[t]; e[n] += x.y * kv[t + 1]; e[n] += x.z * kv[t + 2]; e[n] += x.w * kv[t + 3]; }
                }
                UNROLL for (int n = 0; n < N; ++n) d[n] = lane ? d[n] + e[n] : e[n];
            }
            UNROLL for (int n = 0; n < N; ++n) d[n] *= 1.f / 16.f;
        }
        UNROLL for (int n = 0; n < N; ++n) sc[i][n] = d[n];
        __syncthreads();
        for (int k = i; k < G * N; k += 256) { float mx = -__builtin_inff(); const int b = k / N * 32, n = k % N; for (int t = 0; t < 32; ++t) mx = fmaxf(mx, sc[b + t][n]); gm[k / N][n] = mx; }
        __syncthreads();
        if (i < N) {
            float mx = mxs[i];
            for (int k = 0; k < groups; ++k) { const float old = mx; mx = fmaxf(mx, gm[k][i]); al[k][i] = old > -1e29f ? expf(old - mx) : 0.f; gm[k][i] = mx; }
            mxs[i] = mx;
        }
        __syncthreads();
        if (p < L) {
            const float vs = Vs_base[(size_t)p * 2];
            UNROLL for (int n = 0; n < N; ++n) { const float w = expf(d[n] - gm[i / 32][n]); sc[i][n] = w; sv[i][n] = w * vs; }
        } else UNROLL for (int n = 0; n < N; ++n) sc[i][n] = 0.f;
        __syncthreads();
        for (int k = i; k < G * N; k += 256) { float te = 0.f; const int b = k / N * 32, n = k % N; for (int t = 0; t < 32; ++t) te += sc[b + t][n]; gm[k / N][n] = te; }
        __syncthreads();
        if (i < N) for (int k = 0; k < groups; ++k) sum[i] = sum[i] * al[k][i] + gm[k][i];
        const signed char *vp = Vq_base + (size_t)pBase * 512 + i;
        for (int t = 0; t < cnt; ++t) {
            if (!(t & 31)) UNROLL for (int n = 0; n < N; n += 4) { const float4 a = *(const float4 *)(al[t / 32] + n); acc[n] *= a.x; acc[n + 1] *= a.y; acc[n + 2] *= a.z; acc[n + 3] *= a.w; }
            const float x = (float)vp[(size_t)t * 512];
            UNROLL for (int n = 0; n < N; n += 4) { const float4 w = *(const float4 *)(sv[t] + n); acc[n] += w.x * x; acc[n + 1] += w.y * x; acc[n + 2] += w.z * x; acc[n + 3] += w.w * x; }
        }
        __syncthreads();
    }
    UNROLL for (int n = 0; n < N; ++n) out[((size_t)m * 16 + hk * N + n) * 256 + i] = acc[n] * (1.f / sum[n]) * sigm(g[n]);
}

// --- mixture of experts ---------------------------------------------------------------------------
// Softmax over 256 logits, greedy top 8 (earlier index wins ties), renormalized. One block per token.
__global__ void k_route(const float *rl, int *sel, float *wt) {
    __shared__ float p[256], t[256]; __shared__ int ix[256];
    int m = blockIdx.x, e = threadIdx.x;
    { float x = rl[(size_t)m * NE + e]; p[e] = x >= -3e38f ? x < 3e38f ? x : 3e38f : -3e38f; } // NaN ranks last and infinities are clamped, so ranks stay a permutation and weights finite
    __syncthreads();
    float me = p[e]; int rank = 0;
    for (int i = 0; i < NE; ++i) rank += p[i] > me || (p[i] == me && i < e);
    if (rank < TK) { ix[rank] = e; t[rank] = me; }
    __syncthreads();
    if (e < TK) {
        float s = 0.f;
        for (int i = 0; i < TK; ++i) s += expf(t[i] - t[0]);
        sel[m * TK + e] = ix[e]; wt[m * TK + e] = expf(t[e] - t[0]) / s;
    }
}
// Expert rows for hit h = (token, rank). Block = one tile row, 8 segments (512 threads).
template <int bits, int SEG> __global__ void k_expert(const uint8_t *w, size_t pitch, int rows, int groups, float off,
                                                       const int *sel, const QA *q, int per_hit, float *y) {
    __shared__ float sh[SEG][64];
    int h = blockIdx.y;
    int eid = sel[h];
    if (eid < 0) return;
    int r = threadIdx.x & 63, seg = threadIdx.x >> 6, row = blockIdx.x * 64 + r;
    const QA *x = q + (size_t)(per_hit ? h : h / TK) * groups;
    float s[TB]; s[0] = 0.f;
    const int mi = 0;
    if (bits == 7) row_sum_nvfp4<1>(w + pitch * eid, groups, row, seg, SEG, x, &mi, s);
    else row_sum<bits, 1>(w + pitch * eid, groups, off, row, seg, SEG, x, &mi, s);
    sh[seg][r] = s[0];
    __syncthreads();
    if (!seg) { float t = 0.f; for (int k = 0; k < SEG; ++k) t += sh[k][r]; y[(size_t)h * rows + row] = t; }
}
// Wide steps: the M*TK hits of a chunk sorted into work items of one expert and up to GN hits. Item = { expert, hits, slot... }; unused items have 0 hits.
enum { GN = 16, GW = GN + 2, GI = 256 + MAXM * TK / GN };
__global__ void k_items(const int *sel, int M, int *items) { // one block of 512 threads, each owns every 512th hit
    __shared__ int cnt[256], id[MAXM * TK]; const int t = threadIdx.x, n = M * TK;
    if (t < 256) cnt[t] = 0;
    for (int i = t; i < GI; i += 512) items[i * GW + 1] = 0;
    __syncthreads();
    for (int i = t; i < n; i += 512) { int eid = sel[i]; id[i] = eid; if (eid >= 0) atomicAdd(cnt + eid, 1); }
    __syncthreads();
    for (int h = t; h < n; h += 512) {
        const int e = id[h]; if (e < 0) continue; int k = 0, o = 0;
        for (int i = 0; i < h; ++i) k += id[i] == e;
        for (int i = 0; i < e; ++i) o += (cnt[i] + GN - 1) / GN;
        int *it = items + (o + k / GN) * GW; it[2 + k % GN] = h;
        if (k % GN == 0) { it[0] = e; it[1] = min(GN, cnt[e] - k); }
    }
}
// Each thread computes RW rows, so that one activation load serves all of them. Per row the operations are those of row_sum.
enum { RW = 2 };
template <int bits, int SEG, int T> DEV void item_rows(const uint8_t *w, int rows, int groups, float off, const QA *q, const int *it, int per_hit, int rt, int r0, int seg, float (*sh)[64][GN], float *y) {
    const int tst = 512 * bits + 128, n = it[1]; const uint8_t *b0 = w + (size_t)rt * groups * tst; int mi[T]; float s[RW][T];
    UNROLL for (int m = 0; m < T; ++m) { const int h = it[2 + (m < n ? m : 0)]; mi[m] = (per_hit ? h : h / TK) * groups; UNROLL for (int k = 0; k < RW; ++k) s[k][m] = 0.f; }
    Grp c[RW], nx[RW]; uint16_t cs[RW], ns[RW];
    auto get = [&](int g) { const uint8_t *b = b0 + (size_t)g * tst; UNROLL for (int k = 0; k < RW; ++k) { group_load<bits>(nx[k], b, r0 + k); ns[k] = ((const uint16_t *)(b + 512 * bits))[r0 + k]; } };
    get(seg);
    for (int g = seg; g < groups; g += SEG) {
        UNROLL for (int k = 0; k < RW; ++k) { c[k] = nx[k]; cs[k] = ns[k]; }
        if (g + SEG < groups) get(g + SEG);
        int acc[RW][T]; UNROLL for (int k = 0; k < RW; ++k) UNROLL for (int m = 0; m < T; ++m) acc[k][m] = 0;
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int f = 0; f < 8; f += 4) {
            unsigned v[RW][4];
            UNROLL for (int k = 0; k < RW; ++k) { const unsigned p0 = (unsigned)(c[k].u[0].x >> (32 * h)), p1 = (unsigned)(c[k].u[0].y >> (32 * h)), p2 = (unsigned)(c[k].u[1].x >> (32 * h));
                UNROLL for (int i = 0; i < 4; ++i) { v[k][i] = ((p0 >> (f + i)) & 0x01010101u) | (((p1 >> (f + i)) & 0x01010101u) << 1); if (bits == 3) v[k][i] |= ((p2 >> (f + i)) & 0x01010101u) << 2; } }
            UNROLL for (int m = 0; m < T; ++m) { const uint4 x = *(const uint4 *)(q[g + mi[m]].pl + f + 8 * h);
                UNROLL for (int k = 0; k < RW; ++k) acc[k][m] = dp4_us(v[k][3], x.w, dp4_us(v[k][2], x.z, dp4_us(v[k][1], x.y, dp4_us(v[k][0], x.x, acc[k][m])))); }
        }
        UNROLL for (int m = 0; m < T; ++m) { const QA *x = q + g + mi[m]; const float xs = x->xs, sum = (float)x->sum; UNROLL for (int k = 0; k < RW; ++k) s[k][m] = fmaf(f16(cs[k]) * xs, fmaf(off, sum, (float)acc[k][m]), s[k][m]); }
    }
    UNROLL for (int k = 0; k < RW; ++k) UNROLL for (int m = 0; m < T; ++m) sh[seg][r0 + k][m] = s[k][m];
    __syncthreads();
    if (!seg) for (int m = 0; m < n; ++m) UNROLL for (int k = 0; k < RW; ++k) { float t = 0.f; UNROLL for (int a = 0; a < SEG; ++a) t += sh[a][r0 + k][m]; y[(size_t)it[2 + m] * rows + rt * 64 + r0 + k] = t; }
}
template <int SEG, int T> DEV void item_rows_nvfp4(const uint8_t *w, int rows, int groups, const QA *q, const int *it, int per_hit, int rt, int r0, int seg, float (*sh)[64][GN], float *y) {
    enum { TST = 2432 };
    const int n = it[1]; const uint8_t *b0 = w + (size_t)rt * groups * TST; int mi[T]; float s[RW][T];
    UNROLL for (int m = 0; m < T; ++m) { const int h = it[2 + (m < n ? m : 0)]; mi[m] = (per_hit ? h : h / TK) * groups; UNROLL for (int k = 0; k < RW; ++k) s[k][m] = 0.f; }
    Grp c[RW], nx[RW]; unsigned cms[RW], nms[RW]; float cs2[RW], ns2[RW];
    auto get = [&](int g) {
        const uint8_t *b = b0 + (size_t)g * TST;
        UNROLL for (int k = 0; k < RW; ++k) {
            group_load<7>(nx[k], b, r0 + k);
            nms[k] = ((const unsigned *)(b + 2048))[r0 + k];
            ns2[k] = ((const float *)(b + 2304))[(r0 + k) >> 2];
        }
    };
    get(seg);
    for (int g = seg; g < groups; g += SEG) {
        UNROLL for (int k = 0; k < RW; ++k) { c[k] = nx[k]; cms[k] = nms[k]; cs2[k] = ns2[k]; }
        if (g + SEG < groups) get(g + SEG);
        float acc[RW][T]; UNROLL for (int k = 0; k < RW; ++k) UNROLL for (int m = 0; m < T; ++m) acc[k][m] = 0.f;
        UNROLL for (int blk = 0; blk < 4; ++blk) {
            unsigned e0[RW], o0[RW], e1[RW], o1[RW]; float bsc[RW];
            UNROLL for (int k = 0; k < RW; ++k) {
                unsigned long long w64 = blk < 2 ? (blk == 0 ? c[k].u[0].x : c[k].u[0].y) : (blk == 2 ? c[k].u[1].x : c[k].u[1].y);
                unsigned v = (unsigned)w64, z = (unsigned)(w64 >> 32);
                e0[k] = e2m1x4_s8x4(v & 0x0f0f0f0fu); o0[k] = e2m1x4_s8x4((v >> 4) & 0x0f0f0f0fu);
                e1[k] = e2m1x4_s8x4(z & 0x0f0f0f0fu); o1[k] = e2m1x4_s8x4((z >> 4) & 0x0f0f0f0fu);
                bsc[k] = ue4m3_f32((uint8_t)(cms[k] >> (8 * blk)));
            }
            UNROLL for (int m = 0; m < T; ++m) {
                const uint4 x = *(const uint4 *)(q[g + mi[m]].nb + 4 * blk);
                UNROLL for (int k = 0; k < RW; ++k) {
                    int d = dp4_ss(o1[k], x.w, dp4_ss(e1[k], x.z, dp4_ss(o0[k], x.y, dp4_ss(e0[k], x.x, 0))));
                    acc[k][m] = fmaf((float)d, bsc[k], acc[k][m]);
                }
            }
        }
        UNROLL for (int m = 0; m < T; ++m) {
            const float xs = 0.5f * q[g + mi[m]].xs;
            UNROLL for (int k = 0; k < RW; ++k) s[k][m] = fmaf(cs2[k] * xs, acc[k][m], s[k][m]);
        }
    }
    UNROLL for (int k = 0; k < RW; ++k) UNROLL for (int m = 0; m < T; ++m) sh[seg][r0 + k][m] = s[k][m];
    __syncthreads();
    if (!seg) for (int m = 0; m < n; ++m) UNROLL for (int k = 0; k < RW; ++k) { float t = 0.f; UNROLL for (int a = 0; a < SEG; ++a) t += sh[a][r0 + k][m]; y[(size_t)it[2 + m] * rows + rt * 64 + r0 + k] = t; }
}
template <int bits, int SEG> __global__ void k_expertw(const uint8_t *w, size_t pitch, int rows, int groups, float off, const int *items, const QA *q, int per_hit, float *y) {
    __shared__ float sh[SEG][64][GN]; const int *it = items + blockIdx.y * GW; const int n = it[1]; if (!n) return;
    const int t = threadIdx.x, seg = t / (64 / RW), r0 = t % (64 / RW) * RW, rt = blockIdx.x; w += pitch * it[0]; // SEG * 64 / RW threads
    if (bits == 7) {
        if (n == 1) item_rows_nvfp4<SEG, 1>(w, rows, groups, q, it, per_hit, rt, r0, seg, sh, y);
        else if (n == 2) item_rows_nvfp4<SEG, 2>(w, rows, groups, q, it, per_hit, rt, r0, seg, sh, y);
        else if (n <= 4) item_rows_nvfp4<SEG, 4>(w, rows, groups, q, it, per_hit, rt, r0, seg, sh, y);
        else if (n <= 8) item_rows_nvfp4<SEG, 8>(w, rows, groups, q, it, per_hit, rt, r0, seg, sh, y);
        else item_rows_nvfp4<SEG, 16>(w, rows, groups, q, it, per_hit, rt, r0, seg, sh, y);
        return;
    }
    if (n == 1) item_rows<bits, SEG, 1>(w, rows, groups, off, q, it, per_hit, rt, r0, seg, sh, y);
    else if (n == 2) item_rows<bits, SEG, 2>(w, rows, groups, off, q, it, per_hit, rt, r0, seg, sh, y);
    else if (n <= 4) item_rows<bits, SEG, 4>(w, rows, groups, off, q, it, per_hit, rt, r0, seg, sh, y);
    else if (n <= 8) item_rows<bits, SEG, 8>(w, rows, groups, off, q, it, per_hit, rt, r0, seg, sh, y);
    else item_rows<bits, SEG, 16>(w, rows, groups, off, q, it, per_hit, rt, r0, seg, sh, y);
}
// Fused k_route (blockIdx.y == 0) + shared-expert k_swiglu (blockIdx.y == 1) in a single launch.
__global__ void k_route_swiglu(const float *rl, int *sel, float *wt,
                               const float *g0, const float *u0, int stride, QA *qsh, int rot_shd, float router_tau) {
    if (blockIdx.y == 0) {
        __shared__ float p[256], t[256]; __shared__ int ix[256];
        int m = blockIdx.x, e = threadIdx.x;
        { float x = rl[(size_t)m * NE + e]; p[e] = x >= -3e38f ? x < 3e38f ? x : 3e38f : -3e38f; }
        __syncthreads();
        float me = p[e]; int rank = 0;
        for (int i = 0; i < NE; ++i) rank += p[i] > me || (p[i] == me && i < e);
        if (rank < TK) { ix[rank] = e; t[rank] = me; }
        __syncthreads();
        if (e < TK) {
            float s = 0.f;
            for (int i = 0; i < TK; ++i) s += expf(t[i] - t[0]);
            int keff = TK;
            float seff = s;
            if (router_tau < 0.9999f) {
                float cum = 0.f, goal = router_tau * s;
                keff = TK;
                for (int i = 0; i < TK; ++i) {
                    cum += expf(t[i] - t[0]);
                    if (i + 1 >= 4 && cum >= goal) { keff = i + 1; seff = cum; break; }
                }
            }
            if (e < keff) {
                sel[m * TK + e] = ix[e];
                wt[m * TK + e] = expf(t[e] - t[0]) / seff;
            } else {
                sel[m * TK + e] = -1;
                wt[m * TK + e] = 0.f;
            }
        }
    } else {
        __shared__ QShared S;
        int h = blockIdx.x, tid = threadIdx.x, t = tid & 7, g = tid >> 3;
        bool on = tid < 64;
        float v[8];
        UNROLL for (int i = 0; i < 8; ++i) {
            if (on) { size_t o = (size_t)h * stride + g * 64 + 8 * t + i; float a = g0[o]; v[i] = a * sigm(a) * u0[o]; }
            else v[i] = 0.f;
        }
        if (rot_shd) rotate(v, t, g & 7, S.f, on);
        quant_group(v, t, g & 7, S.mx, S.q, qsh + (size_t)h * 8 + g, on);
    }
}

// Bit-exact W4A8 Tensor Core wide deduplicated MoE expert kernel for nvfp4Tile (128 threads = 4 warps = 64 rows).
__global__ void k_expertw_tc7(const uint8_t *w, size_t pitch, int rows, int groups, float /*off*/,
                              const int *items, const QA *q, int per_hit, float *y) {
    __shared__ unsigned shB[GN][16];
    __shared__ float shXs[GN];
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
        if (tid < GN * 4) {
            int tm = tid >> 2, c4 = tid & 3;
            if (tm < n) {
                int h = it[2 + tm];
                const QA *qp = q + (size_t)(per_hit ? h : h / TK) * groups + g;
                *(uint4 *)(shB[tm] + 4 * c4) = *(const uint4 *)(qp->nb + 4 * c4);
                if (c4 == 0) shXs[tm] = qp->xs;
            } else {
                *(uint4 *)(shB[tm] + 4 * c4) = make_u4(0, 0, 0, 0);
                if (c4 == 0) shXs[tm] = 0.f;
            }
        }
        unsigned ms0 = ((const unsigned *)(b + 2048))[row0];
        unsigned ms1 = ((const unsigned *)(b + 2048))[row1];
        float s2_0 = 0.5f * ((const float *)(b + 2304))[row0 >> 2];
        float s2_1 = 0.5f * ((const float *)(b + 2304))[row1 >> 2];
        __syncthreads();

        float gacc0[4] = {0.f, 0.f, 0.f, 0.f}, gacc1[4] = {0.f, 0.f, 0.f, 0.f};
        UNROLL for (int blk = 0; blk < 4; ++blk) {
            int ch = blk >> 1, woff = (blk & 1) * 2 + (t_sub >> 1), shift = (t_sub & 1) * 4;
            unsigned raw0 = ((const unsigned *)chunk(b, row0, ch, 32, 16))[woff];
            unsigned raw1 = ((const unsigned *)chunk(b, row1, ch, 32, 16))[woff];
            unsigned a0 = e2m1x4_s8x4((raw0 >> shift) & 0x0f0f0f0fu);
            unsigned a1 = e2m1x4_s8x4((raw1 >> shift) & 0x0f0f0f0fu);
            float bsc0 = ue4m3_f32((uint8_t)(ms0 >> (8 * blk)));
            float bsc1 = ue4m3_f32((uint8_t)(ms1 >> (8 * blk)));
            {
                unsigned bv = shB[r_sub][4 * blk + t_sub];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(bv)
                );
                gacc0[0] = fmaf((float)d0, bsc0, gacc0[0]);
                gacc0[1] = fmaf((float)d1, bsc0, gacc0[1]);
                gacc0[2] = fmaf((float)d2, bsc1, gacc0[2]);
                gacc0[3] = fmaf((float)d3, bsc1, gacc0[3]);
            }
            if (n > 8) {
                unsigned bv = shB[8 + r_sub][4 * blk + t_sub];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(bv)
                );
                gacc1[0] = fmaf((float)d0, bsc0, gacc1[0]);
                gacc1[1] = fmaf((float)d1, bsc0, gacc1[1]);
                gacc1[2] = fmaf((float)d2, bsc1, gacc1[2]);
                gacc1[3] = fmaf((float)d3, bsc1, gacc1[3]);
            }
        }
        int c0 = 2 * t_sub, c1 = c0 + 1;
        acc0[0] = fmaf(s2_0 * shXs[c0], gacc0[0], acc0[0]);
        acc0[1] = fmaf(s2_0 * shXs[c1], gacc0[1], acc0[1]);
        acc0[2] = fmaf(s2_1 * shXs[c0], gacc0[2], acc0[2]);
        acc0[3] = fmaf(s2_1 * shXs[c1], gacc0[3], acc0[3]);
        if (n > 8) {
            acc1[0] = fmaf(s2_0 * shXs[8 + c0], gacc1[0], acc1[0]);
            acc1[1] = fmaf(s2_0 * shXs[8 + c1], gacc1[1], acc1[1]);
            acc1[2] = fmaf(s2_1 * shXs[8 + c0], gacc1[2], acc1[2]);
            acc1[3] = fmaf(s2_1 * shXs[8 + c1], gacc1[3], acc1[3]);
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

// silu(g) * u over `n` values per row with g and u separate, then optionally rotate and quantize. 64 threads per row.
__global__ void k_swiglu(const float *g0, const float *u0, int stride, QA *q, int rot) {
    __shared__ QShared S;
    int h = blockIdx.x, t = threadIdx.x & 7, g = threadIdx.x >> 3;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) { size_t o = (size_t)h * stride + g * 64 + 8 * t + i; float a = g0[o]; v[i] = a * sigm(a) * u0[o]; }
    if (rot) rotate(v, t, g, S.f);
    quant_group(v, t, g, S.mx, S.q, q + (size_t)h * 8 + g);
}
// hy += 2*sigmoid(inj/4) * (sigmoid(gate)*shared + sum w*expert)
__global__ void k_moe_out(float *hy, const float *inj, const float *sh, const float *gate, const float *ex, const float *wt, int M) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, m = id / H, i = id % H;
    if (m >= M) return;
    float b = sigm(gate[m]) * sh[(size_t)m * H + i];
    for (int k = 0; k < TK; ++k) { float wk = wt[m * TK + k]; if (wk > 0.f) b += wk * ex[((size_t)m * TK + k) * H + i]; }
    for (int s = 0; s < HC; ++s) hy[((size_t)m * HC + s) * H + i] += 2.f * sigm(inj[m * HC + s] * (1.f / HC)) * b;
}

// --- embedding, Engram, output ----------------------------------------------------------------------
DEV float hq4_at(const uint8_t *p, int c) { return (float)((p[c >> 1] >> (4 * (c & 1))) & 15) - 8.f; }
__global__ void k_embed(const uint8_t *w, const int *tok, int M, float *out, int rep) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, m = id / H, c = id % H;
    if (m >= M) return;
    int r = tok[m]; const uint8_t *b = w + ((size_t)(r >> 6) * 32 + (c >> 6)) * 2176;
    float v = f16(((const uint16_t *)(b + 2048))[r & 63]) * hq4_at(b + (r & 63) * 32, c & 63);
    for (int s = 0; s < rep; ++s) out[((size_t)m * rep + s) * H + c] = v;
}
// 16 rows of 128 nibbles per token from HQ_PAGE pages, then optionally rotate and quantize. 256 threads per token.
__global__ void k_engram(const uint8_t *pages, const long long *rows, QA *q, int rot) {
    __shared__ QShared S[4];
    int m = blockIdx.x, t = threadIdx.x, c0 = 8 * t, gg = t >> 3, c = gg >> 3, g = gg & 7;
    long long row = rows[m * 16 + (c0 >> 7)]; int col = c0 & 127, slot = (int)(row % 60);
    const uint8_t *pg = pages + (row / 60) * 4096;
    float sc = f16(((const uint16_t *)(pg + 3840))[slot * 2 + (col >> 6)]), v[8];
    for (int i = 0; i < 8; ++i) { unsigned b = pg[slot * 64 + ((col + i) >> 1)]; v[i] = sc * ((float)(i & 1 ? b >> 4 : b & 15) - 8.f); }
    if (rot) rotate(v, t & 7, g, S[c].f);
    quant_group(v, t & 7, g, S[c].mx, S[c].q, q + (size_t)m * 32 + gg);
}
// gate per stream: sign-sqrt of the scaled dot of the two normalized tensors; gv = sigmoid(gate) * v.
__global__ void k_ple_gate(const float *kn, const float *qn, const float *v, float *gv) {
    __shared__ float ss[256];
    int s = blockIdx.x, t = threadIdx.x; float d = 0.f;
    for (int i = 0; i < 8; ++i) { size_t o = (size_t)s * H + 8 * t + i; d += kn[o] * qn[o]; }
    ss[t] = d;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (t < l) ss[t] += ss[t + l]; __syncthreads(); }
    float g = ss[0] / sqrtf((float)H), sg = g < 0.f ? -1.f : g > 0.f ? 1.f : 0.f, w = sigm(sqrtf(fmaxf(fabsf(g), 1e-6f)) * sg);
    for (int i = 0; i < 8; ++i) gv[(size_t)s * H + 8 * t + i] = w * v[(size_t)(s / HC) * H + 8 * t + i];
}
// Dilated causal convolution (kernel 4, dilation 3) over the ring row cv, then hy += gv + silu(conv).
template <int PC> __global__ void k_ple_out(float *hy, const float *gv, const float *cv, const float *cw, int M, const Step *st, float *hist) {
    if (!PC) cv += (size_t)(st->pos & 2047) * HW;
    int id = blockIdx.x * blockDim.x + threadIdx.x, m = id / HW, c = id % HW;
    if (m >= M) return;
    float s = 0.f;
    if (PC) { // as in k_deltanet
        const Row *w0 = (const Row *)st + m; hist += (size_t)w0->slot * PR * HW + c; const float x = cv[(size_t)m * HW + c];
        for (int t = 0; t < 3; ++t) { const int d = (3 - t) * 3; s += (w0->i < d ? hist[(size_t)((w0->s.pos - d) & (PR - 1)) * HW] : cv[(size_t)(m - d) * HW + c]) * cw[c * 4 + t]; }
        s += x * cw[c * 4 + 3]; hist[(size_t)(w0->s.pos & (PR - 1)) * HW] = x;
    } else for (int t = 0; t < 4; ++t) s += cv[(ptrdiff_t)(m - (3 - t) * 3) * HW + c] * cw[c * 4 + t];
    hy[(size_t)m * HW + c] += gv[(size_t)m * HW + c] + s * sigm(s);
}
__global__ void k_argmax(const float *lg, int V, int *out, float *prob) { // 512 threads, one block per row
    __shared__ float v[512]; __shared__ int ix[512];
    int m = blockIdx.x, t = threadIdx.x; float b = -1e30f; int bi = 0;
    for (int i = t; i < V; i += 512) { float x = lg[(size_t)m * V + i]; if (x > b) { b = x; bi = i; } }
    v[t] = b; ix[t] = bi;
    __syncthreads();
    for (int l = 256; l; l >>= 1) { if (t < l && (v[t + l] > v[t] || (v[t + l] == v[t] && ix[t + l] < ix[t]))) { v[t] = v[t + l]; ix[t] = ix[t + l]; } __syncthreads(); }
    if (!t) out[m] = ix[0];
    if (!prob) return; // softmax probability of the winner over these V entries
    float top = v[0], s = 0.f;
    __syncthreads();
    for (int i = t; i < V; i += 512) s += expf(lg[(size_t)m * V + i] - top);
    v[t] = s;
    __syncthreads();
    for (int l = 256; l; l >>= 1) { if (t < l) v[t] += v[t + l]; __syncthreads(); }
    if (!t) prob[m] = 1.f / v[0];
}

// MTP input: hyper[m][s] = hid[m][s] + emb[m]
__global__ void k_bcast_add(float *hy, const float *emb, int M) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, m = id / H, i = id % H;
    if (m < M) for (int s = 0; s < HC; ++s) hy[((size_t)m * HC + s) * H + i] += emb[(size_t)m * H + i];
}

// Draft head: high nibble of a resident HQ8 tile as an HQ4 tile. Midpoint value is 16 * (n - 8 + 7.5 / 16).
__global__ void k_head4(const uint8_t *w8, uint8_t *w4) {
    int r = threadIdx.x; const uint8_t *s = w8 + (size_t)blockIdx.x * 4224; uint8_t *d = w4 + (size_t)blockIdx.x * 2176;
    unsigned a[16], o[8];
    for (int i = 0; i < 16; ++i) a[i] = *(const unsigned *)(chunk(s, r, i >> 2, 64, 16) + 4 * (i & 3));
    auto nib = [&](int x) { int h = x >> 5, k = x & 7, b = (x & 31) >> 3; return (a[k + 8 * h] >> (8 * b + 4)) & 15u; };
    for (int i = 0; i < 8; ++i) { o[i] = 0; for (int b = 0; b < 4; ++b) o[i] |= (nib(8 * i + 2 * b) | nib(8 * i + 2 * b + 1) << 4) << (8 * b); }
    for (int i = 0; i < 8; ++i) *(unsigned *)((uint8_t *)chunk(d, r, i >> 2, 32, 16) + 4 * (i & 3)) = o[i];
    float f = f16(((const uint16_t *)(s + 4096))[r]) * 16.f; unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    ((uint16_t *)(d + 2048))[r] = h;
}

// Experiment: keep only the high nibble of HQ8 codes (midpoint 7.5 through the offset).
// --- exact argmax from a 4-bit head -----------------------------------------------------------
// Tile (2240 bytes): high nibbles of the HQ8 codes (2048), the HQ8 row scales (128), and per row the norm of the
// dropped low nibbles in units of 60/255, rounded up (64). Dropped part: l - 7.5.
enum { HCT = 2240 };
__global__ void k_headc(const uint8_t *w8, uint8_t *wc) {
    int r = threadIdx.x; const uint8_t *s = w8 + (size_t)blockIdx.x * 4224; uint8_t *d = wc + (size_t)blockIdx.x * HCT;
    unsigned a[16], o[8]; int e = 0, u = 0;
    for (int i = 0; i < 16; ++i) a[i] = *(const unsigned *)(chunk(s, r, i >> 2, 64, 16) + 4 * (i & 3));
    auto nib = [&](int x) { int h = x >> 5, k = x & 7, b = (x & 31) >> 3; return (a[k + 8 * h] >> (8 * b + 4)) & 15u; };
    for (int i = 0; i < 8; ++i) { o[i] = 0; for (int b = 0; b < 4; ++b) o[i] |= (nib(8 * i + 2 * b) | nib(8 * i + 2 * b + 1) << 4) << (8 * b); }
    for (int i = 0; i < 16; ++i) for (int b = 0; b < 4; ++b) { const int l = 2 * (int)((a[i] >> (8 * b)) & 15u) - 15; e += l * l; }
    for (int i = 0; i < 8; ++i) *(unsigned *)((uint8_t *)chunk(d, r, i >> 2, 32, 16) + 4 * (i & 3)) = o[i];
    ((uint16_t *)(d + 2048))[r] = ((const uint16_t *)(s + 4096))[r];
    while (u * u * 14400 < e * 65025) ++u; // smallest u with (60u / 255)^2 >= e / 4; e <= 64 * 225 needs 255
    d[2176 + r] = (uint8_t)u;
}
// Pass 1: coarse logit a and error bound e per row; writes a + e, and per block the best a with its row.
// A row whose coarse score is not finite cannot be excluded, and NaN never wins, as in k_argmax.
// Rounding: at most 34 roundings touch any of the 32 terms of a score, so its error is below 34u sum|term|, u = 2^-24. The bound needs that
// for the coarse and for the exact sum, the threshold for the exact one. SLACK is 167u. The part that grows with the bound is inside 1.0001.
#define SLACK 1e-5f
DEV bool usable(float x) { return fabsf(x) <= 1e30f; } // false for NaN
template <int NT> __global__ void k_hscan(const uint8_t *w, int groups, const QA *q, int M, float *ub, float *ba, int *br, int nb) {
    __shared__ float sa[4][64][NT], se[4][64][NT]; __shared__ int ix[64][NT];
    int b = blockIdx.x, r = threadIdx.x & 63, seg = threadIdx.x >> 6, mi[NT]; float s[NT], e[NT], mag[NT];
    UNROLL for (int m = 0; m < NT; ++m) { s[m] = e[m] = mag[m] = 0.f; mi[m] = min(m, M - 1) * 32; }
    Grp c, nx; uint16_t cs = 0, ns = 0; uint8_t cr = 0, nr = 0;
    auto get = [&](int g) { const uint8_t *t = w + ((size_t)b * groups + g) * HCT; group_load<4>(nx, t, r); ns = ((const uint16_t *)(t + 2048))[r]; nr = t[2176 + r]; };
    get(seg);
    for (int g = seg; g < groups; g += 4) {
        c = nx; cs = ns; cr = nr; if (g + 4 < groups) get(g + 4);
        int hi[NT]; UNROLL for (int m = 0; m < NT; ++m) hi[m] = 0;
        group_acc<4, NT>(c, q + g, mi, hi);
        float sc = f16(cs), rn = fabsf(sc) * (float)cr * (60.f / 255.f);
        UNROLL for (int m = 0; m < NT; ++m) { const QA *x = q + g + mi[m]; const float v = sc * x->xs * ((float)(16 * hi[m]) - 120.5f * (float)x->sum); s[m] += v; mag[m] += fabsf(v); e[m] += rn * x->nrm; }
    }
    UNROLL for (int m = 0; m < NT; ++m) { sa[seg][r][m] = s[m]; se[seg][r][m] = e[m] * 1.0001f + mag[m] * SLACK; }
    __syncthreads();
    // All threads stay to the end: a barrier counts every thread of the block.
    if (!seg) UNROLL for (int m = 0; m < NT; ++m) {
        float a = sa[0][r][m] + sa[1][r][m] + sa[2][r][m] + sa[3][r][m], u = a + (se[0][r][m] + se[1][r][m] + se[2][r][m] + se[3][r][m]);
        if (m < M) ub[(size_t)m * nb * 64 + b * 64 + r] = usable(a) && usable(u) ? u : 1e38f;
        sa[0][r][m] = usable(a) ? a : -1e30f; ix[r][m] = r;
    }
    // reduce over the 64 rows
    for (int l = 32; l; l >>= 1) { __syncthreads(); if (!seg && r < l) UNROLL for (int m = 0; m < NT; ++m) if (sa[0][r + l][m] > sa[0][r][m]) { sa[0][r][m] = sa[0][r + l][m]; ix[r][m] = ix[r + l][m]; } }
    if (!threadIdx.x) for (int m = 0; m < NT && m < M; ++m) { ba[m * nb + b] = sa[0][0][m]; br[m * nb + b] = b * 64 + ix[0][m]; }
}
// Threshold of a token: the exact logit of its best coarse row, less its rounding slack. Any row gives a valid threshold; without a finite one no row is excluded.
__global__ void k_hthr(const float *ba, const int *br, int nb, Mat h, const QA *q, float *thr, int *cnt) { // block = token, 256 threads
    __shared__ float v[256]; __shared__ int ix[256]; int t = threadIdx.x, m = blockIdx.x, k = 0; float b = -1e30f;
    for (int i = t; i < nb; i += 256) if (ba[m * nb + i] > b) { b = ba[m * nb + i]; k = br[m * nb + i]; }
    v[t] = b; ix[t] = k;
    for (int l = 128; l; l >>= 1) { __syncthreads(); if (t < l && v[t + l] > v[t]) { v[t] = v[t + l]; ix[t] = ix[t + l]; } }
    __syncthreads();
    int row = ix[0]; __syncthreads();
    float s[1] = { 0.f }, mag[1] = { 0.f }; const int mi = 0; __shared__ float g[256];
    if (t < h.groups) row_sum<8, 1>(h.w, h.groups, h.off, row, t, h.groups, q + m * 32, &mi, s, mag);
    v[t] = s[0]; g[t] = mag[0];
    for (int l = 128; l; l >>= 1) { __syncthreads(); if (t < l) { v[t] += v[t + l]; g[t] += g[t + l]; } }
    if (!t) { const float y = v[0] - g[0] * SLACK; thr[m] = usable(v[0]) && usable(y) ? y : -1e30f; if (!m) *cnt = 0; }
}
// Pass 2a: list the rows that some token cannot exclude (order does not matter).
__global__ void k_hlist(const float *ub, const float *thr, int M, int rows, int *list, int *cnt) {
    int row = blockIdx.x * blockDim.x + threadIdx.x; if (row >= rows) return;
    for (int m = 0; m < M; ++m) if (ub[(size_t)m * rows + row] >= thr[m]) { list[atomicAdd(cnt, 1)] = row; return; }
}
// Pass 2b: exact HQ8 logits of the listed rows, 64 per block, summed in k_gemm<4>'s order.
template <int NT> __global__ void k_hexact(Mat h, const QA *q, int M, const int *list, const int *cnt, int nb, float *bv, int *bi) {
    __shared__ float sh[4][64][NT]; __shared__ int ix[64][NT];
    int b = blockIdx.x, t = threadIdx.x, r = t & 63, seg = t >> 6, mi[NT], n = *cnt - b * 64; float s[NT];
    if (n <= 0) { if (t < M) bv[t * nb + b] = -1e30f; return; }
    UNROLL for (int m = 0; m < NT; ++m) { s[m] = 0.f; mi[m] = min(m, M - 1) * 32; }
    const bool on = r < n; const int row = on ? list[b * 64 + r] : 0;
    if (on) row_sum<8, NT>(h.w, h.groups, h.off, row, seg, 4, q, mi, s);
    UNROLL for (int m = 0; m < NT; ++m) sh[seg][r][m] = s[m];
    __syncthreads();
    if (!seg) UNROLL for (int m = 0; m < NT; ++m) { float v = 0.f; UNROLL for (int k = 0; k < 4; ++k) v += sh[k][r][m]; sh[0][r][m] = on && v > -1e30f ? v : -1e30f; ix[r][m] = row; }
    for (int l = 32; l; l >>= 1) { __syncthreads(); if (!seg && r < l) UNROLL for (int m = 0; m < NT; ++m) { float x = sh[0][r + l][m], y = sh[0][r][m]; if (x > y || (x == y && ix[r + l][m] < ix[r][m])) { sh[0][r][m] = x; ix[r][m] = ix[r + l][m]; } } }
    if (!threadIdx.x) for (int m = 0; m < NT && m < M; ++m) { bv[m * nb + b] = sh[0][0][m]; bi[m * nb + b] = ix[0][m]; }
}
__global__ void k_hpick(const float *bv, const int *bi, int nb, int *out) { // ties go to the lowest row, as in k_argmax
    __shared__ float v[256]; __shared__ int ix[256]; int t = threadIdx.x, o = blockIdx.x * nb, k = 1 << 30; float b = -1e30f;
    for (int i = t; i < nb; i += 256) if (bv[o + i] > b || (bv[o + i] == b && bv[o + i] > -1e30f && bi[o + i] < k)) { b = bv[o + i]; k = bi[o + i]; }
    v[t] = b; ix[t] = k;
    for (int l = 128; l; l >>= 1) { __syncthreads(); if (t < l && (v[t + l] > v[t] || (v[t + l] == v[t] && ix[t + l] < ix[t]))) { v[t] = v[t + l]; ix[t] = ix[t + l]; } }
    if (!t) out[blockIdx.x] = ix[0] < 1 << 30 ? ix[0] : 0; // all NaN: row 0, as in k_argmax
}

// --- DFlash 2 parallel block-8 diffusion drafter (5L SWA-2048 + 2-tap dynamic conv + rank-256 selector) ---
DEV float bf16_f32(uint16_t b) { return __builtin_bit_cast(float, (unsigned)b << 16); }

extern "C" __global__ void k_df_pack_taps(const float *taps5, QA *q160) {
    __shared__ QShared S;
    int t = threadIdx.x & 7, g = threadIdx.x >> 3, m = blockIdx.y, gg = blockIdx.x * 8 + g;
    bool on = gg < 160;
    int sl = gg >> 5, sg = gg & 31;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i)
        v[i] = on ? taps5[((size_t)sl * MAXM + (size_t)m) * H + sg * 64 + 8 * t + i] : 0.f;
    quant_group(v, t, g, S.mx, S.q, q160 + (size_t)m * 160 + gg, on);
}

extern "C" __global__ void k_df_rms_quant(const float *x, const float *w, float *out, QA *q) {
    __shared__ float ss[256]; __shared__ QShared S[4];
    int m = blockIdx.x, t = threadIdx.x;
    float v[8], z = 0.f;
    const float *src = x + (size_t)m * H + 8 * t, *ww = w + 8 * t;
    UNROLL for (int i = 0; i < 8; ++i) { v[i] = src[i]; z += v[i] * v[i]; }
    ss[t] = z;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (t < l) ss[t] += ss[t + l]; __syncthreads(); }
    float inv = 1.f / sqrtf(ss[0] * (1.f / (float)H) + 1e-6f);
    UNROLL for (int i = 0; i < 8; ++i) {
        v[i] = v[i] * inv * ww[i];
        if (out) out[(size_t)m * H + 8 * t + i] = v[i];
    }
    int gg = t >> 3, c = gg >> 3, g = gg & 7;
    if (q) quant_group(v, t & 7, g, S[c].mx, S[c].q, q + (size_t)m * 32 + gg);
}

extern "C" __global__ void k_df_kv_store(const float *kr, const float *vr, const float *kn,
                                         float *Kc, float *Vc, const Step *st, const float2 *rope128) {
    __shared__ float x[128], ss[128];
    int m = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float v = kr[(size_t)m * 256 + h * 128 + i];
    ss[i] = v * v;
    __syncthreads();
    for (int l = 64; l; l >>= 1) { if (i < l) ss[i] += ss[i + l]; __syncthreads(); }
    v = v / sqrtf(ss[0] * (1.f / 128.f) + 1e-6f) * kn[i];
    x[i] = v;
    __syncthreads();
    int pos = st->pos + m;
    const float2 w = rope128[(size_t)pos * 64 + (i & 63)];
    v = i < 64 ? x[i] * w.x - x[i + 64] * w.y : x[i] * w.x + x[i - 64] * w.y;
    size_t o = ((size_t)(pos & 2047) * 2 + (size_t)h) * 128 + (size_t)i;
    Kc[o] = v;
    Vc[o] = vr[(size_t)m * 256 + h * 128 + i];
}

extern "C" __global__ void k_df_blk_k(const float *kr, const float *kn, float *kb_out,
                                      const Step *st, const float2 *rope128) {
    __shared__ float x[128], ss[128];
    int m = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float v = kr[(size_t)m * 256 + h * 128 + i];
    ss[i] = v * v;
    __syncthreads();
    for (int l = 64; l; l >>= 1) { if (i < l) ss[i] += ss[i + l]; __syncthreads(); }
    v = v / sqrtf(ss[0] * (1.f / 128.f) + 1e-6f) * kn[i];
    x[i] = v;
    __syncthreads();
    int pos = st->pos + m;
    const float2 w = rope128[(size_t)pos * 64 + (i & 63)];
    v = i < 64 ? x[i] * w.x - x[i + 64] * w.y : x[i] * w.x + x[i - 64] * w.y;
    kb_out[((size_t)m * 2 + (size_t)h) * 128 + (size_t)i] = v;
}

extern "C" __global__ void k_df_conv_prep(const float *hn, const float *dyn, const float *base, QA *qout) {
    __shared__ QShared S[4];
    int m = blockIdx.x, t = threadIdx.x, grp = t >> 1, gg = t >> 3, c = gg >> 3, g = gg & 7;
    float d0 = dyn[(size_t)m * 512 + grp], d1 = dyn[(size_t)m * 512 + 128 + grp];
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        int ch = 8 * t + i;
        float xc = hn[(size_t)m * H + ch];
        float xp = m > 0 ? hn[(size_t)(m - 1) * H + ch] : 0.f;
        v[i] = (base[ch] + d0) * xc + (base[H + ch] + d1) * xp;
    }
    quant_group(v, t & 7, g, S[c].mx, S[c].q, qout + (size_t)m * 32 + gg);
}

extern "C" __global__ void k_df_conv_fin_rms(float *h_res, const float *sub, const float *dyn,
                                             const float *base, const float *norm_w, float *hn_out, QA *qout) {
    __shared__ float ss[256]; __shared__ QShared S[4];
    int m = blockIdx.x, t = threadIdx.x, grp = t >> 1, gg = t >> 3, c = gg >> 3, g = gg & 7;
    float d0 = dyn[(size_t)m * 512 + 256 + grp], d1 = dyn[(size_t)m * 512 + 384 + grp];
    const float *b1 = base + 2 * H;
    float v[8], z = 0.f;
    UNROLL for (int i = 0; i < 8; ++i) {
        int ch = 8 * t + i;
        float xc = sub[(size_t)m * H + ch];
        float xp = m > 0 ? sub[(size_t)(m - 1) * H + ch] : 0.f;
        float hv = h_res[(size_t)m * H + ch] + (b1[ch] + d0) * xc + (b1[H + ch] + d1) * xp;
        h_res[(size_t)m * H + ch] = hv;
        v[i] = hv;
        z += hv * hv;
    }
    ss[t] = z;
    __syncthreads();
    for (int l = 128; l; l >>= 1) { if (t < l) ss[t] += ss[t + l]; __syncthreads(); }
    float inv = 1.f / sqrtf(ss[0] * (1.f / (float)H) + 1e-6f);
    UNROLL for (int i = 0; i < 8; ++i) {
        int ch = 8 * t + i;
        v[i] = v[i] * inv * norm_w[ch];
        if (hn_out) hn_out[(size_t)m * H + ch] = v[i];
    }
    if (qout) quant_group(v, t & 7, g, S[c].mx, S[c].q, qout + (size_t)m * 32 + gg);
}

extern "C" __global__ void k_df_attn(const float *qr, const float *kb, const float *vb, const float *qn,
                                     const float *Kc, const float *Vc, const Step *st, const float2 *rope128, QA *qout) {
    __shared__ float q[128], ss[128], sc[32];
    __shared__ QShared QS;
    int hq = blockIdx.x, m = blockIdx.y, i = threadIdx.x, hk = hq >> 3;
    int bpos = st->pos, qpos = bpos + m;
    const float *qrow = qr + ((size_t)m * 16 + (size_t)hq) * 128;
    float v = qrow[i];
    ss[i] = v * v;
    __syncthreads();
    for (int l = 64; l; l >>= 1) { if (i < l) ss[i] += ss[i + l]; __syncthreads(); }
    q[i] = v = v / sqrtf(ss[0] * (1.f / 128.f) + 1e-6f) * qn[i];
    __syncthreads();
    const float2 rw = rope128[(size_t)qpos * 64 + (i & 63)];
    v = i < 64 ? q[i] * rw.x - q[i + 64] * rw.y : q[i] * rw.x + q[i - 64] * rw.y;
    __syncthreads();
    q[i] = v;
    __syncthreads();

    int p_start = qpos > 2047 ? qpos - 2047 : 0;
    int n_keys = qpos - p_start + 1;
    int lane = i & 3, p0 = i >> 2;
    float ql[32];
    ld4(ql, q + lane * 32, 32);
    float mx = -1e30f, sum_e = 0.f, acc = 0.f;
    for (int it = 0; it <= (n_keys - 1) / 32; ++it) {
        int base_k = 32 * it, cnt = n_keys - base_k < 32 ? n_keys - base_k : 32;
        int kpos = p_start + base_k + p0;
        float d = 0.f;
        if (p0 < cnt) {
            const float *kp = (kpos < bpos)
                ? (Kc + ((size_t)(kpos & 2047) * 2 + (size_t)hk) * 128 + lane * 32)
                : (kb + ((size_t)(kpos - bpos) * 2 + (size_t)hk) * 128 + lane * 32);
            float kv[32];
            ld4(kv, kp, 32);
            UNROLL for (int t = 0; t < 32; ++t) d += ql[t] * kv[t];
        }
        ss[i] = d;
        __syncthreads();
        if (lane == 0 && p0 < cnt)
            sc[p0] = (d + ss[i + 1] + ss[i + 2] + ss[i + 3]) * 0.08838834764831845f;
        __syncthreads();
        float tmx = mx, my_sc = i < cnt ? sc[i] : 0.f;
        for (int t = 0; t < cnt; ++t) tmx = fmaxf(tmx, sc[t]);
        float alpha = mx > -1e29f ? expf(mx - tmx) : 0.f;
        mx = tmx;
        __syncthreads();
        if (i < cnt) sc[i] = expf(my_sc - mx);
        __syncthreads();
        acc *= alpha; sum_e *= alpha;
        float te = 0.f;
        for (int t = 0; t < cnt; ++t) {
            int kp_t = p_start + base_k + t;
            const float *vp = (kp_t < bpos)
                ? (Vc + ((size_t)(kp_t & 2047) * 2 + (size_t)hk) * 128)
                : (vb + ((size_t)(kp_t - bpos) * 2 + (size_t)hk) * 128);
            float wt = sc[t];
            te += wt;
            acc += wt * vp[i];
        }
        sum_e += te;
        __syncthreads();
    }
    q[i] = acc * (1.f / sum_e);
    __syncthreads();
    bool on = i < 16;
    int qt = i & 7, qg = i >> 3;
    float qv[8];
    UNROLL for (int k = 0; k < 8; ++k) qv[k] = on ? q[qg * 64 + 8 * qt + k] : 0.f;
    quant_group(qv, qt, qg, QS.mx, QS.q, qout + (size_t)m * 32 + (size_t)hq * 2 + qg, on);
}

extern "C" __global__ void k_df_swiglu(const float *g0, const float *u0, QA *q96) {
    __shared__ QShared S;
    int t = threadIdx.x & 7, g = threadIdx.x >> 3, m = blockIdx.y, gg = blockIdx.x * 8 + g;
    size_t base = (size_t)m * 6144 + (size_t)gg * 64 + 8 * t;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        float gv = g0[base + i];
        v[i] = (gv * sigm(gv)) * u0[base + i];
    }
    quant_group(v, t, g, S.mx, S.q, q96 + (size_t)m * 96 + gg, true);
}

extern "C" __global__ void k_df_top16_part(const float *lg, int V, float *pvals, int *pids) {
    __shared__ float sv[256];
    __shared__ int si[256], st[256], su[256];
    int bx = blockIdx.x, slot = blockIdx.y, t = threadIdx.x;
    const float *row = lg + (size_t)slot * (size_t)V;
    float lv[16]; int li[16];
    UNROLL for (int u = 0; u < 16; ++u) {
        int idx = u * 16384 + bx * 256 + t;
        if (idx < V) {
            float x = row[idx];
            lv[u] = usable(x) ? x : -1e30f;
            li[u] = idx;
        } else {
            lv[u] = -1e30f;
            li[u] = 1 << 30;
        }
    }
    size_t out_base = ((size_t)slot * 64 + (size_t)bx) * 16;
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bi = 1 << 30, bu = 0;
        UNROLL for (int u = 0; u < 16; ++u) {
            if (lv[u] > bv || (lv[u] == bv && lv[u] > -1e30f && li[u] < bi)) {
                bv = lv[u]; bi = li[u]; bu = u;
            }
        }
        sv[t] = bv; si[t] = bi; st[t] = t; su[t] = bu;
        for (int l = 128; l; l >>= 1) {
            __syncthreads();
            if (t < l && (sv[t + l] > sv[t] || (sv[t + l] == sv[t] && sv[t + l] > -1e30f && si[t + l] < si[t]))) {
                sv[t] = sv[t + l]; si[t] = si[t + l]; st[t] = st[t + l]; su[t] = su[t + l];
            }
        }
        __syncthreads();
        if (t == 0) {
            pvals[out_base + k] = sv[0];
            pids[out_base + k] = si[0] < (1 << 30) ? si[0] : 0;
        }
        int wt = st[0], wu = su[0];
        UNROLL for (int u = 0; u < 16; ++u) if (t == wt && u == wu) lv[u] = -1e30f;
        __syncthreads();
    }
}

extern "C" __global__ void k_df_select_walk(const float *pvals, const int *pids, const float *hp,
                                            const uint16_t *pred_cb, const uint16_t *succ_cb,
                                            const int *tok_in, int *out_props) {
    __shared__ float sv[256], c_val[7][16], sh_sc[16];
    __shared__ int si[256], st[256], su[256], c_id[7][16], sh_pred;
    int t = threadIdx.x;
    for (int slot = 0; slot < 7; ++slot) {
        float lv[4]; int li[4];
        UNROLL for (int u = 0; u < 4; ++u) {
            int idx = slot * 1024 + 4 * t + u;
            lv[u] = pvals[idx];
            li[u] = pids[idx];
        }
        for (int k = 0; k < 16; ++k) {
            float bv = -1e30f; int bi = 1 << 30, bu = 0;
            UNROLL for (int u = 0; u < 4; ++u) {
                if (lv[u] > bv || (lv[u] == bv && lv[u] > -1e30f && li[u] < bi)) {
                    bv = lv[u]; bi = li[u]; bu = u;
                }
            }
            sv[t] = bv; si[t] = bi; st[t] = t; su[t] = bu;
            for (int l = 128; l; l >>= 1) {
                __syncthreads();
                if (t < l && (sv[t + l] > sv[t] || (sv[t + l] == sv[t] && sv[t + l] > -1e30f && si[t + l] < si[t]))) {
                    sv[t] = sv[t + l]; si[t] = si[t + l]; st[t] = st[t + l]; su[t] = su[t + l];
                }
            }
            __syncthreads();
            if (t == 0) {
                c_val[slot][k] = sv[0];
                c_id[slot][k] = si[0] < (1 << 30) ? si[0] : 0;
            }
            int wt = st[0], wu = su[0];
            UNROLL for (int u = 0; u < 4; ++u) if (t == wt && u == wu) lv[u] = -1e30f;
            __syncthreads();
        }
    }
    if (t == 0) sh_pred = tok_in[0];
    __syncthreads();
    for (int slot = 0; slot < 7; ++slot) {
        int pred = sh_pred;
        float ph = bf16_f32(pred_cb[(size_t)pred * 256 + (size_t)t]) * hp[slot * 256 + t];
        float best_sc = -1e30f;
        int best_id = c_id[slot][0];
        for (int k = 0; k < 16; ++k) {
            int cid = c_id[slot][k];
            sv[t] = ph * bf16_f32(succ_cb[(size_t)cid * 256 + (size_t)t]);
            for (int l = 128; l; l >>= 1) {
                __syncthreads();
                if (t < l) sv[t] += sv[t + l];
            }
            __syncthreads();
            float sc = c_val[slot][k] + sv[0];
            if (t == 0) sh_sc[k] = sc;
            if (sc > best_sc) { best_sc = sc; best_id = cid; }
        }
        if (t == 0) {
            float sum_p = 0.f;
            UNROLL for (int k = 0; k < 16; ++k) sum_p += expf(sh_sc[k] - best_sc);
            sh_pred = best_id;
            out_props[slot] = best_id;
            ((float *)out_props)[7 + slot] = sum_p > 0.f ? (1.f / sum_p) : 1.f;
        }
        __syncthreads();
    }
}

template __global__ void k_gemm<1, 1>(Jobs);
template __global__ void k_gemm<1, 2>(Jobs);
template __global__ void k_gemm<1, 4>(Jobs);
template __global__ void k_gemm<1, 8>(Jobs);
template __global__ void k_gemm<1, 16>(Jobs);
template __global__ void k_gemm<1, 32>(Jobs);
template __global__ void k_gemm<2, 1>(Jobs);
template __global__ void k_gemm<2, 2>(Jobs);
template __global__ void k_gemm<2, 4>(Jobs);
template __global__ void k_gemm<2, 8>(Jobs);
template __global__ void k_gemm<2, 16>(Jobs);
template __global__ void k_gemm<2, 32>(Jobs);
template __global__ void k_gemm<4, 1>(Jobs);
template __global__ void k_gemm<4, 2>(Jobs);
template __global__ void k_gemm<4, 4>(Jobs);
template __global__ void k_gemm<4, 8>(Jobs);
template __global__ void k_gemm<4, 16>(Jobs);
template __global__ void k_gemm<4, 32>(Jobs);
template __global__ void k_gemm<8, 1>(Jobs);
template __global__ void k_gemm<8, 2>(Jobs);
template __global__ void k_gemm<8, 4>(Jobs);
template __global__ void k_gemm<8, 8>(Jobs);
template __global__ void k_hscan<1>(const uint8_t *, int, const QA *, int, float *, float *, int *, int);
template __global__ void k_hexact<1>(Mat, const QA *, int, const int *, const int *, int, float *, int *);
template __global__ void k_hscan<2>(const uint8_t *, int, const QA *, int, float *, float *, int *, int);
template __global__ void k_hexact<2>(Mat, const QA *, int, const int *, const int *, int, float *, int *);
template __global__ void k_hscan<4>(const uint8_t *, int, const QA *, int, float *, float *, int *, int);
template __global__ void k_hexact<4>(Mat, const QA *, int, const int *, const int *, int, float *, int *);
template __global__ void k_hscan<8>(const uint8_t *, int, const QA *, int, float *, float *, int *, int);
template __global__ void k_hexact<8>(Mat, const QA *, int, const int *, const int *, int, float *, int *);
template __global__ void k_hup<4>(const float *, const float *, Mat, int, float *, float *, QA *, QA *);
template __global__ void k_hup<8>(const float *, const float *, Mat, int, float *, float *, QA *, QA *);
template __global__ void k_repack<2>(uint8_t *);
template __global__ void k_repack<3>(uint8_t *);
template __global__ void k_repack<4>(uint8_t *);
template __global__ void k_repack<7>(uint8_t *);
template __global__ void k_repack<8>(uint8_t *);
template __global__ void k_expert<2, 4>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expert<2, 2>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expert<3, 4>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expert<3, 2>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expert<7, 4>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expert<7, 2>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expertw<2, 4>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expertw<2, 2>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expertw<3, 4>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expertw<3, 2>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expertw<7, 4>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_expertw<7, 2>(const uint8_t *, size_t, int, int, float, const int *, const QA *, int, float *);
template __global__ void k_kv<0>(const float *, const float *, const float *, float *, float *, const Step *, const float2 *);
template __global__ void k_attn<0>(const float *, const float *, const float *, const float *, float *, const Step *, int, const float2 *);
template __global__ void k_deltanet<0>(const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, float *, float *, const Step *, int, float *, int, float *);
template __global__ void k_ple_out<0>(float *, const float *, const float *, const float *, int, const Step *, float *);
template __global__ void k_kv<1>(const float *, const float *, const float *, float *, float *, const Step *, const float2 *);
template __global__ void k_attn<1>(const float *, const float *, const float *, const float *, float *, const Step *, int, const float2 *);
template __global__ void k_deltanet<1>(const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, float *, float *, const Step *, int, float *, int, float *);
template __global__ void k_ple_out<1>(float *, const float *, const float *, const float *, int, const Step *, float *);
extern "C" __global__ void k_inject_vis(float *dst, const int *tok, const float *vis, int M, int streams) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H, d = idx - m * H;
    if (tok[m] != 248056) return;
    float v = vis[(size_t)m * H + d];
    float *p = dst + (size_t)m * streams * H + d;
    for (int s = 0; s < streams; ++s) p[s * H] = v;
}

template __global__ void k_gemm_tc<8>(Jobs);
template __global__ void k_gemm_tc<16>(Jobs);
template __global__ void k_gemm_tc<32>(Jobs);
template __global__ void k_deltanet_q<0>(const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, float *, float *, const Step *, int, float *, int, float *, QA *, int);
template __global__ void k_deltanet_q<1>(const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, float *, float *, const Step *, int, float *, int, float *, QA *, int);
