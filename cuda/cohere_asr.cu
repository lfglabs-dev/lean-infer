// Cohere Transcribe 2.0 (cohere_asr_v2) NVFP4 + Hadamard-64 + BF16 CUDA kernels:
//   - 8x Conv2d Subsampler (BF16/F32)
//   - 48-layer Macaron FastConformer Encoder (nvfp4Tile Tensor-Core GEMM + BF16 GLU/DepthwiseConv1d + 1D RoPE FlashAttn)
//   - 10 ms CTC + Word-Boundary Alignment Head (BF16/F32)
//   - CUDA-Graphed 8-layer GQA (8/4) + Cross-Attention (8/8) Autoregressive Decoder (nvfp4Tile warp-GEMV)
// Freestanding Clang NVPTX (--cuda-device-only -nocudainc -nocudalib, sm_90+ PTX 8.0).
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(t, b) __attribute__((launch_bounds(t, b)))
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long size_t;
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

DEV void sincosf_v(float x, float *sn, float *cs) {
    float qf = rintf_v(x * 0.6366197723675814f);
    int q = (int)qf;
    float r = fmaf_v(qf, -1.570796251296997f, x);
    r = fmaf_v(qf, -7.549789415861596e-8f, r);
    float r2 = r * r;
    float s = fmaf_v(fmaf_v(fmaf_v(-1.95152959e-4f, r2, 8.33216087e-3f), r2, -1.66666546e-1f), r2 * r, r);
    float c = fmaf_v(fmaf_v(fmaf_v(2.44331571e-5f, r2, -1.38873163e-3f), r2, 4.16666457e-2f), r2 * r2, fmaf_v(-0.5f, r2, 1.f));
    int m = q & 3;
    *sn = (m == 0) ? s : (m == 1) ? c : (m == 2) ? -s : -c;
    *cs = (m == 0) ? c : (m == 1) ? -s : (m == 2) ? -c : s;
}

DEV float silu_v(float x) { return x / (1.f + expf_v(-x)); }
DEV float sigmoid_v(float x) { return 1.f / (1.f + expf_v(-x)); }

DEV float gelu_erf(float x) {
    float z = x * 0.7071067811865475f;
    float a = fabsf_v(z);
    float t = 1.f / fmaf_v(0.3275911f, a, 1.f);
    float poly = t * fmaf_v(t, fmaf_v(t, fmaf_v(t, fmaf_v(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    float erf_a = 1.f - poly * expf_v(-a * a);
    float erf_z = z < 0.f ? -erf_a : erf_a;
    return 0.5f * x * (1.f + erf_z);
}

DEV uint16_t f32_to_bf16(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

DEV float bf16_to_f32(uint16_t u) {
    return __builtin_bit_cast(float, (uint32_t)u << 16);
}

DEV void e2m1x2_to_f32x2(uint8_t byte, float *f0, float *f1) {
    uint16_t b16 = (uint16_t)byte;
    uint32_t f16x2;
    asm("{ .reg .b8 x8; cvt.u8.u16 x8, %1; cvt.rn.f16x2.e2m1x2 %0, x8; }" : "=r"(f16x2) : "h"(b16));
    uint16_t h0 = (uint16_t)(f16x2 & 0xFFFFu), h1 = (uint16_t)(f16x2 >> 16);
    float a, b;
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(h1));
    *f0 = a;
    *f1 = b;
}

DEV uint32_t f32x2_to_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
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

extern "C" {

// 1. RMSNorm(dim, eps) -> optional y_f32 and/or y_bf16. Grid: (M, 1, 1), Block: 256.
__global__ void k_cas_rmsnorm(
    const float *x, const float *w, float *y_f32, uint16_t *y_bf16, int dim, float eps
) {
    __shared__ float sm[8];
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *xm = x + (size_t)m * dim;
    float ss = 0.f;
    for (int i = tid; i < dim; i += 256) ss = fmaf_v(xm[i], xm[i], ss);
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s / (float)dim + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < dim; i += 256) {
        float v = xm[i] * inv * w[i];
        if (y_f32) y_f32[(size_t)m * dim + i] = v;
        if (y_bf16) y_bf16[(size_t)m * dim + i] = f32_to_bf16(v);
    }
}

// 2. Orthonormal FWHT-64 (* 0.125f) -> y_f32 and/or y_bf16. Grid: ((cols+63)/64, M, 1), Block: 64.
__global__ void k_cas_fwht64(
    const float *x, float *y_f32, uint16_t *y_bf16, int cols
) {
    __shared__ float sv[64];
    const int cg = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const int c = cg * 64 + tid;
    sv[tid] = (c < cols) ? x[(size_t)m * cols + c] : 0.f;
    __syncthreads();
    for (int len = 1; len < 64; len <<= 1) {
        int grp = tid / len;
        int partner = (grp & 1) ? (tid - len) : (tid + len);
        float a = sv[tid], b = sv[partner];
        __syncthreads();
        sv[tid] = (grp & 1) ? (b - a) : (a + b);
        __syncthreads();
    }
    if (c < cols) {
        float v = sv[tid] * 0.125f;
        size_t o = (size_t)m * cols + c;
        if (y_f32) y_f32[o] = v;
        if (y_bf16) y_bf16[o] = f32_to_bf16(v);
    }
}

// 3. Blackwell sm_121a Tensor-Core nvfp4Tile GEMM (BM = 64 x BN = 64, 64-bit vector load + hardware cvt.rn.f16x2.e2m1x2):
// Y[M, N] = X_bf16[M, K] @ W_nvfp4[N, K]^T + bias[N]
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128.
// mode: 0 = store F32; 1 = residual add (y += res_scale * v).
__global__ __launch_bounds__(128, 2) void k_cas_gemm_nvfp4(
    const uint16_t *X, const uint8_t *W_tiles, const float *bias,
    float *Y, int M, int N, int K, int mode, float res_scale
) {
    __shared__ __align__(16) uint16_t shX[64][64];
    __shared__ __align__(16) uint16_t shW[64][64];
    const int rt = blockIdx.x, n_base = rt * 64, m_base = blockIdx.y * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int wn0 = warp * 16 + r_sub, wn1 = wn0 + 8;
    const int gn0 = n_base + wn0, gn1 = n_base + wn1;
    const int col_tiles = (K + 63) >> 6;

    float acc[8][4];
    UNROLL for (int mt = 0; mt < 8; ++mt)
        UNROLL for (int i = 0; i < 4; ++i) acc[mt][i] = 0.f;

    for (int cg = 0; cg < col_tiles; ++cg) {
        const int k0 = cg * 64, krem = K - k0;
        UNROLL for (int pass = 0; pass < 8; ++pass) {
            int idx = tid + pass * 128;
            int tm = idx >> 4, c4 = (idx & 15) * 4;
            int gm = m_base + tm;
            if (gm < M && c4 + 3 < krem) {
                *(uint64_t *)&shX[tm][c4] = *(const uint64_t *)(X + (size_t)gm * K + k0 + c4);
            } else {
                UNROLL for (int j = 0; j < 4; ++j)
                    shX[tm][c4 + j] = (gm < M && c4 + j < krem) ? X[(size_t)gm * K + k0 + c4 + j] : (uint16_t)0;
            }
        }
        const uint8_t *st = W_tiles + ((size_t)rt * col_tiles + cg) * 2432u;
        UNROLL for (int pass = 0; pass < 2; ++pass) {
            int bi = tid + pass * 128;
            int lr = bi >> 2, blk = bi & 3;
            float s2 = ((const float *)(st + 2304u))[lr >> 2];
            float eff = s2 * ue4m3_to_f32(st[2048u + lr * 4 + blk]);
            uint64_t nb8 = *(const uint64_t *)(st + lr * 32 + blk * 8);
            uint32_t *dst32 = (uint32_t *)&shW[lr][blk * 16];
            UNROLL for (int k = 0; k < 8; ++k) {
                float f0, f1;
                e2m1x2_to_f32x2((uint8_t)((nb8 >> (8 * k)) & 0xFFu), &f0, &f1);
                dst32[k] = f32x2_to_bf16x2(f0 * eff, f1 * eff);
            }
        }
        __syncthreads();

        UNROLL for (int kh = 0; kh < 4; ++kh) {
            const int xoff = kh * 16;
            uint32_t a0 = *(const uint32_t *)&shW[wn0][xoff + 2 * t_sub];
            uint32_t a2 = *(const uint32_t *)&shW[wn0][xoff + 8 + 2 * t_sub];
            uint32_t a1 = *(const uint32_t *)&shW[wn1][xoff + 2 * t_sub];
            uint32_t a3 = *(const uint32_t *)&shW[wn1][xoff + 8 + 2 * t_sub];
            UNROLL for (int mt = 0; mt < 8; ++mt) {
                int bn = mt * 8 + r_sub;
                uint32_t b0 = *(const uint32_t *)&shX[bn][xoff + 2 * t_sub];
                uint32_t b1 = *(const uint32_t *)&shX[bn][xoff + 8 + 2 * t_sub];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    const float b_n0 = (bias && gn0 < N) ? bias[gn0] : 0.f;
    const float b_n1 = (bias && gn1 < N) ? bias[gn1] : 0.f;
    UNROLL for (int mt = 0; mt < 8; ++mt) {
        int gm0 = m_base + mt * 8 + 2 * t_sub, gm1 = gm0 + 1;
        if (gn0 < N) {
            if (gm0 < M) {
                float v = acc[mt][0] + b_n0;
                size_t o = (size_t)gm0 * N + gn0;
                if (mode == 0) Y[o] = v; else Y[o] = fmaf_v(res_scale, v, Y[o]);
            }
            if (gm1 < M) {
                float v = acc[mt][1] + b_n0;
                size_t o = (size_t)gm1 * N + gn0;
                if (mode == 0) Y[o] = v; else Y[o] = fmaf_v(res_scale, v, Y[o]);
            }
        }
        if (gn1 < N) {
            if (gm0 < M) {
                float v = acc[mt][2] + b_n1;
                size_t o = (size_t)gm0 * N + gn1;
                if (mode == 0) Y[o] = v; else Y[o] = fmaf_v(res_scale, v, Y[o]);
            }
            if (gm1 < M) {
                float v = acc[mt][3] + b_n1;
                size_t o = (size_t)gm1 * N + gn1;
                if (mode == 0) Y[o] = v; else Y[o] = fmaf_v(res_scale, v, Y[o]);
            }
        }
    }
}

// 4. Tensor-Core BF16 GEMM: Y[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T + bias[N]
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 128.
// mode: 0 = store F32; 1 = residual add F32; 2 = store BF16.
__global__ __launch_bounds__(128, 2) void k_cas_gemm_bf16(
    const uint16_t *X, const uint16_t *W, const float *bias,
    float *y_f32, uint16_t *y_bf16, int M, int N, int K, int mode
) {
    __shared__ __align__(16) uint16_t shX[32][32];
    const int n_base = blockIdx.x * 64, m_base = blockIdx.y * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int gn0 = n_base + warp * 16 + r_sub, gn1 = gn0 + 8;

    float acc[4][4];
    UNROLL for (int mt = 0; mt < 4; ++mt)
        UNROLL for (int i = 0; i < 4; ++i) acc[mt][i] = 0.f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int krem = K - k0;
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            int tm = idx >> 3, c4 = (idx & 7) * 4;
            int gm = m_base + tm;
            if (gm < M && c4 + 3 < krem) {
                *(uint64_t *)&shX[tm][c4] = *(const uint64_t *)(X + (size_t)gm * K + k0 + c4);
            } else {
                UNROLL for (int j = 0; j < 4; ++j)
                    shX[tm][c4 + j] = (gm < M && c4 + j < krem) ? X[(size_t)gm * K + k0 + c4 + j] : (uint16_t)0;
            }
        }
        __syncthreads();

        UNROLL for (int kh = 0; kh < 2; ++kh) {
            const int kk = k0 + kh * 16;
            if (kk < K) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (gn0 < N) {
                    const uint16_t *w0 = W + (size_t)gn0 * K + kk;
                    a0 = *(const uint32_t *)(w0 + 2 * t_sub);
                    a2 = *(const uint32_t *)(w0 + 8 + 2 * t_sub);
                }
                if (gn1 < N) {
                    const uint16_t *w1 = W + (size_t)gn1 * K + kk;
                    a1 = *(const uint32_t *)(w1 + 2 * t_sub);
                    a3 = *(const uint32_t *)(w1 + 8 + 2 * t_sub);
                }
                const int xoff = kh * 16;
                UNROLL for (int mt = 0; mt < 4; ++mt) {
                    int bn = mt * 8 + r_sub;
                    uint32_t b0 = *(const uint32_t *)&shX[bn][xoff + 2 * t_sub];
                    uint32_t b1 = *(const uint32_t *)&shX[bn][xoff + 8 + 2 * t_sub];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    const float b_n0 = (bias && gn0 < N) ? bias[gn0] : 0.f;
    const float b_n1 = (bias && gn1 < N) ? bias[gn1] : 0.f;
    UNROLL for (int mt = 0; mt < 4; ++mt) {
        int gm0 = m_base + mt * 8 + 2 * t_sub, gm1 = gm0 + 1;
        if (gn0 < N) {
            if (gm0 < M) {
                float v = acc[mt][0] + b_n0;
                size_t o = (size_t)gm0 * N + gn0;
                if (mode == 0) y_f32[o] = v; else if (mode == 1) y_f32[o] += v; else y_bf16[o] = f32_to_bf16(v);
            }
            if (gm1 < M) {
                float v = acc[mt][1] + b_n0;
                size_t o = (size_t)gm1 * N + gn0;
                if (mode == 0) y_f32[o] = v; else if (mode == 1) y_f32[o] += v; else y_bf16[o] = f32_to_bf16(v);
            }
        }
        if (gn1 < N) {
            if (gm0 < M) {
                float v = acc[mt][2] + b_n1;
                size_t o = (size_t)gm0 * N + gn1;
                if (mode == 0) y_f32[o] = v; else if (mode == 1) y_f32[o] += v; else y_bf16[o] = f32_to_bf16(v);
            }
            if (gm1 < M) {
                float v = acc[mt][3] + b_n1;
                size_t o = (size_t)gm1 * N + gn1;
                if (mode == 0) y_f32[o] = v; else if (mode == 1) y_f32[o] += v; else y_bf16[o] = f32_to_bf16(v);
            }
        }
    }
}

// 5. Blackwell sm_121a 128B-coalesced single-token (M=1) nvfp4Tile GEMV (4 rows/warp = 32 rows/CTA, cvt.rn.f16x2.e2m1x2).
// Grid: ((N + 31) / 32, 1, 1), Block: 256 (8 warps x 4 rows/warp = 32 rows/CTA).
__global__ void k_cas_gemv_nvfp4(
    const float *x, const uint8_t *W_tiles, const float *bias,
    float *y, int N, int K, int mode, float res_scale
) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub_r = lane >> 3, seg = lane & 7; // 8 lanes per row, 4 bytes (8 weights) per lane!
    const int row = blockIdx.x * 32 + warp * 4 + sub_r;
    if (row >= N) return;
    const int rt = row >> 6, lr = row & 63, blk = seg >> 1;
    const int col_tiles = (K + 63) >> 6;
    float acc = 0.f;
    for (int cg = 0; cg < col_tiles; ++cg) {
        const uint8_t *st = W_tiles + ((size_t)rt * col_tiles + cg) * 2432u;
        uint32_t nb4 = *(const uint32_t *)(st + lr * 32 + seg * 4);
        float eff = ((const float *)(st + 2304u))[lr >> 2] * ue4m3_to_f32(st[2048u + lr * 4 + blk]);
        int c0 = cg * 64 + seg * 8;
        float sub = 0.f;
        if (c0 + 7 < K) {
            UNROLL for (int k = 0; k < 4; ++k) {
                float f0, f1;
                e2m1x2_to_f32x2((uint8_t)((nb4 >> (8 * k)) & 0xFFu), &f0, &f1);
                sub = fmaf_v(f0, x[c0 + 2 * k], sub);
                sub = fmaf_v(f1, x[c0 + 2 * k + 1], sub);
            }
        } else {
            UNROLL for (int k = 0; k < 4; ++k) {
                float f0, f1;
                e2m1x2_to_f32x2((uint8_t)((nb4 >> (8 * k)) & 0xFFu), &f0, &f1);
                if (c0 + 2 * k < K) sub = fmaf_v(f0, x[c0 + 2 * k], sub);
                if (c0 + 2 * k + 1 < K) sub = fmaf_v(f1, x[c0 + 2 * k + 1], sub);
            }
        }
        acc = fmaf_v(sub, eff, acc);
    }
    UNROLL for (int off = 4; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, acc), o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o) : "r"(b), "r"(off));
        acc += __builtin_bit_cast(float, o);
    }
    if (seg == 0) {
        float v = acc + (bias ? bias[row] : 0.f);
        if (mode == 0) y[row] = v; else y[row] = fmaf_v(res_scale, v, y[row]);
    }
}

// 5b. Multi-matrix fused M=1 nvfp4Tile GEMV (launches Q+K+V or Gate+Up in ONE kernel node to fill all SMs!).
// Grid: ((N0 + N1 + N2 + 31) / 32, 1, 1), Block: 256. (Pass N2=0, W2=NULL for 2-way Gate+Up).
__global__ void k_cas_gemv_nvfp4_multi(
    const float *x,
    const uint8_t *W0, float *y0, int N0,
    const uint8_t *W1, float *y1, int N1,
    const uint8_t *W2, float *y2, int N2,
    int K
) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub_r = lane >> 3, seg = lane & 7;
    int grow = blockIdx.x * 32 + warp * 4 + sub_r;
    const uint8_t *W_tiles;
    float *y;
    int row, N;
    if (grow < N0) {
        W_tiles = W0; y = y0; row = grow; N = N0;
    } else if (grow < N0 + N1) {
        W_tiles = W1; y = y1; row = grow - N0; N = N1;
    } else {
        W_tiles = W2; y = y2; row = grow - N0 - N1; N = N2;
    }
    if (!W_tiles || row >= N) return;
    const int rt = row >> 6, lr = row & 63, blk = seg >> 1;
    const int col_tiles = (K + 63) >> 6;
    float acc = 0.f;
    for (int cg = 0; cg < col_tiles; ++cg) {
        const uint8_t *st = W_tiles + ((size_t)rt * col_tiles + cg) * 2432u;
        uint32_t nb4 = *(const uint32_t *)(st + lr * 32 + seg * 4);
        float eff = ((const float *)(st + 2304u))[lr >> 2] * ue4m3_to_f32(st[2048u + lr * 4 + blk]);
        int c0 = cg * 64 + seg * 8;
        float sub = 0.f;
        UNROLL for (int k = 0; k < 4; ++k) {
            float f0, f1;
            e2m1x2_to_f32x2((uint8_t)((nb4 >> (8 * k)) & 0xFFu), &f0, &f1);
            sub = fmaf_v(f0, x[c0 + 2 * k], sub);
            sub = fmaf_v(f1, x[c0 + 2 * k + 1], sub);
        }
        acc = fmaf_v(sub, eff, acc);
    }
    UNROLL for (int off = 4; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, acc), o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o) : "r"(b), "r"(off));
        acc += __builtin_bit_cast(float, o);
    }
    if (seg == 0) y[row] = acc;
}

// 6. Warp-coalesced single-token (M=1) BF16 GEMV (for proj_out [16384, 1024], 4 rows/warp = 32 rows/CTA).
// Grid: ((N + 31) / 32, 1, 1), Block: 256.
__global__ void k_cas_gemv_bf16(
    const float *x, const uint16_t *W, const float *bias, float *y, int N, int K
) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub_r = lane >> 3, seg = lane & 7;
    const int row = blockIdx.x * 32 + warp * 4 + sub_r;
    if (row >= N) return;
    const uint16_t *wr = W + (size_t)row * K;
    float acc = 0.f;
    for (int c = seg * 8; c < K; c += 64) {
        uint64_t p0 = *(const uint64_t *)(wr + c);
        uint64_t p1 = *(const uint64_t *)(wr + c + 4);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p0 & 0xFFFFu)), x[c], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p0 >> 16) & 0xFFFFu)), x[c + 1], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p0 >> 32) & 0xFFFFu)), x[c + 2], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p0 >> 48)), x[c + 3], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p1 & 0xFFFFu)), x[c + 4], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p1 >> 16) & 0xFFFFu)), x[c + 5], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)((p1 >> 32) & 0xFFFFu)), x[c + 6], acc);
        acc = fmaf_v(bf16_to_f32((uint16_t)(p1 >> 48)), x[c + 7], acc);
    }
    UNROLL for (int off = 4; off > 0; off >>= 1) {
        int b = __builtin_bit_cast(int, acc), o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o) : "r"(b), "r"(off));
        acc += __builtin_bit_cast(float, o);
    }
    if (seg == 0) y[row] = acc + (bias ? bias[row] : 0.f);
}

// 7. SwiGLU(gate, up) -> y_f32 and optional y_bf16; plus F32->BF16 cast helper.
__global__ void k_cas_swiglu(
    const float *gate, const float *up, float *y_f32, uint16_t *y_bf16, int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = silu_v(gate[i]) * up[i];
    if (y_f32) y_f32[i] = v;
    if (y_bf16) y_bf16[i] = f32_to_bf16(v);
}

__global__ void k_cas_f32_to_bf16(const float *x, uint16_t *y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = f32_to_bf16(x[i]);
}

// 8. Subsampler Conv2d stages (NCHW [1, C, H, W]):
// k_cas_sub_conv3x3_s2: 3x3 stride-2 pad-1 (depthwise=0: 1->256 + SiLU; depthwise=1: 256->256 no act)
__global__ void k_cas_sub_conv3x3_s2(
    const float *in_img, const uint16_t *w_bf16, const float *bias,
    float *out_img, int H_in, int W_in, int H_out, int W_out, int C_out, int depthwise, int apply_silu
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = C_out * H_out * W_out;
    if (idx >= total) return;
    int wf = idx % W_out;
    int tmp = idx / W_out;
    int ht = tmp % H_out;
    int oc = tmp / H_out;

    float acc = bias[oc];
    const uint16_t *wc = w_bf16 + (size_t)oc * 9;
    const float *src = depthwise ? (in_img + (size_t)oc * H_in * W_in) : in_img;
    UNROLL for (int kh = 0; kh < 3; ++kh) {
        int ih = ht * 2 + kh - 1;
        if (ih >= 0 && ih < H_in) {
            UNROLL for (int kw = 0; kw < 3; ++kw) {
                int iw = wf * 2 + kw - 1;
                if (iw >= 0 && iw < W_in) {
                    acc = fmaf_v(bf16_to_f32(wc[kh * 3 + kw]), src[(size_t)ih * W_in + iw], acc);
                }
            }
        }
    }
    if (apply_silu) acc = silu_v(acc);
    out_img[idx] = acc;
}

// Pointwise 1x1 Conv2d [256, H, W] -> [256, H, W] + SiLU; optional transpose_to_bf16 [H, 256 * W]
__global__ void k_cas_sub_pw1x1_silu(
    const float *in_img, const uint16_t *w_bf16, const float *bias,
    float *out_img, uint16_t *flat_bf16, int H, int W, int C
) {
    int hw = blockIdx.x, oc = threadIdx.x; // Block: 256 = C
    if (oc >= C) return;
    int HW = H * W;
    const uint16_t *wr = w_bf16 + (size_t)oc * C;
    float acc = bias[oc];
    for (int ic = 0; ic < C; ++ic) {
        acc = fmaf_v(bf16_to_f32(wr[ic]), in_img[(size_t)ic * HW + hw], acc);
    }
    acc = silu_v(acc);
    if (out_img) out_img[(size_t)oc * HW + hw] = acc;
    if (flat_bf16) {
        int ht = hw / W, wf = hw % W;
        flat_bf16[(size_t)ht * (C * W) + oc * W + wf] = f32_to_bf16(acc);
    }
}

// 9. Conformer Conv1d module: GLU(pw1_out [T, 2560] -> [T, 1280]) + folded DepthwiseConv1d(k=9, p=4) + SiLU -> BF16
__global__ void k_cas_glu(const float *pw1, float *glu, int T, int H) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H, c = idx - t * H;
    const float *row = pw1 + (size_t)t * (2 * H);
    glu[idx] = row[c] * sigmoid_v(row[c + H]);
}

__global__ void k_cas_dwconv9_silu_bf16(
    const float *glu, const float *dw_w, const float *dw_b, float *out_f32, uint16_t *out_bf16, int T, int H
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H, c = idx - t * H;
    const float *wc = dw_w + (size_t)c * 9;
    float acc = dw_b[c];
    UNROLL for (int k = 0; k < 9; ++k) {
        int tk = t + k - 4;
        if (tk >= 0 && tk < T) acc = fmaf_v(wc[k], glu[(size_t)tk * H + c], acc);
    }
    float v = silu_v(acc);
    if (out_f32) out_f32[idx] = v;
    if (out_bf16) out_bf16[idx] = f32_to_bf16(v);
}

// 10. Per-head RMSNorm(head_dim, eps=2.44140625e-10) + optional 1D NeoX RoPE (theta=10000).
// Grid: (M, nheads, 1), Block: 160 (or 128, launch 160).
__global__ void k_cas_qknorm_rope(
    float *qk, const float *norm_w, int nheads, int head_dim, int use_rope, int pos_base, float eps
) {
    __shared__ float sm[8];
    const int m = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float *vec = qk + ((size_t)m * nheads + h) * head_dim;
    float v = (tid < head_dim) ? vec[tid] : 0.f;
    float ss = warp_sum(v * v);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nw = (head_dim + 31) >> 5;
        float s = (lane < nw) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s / (float)head_dim + eps);
    }
    __syncthreads();
    if (tid < head_dim) {
        vec[tid] = v * sm[0] * norm_w[tid];
    }
    if (!use_rope) return;
    __syncthreads();
    int half = head_dim >> 1;
    if (tid < half) {
        float inv_freq = expf_v(-9.210340371976184f * (float)(2 * tid) / (float)head_dim);
        float sn, cs;
        sincosf_v((float)(pos_base + m) * inv_freq, &sn, &cs);
        float x1 = vec[tid], x2 = vec[tid + half];
        vec[tid]        = x1 * cs - x2 * sn;
        vec[tid + half] = x2 * cs + x1 * sn;
    }
}

// 11. Tiled Multi-Head / GQA FlashAttention (supports head_dim <= 160, causal or bidirectional, BF16 output).
// Also optionally writes K/V into KV cache if kv_cache_k != NULL!
// Grid: ((M_q + 7) / 8, nq, 1), Block: 256 (8 warps = 8 queries/CTA).
__global__ void k_cas_flash_attn_bf16(
    const float *Q, const float *K, const float *V, uint16_t *out_bf16,
    int M_q, int M_kv, int nq, int nkv, int head_dim, int is_causal
) {
    enum { BK = 16, MAXD = 160 };
    __shared__ float sK[BK][MAXD + 2];
    __shared__ float sV[BK][MAXD + 2];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qi = blockIdx.x * 8 + warp, hq = blockIdx.y;
    const int hkv = hq / (nq / nkv);
    const float scale = 1.f / sqrtf_rn((float)head_dim);

    float q[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    if (qi < M_q) {
        const float *qp = Q + ((size_t)qi * nq + hq) * head_dim;
        UNROLL for (int e = 0; e < 5; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) q[e] = qp[d] * scale;
        }
    }

    float m_i = -1e30f, l_i = 0.f;
    float o[5] = {0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < M_kv; k0 += BK) {
        if (is_causal && k0 > qi && (blockIdx.x * 8 + 7) < k0) break;
        const int kend = (k0 + BK < M_kv) ? (k0 + BK) : M_kv;
        const int kcnt = kend - k0;
        for (int idx = tid; idx < kcnt * head_dim; idx += 256) {
            int r = idx / head_dim, d = idx - r * head_dim;
            size_t kv_off = ((size_t)(k0 + r) * nkv + hkv) * head_dim + d;
            sK[r][d] = K[kv_off];
            sV[r][d] = V[kv_off];
        }
        __syncthreads();

        if (qi < M_q) {
            for (int r = 0; r < kcnt; ++r) {
                if (is_causal && (k0 + r) > qi) break;
                float dot = 0.f;
                UNROLL for (int e = 0; e < 5; ++e) {
                    int d = lane + e * 32;
                    if (d < head_dim) dot = fmaf_v(q[e], sK[r][d], dot);
                }
                float score = warp_sum(dot);
                float m_new = fmaxf_v(m_i, score);
                float alpha = expf_v(m_i - m_new);
                float p = expf_v(score - m_new);
                l_i = l_i * alpha + p;
                UNROLL for (int e = 0; e < 5; ++e) {
                    int d = lane + e * 32;
                    if (d < head_dim) o[e] = o[e] * alpha + p * sV[r][d];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < M_q) {
        float inv_l = (l_i > 0.f) ? (1.f / l_i) : 0.f;
        uint16_t *dst = out_bf16 + ((size_t)qi * nq + hq) * head_dim;
        UNROLL for (int e = 0; e < 5; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) dst[d] = f32_to_bf16(o[e] * inv_l);
        }
    }
}

// 12. Decoder embedding lookup (prefill M tokens from int *tok_ids, or M=1 inside CUDA Graph).
__global__ void k_cas_embed(
    const uint16_t *embed_bf16, const int *tok_ids, float *out_f32, int M, int H
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H, d = idx - m * H;
    int tid = tok_ids[m];
    out_f32[idx] = bf16_to_f32(embed_bf16[(size_t)tid * H + d]);
}

// 13a. CUDA-Graphed single-token Decoder KV-cache update (K RMSNorm + RoPE at *d_pos + write K,V).
// Grid: (4, 1, 1) [1 CTA per KV head 0..3, 128 threads = head_dim=128].
__global__ void k_cas_dec_kv_write_1(
    const float *k_in, const float *v_in, const float *k_norm,
    float *kv_k, float *kv_v, const int *d_pos, float eps
) {
    __shared__ float sm[4];
    __shared__ float sk[128];
    const int hkv = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int pos = *d_pos;

    float kv = k_in[hkv * 128 + tid];
    float kss = warp_sum(kv * kv);
    if (lane == 0) sm[warp] = kss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 128.f) + eps);
    }
    __syncthreads();
    sk[tid] = kv * sm[0] * k_norm[tid];
    __syncthreads();
    if (tid < 64) {
        float inv_freq = expf_v(-9.210340371976184f * (float)(2 * tid) * (1.f / 128.f));
        float sn, cs;
        sincosf_v((float)pos * inv_freq, &sn, &cs);
        float x1 = sk[tid], x2 = sk[tid + 64];
        sk[tid]      = x1 * cs - x2 * sn;
        sk[tid + 64] = x2 * cs + x1 * sn;
    }
    __syncthreads();
    size_t coff = ((size_t)pos * 4 + hkv) * 128 + tid;
    kv_k[coff] = sk[tid];
    kv_v[coff] = v_in[hkv * 128 + tid];
}

// Separate online-softmax causal decode attention after all 4 KV heads are written to global memory!
// Grid: (8, 1, 1), Block: 128 (4 warps split time [0..pos] across warps!).
__global__ void k_cas_dec_self_attn_2(
    const float *q_in, const float *q_norm, const float *kv_k, const float *kv_v,
    const int *d_pos, float *attn_out, float eps
) {
    __shared__ float sm[8];
    __shared__ float sq[128];
    __shared__ float s_m[4], s_l[4], s_o[4][128];
    const int hq = blockIdx.x, hkv = hq >> 1, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int pos = *d_pos, len = pos + 1;

    float qv = q_in[hq * 128 + tid];
    float qss = warp_sum(qv * qv);
    if (lane == 0) sm[warp] = qss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 128.f) + eps);
    }
    __syncthreads();
    sq[tid] = qv * sm[0] * q_norm[tid];
    __syncthreads();
    if (tid < 64) {
        float inv_freq = expf_v(-9.210340371976184f * (float)(2 * tid) * (1.f / 128.f));
        float sn, cs;
        sincosf_v((float)pos * inv_freq, &sn, &cs);
        float x1 = sq[tid], x2 = sq[tid + 64];
        sq[tid]      = x1 * cs - x2 * sn;
        sq[tid + 64] = x2 * cs + x1 * sn;
    }
    __syncthreads();

    const float scale = 1.f / sqrtf_rn(128.f);
    float q0 = sq[lane] * scale, q1 = sq[lane + 32] * scale;
    float q2 = sq[lane + 64] * scale, q3 = sq[lane + 96] * scale;

    float m_w = -1e30f, l_w = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (int t = warp; t < len; t += 4) {
        const float *kp = kv_k + ((size_t)t * 4 + hkv) * 128;
        const float *vp = kv_v + ((size_t)t * 4 + hkv) * 128;
        float dot = q0 * kp[lane] + q1 * kp[lane + 32] + q2 * kp[lane + 64] + q3 * kp[lane + 96];
        float score = warp_sum(dot);
        float m_new = fmaxf_v(m_w, score);
        float alpha = expf_v(m_w - m_new);
        float p = expf_v(score - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * vp[lane];
        o1 = o1 * alpha + p * vp[lane + 32];
        o2 = o2 * alpha + p * vp[lane + 64];
        o3 = o3 * alpha + p * vp[lane + 96];
        m_w = m_new;
    }
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_o[warp][lane] = o0; s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2; s_o[warp][lane + 96] = o3;
    __syncthreads();

    float m_all = fmaxf_v(fmaxf_v(s_m[0], s_m[1]), fmaxf_v(s_m[2], s_m[3]));
    float l_all = 0.f, out_v = 0.f;
    UNROLL for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.f) {
            float a = expf_v(s_m[w] - m_all);
            l_all += s_l[w] * a;
            out_v += s_o[w][tid] * a;
        }
    }
    attn_out[hq * 128 + tid] = (l_all > 0.f) ? (out_v / l_all) : 0.f;
}

// 14. CUDA-Graphed single-token Decoder Cross-Attention (Q RMSNorm(128), NO RoPE, over [0..*d_enc_len) precomputed K/V).
// Grid: (8, 1, 1), Block: 128.
__global__ void k_cas_dec_cross_attn_1(
    const float *q_in, const float *q_norm, const float *cross_k, const float *cross_v,
    const int *d_enc_len, float *attn_out, float eps
) {
    __shared__ float sm[4];
    __shared__ float sq[128];
    __shared__ float s_m[4], s_l[4], s_o[4][128];
    const int hq = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int len = *d_enc_len;

    float qv = q_in[hq * 128 + tid];
    float qss = warp_sum(qv * qv);
    if (lane == 0) sm[warp] = qss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s * (1.f / 128.f) + eps);
    }
    __syncthreads();
    sq[tid] = qv * sm[0] * q_norm[tid];
    __syncthreads();

    const float scale = 1.f / sqrtf_rn(128.f);
    float q0 = sq[lane] * scale, q1 = sq[lane + 32] * scale;
    float q2 = sq[lane + 64] * scale, q3 = sq[lane + 96] * scale;

    float m_w = -1e30f, l_w = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (int t = warp; t < len; t += 4) {
        const float *kp = cross_k + ((size_t)t * 8 + hq) * 128;
        const float *vp = cross_v + ((size_t)t * 8 + hq) * 128;
        float dot = q0 * kp[lane] + q1 * kp[lane + 32] + q2 * kp[lane + 64] + q3 * kp[lane + 96];
        float score = warp_sum(dot);
        float m_new = fmaxf_v(m_w, score);
        float alpha = expf_v(m_w - m_new);
        float p = expf_v(score - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * vp[lane];
        o1 = o1 * alpha + p * vp[lane + 32];
        o2 = o2 * alpha + p * vp[lane + 64];
        o3 = o3 * alpha + p * vp[lane + 96];
        m_w = m_new;
    }
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_o[warp][lane] = o0; s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2; s_o[warp][lane + 96] = o3;
    __syncthreads();

    float m_all = fmaxf_v(fmaxf_v(s_m[0], s_m[1]), fmaxf_v(s_m[2], s_m[3]));
    float l_all = 0.f, out_v = 0.f;
    UNROLL for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.f) {
            float a = expf_v(s_m[w] - m_all);
            l_all += s_l[w] * a;
            out_v += s_o[w][tid] * a;
        }
    }
    attn_out[hq * 128 + tid] = (l_all > 0.f) ? (out_v / l_all) : 0.f;
}

// 15. Copy prefill K/V [M, 4*128] into KV cache [0..M) and argmax(16384) + increment *d_pos.
__global__ void k_cas_copy_f32(const float *src, float *dst, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_cas_argmax_inc(const float *logits, int vocab, int *d_tok, int *d_pos, int *d_ring) {
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    UNROLL for (int off = 16; off > 0; off >>= 1) {
        int bv = __builtin_bit_cast(int, best_v), ov, oi;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(ov) : "r"(bv), "r"(off));
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi) : "r"(best_i), "r"(off));
        float fv = __builtin_bit_cast(float, ov);
        if (fv > best_v || (fv == best_v && oi < best_i)) { best_v = fv; best_i = oi; }
    }
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int fi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        *d_tok = fi;
        if (d_ring) *d_ring = fi;
        if (d_pos) *d_pos = *d_pos + 1;
    }
}

// 16. 10 ms Word-Boundary Alignment Head GPU kernels (Projector + GroupNorm(1, 256) + Dilated Conv1d k=5 + k=1).
__global__ void k_cas_wb_proj(
    const float *enc_p, const float *sub_emb, const float *mel,
    const float *mel_w, const float *mel_b, float *out_h, int T_mel, int T_enc
) {
    // Grid: (T_mel, 1, 1), Block: 256 (tid = oc in 0..255).
    const int t = blockIdx.x, oc = threadIdx.x;
    const int te = t >> 3, sf = t & 7;
    float base = (te < T_enc ? enc_p[(size_t)te * 256 + oc] : 0.f) + (te < T_enc ? sub_emb[sf * 256 + oc] : 0.f);
    const float *mw = mel_w + (size_t)oc * (128 * 5);
    float macc = mel_b[oc];
    UNROLL for (int k = 0; k < 5; ++k) {
        int tk = t + k - 2;
        if (tk >= 0 && tk < T_mel) {
            const float *mp = mel + (size_t)tk * 128;
            for (int ic = 0; ic < 128; ++ic) macc = fmaf_v(mw[ic * 5 + k], mp[ic], macc);
        }
    }
    out_h[(size_t)t * 256 + oc] = base + macc;
}

__global__ void k_cas_wb_groupnorm(
    const float *x, const float *nw, const float *nb, float *y, int T_mel
) {
    // 1 CTA of 256 threads computes exact GroupNorm(1, 256, eps=1e-5) over [T_mel, 256].
    __shared__ float sm[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int total = T_mel * 256;
    float sum = 0.f;
    for (int i = tid; i < total; i += 256) sum += x[i];
    sum = warp_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = s / (float)total;
    }
    __syncthreads();
    const float mean = sm[0];
    float vsum = 0.f;
    for (int i = tid; i < total; i += 256) {
        float d = x[i] - mean;
        vsum = fmaf_v(d, d, vsum);
    }
    vsum = warp_sum(vsum);
    if (lane == 0) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s / (float)total + 1e-5f);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < total; i += 256) {
        int c = i & 255;
        y[i] = fmaf_v((x[i] - mean) * inv, nw[c], nb[c]);
    }
}

__global__ void k_cas_wb_conv5_gelu(
    const float *x, const float *cw, const float *cb, float *y, int T_mel, int dilation
) {
    // Grid: (T_mel, 1, 1), Block: 256 (tid = oc in 0..255).
    const int t = blockIdx.x, oc = threadIdx.x;
    const float *w = cw + (size_t)oc * (256 * 5);
    float acc = cb[oc];
    UNROLL for (int k = 0; k < 5; ++k) {
        int tk = t + (k - 2) * dilation;
        if (tk >= 0 && tk < T_mel) {
            const float *xp = x + (size_t)tk * 256;
            for (int ic = 0; ic < 256; ++ic) acc = fmaf_v(w[ic * 5 + k], xp[ic], acc);
        }
    }
    y[(size_t)t * 256 + oc] = gelu_erf(acc);
}

__global__ void k_cas_wb_pw(
    const float *x, const float *pw, const float *pb, float *y, int C_out, int residual
) {
    // Grid: (T_mel, 1, 1), Block: 256 (tid = oc < C_out).
    const int t = blockIdx.x, oc = threadIdx.x;
    if (oc >= C_out) return;
    const float *w = pw + (size_t)oc * 256;
    const float *xp = x + (size_t)t * 256;
    float acc = pb[oc];
    for (int ic = 0; ic < 256; ++ic) acc = fmaf_v(w[ic], xp[ic], acc);
    size_t o = (size_t)t * C_out + oc;
    if (residual) y[o] += acc; else y[o] = acc;
}

} // extern "C"
