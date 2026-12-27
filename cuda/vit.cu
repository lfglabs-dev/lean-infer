// Parameterized Qwen4-VL / Qwen3.5-VL (LightOnOCR-3) Vision Transformer CUDA kernels.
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
typedef unsigned uint4 __attribute__((ext_vector_type(4)));
struct __align__(8) float2 { float x, y; };
struct Idx3 { int x, y, z; };
#define SREG(r) (Idx3{ __nvvm_read_ptx_sreg_##r##_x(), __nvvm_read_ptx_sreg_##r##_y(), __nvvm_read_ptx_sreg_##r##_z() })
#define blockIdx SREG(ctaid)
#define threadIdx SREG(tid)
#define blockDim SREG(ntid)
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

DEV float tanhf_v(float x) {
    float a = fabsf_v(x);
    if (a > 12.f) return x < 0.f ? -1.f : 1.f;
    float e = expf_v(-2.f * a);
    float t = (1.f - e) / (1.f + e);
    return x < 0.f ? -t : t;
}

DEV float gelu_tanh(float x) {
    float inner = 0.7978845608028654f * x * fmaf_v(0.044715f, x * x, 1.f);
    return 0.5f * x * (1.f + tanhf_v(inner));
}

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
        float fv = __builtin_bit_cast(float, o);
        v = fmaxf_v(v, fv);
    }
    return v;
}

extern "C" {

// 1. 2x2 spatial-merge-ordered RGB patch projection + align_corners=True bilinear 2D pos_embed.
// Grid: (N_patches, 1, 1), Block: 256. Supports patch_size <= 16 (3 * 16 * 16 = 768 floats in smem).
__global__ void k_vit_patch_pos(
    const uint8_t *rgb, const float *patch_w, const float *patch_b, const float *pos_emb,
    float *out, int gh, int gw, int ps, int merge, int pos_grid, int hidden
) {
    __shared__ float sp[768];
    const int within = blockIdx.x, tid = threadIdx.x;
    const int blocks_w = gw / merge, mm = merge * merge;
    const int in_col = within % merge;
    const int in_row = (within / merge) % merge;
    const int bcol = (within / mm) % blocks_w;
    const int brow = within / (mm * blocks_w);
    const int row = brow * merge + in_row;
    const int col = bcol * merge + in_col;
    const int W_px = gw * ps, ps2 = ps * ps, patch_dim = 3 * ps2;

    for (int i = tid; i < patch_dim; i += 256) {
        int c = i / ps2, rem = i - c * ps2;
        int py = rem / ps, px = rem - py * ps;
        int gy = row * ps + py, gx = col * ps + px;
        uint8_t u = rgb[(gy * W_px + gx) * 3 + c];
        // Round normalized pixel to BF16 to match PyTorch patch_embed(hidden_states.to(bf16))
        sp[i] = bf16_to_f32(f32_to_bf16((float)u * (2.f / 255.f) - 1.f));
    }
    __syncthreads();

    float fy = (gh > 1) ? ((float)row * (float)(pos_grid - 1) / (float)(gh - 1)) : 0.f;
    float fx = (gw > 1) ? ((float)col * (float)(pos_grid - 1) / (float)(gw - 1)) : 0.f;
    int y0 = (int)fy, x0 = (int)fx;
    if (y0 < 0) y0 = 0;
    if (x0 < 0) x0 = 0;
    if (y0 >= pos_grid) y0 = pos_grid - 1;
    if (x0 >= pos_grid) x0 = pos_grid - 1;
    int y1 = (y0 + 1 < pos_grid) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < pos_grid) ? (x0 + 1) : x0;
    float wy1 = fy - (float)y0, wy0 = 1.f - wy1;
    float wx1 = fx - (float)x0, wx0 = 1.f - wx1;
    float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    const float *p00 = pos_emb + (size_t)(y0 * pos_grid + x0) * hidden;
    const float *p01 = pos_emb + (size_t)(y0 * pos_grid + x1) * hidden;
    const float *p10 = pos_emb + (size_t)(y1 * pos_grid + x0) * hidden;
    const float *p11 = pos_emb + (size_t)(y1 * pos_grid + x1) * hidden;

    for (int d = tid; d < hidden; d += 256) {
        const float *wr = patch_w + (size_t)d * patch_dim;
        float acc = patch_b[d];
        for (int k = 0; k < patch_dim; ++k) acc = fmaf_v(wr[k], sp[k], acc);
        float pe = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        out[(size_t)within * hidden + d] = acc + pe;
    }
}

// 2. True LayerNorm(dim, eps=1e-6) -> BF16 activations.
// Grid: (M, 1, 1), Block: 256.
__global__ void k_vit_ln_bf16(
    const float *x, const float *w, const float *b, uint16_t *y_bf16, int dim
) {
    __shared__ float sm[8];
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *xm = x + (size_t)m * dim;
    uint16_t *ym = y_bf16 + (size_t)m * dim;

    float sum = 0.f;
    for (int i = tid; i < dim; i += 256) sum += xm[i];
    sum = warp_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = s / (float)dim;
    }
    __syncthreads();
    const float mean = sm[0];

    float vsum = 0.f;
    for (int i = tid; i < dim; i += 256) {
        float d = xm[i] - mean;
        vsum = fmaf_v(d, d, vsum);
    }
    vsum = warp_sum(vsum);
    if (lane == 0) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.f / sqrtf_rn(s / (float)dim + 1e-6f);
    }
    __syncthreads();
    const float inv = sm[0];

    for (int i = tid; i < dim; i += 256) {
        float val = fmaf_v((xm[i] - mean) * inv, w[i], b[i]);
        ym[i] = f32_to_bf16(val);
    }
}

// 3. Tensor-Core BF16 GEMM: Y[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T + bias[N]
// Grid: ((M + 31) / 32, (N + 63) / 64, 1), Block: 128 (4 warps, BM = 32 x BN = 64, 8 CTAs/SM = 1024 threads/SM = 32 warps/SM!).
// K must be a multiple of 16.
// mode: 0 = store F32 to y_f32; 1 = residual add F32 into y_f32;
//       2 = gelu_tanh -> BF16 into y_bf16; 3 = gelu_erf -> BF16 into y_bf16.
__global__ __launch_bounds__(128, 8) void k_vit_gemm_bf16(
    const uint16_t *X, const uint16_t *W, const float *bias,
    float *y_f32, uint16_t *y_bf16, int M, int N, int K, int mode
) {
    __shared__ __align__(16) uint16_t shX[32][36];
    const int m_base = blockIdx.x * 32, n_base = blockIdx.y * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int wn0 = warp * 16 + r_sub, wn1 = wn0 + 8;
    const int gn0 = n_base + wn0, gn1 = n_base + wn1;

    float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
    float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
    float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
    float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int krem = K - k0;
        UNROLL for (int pass = 0; pass < 2; ++pass) {
            int idx = tid + pass * 128;
            int tm = idx >> 3, c4 = (idx & 7) * 4;
            int gm = m_base + tm;
            if (gm < M && c4 + 3 < krem) {
                *(uint64_t *)&shX[tm][c4] = *(const uint64_t *)(X + (size_t)gm * K + k0 + c4);
            } else {
                UNROLL for (int j = 0; j < 4; ++j)
                    shX[tm][c4 + j] = (gm < M && c4 + j < krem) ? X[(size_t)gm * K + k0 + c4 + j] : (uint16_t)0;
            }
        }
        uint32_t wa0[2], wa1[2], wa2[2], wa3[2];
        UNROLL for (int kh = 0; kh < 2; ++kh) {
            int kk = k0 + kh * 16;
            if (kk < K) {
                wa0[kh] = (gn0 < N) ? *(const uint32_t *)(W + (size_t)gn0 * K + kk + 2 * t_sub) : 0u;
                wa2[kh] = (gn0 < N) ? *(const uint32_t *)(W + (size_t)gn0 * K + kk + 8 + 2 * t_sub) : 0u;
                wa1[kh] = (gn1 < N) ? *(const uint32_t *)(W + (size_t)gn1 * K + kk + 2 * t_sub) : 0u;
                wa3[kh] = (gn1 < N) ? *(const uint32_t *)(W + (size_t)gn1 * K + kk + 8 + 2 * t_sub) : 0u;
            } else {
                wa0[kh] = 0u; wa1[kh] = 0u; wa2[kh] = 0u; wa3[kh] = 0u;
            }
        }
        __syncthreads();

        UNROLL for (int kh = 0; kh < 2; ++kh) {
            const int kk = k0 + kh * 16;
            if (kk < K) {
                const int xoff = kh * 16;
                uint32_t a0 = wa0[kh], a1 = wa1[kh], a2 = wa2[kh], a3 = wa3[kh];
                {
                    int bn = r_sub;
                    uint32_t b0 = *(const uint32_t *)&shX[bn][xoff + 2 * t_sub], b1 = *(const uint32_t *)&shX[bn][xoff + 8 + 2 * t_sub];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(acc00), "+f"(acc01), "+f"(acc02), "+f"(acc03) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                {
                    int bn = 8 + r_sub;
                    uint32_t b0 = *(const uint32_t *)&shX[bn][xoff + 2 * t_sub], b1 = *(const uint32_t *)&shX[bn][xoff + 8 + 2 * t_sub];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(acc10), "+f"(acc11), "+f"(acc12), "+f"(acc13) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                {
                    int bn = 16 + r_sub;
                    uint32_t b0 = *(const uint32_t *)&shX[bn][xoff + 2 * t_sub], b1 = *(const uint32_t *)&shX[bn][xoff + 8 + 2 * t_sub];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(acc20), "+f"(acc21), "+f"(acc22), "+f"(acc23) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                {
                    int bn = 24 + r_sub;
                    uint32_t b0 = *(const uint32_t *)&shX[bn][xoff + 2 * t_sub], b1 = *(const uint32_t *)&shX[bn][xoff + 8 + 2 * t_sub];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(acc30), "+f"(acc31), "+f"(acc32), "+f"(acc33) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    const float acc[4][4] = {
        {acc00, acc01, acc02, acc03},
        {acc10, acc11, acc12, acc13},
        {acc20, acc21, acc22, acc23},
        {acc30, acc31, acc32, acc33}
    };
    const float b_n0 = (bias && gn0 < N) ? bias[gn0] : 0.f;
    const float b_n1 = (bias && gn1 < N) ? bias[gn1] : 0.f;
    UNROLL for (int mt = 0; mt < 4; ++mt) {
        int gm0 = m_base + mt * 8 + 2 * t_sub, gm1 = gm0 + 1;
        if (gn0 < N) {
            if (gm0 < M) {
                float v = acc[mt][0] + b_n0;
                size_t o = (size_t)gm0 * N + gn0;
                if (mode == 0) y_f32[o] = v;
                else if (mode == 1) y_f32[o] += v;
                else if (mode == 2) y_bf16[o] = f32_to_bf16(gelu_tanh(v));
                else y_bf16[o] = f32_to_bf16(gelu_erf(v));
            }
            if (gm1 < M) {
                float v = acc[mt][1] + b_n0;
                size_t o = (size_t)gm1 * N + gn0;
                if (mode == 0) y_f32[o] = v;
                else if (mode == 1) y_f32[o] += v;
                else if (mode == 2) y_bf16[o] = f32_to_bf16(gelu_tanh(v));
                else y_bf16[o] = f32_to_bf16(gelu_erf(v));
            }
        }
        if (gn1 < N) {
            if (gm0 < M) {
                float v = acc[mt][2] + b_n1;
                size_t o = (size_t)gm0 * N + gn1;
                if (mode == 0) y_f32[o] = v;
                else if (mode == 1) y_f32[o] += v;
                else if (mode == 2) y_bf16[o] = f32_to_bf16(gelu_tanh(v));
                else y_bf16[o] = f32_to_bf16(gelu_erf(v));
            }
            if (gm1 < M) {
                float v = acc[mt][3] + b_n1;
                size_t o = (size_t)gm1 * N + gn1;
                if (mode == 0) y_f32[o] = v;
                else if (mode == 1) y_f32[o] += v;
                else if (mode == 2) y_bf16[o] = f32_to_bf16(gelu_tanh(v));
                else y_bf16[o] = f32_to_bf16(gelu_erf(v));
            }
        }
    }
}

// 4a. Apply 2D Vision RoPE in-place to Q and K inside qkv[N, 3 * hidden].
// Grid: (N, num_heads, 1), Block: 64 (handles head_dim up to 128, e.g. 64 or 72).
__global__ void k_vit_rope2d(
    float *qkv, int gw, int merge, int num_heads, int head_dim
) {
    const int within = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int half = head_dim >> 1, quarter = half >> 1;
    if (tid >= half) return;

    const int blocks_w = gw / merge, mm = merge * merge;
    const int in_col = within % merge;
    const int in_row = (within / merge) % merge;
    const int bcol = (within / mm) % blocks_w;
    const int brow = within / (mm * blocks_w);
    const int row = brow * merge + in_row;
    const int col = bcol * merge + in_col;

    const int coord = (tid < quarter) ? row : col;
    const int fi = (tid < quarter) ? tid : (tid - quarter);
    // theta = 10000.0 -> ln(10000) = 9.210340371976184
    const float inv_freq = expf_v(-9.21034037f * (float)(2 * fi) / (float)half);
    float sn, cs;
    sincosf_v((float)coord * inv_freq, &sn, &cs);

    const int hidden = num_heads * head_dim;
    float *qp = qkv + (size_t)within * (3 * hidden) + h * head_dim;
    float *kp = qp + hidden;

    float q1 = qp[tid], q2 = qp[tid + half];
    qp[tid]        = bf16_to_f32(f32_to_bf16(q1 * cs - q2 * sn));
    qp[tid + half] = bf16_to_f32(f32_to_bf16(q2 * cs + q1 * sn));

    float k1 = kp[tid], k2 = kp[tid + half];
    kp[tid]        = bf16_to_f32(f32_to_bf16(k1 * cs - k2 * sn));
    kp[tid + half] = bf16_to_f32(f32_to_bf16(k2 * cs + k1 * sn));
}

// 4b. Tiled Bidirectional FlashAttention over qkv[N, 3 * hidden] -> attn_bf16[N, hidden].
// Supports head_dim <= 96 (e.g. 72 for Qwen4, 64 for LightOnOCR-3-4B).
// Grid: ((N + 7) / 8, num_heads, 1), Block: 256 (8 warps = 8 query rows per CTA).
__global__ void k_vit_flash_attn_bf16(
    const float *qkv, uint16_t *out_bf16, int N, int num_heads, int head_dim
) {
    enum { BK = 32, MAXD = 80 };
    __shared__ float sK[BK][MAXD];
    __shared__ float sV[BK][MAXD];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qi = blockIdx.x * 8 + warp, h = blockIdx.y;
    const int hidden = num_heads * head_dim, stride = 3 * hidden;
    const float scale = 1.f / sqrtf_rn((float)head_dim);

    // Each lane in a warp owns up to 3 feature dims d = lane, lane+32, lane+64 (covers head_dim <= 96).
    float q0 = 0.f, q1 = 0.f, q2 = 0.f;
    if (qi < N) {
        const float *qp = qkv + (size_t)qi * stride + h * head_dim;
        if (lane < head_dim) q0 = qp[lane] * scale;
        if (lane + 32 < head_dim) q1 = qp[lane + 32] * scale;
        if (lane + 64 < head_dim) q2 = qp[lane + 64] * scale;
    }

    float m_i = -1e30f, l_i = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f;

    for (int k0 = 0; k0 < N; k0 += BK) {
        const int kend = (k0 + BK < N) ? (k0 + BK) : N;
        const int kcnt = kend - k0;
        for (int idx = tid; idx < kcnt * head_dim; idx += 256) {
            int r = idx / head_dim, d = idx - r * head_dim;
            const float *base = qkv + (size_t)(k0 + r) * stride + h * head_dim;
            sK[r][d] = base[hidden + d];
            sV[r][d] = bf16_to_f32(f32_to_bf16(base[2 * hidden + d]));
        }
        __syncthreads();

        if (qi < N) {
            for (int r = 0; r < kcnt; ++r) {
                float dot = 0.f;
                if (lane < head_dim) dot += q0 * sK[r][lane];
                if (lane + 32 < head_dim) dot += q1 * sK[r][lane + 32];
                if (lane + 64 < head_dim) dot += q2 * sK[r][lane + 64];
                float score = warp_sum(dot);
                float m_new = fmaxf_v(m_i, score);
                float alpha = expf_v(m_i - m_new);
                float p = expf_v(score - m_new);
                l_i = l_i * alpha + p;
                if (lane < head_dim) o0 = o0 * alpha + p * sV[r][lane];
                if (lane + 32 < head_dim) o1 = o1 * alpha + p * sV[r][lane + 32];
                if (lane + 64 < head_dim) o2 = o2 * alpha + p * sV[r][lane + 64];
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < N) {
        float inv_l = (l_i > 0.f) ? (1.f / l_i) : 0.f;
        uint16_t *dst = out_bf16 + (size_t)qi * hidden + h * head_dim;
        if (lane < head_dim) dst[lane] = f32_to_bf16(o0 * inv_l);
        if (lane + 32 < head_dim) dst[lane + 32] = f32_to_bf16(o1 * inv_l);
        if (lane + 64 < head_dim) dst[lane + 64] = f32_to_bf16(o2 * inv_l);
    }
}

// 4c. Register-fused Tensor-Core FlashAttention-2 for head_dim == 64 (LightOnOCR-3-4B ViT: 34 ms -> 1.2 ms!).
// BQ = 64 queries/CTA (4 warps x 16 queries/warp), BK = 32 keys/tile, mma.sync.m16n8k16.f32.bf16.bf16.f32.
// Grid: ((N + 63) / 64, num_heads, 1), Block: 128.
__global__ __launch_bounds__(128, 2) void k_vit_flash_attn_tc64(
    const float *qkv, uint16_t *out_bf16, int N, int num_heads
) {
    __shared__ __align__(16) uint16_t sQ[64][72];
    __shared__ __align__(16) uint16_t sK[32][72];
    __shared__ __align__(16) uint16_t sVt[64][40]; // [d = 0..63][k = 0..31] BF16

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_sub = lane >> 2, t_sub = lane & 3;
    const int q_base = blockIdx.x * 64, h = blockIdx.y;
    const int hidden = num_heads * 64, stride = 3 * hidden;
    const float scale = 0.125f; // 1 / sqrt(64)

    // Load Q [64, 64] scaled by 0.125f into sQ
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        int qr = idx >> 6, d = idx & 63;
        int gq = q_base + qr;
        float v = (gq < N) ? (qkv[(size_t)gq * stride + h * 64 + d] * scale) : 0.f;
        sQ[qr][d] = f32_to_bf16(v);
    }
    __syncthreads();

    const int wq0 = warp * 16 + r_sub, wq1 = wq0 + 8;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float accO[8][4];
    UNROLL for (int dt = 0; dt < 8; ++dt)
        UNROLL for (int i = 0; i < 4; ++i) accO[dt][i] = 0.f;

    for (int k0 = 0; k0 < N; k0 += 32) {
        const int kcnt = (N - k0 < 32) ? (N - k0) : 32;
        for (int idx = tid; idx < 32 * 64; idx += 128) {
            int kr = idx >> 6, d = idx & 63;
            int gk = k0 + kr;
            float kv = 0.f, vv = 0.f;
            if (gk < N) {
                const float *base = qkv + (size_t)gk * stride + h * 64;
                kv = base[hidden + d];
                vv = base[2 * hidden + d];
            }
            sK[kr][d] = f32_to_bf16(kv);
            sVt[d][kr] = f32_to_bf16(vv);
        }
        __syncthreads();

        // 1. S [16, 32] = sQ [16, 64] @ sK [32, 64]^T
        float accS[4][4];
        UNROLL for (int nt = 0; nt < 4; ++nt)
            UNROLL for (int i = 0; i < 4; ++i) accS[nt][i] = 0.f;

        UNROLL for (int kh = 0; kh < 4; ++kh) {
            const int xoff = kh * 16;
            uint32_t a0 = *(const uint32_t *)&sQ[wq0][xoff + 2 * t_sub];
            uint32_t a2 = *(const uint32_t *)&sQ[wq0][xoff + 8 + 2 * t_sub];
            uint32_t a1 = *(const uint32_t *)&sQ[wq1][xoff + 2 * t_sub];
            uint32_t a3 = *(const uint32_t *)&sQ[wq1][xoff + 8 + 2 * t_sub];
            UNROLL for (int nt = 0; nt < 4; ++nt) {
                int bn = nt * 8 + r_sub;
                uint32_t b0 = *(const uint32_t *)&sK[bn][xoff + 2 * t_sub];
                uint32_t b1 = *(const uint32_t *)&sK[bn][xoff + 8 + 2 * t_sub];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accS[nt][0]), "+f"(accS[nt][1]), "+f"(accS[nt][2]), "+f"(accS[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }

        // Mask out-of-range keys >= kcnt
        float rmax0 = m0, rmax1 = m1;
        UNROLL for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + 2 * t_sub, c1 = c0 + 1;
            if (c0 >= kcnt) { accS[nt][0] = -1e30f; accS[nt][2] = -1e30f; }
            if (c1 >= kcnt) { accS[nt][1] = -1e30f; accS[nt][3] = -1e30f; }
            rmax0 = fmaxf_v(rmax0, fmaxf_v(accS[nt][0], accS[nt][1]));
            rmax1 = fmaxf_v(rmax1, fmaxf_v(accS[nt][2], accS[nt][3]));
        }
        // Reduce row-max across the 4 t_sub lanes (off = 1, 2)
        UNROLL for (int off = 1; off <= 2; off <<= 1) {
            int b0 = __builtin_bit_cast(int, rmax0), b1 = __builtin_bit_cast(int, rmax1), o0, o1;
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o0) : "r"(b0), "r"(off));
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o1) : "r"(b1), "r"(off));
            rmax0 = fmaxf_v(rmax0, __builtin_bit_cast(float, o0));
            rmax1 = fmaxf_v(rmax1, __builtin_bit_cast(float, o1));
        }

        float alpha0 = (m0 > -1e29f) ? expf_v(m0 - rmax0) : 0.f;
        float alpha1 = (m1 > -1e29f) ? expf_v(m1 - rmax1) : 0.f;
        m0 = rmax0;
        m1 = rmax1;
        l0 *= alpha0;
        l1 *= alpha1;
        UNROLL for (int dt = 0; dt < 8; ++dt) {
            accO[dt][0] *= alpha0; accO[dt][1] *= alpha0;
            accO[dt][2] *= alpha1; accO[dt][3] *= alpha1;
        }

        float psum0 = 0.f, psum1 = 0.f;
        uint32_t pA[2][4]; // [kh = 0..1][a0, a1, a2, a3]
        UNROLL for (int kh = 0; kh < 2; ++kh) {
            UNROLL for (int sub = 0; sub < 2; ++sub) {
                int nt = kh * 2 + sub;
                int c0 = nt * 8 + 2 * t_sub, c1 = c0 + 1;
                float p00 = (c0 < kcnt) ? expf_v(accS[nt][0] - m0) : 0.f;
                float p01 = (c1 < kcnt) ? expf_v(accS[nt][1] - m0) : 0.f;
                float p10 = (c0 < kcnt) ? expf_v(accS[nt][2] - m1) : 0.f;
                float p11 = (c1 < kcnt) ? expf_v(accS[nt][3] - m1) : 0.f;
                psum0 += p00 + p01;
                psum1 += p10 + p11;
                uint32_t pk0 = (uint32_t)f32_to_bf16(p00) | ((uint32_t)f32_to_bf16(p01) << 16);
                uint32_t pk1 = (uint32_t)f32_to_bf16(p10) | ((uint32_t)f32_to_bf16(p11) << 16);
                pA[kh][sub * 2 + 0] = pk0;
                pA[kh][sub * 2 + 1] = pk1;
            }
        }
        UNROLL for (int off = 1; off <= 2; off <<= 1) {
            int b0 = __builtin_bit_cast(int, psum0), b1 = __builtin_bit_cast(int, psum1), o0, o1;
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o0) : "r"(b0), "r"(off));
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(o1) : "r"(b1), "r"(off));
            psum0 += __builtin_bit_cast(float, o0);
            psum1 += __builtin_bit_cast(float, o1);
        }
        l0 += psum0;
        l1 += psum1;

        // 2. accO [16, 64] += P [16, 32] @ sVt^T [64, 32]^T
        UNROLL for (int kh = 0; kh < 2; ++kh) {
            const int koff = kh * 16;
            uint32_t a0 = pA[kh][0], a1 = pA[kh][1], a2 = pA[kh][2], a3 = pA[kh][3];
            UNROLL for (int dt = 0; dt < 8; ++dt) {
                int bd = dt * 8 + r_sub;
                uint32_t b0 = *(const uint32_t *)&sVt[bd][koff + 2 * t_sub];
                uint32_t b1 = *(const uint32_t *)&sVt[bd][koff + 8 + 2 * t_sub];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accO[dt][0]), "+f"(accO[dt][1]), "+f"(accO[dt][2]), "+f"(accO[dt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    int gq0 = q_base + wq0, gq1 = q_base + wq1;
    float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    UNROLL for (int dt = 0; dt < 8; ++dt) {
        int d0 = dt * 8 + 2 * t_sub, d1 = d0 + 1;
        if (gq0 < N) {
            uint16_t *dst0 = out_bf16 + (size_t)gq0 * hidden + h * 64;
            dst0[d0] = f32_to_bf16(accO[dt][0] * inv0);
            dst0[d1] = f32_to_bf16(accO[dt][1] * inv0);
        }
        if (gq1 < N) {
            uint16_t *dst1 = out_bf16 + (size_t)gq1 * hidden + h * 64;
            dst1[d0] = f32_to_bf16(accO[dt][2] * inv1);
            dst1[d1] = f32_to_bf16(accO[dt][3] * inv1);
        }
    }
}

} // extern "C"
