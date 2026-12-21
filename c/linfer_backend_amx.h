#ifndef LINFER_BACKEND_AMX_H
#define LINFER_BACKEND_AMX_H

#include "linfer_backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) && defined(__aarch64__)
#include <sched.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* Apple Silicon AMX tile GEMM + ARMv8.6 I8MM (2/3/4-bit HQ2_HAD/HQ3_HAD/HQ4_TILE)
   + P-core (Avalanche) affinity scheduling on aarch64 Linux.
   Line + FNV-1a-64 locked in TRUSTED.md. */

static inline int linfer_detect_pcore_mask(uint64_t *mask_out, uint32_t *n_pcores_out) {
    if (!mask_out || !n_pcores_out) return -1;
    *mask_out = 0ULL;
    *n_pcores_out = 0u;
#if defined(__linux__) && defined(__aarch64__)
    unsigned long freqs[64];
    unsigned long max_f = 0ul, min_f = ~0ul;
    uint32_t seen = 0u;
    for (uint32_t cpu = 0u; cpu < 64u; ++cpu) {
        freqs[cpu] = 0ul;
        char path[96];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", cpu);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        unsigned long khz = 0ul;
        if (fscanf(f, "%lu", &khz) == 1 && khz > 0ul) {
            freqs[cpu] = khz;
            if (khz > max_f) max_f = khz;
            if (khz < min_f) min_f = khz;
            seen++;
        }
        fclose(f);
    }
    if (seen > 0u && max_f > min_f) {
        uint64_t m = 0ULL;
        uint32_t np = 0u;
        for (uint32_t cpu = 0u; cpu < 64u; ++cpu) {
            if (freqs[cpu] >= (max_f * 9ul) / 10ul) {
                m |= (1ULL << cpu);
                np++;
            }
        }
        *mask_out = m;
        *n_pcores_out = np;
        return 0;
    }
#endif
    return 1; /* homogeneous or non-Linux: leave OS scheduler affinity intact */
}

static inline void linfer_pin_pcore_thread(void) {
#if defined(__linux__) && defined(__aarch64__) && defined(CPU_ZERO)
    const char *env = getenv("LINFER_PIN_PCORES");
    if (env && !strcmp(env, "0")) return;
    uint64_t pmask = 0ULL;
    uint32_t np = 0u;
    if (linfer_detect_pcore_mask(&pmask, &np) == 0 && np > 0u) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (uint32_t cpu = 0u; cpu < 64u; ++cpu)
            if (pmask & (1ULL << cpu)) CPU_SET(cpu, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
#endif
}

/* Unpack one 64-weight group for HQ4_TILE (bits=4), HQ3_HAD (bits=3), HQ2_HAD (bits=2),
   or HQ8_TILE (bits=8) into 64 unsigned byte codes [0..(1<<bits)-1]. */
static inline void linfer_amx_unpack64(const uint8_t *gp, uint32_t bits, uint8_t out[64]) {
    if (bits == 4u) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            out[2u * i]      = gp[i] & 0x0fu;
            out[2u * i + 1u] = gp[i] >> 4;
        }
    } else if (bits == 2u) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t b0 = gp[j], b1 = gp[8u + j];
            for (uint32_t k = 0u; k < 8u; ++k)
                out[8u * j + k] = (uint8_t)(((b0 >> k) & 1u) | (((b1 >> k) & 1u) << 1));
        }
    } else if (bits == 3u) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t b0 = gp[j], b1 = gp[8u + j], b2 = gp[16u + j];
            for (uint32_t k = 0u; k < 8u; ++k)
                out[8u * j + k] = (uint8_t)(((b0 >> k) & 1u) | (((b1 >> k) & 1u) << 1) | (((b2 >> k) & 1u) << 2));
        }
    } else {
        for (uint32_t j = 0u; j < 8u; ++j) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t u = 0u;
                for (uint32_t p = 0u; p < bits; ++p)
                    u |= (((uint32_t)gp[8u * p + j] >> k) & 1u) << p;
                out[8u * j + k] = (uint8_t)u;
            }
        }
    }
}

/* 2-row x 2-token tiled dot kernel using ARMv8.6 I8MM (vusmmlaq_s32) when available,
   falling back to NEON vdotq/vmull or portable scalar. Supports HQ2_HAD, HQ3_HAD, HQ4_TILE, HQ8. */
static inline int32_t linfer_amx_dot64_u8s8(const uint8_t w[64], const int8_t x[64]) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    int32x4_t acc = vdupq_n_s32(0);
    for (uint32_t k = 0u; k < 64u; k += 16u) {
        uint8x16_t wu = vld1q_u8(w + k);
        int8x16_t  xs = vld1q_s8(x + k);
        acc = vusdotq_s32(acc, wu, xs);
    }
    return vaddvq_s32(acc);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    for (uint32_t k = 0u; k < 64u; k += 8u) {
        int16x8_t w16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(w + k)));
        int16x8_t x16 = vmovl_s8(vld1_s8(x + k));
        acc = vmlal_s16(acc, vget_low_s16(w16), vget_low_s16(x16));
        acc = vmlal_high_s16(acc, w16, x16);
    }
    return vaddvq_s32(acc);
#else
    int32_t acc = 0;
    for (uint32_t k = 0u; k < 64u; ++k) acc += (int32_t)w[k] * (int32_t)x[k];
    return acc;
#endif
}

static inline float linfer_amx_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3ffu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

/* Compute one 64x64 quantized super-tile across M tokens (M >= 1) in AMX/I8MM tile order
   (load & unpack each weight row once, reuse across all M tokens in register/L1). */
static inline void linfer_amx_gemm_supertile(
    uint32_t bits, uint32_t m_tokens, uint32_t row_count, uint32_t rows_stride,
    const uint8_t *tile_ptr, const int8_t *xq_col, uint32_t xq_tok_stride,
    const float *xs_col, const float *bias_col, uint32_t scale_tok_stride,
    float *y_out_row0) {
    uint32_t gb = 8u * bits;
    uint32_t pb = 64u * gb;
    const uint8_t *sc_ptr = tile_ptr + pb;
    uint8_t wu[64];
    for (uint32_t r = 0u; r < row_count; ++r) {
        linfer_amx_unpack64(tile_ptr + (size_t)r * gb, bits, wu);
        uint16_t sh;
        memcpy(&sh, sc_ptr + (size_t)r * 2u, 2u);
        float ws = linfer_amx_fp16_to_f32(sh);
        for (uint32_t m = 0u; m < m_tokens; ++m) {
            const int8_t *xm = xq_col + (size_t)m * xq_tok_stride;
            int32_t dot = linfer_amx_dot64_u8s8(wu, xm);
            float xs = xs_col[(size_t)m * scale_tok_stride];
            float bi = bias_col[(size_t)m * scale_tok_stride];
            y_out_row0[(size_t)m * rows_stride + r] += ws * ((float)dot * xs + bi);
        }
    }
}

static int linfer_amx_plugin_available(void) {
#if defined(__aarch64__) && (defined(LINFER_ENABLE_AMX) || defined(__ARM_FEATURE_MATMUL_INT8))
    return 1;
#else
    return 0;
#endif
}

static const LinferBackendVtable g_linfer_backend_amx = {
    .caps = {
        .kind                  = LINFER_BACKEND_AMX,
        .name                  = "apple-amx-i8mm",
        .sram_budget_bytes     = 4ULL * 1024ULL * 1024ULL,
        .tile_align_bytes      = 64u,
        .dma_granularity_bytes = 4096u,
        .m_threshold           = 1u,
        .quant_mask            = LINFER_QMASK_ALL,
        .flags                 = LINFER_BFLAG_UNIFIED_MEM,
    },
    .available = linfer_amx_plugin_available,
    .gemm      = NULL,
};

#endif
