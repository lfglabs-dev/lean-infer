#!/usr/bin/env python3
"""
Parallel zero-requantization Basalt v2 -> .linfer v2 + HQ_PAGE .engram converter
for Delamain21/Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4-Basalt.

- Routed experts (40 x 256): lossless 0.0-error transcode from Basalt 36B/group
  GPTQ NVFP4 into .linfer nvfp4Tile (fmt_tag=7, 2432B 64x64 super-tiles).
- Dense projections (including all 44 Heretic-v3 uncensored edits), HC, PLE,
  token_embd, lm_head, and blk.40 MTP dense: HQ8 (fmt_tag=3, 4224B super-tiles)
  or optional Hadamard-64 FourOverSix nvfp4Tile (--dense-nvfp4-had64).
- blk.40 MTP experts (256): Basalt Q2_0 -> Hadamard-64 HQ2_HAD (fmt_tag=0).
- PLE n-gram table (160,003,584 x 128): Basalt Q8_0 -> CRC32-signed LIPG HQ_PAGE.
- GDN value-head order and (+1) offset RMSNorm weights inverted bit-for-bit back
  to canonical HuggingFace / LeanInfer checkpoint order.
"""
from __future__ import annotations
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

C_WORKER_SRC = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t g_crc_tbl[256];
static float g_e4m3_tbl[256];
static float g_ue4m3_val[127];

static void init_tables(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k)
            c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        g_crc_tbl[i] = c;
    }
    for (uint32_t b = 0; b < 256; ++b) {
        float sgn = (b & 0x80u) ? -1.f : 1.f;
        uint32_t e = (b >> 3) & 15u, m = b & 7u;
        float v;
        if (e == 0u) v = ldexpf((float)m, -9);
        else if (e == 15u && m == 7u) v = 0.f;
        else v = ldexpf((float)(8u + m), (int)e - 10);
        g_e4m3_tbl[b] = sgn * v;
    }
    for (uint32_t b = 0; b < 127; ++b) {
        uint32_t e = (b >> 3) & 15u, m = b & 7u;
        g_ue4m3_val[b] = e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9);
    }
}

static inline uint8_t f32_to_ue4m3(float x) {
    if (!(x > 0.f)) return 0;
    int best = 0; float bd = 1e38f;
    for (int b = 0; b < 127; ++b) {
        float d = fabsf(g_ue4m3_val[b] - x);
        if (d < bd) { bd = d; best = b; }
    }
    return (uint8_t)best;
}

static const float E2M1_POS[8] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f };

static inline uint8_t quant_e2m1(float x) {
    uint8_t sgn = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    uint8_t best = 0; float bd = a;
    for (uint8_t c = 1; c < 8; ++c) {
        float d = fabsf(a - E2M1_POS[c]);
        if (d < bd) { bd = d; best = c; }
    }
    return sgn | best;
}

static uint32_t crc32_buf(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i)
        c = (c >> 8) ^ g_crc_tbl[(c ^ p[i]) & 0xFFu];
    return c ^ 0xFFFFFFFFu;
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t f32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int exp = (int)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int sh = 14 - exp;
        uint32_t half_bit = 1u << (sh - 1);
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t q = mant >> sh;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    } else {
        uint32_t rem = mant & 0x1FFFu;
        uint32_t q = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
            q++;
            if (q == 0x400u) { q = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
        }
        return (uint16_t)(sign | ((uint32_t)exp << 10) | q);
    }
}

static void pread_exact(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            fprintf(stderr, "pread_exact failed at off=%llu len=%zu r=%zd errno=%d\n",
                    (unsigned long long)off, n, r, errno);
            exit(1);
        }
        got += (size_t)r;
    }
}

static void pwrite_exact(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t put = 0;
    while (put < n) {
        ssize_t w = pwrite(fd, p + put, n - put, (off_t)(off + put));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            fprintf(stderr, "pwrite_exact failed at off=%llu len=%zu w=%zd errno=%d\n",
                    (unsigned long long)off, n, w, errno);
            exit(1);
        }
        put += (size_t)w;
    }
}

static inline void fwht64(float v[64]) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = i; j < i + len; ++j) {
                float a = v[j], b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
}

/* Pack 64 floats into HQ8 bit-planes (64B) + return fp16 scale */
static uint16_t pack_hq8_group64(const float v[64], uint8_t gp[64]) {
    float vmin = 0.f, vmax = 0.f;
    for (int i = 0; i < 64; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    float s_lo = -vmin / 128.f, s_hi = vmax / 127.f;
    float sc_f = (s_lo > s_hi) ? s_lo : s_hi;
    uint16_t sc_h = f32_to_fp16(sc_f);
    float sc = fp16_to_f32(sc_h);
    float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
    uint8_t u[64];
    for (int i = 0; i < 64; ++i) {
        int q = (sc > 0.f) ? (int)lrintf(v[i] * inv + 128.f) : 128;
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        u[i] = (uint8_t)q;
    }
    memset(gp, 0, 64);
    for (int p = 0; p < 8; ++p) {
        for (int j = 0; j < 8; ++j) {
            uint8_t byte = 0;
            for (int k = 0; k < 8; ++k)
                byte |= (uint8_t)(((u[8 * j + k] >> p) & 1u) << k);
            gp[8 * p + j] = byte;
        }
    }
    return sc_h;
}

/* Pack 64 floats into HQ4 nibbles (32B) + return fp16 scale */
static uint16_t pack_hq4_group64(const float v[64], uint8_t gp[32]) {
    float vmin = 0.f, vmax = 0.f;
    for (int i = 0; i < 64; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    float s_lo = -vmin / 8.f, s_hi = vmax / 7.f;
    float sc_f = (s_lo > s_hi) ? s_lo : s_hi;
    uint16_t sc_h = f32_to_fp16(sc_f);
    float sc = fp16_to_f32(sc_h);
    float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
    for (int i = 0; i < 32; ++i) {
        int q0 = (sc > 0.f) ? (int)lrintf(v[2 * i] * inv + 8.f) : 8;
        int q1 = (sc > 0.f) ? (int)lrintf(v[2 * i + 1] * inv + 8.f) : 8;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        gp[i] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
    }
    return sc_h;
}

/* Pack 64 rotated floats into HQ2_HAD bit-planes (16B) + return fp16 MSE scale */
static uint16_t pack_hq2_had_group64(const float raw_in[64], uint8_t gp[16]) {
    float v[64];
    memcpy(v, raw_in, 64 * sizeof(float));
    fwht64(v);
    float amax = 0.f;
    for (int i = 0; i < 64; ++i) {
        float a = fabsf(v[i]);
        if (a > amax) amax = a;
    }
    uint16_t best_h = 0;
    float best_err = 1e38f;
    if (amax > 0.f) {
        for (int step = 8; step <= 24; ++step) {
            float cand = (amax / 1.5f) * ((float)step / 16.f);
            uint16_t ch = f32_to_fp16(cand);
            float cs = fp16_to_f32(ch);
            if (cs <= 0.f) continue;
            float inv = 1.f / cs, err = 0.f;
            for (int i = 0; i < 64; ++i) {
                int q = (int)lrintf(v[i] * inv + 1.5f);
                if (q < 0) q = 0; else if (q > 3) q = 3;
                float d = ((float)q - 1.5f) * cs - v[i];
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_h = ch; }
        }
    }
    float sc = fp16_to_f32(best_h);
    float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
    uint8_t u[64];
    for (int i = 0; i < 64; ++i) {
        int q = (sc > 0.f) ? (int)lrintf(v[i] * inv + 1.5f) : 1;
        if (q < 0) q = 0; else if (q > 3) q = 3;
        u[i] = (uint8_t)q;
    }
    memset(gp, 0, 16);
    for (int j = 0; j < 8; ++j) {
        uint8_t b0 = 0, b1 = 0;
        for (int k = 0; k < 8; ++k) {
            b0 |= (uint8_t)((u[8 * j + k] & 1u) << k);
            b1 |= (uint8_t)(((u[8 * j + k] >> 1) & 1u) << k);
        }
        gp[j] = b0;
        gp[8 + j] = b1;
    }
    return best_h;
}

/* Source kinds in job file */
enum {
    SRC_F32        = 1,
    SRC_BF16       = 2,
    SRC_FP16       = 3,
    SRC_I8_ROW     = 4,
    SRC_I8_SPLIT2  = 5, /* concat 2 i8_row tensors vertically (sa.iqk = q_proj + k_proj) */
    SRC_FP8_BF16   = 6, /* hc_fp8: E4M3 codes + BF16 row scales */
    SRC_Q8_0       = 7, /* GGUF Q8_0 blocks of 34B */
    SRC_EXP_NVFP4  = 8, /* Basalt 256-expert NVFP4 layer (mode 0 = exp_gu, mode 1 = exp_dn) */
    SRC_MTP_Q2_0   = 9  /* Basalt 256-expert MTP Q2_0 (mode 0 = exp_gu, mode 1 = exp_dn) */
};

/* Transform kinds */
enum {
    TR_ID          = 0,
    TR_NORM_SUB1   = 1,
    TR_NEGEXP_HEAD = 2,
    TR_GDN_HEADS   = 3, /* 32 rows in GDN head order */
    TR_GDN_VROWS   = 4, /* rows [4096..8192) in GDN head order */
    TR_GDN_ZROWS   = 5, /* rows [0..4096) in GDN head order */
    TR_GDN_VCOLS   = 6  /* cols [0..4096) in GDN head order */
};

typedef struct {
    char name[64];
    uint32_t layer_idx;
    uint32_t fmt_tag;   /* 0=hq2Had, 2=hq4Tile, 3=hq8Tile, 6=f32, 7=nvfp4Tile */
    uint32_t had_block;
    uint32_t rows;
    uint32_t cols;
    uint32_t bank_id;
    uint64_t dst_file_off;
    uint64_t in_bank_off;
    uint64_t byte_len;
    uint32_t src_kind;
    uint32_t transform;
    uint64_t src_off1;
    uint64_t src_off2;  /* scale off, or second tensor codes off */
    uint64_t src_off3;  /* second tensor scale off */
    uint32_t extra1;    /* split rows1, or mode (0=gu, 1=dn) */
    uint32_t crc32;
} TensorJob;

static int g_in_fd = -1;
static int g_out_fd = -1;
static TensorJob *g_jobs = NULL;
static uint32_t g_njobs = 0;
static uint32_t g_next_job = 0;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

static inline int gdn_basalt_head(int hf_h) {
    return (hf_h >> 1) + 16 * (hf_h & 1);
}

static void decode_matrix_f32(const TensorJob *j, float *mat) {
    uint32_t R = j->rows, C = j->cols;
    size_t N = (size_t)R * C;
    if (j->src_kind == SRC_F32) {
        pread_exact(g_in_fd, mat, N * 4, j->src_off1);
    } else if (j->src_kind == SRC_BF16) {
        uint16_t *tmp = (uint16_t *)malloc(N * 2);
        pread_exact(g_in_fd, tmp, N * 2, j->src_off1);
        for (size_t i = 0; i < N; ++i) mat[i] = bf16_to_f32(tmp[i]);
        free(tmp);
    } else if (j->src_kind == SRC_FP16) {
        uint16_t *tmp = (uint16_t *)malloc(N * 2);
        pread_exact(g_in_fd, tmp, N * 2, j->src_off1);
        for (size_t i = 0; i < N; ++i) mat[i] = fp16_to_f32(tmp[i]);
        free(tmp);
    } else if (j->src_kind == SRC_I8_ROW) {
        int8_t *codes = (int8_t *)malloc(N);
        float *sc = (float *)malloc((size_t)R * 4);
        pread_exact(g_in_fd, codes, N, j->src_off1);
        pread_exact(g_in_fd, sc, (size_t)R * 4, j->src_off2);
        for (uint32_t r = 0; r < R; ++r) {
            float s = sc[r];
            const int8_t *cr = codes + (size_t)r * C;
            float *mr = mat + (size_t)r * C;
            for (uint32_t c = 0; c < C; ++c) mr[c] = (float)cr[c] * s;
        }
        free(codes); free(sc);
    } else if (j->src_kind == SRC_I8_SPLIT2) {
        uint32_t R1 = j->extra1, R2 = R - R1;
        size_t N1 = (size_t)R1 * C, N2 = (size_t)R2 * C;
        int8_t *c1 = (int8_t *)malloc(N1), *c2 = (int8_t *)malloc(N2);
        float *s1 = (float *)malloc((size_t)R1 * 4), *s2 = (float *)malloc((size_t)R2 * 4);
        /* src_off1 = codes1, src_off2 = scales1 | (codes2 packed? No: pass scales1 = src_off1 + aligned, wait: use explicit src_off3!) */
        /* In SRC_I8_SPLIT2: src_off1=codes1, src_off2=scales1, src_off3=codes2, scales2 = codes2 + ((N2 + 255) & ~255ULL)? Wait: check exact offset! */
        uint64_t sc2_off = j->src_off3 + ((N2 + 255ULL) & ~255ULL);
        pread_exact(g_in_fd, c1, N1, j->src_off1);
        pread_exact(g_in_fd, s1, (size_t)R1 * 4, j->src_off2);
        pread_exact(g_in_fd, c2, N2, j->src_off3);
        pread_exact(g_in_fd, s2, (size_t)R2 * 4, sc2_off);
        for (uint32_t r = 0; r < R1; ++r)
            for (uint32_t c = 0; c < C; ++c) mat[(size_t)r * C + c] = (float)c1[(size_t)r * C + c] * s1[r];
        for (uint32_t r = 0; r < R2; ++r)
            for (uint32_t c = 0; c < C; ++c) mat[(size_t)(R1 + r) * C + c] = (float)c2[(size_t)r * C + c] * s2[r];
        free(c1); free(c2); free(s1); free(s2);
    } else if (j->src_kind == SRC_FP8_BF16) {
        uint8_t *codes = (uint8_t *)malloc(N);
        uint16_t *sc = (uint16_t *)malloc((size_t)R * 2);
        pread_exact(g_in_fd, codes, N, j->src_off1);
        pread_exact(g_in_fd, sc, (size_t)R * 2, j->src_off2);
        for (uint32_t r = 0; r < R; ++r) {
            float s = bf16_to_f32(sc[r]);
            const uint8_t *cr = codes + (size_t)r * C;
            float *mr = mat + (size_t)r * C;
            for (uint32_t c = 0; c < C; ++c) mr[c] = g_e4m3_tbl[cr[c]] * s;
        }
        free(codes); free(sc);
    } else if (j->src_kind == SRC_Q8_0) {
        size_t nblk = N / 32;
        uint8_t *raw = (uint8_t *)malloc(nblk * 34);
        pread_exact(g_in_fd, raw, nblk * 34, j->src_off1);
        for (size_t b = 0; b < nblk; ++b) {
            uint16_t dh;
            memcpy(&dh, raw + b * 34, 2);
            float d = fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(raw + b * 34 + 2);
            float *dst = mat + b * 32;
            for (int k = 0; k < 32; ++k) dst[k] = (float)qs[k] * d;
        }
        free(raw);
    }

    /* Apply inverse Basalt transform */
    if (j->transform == TR_NORM_SUB1) {
        for (size_t i = 0; i < N; ++i) mat[i] -= 1.0f;
    } else if (j->transform == TR_NEGEXP_HEAD) {
        float tmp[32];
        memcpy(tmp, mat, 32 * sizeof(float));
        for (int h = 0; h < 32; ++h) {
            float a = -tmp[gdn_basalt_head(h)];
            mat[h] = logf(a > 1e-30f ? a : 1e-30f);
        }
    } else if (j->transform == TR_GDN_HEADS) {
        size_t step = N / 32u;
        float *tmp = (float *)malloc(N * sizeof(float));
        memcpy(tmp, mat, N * sizeof(float));
        for (int h = 0; h < 32; ++h)
            memcpy(mat + (size_t)h * step, tmp + (size_t)gdn_basalt_head(h) * step, step * sizeof(float));
        free(tmp);
    } else if (j->transform == TR_GDN_VROWS) {
        size_t vbytes = (size_t)4096 * C * sizeof(float);
        float *tmp = (float *)malloc(vbytes);
        memcpy(tmp, mat + (size_t)4096 * C, vbytes);
        for (int h = 0; h < 32; ++h)
            memcpy(mat + (size_t)(4096 + h * 128) * C,
                   tmp + (size_t)(gdn_basalt_head(h) * 128) * C,
                   (size_t)128 * C * sizeof(float));
        free(tmp);
    } else if (j->transform == TR_GDN_ZROWS) {
        float *tmp = (float *)malloc(N * sizeof(float));
        memcpy(tmp, mat, N * sizeof(float));
        for (int h = 0; h < 32; ++h)
            memcpy(mat + (size_t)(h * 128) * C,
                   tmp + (size_t)(gdn_basalt_head(h) * 128) * C,
                   (size_t)128 * C * sizeof(float));
        free(tmp);
    } else if (j->transform == TR_GDN_VCOLS) {
        float *tmp = (float *)malloc(C * sizeof(float));
        for (uint32_t r = 0; r < R; ++r) {
            float *row = mat + (size_t)r * C;
            memcpy(tmp, row, C * sizeof(float));
            for (int h = 0; h < 32; ++h)
                memcpy(row + h * 128, tmp + gdn_basalt_head(h) * 128, 128 * sizeof(float));
        }
        free(tmp);
    }
}

static void run_expert_nvfp4_job(TensorJob *j) {
    /* Zero-requantization transcode of 256 experts of layer j->layer_idx:
       extra1 == 0 -> exp_gu [256*1024, 2048] (gate [512,2048] then up [512,2048] per expert)
       extra1 == 1 -> exp_dn [256*2048, 512] */
    const int is_dn = (j->extra1 == 1);
    const uint32_t exp_rows = is_dn ? 2048u : 1024u;
    const uint32_t cols = is_dn ? 512u : 2048u;
    const uint32_t col_tiles = cols / 64u;
    const uint32_t row_tiles_per_exp = exp_rows / 64u;
    const size_t exp_out_bytes = (size_t)row_tiles_per_exp * col_tiles * 2432u;
    uint8_t *out_exp = (uint8_t *)calloc(1, exp_out_bytes);
    uint8_t *in_blob = (uint8_t *)malloc(1769488u);
    uint32_t c_crc = 0xFFFFFFFFu;

    for (uint32_t e = 0; e < 256u; ++e) {
        pread_exact(g_in_fd, in_blob, 1769488u, j->src_off1 + (uint64_t)e * 1769488ULL);
        float s_tails[4];
        memcpy(s_tails, in_blob + 1769472u, 16u);
        memset(out_exp, 0, exp_out_bytes);

        for (uint32_t r = 0; r < exp_rows; ++r) {
            const uint8_t *src_row;
            float s2;
            if (is_dn) {
                src_row = in_blob + 2u * 589824u + (size_t)r * col_tiles * 36u;
                s2 = s_tails[2];
            } else if (r < 512u) {
                src_row = in_blob + (size_t)r * col_tiles * 36u;
                s2 = s_tails[0];
            } else {
                src_row = in_blob + 589824u + (size_t)(r - 512u) * col_tiles * 36u;
                s2 = s_tails[1];
            }
            uint32_t rt = r >> 6, lr = r & 63u;
            for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                const uint8_t *grp = src_row + (size_t)cg * 36u;
                uint8_t *st = out_exp + ((size_t)rt * col_tiles + cg) * 2432u;
                /* 4 UE4M3 micro-scales */
                memcpy(st + 2048u + lr * 4u, grp, 4u);
                /* Un-split GGML Q4_0 block-16 nibbles (lo=0..7, hi=8..15) -> linear E2M1 pairs */
                const uint8_t *nb_in = grp + 4u;
                uint8_t *nb_out = st + lr * 32u;
                for (uint32_t b = 0; b < 4u; ++b) {
                    const uint8_t *sb = nb_in + b * 8u;
                    uint8_t *db = nb_out + b * 8u;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        uint8_t b0 = sb[2u * k], b1 = sb[2u * k + 1u];
                        db[k]      = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                        db[4u + k] = (uint8_t)((b0 >> 4)    | ((b1 >> 4)    << 4));
                    }
                }
                if ((lr & 3u) == 0u) {
                    memcpy(st + 2304u + (lr >> 2) * 4u, &s2, 4u);
                }
            }
        }
        pwrite_exact(g_out_fd, out_exp, exp_out_bytes, j->dst_file_off + (uint64_t)e * exp_out_bytes);
        for (size_t i = 0; i < exp_out_bytes; ++i)
            c_crc = (c_crc >> 8) ^ g_crc_tbl[(c_crc ^ out_exp[i]) & 0xFFu];
    }
    j->crc32 = c_crc ^ 0xFFFFFFFFu;
    free(out_exp);
    free(in_blob);
}

static void run_mtp_q2_job(TensorJob *j) {
    /* Basalt mtp/experts blob = 884,736 B per expert:
       [0 : 524288)        = inter_gu codes (1024 rows x 32 groups x 16B; row 2r=gate r, 2r+1=up r)
       [524288 : 786432)   = dn codes       (2048 rows x 8 groups x 16B)
       [786432 : 851968)   = inter_gu fp16 scales (1024 x 32 x 2B)
       [851968 : 884736)   = dn fp16 scales       (2048 x 8 x 2B) */
    const int is_dn = (j->extra1 == 1);
    const uint32_t exp_rows = is_dn ? 2048u : 1024u;
    const uint32_t cols = is_dn ? 512u : 2048u;
    const uint32_t col_tiles = cols / 64u;
    const uint32_t row_tiles_per_exp = exp_rows / 64u;
    const size_t exp_out_bytes = (size_t)row_tiles_per_exp * col_tiles * 1152u;
    uint8_t *out_exp = (uint8_t *)calloc(1, exp_out_bytes);
    uint8_t *in_blob = (uint8_t *)malloc(884736u);
    uint32_t c_crc = 0xFFFFFFFFu;

    for (uint32_t e = 0; e < 256u; ++e) {
        pread_exact(g_in_fd, in_blob, 884736u, j->src_off1 + (uint64_t)e * 884736ULL);
        memset(out_exp, 0, exp_out_bytes);
        for (uint32_t r = 0; r < exp_rows; ++r) {
            uint32_t src_r = is_dn ? r : ((r < 512u) ? (2u * r) : (2u * (r - 512u) + 1u));
            const uint8_t *c_base = is_dn ? (in_blob + 524288u + (size_t)src_r * col_tiles * 16u)
                                          : (in_blob + (size_t)src_r * col_tiles * 16u);
            const uint8_t *s_base = is_dn ? (in_blob + 851968u + (size_t)src_r * col_tiles * 2u)
                                          : (in_blob + 786432u + (size_t)src_r * col_tiles * 2u);
            uint32_t rt = r >> 6, lr = r & 63u;
            for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                uint16_t dh;
                memcpy(&dh, s_base + cg * 2u, 2u);
                float d = fp16_to_f32(dh);
                const uint8_t *qc = c_base + cg * 16u;
                float vals[64];
                for (int b = 0; b < 16; ++b) {
                    uint8_t byte = qc[b];
                    vals[4 * b + 0] = ((float)(byte & 3u) - 1.f) * d;
                    vals[4 * b + 1] = ((float)((byte >> 2) & 3u) - 1.f) * d;
                    vals[4 * b + 2] = ((float)((byte >> 4) & 3u) - 1.f) * d;
                    vals[4 * b + 3] = ((float)((byte >> 6) & 3u) - 1.f) * d;
                }
                uint8_t *st = out_exp + ((size_t)rt * col_tiles + cg) * 1152u;
                uint16_t sh = pack_hq2_had_group64(vals, st + lr * 16u);
                memcpy(st + 1024u + lr * 2u, &sh, 2u);
            }
        }
        pwrite_exact(g_out_fd, out_exp, exp_out_bytes, j->dst_file_off + (uint64_t)e * exp_out_bytes);
        for (size_t i = 0; i < exp_out_bytes; ++i)
            c_crc = (c_crc >> 8) ^ g_crc_tbl[(c_crc ^ out_exp[i]) & 0xFFu];
    }
    j->crc32 = c_crc ^ 0xFFFFFFFFu;
    free(out_exp);
    free(in_blob);
}

static void run_generic_job(TensorJob *j) {
    if (j->src_kind == SRC_EXP_NVFP4) { run_expert_nvfp4_job(j); return; }
    if (j->src_kind == SRC_MTP_Q2_0)  { run_mtp_q2_job(j); return; }

    uint32_t R = j->rows, C = j->cols;
    size_t N = (size_t)R * C;
    float *mat = (float *)malloc(N * sizeof(float));
    decode_matrix_f32(j, mat);

    uint8_t *out = (uint8_t *)calloc(1, (size_t)j->byte_len);
    if (j->fmt_tag == 6u) { /* F32 */
        memcpy(out, mat, N * sizeof(float));
    } else if (j->fmt_tag == 3u || j->fmt_tag == 2u) { /* HQ8 or HQ4 */
        uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
        uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
        size_t st_bytes = (j->fmt_tag == 3u) ? 4224u : 2176u;
        size_t gp_bytes = (j->fmt_tag == 3u) ? 64u : 32u;
        size_t sc_off   = (j->fmt_tag == 3u) ? 4096u : 2048u;
        for (uint32_t rt = 0; rt < r_tiles; ++rt) {
            for (uint32_t cg = 0; cg < c_tiles; ++cg) {
                uint8_t *st = out + ((size_t)rt * c_tiles + cg) * st_bytes;
                for (uint32_t lr = 0; lr < 64u; ++lr) {
                    uint32_t r = rt * 64u + lr;
                    float grp[64] = {0};
                    if (r < R) {
                        uint32_t c0 = cg * 64u;
                        uint32_t ncopy = (c0 < C) ? ((C - c0 < 64u) ? (C - c0) : 64u) : 0u;
                        if (ncopy) memcpy(grp, mat + (size_t)r * C + c0, ncopy * sizeof(float));
                        if (j->had_block == 64u) fwht64(grp);
                    }
                    uint16_t sh = (j->fmt_tag == 3u)
                        ? pack_hq8_group64(grp, st + lr * gp_bytes)
                        : pack_hq4_group64(grp, st + lr * gp_bytes);
                    memcpy(st + sc_off + lr * 2u, &sh, 2u);
                }
            }
        }
    } else if (j->fmt_tag == 7u) { /* FourOverSix calibrated nvfp4Tile (2432B, optional Hadamard-64) */
        uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
        uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
        for (uint32_t rt = 0; rt < r_tiles; ++rt) {
            for (uint32_t cg = 0; cg < c_tiles; ++cg) {
                uint8_t *st = out + ((size_t)rt * c_tiles + cg) * 2432u;
                for (uint32_t qr = 0; qr < 16u; ++qr) {
                    float qgrp[4][64];
                    memset(qgrp, 0, sizeof qgrp);
                    float qmax = 0.f;
                    for (uint32_t dr = 0; dr < 4u; ++dr) {
                        uint32_t r = rt * 64u + 4u * qr + dr;
                        if (r < R) {
                            uint32_t c0 = cg * 64u;
                            uint32_t ncopy = (c0 < C) ? ((C - c0 < 64u) ? (C - c0) : 64u) : 0u;
                            if (ncopy) memcpy(qgrp[dr], mat + (size_t)r * C + c0, ncopy * sizeof(float));
                            if (j->had_block == 64u) fwht64(qgrp[dr]);
                            for (int i = 0; i < 64; ++i) {
                                float a = fabsf(qgrp[dr][i]);
                                if (a > qmax) qmax = a;
                            }
                        }
                    }
                    float s2 = qmax > 0.f ? (qmax / (6.f * 448.f)) : 1.f;
                    memcpy(st + 2304u + 4u * qr, &s2, 4u);
                    float inv_s2 = qmax > 0.f ? (1.f / s2) : 0.f;
                    for (uint32_t dr = 0; dr < 4u; ++dr) {
                        uint32_t lr = 4u * qr + dr;
                        for (uint32_t blk = 0; blk < 4u; ++blk) {
                            const float *bv = qgrp[dr] + 16u * blk;
                            float bmax = 0.f;
                            for (int i = 0; i < 16; ++i) {
                                float a = fabsf(bv[i]);
                                if (a > bmax) bmax = a;
                            }
                            uint8_t best_sf = 0;
                            float best_err = 1e38f;
                            for (int m_idx = 0; m_idx < 2; ++m_idx) {
                                float denom = m_idx == 0 ? 6.f : 4.f;
                                uint8_t center = f32_to_ue4m3((bmax * inv_s2) / denom);
                                int lo = (int)center - 2 < 0 ? 0 : (int)center - 2;
                                int hi = (int)center + 2 > 126 ? 126 : (int)center + 2;
                                for (int cand = lo; cand <= hi; ++cand) {
                                    float eff = s2 * g_ue4m3_val[cand];
                                    float inv_eff = eff > 0.f ? (1.f / eff) : 0.f;
                                    float err = 0.f;
                                    for (int i = 0; i < 16; ++i) {
                                        uint8_t c = quant_e2m1(bv[i] * inv_eff);
                                        float dq = ((c & 8u) ? -E2M1_POS[c & 7u] : E2M1_POS[c & 7u]) * eff;
                                        float d = dq - bv[i];
                                        err += d * d;
                                    }
                                    if (err < best_err) { best_err = err; best_sf = (uint8_t)cand; }
                                }
                            }
                            st[2048u + lr * 4u + blk] = best_sf;
                            float eff = s2 * g_ue4m3_val[best_sf];
                            float inv_eff = eff > 0.f ? (1.f / eff) : 0.f;
                            uint8_t *np = st + lr * 32u + blk * 8u;
                            for (int k = 0; k < 8; ++k) {
                                uint8_t c0n = quant_e2m1(bv[2 * k] * inv_eff);
                                uint8_t c1n = quant_e2m1(bv[2 * k + 1] * inv_eff);
                                np[k] = (uint8_t)((c0n & 15u) | ((c1n & 15u) << 4));
                            }
                        }
                    }
                }
            }
        }
    } else {
        fprintf(stderr, "Unsupported fmt_tag=%u for %s\n", j->fmt_tag, j->name);
        exit(1);
    }

    j->crc32 = crc32_buf(out, (size_t)j->byte_len);
    pwrite_exact(g_out_fd, out, (size_t)j->byte_len, j->dst_file_off);
    free(out);
    free(mat);
}

static void *tensor_worker(void *arg) {
    (void)arg;
    for (;;) {
        uint32_t idx;
        pthread_mutex_lock(&g_mu);
        idx = g_next_job++;
        pthread_mutex_unlock(&g_mu);
        if (idx >= g_njobs) break;
        run_generic_job(&g_jobs[idx]);
        if ((idx + 1u) % 50u == 0u || g_jobs[idx].src_kind == SRC_EXP_NVFP4) {
            fprintf(stderr, "  [linfer] completed %u/%u (%s)\n", idx + 1u, g_njobs, g_jobs[idx].name);
        }
    }
    return NULL;
}

/* Engram PLE parallel converter: 160,003,584 rows x 136B Q8_0 -> 2,666,727 x 4096B LIPG HQ_PAGE */
static int g_eng_fd = -1;
static uint64_t g_ple_src_off = 0;
static uint32_t g_total_ple_rows = 160003584u;
static uint32_t g_total_pages = 2666727u;
static uint32_t g_next_page_chunk = 0;
enum { PAGE_CHUNK = 4096 };

static void *engram_worker(void *arg) {
    (void)arg;
    uint8_t *in_buf = (uint8_t *)malloc((size_t)PAGE_CHUNK * 60u * 136u);
    uint8_t *out_buf = (uint8_t *)malloc((size_t)PAGE_CHUNK * 4096u);
    for (;;) {
        uint32_t p0;
        pthread_mutex_lock(&g_mu);
        p0 = g_next_page_chunk;
        g_next_page_chunk += PAGE_CHUNK;
        pthread_mutex_unlock(&g_mu);
        if (p0 >= g_total_pages) break;
        uint32_t np = (g_total_pages - p0 < PAGE_CHUNK) ? (g_total_pages - p0) : PAGE_CHUNK;
        uint64_t r0 = (uint64_t)p0 * 60ULL;
        uint64_t r_end = r0 + (uint64_t)np * 60ULL;
        if (r_end > g_total_ple_rows) r_end = g_total_ple_rows;
        size_t nr = (size_t)(r_end - r0);
        pread_exact(g_in_fd, in_buf, nr * 136u, g_ple_src_off + r0 * 136ULL);
        memset(out_buf, 0, (size_t)np * 4096u);

        for (uint32_t p = 0; p < np; ++p) {
            uint32_t page_idx = p0 + p;
            uint8_t *pg = out_buf + (size_t)p * 4096u;
            uint32_t valid_rows = 60u;
            if ((uint64_t)page_idx * 60ULL + 60ULL > g_total_ple_rows)
                valid_rows = (uint32_t)(g_total_ple_rows - (uint64_t)page_idx * 60ULL);
            for (uint32_t s = 0; s < valid_rows; ++s) {
                const uint8_t *qrow = in_buf + ((size_t)p * 60u + s) * 136u;
                float row128[128];
                for (int b = 0; b < 4; ++b) {
                    uint16_t dh;
                    memcpy(&dh, qrow + b * 34, 2);
                    float d = fp16_to_f32(dh);
                    const int8_t *qs = (const int8_t *)(qrow + b * 34 + 2);
                    for (int k = 0; k < 32; ++k) row128[b * 32 + k] = (float)qs[k] * d;
                }
                uint16_t sc0 = pack_hq4_group64(row128,      pg + s * 64u);
                uint16_t sc1 = pack_hq4_group64(row128 + 64, pg + s * 64u + 32u);
                memcpy(pg + 3840u + (s * 2u) * 2u,      &sc0, 2u);
                memcpy(pg + 3840u + (s * 2u + 1u) * 2u, &sc1, 2u);
            }
            uint32_t magic = 0x4750494Cu; /* "LIPG" */
            uint16_t rcnt16 = (uint16_t)valid_rows, dim16 = 128u;
            memcpy(pg + 4080u, &magic, 4u);
            memcpy(pg + 4084u, &page_idx, 4u);
            memcpy(pg + 4088u, &rcnt16, 2u);
            memcpy(pg + 4090u, &dim16, 2u);
            uint32_t crc = crc32_buf(pg, 4092u);
            memcpy(pg + 4092u, &crc, 4u);
        }
        pwrite_exact(g_eng_fd, out_buf, (size_t)np * 4096u, (uint64_t)p0 * 4096ULL);
        if ((p0 / PAGE_CHUNK) % 64u == 0u) {
            fprintf(stderr, "  [engram] page %u / %u (%.1f%%)\n",
                    p0 + np, g_total_pages, 100.0 * (double)(p0 + np) / (double)g_total_pages);
        }
    }
    free(in_buf);
    free(out_buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr, "usage: worker <basalt> <jobs.bin> <out.linfer> <out.engram> <ple_off> <data_off> <b0_bytes> <b1_bytes>\n");
        return 1;
    }
    init_tables();
    const char *basalt_p = argv[1], *jobs_p = argv[2], *linfer_p = argv[3], *engram_p = argv[4];
    g_ple_src_off = strtoull(argv[5], NULL, 10);
    uint64_t data_off = strtoull(argv[6], NULL, 10);
    uint64_t b0_bytes = strtoull(argv[7], NULL, 10);
    uint64_t b1_bytes = strtoull(argv[8], NULL, 10);

    g_in_fd = open(basalt_p, O_RDONLY);
    if (g_in_fd < 0) { perror("open basalt"); return 1; }

    int jfd = open(jobs_p, O_RDONLY);
    if (jfd < 0) { perror("open jobs"); return 1; }
    struct stat st;
    fstat(jfd, &st);
    g_njobs = (uint32_t)(st.st_size / sizeof(TensorJob));
    g_jobs = (TensorJob *)malloc((size_t)g_njobs * sizeof(TensorJob));
    pread_exact(jfd, g_jobs, (size_t)g_njobs * sizeof(TensorJob), 0);
    close(jfd);

    int nthreads = 16;
    pthread_t th[16];

    if (strcmp(linfer_p, "-") != 0) {
        g_out_fd = open(linfer_p, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (g_out_fd < 0) { perror("open out.linfer"); return 1; }
        uint64_t total_linfer = data_off + b0_bytes + b1_bytes;
        if (ftruncate(g_out_fd, (off_t)total_linfer) != 0) { perror("ftruncate linfer"); return 1; }

        fprintf(stderr, "[worker] converting %u tensors into %s (%.2f GiB) across %d threads...\n",
                g_njobs, linfer_p, (double)total_linfer / (1024.0*1024.0*1024.0), nthreads);
        g_next_job = 0;
        for (int i = 0; i < nthreads; ++i) pthread_create(&th[i], NULL, tensor_worker, NULL);
        for (int i = 0; i < nthreads; ++i) pthread_join(th[i], NULL);

        /* Assemble and CRC-sign .linfer v2 header + directory */
        uint8_t *dir = (uint8_t *)calloc(1, (size_t)data_off);
        uint32_t magic_lo = 0x4E41454Cu, magic_hi = 0x52464E49u, ver = 2u, flags = 0u, nbanks = 2u;
        memcpy(dir + 0,  &magic_lo, 4);
        memcpy(dir + 4,  &magic_hi, 4);
        memcpy(dir + 8,  &ver,      4);
        memcpy(dir + 12, &flags,    4);
        memcpy(dir + 16, &nbanks,   4);
        memcpy(dir + 20, &g_njobs,  4);
        memcpy(dir + 24, &data_off, 8);

        /* Bank 0 (pinnedRpcmem=0) & Bank 1 (pagedOdirectRing=1) */
        uint32_t b0_id = 0, b0_res = 0, f_lyr = 0, l_lyr = 40;
        uint64_t b0_off = data_off;
        memcpy(dir + 64 + 0,  &b0_id,    4);
        memcpy(dir + 64 + 4,  &b0_res,   4);
        memcpy(dir + 64 + 8,  &f_lyr,    4);
        memcpy(dir + 64 + 12, &l_lyr,    4);
        memcpy(dir + 64 + 16, &b0_off,   8);
        memcpy(dir + 64 + 24, &b0_bytes, 8);

        uint32_t b1_id = 1, b1_res = 1;
        uint64_t b1_off = data_off + b0_bytes;
        memcpy(dir + 96 + 0,  &b1_id,    4);
        memcpy(dir + 96 + 4,  &b1_res,   4);
        memcpy(dir + 96 + 8,  &f_lyr,    4);
        memcpy(dir + 96 + 12, &l_lyr,    4);
        memcpy(dir + 96 + 16, &b1_off,   8);
        memcpy(dir + 96 + 24, &b1_bytes, 8);

        for (uint32_t i = 0; i < g_njobs; ++i) {
            uint8_t *te = dir + 128 + (size_t)i * 128u;
            const TensorJob *j = &g_jobs[i];
            uint16_t ftag16 = (uint16_t)j->fmt_tag, z16 = 0;
            memcpy(te + 0,   j->name,         64);
            memcpy(te + 64,  &j->layer_idx,   4);
            memcpy(te + 68,  &ftag16,         2);
            memcpy(te + 70,  &z16,            2);
            memcpy(te + 72,  &j->had_block,   4);
            memcpy(te + 76,  &j->rows,        4);
            memcpy(te + 80,  &j->cols,        4);
            memcpy(te + 84,  &j->bank_id,     4);
            memcpy(te + 88,  &j->in_bank_off, 8);
            memcpy(te + 96,  &j->byte_len,    8);
            memcpy(te + 104, &j->crc32,       4);
        }
        size_t dir_end = 64u + 2u * 32u + (size_t)g_njobs * 128u;
        uint32_t hdr_crc = crc32_buf(dir, 56u);
        uint32_t dir_crc = crc32_buf(dir + 64u, dir_end - 64u);
        memcpy(dir + 56, &hdr_crc, 4);
        memcpy(dir + 60, &dir_crc, 4);
        pwrite_exact(g_out_fd, dir, (size_t)data_off, 0);
        fsync(g_out_fd);
        close(g_out_fd);
        free(dir);
        fprintf(stderr, "[worker] .linfer write COMPLETE (%s)\n", linfer_p);
    }

    if (strcmp(engram_p, "-") != 0) {
        g_eng_fd = open(engram_p, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (g_eng_fd < 0) { perror("open out.engram"); return 1; }
        uint64_t total_eng = (uint64_t)g_total_pages * 4096ULL;
        if (ftruncate(g_eng_fd, (off_t)total_eng) != 0) { perror("ftruncate engram"); return 1; }
        fprintf(stderr, "[worker] converting 160,003,584 PLE rows -> %u HQ_PAGE pages (%s, %.2f GiB)...\n",
                g_total_pages, engram_p, (double)total_eng / (1024.0*1024.0*1024.0));
        g_next_page_chunk = 0;
        for (int i = 0; i < nthreads; ++i) pthread_create(&th[i], NULL, engram_worker, NULL);
        for (int i = 0; i < nthreads; ++i) pthread_join(th[i], NULL);
        fsync(g_eng_fd);
        close(g_eng_fd);
        fprintf(stderr, "[worker] .engram write COMPLETE (%s)\n", engram_p);
    }

    close(g_in_fd);
    free(g_jobs);
    return 0;
}
"""

FMT_HQ2_HAD   = 0
FMT_HQ4_TILE  = 2
FMT_HQ8_TILE  = 3
FMT_F32       = 6
FMT_NVFP4     = 7

SRC_F32       = 1
SRC_BF16      = 2
SRC_FP16      = 3
SRC_I8_ROW    = 4
SRC_I8_SPLIT2 = 5
SRC_FP8_BF16  = 6
SRC_Q8_0      = 7
SRC_EXP_NVFP4 = 8
SRC_MTP_Q2_0  = 9

TR_ID          = 0
TR_NORM_SUB1   = 1
TR_NEGEXP_HEAD = 2
TR_GDN_HEADS   = 3
TR_GDN_VROWS   = 4
TR_GDN_ZROWS   = 5
TR_GDN_VCOLS   = 6


def pad64(x: int) -> int:
    return ((x + 63) // 64) * 64


def tiled_bytes(fmt: int, rows: int, cols: int) -> int:
    if fmt == FMT_F32:
        raw = rows * cols * 4
        return ((raw + 127) // 128) * 128
    st = {FMT_HQ2_HAD: 1152, FMT_HQ4_TILE: 2176, FMT_HQ8_TILE: 4224, FMT_NVFP4: 2432}[fmt]
    return (pad64(rows) // 64) * (pad64(cols) // 64) * st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--out-linfer", required=True)
    ap.add_argument("--out-engram", default="-")
    ap.add_argument("--emb-fmt", choices=("hq4", "hq8"), default="hq4")
    ap.add_argument("--dense-nvfp4-had64", action="store_true",
                    help="Pack non-abliterated dense projections in Hadamard-64 FourOverSix nvfp4Tile while protecting all 44 Heretic-v3 abliterated projections (b.18..39 out/o/sh_d), k/v, hc, ple, and lm_head in HQ8")
    args = ap.parse_args()

    t0 = time.time()
    with open(args.basalt, "rb") as f:
        hdr = f.read(64)
        magic, ver, nsec, _ = struct.unpack("<8sIIQ", hdr[:24])
        assert magic == b"BASALTMF" and ver == 2, f"unexpected basalt header {magic} v{ver}"
        secs = {}
        for _ in range(nsec):
            ent = f.read(128)
            nm = ent[:64].split(b"\x00", 1)[0].decode()
            off, ln = struct.unpack("<QQ", ent[64:80])
            secs[nm] = (off, ln)

        f.seek(secs["meta"][0])
        meta = json.loads(f.read(secs["meta"][1]))

        f.seek(secs["dense.index"][0])
        dense_idx = {}
        for line in f.read(secs["dense.index"][1]).decode().splitlines():
            if not line or line.startswith("#"):
                continue
            p = line.split()
            # p[0]=name, p[2]=type(2=F32, 4=BF16, 5=FP16), p[5]=pool_off, p[6]=byte_len
            dense_idx[p[0]] = (int(p[2]), secs["dense"][0] + int(p[5]), int(p[6]))

        f.seek(secs["mtp/dense.index"][0])
        mtp_idx = {}
        for line in f.read(secs["mtp/dense.index"][1]).decode().splitlines():
            if not line.strip():
                continue
            p = line.split()
            # name kind rows cols off len
            mtp_idx[p[0]] = (p[1], int(p[2]), int(p[3]), secs["mtp/dense"][0] + int(p[4]), int(p[5]))

    di8_base = secs["dense_i8"][0]
    di8_map = meta["dense_i8"]["tensors"]
    hc_base = secs["hc_fp8"][0]
    hc_map = meta["hc_fp8"]["tensors"]
    head_base = secs["head_i8"][0]
    head_sc_off = head_base + int(meta["head_i8"]["scales_offset"])
    gguf_base = secs["gguf"][0]
    ple_src_off = gguf_base + int(meta["tensors"]["per_layer_token_embd.weight"]["offset"])
    exp_base = secs["experts"][0]
    mtp_exp_base = secs["mtp/experts"][0]

    raw_jobs = []

    def add_job(name: str, layer: int, fmt: int, had: int, rows: int, cols: int, bank: int,
                skind: int, tr: int, o1: int, o2: int = 0, o3: int = 0, ex1: int = 0) -> None:
        raw_jobs.append((name, layer, fmt, had, rows, cols, bank, skind, tr, o1, o2, o3, ex1))

    def add_dense_pool(linfer_name: str, basalt_name: str, layer: int, fmt: int, rows: int, cols: int, tr: int = TR_ID):
        dtype_id, foff, _ = dense_idx[basalt_name]
        sk = {2: SRC_F32, 4: SRC_BF16, 5: SRC_FP16}[dtype_id]
        add_job(linfer_name, layer, fmt, 0, rows, cols, 0, sk, tr, foff)

    def add_di8(linfer_name: str, basalt_name: str, layer: int, rows: int, cols: int, tr: int = TR_ID,
                allow_nvfp4: bool = False):
        info = di8_map[basalt_name]
        assert info["out"] == rows and info["in"] == cols, f"{basalt_name}: {info} vs ({rows},{cols})"
        use_fp4 = args.dense_nvfp4_had64 and allow_nvfp4
        fmt = FMT_NVFP4 if use_fp4 else FMT_HQ8_TILE
        had = 64 if use_fp4 else 0
        add_job(linfer_name, layer, fmt, had, rows, cols, 0, SRC_I8_ROW, tr,
                di8_base + int(info["offset"]), di8_base + int(info["scales_offset"]))

    def add_hc(prefix: str, layer: int, norm_bname: str, down_bname: str, up_bname: str, inj_bname: str | None,
               norm_from_mtp: bool = False):
        if norm_from_mtp:
            kind, _, _, foff, _ = mtp_idx[norm_bname]
            assert kind == "f32"
            add_job(f"{prefix}.norm", layer, FMT_F32, 0, 1, 8192, 0, SRC_F32, TR_NORM_SUB1, foff)
        else:
            add_dense_pool(f"{prefix}.norm", norm_bname, layer, FMT_F32, 1, 8192, TR_NORM_SUB1)
        d_info = hc_map[down_bname]
        u_info = hc_map[up_bname]
        add_job(f"{prefix}.down", layer, FMT_HQ8_TILE, 0, 256, 8192, 0, SRC_FP8_BF16, TR_ID,
                hc_base + int(d_info["codes"]), hc_base + int(d_info["scales"]))
        add_job(f"{prefix}.up", layer, FMT_HQ8_TILE, 0, 8192, 256, 0, SRC_FP8_BF16, TR_ID,
                hc_base + int(u_info["codes"]), hc_base + int(u_info["scales"]))
        if inj_bname is not None:
            if norm_from_mtp:
                kind, _, _, foff, _ = mtp_idx[inj_bname]
                assert kind == "bf16"
                add_job(f"{prefix}.inj", layer, FMT_HQ8_TILE, 0, 4, 8192, 0, SRC_BF16, TR_ID, foff)
            else:
                add_dense_pool(f"{prefix}.inj", inj_bname, layer, FMT_HQ8_TILE, 4, 8192, TR_ID)

    # 1. Global tensors
    emb_fmt = FMT_HQ4_TILE if args.emb_fmt == "hq4" else FMT_HQ8_TILE
    add_job("tok_embd", 0, emb_fmt, 0, 248320, 2048, 0, SRC_Q8_0, TR_ID,
            gguf_base + int(meta["tensors"]["token_embd.weight"]["offset"]))
    add_job("lm_head", 39, FMT_HQ8_TILE, 0, 248320, 2048, 0, SRC_I8_ROW, TR_ID, head_base, head_sc_off)
    add_hc("hc_mix", 39, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", None)

    # 2. 40 Backbone layers
    for l in range(40):
        add_hc(f"b.{l}.ahc", l, f"blk.{l}.hc_attn_norm.weight", f"blk.{l}.hc_attn_down.weight",
               f"blk.{l}.hc_attn_up.weight", f"blk.{l}.hc_attn_inject.weight")
        add_hc(f"b.{l}.mhc", l, f"blk.{l}.hc_ffn_norm.weight", f"blk.{l}.hc_ffn_down.weight",
               f"blk.{l}.hc_ffn_up.weight", f"blk.{l}.hc_ffn_inject.weight")

        if l == 1:
            add_dense_pool("b.1.ple.k_proj", "blk.1.ple_key.weight", 1, FMT_HQ8_TILE, 8192, 2048)
            add_dense_pool("b.1.ple.v_proj", "blk.1.ple_value.weight", 1, FMT_HQ8_TILE, 2048, 2048)
            add_dense_pool("b.1.ple.n_key", "blk.1.ple_norm_key.weight", 1, FMT_F32, 1, 8192, TR_NORM_SUB1)
            add_dense_pool("b.1.ple.n_qry", "blk.1.ple_norm_query.weight", 1, FMT_F32, 1, 8192, TR_NORM_SUB1)
            add_dense_pool("b.1.ple.n_cnv", "blk.1.ple_norm_conv.weight", 1, FMT_F32, 1, 8192, TR_NORM_SUB1)
            add_dense_pool("b.1.ple.conv", "blk.1.ple_conv1d.weight", 1, FMT_F32, 8192, 4, TR_ID)

        if l % 4 == 3:
            add_di8(f"b.{l}.sa.q", f"blk.{l}.attn_q.weight", l, 8192, 2048, allow_nvfp4=True)
            add_di8(f"b.{l}.sa.k", f"blk.{l}.attn_k.weight", l, 512, 2048, allow_nvfp4=False)
            add_di8(f"b.{l}.sa.v", f"blk.{l}.attn_v.weight", l, 512, 2048, allow_nvfp4=False)
            add_di8(f"b.{l}.sa.o", f"blk.{l}.attn_output.weight", l, 2048, 4096, allow_nvfp4=(l < 18))
            iq = di8_map[f"blk.{l}.indexer.q_proj.weight"]
            ik = di8_map[f"blk.{l}.indexer.k_proj.weight"]
            assert int(ik["scales_offset"]) == int(ik["offset"]) + (((128 * 2048) + 255) & ~255)
            add_job(f"b.{l}.sa.iqk", l, FMT_HQ8_TILE, 0, 640, 2048, 0, SRC_I8_SPLIT2, TR_ID,
                    di8_base + int(iq["offset"]), di8_base + int(iq["scales_offset"]),
                    di8_base + int(ik["offset"]), 512)
            add_dense_pool(f"b.{l}.sa.qn", f"blk.{l}.attn_q_norm.weight", l, FMT_F32, 1, 256, TR_NORM_SUB1)
            add_dense_pool(f"b.{l}.sa.kn", f"blk.{l}.attn_k_norm.weight", l, FMT_F32, 1, 256, TR_NORM_SUB1)
            add_dense_pool(f"b.{l}.sa.iqn", f"blk.{l}.indexer.q_norm.weight", l, FMT_F32, 1, 128, TR_NORM_SUB1)
            add_dense_pool(f"b.{l}.sa.ikn", f"blk.{l}.indexer.k_norm.weight", l, FMT_F32, 1, 128, TR_NORM_SUB1)
        else:
            add_di8(f"b.{l}.dn.qkv", f"blk.{l}.attn_qkv.weight", l, 8192, 2048, TR_GDN_VROWS, allow_nvfp4=True)
            add_di8(f"b.{l}.dn.z", f"blk.{l}.attn_gate.weight", l, 4096, 2048, TR_GDN_ZROWS, allow_nvfp4=True)
            add_dense_pool(f"b.{l}.dn.a", f"blk.{l}.ssm_alpha.weight", l, FMT_HQ8_TILE, 32, 2048, TR_GDN_HEADS)
            add_dense_pool(f"b.{l}.dn.b", f"blk.{l}.ssm_beta.weight", l, FMT_HQ8_TILE, 32, 2048, TR_GDN_HEADS)
            add_dense_pool(f"b.{l}.dn.conv", f"blk.{l}.ssm_conv1d.weight", l, FMT_F32, 8192, 4, TR_GDN_VROWS)
            add_dense_pool(f"b.{l}.dn.alog", f"blk.{l}.ssm_a", l, FMT_F32, 1, 32, TR_NEGEXP_HEAD)
            add_dense_pool(f"b.{l}.dn.dtb", f"blk.{l}.ssm_dt.bias", l, FMT_F32, 1, 32, TR_GDN_HEADS)
            add_dense_pool(f"b.{l}.dn.norm", f"blk.{l}.ssm_norm.weight", l, FMT_F32, 1, 128, TR_ID)
            add_di8(f"b.{l}.dn.out", f"blk.{l}.ssm_out.weight", l, 2048, 4096, TR_GDN_VCOLS, allow_nvfp4=(l < 18))

        add_dense_pool(f"b.{l}.moe.gate", f"blk.{l}.ffn_gate_inp.weight", l, FMT_HQ8_TILE, 256, 2048)
        add_dense_pool(f"b.{l}.moe.sh_w", f"blk.{l}.ffn_gate_inp_shexp.weight", l, FMT_HQ8_TILE, 1, 2048)
        add_di8(f"b.{l}.moe.sh_g", f"blk.{l}.ffn_gate_shexp.weight", l, 512, 2048, allow_nvfp4=True)
        add_di8(f"b.{l}.moe.sh_u", f"blk.{l}.ffn_up_shexp.weight", l, 512, 2048, allow_nvfp4=True)
        add_di8(f"b.{l}.moe.sh_d", f"blk.{l}.ffn_down_shexp.weight", l, 2048, 512, allow_nvfp4=(l < 18))

        layer_exp_off = exp_base + l * 256 * 1769488
        add_job(f"b.{l}.moe.exp_gu", l, FMT_NVFP4, 0, 256 * 1024, 2048, 1, SRC_EXP_NVFP4, TR_ID,
                layer_exp_off, 0, 0, 0)
        add_job(f"b.{l}.moe.exp_dn", l, FMT_NVFP4, 0, 256 * 2048, 512, 1, SRC_EXP_NVFP4, TR_ID,
                layer_exp_off, 0, 0, 1)

    # 3. blk.40 MTP head & layer
    def add_mtp_dense(linfer_name: str, mname: str, fmt: int, rows: int, cols: int, tr: int = TR_ID):
        kind, mr, mc, foff, _ = mtp_idx[mname]
        assert mr == rows and mc == cols, f"{mname}: ({mr},{mc}) vs ({rows},{cols})"
        sk = {"f32": SRC_F32, "bf16": SRC_BF16, "q8_0": SRC_Q8_0}[kind]
        add_job(linfer_name, 40, fmt, 0, rows, cols, 0, sk, tr, foff)

    add_mtp_dense("mtp.n_emb", "pre_fc_norm_embedding.weight", FMT_F32, 1, 2048, TR_NORM_SUB1)
    add_mtp_dense("mtp.n_hid", "pre_fc_norm_hidden.weight", FMT_F32, 1, 8192, TR_NORM_SUB1)
    add_mtp_dense("mtp.fc_emb", "fc_embedding.weight", FMT_HQ8_TILE, 2048, 2048)
    add_mtp_dense("mtp.fc_hid", "fc_hidden.weight", FMT_HQ8_TILE, 2048, 2048)
    add_hc("mtp.mix", 40, "hyper_connection_mixer.hc_norm.weight",
           "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
           "mtp.hyper_connection_mixer.input_mix_weight_up.weight", None, norm_from_mtp=True)
    add_hc("mtp.l.ahc", 40, "attn_hyper_connection.hc_norm.weight",
           "mtp.attn_hyper_connection.input_mix_weight_down.weight",
           "mtp.attn_hyper_connection.input_mix_weight_up.weight",
           "attn_hyper_connection.block_inject_weight.weight", norm_from_mtp=True)
    add_hc("mtp.l.mhc", 40, "mlp_hyper_connection.hc_norm.weight",
           "mtp.mlp_hyper_connection.input_mix_weight_down.weight",
           "mtp.mlp_hyper_connection.input_mix_weight_up.weight",
           "mlp_hyper_connection.block_inject_weight.weight", norm_from_mtp=True)

    add_mtp_dense("mtp.l.sa.q", "self_attn.q_proj.weight", FMT_HQ8_TILE, 8192, 2048)
    add_mtp_dense("mtp.l.sa.k", "self_attn.k_proj.weight", FMT_HQ8_TILE, 512, 2048)
    add_mtp_dense("mtp.l.sa.v", "self_attn.v_proj.weight", FMT_HQ8_TILE, 512, 2048)
    add_mtp_dense("mtp.l.sa.o", "self_attn.o_proj.weight", FMT_HQ8_TILE, 2048, 4096)
    add_mtp_dense("mtp.l.sa.iqk", "self_attn.indexer.index_qk_proj.weight", FMT_HQ8_TILE, 640, 2048)
    add_mtp_dense("mtp.l.sa.qn", "self_attn.q_norm.weight", FMT_F32, 1, 256, TR_NORM_SUB1)
    add_mtp_dense("mtp.l.sa.kn", "self_attn.k_norm.weight", FMT_F32, 1, 256, TR_NORM_SUB1)
    add_mtp_dense("mtp.l.sa.iqn", "self_attn.indexer.q_layernorm.weight", FMT_F32, 1, 128, TR_NORM_SUB1)
    add_mtp_dense("mtp.l.sa.ikn", "self_attn.indexer.k_layernorm.weight", FMT_F32, 1, 128, TR_NORM_SUB1)

    add_mtp_dense("mtp.l.moe.gate", "mlp.gate.weight", FMT_HQ8_TILE, 256, 2048)
    add_mtp_dense("mtp.l.moe.sh_w", "mlp.shared_expert_gate.weight", FMT_HQ8_TILE, 1, 2048)
    add_mtp_dense("mtp.l.moe.sh_g", "mlp.shared_expert.gate_proj.weight", FMT_HQ8_TILE, 512, 2048)
    add_mtp_dense("mtp.l.moe.sh_u", "mlp.shared_expert.up_proj.weight", FMT_HQ8_TILE, 512, 2048)
    add_mtp_dense("mtp.l.moe.sh_d", "mlp.shared_expert.down_proj.weight", FMT_HQ8_TILE, 2048, 512)
    add_job("mtp.l.moe.exp_gu", 40, FMT_HQ2_HAD, 64, 256 * 1024, 2048, 1, SRC_MTP_Q2_0, TR_ID, mtp_exp_base, 0, 0, 0)
    add_job("mtp.l.moe.exp_dn", 40, FMT_HQ2_HAD, 64, 256 * 2048, 512, 1, SRC_MTP_Q2_0, TR_ID, mtp_exp_base, 0, 0, 1)

    # Compute directory size and bank offsets
    ntensors = len(raw_jobs)
    dir_raw = 64 + 2 * 32 + ntensors * 128
    data_off = ((dir_raw + 4095) // 4096) * 4096

    b0_cur = 0
    b1_cur = 0
    placed = []
    for item in raw_jobs:
        name, layer, fmt, had, rows, cols, bank, skind, tr, o1, o2, o3, ex1 = item
        blen = tiled_bytes(fmt, rows, cols)
        assert blen % 128 == 0
        if bank == 0:
            inoff = b0_cur
            b0_cur += blen
        else:
            inoff = b1_cur
            b1_cur += blen
        placed.append((name, layer, fmt, had, rows, cols, bank, inoff, blen, skind, tr, o1, o2, o3, ex1))

    b0_bytes = ((b0_cur + 4095) // 4096) * 4096
    b1_bytes = ((b1_cur + 4095) // 4096) * 4096
    print(f"[import_basalt] planned {ntensors} tensors: data_off={data_off}, "
          f"bank0={b0_bytes/1048576:.2f} MiB, bank1={b1_bytes/1048576:.2f} MiB")

    # Struct layout matching C TensorJob (little-endian 64-bit Linux):
    # char name[64]; 6x uint32 (24B) -> offset 88 (8-aligned!): 3x uint64 (24B) -> 112: 2x uint32 (8B) -> 120: 3x uint64 (24B) -> 144: 3x uint32 + 4B pad (16B) = 160B
    JOB_FMT = "<64s6I3Q2I3Q2I"
    assert struct.calcsize(JOB_FMT) == 152

    with tempfile.TemporaryDirectory() as tmp:
        c_path = Path(tmp) / "worker.c"
        bin_path = Path(tmp) / "worker"
        jobs_path = Path(tmp) / "jobs.bin"
        c_path.write_text(C_WORKER_SRC)
        subprocess.run(["gcc", "-O3", "-march=native", "-pthread", str(c_path), "-o", str(bin_path), "-lm"], check=True)

        with open(jobs_path, "wb") as jf:
            for (name, layer, fmt, had, rows, cols, bank, inoff, blen, skind, tr, o1, o2, o3, ex1) in placed:
                dst_off = (data_off + inoff) if bank == 0 else (data_off + b0_bytes + inoff)
                nb = name.encode("ascii")
                assert 0 < len(nb) <= 64
                nb_pad = nb + b"\x00" * (64 - len(nb))
                jf.write(struct.pack(JOB_FMT, nb_pad, layer, fmt, had, rows, cols, bank,
                                     dst_off, inoff, blen, skind, tr, o1, o2, o3, ex1, 0))

        cmd = [str(bin_path), args.basalt, str(jobs_path), args.out_linfer, args.out_engram,
               str(ple_src_off), str(data_off), str(b0_bytes), str(b1_bytes)]
        subprocess.run(cmd, check=True)

    print(f"[import_basalt] ALL DONE in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
