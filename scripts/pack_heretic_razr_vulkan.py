#!/usr/bin/env python3
"""
Pack Razr 60 Ultra (SM8750, 16 GB RAM, UFS 4.0, Adreno 830 Vulkan + Hexagon CDSP v79)
calibrated `heretic-v3-razr-hq23-had64.linfer` from Heretic-v3 Basalt + Hessian/router scores:

- Outliers / routers / HC down+inject / DeltaNet gates (`lm_head`, `*.moe.gate`, `*.moe.sh_w`,
  `*.ahc.{down,inj}`, `*.mhc.{down,inj}`, `hc_mix.down`, `mtp.mix.{down,up}`, `*.dn.{a,b}`,
  `*.sa.iqk`): HQ8 (`fmt=3, had=0`); `lm_head` splits automatically at load into `4+4` +
  Cauchy-Schwarz upper-bound pruning (`vulkan/resident.comp`).
- Remaining dense trunk (`tok_embd`, `*.{ahc,mhc}.up`, `hc_mix.up`, `*.moe.sh_{g,u,d}`,
  `*.sa.{q,k,v,o}`, `*.dn.{qkv,z,out}`, `mtp.fc_{emb,hid}`, `b.1.ple.{k,v}_proj`):
  FWHT-64 rotated MSE-calibrated HQ4 (`fmt=2, had=64`), preserving all 44 Heretic-v3 uncensored
  dense edits in `~1.65 GiB` resident GPU RAM (`tok_embd` paged per-token from UFS 4.0).
- Routed MoE experts (`b.0..39.moe.exp_{gu,dn}` + `mtp.l.moe.exp_{gu,dn}`), 4096 B page-aligned:
  ranks layers by Hessian-proxy / GPTQ scale-energy sensitivity and packs the top N backbone
  layers + `mtp.l` drafter (for the 32 reserved drafter cache slots) in FWHT-64 `HQ3_HAD`
  (`fmt=1, had=64`) and cold-tail layers in FWHT-64 `HQ2_HAD` (`fmt=0, had=64`) (~10.89 GiB total).
"""
from __future__ import annotations
import argparse
import json
import math
import os
import struct
import subprocess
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
static float g_ue4m3_val[256];
static const float E2M1_VAL[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
   -0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f
};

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

        uint32_t ue = (b >> 3) & 15u, um = b & 7u;
        if (b >= 127u) g_ue4m3_val[b] = 0.f;
        else g_ue4m3_val[b] = ue ? ldexpf((float)(8u + um), (int)ue - 10) : ldexpf((float)um, -9);
    }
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
            fprintf(stderr, "pread_exact failed off=%llu len=%zu r=%zd errno=%d\n",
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
            fprintf(stderr, "pwrite_exact failed off=%llu len=%zu w=%zd errno=%d\n",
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
        if (q < 0) q = 0; else if (q > 255) q = 255;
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

/* MSE-calibrated HQ4 nibbles (32B, grid [-8, 7]) + fp16 scale */
static uint16_t pack_hq4_group64(const float v[64], uint8_t gp[32]) {
    float vmin = 0.f, vmax = 0.f;
    for (int i = 0; i < 64; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    float s_lo = -vmin / 8.f, s_hi = vmax / 7.f;
    float s_max = (s_lo > s_hi) ? s_lo : s_hi;
    uint16_t best_h = 0;
    float best_err = 1e38f;
    if (s_max > 0.f) {
        for (int step = 11; step <= 17; ++step) {
            uint16_t ch = f32_to_fp16(s_max * ((float)step / 16.f));
            float cs = fp16_to_f32(ch);
            if (cs <= 0.f) continue;
            float inv = 1.f / cs, err = 0.f;
            for (int i = 0; i < 64; ++i) {
                int q = (int)lrintf(v[i] * inv + 8.f);
                if (q < 0) q = 0; else if (q > 15) q = 15;
                float d = ((float)q - 8.f) * cs - v[i];
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_h = ch; }
        }
    }
    float sc = fp16_to_f32(best_h);
    float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
    for (int i = 0; i < 32; ++i) {
        int q0 = (sc > 0.f) ? (int)lrintf(v[2 * i] * inv + 8.f) : 8;
        int q1 = (sc > 0.f) ? (int)lrintf(v[2 * i + 1] * inv + 8.f) : 8;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        gp[i] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
    }
    return best_h;
}

/* MSE-calibrated FWHT-64 HQ3_HAD bit-planes (24B, grid [-4, 3]) + fp16 scale */
static uint16_t pack_hq3_had_group64(const float raw_in[64], uint8_t gp[24]) {
    float v[64];
    memcpy(v, raw_in, 64 * sizeof(float));
    fwht64(v);
    float vmin = 0.f, vmax = 0.f;
    for (int i = 0; i < 64; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    float s_lo = -vmin / 4.f, s_hi = vmax / 3.f;
    float s_max = (s_lo > s_hi) ? s_lo : s_hi;
    uint16_t best_h = 0;
    float best_err = 1e38f;
    if (s_max > 0.f) {
        for (int step = 9; step <= 20; ++step) {
            uint16_t ch = f32_to_fp16(s_max * ((float)step / 16.f));
            float cs = fp16_to_f32(ch);
            if (cs <= 0.f) continue;
            float inv = 1.f / cs, err = 0.f;
            for (int i = 0; i < 64; ++i) {
                int q = (int)lrintf(v[i] * inv + 4.f);
                if (q < 0) q = 0; else if (q > 7) q = 7;
                float d = ((float)q - 4.f) * cs - v[i];
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_h = ch; }
        }
    }
    float sc = fp16_to_f32(best_h);
    float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
    uint8_t u[64];
    for (int i = 0; i < 64; ++i) {
        int q = (sc > 0.f) ? (int)lrintf(v[i] * inv + 4.f) : 4;
        if (q < 0) q = 0; else if (q > 7) q = 7;
        u[i] = (uint8_t)q;
    }
    memset(gp, 0, 24);
    for (int p = 0; p < 3; ++p) {
        for (int j = 0; j < 8; ++j) {
            uint8_t byte = 0;
            for (int k = 0; k < 8; ++k)
                byte |= (uint8_t)(((u[8 * j + k] >> p) & 1u) << k);
            gp[8 * p + j] = byte;
        }
    }
    return best_h;
}

/* MSE-calibrated FWHT-64 HQ2_HAD bit-planes (16B, grid {-1.5, -0.5, +0.5, +1.5}) + fp16 scale */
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
            uint16_t ch = f32_to_fp16((amax / 1.5f) * ((float)step / 16.f));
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

enum {
    SRC_F32        = 1,
    SRC_BF16       = 2,
    SRC_FP16       = 3,
    SRC_I8_ROW     = 4,
    SRC_I8_SPLIT2  = 5,
    SRC_FP8_BF16   = 6,
    SRC_Q8_0       = 7,
    SRC_EXP_NVFP4  = 8,
    SRC_MTP_Q2_0   = 9
};

enum {
    TR_ID          = 0,
    TR_NORM_SUB1   = 1,
    TR_NEGEXP_HEAD = 2,
    TR_GDN_HEADS   = 3,
    TR_GDN_VROWS   = 4,
    TR_GDN_ZROWS   = 5,
    TR_GDN_VCOLS   = 6
};

typedef struct {
    char name[64];
    uint32_t layer_idx;
    uint32_t fmt_tag;   /* 0=hq2Had, 1=hq3Had, 2=hq4Tile, 3=hq8Tile, 6=f32 */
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
    uint64_t src_off2;
    uint64_t src_off3;
    uint32_t extra1;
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

/* Dequantize GPTQ-calibrated NVFP4 experts -> FWHT-64 MSE-calibrated HQ3_HAD (fmt=1) or HQ2_HAD (fmt=0) */
static void run_expert_nvfp4_to_hq_job(TensorJob *j) {
    const int is_dn = (j->extra1 == 1);
    const int is_hq3 = (j->fmt_tag == 1u);
    const size_t st_bytes = is_hq3 ? 1664u : 1152u;
    const size_t gp_bytes = is_hq3 ? 24u : 16u;
    const size_t sc_off   = is_hq3 ? 1536u : 1024u;
    const uint32_t exp_rows = is_dn ? 2048u : 1024u;
    const uint32_t cols = is_dn ? 512u : 2048u;
    const uint32_t col_tiles = cols / 64u;
    const uint32_t row_tiles_per_exp = exp_rows / 64u;
    const size_t exp_out_bytes = (size_t)row_tiles_per_exp * col_tiles * st_bytes;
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
                const uint8_t *nb_in = grp + 4u;
                float vals[64];
                for (uint32_t b = 0; b < 4u; ++b) {
                    float eff = s2 * g_ue4m3_val[grp[b]];
                    const uint8_t *sb = nb_in + b * 8u;
                    float *dv = vals + b * 16u;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        uint8_t b0 = sb[2u * k], b1 = sb[2u * k + 1u];
                        dv[2u * k + 0u] = E2M1_VAL[b0 & 0x0Fu] * eff;
                        dv[2u * k + 1u] = E2M1_VAL[b1 & 0x0Fu] * eff;
                        dv[8u + 2u * k + 0u] = E2M1_VAL[b0 >> 4] * eff;
                        dv[8u + 2u * k + 1u] = E2M1_VAL[b1 >> 4] * eff;
                    }
                }
                uint8_t *st = out_exp + ((size_t)rt * col_tiles + cg) * st_bytes;
                uint16_t sh = is_hq3
                    ? pack_hq3_had_group64(vals, st + lr * gp_bytes)
                    : pack_hq2_had_group64(vals, st + lr * gp_bytes);
                memcpy(st + sc_off + lr * 2u, &sh, 2u);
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

static void run_mtp_q2_to_hq_job(TensorJob *j) {
    const int is_dn = (j->extra1 == 1);
    const int is_hq3 = (j->fmt_tag == 1u);
    const size_t st_bytes = is_hq3 ? 1664u : 1152u;
    const size_t gp_bytes = is_hq3 ? 24u : 16u;
    const size_t sc_off   = is_hq3 ? 1536u : 1024u;
    const uint32_t exp_rows = is_dn ? 2048u : 1024u;
    const uint32_t cols = is_dn ? 512u : 2048u;
    const uint32_t col_tiles = cols / 64u;
    const uint32_t row_tiles_per_exp = exp_rows / 64u;
    const size_t exp_out_bytes = (size_t)row_tiles_per_exp * col_tiles * st_bytes;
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
                uint8_t *st = out_exp + ((size_t)rt * col_tiles + cg) * st_bytes;
                uint16_t sh = is_hq3
                    ? pack_hq3_had_group64(vals, st + lr * gp_bytes)
                    : pack_hq2_had_group64(vals, st + lr * gp_bytes);
                memcpy(st + sc_off + lr * 2u, &sh, 2u);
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
    if (j->src_kind == SRC_EXP_NVFP4) { run_expert_nvfp4_to_hq_job(j); return; }
    if (j->src_kind == SRC_MTP_Q2_0)  { run_mtp_q2_to_hq_job(j); return; }

    uint32_t R = j->rows, C = j->cols;
    size_t N = (size_t)R * C;
    float *mat = (float *)malloc(N * sizeof(float));
    decode_matrix_f32(j, mat);

    uint8_t *out = (uint8_t *)calloc(1, (size_t)j->byte_len);
    if (j->fmt_tag == 6u) {
        memcpy(out, mat, N * sizeof(float));
    } else if (j->fmt_tag == 3u || j->fmt_tag == 2u) {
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
        if ((idx + 1u) % 64u == 0u || g_jobs[idx].src_kind == SRC_EXP_NVFP4) {
            fprintf(stderr, "  [razr-pack] completed %u/%u (%s, fmt=%u)\n",
                    idx + 1u, g_njobs, g_jobs[idx].name, g_jobs[idx].fmt_tag);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: worker <basalt> <jobs.bin> <out.linfer> <data_off> <b0_bytes> <b1_bytes> <threads>\n");
        return 1;
    }
    init_tables();
    const char *basalt_p = argv[1], *jobs_p = argv[2], *linfer_p = argv[3];
    uint64_t data_off = strtoull(argv[4], NULL, 10);
    uint64_t b0_bytes = strtoull(argv[5], NULL, 10);
    uint64_t b1_bytes = strtoull(argv[6], NULL, 10);
    int nthreads = atoi(argv[7]);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;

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

    g_out_fd = open(linfer_p, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (g_out_fd < 0) { perror("open out.linfer"); return 1; }
    uint64_t total_linfer = data_off + b0_bytes + b1_bytes;
    if (ftruncate(g_out_fd, (off_t)total_linfer) != 0) { perror("ftruncate linfer"); return 1; }

    fprintf(stderr, "[razr-pack] packing %u tensors into %s (%.2f GiB) across %d threads...\n",
            g_njobs, linfer_p, (double)total_linfer / (1024.0 * 1024.0 * 1024.0), nthreads);
    pthread_t th[32];
    g_next_job = 0;
    for (int i = 0; i < nthreads; ++i) pthread_create(&th[i], NULL, tensor_worker, NULL);
    for (int i = 0; i < nthreads; ++i) pthread_join(th[i], NULL);

    uint8_t *dir = (uint8_t *)calloc(1, (size_t)data_off);
    uint32_t magic_lo = 0x4E41454Cu, magic_hi = 0x52464E49u, ver = 2u, flags = 0u, nbanks = 2u;
    memcpy(dir + 0,  &magic_lo, 4);
    memcpy(dir + 4,  &magic_hi, 4);
    memcpy(dir + 8,  &ver,      4);
    memcpy(dir + 12, &flags,    4);
    memcpy(dir + 16, &nbanks,   4);
    memcpy(dir + 20, &g_njobs,  4);
    memcpy(dir + 24, &data_off, 8);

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
    close(g_in_fd);
    free(dir);
    free(g_jobs);
    fprintf(stderr, "[razr-pack] .linfer write COMPLETE (%s)\n", linfer_p);
    return 0;
}
"""

FMT_HQ2_HAD  = 0
FMT_HQ3_HAD  = 1
FMT_HQ4_TILE = 2
FMT_HQ8_TILE = 3
FMT_F32      = 6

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
    st = {FMT_HQ2_HAD: 1152, FMT_HQ3_HAD: 1664, FMT_HQ4_TILE: 2176, FMT_HQ8_TILE: 4224}[fmt]
    return (pad64(rows) // 64) * (pad64(cols) // 64) * st


def rank_sensitive_layers(basalt_path: str, dense_idx: dict, exp_base: int, top_n: int) -> list[int]:
    """
    Rank the 40 MoE layers by GPTQ/Hessian super-scale dynamic range * router gate norm variance.
    Layers with sharpest routing selectivity and largest GPTQ tail scales gain the most from HQ3_HAD.
    """
    scores = []
    with open(basalt_path, "rb") as f:
        for l in range(40):
            dtype_id, goff, glen = dense_idx[f"blk.{l}.ffn_gate_inp.weight"]
            f.seek(goff)
            gbuf = f.read(glen)
            if dtype_id == 2:
                vals = struct.unpack(f"<{len(gbuf)//4}f", gbuf)
            else:
                u16 = struct.unpack(f"<{len(gbuf)//2}H", gbuf)
                vals = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16]
            row_norms = []
            for e in range(256):
                seg = vals[e * 2048 : (e + 1) * 2048]
                row_norms.append(math.sqrt(sum(v * v for v in seg) / 2048.0))
            mean_rn = sum(row_norms) / len(row_norms)
            router_cv = math.sqrt(sum((x - mean_rn) ** 2 for x in row_norms) / len(row_norms)) / max(mean_rn, 1e-8)

            # Sample all 256 experts' GPTQ tail super-scales (s_gate, s_up, s_dn)
            tail_energy = 0.0
            layer_off = exp_base + l * 256 * 1769488
            for e in range(0, 256, 4):
                f.seek(layer_off + e * 1769488 + 1769472)
                s0, s1, s2, _ = struct.unpack("<4f", f.read(16))
                tail_energy += (s0 * s0 + s1 * s1) * 0.5 + (s2 * s2)
            # Protect boundary/PLE/QSA/Heretic-abliterated anchor layers via combined sensitivity score
            qsa_boost = 1.15 if (l % 4 == 3 or l in (0, 1, 39)) else 1.0
            score = tail_energy * (1.0 + 2.0 * router_cv) * qsa_boost
            scores.append((score, l))
    scores.sort(reverse=True)
    chosen = sorted(l for _, l in scores[:top_n])
    print(f"[razr-pack] Hessian/router sensitivity top-{top_n} HQ3_HAD backbone layers: {chosen}")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--out-linfer", required=True)
    ap.add_argument("--hq3-backbone-layers", type=int, default=5,
                    help="Number of top sensitivity backbone MoE layers packed in HQ3_HAD alongside blk.40 MTP (default 5 -> 10.89 GiB)")
    ap.add_argument("--threads", type=int, default=16)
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
            dense_idx[p[0]] = (int(p[2]), secs["dense"][0] + int(p[5]), int(p[6]))

        f.seek(secs["mtp/dense.index"][0])
        mtp_idx = {}
        for line in f.read(secs["mtp/dense.index"][1]).decode().splitlines():
            if not line.strip():
                continue
            p = line.split()
            mtp_idx[p[0]] = (p[1], int(p[2]), int(p[3]), secs["mtp/dense"][0] + int(p[4]), int(p[5]))

    di8_base = secs["dense_i8"][0]
    di8_map = meta["dense_i8"]["tensors"]
    hc_base = secs["hc_fp8"][0]
    hc_map = meta["hc_fp8"]["tensors"]
    head_base = secs["head_i8"][0]
    head_sc_off = head_base + int(meta["head_i8"]["scales_offset"])
    gguf_base = secs["gguf"][0]
    exp_base = secs["experts"][0]
    mtp_exp_base = secs["mtp/experts"][0]

    hq3_set = set(rank_sensitive_layers(args.basalt, dense_idx, exp_base, args.hq3_backbone_layers))

    raw_jobs = []

    def add_job(name: str, layer: int, fmt: int, had: int, rows: int, cols: int, bank: int,
                skind: int, tr: int, o1: int, o2: int = 0, o3: int = 0, ex1: int = 0) -> None:
        raw_jobs.append((name, layer, fmt, had, rows, cols, bank, skind, tr, o1, o2, o3, ex1))

    def add_dense_pool(linfer_name: str, basalt_name: str, layer: int, fmt: int, rows: int, cols: int,
                       tr: int = TR_ID, had: int | None = None):
        dtype_id, foff, _ = dense_idx[basalt_name]
        sk = {2: SRC_F32, 4: SRC_BF16, 5: SRC_FP16}[dtype_id]
        h = (64 if fmt == FMT_HQ4_TILE else 0) if had is None else had
        add_job(linfer_name, layer, fmt, h, rows, cols, 0, sk, tr, foff)

    def add_di8(linfer_name: str, basalt_name: str, layer: int, fmt: int, rows: int, cols: int, tr: int = TR_ID):
        info = di8_map[basalt_name]
        assert info["out"] == rows and info["in"] == cols, f"{basalt_name}: {info} vs ({rows},{cols})"
        had = 64 if fmt == FMT_HQ4_TILE else 0
        add_job(linfer_name, layer, fmt, had, rows, cols, 0, SRC_I8_ROW, tr,
                di8_base + int(info["offset"]), di8_base + int(info["scales_offset"]))

    def add_hc(prefix: str, layer: int, norm_bname: str, down_bname: str, up_bname: str, inj_bname: str | None,
               norm_from_mtp: bool = False, up_hq8: bool = False):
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
        up_fmt = FMT_HQ8_TILE if up_hq8 else FMT_HQ4_TILE
        up_had = 0 if up_hq8 else 64
        add_job(f"{prefix}.up", layer, up_fmt, up_had, 8192, 256, 0, SRC_FP8_BF16, TR_ID,
                hc_base + int(u_info["codes"]), hc_base + int(u_info["scales"]))
        if inj_bname is not None:
            if norm_from_mtp:
                kind, _, _, foff, _ = mtp_idx[inj_bname]
                assert kind == "bf16"
                add_job(f"{prefix}.inj", layer, FMT_HQ8_TILE, 0, 4, 8192, 0, SRC_BF16, TR_ID, foff)
            else:
                add_dense_pool(f"{prefix}.inj", inj_bname, layer, FMT_HQ8_TILE, 4, 8192, TR_ID)

    # 1. Global tensors (`tok_embd` in FWHT-64 HQ4 paged from flash; `lm_head` in HQ8 for 4+4 split pruning)
    add_job("tok_embd", 0, FMT_HQ4_TILE, 64, 248320, 2048, 0, SRC_Q8_0, TR_ID,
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
            add_dense_pool("b.1.ple.k_proj", "blk.1.ple_key.weight", 1, FMT_HQ4_TILE, 8192, 2048)
            add_dense_pool("b.1.ple.v_proj", "blk.1.ple_value.weight", 1, FMT_HQ4_TILE, 2048, 2048)
            add_dense_pool("b.1.ple.n_key", "blk.1.ple_norm_key.weight", 1, FMT_F32, 1, 8192, TR_NORM_SUB1)
            add_dense_pool("b.1.ple.n_qry", "blk.1.ple_norm_query.weight", 1, FMT_F32, 1, 8192, TR_NORM_SUB1)
            add_dense_pool("b.1.ple.n_cnv", "blk.1.ple_norm_conv.weight", 1, FMT_F32, 1, 8192, TR_NORM_SUB1)
            add_dense_pool("b.1.ple.conv", "blk.1.ple_conv1d.weight", 1, FMT_F32, 8192, 4, TR_ID)

        if l % 4 == 3:
            add_di8(f"b.{l}.sa.q", f"blk.{l}.attn_q.weight", l, FMT_HQ4_TILE, 8192, 2048)
            add_di8(f"b.{l}.sa.k", f"blk.{l}.attn_k.weight", l, FMT_HQ4_TILE, 512, 2048)
            add_di8(f"b.{l}.sa.v", f"blk.{l}.attn_v.weight", l, FMT_HQ4_TILE, 512, 2048)
            add_di8(f"b.{l}.sa.o", f"blk.{l}.attn_output.weight", l, FMT_HQ4_TILE, 2048, 4096)
            iq = di8_map[f"blk.{l}.indexer.q_proj.weight"]
            ik = di8_map[f"blk.{l}.indexer.k_proj.weight"]
            add_job(f"b.{l}.sa.iqk", l, FMT_HQ8_TILE, 0, 640, 2048, 0, SRC_I8_SPLIT2, TR_ID,
                    di8_base + int(iq["offset"]), di8_base + int(iq["scales_offset"]),
                    di8_base + int(ik["offset"]), 512)
            add_dense_pool(f"b.{l}.sa.qn", f"blk.{l}.attn_q_norm.weight", l, FMT_F32, 1, 256, TR_NORM_SUB1)
            add_dense_pool(f"b.{l}.sa.kn", f"blk.{l}.attn_k_norm.weight", l, FMT_F32, 1, 256, TR_NORM_SUB1)
            add_dense_pool(f"b.{l}.sa.iqn", f"blk.{l}.indexer.q_norm.weight", l, FMT_F32, 1, 128, TR_NORM_SUB1)
            add_dense_pool(f"b.{l}.sa.ikn", f"blk.{l}.indexer.k_norm.weight", l, FMT_F32, 1, 128, TR_NORM_SUB1)
        else:
            add_di8(f"b.{l}.dn.qkv", f"blk.{l}.attn_qkv.weight", l, FMT_HQ4_TILE, 8192, 2048, TR_GDN_VROWS)
            add_di8(f"b.{l}.dn.z", f"blk.{l}.attn_gate.weight", l, FMT_HQ4_TILE, 4096, 2048, TR_GDN_ZROWS)
            add_dense_pool(f"b.{l}.dn.a", f"blk.{l}.ssm_alpha.weight", l, FMT_HQ8_TILE, 32, 2048, TR_GDN_HEADS)
            add_dense_pool(f"b.{l}.dn.b", f"blk.{l}.ssm_beta.weight", l, FMT_HQ8_TILE, 32, 2048, TR_GDN_HEADS)
            add_dense_pool(f"b.{l}.dn.conv", f"blk.{l}.ssm_conv1d.weight", l, FMT_F32, 8192, 4, TR_GDN_VROWS)
            add_dense_pool(f"b.{l}.dn.alog", f"blk.{l}.ssm_a", l, FMT_F32, 1, 32, TR_NEGEXP_HEAD)
            add_dense_pool(f"b.{l}.dn.dtb", f"blk.{l}.ssm_dt.bias", l, FMT_F32, 1, 32, TR_GDN_HEADS)
            add_dense_pool(f"b.{l}.dn.norm", f"blk.{l}.ssm_norm.weight", l, FMT_F32, 1, 128, TR_ID)
            add_di8(f"b.{l}.dn.out", f"blk.{l}.ssm_out.weight", l, FMT_HQ4_TILE, 2048, 4096, TR_GDN_VCOLS)

        add_dense_pool(f"b.{l}.moe.gate", f"blk.{l}.ffn_gate_inp.weight", l, FMT_HQ8_TILE, 256, 2048)
        add_dense_pool(f"b.{l}.moe.sh_w", f"blk.{l}.ffn_gate_inp_shexp.weight", l, FMT_HQ8_TILE, 1, 2048)
        add_di8(f"b.{l}.moe.sh_g", f"blk.{l}.ffn_gate_shexp.weight", l, FMT_HQ4_TILE, 512, 2048)
        add_di8(f"b.{l}.moe.sh_u", f"blk.{l}.ffn_up_shexp.weight", l, FMT_HQ4_TILE, 512, 2048)
        add_di8(f"b.{l}.moe.sh_d", f"blk.{l}.ffn_down_shexp.weight", l, FMT_HQ4_TILE, 2048, 512)

        exp_fmt = FMT_HQ3_HAD if l in hq3_set else FMT_HQ2_HAD
        layer_exp_off = exp_base + l * 256 * 1769488
        add_job(f"b.{l}.moe.exp_gu", l, exp_fmt, 64, 256 * 1024, 2048, 1, SRC_EXP_NVFP4, TR_ID, layer_exp_off, 0, 0, 0)
        add_job(f"b.{l}.moe.exp_dn", l, exp_fmt, 64, 256 * 2048, 512, 1, SRC_EXP_NVFP4, TR_ID, layer_exp_off, 0, 0, 1)

    # 3. blk.40 MTP head & layer (`mtp.l` drafter experts in HQ3_HAD for the 32 reserved drafter slots)
    def add_mtp_dense(linfer_name: str, mname: str, fmt: int, rows: int, cols: int, tr: int = TR_ID):
        kind, mr, mc, foff, _ = mtp_idx[mname]
        assert mr == rows and mc == cols, f"{mname}: ({mr},{mc}) vs ({rows},{cols})"
        sk = {"f32": SRC_F32, "bf16": SRC_BF16, "q8_0": SRC_Q8_0}[kind]
        had = 64 if fmt == FMT_HQ4_TILE else 0
        add_job(linfer_name, 40, fmt, had, rows, cols, 0, sk, tr, foff)

    add_mtp_dense("mtp.n_emb", "pre_fc_norm_embedding.weight", FMT_F32, 1, 2048, TR_NORM_SUB1)
    add_mtp_dense("mtp.n_hid", "pre_fc_norm_hidden.weight", FMT_F32, 1, 8192, TR_NORM_SUB1)
    add_mtp_dense("mtp.fc_emb", "fc_embedding.weight", FMT_HQ4_TILE, 2048, 2048)
    add_mtp_dense("mtp.fc_hid", "fc_hidden.weight", FMT_HQ4_TILE, 2048, 2048)
    add_hc("mtp.mix", 40, "hyper_connection_mixer.hc_norm.weight",
           "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
           "mtp.hyper_connection_mixer.input_mix_weight_up.weight", None, norm_from_mtp=True, up_hq8=True)
    add_hc("mtp.l.ahc", 40, "attn_hyper_connection.hc_norm.weight",
           "mtp.attn_hyper_connection.input_mix_weight_down.weight",
           "mtp.attn_hyper_connection.input_mix_weight_up.weight",
           "attn_hyper_connection.block_inject_weight.weight", norm_from_mtp=True, up_hq8=True)
    add_hc("mtp.l.mhc", 40, "mlp_hyper_connection.hc_norm.weight",
           "mtp.mlp_hyper_connection.input_mix_weight_down.weight",
           "mtp.mlp_hyper_connection.input_mix_weight_up.weight",
           "mlp_hyper_connection.block_inject_weight.weight", norm_from_mtp=True, up_hq8=True)

    add_mtp_dense("mtp.l.sa.q", "self_attn.q_proj.weight", FMT_HQ4_TILE, 8192, 2048)
    add_mtp_dense("mtp.l.sa.k", "self_attn.k_proj.weight", FMT_HQ4_TILE, 512, 2048)
    add_mtp_dense("mtp.l.sa.v", "self_attn.v_proj.weight", FMT_HQ4_TILE, 512, 2048)
    add_mtp_dense("mtp.l.sa.o", "self_attn.o_proj.weight", FMT_HQ4_TILE, 2048, 4096)
    add_mtp_dense("mtp.l.sa.iqk", "self_attn.indexer.index_qk_proj.weight", FMT_HQ8_TILE, 640, 2048)
    add_mtp_dense("mtp.l.sa.qn", "self_attn.q_norm.weight", FMT_F32, 1, 256, TR_NORM_SUB1)
    add_mtp_dense("mtp.l.sa.kn", "self_attn.k_norm.weight", FMT_F32, 1, 256, TR_NORM_SUB1)
    add_mtp_dense("mtp.l.sa.iqn", "self_attn.indexer.q_layernorm.weight", FMT_F32, 1, 128, TR_NORM_SUB1)
    add_mtp_dense("mtp.l.sa.ikn", "self_attn.indexer.k_layernorm.weight", FMT_F32, 1, 128, TR_NORM_SUB1)

    add_mtp_dense("mtp.l.moe.gate", "mlp.gate.weight", FMT_HQ8_TILE, 256, 2048)
    add_mtp_dense("mtp.l.moe.sh_w", "mlp.shared_expert_gate.weight", FMT_HQ8_TILE, 1, 2048)
    add_mtp_dense("mtp.l.moe.sh_g", "mlp.shared_expert.gate_proj.weight", FMT_HQ4_TILE, 512, 2048)
    add_mtp_dense("mtp.l.moe.sh_u", "mlp.shared_expert.up_proj.weight", FMT_HQ4_TILE, 512, 2048)
    add_mtp_dense("mtp.l.moe.sh_d", "mlp.shared_expert.down_proj.weight", FMT_HQ4_TILE, 2048, 512)
    add_job("mtp.l.moe.exp_gu", 40, FMT_HQ3_HAD, 64, 256 * 1024, 2048, 1, SRC_MTP_Q2_0, TR_ID, mtp_exp_base, 0, 0, 0)
    add_job("mtp.l.moe.exp_dn", 40, FMT_HQ3_HAD, 64, 256 * 2048, 512, 1, SRC_MTP_Q2_0, TR_ID, mtp_exp_base, 0, 0, 1)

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
            if name == "tok_embd":
                b0_cur = ((b0_cur + 4095) // 4096) * 4096
            inoff = b0_cur
            b0_cur += blen
        else:
            b1_cur = ((b1_cur + 4095) // 4096) * 4096
            inoff = b1_cur
            b1_cur += blen
        placed.append((name, layer, fmt, had, rows, cols, bank, inoff, blen, skind, tr, o1, o2, o3, ex1))

    b0_bytes = ((b0_cur + 4095) // 4096) * 4096
    b1_bytes = ((b1_cur + 4095) // 4096) * 4096
    emb_bytes = tiled_bytes(FMT_HQ4_TILE, 248320, 2048)
    print(f"[razr-pack] planned {ntensors} tensors: data_off={data_off}, "
          f"bank0={b0_bytes/1048576:.2f} MiB (resident_dense={(b0_bytes - emb_bytes)/(1024**3):.3f} GiB), "
          f"bank1_experts={b1_bytes/(1024**3):.3f} GiB, "
          f"total={(data_off + b0_bytes + b1_bytes)/(1024**3):.3f} GiB")

    JOB_FMT = "<64s6I3Q2I3Q2I"
    assert struct.calcsize(JOB_FMT) == 152

    Path(args.out_linfer).parent.mkdir(parents=True, exist_ok=True)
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

        subprocess.run([str(bin_path), args.basalt, str(jobs_path), args.out_linfer,
                        str(data_off), str(b0_bytes), str(b1_bytes), str(args.threads)], check=True)

    print(f"[razr-pack] ALL DONE in {time.time() - t0:.2f}s -> {args.out_linfer}")


if __name__ == "__main__":
    main()
