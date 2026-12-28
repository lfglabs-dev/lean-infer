#!/usr/bin/env python3
"""
Pack a DFlash2DraftModel BF16 safetensors checkpoint (raw or Heretic-v3 distilled,
with optional WiSE-FT backbone interpolation) into a CRC32-signed .linfer v2 sidecar
(FourOverSix calibrated nvfp4Tile on q/o/gate/up/down + HQ8 on fc/k/v/conv_proj/sel_proj
+ BF16 codebooks + F32 norms/conv_bases).
"""
from __future__ import annotations
import argparse
import ctypes
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

C_PACKER = r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_crc_tbl[256];
static float g_ue4m3_val[127];

__attribute__((constructor))
static void init_tbl(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        g_crc_tbl[i] = c;
    }
    for (uint32_t b = 0; b < 127; ++b) {
        uint32_t e = (b >> 3) & 15u, m = b & 7u;
        g_ue4m3_val[b] = e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9);
    }
}

uint32_t crc32_bytes(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = (c >> 8) ^ g_crc_tbl[(c ^ p[i]) & 0xFFu];
    return c ^ 0xFFFFFFFFu;
}

static inline uint16_t f32_to_fp16(float x) {
    uint32_t f; memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int exp = (int)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int sh = 14 - exp;
        uint32_t hb = 1u << (sh - 1), rem = mant & ((1u << sh) - 1u), q = mant >> sh;
        if (rem > hb || (rem == hb && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    } else if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t rem = mant & 0x1FFFu, q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) { q = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | q);
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0u) {
        if (m == 0u) f = s;
        else { e = 1u; while ((m & 0x400u) == 0u) { m <<= 1; e--; } m &= 0x3FFu; f = s | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31u) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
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

typedef struct {
    const float *src;
    uint8_t *dst;
    int rows, cols, fmt;
    int next_rt;
    pthread_mutex_t mu;
} PackCtx;

static void pack_hq8_tile(const float *src, int cols, int r0, int c0, uint8_t *tile) {
    for (int r = 0; r < 64; ++r) {
        const float *v = src + (size_t)(r0 + r) * cols + c0;
        float vmin = 0.f, vmax = 0.f;
        for (int i = 0; i < 64; ++i) {
            if (v[i] < vmin) vmin = v[i];
            if (v[i] > vmax) vmax = v[i];
        }
        float s_lo = -vmin / 128.f, s_hi = vmax / 127.f;
        uint16_t sh = f32_to_fp16(s_lo > s_hi ? s_lo : s_hi);
        float sc = fp16_to_f32(sh), inv = sc > 0.f ? 1.f / sc : 0.f;
        uint8_t u[64], *gp = tile + r * 64;
        for (int i = 0; i < 64; ++i) {
            int q = sc > 0.f ? (int)lrintf(v[i] * inv + 128.f) : 128;
            if (q < 0) q = 0; else if (q > 255) q = 255;
            u[i] = (uint8_t)q;
        }
        memset(gp, 0, 64);
        for (int p = 0; p < 8; ++p)
            for (int j = 0; j < 8; ++j) {
                uint8_t b = 0;
                for (int k = 0; k < 8; ++k) b |= (uint8_t)(((u[8 * j + k] >> p) & 1u) << k);
                gp[8 * p + j] = b;
            }
        memcpy(tile + 4096 + 2 * r, &sh, 2);
    }
}

// FourOverSix MSE-optimal nvfp4Tile 64x64 super-tile packer (2432 bytes)
static void pack_nvfp4_tile(const float *src, int cols, int r0, int c0, uint8_t *tile) {
    memset(tile, 0, 2432);
    for (int qr = 0; qr < 16; ++qr) {
        float qmax = 0.f;
        for (int dr = 0; dr < 4; ++dr) {
            const float *v = src + (size_t)(r0 + 4 * qr + dr) * cols + c0;
            for (int i = 0; i < 64; ++i) {
                float a = fabsf(v[i]);
                if (a > qmax) qmax = a;
            }
        }
        float s2 = qmax > 0.f ? (qmax / (6.f * 448.f)) : 1.f;
        memcpy(tile + 2304 + 4 * qr, &s2, 4);
        float inv_s2 = qmax > 0.f ? (1.f / s2) : 0.f;

        for (int dr = 0; dr < 4; ++dr) {
            int r = 4 * qr + dr;
            const float *v = src + (size_t)(r0 + r) * cols + c0;
            for (int blk = 0; blk < 4; ++blk) {
                const float *bv = v + 16 * blk;
                float bmax = 0.f;
                for (int i = 0; i < 16; ++i) {
                    float a = fabsf(bv[i]);
                    if (a > bmax) bmax = a;
                }
                // FourOverSix search over max in {6.0, 4.0} +/- 1 UE4M3 step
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
                tile[2048 + r * 4 + blk] = best_sf;
                float eff = s2 * g_ue4m3_val[best_sf];
                float inv_eff = eff > 0.f ? (1.f / eff) : 0.f;
                uint8_t *np = tile + r * 32 + blk * 8;
                for (int j = 0; j < 8; ++j) {
                    uint8_t c0n = quant_e2m1(bv[2 * j] * inv_eff);
                    uint8_t c1n = quant_e2m1(bv[2 * j + 1] * inv_eff);
                    np[j] = (uint8_t)((c0n & 15u) | ((c1n & 15u) << 4));
                }
            }
        }
    }
}

static void *worker_fn(void *arg) {
    PackCtx *ctx = (PackCtx *)arg;
    int rtiles = ctx->rows / 64, ctiles = ctx->cols / 64;
    size_t tby = ctx->fmt == 7 ? 2432 : 4224;
    for (;;) {
        int rt;
        pthread_mutex_lock(&ctx->mu); rt = ctx->next_rt++; pthread_mutex_unlock(&ctx->mu);
        if (rt >= rtiles) break;
        for (int ct = 0; ct < ctiles; ++ct) {
            uint8_t *dst = ctx->dst + ((size_t)rt * ctiles + ct) * tby;
            if (ctx->fmt == 7) pack_nvfp4_tile(ctx->src, ctx->cols, rt * 64, ct * 64, dst);
            else pack_hq8_tile(ctx->src, ctx->cols, rt * 64, ct * 64, dst);
        }
    }
    return NULL;
}

void pack_matrix_mt(const float *src, int rows, int cols, int fmt, uint8_t *dst) {
    PackCtx ctx = { src, dst, rows, cols, fmt, 0, PTHREAD_MUTEX_INITIALIZER };
    pthread_t th[8];
    for (int i = 0; i < 8; ++i) pthread_create(&th[i], NULL, worker_fn, &ctx);
    for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);
}
"""

FMT_HQ8   = 3
FMT_BF16  = 4
FMT_F32   = 6
FMT_NVFP4 = 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distilled", required=True)
    ap.add_argument("--raw", default="")
    ap.add_argument("--wise-alpha", type=float, default=0.5,
                    help="WiSE-FT backbone weight on distilled (1.0=pure distilled, 0.5=50/50 backbone + 100% distilled fc/norms/selector)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    so_path = "/tmp/libpack_dflash2.so"
    with tempfile.NamedTemporaryFile(suffix=".c", mode="w") as cf:
        cf.write(C_PACKER)
        cf.flush()
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-pthread", cf.name, "-lm", "-o", so_path], check=True)
    lib = ctypes.CDLL(so_path)
    lib.pack_matrix_mt.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    lib.crc32_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    lib.crc32_bytes.restype = ctypes.c_uint32

    dist = load_file(args.distilled)
    raw = load_file(args.raw) if args.raw and Path(args.raw).exists() else None
    alpha = args.wise_alpha

    def get_f32(key: str, is_adapter: bool = False) -> torch.Tensor:
        td = dist[key].float()
        if raw is not None and not is_adapter and alpha < 1.0 and key in raw:
            tr = raw[key].float()
            td = alpha * td + (1.0 - alpha) * tr
        return td.contiguous()

    records = []  # (name, layer, fmt, had, rows, cols, payload_bytes)

    def add_f32(name: str, layer: int, t: torch.Tensor):
        flat = t.reshape(-1).float().contiguous()
        raw_b = bytes(ctypes.string_at(flat.data_ptr(), flat.numel() * 4))
        pad = (-len(raw_b)) % 128
        if pad:
            raw_b += b"\x00" * pad
        r = 1 if t.ndim == 1 else t.shape[0]
        c = t.numel() // r
        records.append((name, layer, FMT_F32, 0, r, c, raw_b))

    def add_bf16(name: str, layer: int, t: torch.Tensor):
        tb = t.bfloat16().contiguous()
        raw_b = bytes(ctypes.string_at(tb.data_ptr(), tb.numel() * 2))
        pad = (-len(raw_b)) % 128
        if pad:
            raw_b += b"\x00" * pad
        records.append((name, layer, FMT_BF16, 0, tb.shape[0], tb.shape[1], raw_b))

    def add_tiled(name: str, layer: int, fmt: int, t: torch.Tensor):
        rows, cols = t.shape
        assert rows % 64 == 0 and cols % 64 == 0, f"{name}: {t.shape}"
        ntiles = (rows // 64) * (cols // 64)
        tby = 2432 if fmt == FMT_NVFP4 else 4224
        buf = bytearray(ntiles * tby)
        c_buf = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        tf = t.float().contiguous()
        lib.pack_matrix_mt(
            ctypes.cast(tf.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            rows, cols, fmt, c_buf
        )
        records.append((name, layer, fmt, 0, rows, cols, bytes(buf)))

    # Global adapter & selector tensors (keep 100% distilled alignment!)
    add_tiled("df.fc", 0, FMT_HQ8, get_f32("fc.weight", is_adapter=True))
    add_f32("df.hidden_norm", 0, get_f32("hidden_norm.weight", is_adapter=True))
    add_f32("df.norm", 4, get_f32("norm.weight", is_adapter=True))
    add_tiled("df.sel_proj", 4, FMT_HQ8, get_f32("candidate_selector.hidden_projection.weight", is_adapter=True))
    add_bf16("df.pred_cb", 4, dist["candidate_selector.predecessor_codebook"])
    add_bf16("df.succ_cb", 4, dist["candidate_selector.successor_codebook"])

    for l in range(5):
        p = f"layers.{l}."
        add_f32(f"df.{l}.in_norm", l, get_f32(p + "input_layernorm.weight"))
        add_f32(f"df.{l}.post_norm", l, get_f32(p + "post_attention_layernorm.weight"))
        add_f32(f"df.{l}.qn", l, get_f32(p + "self_attn.q_norm.weight"))
        add_f32(f"df.{l}.kn", l, get_f32(p + "self_attn.k_norm.weight"))
        add_f32(f"df.{l}.ac_base", l, get_f32(p + "attention_conv.base_kernel").reshape(4, 2048))
        add_f32(f"df.{l}.mc_base", l, get_f32(p + "mlp_conv.base_kernel").reshape(4, 2048))
        add_tiled(f"df.{l}.ac_proj", l, FMT_HQ8, get_f32(p + "attention_conv.kernel_projection.weight"))
        add_tiled(f"df.{l}.mc_proj", l, FMT_HQ8, get_f32(p + "mlp_conv.kernel_projection.weight"))
        add_tiled(f"df.{l}.k", l, FMT_HQ8, get_f32(p + "self_attn.k_proj.weight"))
        add_tiled(f"df.{l}.v", l, FMT_HQ8, get_f32(p + "self_attn.v_proj.weight"))
        add_tiled(f"df.{l}.q", l, FMT_NVFP4, get_f32(p + "self_attn.q_proj.weight"))
        add_tiled(f"df.{l}.o", l, FMT_NVFP4, get_f32(p + "self_attn.o_proj.weight"))
        add_tiled(f"df.{l}.gate", l, FMT_NVFP4, get_f32(p + "mlp.gate_proj.weight"))
        add_tiled(f"df.{l}.up", l, FMT_NVFP4, get_f32(p + "mlp.up_proj.weight"))
        add_tiled(f"df.{l}.down", l, FMT_NVFP4, get_f32(p + "mlp.down_proj.weight"))

    nt = len(records)
    dir_raw = 64 + 32 + nt * 128
    data_off = ((dir_raw + 4095) // 4096) * 4096
    b0_cur = 0
    placed = []
    for (name, layer, fmt, had, rows, cols, pay) in records:
        c_pay = (ctypes.c_uint8 * len(pay)).from_buffer_copy(pay)
        crc = int(lib.crc32_bytes(c_pay, len(pay)))
        placed.append((name, layer, fmt, had, rows, cols, b0_cur, len(pay), crc, pay))
        b0_cur += len(pay)
    b0_bytes = ((b0_cur + 4095) // 4096) * 4096

    dir_buf = bytearray(data_off)
    struct.pack_into("<IIIIIIQ", dir_buf, 0, 0x4E41454C, 0x52464E49, 2, 0, 1, nt, data_off)
    struct.pack_into("<IIIIQQ", dir_buf, 64, 0, 0, 0, 4, data_off, b0_bytes)
    for i, (name, layer, fmt, had, rows, cols, inoff, blen, crc, _) in enumerate(placed):
        off = 96 + i * 128
        nb = name.encode("ascii")
        dir_buf[off : off + len(nb)] = nb
        struct.pack_into("<IHHI3IQQI", dir_buf, off + 64, layer, fmt, 0, had, rows, cols, 0, inoff, blen, crc)

    dir_end = 96 + nt * 128
    c_hdr = (ctypes.c_uint8 * 56).from_buffer(dir_buf)
    hdr_crc = int(lib.crc32_bytes(c_hdr, 56))
    c_dir = (ctypes.c_uint8 * (dir_end - 64)).from_buffer(dir_buf, 64)
    dir_crc = int(lib.crc32_bytes(c_dir, dir_end - 64))
    struct.pack_into("<II", dir_buf, 56, hdr_crc, dir_crc)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(dir_buf)
        for (_, _, _, _, _, _, _, _, _, pay) in placed:
            f.write(pay)
        if b0_bytes > b0_cur:
            f.write(b"\x00" * (b0_bytes - b0_cur))

    print(f"[pack_dflash2] wrote {nt} tensors -> {out_p} ({(data_off + b0_bytes)/1048576:.2f} MiB total, "
          f"active transformer+fc={(b0_cur - 2*248320*256*2)/1048576:.2f} MiB) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
