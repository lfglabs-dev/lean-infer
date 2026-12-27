#!/usr/bin/env python3
"""
Pack BOTH `Qwen/Qwen3-Embedding-0.6B` (28L, H=1024, I=3072, GQA 16/8, head_dim=128)
and `tomaarsen/Qwen3-Reranker-0.6B-seq-cls` (28L + `score.weight` [1, 1024]) plus their
shared 151,669-token BPE vocabulary/merges into a single deterministic `LTEI` v1 container
(`qwen3-tei-0.6b.ltei`, < 505 MiB GPU weights so combined resident VRAM stays < 0.9 GiB).

Container format (`LTEI` v1):
  - Header (128 bytes):
      magic         : 4B  = b"LTEI"
      version       : u32 = 1
      flags         : u32 = 1 (bit 0 = dual Embedding + Reranker present)
      num_records   : u32
      num_layers    : u32 = 28
      hidden_size   : u32 = 1024
      inter_size    : u32 = 3072
      vocab_size    : u32 = 151669
      gpu_bytes     : u64
      host_offset   : u64
      host_bytes    : u64
      gpu_crc32     : u32
      host_crc32    : u32
      dir_crc32     : u32
      reserved      : 52B (zeros)
      header_crc32  : u32 (CRC32 of bytes 0..123)
  - Directory (`num_records * 96` bytes, padded to 4096B):
      `<56sHHIIQQI4x` (name, fmt, is_gpu, rows, cols, offset, bytes, crc32)
  - GPU blob (4096B-aligned, 256B internal alignment):
      All 28L linear projections of both models in H_64 FourOverSix `nvfp4Tile` (fmt=8),
      plus F32 norms (`in_norm`, `post_norm`, `sa.qn`, `sa.kn`, `norm`) and `r.score` (`[1024]` F32).
  - Host blob (4096B-aligned, 256B internal alignment):
      `e.embed.q` (`[151669, 1024]` INT8), `e.embed.sc` (`[151669]` F32),
      `r.embed.q` (`[151669, 1024]` INT8), `r.embed.sc` (`[151669]` F32),
      `host.bpe`  (256 single-byte base IDs + 151,387 (left, right, merged) u32 triples + added_tokens).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

C_PACKER_SRC = r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

static const float k_e2m1_pos[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float ue4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 0) return ldexpf((float)m, -9);
    if (e == 15 && m == 7) return 448.0f;
    return ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}

static inline uint8_t f32_to_ue4m3(float x) {
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7Eu;
    uint8_t best = 0;
    float best_err = 1e30f;
    int exp_hint;
    frexpf(x, &exp_hint);
    int e_center = exp_hint + 6;
    int e_lo = e_center - 2; if (e_lo < 0) e_lo = 0;
    int e_hi = e_center + 2; if (e_hi > 15) e_hi = 15;
    for (int e = e_lo; e <= e_hi; ++e) {
        for (int m = 0; m < 8; ++m) {
            if (e == 15 && m == 7) continue;
            uint8_t c = (uint8_t)((e << 3) | m);
            float v = ue4m3_to_f32(c);
            float err = fabsf(v - x);
            if (err < best_err) { best_err = err; best = c; }
        }
    }
    return best;
}

static inline uint8_t quant_e2m1(float x, float inv_s) {
    float v = x * inv_s;
    uint8_t sign = 0;
    if (v < 0.f) { sign = 8u; v = -v; }
    uint8_t best = 0;
    if (v >= 5.0f) best = 7;
    else if (v >= 3.5f) best = 6;
    else if (v >= 2.5f) best = 5;
    else if (v >= 1.75f) best = 4;
    else if (v >= 1.25f) best = 3;
    else if (v >= 0.75f) best = 2;
    else if (v >= 0.25f) best = 1;
    else best = 0;
    return sign | best;
}

static inline void fwht64_inplace(float *v) {
    for (int h = 1; h < 64; h <<= 1) {
        for (int i = 0; i < 64; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                float x = v[j], y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
}

typedef struct {
    const float *mat_f32;
    uint8_t *out;
    uint32_t R, C, c_tiles;
    int had64;
    uint32_t rt_begin, rt_end;
} PackSlice;

static void *pack_slice_fn(void *arg) {
    PackSlice *s = (PackSlice *)arg;
    const uint32_t R = s->R, C = s->C, c_tiles = s->c_tiles;
    float tile[64][64];

    for (uint32_t rt = s->rt_begin; rt < s->rt_end; ++rt) {
        uint32_t r0 = rt * 64u;
        for (uint32_t ct = 0; ct < c_tiles; ++ct) {
            uint32_t c0 = ct * 64u;
            for (uint32_t r = 0; r < 64u; ++r) {
                if (r0 + r < R) {
                    const float *src = s->mat_f32 + (size_t)(r0 + r) * C + c0;
                    uint32_t lim = (c0 + 64u <= C) ? 64u : (C - c0);
                    memcpy(tile[r], src, lim * sizeof(float));
                    for (uint32_t c = lim; c < 64u; ++c) tile[r][c] = 0.f;
                } else {
                    memset(tile[r], 0, sizeof(tile[r]));
                }
                if (s->had64) fwht64_inplace(tile[r]);
            }

            uint8_t *dst = s->out + ((size_t)rt * c_tiles + ct) * 2432u;
            uint8_t *nib_dst = dst;
            uint8_t *ms_dst  = dst + 2048u;
            float   *s2_dst  = (float *)(dst + 2304u);

            for (uint32_t q = 0; q < 16u; ++q) {
                uint32_t qr0 = q * 4u;
                float amax = 0.f;
                for (uint32_t dr = 0; dr < 4u; ++dr)
                    for (uint32_t c = 0; c < 64u; ++c) {
                        float a = fabsf(tile[qr0 + dr][c]);
                        if (a > amax) amax = a;
                    }
                float s2 = amax / (6.0f * 448.0f);
                if (!(s2 > 0.f)) s2 = 1e-30f;
                s2_dst[q] = s2;
                float inv_s2 = 1.0f / s2;

                for (uint32_t dr = 0; dr < 4u; ++dr) {
                    uint32_t r = qr0 + dr;
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const float *blk = &tile[r][b * 16u];
                        float bmax = 0.f;
                        for (uint32_t k = 0; k < 16u; ++k) {
                            float a = fabsf(blk[k]);
                            if (a > bmax) bmax = a;
                        }
                        uint8_t ms6 = f32_to_ue4m3((bmax * inv_s2) / 6.0f);
                        uint8_t ms4 = f32_to_ue4m3((bmax * inv_s2) / 4.0f);
                        uint8_t cands[2] = {ms6, ms4};
                        uint8_t best_ms = ms6;
                        float best_mse = 1e38f;
                        for (int ci = 0; ci < 2; ++ci) {
                            uint8_t cms = cands[ci];
                            float sc = s2 * ue4m3_to_f32(cms);
                            if (!(sc > 0.f)) {
                                if (bmax == 0.f) { best_ms = 0; best_mse = 0.f; break; }
                                continue;
                            }
                            float inv_sc = 1.0f / sc;
                            float mse = 0.f;
                            for (uint32_t k = 0; k < 16u; ++k) {
                                uint8_t qn = quant_e2m1(blk[k], inv_sc);
                                float dq = ((qn & 8u) ? -1.f : 1.f) * k_e2m1_pos[qn & 7u] * sc;
                                float d = blk[k] - dq;
                                mse += d * d;
                            }
                            if (mse < best_mse) { best_mse = mse; best_ms = cms; }
                        }
                        ms_dst[r * 4u + b] = best_ms;
                        float sc = s2 * ue4m3_to_f32(best_ms);
                        float inv_sc = (sc > 0.f) ? (1.0f / sc) : 0.f;
                        uint8_t *nb = nib_dst + r * 32u + b * 8u;
                        for (uint32_t k = 0; k < 8u; ++k) {
                            uint8_t lo = quant_e2m1(blk[2u * k], inv_sc);
                            uint8_t hi = quant_e2m1(blk[2u * k + 1u], inv_sc);
                            nb[k] = (uint8_t)(lo | (hi << 4));
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

void pack_f32_nvfp4(const float *mat_f32, uint32_t R, uint32_t C, int had64, uint8_t *out) {
    uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
    uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
    memset(out, 0, (size_t)r_tiles * c_tiles * 2432u);
    uint32_t nth = r_tiles < 16u ? r_tiles : 16u;
    if (nth <= 1u) {
        PackSlice s = { mat_f32, out, R, C, c_tiles, had64, 0u, r_tiles };
        pack_slice_fn(&s);
        return;
    }
    pthread_t th[16];
    PackSlice sl[16];
    for (uint32_t t = 0; t < nth; ++t) {
        uint32_t b = (r_tiles * t) / nth;
        uint32_t e = (r_tiles * (t + 1u)) / nth;
        sl[t] = (PackSlice){ mat_f32, out, R, C, c_tiles, had64, b, e };
        pthread_create(&th[t], NULL, pack_slice_fn, &sl[t]);
    }
    for (uint32_t t = 0; t < nth; ++t) pthread_join(th[t], NULL);
}

typedef struct {
    const float *mat_f32;
    int8_t *out_q;
    float *out_sc;
    uint32_t R, C, r_begin, r_end;
} QuantI8Slice;

static void *quant_i8_fn(void *arg) {
    QuantI8Slice *s = (QuantI8Slice *)arg;
    uint32_t C = s->C;
    for (uint32_t r = s->r_begin; r < s->r_end; ++r) {
        const float *src = s->mat_f32 + (size_t)r * C;
        int8_t *dst = s->out_q + (size_t)r * C;
        float mx = 0.f;
        for (uint32_t c = 0; c < C; ++c) {
            float a = fabsf(src[c]);
            if (a > mx) mx = a;
        }
        float sc = mx > 0.f ? (mx / 127.f) : 0.f;
        float isc = sc > 0.f ? (1.f / sc) : 0.f;
        s->out_sc[r] = sc;
        for (uint32_t c = 0; c < C; ++c) {
            float q = rintf(src[c] * isc);
            if (q < -127.f) q = -127.f;
            if (q > 127.f) q = 127.f;
            dst[c] = (int8_t)(int)q;
        }
    }
    return NULL;
}

void quant_f32_row_i8(const float *mat_f32, uint32_t R, uint32_t C, int8_t *out_q, float *out_sc) {
    pthread_t th[16];
    QuantI8Slice sl[16];
    for (uint32_t t = 0; t < 16u; ++t) {
        uint32_t b = (R * t) / 16u;
        uint32_t e = (R * (t + 1u)) / 16u;
        sl[t] = (QuantI8Slice){ mat_f32, out_q, out_sc, R, C, b, e };
        pthread_create(&th[t], NULL, quant_i8_fn, &sl[t]);
    }
    for (uint32_t t = 0; t < 16u; ++t) pthread_join(th[t], NULL);
}

typedef struct {
    const float *mat_f32;
    uint8_t *out_tiles;
    uint32_t R, C, c_tiles;
    int had64;
    uint32_t rt_begin, rt_end;
} PackI8TileSlice;

static void *pack_i8_tile_fn(void *arg) {
    PackI8TileSlice *s = (PackI8TileSlice *)arg;
    const float *mat = s->mat_f32;
    uint32_t R = s->R, C = s->C, c_tiles = s->c_tiles;
    float row64[64];
    uint8_t q64[64];
    for (uint32_t rt = s->rt_begin; rt < s->rt_end; ++rt) {
        for (uint32_t ct = 0; ct < c_tiles; ++ct) {
            uint8_t *dst = s->out_tiles + ((size_t)rt * c_tiles + ct) * 4352u;
            float *ws_dst = (float *)(dst + 4096u);
            for (uint32_t r = 0; r < 64u; ++r) {
                uint32_t gr = rt * 64u + r;
                if (gr < R) {
                    const float *src = mat + (size_t)gr * C + (size_t)ct * 64u;
                    uint32_t rem = (ct * 64u < C) ? (C - ct * 64u) : 0u;
                    uint32_t cnt = rem < 64u ? rem : 64u;
                    memcpy(row64, src, cnt * sizeof(float));
                    if (cnt < 64u) memset(row64 + cnt, 0, (64u - cnt) * sizeof(float));
                    if (s->had64) fwht64_inplace(row64);
                } else {
                    memset(row64, 0, sizeof(row64));
                }
                float amax = 0.f;
                for (uint32_t c = 0; c < 64u; ++c) {
                    float a = fabsf(row64[c]);
                    if (a > amax) amax = a;
                }
                float ws = amax > 0.f ? (amax / 127.f) : 0.f;
                float inv = ws > 0.f ? (1.f / ws) : 0.f;
                ws_dst[r] = ws;
                for (uint32_t c = 0; c < 64u; ++c) {
                    float q = rintf(row64[c] * inv);
                    if (q < -127.f) q = -127.f;
                    if (q > 127.f) q = 127.f;
                    q64[c] = (uint8_t)(int8_t)(int)q;
                }
                for (uint32_t blk = 0; blk < 4u; ++blk) {
                    uint32_t *wp = (uint32_t *)(dst + (size_t)blk * 1024u + (size_t)r * 16u);
                    for (uint32_t sub = 0; sub < 4u; ++sub) {
                        uint32_t lane = blk * 4u + sub;
                        uint32_t tt = lane >> 1, o = lane & 1u;
                        wp[sub] = ((uint32_t)q64[8u * tt + 0u + o])
                                | ((uint32_t)q64[8u * tt + 2u + o] << 8)
                                | ((uint32_t)q64[8u * tt + 4u + o] << 16)
                                | ((uint32_t)q64[8u * tt + 6u + o] << 24);
                    }
                }
            }
        }
    }
    return NULL;
}

void pack_f32_i8_tile(const float *mat_f32, uint32_t R, uint32_t C, int had64, uint8_t *out) {
    uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
    uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
    memset(out, 0, (size_t)r_tiles * c_tiles * 4352u);
    uint32_t nth = r_tiles < 16u ? r_tiles : 16u;
    pthread_t th[16];
    PackI8TileSlice sl[16];
    for (uint32_t t = 0; t < nth; ++t) {
        uint32_t b = (r_tiles * t) / nth;
        uint32_t e = (r_tiles * (t + 1u)) / nth;
        sl[t] = (PackI8TileSlice){ mat_f32, out, R, C, c_tiles, had64, b, e };
        pthread_create(&th[t], NULL, pack_i8_tile_fn, &sl[t]);
    }
    for (uint32_t t = 0; t < nth; ++t) pthread_join(th[t], NULL);
}
"""

FMT_F32 = 1
FMT_I8 = 4
FMT_NVFP4_HAD64 = 8
FMT_RAW = 9
FMT_I8_HAD64 = 10


def build_gpt2_byte_encoder() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def compile_packer() -> ctypes.CDLL:
    td = tempfile.mkdtemp(prefix="linfer_pack_tei_")
    c_path = Path(td) / "pack_tei.c"
    so_path = Path(td) / "pack_tei.so"
    c_path.write_text(C_PACKER_SRC, encoding="utf-8")
    subprocess.check_call(
        ["clang", "-O3", "-march=native", "-fPIC", "-shared", str(c_path), "-lm", "-lpthread", "-o", str(so_path)]
    )
    lib = ctypes.CDLL(str(so_path))
    lib.pack_f32_nvfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.pack_f32_i8_tile.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.quant_f32_row_i8.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
    ]
    return lib


def pack_bpe_blob(tok_json_path: Path) -> bytes:
    """
    Binary `host.bpe` format:
      u32 magic        = 0x31455042 ("BPE1")
      u32 n_merges     = 151387
      u32 n_specials   = 26
      u32 reserved     = 0
      u32 byte_to_id[256]
      u32 merges[n_merges * 3]  (left_id, right_id, merged_id)
      specials[n_specials]: (u32 id, u32 byte_len, utf8_bytes[byte_len])
    """
    tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added = tj["added_tokens"]
    benc = build_gpt2_byte_encoder()

    byte_to_id = np.zeros(256, dtype=np.uint32)
    for b in range(256):
        ch = benc[b]
        assert ch in vocab, f"missing byte {b} ({ch!r}) in vocab"
        byte_to_id[b] = vocab[ch]

    n_merges = len(merges)
    merge_triples = np.zeros((n_merges, 3), dtype=np.uint32)
    for i, pair in enumerate(merges):
        if isinstance(pair, list):
            a, b = pair[0], pair[1]
        else:
            a, b = pair.split(" ", 1)
        lid = vocab[a]
        rid = vocab[b]
        mid = vocab[a + b]
        merge_triples[i, 0] = lid
        merge_triples[i, 1] = rid
        merge_triples[i, 2] = mid

    # Sort specials longest-first so prefix matching prefers longer tokens if any share a prefix
    added_sorted = sorted(added, key=lambda x: (-len(x["content"].encode("utf-8")), x["id"]))
    spec_buf = bytearray()
    for x in added_sorted:
        raw_s = x["content"].encode("utf-8")
        spec_buf.extend(struct.pack("<II", int(x["id"]), len(raw_s)))
        spec_buf.extend(raw_s)

    hdr = struct.pack("<IIII", 0x31455042, n_merges, len(added_sorted), 0)
    return hdr + byte_to_id.tobytes() + merge_triples.tobytes() + bytes(spec_buf)


def pack_tei(emb_dir: Path, rerank_dir: Path, out_path: Path) -> None:
    t0 = time.time()
    lib = compile_packer()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[tuple[str, int, int, int, int, bytes]] = []

    def add_rec(name: str, fmt: int, rows: int, cols: int, data: bytes, is_gpu: bool) -> None:
        assert len(name.encode("utf-8")) < 56, f"record name too long: {name}"
        records.append((name, fmt, 1 if is_gpu else 0, rows, cols, data))

    def add_f32_gpu(name: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.float32).contiguous().numpy()
        rows = arr.shape[0] if arr.ndim >= 1 else 1
        cols = arr.shape[1] if arr.ndim >= 2 else 1
        if arr.ndim == 1:
            rows, cols = 1, arr.shape[0]
        add_rec(name, FMT_F32, int(rows), int(cols), arr.tobytes(), True)

    def add_had64_nvfp4_gpu(name: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.float32).contiguous()
        assert arr.ndim == 2
        R, C = int(arr.shape[0]), int(arr.shape[1])
        pr = (R + 63) & ~63
        pc = (C + 63) & ~63
        out = np.empty((pr // 64) * (pc // 64) * 2432, dtype=np.uint8)
        lib.pack_f32_nvfp4(arr.data_ptr(), R, C, 1, out.ctypes.data)
        add_rec(name, FMT_NVFP4_HAD64, R, C, out.tobytes(), True)

    def add_had64_i8_gpu(name: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.float32).contiguous()
        assert arr.ndim == 2
        R, C = int(arr.shape[0]), int(arr.shape[1])
        pr = (R + 63) & ~63
        pc = (C + 63) & ~63
        out = np.empty((pr // 64) * (pc // 64) * 4352, dtype=np.uint8)
        lib.pack_f32_i8_tile(arr.data_ptr(), R, C, 1, out.ctypes.data)
        add_rec(name, FMT_I8_HAD64, R, C, out.tobytes(), True)

    def add_host_embed(prefix: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.float32).contiguous()
        R, C = int(arr.shape[0]), int(arr.shape[1])
        q = np.empty((R, C), dtype=np.int8)
        sc = np.empty(R, dtype=np.float32)
        lib.quant_f32_row_i8(arr.data_ptr(), R, C, q.ctypes.data, sc.ctypes.data)
        add_rec(f"{prefix}.embed.q", FMT_I8, R, C, q.tobytes(), False)
        add_rec(f"{prefix}.embed.sc", FMT_F32, 1, R, sc.tobytes(), False)

    def pack_backbone(st_path: Path, prefix: str, key_prefix: str, has_score: bool, mode: str) -> None:
        print(f"[pack_ltei] packing {prefix} from {st_path} (mode={mode})...")
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            add_host_embed(prefix, f.get_tensor(f"{key_prefix}embed_tokens.weight"))
            add_f32_gpu(f"{prefix}.norm", f.get_tensor(f"{key_prefix}norm.weight"))
            if has_score:
                add_f32_gpu(f"{prefix}.score", f.get_tensor("score.weight").reshape(-1))
            for l in range(28):
                lp = f"{key_prefix}layers.{l}."
                add_f32_gpu(f"{prefix}.l.{l}.in_norm", f.get_tensor(lp + "input_layernorm.weight"))
                add_f32_gpu(f"{prefix}.l.{l}.post_norm", f.get_tensor(lp + "post_attention_layernorm.weight"))
                add_f32_gpu(f"{prefix}.l.{l}.sa.qn", f.get_tensor(lp + "self_attn.q_norm.weight"))
                add_f32_gpu(f"{prefix}.l.{l}.sa.kn", f.get_tensor(lp + "self_attn.k_norm.weight"))
                if mode == "embed":
                    add_qk = add_had64_i8_gpu
                    add_vo_down = add_had64_i8_gpu
                    add_gu = add_had64_i8_gpu if (l == 0 or l == 27) else add_had64_nvfp4_gpu
                else:
                    add_qk = add_had64_nvfp4_gpu
                    add_vo_down = add_had64_i8_gpu if True else add_had64_nvfp4_gpu
                    add_gu = add_had64_nvfp4_gpu
                add_qk(f"{prefix}.l.{l}.sa.q", f.get_tensor(lp + "self_attn.q_proj.weight"))
                add_qk(f"{prefix}.l.{l}.sa.k", f.get_tensor(lp + "self_attn.k_proj.weight"))
                add_vo_down(f"{prefix}.l.{l}.sa.v", f.get_tensor(lp + "self_attn.v_proj.weight"))
                (add_had64_i8_gpu if (mode == "embed" or l < 4 or l >= 24) else add_had64_nvfp4_gpu)(
                    f"{prefix}.l.{l}.sa.o", f.get_tensor(lp + "self_attn.o_proj.weight")
                )
                add_gu(f"{prefix}.l.{l}.mlp.gate", f.get_tensor(lp + "mlp.gate_proj.weight"))
                add_gu(f"{prefix}.l.{l}.mlp.up", f.get_tensor(lp + "mlp.up_proj.weight"))
                add_vo_down(f"{prefix}.l.{l}.mlp.down", f.get_tensor(lp + "mlp.down_proj.weight"))

    pack_backbone(emb_dir / "model.safetensors", "e", "", False, "embed")
    pack_backbone(rerank_dir / "model.safetensors", "r", "model.", True, "rerank")

    bpe_blob = pack_bpe_blob(rerank_dir / "tokenizer.json")
    add_rec("host.bpe", FMT_RAW, 1, len(bpe_blob), bpe_blob, False)

    n_rec = len(records)
    dir_end = 128 + n_rec * 96
    data_base = (dir_end + 4095) & ~4095

    gpu_payload = bytearray()
    host_payload = bytearray()
    rec_entries: list[bytes] = []

    for name, fmt, is_gpu, rows, cols, blob in records:
        target = gpu_payload if is_gpu else host_payload
        if len(target) & 255:
            target.extend(b"\x00" * (256 - (len(target) & 255)))
        off = len(target)
        target.extend(blob)
        crc = zlib.crc32(blob) & 0xFFFFFFFF
        nb = name.encode("utf-8")
        nb_pad = nb + b"\x00" * (56 - len(nb))
        entry = struct.pack("<56sHHIIQQI8x", nb_pad, fmt, is_gpu, rows, cols, off, len(blob), crc)
        assert len(entry) == 96
        rec_entries.append(entry)

    gpu_bytes = len(gpu_payload)
    gpu_pad = ((gpu_bytes + 4095) & ~4095) - gpu_bytes
    host_offset = data_base + gpu_bytes + gpu_pad
    host_bytes = len(host_payload)

    rec_blob = b"".join(rec_entries)
    dir_crc = zlib.crc32(rec_blob) & 0xFFFFFFFF
    gpu_crc = zlib.crc32(gpu_payload) & 0xFFFFFFFF
    host_crc = zlib.crc32(host_payload) & 0xFFFFFFFF

    hdr_wo_crc = struct.pack(
        "<4sIIIIIIIQQQIII56s",
        b"LTEI",
        1,
        1,
        n_rec,
        28,
        1024,
        3072,
        151669,
        gpu_bytes,
        host_offset,
        host_bytes,
        gpu_crc,
        host_crc,
        dir_crc,
        b"\x00" * 56,
    )
    assert len(hdr_wo_crc) == 124
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    header = hdr_wo_crc + struct.pack("<I", hdr_crc)

    tmp_out = out_path.with_suffix(".ltei.tmp")
    with tmp_out.open("wb") as wf:
        wf.write(header)
        wf.write(rec_blob)
        wf.write(b"\x00" * (data_base - (128 + len(rec_blob))))
        wf.write(gpu_payload)
        if gpu_pad:
            wf.write(b"\x00" * gpu_pad)
        wf.write(host_payload)
    tmp_out.replace(out_path)

    dt = time.time() - t0
    print(
        f"[pack_ltei] wrote {out_path} (total={(data_base + gpu_bytes + gpu_pad + host_bytes)/(1024**2):.2f} MiB, "
        f"gpu_weights={gpu_bytes/(1024**2):.2f} MiB, host_tables={host_bytes/(1024**2):.2f} MiB, "
        f"{n_rec} records, hdr_crc=0x{hdr_crc:08x}) in {dt:.1f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, default=Path("/var/lib/spark-admin/models/Qwen3-Embedding-0.6B"))
    ap.add_argument("--rerank-dir", type=Path, default=Path("/var/lib/spark-admin/models/Qwen3-Reranker-0.6B-seq-cls"))
    ap.add_argument("--out", type=Path, default=Path("/var/lib/spark-admin/models/Qwen3-TEI-0.6B/qwen3-tei-0.6b.ltei"))
    args = ap.parse_args()
    pack_tei(args.emb_dir, args.rerank_dir, args.out)


if __name__ == "__main__":
    main()
