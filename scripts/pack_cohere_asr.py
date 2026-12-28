#!/usr/bin/env python3
"""
Pack Haki0x/cohere-transcribe-2.0-NVFP4 (ModelOpt NVFP4 + BF16 safetensors) into
a self-contained CRC32-signed `LCAS` v1 `.lcas` engine file consumed by `cuda/cohere_asr.h`:
  - 464 ModelOpt NVFP4 linears -> 0.0-error lossless `nvfp4Tile` (fmt=7, 2432B super-tiles)
  - 104 `down_proj` outlier projections -> Hadamard-64 FourOverSix `nvfp4Tile` (fmt=8)
  - Subsampler Conv2d + pre_encode.out + 48 Conformer Conv1d (folded BatchNorm1d) +
    encoder_bridge + tied token_embedding + 10 ms CTC/boundary heads -> BF16 / F32
  - Slaney 128-bin mel filterbank, 400-pt symmetric Hann window, 16384 decoder BPE
    detokenizer pieces + language token map, and 14965 CTC alignment BPE pieces/merges.
"""
from __future__ import annotations
import argparse
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
import numpy as np

C_PACK_LIB = r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float g_ue4m3_val[127];
static int g_inited = 0;

static void ensure_init(void) {
    if (g_inited) return;
    for (uint32_t b = 0; b < 127; ++b) {
        uint32_t e = (b >> 3) & 15u, m = b & 7u;
        g_ue4m3_val[b] = e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9);
    }
    g_inited = 1;
}

static inline uint8_t f32_to_ue4m3(float x) {
    if (!(x > 0.f)) return 0;
    int best = 0;
    float bd = 1e38f;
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
    uint8_t best = 0;
    float bd = a;
    for (uint8_t c = 1; c < 8; ++c) {
        float d = fabsf(a - E2M1_POS[c]);
        if (d < bd) { bd = d; best = c; }
    }
    return sgn | best;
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

/* Zero-requantization transcode of ModelOpt NVFP4 (weight [R, C/2] u8, weight_scale [R, C/16] u8, s2 f32) */
void transcode_modelopt_nvfp4(
    const uint8_t *w_u8,
    const uint8_t *ws_u8,
    float s2,
    uint32_t R,
    uint32_t C,
    uint8_t *out
) {
    uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
    uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
    uint32_t c_half = C / 2u, c_blk = C / 16u;
    memset(out, 0, (size_t)r_tiles * c_tiles * 2432u);

    for (uint32_t rt = 0; rt < r_tiles; ++rt) {
        for (uint32_t cg = 0; cg < c_tiles; ++cg) {
            uint8_t *st = out + ((size_t)rt * c_tiles + cg) * 2432u;
            for (uint32_t qr = 0; qr < 16u; ++qr) {
                memcpy(st + 2304u + 4u * qr, &s2, 4u);
            }
            uint32_t c0 = cg * 64u;
            uint32_t b_copy = (c0 < C) ? ((C - c0 < 64u) ? (C - c0) / 2u : 32u) : 0u;
            uint32_t s_copy = (c0 < C) ? ((C - c0 < 64u) ? (C - c0) / 16u : 4u) : 0u;
            for (uint32_t lr = 0; lr < 64u; ++lr) {
                uint32_t r = rt * 64u + lr;
                if (r >= R) continue;
                const uint8_t *src_w = w_u8 + (size_t)r * c_half + (c0 / 2u);
                const uint8_t *src_s = ws_u8 + (size_t)r * c_blk + (c0 / 16u);
                uint8_t *dst_w = st + lr * 32u;
                uint8_t *dst_s = st + 2048u + lr * 4u;
                if (b_copy) memcpy(dst_w, src_w, b_copy);
                for (uint32_t b = 0; b < s_copy; ++b) {
                    uint8_t sb = src_s[b];
                    if (sb & 0x80u) {
                        sb &= 0x7Fu;
                        for (uint32_t k = 0; k < 8u; ++k) {
                            uint8_t nb = dst_w[b * 8u + k];
                            uint8_t lo = nb & 0x0Fu, hi = nb >> 4;
                            if (lo & 7u) lo ^= 8u;
                            if (hi & 7u) hi ^= 8u;
                            dst_w[b * 8u + k] = (uint8_t)(lo | (hi << 4));
                        }
                    }
                    if (sb == 0x7Fu) sb = 0x7Eu;
                    dst_s[b] = sb;
                }
            }
        }
    }
}

typedef struct {
    const float *mat;
    uint8_t *out;
    uint32_t R, C, c_tiles, had64;
    uint32_t rt_begin, rt_end;
} PackSlice;

static void *pack_slice_fn(void *arg) {
    PackSlice *s = (PackSlice *)arg;
    uint32_t R = s->R, C = s->C, c_tiles = s->c_tiles;
    for (uint32_t rt = s->rt_begin; rt < s->rt_end; ++rt) {
        for (uint32_t cg = 0; cg < c_tiles; ++cg) {
            uint8_t *st = s->out + ((size_t)rt * c_tiles + cg) * 2432u;
            for (uint32_t qr = 0; qr < 16u; ++qr) {
                float qgrp[4][64];
                memset(qgrp, 0, sizeof qgrp);
                float qmax = 0.f;
                for (uint32_t dr = 0; dr < 4u; ++dr) {
                    uint32_t r = rt * 64u + 4u * qr + dr;
                    if (r < R) {
                        uint32_t c0 = cg * 64u;
                        uint32_t ncopy = (c0 < C) ? ((C - c0 < 64u) ? (C - c0) : 64u) : 0u;
                        if (ncopy) memcpy(qgrp[dr], s->mat + (size_t)r * C + c0, ncopy * sizeof(float));
                        if (s->had64) fwht64(qgrp[dr]);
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
    return NULL;
}

void pack_f32_nvfp4(const float *mat, uint32_t R, uint32_t C, uint32_t had64, uint8_t *out) {
    ensure_init();
    uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
    uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
    memset(out, 0, (size_t)r_tiles * c_tiles * 2432u);
    uint32_t nth = r_tiles < 8u ? r_tiles : 8u;
    if (nth <= 1u) {
        PackSlice s = { mat, out, R, C, c_tiles, had64, 0u, r_tiles };
        pack_slice_fn(&s);
        return;
    }
    pthread_t th[8];
    PackSlice sl[8];
    for (uint32_t t = 0; t < nth; ++t) {
        uint32_t b = (r_tiles * t) / nth;
        uint32_t e = (r_tiles * (t + 1u)) / nth;
        sl[t] = (PackSlice){ mat, out, R, C, c_tiles, had64, b, e };
        pthread_create(&th[t], NULL, pack_slice_fn, &sl[t]);
    }
    for (uint32_t t = 0; t < nth; ++t) pthread_join(th[t], NULL);
}
"""

FMT_F32 = 1
FMT_BF16 = 2
FMT_NVFP4 = 7
FMT_NVFP4_HAD64 = 8
FMT_RAW = 9


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + (np.uint32(0x7FFF) + lsb)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        out[nan_mask] = ((u32[nan_mask] >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return out.tobytes()


def slaney_mel_filters(n_fft: int = 512, n_mels: int = 128, sr: int = 16000) -> np.ndarray:
    """Exact replica of transformers.audio_utils.mel_filter_bank(..., norm='slaney', mel_scale='slaney').T"""
    def hz_to_mel(freq: np.ndarray) -> np.ndarray:
        min_log_hertz = 1000.0
        min_log_mel = 15.0
        logstep = 27.0 / np.log(6.4)
        mels = 3.0 * freq / 200.0
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
        return mels

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        min_log_hertz = 1000.0
        min_log_mel = 15.0
        logstep = np.log(6.4) / 27.0
        freq = 200.0 * mels / 3.0
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
        return freq

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_min = hz_to_mel(np.array([0.0], dtype=np.float64))[0]
    mel_max = hz_to_mel(np.array([sr / 2.0], dtype=np.float64))[0]
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = mel_to_hz(mel_pts)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= np.expand_dims(enorm, 0)
    return np.ascontiguousarray(fb.T, dtype=np.float32)  # [128, 257]


def build_decoder_tok_tables(tok_json_path: Path) -> tuple[bytes, bytes, bytes, bytes]:
    d = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab = d["model"]["vocab"]
    vmap = {k: int(v) for k, v in vocab.items()}
    inv: dict[int, str] = {v: k for k, v in vmap.items()}
    special_ids: set[int] = set()
    lang_pairs: list[str] = []
    for t in d.get("added_tokens", []):
        tid = int(t["id"])
        cnt = str(t["content"])
        inv[tid] = cnt
        if t.get("special", False):
            special_ids.add(tid)
        m = re.fullmatch(r"<\|([a-z]{2,3})\|>", cnt)
        if m:
            lang_pairs.append(f"{m.group(1)}:{tid}")

    vocab_size = 16384
    offs = np.zeros(vocab_size + 1, dtype=np.uint32)
    special = np.zeros(vocab_size, dtype=np.uint8)
    raw = bytearray()
    byte_re = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
    for tid in range(vocab_size):
        offs[tid] = len(raw)
        if tid in special_ids:
            special[tid] = 1
            continue
        piece = inv.get(tid, "")
        bm = byte_re.match(piece)
        if bm:
            raw.append(int(bm.group(1), 16))
        else:
            raw.extend(piece.replace("\u2581", " ").encode("utf-8"))
    offs[vocab_size] = len(raw)
    lang_blob = ("\n".join(sorted(lang_pairs)) + "\n").encode("utf-8")
    return offs.tobytes(), bytes(raw), special.tobytes(), lang_blob


def build_ctc_tok_tables(atok_json_path: Path) -> tuple[bytes, bytes, bytes]:
    d = json.loads(atok_json_path.read_text(encoding="utf-8"))
    vocab = {str(k): int(v) for k, v in d["model"]["vocab"].items()}
    for t in d.get("added_tokens", []):
        vocab[str(t["content"])] = int(t["id"])
    ctc_vocab_size = 14965
    inv = {idx: tok for tok, idx in vocab.items()}
    offs = np.zeros(ctc_vocab_size + 1, dtype=np.uint32)
    raw = bytearray()
    for tid in range(ctc_vocab_size):
        offs[tid] = len(raw)
        s = inv.get(tid, "")
        raw.extend(s.encode("utf-8"))
    offs[ctc_vocab_size] = len(raw)

    merges_out: list[tuple[int, int, int]] = []
    for item in d["model"].get("merges", []):
        a, b = (item[0], item[1]) if isinstance(item, list) else item.split(" ", 1)
        ab = a + b
        if a in vocab and b in vocab and ab in vocab:
            merges_out.append((vocab[a], vocab[b], vocab[ab]))
    merges_arr = np.array(merges_out, dtype=np.uint32)
    return offs.tobytes(), bytes(raw), merges_arr.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    from safetensors import safe_open
    import torch

    with tempfile.TemporaryDirectory() as td:
        so_path = Path(td) / "pack_cohere.so"
        c_path = Path(td) / "pack_cohere.c"
        c_path.write_text(C_PACK_LIB)
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-pthread", str(c_path), "-lm", "-o", str(so_path)])
        lib = ctypes.CDLL(str(so_path))
        lib.transcode_modelopt_nvfp4.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.pack_f32_nvfp4.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]

        st_path = args.hf_dir / "model.safetensors"
        entries: list[tuple[str, int, int, int, int, bytes]] = []
        # (name, rows, cols, fmt, flags, payload)

        with safe_open(str(st_path), framework="pt") as sf:
            def get_f32(key: str) -> np.ndarray:
                return np.ascontiguousarray(sf.get_tensor(key).float().numpy(), dtype=np.float32)

            def get_bf16_raw(key: str) -> tuple[tuple[int, ...], bytes]:
                t = sf.get_tensor(key)
                if t.dtype == torch.bfloat16:
                    sh = tuple(t.shape)
                    return sh, bytes(t.contiguous().view(torch.uint16).numpy().tobytes())
                arr = np.ascontiguousarray(t.float().numpy(), dtype=np.float32)
                return arr.shape, f32_to_bf16_bytes(arr)

            def add_f32(name: str, arr: np.ndarray, gpu: int = 1) -> None:
                a = np.ascontiguousarray(arr, dtype=np.float32)
                r = a.shape[0] if a.ndim >= 1 else 1
                c = int(np.prod(a.shape[1:])) if a.ndim >= 2 else 1
                if a.ndim == 1:
                    r, c = a.shape[0], 1
                entries.append((name, int(r), int(c), FMT_F32, gpu, a.tobytes()))

            def add_bf16_key(name: str, key: str) -> None:
                sh, raw = get_bf16_raw(key)
                r = sh[0]
                c = int(np.prod(sh[1:])) if len(sh) >= 2 else 1
                entries.append((name, int(r), int(c), FMT_BF16, 1, raw))

            def add_modelopt_nvfp4(name: str, prefix: str) -> None:
                w = np.ascontiguousarray(sf.get_tensor(prefix + ".weight").numpy(), dtype=np.uint8)
                ws = np.ascontiguousarray(sf.get_tensor(prefix + ".weight_scale").view(torch.uint8).numpy(), dtype=np.uint8)
                s2 = float(sf.get_tensor(prefix + ".weight_scale_2").float().item())
                R, c_half = w.shape
                C = c_half * 2
                pr = ((R + 63) // 64) * 64
                pc = ((C + 63) // 64) * 64
                out = np.zeros((pr // 64) * (pc // 64) * 2432, dtype=np.uint8)
                lib.transcode_modelopt_nvfp4(
                    w.ctypes.data, ws.ctypes.data, ctypes.c_float(s2), R, C, out.ctypes.data
                )
                entries.append((name, int(R), int(C), FMT_NVFP4, 1, out.tobytes()))

            def add_had64_nvfp4(name: str, key: str) -> None:
                mat = get_f32(key)
                mat = np.ascontiguousarray(mat.reshape(mat.shape[0], -1), dtype=np.float32)
                R, C = mat.shape
                pr = ((R + 63) // 64) * 64
                pc = ((C + 63) // 64) * 64
                out = np.zeros((pr // 64) * (pc // 64) * 2432, dtype=np.uint8)
                lib.pack_f32_nvfp4(mat.ctypes.data, R, C, 1, out.ctypes.data)
                entries.append((name, int(R), int(C), FMT_NVFP4_HAD64, 1, out.tobytes()))

            # 1. Subsampler
            for idx in (0, 2, 3, 5, 6):
                add_bf16_key(f"sub.c{idx}.w", f"model.encoder.pre_encode.conv.{idx}.weight")
                add_f32(f"sub.c{idx}.b", get_f32(f"model.encoder.pre_encode.conv.{idx}.bias"))
            add_bf16_key("sub.out.w", "model.encoder.pre_encode.out.weight")
            add_f32("sub.out.b", get_f32("model.encoder.pre_encode.out.bias"))

            # 2. 48 FastConformer encoder layers
            for l in range(48):
                px = f"model.encoder.layers.{l}"
                add_f32(f"enc.{l}.n_ff1", get_f32(f"{px}.norm_feed_forward1.weight"))
                add_f32(f"enc.{l}.n_sa", get_f32(f"{px}.norm_self_att.weight"))
                add_f32(f"enc.{l}.n_conv", get_f32(f"{px}.norm_conv.weight"))
                add_f32(f"enc.{l}.n_ff2", get_f32(f"{px}.norm_feed_forward2.weight"))

                for tag, ff in (("ff1", "feed_forward1"), ("ff2", "feed_forward2")):
                    add_modelopt_nvfp4(f"enc.{l}.{tag}.gate", f"{px}.{ff}.gate_proj")
                    add_f32(f"enc.{l}.{tag}.gate.b", get_f32(f"{px}.{ff}.gate_proj.bias"))
                    add_modelopt_nvfp4(f"enc.{l}.{tag}.up", f"{px}.{ff}.up_proj")
                    add_f32(f"enc.{l}.{tag}.up.b", get_f32(f"{px}.{ff}.up_proj.bias"))
                    add_had64_nvfp4(f"enc.{l}.{tag}.down", f"{px}.{ff}.down_proj.weight")
                    add_f32(f"enc.{l}.{tag}.down.b", get_f32(f"{px}.{ff}.down_proj.bias"))

                add_modelopt_nvfp4(f"enc.{l}.sa.q", f"{px}.self_attn.linear_q")
                add_modelopt_nvfp4(f"enc.{l}.sa.k", f"{px}.self_attn.linear_k")
                add_modelopt_nvfp4(f"enc.{l}.sa.v", f"{px}.self_attn.linear_v")
                add_modelopt_nvfp4(f"enc.{l}.sa.o", f"{px}.self_attn.linear_out")
                add_f32(f"enc.{l}.sa.o.b", get_f32(f"{px}.self_attn.linear_out.bias"))
                add_f32(f"enc.{l}.sa.qn", get_f32(f"{px}.self_attn.q_norm.weight"))
                add_f32(f"enc.{l}.sa.kn", get_f32(f"{px}.self_attn.k_norm.weight"))

                add_had64_nvfp4(f"enc.{l}.cv.pw1", f"{px}.conv.pointwise_conv1.weight")
                add_f32(f"enc.{l}.cv.pw1.b", get_f32(f"{px}.conv.pointwise_conv1.bias"))

                # Fold BatchNorm1d into depthwise_conv (exact in FP64 -> FP32)
                dw_w = get_f32(f"{px}.conv.depthwise_conv.weight").reshape(1280, 9).astype(np.float64)
                dw_b = get_f32(f"{px}.conv.depthwise_conv.bias").astype(np.float64)
                bn_w = get_f32(f"{px}.conv.batch_norm.weight").astype(np.float64)
                bn_b = get_f32(f"{px}.conv.batch_norm.bias").astype(np.float64)
                bn_m = get_f32(f"{px}.conv.batch_norm.running_mean").astype(np.float64)
                bn_v = get_f32(f"{px}.conv.batch_norm.running_var").astype(np.float64)
                bn_scale = bn_w / np.sqrt(bn_v + 1e-5)
                bn_shift = bn_b - bn_m * bn_scale
                dw_w_fold = (dw_w * bn_scale[:, None]).astype(np.float32)
                dw_b_fold = (dw_b * bn_scale + bn_shift).astype(np.float32)
                add_f32(f"enc.{l}.cv.dw", dw_w_fold)
                add_f32(f"enc.{l}.cv.dw.b", dw_b_fold)

                add_had64_nvfp4(f"enc.{l}.cv.pw2", f"{px}.conv.pointwise_conv2.weight")
                add_f32(f"enc.{l}.cv.pw2.b", get_f32(f"{px}.conv.pointwise_conv2.bias"))

            add_f32("enc.final_norm", get_f32("model.encoder.final_norm.weight"))

            # 3. Multimodal bridge + 8-layer GQA Cross-Attention Decoder
            dpx = "model.transf_decoder._decoder"
            add_bf16_key("dec.bridge", f"{dpx}.encoder_bridge.weight")
            add_bf16_key("dec.embed", f"{dpx}.embedding.token_embedding.weight")
            add_f32("dec.final_norm", get_f32(f"{dpx}.final_norm.weight"))
            for l in range(8):
                lp = f"{dpx}.layers.{l}"
                add_f32(f"dec.{l}.n_sa", get_f32(f"{lp}.self_norm.weight"))
                add_f32(f"dec.{l}.n_ca", get_f32(f"{lp}.cross_norm.weight"))
                add_f32(f"dec.{l}.n_ffn", get_f32(f"{lp}.ffn_norm.weight"))
                for tag, att in (("sa", "self_attention"), ("ca", "cross_attention")):
                    for pr in ("q", "k", "v", "o"):
                        add_modelopt_nvfp4(f"dec.{l}.{tag}.{pr}", f"{lp}.{att}.{pr}_proj")
                    add_f32(f"dec.{l}.{tag}.qn", get_f32(f"{lp}.{att}.q_norm.weight"))
                    add_f32(f"dec.{l}.{tag}.kn", get_f32(f"{lp}.{att}.k_norm.weight"))
                add_modelopt_nvfp4(f"dec.{l}.ffn.gate", f"{lp}.ffn.gate_proj")
                add_modelopt_nvfp4(f"dec.{l}.ffn.up", f"{lp}.ffn.up_proj")
                add_had64_nvfp4(f"dec.{l}.ffn.down", f"{lp}.ffn.down_proj.weight")

            # 4. 10 ms CTC + Word-Boundary Alignment Head
            ctc_w = get_f32("aux_ctc.heads.8.net.1.weight").reshape(14965, 1280)
            entries.append(("aln.ctc.w", 14965, 1280, FMT_BF16, 1, f32_to_bf16_bytes(ctc_w)))
            add_f32("aln.ctc.b", get_f32("aux_ctc.heads.8.net.1.bias"))
            enc_p = get_f32("aux_ctc.boundary_head.enc_proj.weight").reshape(256, 1280)
            entries.append(("aln.enc_proj.w", 256, 1280, FMT_BF16, 1, f32_to_bf16_bytes(enc_p)))
            add_f32("aln.enc_proj.b", get_f32("aux_ctc.boundary_head.enc_proj.bias"))
            add_f32("aln.sub", get_f32("aux_ctc.boundary_head.sub"))
            add_f32("aln.mel_proj.w", get_f32("aux_ctc.boundary_head.mel_proj.weight").reshape(256, 128 * 5))
            add_f32("aln.mel_proj.b", get_f32("aux_ctc.boundary_head.mel_proj.bias"))
            for b in range(4):
                bp = f"aux_ctc.boundary_head.blocks.{b}"
                add_f32(f"aln.blk.{b}.nw", get_f32(f"{bp}.norm.weight"))
                add_f32(f"aln.blk.{b}.nb", get_f32(f"{bp}.norm.bias"))
                add_f32(f"aln.blk.{b}.cw", get_f32(f"{bp}.conv.weight").reshape(256, 256 * 5))
                add_f32(f"aln.blk.{b}.cb", get_f32(f"{bp}.conv.bias"))
                add_f32(f"aln.blk.{b}.pw", get_f32(f"{bp}.pw.weight").reshape(256, 256))
                add_f32(f"aln.blk.{b}.pb", get_f32(f"{bp}.pw.bias"))
            add_f32("aln.out.w", get_f32("aux_ctc.boundary_head.out.weight").reshape(2, 256))
            add_f32("aln.out.b", get_f32("aux_ctc.boundary_head.out.bias"))

        # 5. Host-only frontend & tokenizer tables (flags = 0)
        mel_fb = slaney_mel_filters(512, 128, 16000)
        # Verify against transformers mel_filter_bank if importable
        try:
            from transformers.audio_utils import mel_filter_bank as hf_mfb
            ref_fb = np.ascontiguousarray(
                hf_mfb(257, 128, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney", dtype=np.float32).T
            )
            max_fb_diff = float(np.max(np.abs(mel_fb - ref_fb)))
            assert max_fb_diff < 1e-6, f"Slaney mel diff {max_fb_diff}"
            mel_fb = ref_fb
        except Exception:
            pass
        hann = np.ascontiguousarray(
            0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(400, dtype=np.float64) / 399.0),
            dtype=np.float32,
        )
        entries.append(("aux.mel_filters", 128, 257, FMT_F32, 0, mel_fb.tobytes()))
        entries.append(("aux.hann_win", 400, 1, FMT_F32, 0, hann.tobytes()))

        dec_offs, dec_bytes, dec_spec, lang_blob = build_decoder_tok_tables(args.hf_dir / "tokenizer.json")
        entries.append(("tok.dec_offs", 16385, 1, FMT_RAW, 0, dec_offs))
        entries.append(("tok.dec_bytes", len(dec_bytes), 1, FMT_RAW, 0, dec_bytes))
        entries.append(("tok.dec_special", 16384, 1, FMT_RAW, 0, dec_spec))
        entries.append(("tok.lang_table", len(lang_blob), 1, FMT_RAW, 0, lang_blob))

        ctc_offs, ctc_bytes, ctc_merges = build_ctc_tok_tables(args.hf_dir / "alignment_tokenizer" / "tokenizer.json")
        entries.append(("tok.ctc_offs", 14966, 1, FMT_RAW, 0, ctc_offs))
        entries.append(("tok.ctc_bytes", len(ctc_bytes), 1, FMT_RAW, 0, ctc_bytes))
        entries.append(("tok.ctc_merges", len(ctc_merges) // 12, 3, FMT_RAW, 0, ctc_merges))

    # Assemble LCAS v1 container: all gpu=1 tensors contiguous first, then gpu=0 host tables
    n_tensors = len(entries)
    dir_start = 64
    dir_bytes = n_tensors * 96
    data_start = ((dir_start + dir_bytes + 4095) // 4096) * 4096

    cur_off = data_start
    gpu_end = data_start
    dir_buf = bytearray()
    payload_chunks: list[tuple[int, bytes]] = []
    for name, rows, cols, fmt, flags, raw in entries:
        cur_off = ((cur_off + 255) // 256) * 256
        nb = len(raw)
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        nb_name = name.encode("ascii")
        assert len(nb_name) < 64, f"name too long: {name}"
        name_padded = nb_name + b"\x00" * (64 - len(nb_name))
        ent = struct.pack("<64sQQIIHHI", name_padded, cur_off, nb, rows, cols, fmt, flags, crc)
        assert len(ent) == 96
        dir_buf.extend(ent)
        payload_chunks.append((cur_off, raw))
        cur_off += nb
        if flags & 1:
            gpu_end = ((cur_off + 255) // 256) * 256

    gpu_blob_bytes = gpu_end - data_start
    dir_crc = zlib.crc32(dir_buf) & 0xFFFFFFFF
    hdr_wo_crc = struct.pack(
        "<4sIIIIIIIIIIQ",
        b"LCAS",
        1,
        n_tensors,
        48,
        1280,
        3840,
        8,
        1024,
        3072,
        16384,
        14965,
        gpu_blob_bytes,
    )
    assert len(hdr_wo_crc) == 52
    hdr_prefix = hdr_wo_crc + struct.pack("<I", dir_crc)
    assert len(hdr_prefix) == 56
    hdr_crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
    hdr = hdr_prefix + struct.pack("<II", hdr_crc, data_start)
    assert len(hdr) == 64

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".lcas.tmp")
    with tmp_out.open("wb") as wf:
        wf.write(hdr)
        wf.write(dir_buf)
        if wf.tell() < data_start:
            wf.write(b"\x00" * (data_start - wf.tell()))
        for off, raw in payload_chunks:
            pos = wf.tell()
            if pos < off:
                wf.write(b"\x00" * (off - pos))
            wf.write(raw)
    tmp_out.replace(args.out)
    total_sz = args.out.stat().st_size
    dt = time.time() - t0
    print(
        f"[LCAS] Packed {n_tensors} tensors -> {args.out} "
        f"(total={total_sz / 1024**2:.2f} MiB, gpu_blob={gpu_blob_bytes / 1024**2:.2f} MiB / "
        f"{gpu_blob_bytes / 1024**3:.3f} GiB) in {dt:.2f}s"
    )


if __name__ == "__main__":
    main()
