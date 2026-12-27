#!/usr/bin/env python3
"""
Pack `LightOnOCR-3-4B` (`Qwen3_5ForConditionalGeneration`: 32-layer 3:1 Gated DeltaNet
+ Full GQA Attention + dense SwiGLU, `H=2560, I=9216, V=248320`) into a CRC32-verified
`LOCR` v1 binary (`lighton-ocr3-4b.locr`), AND pack any PEFT LoRA checkpoint directory
(`adapter_config.json` + `adapter_model.safetensors`) into a hot-swappable `LLRA` v1
`.lora` binary consumed by `cuda/qwen35_ocr.{cu,h}`.

Usage:
  1. Pack base model (with Hadamard-64 FourOverSix `nvfp4Tile` weights + INT8/F32 embeddings):
     python3 scripts/pack_lighton_ocr3.py \
       --hf-dir /var/lib/spark-admin/models/LightOnOCR-3-4B \
       --out /var/lib/spark-admin/models/LightOnOCR-3-4B/lighton-ocr3-4b.locr

  2. Pack a PEFT LoRA directory (ViT `linear_fc1/fc2` + LLM projections) for zero-restart hot-swap:
     python3 scripts/pack_lighton_ocr3.py \
       --lora-dir /var/lib/spark/memory/models/thomas-handwriting-specialist/current \
       --lora-out /var/lib/spark-admin/models/LightOnOCR-3-4B/thomas-handwriting.lora
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

C_HELPER_SRC = r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const float E2M1_POS[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
static float g_ue4m3_val[256];
static int g_inited = 0;

static void ensure_init(void) {
    if (g_inited) return;
    for (int b = 0; b < 256; ++b) {
        int e = (b >> 3) & 15, m = b & 7;
        if (b >= 128 || (e == 15 && m == 7)) g_ue4m3_val[b] = 0.f;
        else if (e == 0) g_ue4m3_val[b] = (float)m * (1.f / 512.f);
        else g_ue4m3_val[b] = (1.f + (float)m * 0.125f) * ldexpf(1.f, e - 7);
    }
    g_inited = 1;
}

static inline uint8_t f32_to_ue4m3(float x) {
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7E;
    int best = 0;
    float best_d = fabsf(x);
    int exp_est = 0;
    frexpf(x, &exp_est);
    int e0 = exp_est + 6;
    if (e0 < 0) e0 = 0;
    if (e0 > 15) e0 = 15;
    int lo = (e0 > 0 ? (e0 - 1) : 0) * 8;
    int hi = (e0 < 15 ? (e0 + 2) : 16) * 8 - 1;
    if (hi > 126) hi = 126;
    for (int c = lo; c <= hi; ++c) {
        float d = fabsf(x - g_ue4m3_val[c]);
        if (d < best_d) { best_d = d; best = c; }
    }
    return (uint8_t)best;
}

static inline uint8_t quant_e2m1(float x) {
    uint8_t sign = 0;
    if (x < 0.f) { sign = 8; x = -x; }
    uint8_t code;
    if (x < 0.25f) code = 0;
    else if (x <= 0.75f) code = 1;
    else if (x < 1.25f) code = 2;
    else if (x <= 1.75f) code = 3;
    else if (x <= 2.5f) code = 4;
    else if (x < 3.5f) code = 5;
    else if (x <= 5.0f) code = 6;
    else code = 7;
    return (uint8_t)(sign | code);
}

static inline void fwht64(float *v) {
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

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    const uint16_t *mat_bf16;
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
                        const uint16_t *src = s->mat_bf16 + (size_t)r * C + c0;
                        for (uint32_t i = 0; i < ncopy; ++i) qgrp[dr][i] = bf16_to_f32(src[i]);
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

void pack_bf16_nvfp4(const uint16_t *mat_bf16, uint32_t R, uint32_t C, uint32_t had64, uint8_t *out) {
    ensure_init();
    uint32_t pr = (R + 63u) & ~63u, pc = (C + 63u) & ~63u;
    uint32_t r_tiles = pr / 64u, c_tiles = pc / 64u;
    memset(out, 0, (size_t)r_tiles * c_tiles * 2432u);
    uint32_t nth = r_tiles < 16u ? r_tiles : 16u;
    if (nth <= 1u) {
        PackSlice s = { mat_bf16, out, R, C, c_tiles, had64, 0u, r_tiles };
        pack_slice_fn(&s);
        return;
    }
    pthread_t th[16];
    PackSlice sl[16];
    for (uint32_t t = 0; t < nth; ++t) {
        uint32_t b = (r_tiles * t) / nth;
        uint32_t e = (r_tiles * (t + 1u)) / nth;
        sl[t] = (PackSlice){ mat_bf16, out, R, C, c_tiles, had64, b, e };
        pthread_create(&th[t], NULL, pack_slice_fn, &sl[t]);
    }
    for (uint32_t t = 0; t < nth; ++t) pthread_join(th[t], NULL);
}

typedef struct {
    const uint16_t *mat_bf16;
    int8_t *out_q;
    float *out_sc;
    uint32_t R, C, r_begin, r_end;
} QuantI8Slice;

static void *quant_i8_fn(void *arg) {
    QuantI8Slice *s = (QuantI8Slice *)arg;
    uint32_t C = s->C;
    for (uint32_t r = s->r_begin; r < s->r_end; ++r) {
        const uint16_t *src = s->mat_bf16 + (size_t)r * C;
        int8_t *dst = s->out_q + (size_t)r * C;
        float mx = 0.f;
        for (uint32_t c = 0; c < C; ++c) {
            float a = fabsf(bf16_to_f32(src[c]));
            if (a > mx) mx = a;
        }
        float sc = mx > 0.f ? (mx / 127.f) : 0.f;
        float isc = sc > 0.f ? (1.f / sc) : 0.f;
        s->out_sc[r] = sc;
        for (uint32_t c = 0; c < C; ++c) {
            float q = rintf(bf16_to_f32(src[c]) * isc);
            if (q < -127.f) q = -127.f;
            if (q > 127.f) q = 127.f;
            dst[c] = (int8_t)(int)q;
        }
    }
    return NULL;
}

void quant_bf16_row_i8(const uint16_t *mat_bf16, uint32_t R, uint32_t C, int8_t *out_q, float *out_sc) {
    pthread_t th[16];
    QuantI8Slice sl[16];
    for (uint32_t t = 0; t < 16u; ++t) {
        uint32_t b = (R * t) / 16u;
        uint32_t e = (R * (t + 1u)) / 16u;
        sl[t] = (QuantI8Slice){ mat_bf16, out_q, out_sc, R, C, b, e };
        pthread_create(&th[t], NULL, quant_i8_fn, &sl[t]);
    }
    for (uint32_t t = 0; t < 16u; ++t) pthread_join(th[t], NULL);
}
"""

FMT_F32 = 1
FMT_BF16 = 2
FMT_I8 = 4
FMT_NVFP4_HAD64 = 8
FMT_RAW = 9


def build_gpt2_byte_decoder() -> dict[str, int]:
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
    return {chr(c): b for b, c in zip(bs, cs)}


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + (np.uint32(0x7FFF) + lsb)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        out[nan_mask] = ((u32[nan_mask] >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return out.tobytes()


def pack_vocab_blob(hf_dir: Path, vocab_size: int) -> bytes:
    from tokenizers import Tokenizer

    tok_json = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    special_ids = {
        int(item["id"])
        for item in tok_json.get("added_tokens", [])
        if item.get("special", False)
    }
    added_content = {
        int(item["id"]): str(item["content"])
        for item in tok_json.get("added_tokens", [])
    }
    tok = Tokenizer.from_file(str(hf_dir / "tokenizer.json"))
    bdec = build_gpt2_byte_decoder()

    # Format:
    #   uint32_t vocab_size
    #   uint32_t offsets[vocab_size + 1]  (high bit 0x80000000 on flags[vocab_size]? No: separate uint8_t flags[vocab_size]!)
    #   uint8_t  is_special[vocab_size]
    #   uint8_t  raw_bytes[...]
    pieces: list[bytes] = []
    flags = bytearray(vocab_size)
    max_tok_id = tok.get_vocab_size()
    for tid in range(vocab_size):
        if tid in special_ids or tid >= max_tok_id:
            flags[tid] = 1
            s = added_content.get(tid, "")
            pieces.append(s.encode("utf-8"))
        elif tid in added_content:
            pieces.append(added_content[tid].encode("utf-8"))
        else:
            piece = tok.id_to_token(tid)
            if piece is None:
                flags[tid] = 1
                pieces.append(b"")
            else:
                try:
                    raw = bytes(bdec[ch] for ch in piece)
                except KeyError:
                    raw = piece.encode("utf-8")
                pieces.append(raw)

    offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    cur = 0
    for i, b in enumerate(pieces):
        offsets[i] = cur
        cur += len(b)
    offsets[vocab_size] = cur

    blob = bytearray()
    blob.extend(struct.pack("<I", vocab_size))
    blob.extend(offsets.tobytes())
    blob.extend(flags)
    while len(blob) & 3:
        blob.append(0)
    for b in pieces:
        blob.extend(b)
    return bytes(blob)


def pack_base_model(hf_dir: Path, out_path: Path, vit_out: Path | None) -> None:
    import torch
    from safetensors import safe_open

    t0 = time.time()
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    num_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    inter = int(tcfg["intermediate_size"])
    vocab_size = int(tcfg["vocab_size"])
    assert (num_layers, hidden, inter, vocab_size) == (32, 2560, 9216, 248320), (
        f"unexpected LightOnOCR-3-4B text dims: {(num_layers, hidden, inter, vocab_size)}"
    )

    if vit_out is None:
        vit_out = out_path.with_suffix(".linfer.vit")
    if not vit_out.exists():
        pack_vit_script = Path(__file__).resolve().parent / "pack_qwen4_vit.py"
        subprocess.run(
            ["python3", str(pack_vit_script), "--hf-dir", str(hf_dir), "--out", str(vit_out)],
            check=True,
        )

    with tempfile.TemporaryDirectory() as td:
        so_path = Path(td) / "locr_helper.so"
        c_path = Path(td) / "locr_helper.c"
        c_path.write_text(C_HELPER_SRC, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-pthread", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.pack_bf16_nvfp4.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.quant_bf16_row_i8.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ]

        st_files = sorted(hf_dir.glob("*.safetensors"))
        handles = [safe_open(str(p), framework="pt", device="cpu") for p in st_files]
        kmap = {}
        for h in handles:
            for k in h.keys():
                kmap[k] = h

        def get_pt(name: str) -> torch.Tensor:
            return kmap[name].get_tensor(name)

        records: list[tuple[str, int, int, int, bytes, bool]] = []

        def add_rec(name: str, fmt: int, r: int, c: int, data: bytes, gpu: bool = True) -> None:
            records.append((name, fmt, r, c, data, gpu))

        def add_f32(name: str, t: torch.Tensor) -> None:
            arr = np.ascontiguousarray(t.detach().float().numpy().reshape(-1), dtype=np.float32)
            add_rec(name, FMT_F32, 1, int(arr.size), arr.tobytes(), True)

        def add_bf16(name: str, t: torch.Tensor) -> None:
            t2 = t.detach().to(torch.bfloat16).contiguous()
            r, c = (1, int(t2.numel())) if t2.ndim == 1 else (int(t2.shape[0]), int(t2.numel() // t2.shape[0]))
            raw = t2.view(torch.uint16).numpy().tobytes()
            add_rec(name, FMT_BF16, r, c, raw, True)

        def add_had64_nvfp4(name: str, t: torch.Tensor) -> None:
            t2 = t.detach().to(torch.bfloat16).contiguous()
            assert t2.ndim == 2
            R, C = int(t2.shape[0]), int(t2.shape[1])
            assert (R % 64) == 0 and (C % 64) == 0, f"{name}: {(R, C)} not 64-aligned"
            u16 = np.ascontiguousarray(t2.view(torch.uint16).numpy(), dtype=np.uint16)
            out = np.empty((R // 64) * (C // 64) * 2432, dtype=np.uint8)
            lib.pack_bf16_nvfp4(u16.ctypes.data, R, C, 1, out.ctypes.data)
            add_rec(name, FMT_NVFP4_HAD64, R, C, out.tobytes(), True)

        print("[pack_locr] packing embed_tokens (INT8+F32) + tied lm_head (H_64 FourOverSix nvfp4Tile)...")
        emb_t = get_pt("model.language_model.embed_tokens.weight").detach().to(torch.bfloat16).contiguous()
        assert tuple(emb_t.shape) == (vocab_size, hidden)
        emb_u16 = np.ascontiguousarray(emb_t.view(torch.uint16).numpy(), dtype=np.uint16)
        emb_q = np.empty((vocab_size, hidden), dtype=np.int8)
        emb_sc = np.empty(vocab_size, dtype=np.float32)
        lib.quant_bf16_row_i8(emb_u16.ctypes.data, vocab_size, hidden, emb_q.ctypes.data, emb_sc.ctypes.data)
        add_rec("embed.q", FMT_I8, vocab_size, hidden, emb_q.tobytes(), True)
        add_rec("embed.sc", FMT_F32, 1, vocab_size, emb_sc.tobytes(), True)
        add_had64_nvfp4("lm_head.w", emb_t)

        # If mtp.safetensors (or mtp.* keys in main checkpoint) is present, pack official Qwen3.5-4B MTP drafter + 32768-row active OCR draft head!
        mtp_st = hf_dir / "mtp.safetensors"
        mtp_handle = None
        if mtp_st.exists():
            mtp_handle = safe_open(str(mtp_st), framework="pt", device="cpu")
        elif "mtp.fc.weight" in kmap:
            mtp_handle = kmap["mtp.fc.weight"]

        if mtp_handle is not None:
            mtp_sub_n = 65536
            print(f"[pack_locr] packing official Qwen3.5-4B MTP drafter + {mtp_sub_n}-token active OCR draft head...")
            from tokenizers import Tokenizer
            tok_m = Tokenizer.from_file(str(hf_dir / "tokenizer.json"))
            bdec_m = build_gpt2_byte_decoder()
            cands: list[tuple[int, int, int]] = []
            max_tid = tok_m.get_vocab_size()
            for tid in range(max_tid):
                if tid in (248046, 248044):
                    continue
                pc = tok_m.id_to_token(tid)
                if pc is None:
                    continue
                try:
                    s_dec = bytes(bdec_m[ch] for ch in pc).decode("utf-8")
                except Exception:
                    continue
                if not s_dec:
                    continue
                if not all(
                    ord(ch) < 0x0180 or (0x0370 <= ord(ch) <= 0x03FF) or (0x2000 <= ord(ch) <= 0x22FF)
                    for ch in s_dec
                ):
                    continue
                has_math_or_acc = any(
                    ch in "$\\^_{}=+-*/()<>0123456789" or ord(ch) >= 0x00A0
                    for ch in s_dec
                )
                tier = (
                    0 if tid < 40000
                    else (1 if (has_math_or_acc and len(s_dec) <= 10) else (2 if len(s_dec) <= 4 else 3))
                )
                cands.append((tier, len(s_dec) if tier in (1, 2) else 0, tid))
            cands.sort()
            selected_ids = [248046, 248044] + [tid for _, _, tid in cands[: mtp_sub_n - 2]]
            seen_ids = set(selected_ids)
            for tid in range(vocab_size):
                if len(selected_ids) >= mtp_sub_n:
                    break
                if tid not in seen_ids:
                    selected_ids.append(tid)
                    seen_ids.add(tid)
            selected_ids.sort()
            assert len(selected_ids) == mtp_sub_n
            mtp_ids_arr = np.array(selected_ids, dtype=np.int32)
            mtp_emb_sub = emb_t[torch.tensor(selected_ids, dtype=torch.long)].contiguous()
            add_had64_nvfp4("mtp.head.w", mtp_emb_sub)
            add_rec("mtp.head.ids", FMT_RAW, 1, mtp_sub_n, mtp_ids_arr.tobytes(), True)
            del mtp_emb_sub

            def get_mtp(mkey: str) -> torch.Tensor:
                if mtp_st.exists():
                    return mtp_handle.get_tensor(mkey)
                return kmap[mkey].get_tensor(mkey)

            add_f32("mtp.n_emb", get_mtp("mtp.pre_fc_norm_embedding.weight"))
            add_f32("mtp.n_hid", get_mtp("mtp.pre_fc_norm_hidden.weight"))
            add_had64_nvfp4("mtp.fc", get_mtp("mtp.fc.weight"))
            add_f32("mtp.in_norm", get_mtp("mtp.layers.0.input_layernorm.weight"))
            add_f32("mtp.post_norm", get_mtp("mtp.layers.0.post_attention_layernorm.weight"))
            add_had64_nvfp4("mtp.sa.q", get_mtp("mtp.layers.0.self_attn.q_proj.weight"))
            add_had64_nvfp4("mtp.sa.k", get_mtp("mtp.layers.0.self_attn.k_proj.weight"))
            add_had64_nvfp4("mtp.sa.v", get_mtp("mtp.layers.0.self_attn.v_proj.weight"))
            add_had64_nvfp4("mtp.sa.o", get_mtp("mtp.layers.0.self_attn.o_proj.weight"))
            add_f32("mtp.sa.qn", get_mtp("mtp.layers.0.self_attn.q_norm.weight"))
            add_f32("mtp.sa.kn", get_mtp("mtp.layers.0.self_attn.k_norm.weight"))
            add_had64_nvfp4("mtp.mlp.gate", get_mtp("mtp.layers.0.mlp.gate_proj.weight"))
            add_had64_nvfp4("mtp.mlp.up", get_mtp("mtp.layers.0.mlp.up_proj.weight"))
            add_had64_nvfp4("mtp.mlp.down", get_mtp("mtp.layers.0.mlp.down_proj.weight"))
            add_f32("mtp.norm", get_mtp("mtp.norm.weight"))

        del emb_u16, emb_q, emb_sc, emb_t

        add_f32("final_norm.w", get_pt("model.language_model.norm.weight"))

        for l in range(num_layers):
            p = f"model.language_model.layers.{l}."
            add_f32(f"l.{l}.in_norm", get_pt(p + "input_layernorm.weight"))
            add_f32(f"l.{l}.post_norm", get_pt(p + "post_attention_layernorm.weight"))
            if (l & 3) != 3:
                # Gated DeltaNet
                add_had64_nvfp4(f"l.{l}.gdn.qkv", get_pt(p + "linear_attn.in_proj_qkv.weight"))
                add_had64_nvfp4(f"l.{l}.gdn.z", get_pt(p + "linear_attn.in_proj_z.weight"))
                add_bf16(f"l.{l}.gdn.a", get_pt(p + "linear_attn.in_proj_a.weight"))
                add_bf16(f"l.{l}.gdn.b", get_pt(p + "linear_attn.in_proj_b.weight"))
                add_f32(f"l.{l}.gdn.conv", get_pt(p + "linear_attn.conv1d.weight").reshape(8192, 4))
                add_f32(f"l.{l}.gdn.alog", get_pt(p + "linear_attn.A_log"))
                add_f32(f"l.{l}.gdn.dtb", get_pt(p + "linear_attn.dt_bias"))
                add_f32(f"l.{l}.gdn.norm", get_pt(p + "linear_attn.norm.weight"))
                add_had64_nvfp4(f"l.{l}.gdn.out", get_pt(p + "linear_attn.out_proj.weight"))
            else:
                # Full GQA Attention (16 Q / 4 KV, head_dim=256, interleaved [256 Q, 256 Gate])
                add_had64_nvfp4(f"l.{l}.sa.q", get_pt(p + "self_attn.q_proj.weight"))
                add_had64_nvfp4(f"l.{l}.sa.k", get_pt(p + "self_attn.k_proj.weight"))
                add_had64_nvfp4(f"l.{l}.sa.v", get_pt(p + "self_attn.v_proj.weight"))
                add_had64_nvfp4(f"l.{l}.sa.o", get_pt(p + "self_attn.o_proj.weight"))
                add_f32(f"l.{l}.sa.qn", get_pt(p + "self_attn.q_norm.weight"))
                add_f32(f"l.{l}.sa.kn", get_pt(p + "self_attn.k_norm.weight"))

            add_had64_nvfp4(f"l.{l}.mlp.gate", get_pt(p + "mlp.gate_proj.weight"))
            add_had64_nvfp4(f"l.{l}.mlp.up", get_pt(p + "mlp.up_proj.weight"))
            add_had64_nvfp4(f"l.{l}.mlp.down", get_pt(p + "mlp.down_proj.weight"))
            if (l + 1) % 8 == 0:
                print(f"[pack_locr] packed layers 0..{l} ({time.time() - t0:.1f}s)")

        vocab_blob = pack_vocab_blob(hf_dir, vocab_size)
        add_rec("host.vocab", FMT_RAW, 1, len(vocab_blob), vocab_blob, False)

    # Assemble deterministic 256B-aligned `LOCR` v1 file:
    # Header (128B) + N * 96B records (padded to 4096B) + GPU blob + Host blob
    n_rec = len(records)
    dir_end = 128 + n_rec * 96
    data_base = (dir_end + 4095) & ~4095

    gpu_payload = bytearray()
    host_payload = bytearray()
    rec_entries: list[bytes] = []

    for name, fmt, r, c, data, is_gpu in records:
        nb = name.encode("utf-8")
        assert len(nb) < 56, f"record name too long: {name}"
        nb_pad = nb + b"\x00" * (56 - len(nb))
        target = gpu_payload if is_gpu else host_payload
        rem = len(target) & 255
        if rem:
            target.extend(b"\x00" * (256 - rem))
        off = len(target)
        target.extend(data)
        crc = zlib.crc32(data) & 0xFFFFFFFF
        # 56s + HHIIIQQII = 56 + 2+2+4+4+4 + 8+8+4+4 = 96 bytes
        ent = struct.pack(
            "<56sHHIIIQQII",
            nb_pad,
            fmt,
            1 if is_gpu else 0,
            r,
            c,
            0,
            off,
            len(data),
            crc,
            0,
        )
        assert len(ent) == 96
        rec_entries.append(ent)

    rem = len(gpu_payload) & 4095
    if rem:
        gpu_payload.extend(b"\x00" * (4096 - rem))
    gpu_bytes = len(gpu_payload)
    host_off = data_base + gpu_bytes
    host_bytes = len(host_payload)

    rec_table = b"".join(rec_entries)
    rec_crc = zlib.crc32(rec_table) & 0xFFFFFFFF

    # Header 128B:
    # magic(4s="LOCR"), ver(I=1), n_rec(I), num_layers(I=32), hidden(I=2560), inter(I=9216), vocab(I=248320),
    # data_base(Q), gpu_bytes(Q), host_off(Q), host_bytes(Q), rec_crc(I) -> 4 + 6*4 + 4*8 + 4 = 64B
    hdr64 = struct.pack(
        "<4s6I4QI",
        b"LOCR",
        1,
        n_rec,
        num_layers,
        hidden,
        inter,
        vocab_size,
        data_base,
        gpu_bytes,
        host_off,
        host_bytes,
        rec_crc,
    )
    assert len(hdr64) == 64
    hdr_crc = zlib.crc32(hdr64) & 0xFFFFFFFF
    top = bytearray(data_base)
    top[:64] = hdr64
    top[64:68] = struct.pack("<I", hdr_crc)
    top[128:128 + len(rec_table)] = rec_table

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(top)
        f.write(gpu_payload)
        f.write(host_payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    total_mib = (data_base + gpu_bytes + host_bytes) / (1024 * 1024)
    gpu_mib = gpu_bytes / (1024 * 1024)
    print(
        f"[pack_locr] wrote {out_path} ({total_mib:.2f} MiB total, {gpu_mib:.2f} MiB GPU blob, "
        f"{n_rec} tensors, hdr_crc=0x{hdr_crc:08x}) in {time.time() - t0:.2f}s"
    )


LLM_SLOT_MAP = {
    "self_attn.q_proj": (0, 8192, 2560),
    "self_attn.k_proj": (1, 1024, 2560),
    "self_attn.v_proj": (2, 1024, 2560),
    "self_attn.o_proj": (3, 2560, 4096),
    "linear_attn.in_proj_qkv": (4, 8192, 2560),
    "linear_attn.in_proj_z": (5, 4096, 2560),
    "linear_attn.out_proj": (6, 2560, 4096),
    "mlp.gate_proj": (7, 9216, 2560),
    "mlp.up_proj": (8, 9216, 2560),
    "mlp.down_proj": (9, 2560, 9216),
}


def pack_lora_adapter(lora_dir: Path, out_path: Path, name_override: str = "") -> None:
    import torch
    from safetensors import safe_open

    t0 = time.time()
    acfg_path = lora_dir / "adapter_config.json"
    st_path = lora_dir / "adapter_model.safetensors"
    assert acfg_path.exists() and st_path.exists(), f"missing adapter_config.json or adapter_model.safetensors in {lora_dir}"

    acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    r_cfg = int(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    use_rslora = bool(acfg.get("use_rslora", False))
    adapter_name = (name_override or lora_dir.resolve().name)[:120]

    pairs: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
    expected_shapes: dict[tuple[int, int, int], tuple[int, int]] = {}

    re_llm = re.compile(r"(?:^|\.)layers\.(\d+)\.([a-z0-9_]+\.[a-z0-9_]+)\.lora_([AB])(?:\.default)?\.weight$")
    re_vit_blk = re.compile(r"(?:^|\.)visual\.blocks\.(\d+)\.mlp\.(linear_fc[12])\.lora_([AB])(?:\.default)?\.weight$")
    re_vit_mrg = re.compile(r"(?:^|\.)visual\.merger\.(linear_fc[12])\.lora_([AB])(?:\.default)?\.weight$")

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            m1 = re_llm.search(k)
            if m1:
                layer = int(m1.group(1))
                mod_name = m1.group(2)
                ab = m1.group(3)
                if mod_name not in LLM_SLOT_MAP:
                    raise ValueError(f"unsupported LLM LoRA module {mod_name} in {k}")
                slot, out_f, in_f = LLM_SLOT_MAP[mod_name]
                key = (0, layer, slot)
                expected_shapes[key] = (out_f, in_f)
                pairs.setdefault(key, {})[ab] = f.get_tensor(k)
                continue
            m2 = re_vit_blk.search(k)
            if m2:
                layer = int(m2.group(1))
                fc = m2.group(2)
                ab = m2.group(3)
                slot = 0 if fc == "linear_fc1" else 1
                out_f, in_f = (4096, 1024) if slot == 0 else (1024, 4096)
                key = (1, layer, slot)
                expected_shapes[key] = (out_f, in_f)
                pairs.setdefault(key, {})[ab] = f.get_tensor(k)
                continue
            m3 = re_vit_mrg.search(k)
            if m3:
                fc = m3.group(1)
                ab = m3.group(2)
                slot = 0 if fc == "linear_fc1" else 1
                out_f, in_f = (4096, 4096) if slot == 0 else (2560, 4096)
                key = (1, 24, slot)
                expected_shapes[key] = (out_f, in_f)
                pairs.setdefault(key, {})[ab] = f.get_tensor(k)
                continue
            raise ValueError(f"unrecognized LoRA tensor key: {k}")

    payload = bytearray()
    entries: list[bytes] = []
    max_rank = 0

    for key in sorted(pairs.keys()):
        kind, layer, slot = key
        ab_map = pairs[key]
        assert "A" in ab_map and "B" in ab_map, f"incomplete LoRA A/B pair for {key}"
        tA = ab_map["A"].detach().to(torch.bfloat16).contiguous()
        tB = ab_map["B"].detach().to(torch.bfloat16).contiguous()
        out_f, in_f = expected_shapes[key]
        rank = int(tA.shape[0])
        assert tuple(tA.shape) == (rank, in_f), f"{key} A shape {tuple(tA.shape)} != {(rank, in_f)}"
        assert tuple(tB.shape) == (out_f, rank), f"{key} B shape {tuple(tB.shape)} != {(out_f, rank)}"
        assert 1 <= rank <= 128, f"LoRA rank {rank} outside [1, 128]"
        if rank > max_rank:
            max_rank = rank
        denom = (rank ** 0.5) if use_rslora else float(rank)
        scale = float(alpha / denom)

        if len(payload) & 255:
            payload.extend(b"\x00" * (256 - (len(payload) & 255)))
        a_off = len(payload)
        payload.extend(tA.view(torch.uint16).numpy().tobytes())

        if len(payload) & 255:
            payload.extend(b"\x00" * (256 - (len(payload) & 255)))
        b_off = len(payload)
        payload.extend(tB.view(torch.uint16).numpy().tobytes())

        # 40B record: <HHHHIIfIQQ
        ent = struct.pack(
            "<HHHHIIfIQQ",
            kind,
            layer,
            slot,
            rank,
            out_f,
            in_f,
            scale,
            0,
            a_off,
            b_off,
        )
        assert len(ent) == 40
        entries.append(ent)

    num_entries = len(entries)
    rec_blob = b"".join(entries)
    dir_end = 256 + len(rec_blob)
    data_base = (dir_end + 4095) & ~4095
    payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
    rec_crc = zlib.crc32(rec_blob) & 0xFFFFFFFF

    nb = adapter_name.encode("utf-8")
    nb_pad = nb + b"\x00" * (128 - len(nb))
    # Header (176B): magic(4s="LLRA"), ver(I=1), num_entries(I), max_rank(I), data_base(Q), payload_bytes(Q), payload_crc(I), rec_crc(I), name(128s), hdr_crc(I)
    hdr168 = struct.pack(
        "<4sIIIQQII128s",
        b"LLRA",
        1,
        num_entries,
        max_rank if max_rank > 0 else r_cfg,
        data_base,
        len(payload),
        payload_crc,
        rec_crc,
        nb_pad,
    )
    assert len(hdr168) == 168
    hdr_crc = zlib.crc32(hdr168) & 0xFFFFFFFF

    top = bytearray(data_base)
    top[:168] = hdr168
    top[168:172] = struct.pack("<I", hdr_crc)
    top[256:256 + len(rec_blob)] = rec_blob

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(top)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    mib = (data_base + len(payload)) / (1024 * 1024)
    print(
        f"[pack_llra] wrote {out_path} ({mib:.2f} MiB, {num_entries} adapters, max_rank={max_rank}, "
        f"name={adapter_name!r}, hdr_crc=0x{hdr_crc:08x}) in {time.time() - t0:.2f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, help="Path to LightOnOCR-3-4B HF checkpoint directory")
    ap.add_argument("--out", type=Path, help="Output .locr file path")
    ap.add_argument("--vit-out", type=Path, default=None, help="Optional .linfer.vit sidecar output path")
    ap.add_argument("--lora-dir", type=Path, help="Path to PEFT LoRA checkpoint directory")
    ap.add_argument("--lora-out", type=Path, help="Output .lora (LLRA v1) file path")
    ap.add_argument("--lora-name", type=str, default="", help="Optional adapter label override")
    args = ap.parse_args()

    if not args.hf_dir and not args.lora_dir:
        ap.error("provide --hf-dir/--out and/or --lora-dir/--lora-out")
    if args.hf_dir:
        if not args.out:
            ap.error("--out is required with --hf-dir")
        pack_base_model(args.hf_dir, args.out, args.vit_out)
    if args.lora_dir:
        if not args.lora_out:
            ap.error("--lora-out is required with --lora-dir")
        pack_lora_adapter(args.lora_dir, args.lora_out, args.lora_name)


if __name__ == "__main__":
    main()
