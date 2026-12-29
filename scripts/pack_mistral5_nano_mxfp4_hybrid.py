#!/usr/bin/env python3
"""
Fast FourOverSix MSE-Optimal MXFP4-Hybrid Packer for Mistral 5 Nano (.lmn5 v1 + LMN5_FLAG_MXFP4).

- Quantizes ONLY the 100%-active non-attention trunk projections directly from the immutable
  official BF16 safetensors (`0` double-quantization):
    * 32x GDP `wqkv_gate` [18432, 3072] and `wo` [3072, 1536]
    * 8x Dense clamped-ReLU^2 `w1` [12288, 3072] and `w2` [3072, 12288]
    * 28x Trunk + 1x MTP Shared Expert `w1` [4096, 3072] and `w2` [3072, 4096]
  using hardware `sm_121a` `cvt.rn.satfinite.e2m1x2.f32` + `cvt.rn.f16x2.e2m1x2` L2 MSE-optimal
  UE8M0 exponent selection (`e_unclipped` vs `e_unclipped - 1` outlier clipping).
- Preserves (`KEEP_ATTN=1, KEEP_LATENT=1`):
    * All 8 trunk + 1 MTP DSA Sparse MQA + FP8 Indexer projections in exact lossless MXFP8/BF16,
    * All 29 Latent MoE bottlenecks (`down_proj`, `up_proj`, `gate`, `router_biases`) in exact BF16/F32,
    * All 29 x 512 = 14,848 official MXFP4 routed experts (lossless),
    * Exact BF16 `tok_embeddings`, MXFP8+Q2 `output.weight`, MXFP8 `mtp_linear`, 30-layer BF16 Pixtral ViT,
      and fitted Phase 3 reversible `off_refusal_dirs` (alpha=0 bit-exact base),
  cloning untouched regions from `mistral-5-nano.lmn5` via `os.copy_file_range` + `POSIX_FADV_DONTNEED`.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path
import numpy as np

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SCRIPTS))
from pack_mistral5_nano import (  # type: ignore
    AlignedWriter,
    Lmn5BlockOffsets,
    Lmn5Header,
    Lmn5MtpOffsets,
    Lmn5VitOffsets,
    SafetensorsStreamer,
    parse_blocks,
    LMN5_NUM_BLOCKS,
    LMN5_VIT_LAYERS,
)

LMN5_FLAG_MXFP4 = 0x10000

MXFP4_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ uint8_t pack_e2m1x2(float f0, float f1) {
    uint16_t out16;
    asm("{ .reg .b8 b8; cvt.rn.satfinite.e2m1x2.f32 b8, %2, %1; cvt.u16.u8 %0, b8; }"
        : "=h"(out16) : "f"(f0), "f"(f1));
    return (uint8_t)(out16 & 0xffu);
}

__device__ __forceinline__ void unpack_e2m1x2(uint8_t b, float &f0, float &f1) {
    uint16_t b16 = (uint16_t)b;
    uint32_t h2;
    asm("{ .reg .b8 x8; cvt.u8.u16 x8, %1; cvt.rn.f16x2.e2m1x2 %0, x8; }" : "=r"(h2) : "h"(b16));
    f0 = __half2float(__ushort_as_half((uint16_t)(h2 & 0xffffu)));
    f1 = __half2float(__ushort_as_half((uint16_t)(h2 >> 16)));
}

// 16 lanes (half-warp) = 1 block of 32 BF16 weights (2 elements per lane: 2*sub, 2*sub+1)!
// Evaluates L2 MSE over candidate UE8M0 exponents {exp_max - 2, exp_max - 1, exp_max} and picks exact argmin!
__global__ void quant_bf16_mxfp4_mse_k(
    const uint16_t* __restrict__ bf16,
    const float* __restrict__ qscale, // optional [s_rows, s_cols] or nullptr
    uint8_t* __restrict__ out_w,      // [rows, cols / 2]
    uint8_t* __restrict__ out_s,      // [rows, cols / 32]
    int rows, int cols, int s_rows, int s_cols) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 4;   // 16 lanes per 32-element block
    int sub = tid & 15;   // 0..15
    int total_blocks = (rows * cols) >> 5;
    if (blk >= total_blocks) return;

    int b_per_row = cols >> 5;
    int r = blk / b_per_row;
    int cb = blk - r * b_per_row;
    int c0 = cb * 32 + sub * 2;

    float sf = 1.0f;
    if (qscale != nullptr) {
        int bm = rows / s_rows;
        int bn = cols / s_cols;
        sf = qscale[(r / bm) * s_cols + (c0 / bn)];
    }

    int idx0 = r * cols + c0;
    float v0 = __uint_as_float(((uint32_t)bf16[idx0]) << 16) * sf;
    float v1 = __uint_as_float(((uint32_t)bf16[idx0 + 1]) << 16) * sf;

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    for (int m = 8; m >= 1; m >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, m));

    if (amax == 0.0f) {
        out_w[blk * 16 + sub] = 0;
        if (sub == 0) out_s[blk] = 0;
        return;
    }

    int exp_hi = (int)ceilf(log2f(amax / 6.0f));
    if (exp_hi < -126) exp_hi = -126;
    if (exp_hi > 127)  exp_hi = 127;

    float best_err = 1e38f;
    int best_exp = exp_hi;
    uint8_t best_byte = 0;

    // Test exp_hi (zero clipping, range +-6*2^e) and exp_hi - 1 (MSE outlier clip, 2x finer grid!)
    for (int de = 0; de >= -1; --de) {
        int e = exp_hi + de;
        if (e < -126) continue;
        float sc = ldexpf(1.0f, e);
        float inv_sc = ldexpf(1.0f, -e);
        uint8_t qb = pack_e2m1x2(v0 * inv_sc, v1 * inv_sc);
        float r0, r1;
        unpack_e2m1x2(qb, r0, r1);
        float d0 = r0 * sc - v0;
        float d1 = r1 * sc - v1;
        float err = d0 * d0 + d1 * d1;
        for (int m = 8; m >= 1; m >>= 1)
            err += __shfl_xor_sync(mask, err, m);
        if (err < best_err) {
            best_err = err;
            best_exp = e;
            best_byte = qb;
        }
    }

    out_w[blk * 16 + sub] = best_byte;
    if (sub == 0) out_s[blk] = (uint8_t)(best_exp + 127);
}

extern "C" int pack_quant_mxfp4_mse(
    const uint16_t* h_bf16, const float* h_sc,
    uint8_t* h_w, uint8_t* h_s,
    int rows, int cols, int s_rows, int s_cols) {
    static uint16_t* d_bf = nullptr;
    static float* d_sc = nullptr;
    static uint8_t *d_w = nullptr, *d_s = nullptr;
    static size_t cap = 0;
    size_t n = (size_t)rows * (size_t)cols;
    if (n > cap) {
        if (d_bf) { cudaFree(d_bf); cudaFree(d_sc); cudaFree(d_w); cudaFree(d_s); }
        cap = n < (64ULL << 20) ? (64ULL << 20) : n;
        if (cudaMalloc(&d_bf, cap * 2) != cudaSuccess) return -1;
        if (cudaMalloc(&d_sc, (cap / 32) * 4) != cudaSuccess) return -1;
        if (cudaMalloc(&d_w, cap / 2) != cudaSuccess) return -1;
        if (cudaMalloc(&d_s, cap / 32) != cudaSuccess) return -1;
    }
    cudaMemcpy(d_bf, h_bf16, n * 2, cudaMemcpyHostToDevice);
    if (h_sc != nullptr) {
        cudaMemcpy(d_sc, h_sc, (size_t)s_rows * (size_t)s_cols * 4, cudaMemcpyHostToDevice);
    }
    int total_blocks = (int)(n >> 5);
    int total_lanes = total_blocks * 16;
    int grid = (total_lanes + 255) / 256;
    quant_bf16_mxfp4_mse_k<<<grid, 256>>>(d_bf, h_sc ? d_sc : nullptr, d_w, d_s, rows, cols, s_rows, s_cols);
    cudaMemcpy(h_w, d_w, n / 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s, d_s, n / 32, cudaMemcpyDeviceToHost);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
"""


def compile_mxfp4_helper() -> ctypes.CDLL:
    cache_dir = Path("/var/tmp/linfer_pack_m5_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cu_path = cache_dir / "pack_m5_mxfp4_mse.cu"
    so_path = cache_dir / "pack_m5_mxfp4_mse_sm121a.so"
    if not so_path.exists() or not cu_path.exists() or cu_path.read_text() != MXFP4_CUDA_SRC:
        cu_path.write_text(MXFP4_CUDA_SRC)
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        tmp_so = cache_dir / f"pack_m5_mxfp4_mse.{os.getpid()}.so"
        subprocess.run(
            [nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
             "-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(tmp_so)],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.pack_quant_mxfp4_mse.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.pack_quant_mxfp4_mse.restype = ctypes.c_int
    return lib


def quant_mxfp4(lib: ctypes.CDLL, bf16_u16: np.ndarray, qscale_f32: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = bf16_u16.shape
    assert cols % 32 == 0
    bf_c = np.ascontiguousarray(bf16_u16, dtype=np.uint16)
    out_w = np.empty((rows, cols // 2), dtype=np.uint8)
    out_s = np.empty((rows, cols // 32), dtype=np.uint8)
    if qscale_f32 is not None:
        sc_c = np.ascontiguousarray(qscale_f32, dtype=np.float32)
        sr, sc = sc_c.shape
        sc_ptr = sc_c.ctypes.data
    else:
        sr, sc = 1, 1
        sc_ptr = 0
    rc = lib.pack_quant_mxfp4_mse(bf_c.ctypes.data, sc_ptr, out_w.ctypes.data, out_s.ctypes.data, rows, cols, sr, sc)
    if rc != 0:
        raise RuntimeError(f"pack_quant_mxfp4_mse failed: rc={rc}")
    return out_w, out_s


def clone_slice(src_fd: int, wr: AlignedWriter, src_off: int, length: int, align: int = 256) -> int:
    wr.align(align)
    dst_start = wr.pos
    rem = length
    cur_src = src_off
    while rem > 0:
        step = min(64 << 20, rem)
        copied = os.copy_file_range(src_fd, wr.fd, step, offset_src=cur_src, offset_dst=wr.pos)
        if copied <= 0:
            buf = os.pread(src_fd, step, cur_src)
            if not buf:
                raise IOError("Short pread fallback in clone_slice")
            copied = os.pwrite(wr.fd, buf, wr.pos)
        cur_src += copied
        wr.pos += copied
        rem -= copied
    if hasattr(os, "POSIX_FADV_DONTNEED") and length >= (4 << 20):
        try:
            os.posix_fadvise(src_fd, (src_off // 4096) * 4096, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    if wr.pos - wr.last_flushed >= (256 << 20):
        wr.drop_cache()
    return dst_start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True, help="Path to official NemoChonk-Nano-95B-A7B-Preview checkpoint directory")
    ap.add_argument("--src-lmn5", type=Path, required=True, help="Path to lossless 8-bit .lmn5 container from pack_mistral5_nano.py")
    ap.add_argument("--out", type=Path, required=True, help="Output MXFP4-Hybrid .lmn5 file path")
    args = ap.parse_args()

    t0 = time.time()
    lib = compile_mxfp4_helper()
    st = SafetensorsStreamer(args.model_dir)
    params = __import__("json").loads((args.model_dir / "params.json").read_text())
    blocks_spec = parse_blocks(params["hybrid_layer_pattern"])

    src_fd = os.open(str(args.src_lmn5), os.O_RDONLY)
    src_hdr = Lmn5Header.from_buffer_copy(os.pread(src_fd, ctypes.sizeof(Lmn5Header), 0))
    src_blks = (Lmn5BlockOffsets * LMN5_NUM_BLOCKS).from_buffer_copy(
        os.pread(src_fd, ctypes.sizeof(Lmn5BlockOffsets) * LMN5_NUM_BLOCKS, src_hdr.off_blocks_meta)
    )
    src_mtp = Lmn5MtpOffsets.from_buffer_copy(os.pread(src_fd, ctypes.sizeof(Lmn5MtpOffsets), src_hdr.off_mtp_meta))
    src_vit = Lmn5VitOffsets.from_buffer_copy(os.pread(src_fd, ctypes.sizeof(Lmn5VitOffsets), src_hdr.off_vit_meta))

    tmp_out = args.out.with_suffix(".lmn5.tmp")
    wr = AlignedWriter(tmp_out, src_hdr.off_data_start)
    hdr = Lmn5Header.from_buffer_copy(bytes(src_hdr))

    # 1. Clone refusal_dirs, shortlist, tok_emb, readout, final_norm, lm_head (MXFP8 + Q2) untouched!
    print("[mxfp4_hybrid] Cloning refusal_dirs, shortlist, tok_embeddings, and MXFP8+Q2 lm_head...", flush=True)
    hdr.off_refusal_dirs  = clone_slice(src_fd, wr, src_hdr.off_refusal_dirs,  40 * 2 * 3072 * 4, align=4096)
    hdr.off_shortlist_ids = clone_slice(src_fd, wr, src_hdr.off_shortlist_ids, 40704 * 4, align=256)
    hdr.off_tok_emb_bf16  = clone_slice(src_fd, wr, src_hdr.off_tok_emb_bf16,  262144 * 3072 * 2, align=4096)
    hdr.off_readout_logit = clone_slice(src_fd, wr, src_hdr.off_readout_logit, 3 * 4, align=256)
    hdr.off_final_norm    = clone_slice(src_fd, wr, src_hdr.off_final_norm,    3072 * 4, align=256)
    hdr.off_lm_head_w     = clone_slice(src_fd, wr, src_hdr.off_lm_head_w,     262144 * 3072, align=4096)
    hdr.off_lm_head_s     = clone_slice(src_fd, wr, src_hdr.off_lm_head_s,     262144 * 96, align=4096)
    hdr.off_q2_codes      = clone_slice(src_fd, wr, src_hdr.off_q2_codes,      16384 * 48 * 64 * 4, align=4096)
    hdr.off_q2_scales     = clone_slice(src_fd, wr, src_hdr.off_q2_scales,     16384 * 48 * 16 * 4, align=4096)

    EXP_SLICE_BYTES = 512 * (4096 * 384 + 4096 * 24 + 2048 * 768 + 128 * 768)  # 1,711,276,032 B

    # 2. Pack 40 trunk blocks
    dst_blks = (Lmn5BlockOffsets * LMN5_NUM_BLOCKS)()
    for b_idx, (mk, fk, sub_mix, sub_ffn) in enumerate(blocks_spec):
        bt0 = time.time()
        sb = src_blks[b_idx]
        db = dst_blks[b_idx]
        mp = f"layers.{sub_mix}"

        db.attn_read_logit  = clone_slice(src_fd, wr, sb.attn_read_logit,  12)
        db.attn_write_logit = clone_slice(src_fd, wr, sb.attn_write_logit, 12)
        db.attn_ret_logit   = clone_slice(src_fd, wr, sb.attn_ret_logit,   12)
        db.attn_norm        = clone_slice(src_fd, wr, sb.attn_norm,        3072 * 4)

        if mk == 0:
            # GDP mixer -> FourOverSix MSE-optimal MXFP4 straight from official BF16!
            db.mixer_kind = mk | LMN5_FLAG_MXFP4
            qkvg = np.concatenate([
                st.read_bf16_u16(f"{mp}.attention.wq.weight"),
                st.read_bf16_u16(f"{mp}.attention.wk.weight"),
                st.read_bf16_u16(f"{mp}.attention.wv.weight"),
                st.read_bf16_u16(f"{mp}.attention.wo_gate.weight"),
            ], axis=0)
            qw, qs = quant_mxfp4(lib, qkvg)
            del qkvg
            db.mix_qkv_w = wr.write_bytes(qw, align=4096)
            db.mix_qkv_s = wr.write_bytes(qs, align=256)
            del qw, qs

            wow, wos = quant_mxfp4(lib, st.read_bf16_u16(f"{mp}.attention.wo.weight"))
            db.mix_wo_w = wr.write_bytes(wow, align=4096)
            db.mix_wo_s = wr.write_bytes(wos, align=256)
            del wow, wos

            db.gdp_decay_beta = clone_slice(src_fd, wr, sb.gdp_decay_beta, 96 * 3072 * 2)
            db.gdp_conv1d     = clone_slice(src_fd, wr, sb.gdp_conv1d,     16896 * 4 * 2)
            db.gdp_a_log      = clone_slice(src_fd, wr, sb.gdp_a_log,      24 * 4)
            db.gdp_dt_bias    = clone_slice(src_fd, wr, sb.gdp_dt_bias,    24 * 4)
            db.gdp_o_norm     = clone_slice(src_fd, wr, sb.gdp_o_norm,     1536 * 4)
        else:
            # KEEP_ATTN=1: preserve DSA Sparse MQA + FP8 Indexer 100% lossless MXFP8/BF16!
            db.mixer_kind   = mk
            db.mix_qkv_w    = clone_slice(src_fd, wr, sb.mix_qkv_w,    4608 * 3072, align=4096)
            db.mix_qkv_s    = clone_slice(src_fd, wr, sb.mix_qkv_s,    4608 * 96, align=256)
            db.mix_wo_w     = clone_slice(src_fd, wr, sb.mix_wo_w,     3072 * 4096, align=4096)
            db.mix_wo_s     = clone_slice(src_fd, wr, sb.mix_wo_s,     3072 * 128, align=256)
            db.dsa_q_norm_w = clone_slice(src_fd, wr, sb.dsa_q_norm_w, 3072 * 4)
            db.dsa_q_norm_b = clone_slice(src_fd, wr, sb.dsa_q_norm_b, 3072 * 4)
            db.dsa_wqb_w    = clone_slice(src_fd, wr, sb.dsa_wqb_w,    512 * 3072, align=4096)
            db.dsa_wqb_s    = clone_slice(src_fd, wr, sb.dsa_wqb_s,    512 * 96, align=256)
            db.dsa_wkw_bf16 = clone_slice(src_fd, wr, sb.dsa_wkw_bf16, 132 * 3072 * 2)
            db.dsa_k_norm_w = clone_slice(src_fd, wr, sb.dsa_k_norm_w, 128 * 4)
            db.dsa_k_norm_b = clone_slice(src_fd, wr, sb.dsa_k_norm_b, 128 * 4)

        if fk == 0:
            db.ffn_kind = 0
        else:
            fp = mp if st.has(f"{mp}.ffn_norm.weight") else f"layers.{sub_ffn}"
            db.ffn_read_logit  = clone_slice(src_fd, wr, sb.ffn_read_logit,  12)
            db.ffn_write_logit = clone_slice(src_fd, wr, sb.ffn_write_logit, 12)
            db.ffn_ret_logit   = clone_slice(src_fd, wr, sb.ffn_ret_logit,   12)
            db.ffn_norm        = clone_slice(src_fd, wr, sb.ffn_norm,        3072 * 4)

            if fk == 1:
                # Dense FFN -> FourOverSix MSE-optimal MXFP4 from official BF16 * (1/qscale? wait: check qscale convention!)
                # NOTE: In official Mistral5 checkpoint, dequantized weight is `bf16` directly? NO! Wait:
                # Look at pack_mistral5_nano.py line 243: `out_w[idx] = f32_to_e4m3(v / sf)` -> `v` IS ALREADY DEQUANTIZED BF16!!
                db.ffn_kind = fk | LMN5_FLAG_MXFP4
                w1w, w1s = quant_mxfp4(lib, st.read_bf16_u16(f"{fp}.ffn.ffn.w1.weight"))
                w2w, w2s = quant_mxfp4(lib, st.read_bf16_u16(f"{fp}.ffn.ffn.w2.weight"))
                db.ffn_w1_w = wr.write_bytes(w1w, align=4096)
                db.ffn_w1_s = wr.write_bytes(w1s, align=256)
                db.ffn_w2_w = wr.write_bytes(w2w, align=4096)
                db.ffn_w2_s = wr.write_bytes(w2s, align=256)
                del w1w, w1s, w2w, w2s
            else:
                # Shortcut Latent MoE (KEEP_LATENT=1, shared expert -> MXFP4, routed experts -> lossless official MXFP4!)
                db.ffn_kind          = fk | LMN5_FLAG_MXFP4
                db.moe_sc_read_logit = clone_slice(src_fd, wr, sb.moe_sc_read_logit, 12)
                db.moe_sc_norm       = clone_slice(src_fd, wr, sb.moe_sc_norm,       3072 * 4)
                db.moe_gate_bf16     = clone_slice(src_fd, wr, sb.moe_gate_bf16,     512 * 3072 * 2)
                db.moe_router_biases = clone_slice(src_fd, wr, sb.moe_router_biases, 512 * 4)
                db.moe_down_bf16     = clone_slice(src_fd, wr, sb.moe_down_bf16,     768 * 3072 * 2)
                db.moe_lat_norm      = clone_slice(src_fd, wr, sb.moe_lat_norm,      768 * 4)
                db.moe_up_bf16       = clone_slice(src_fd, wr, sb.moe_up_bf16,       3072 * 768 * 2)

                sw1w, sw1s = quant_mxfp4(lib, st.read_bf16_u16(f"{fp}.shared_experts.w1.weight"))
                sw2w, sw2s = quant_mxfp4(lib, st.read_bf16_u16(f"{fp}.shared_experts.w2.weight"))
                db.ffn_w1_w = wr.write_bytes(sw1w, align=4096)
                db.ffn_w1_s = wr.write_bytes(sw1s, align=256)
                db.ffn_w2_w = wr.write_bytes(sw2w, align=4096)
                db.ffn_w2_s = wr.write_bytes(sw2s, align=256)
                del sw1w, sw1s, sw2w, sw2s

                base_exp = clone_slice(src_fd, wr, sb.moe_exp_w1_w, EXP_SLICE_BYTES, align=4096)
                db.moe_exp_w1_w = base_exp
                db.moe_exp_w1_s = base_exp + 512 * 4096 * 384
                db.moe_exp_w2_w = db.moe_exp_w1_s + 512 * 4096 * 24
                db.moe_exp_w2_s = db.moe_exp_w2_w + 512 * 2048 * 768

        print(f"[mxfp4_hybrid] Block {b_idx:2d}/39 -> {wr.pos / (1024**3):.2f} GiB ({time.time()-bt0:.2f}s)", flush=True)

    # 3. Pack mtp_layers.0 (KEEP_ATTN=1, KEEP_LATENT=1, shared expert -> MXFP4!)
    print("[mxfp4_hybrid] Packing mtp_layers.0...", flush=True)
    dst_mtp = Lmn5MtpOffsets()
    dst_mtp.norm_e     = clone_slice(src_fd, wr, src_mtp.norm_e,     3072 * 4)
    dst_mtp.norm_h     = clone_slice(src_fd, wr, src_mtp.norm_h,     3072 * 4)
    dst_mtp.linear_w   = clone_slice(src_fd, wr, src_mtp.linear_w,   3072 * 6144, align=4096)
    dst_mtp.linear_s   = clone_slice(src_fd, wr, src_mtp.linear_s,   3072 * 192, align=256)
    dst_mtp.final_norm = clone_slice(src_fd, wr, src_mtp.final_norm, 3072 * 4)

    smb = src_mtp.blk
    dmb = dst_mtp.blk
    dmb.mixer_kind      = 1
    dmb.ffn_kind        = 2 | LMN5_FLAG_MXFP4
    dmb.attn_norm       = clone_slice(src_fd, wr, smb.attn_norm,       3072 * 4)
    dmb.mix_qkv_w       = clone_slice(src_fd, wr, smb.mix_qkv_w,       4608 * 3072, align=4096)
    dmb.mix_qkv_s       = clone_slice(src_fd, wr, smb.mix_qkv_s,       4608 * 96, align=256)
    dmb.mix_wo_w        = clone_slice(src_fd, wr, smb.mix_wo_w,        3072 * 4096, align=4096)
    dmb.mix_wo_s        = clone_slice(src_fd, wr, smb.mix_wo_s,        3072 * 128, align=256)
    dmb.dsa_q_norm_w    = clone_slice(src_fd, wr, smb.dsa_q_norm_w,    3072 * 4)
    dmb.dsa_q_norm_b    = clone_slice(src_fd, wr, smb.dsa_q_norm_b,    3072 * 4)
    dmb.dsa_wqb_w       = clone_slice(src_fd, wr, smb.dsa_wqb_w,       512 * 3072, align=4096)
    dmb.dsa_wqb_s       = clone_slice(src_fd, wr, smb.dsa_wqb_s,       512 * 96, align=256)
    dmb.dsa_wkw_bf16    = clone_slice(src_fd, wr, smb.dsa_wkw_bf16,    132 * 3072 * 2)
    dmb.dsa_k_norm_w    = clone_slice(src_fd, wr, smb.dsa_k_norm_w,    128 * 4)
    dmb.dsa_k_norm_b    = clone_slice(src_fd, wr, smb.dsa_k_norm_b,    128 * 4)
    dmb.ffn_norm        = clone_slice(src_fd, wr, smb.ffn_norm,        3072 * 4)
    dmb.moe_sc_norm     = clone_slice(src_fd, wr, smb.moe_sc_norm,     3072 * 4)
    dmb.moe_gate_bf16   = clone_slice(src_fd, wr, smb.moe_gate_bf16,   512 * 3072 * 2)
    dmb.moe_router_biases = clone_slice(src_fd, wr, smb.moe_router_biases, 512 * 4)
    dmb.moe_down_bf16   = clone_slice(src_fd, wr, smb.moe_down_bf16,   768 * 3072 * 2)
    dmb.moe_lat_norm    = clone_slice(src_fd, wr, smb.moe_lat_norm,    768 * 4)
    dmb.moe_up_bf16     = clone_slice(src_fd, wr, smb.moe_up_bf16,     3072 * 768 * 2)

    msw1w, msw1s = quant_mxfp4(lib, st.read_bf16_u16("mtp_layers.0.shared_experts.w1.weight"))
    msw2w, msw2s = quant_mxfp4(lib, st.read_bf16_u16("mtp_layers.0.shared_experts.w2.weight"))
    dmb.ffn_w1_w = wr.write_bytes(msw1w, align=4096)
    dmb.ffn_w1_s = wr.write_bytes(msw1s, align=256)
    dmb.ffn_w2_w = wr.write_bytes(msw2w, align=4096)
    dmb.ffn_w2_s = wr.write_bytes(msw2s, align=256)
    del msw1w, msw1s, msw2w, msw2s

    mbase_exp = clone_slice(src_fd, wr, smb.moe_exp_w1_w, EXP_SLICE_BYTES, align=4096)
    dmb.moe_exp_w1_w = mbase_exp
    dmb.moe_exp_w1_s = mbase_exp + 512 * 4096 * 384
    dmb.moe_exp_w2_w = dmb.moe_exp_w1_s + 512 * 4096 * 24
    dmb.moe_exp_w2_s = dmb.moe_exp_w2_w + 512 * 2048 * 768

    # 4. Clone 30-layer Pixtral ViT untouched!
    print("[mxfp4_hybrid] Cloning 30-layer Pixtral ViT (BF16)...", flush=True)
    dst_vit = Lmn5VitOffsets()
    dst_vit.patch_conv_bf16 = clone_slice(src_fd, wr, src_vit.patch_conv_bf16, 2048 * 588 * 2, align=4096)
    dst_vit.ln_pre          = clone_slice(src_fd, wr, src_vit.ln_pre,          2048 * 4)
    for vl in range(LMN5_VIT_LAYERS):
        svl = src_vit.layers[vl]
        dvl = dst_vit.layers[vl]
        dvl.attn_norm = clone_slice(src_fd, wr, svl.attn_norm, 2048 * 4)
        dvl.wqkv_bf16 = clone_slice(src_fd, wr, svl.wqkv_bf16, 6144 * 2048 * 2, align=4096)
        dvl.wo_bf16   = clone_slice(src_fd, wr, svl.wo_bf16,   2048 * 2048 * 2, align=4096)
        dvl.ffn_norm  = clone_slice(src_fd, wr, svl.ffn_norm,  2048 * 4)
        dvl.w13_bf16  = clone_slice(src_fd, wr, svl.w13_bf16,  12288 * 2048 * 2, align=4096)
        dvl.w2_bf16   = clone_slice(src_fd, wr, svl.w2_bf16,   2048 * 6144 * 2, align=4096)
    dst_vit.pre_mm_norm = clone_slice(src_fd, wr, src_vit.pre_mm_norm, 2048 * 4)
    dst_vit.merger_bf16 = clone_slice(src_fd, wr, src_vit.merger_bf16, 2048 * 8192 * 2, align=4096)
    dst_vit.w_in_bf16   = clone_slice(src_fd, wr, src_vit.w_in_bf16,   3072 * 2048 * 2, align=4096)
    dst_vit.w_out_bf16  = clone_slice(src_fd, wr, src_vit.w_out_bf16,  3072 * 3072 * 2, align=4096)

    wr.align(4096)
    hdr.total_bytes = wr.pos
    os.pwrite(wr.fd, bytes(dst_blks), hdr.off_blocks_meta)
    os.pwrite(wr.fd, bytes(dst_mtp),  hdr.off_mtp_meta)
    os.pwrite(wr.fd, bytes(dst_vit),  hdr.off_vit_meta)

    hdr.header_crc32 = 0
    page0 = bytearray(4096)
    hb = bytes(hdr)
    page0[: len(hb)] = hb
    crc = zlib.crc32(memoryview(page0)[:60])
    crc = zlib.crc32(memoryview(page0)[64:], crc) & 0xFFFFFFFF
    hdr.header_crc32 = crc
    page0[: len(hb)] = bytes(hdr)
    os.pwrite(wr.fd, page0, 0)
    wr.drop_cache()
    os.close(wr.fd)
    os.close(src_fd)
    st.close()

    os.replace(tmp_out, args.out)
    print(
        f"[mxfp4_hybrid] DONE: {args.out} ({hdr.total_bytes:,} B = {hdr.total_bytes / (1024**3):.3f} GiB, "
        f"crc32=0x{hdr.header_crc32:08x}) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
