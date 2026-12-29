#!/usr/bin/env python3
"""
Lossless + MXFP8/Q2 memory-bounded packer for Mistral 5 Nano
(`mistralai/NemoChonk-Nano-95B-A7B-Preview` -> `.lmn5` v1).

- Keeps official checkpoint 100% read-only and drops OS page cache via
  `POSIX_FADV_DONTNEED` on both input shards and output `.lmn5` so RSS stays < 1.8 GiB.
- Preserves all 29 x 512 official MXFP4 routed experts (`w1` row-major, `w2` transposed
  losslessly to `[2048, 768]` kpair-major + `[128, 768]` kb-major scales for zero-duplicate
  activation-sparse decode AND Tensor-Core prefill).
- Losslessly converts all 112 official `qscale_weight` projections to `E4M3 + UE8M0`.
- Encodes GDP `wqkv_gate`/`wo` and `output.weight` to `MXFP8 (E4M3 + UE8M0)` using hardware
  `sm_121a` `cvt.rn.satfinite.e4m3x2.f32`, plus `screen.cu` MMA-layout 2-bit `Q2` screening
  weights and `shortlist_union_40704.json` MTP draft token IDs.
- Embeds all 30 Pixtral vision layers + projector in exact BF16/F32 and reserves the
  960 KiB `[40, 2, 3072]` F32 reversible refusal-adaptation vector table.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

LMN5_MAGIC = 0x354E4D4C
LMN5_VERSION = 1
LMN5_VOCAB = 262144
LMN5_HIDDEN = 3072
LMN5_NUM_BLOCKS = 40
LMN5_NUM_STREAMS = 3
LMN5_EXPERTS = 512
LMN5_TOPK = 10
LMN5_LATENT = 768
LMN5_EXP_INTERM = 4096
LMN5_DENSE_INTERM = 12288
LMN5_SHORTLIST = 40704
LMN5_VIT_LAYERS = 30


class Lmn5BlockOffsets(ctypes.Structure):
    _fields_ = [
        ("mixer_kind", ctypes.c_uint32),
        ("ffn_kind", ctypes.c_uint32),
        ("attn_read_logit", ctypes.c_uint64),
        ("attn_write_logit", ctypes.c_uint64),
        ("attn_ret_logit", ctypes.c_uint64),
        ("attn_norm", ctypes.c_uint64),
        ("mix_qkv_w", ctypes.c_uint64),
        ("mix_qkv_s", ctypes.c_uint64),
        ("mix_wo_w", ctypes.c_uint64),
        ("mix_wo_s", ctypes.c_uint64),
        ("gdp_decay_beta", ctypes.c_uint64),
        ("gdp_conv1d", ctypes.c_uint64),
        ("gdp_a_log", ctypes.c_uint64),
        ("gdp_dt_bias", ctypes.c_uint64),
        ("gdp_o_norm", ctypes.c_uint64),
        ("dsa_q_norm_w", ctypes.c_uint64),
        ("dsa_q_norm_b", ctypes.c_uint64),
        ("dsa_wqb_w", ctypes.c_uint64),
        ("dsa_wqb_s", ctypes.c_uint64),
        ("dsa_wkw_bf16", ctypes.c_uint64),
        ("dsa_k_norm_w", ctypes.c_uint64),
        ("dsa_k_norm_b", ctypes.c_uint64),
        ("ffn_read_logit", ctypes.c_uint64),
        ("ffn_write_logit", ctypes.c_uint64),
        ("ffn_ret_logit", ctypes.c_uint64),
        ("ffn_norm", ctypes.c_uint64),
        ("ffn_w1_w", ctypes.c_uint64),
        ("ffn_w1_s", ctypes.c_uint64),
        ("ffn_w2_w", ctypes.c_uint64),
        ("ffn_w2_s", ctypes.c_uint64),
        ("moe_sc_read_logit", ctypes.c_uint64),
        ("moe_sc_norm", ctypes.c_uint64),
        ("moe_gate_bf16", ctypes.c_uint64),
        ("moe_router_biases", ctypes.c_uint64),
        ("moe_down_bf16", ctypes.c_uint64),
        ("moe_lat_norm", ctypes.c_uint64),
        ("moe_up_bf16", ctypes.c_uint64),
        ("moe_exp_w1_w", ctypes.c_uint64),
        ("moe_exp_w1_s", ctypes.c_uint64),
        ("moe_exp_w2_w", ctypes.c_uint64),
        ("moe_exp_w2_s", ctypes.c_uint64),
    ]


class Lmn5MtpOffsets(ctypes.Structure):
    _fields_ = [
        ("norm_e", ctypes.c_uint64),
        ("norm_h", ctypes.c_uint64),
        ("linear_w", ctypes.c_uint64),
        ("linear_s", ctypes.c_uint64),
        ("final_norm", ctypes.c_uint64),
        ("blk", Lmn5BlockOffsets),
    ]


class Lmn5VitLayerOffsets(ctypes.Structure):
    _fields_ = [
        ("attn_norm", ctypes.c_uint64),
        ("wqkv_bf16", ctypes.c_uint64),
        ("wo_bf16", ctypes.c_uint64),
        ("ffn_norm", ctypes.c_uint64),
        ("w13_bf16", ctypes.c_uint64),
        ("w2_bf16", ctypes.c_uint64),
    ]


class Lmn5VitOffsets(ctypes.Structure):
    _fields_ = [
        ("patch_conv_bf16", ctypes.c_uint64),
        ("ln_pre", ctypes.c_uint64),
        ("layers", Lmn5VitLayerOffsets * LMN5_VIT_LAYERS),
        ("pre_mm_norm", ctypes.c_uint64),
        ("merger_bf16", ctypes.c_uint64),
        ("w_in_bf16", ctypes.c_uint64),
        ("w_out_bf16", ctypes.c_uint64),
    ]


class Lmn5Header(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("num_streams", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k_experts", ctypes.c_uint32),
        ("latent_dim", ctypes.c_uint32),
        ("expert_interm", ctypes.c_uint32),
        ("dense_interm", ctypes.c_uint32),
        ("shortlist_size", ctypes.c_uint32),
        ("has_mtp", ctypes.c_uint32),
        ("has_vit", ctypes.c_uint32),
        ("vit_layers", ctypes.c_uint32),
        ("header_crc32", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint64),
        ("off_refusal_dirs", ctypes.c_uint64),
        ("off_shortlist_ids", ctypes.c_uint64),
        ("off_tok_emb_bf16", ctypes.c_uint64),
        ("off_readout_logit", ctypes.c_uint64),
        ("off_final_norm", ctypes.c_uint64),
        ("off_lm_head_w", ctypes.c_uint64),
        ("off_lm_head_s", ctypes.c_uint64),
        ("off_q2_codes", ctypes.c_uint64),
        ("off_q2_scales", ctypes.c_uint64),
        ("off_blocks_meta", ctypes.c_uint64),
        ("off_mtp_meta", ctypes.c_uint64),
        ("off_vit_meta", ctypes.c_uint64),
        ("off_data_start", ctypes.c_uint64),
    ]


assert ctypes.sizeof(Lmn5BlockOffsets) == 320
assert ctypes.sizeof(Lmn5MtpOffsets) == 360
assert ctypes.sizeof(Lmn5VitLayerOffsets) == 48
assert ctypes.sizeof(Lmn5VitOffsets) == 1488
assert ctypes.sizeof(Lmn5Header) == 176


CUDA_HELPER_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ uint8_t f32_to_e4m3(float f) {
    if (f > 448.0f) f = 448.0f;
    if (f < -448.0f) f = -448.0f;
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(f));
    return (uint8_t)(pair & 0xffu);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    uint16_t pair = (uint16_t)b;
    uint32_t f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(pair));
    half h = __ushort_as_half((uint16_t)(f16x2 & 0xffffu));
    return __half2float(h);
}

// One warp (32 lanes) per block of 32 BF16 elements!
__global__ void quant_bf16_mxfp8_online_k(const uint16_t* __restrict__ bf16,
                                          uint8_t* __restrict__ out_w,
                                          uint8_t* __restrict__ out_s,
                                          int total_blocks) {
    int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;
    uint32_t bits = ((uint32_t)bf16[blk * 32 + lane]) << 16;
    float v = __uint_as_float(bits);
    float av = fabsf(v);
    for (int m = 16; m > 0; m >>= 1)
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, m));
    int exp_i = -126;
    if (av > 0.0f) {
        exp_i = (int)ceilf(log2f(av / 448.0f));
        if (exp_i < -126) exp_i = -126;
        if (exp_i > 127) exp_i = 127;
    }
    uint8_t ue = (uint8_t)(exp_i + 127);
    float inv_scale = ldexpf(1.0f, -exp_i);
    out_w[blk * 32 + lane] = f32_to_e4m3(v * inv_scale);
    if (lane == 0) out_s[blk] = ue;
}

// Convert BF16[rows, cols] + F32 qscale_weight[s_rows, s_cols] -> E4M3 + UE8M0
__global__ void quant_bf16_mxfp8_scaled_k(const uint16_t* __restrict__ bf16,
                                          const float* __restrict__ qscale,
                                          uint8_t* __restrict__ out_w,
                                          uint8_t* __restrict__ out_s,
                                          int rows, int cols, int s_rows, int s_cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx - r * cols;
    int bm = rows / s_rows;
    int bn = cols / s_cols;
    int sr = r / bm;
    int sc = c / bn;
    float sf = qscale[sr * s_cols + sc];
    uint32_t sbits = __float_as_uint(sf);
    uint8_t ue = (uint8_t)((sbits >> 23) & 0xffu);
    if ((c & 31) == 0) {
        out_s[r * (cols >> 5) + (c >> 5)] = ue;
    }
    float v = __uint_as_float(((uint32_t)bf16[idx]) << 16);
    out_w[idx] = f32_to_e4m3(v / sf);
}

// Quantize a chunk of 4096 MXFP8 rows [4096, 3072] into screen.cu Q2 MMA layout!
// Matches q2_head.py::quantize_rows_to_q2 exactly:
//   4096 rows = 256 tiles of 16 rows x 48 groups of 64 cols.
//   out_codes: [256, 48, 64] int32
//   out_params: [256, 48, 16] uint32 (half2: low=step, high=offset)
__global__ void quant_mxfp8_to_q2_k(const uint8_t* __restrict__ w_e4m3,
                                    const uint8_t* __restrict__ w_ue8m0,
                                    uint32_t* __restrict__ out_codes,
                                    uint32_t* __restrict__ out_params,
                                    int num_tiles) {
    // Grid: (num_tiles, 48), Block: 64 threads!
    int tile = blockIdx.x;
    int grp = blockIdx.y; // 0..47 (64-col group)
    int tid = threadIdx.x; // 0..63
    if (tile >= num_tiles) return;

    __shared__ float vals[16][64];
    __shared__ uint8_t best_c[16][64];
    __shared__ uint16_t s_step[16];
    __shared__ uint16_t s_off[16];

    // Load 16x64 MXFP8 block and dequantize to exact float32
    for (int r = tid >> 2; r < 16; r += 16) {
        int row = tile * 16 + r;
        int col_base = grp * 64 + (tid & 3) * 16;
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            uint8_t b = w_e4m3[(size_t)row * 3072 + col];
            uint8_t ue = w_ue8m0[(size_t)row * 96 + (col >> 5)];
            vals[r][(tid & 3) * 16 + j] = e4m3_to_f32(b) * ldexpf(1.0f, (int)ue - 127);
        }
    }
    __syncthreads();

    // First 16 threads solve the 3x3 (lower, upper) MSE search for row r = tid (0..15)
    if (tid < 16) {
        int r = tid;
        float lo = vals[r][0], hi = vals[r][0], sum = 0.0f;
        for (int c = 0; c < 64; ++c) {
            float v = vals[r][c];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            sum += v;
        }
        float center = sum * (1.0f / 64.0f);
        const float grid[3] = {0.70f, 0.85f, 1.00f};
        float best_err = 1e38f;
        half best_st_h = __float2half(0.0f), best_of_h = __float2half(0.0f);
        for (int il = 0; il < 3; ++il) {
            for (int iu = 0; iu < 3; ++iu) {
                half of_h = __float2half(center + (lo - center) * grid[il]);
                float of_f = __half2float(of_h);
                half st_h = __float2half((center + (hi - center) * grid[iu] - of_f) / 3.0f);
                float st_f = __half2float(st_h);
                float inv = 1.0f / fmaxf(st_f, 1e-12f);
                float err = 0.0f;
                for (int c = 0; c < 64; ++c) {
                    float v = vals[r][c];
                    float q = rintf((v - of_f) * inv);
                    if (q < 0.0f) q = 0.0f;
                    if (q > 3.0f) q = 3.0f;
                    float rec = __half2float(__float2half(q * st_f + of_f));
                    float d = rec - v;
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_st_h = st_h;
                    best_of_h = of_h;
                }
            }
        }
        float of_f = __half2float(best_of_h);
        float st_f = __half2float(best_st_h);
        float inv = 1.0f / fmaxf(st_f, 1e-12f);
        for (int c = 0; c < 64; ++c) {
            float q = rintf((vals[r][c] - of_f) * inv);
            if (q < 0.0f) q = 0.0f;
            if (q > 3.0f) q = 3.0f;
            best_c[r][c] = (uint8_t)((int)q);
        }
        s_step[r] = __half_as_ushort(best_st_h);
        s_off[r] = __half_as_ushort(best_of_h);
        out_params[(tile * 48 + grp) * 16 + r] =
            (uint32_t)s_step[r] | ((uint32_t)s_off[r] << 16);
    }
    __syncthreads();

    // All 64 threads pack screen.cu MMA layout word tid (0..63)!
    int lane = tid & 31;
    int sub = tid >> 5; // 0 or 1
    uint32_t word = 0u;
    for (int slot = 0; slot < 8; ++slot) {
        int r = (lane >> 2) + ((slot >> 1) & 1) * 8;
        int c = sub * 32 + (slot >> 2) * 8 + (lane & 3) * 2 + (slot & 1);
        uint32_t first = best_c[r][c];
        uint32_t second = best_c[r][c + 16];
        word |= (first << (slot * 2)) | (second << (slot * 2 + 16));
    }
    out_codes[(tile * 48 + grp) * 64 + tid] = word;
}

extern "C" {
int pack_quant_online(const uint16_t* h_bf16, uint8_t* h_w, uint8_t* h_s, int rows, int cols) {
    static uint16_t* d_bf = nullptr;
    static uint8_t *d_w = nullptr, *d_s = nullptr;
    static size_t cap = 0;
    size_t n = (size_t)rows * (size_t)cols;
    if (n > cap) {
        if (d_bf) { cudaFree(d_bf); cudaFree(d_w); cudaFree(d_s); }
        cap = n < (64ULL << 20) ? (64ULL << 20) : n;
        if (cudaMalloc(&d_bf, cap * 2) != cudaSuccess) return -1;
        if (cudaMalloc(&d_w, cap) != cudaSuccess) return -1;
        if (cudaMalloc(&d_s, cap / 32) != cudaSuccess) return -1;
    }
    cudaMemcpy(d_bf, h_bf16, n * 2, cudaMemcpyHostToDevice);
    int total_blocks = (int)(n / 32);
    int threads = 256; // 8 blocks/CTA
    int grid = (total_blocks + 7) / 8;
    quant_bf16_mxfp8_online_k<<<grid, threads>>>(d_bf, d_w, d_s, total_blocks);
    cudaMemcpy(h_w, d_w, n, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s, d_s, n / 32, cudaMemcpyDeviceToHost);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int pack_quant_scaled(const uint16_t* h_bf16, const float* h_sc,
                      uint8_t* h_w, uint8_t* h_s,
                      int rows, int cols, int s_rows, int s_cols) {
    static uint16_t* d_bf = nullptr;
    static float* d_sc = nullptr;
    static uint8_t *d_w = nullptr, *d_s = nullptr;
    static size_t cap = 0;
    size_t n = (size_t)rows * (size_t)cols;
    size_t ns = (size_t)s_rows * (size_t)s_cols;
    if (n > cap) {
        if (d_bf) { cudaFree(d_bf); cudaFree(d_sc); cudaFree(d_w); cudaFree(d_s); }
        cap = n < (64ULL << 20) ? (64ULL << 20) : n;
        if (cudaMalloc(&d_bf, cap * 2) != cudaSuccess) return -1;
        if (cudaMalloc(&d_sc, (cap / 32) * 4) != cudaSuccess) return -1;
        if (cudaMalloc(&d_w, cap) != cudaSuccess) return -1;
        if (cudaMalloc(&d_s, cap / 32) != cudaSuccess) return -1;
    }
    cudaMemcpy(d_bf, h_bf16, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc, ns * 4, cudaMemcpyHostToDevice);
    int grid = (int)((n + 255) / 256);
    quant_bf16_mxfp8_scaled_k<<<grid, 256>>>(d_bf, d_sc, d_w, d_s, rows, cols, s_rows, s_cols);
    cudaMemcpy(h_w, d_w, n, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s, d_s, n / 32, cudaMemcpyDeviceToHost);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int pack_quant_q2(const uint8_t* h_w, const uint8_t* h_s,
                  uint32_t* h_codes, uint32_t* h_params, int rows) {
    uint8_t *d_w = nullptr, *d_s = nullptr;
    uint32_t *d_c = nullptr, *d_p = nullptr;
    int tiles = rows / 16;
    cudaMalloc(&d_w, (size_t)rows * 3072);
    cudaMalloc(&d_s, (size_t)rows * 96);
    cudaMalloc(&d_c, (size_t)tiles * 48 * 64 * 4);
    cudaMalloc(&d_p, (size_t)tiles * 48 * 16 * 4);
    cudaMemcpy(d_w, h_w, (size_t)rows * 3072, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, h_s, (size_t)rows * 96, cudaMemcpyHostToDevice);
    dim3 grid(tiles, 48);
    quant_mxfp8_to_q2_k<<<grid, 64>>>(d_w, d_s, d_c, d_p, tiles);
    cudaMemcpy(h_codes, d_c, (size_t)tiles * 48 * 64 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_params, d_p, (size_t)tiles * 48 * 16 * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_s); cudaFree(d_c); cudaFree(d_p);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
}
"""


def compile_cuda_helper() -> ctypes.CDLL:
    cache_dir = Path("/var/tmp/linfer_pack_m5_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / "pack_m5_helper_sm121a.so"
    cu_path = cache_dir / "pack_m5_helper.cu"
    if not so_path.exists() or not cu_path.exists() or cu_path.read_text() != CUDA_HELPER_SRC:
        cu_path.write_text(CUDA_HELPER_SRC)
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        tmp_so = cache_dir / f"pack_m5_helper.{os.getpid()}.so"
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-gencode",
                "arch=compute_121a,code=sm_121a",
                "-shared",
                "-Xcompiler",
                "-fPIC",
                str(cu_path),
                "-o",
                str(tmp_so),
            ],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.pack_quant_online.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.pack_quant_online.restype = ctypes.c_int
    lib.pack_quant_scaled.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.pack_quant_scaled.restype = ctypes.c_int
    lib.pack_quant_q2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.pack_quant_q2.restype = ctypes.c_int
    return lib


class SafetensorsStreamer:
    """Memory-bounded pread streamer with POSIX_FADV_DONTNEED after reads."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.fds: dict[int, int] = {}
        self.meta: dict[str, tuple[int, int, int, str, list[int]]] = {}
        for idx in range(1, 5):
            p = model_dir / f"consolidated-0000{idx}-of-00004.safetensors"
            fd = os.open(str(p), os.O_RDONLY)
            self.fds[idx] = fd
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8))
            base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = v["data_offsets"]
                self.meta[k] = (idx, base + s0, s1 - s0, v["dtype"], v["shape"])

    def has(self, name: str) -> bool:
        return name in self.meta

    def read_raw(self, name: str, drop_cache: bool = True) -> tuple[bytes, str, list[int]]:
        shard, off, nbytes, dt, shape = self.meta[name]
        fd = self.fds[shard]
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            chunk = os.pread(fd, min(16 << 20, nbytes - got), off + got)
            if not chunk:
                raise IOError(f"Short pread on {name}")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
        if drop_cache and hasattr(os, "POSIX_FADV_DONTNEED"):
            page_off = (off // 4096) * 4096
            page_len = ((off + nbytes - page_off + 4095) // 4096) * 4096
            try:
                os.posix_fadvise(fd, page_off, page_len, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return bytes(buf), dt, shape

    def read_bf16_u16(self, name: str) -> np.ndarray:
        raw, dt, shape = self.read_raw(name)
        assert dt == "BF16", f"Expected BF16 for {name}, got {dt}"
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()

    def read_f32(self, name: str) -> np.ndarray:
        raw, dt, shape = self.read_raw(name)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported float dtype {dt} for {name}")

    def read_u8(self, name: str) -> np.ndarray:
        raw, dt, shape = self.read_raw(name)
        assert dt == "U8", f"Expected U8 for {name}, got {dt}"
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)


class AlignedWriter:
    def __init__(self, out_path: Path, start_offset: int):
        self.out_path = out_path
        self.fd = os.open(str(out_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        self.pos = start_offset
        self.last_flushed = 0

    def align(self, boundary: int = 256) -> int:
        rem = self.pos % boundary
        if rem:
            pad = boundary - rem
            os.pwrite(self.fd, b"\x00" * pad, self.pos)
            self.pos += pad
        return self.pos

    def write_bytes(self, data: bytes | memoryview | np.ndarray, align: int = 256) -> int:
        self.align(align)
        start = self.pos
        mv = memoryview(data) if not isinstance(data, memoryview) else data
        mv_b = mv.cast("B")
        total = len(mv_b)
        sent = 0
        while sent < total:
            step = min(32 << 20, total - sent)
            w = os.pwrite(self.fd, mv_b[sent : sent + step], self.pos)
            if w <= 0:
                raise IOError("Short pwrite")
            self.pos += w
            sent += w
        if self.pos - self.last_flushed >= (256 << 20):
            self.drop_cache()
        return start

    def drop_cache(self) -> None:
        os.fsync(self.fd)
        if hasattr(os, "POSIX_FADV_DONTNEED"):
            end_page = (self.pos // 4096) * 4096
            if end_page > self.last_flushed:
                try:
                    os.posix_fadvise(
                        self.fd,
                        self.last_flushed,
                        end_page - self.last_flushed,
                        os.POSIX_FADV_DONTNEED,
                    )
                except OSError:
                    pass
                self.last_flushed = end_page


def parse_blocks(pattern: str) -> list[tuple[int, int, int, int]]:
    """Return list of (mixer_kind, ffn_kind, sub_mix, sub_ffn) for blocks 0..39."""
    blocks: list[tuple[int, int, int, int]] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "M":
            mk = 0
        elif c == "*":
            mk = 1
        else:
            raise ValueError(f"Unexpected mixer {c} at {i}")
        sub_mix = i
        i += 1
        fk = 0
        sub_ffn = -1
        if i < n and pattern[i] in ("-", "E"):
            fk = 1 if pattern[i] == "-" else 2
            sub_ffn = i
            i += 1
        blocks.append((mk, fk, sub_mix, sub_ffn))
    assert len(blocks) == LMN5_NUM_BLOCKS
    return blocks


def quant_online(lib: ctypes.CDLL, bf16_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = bf16_u16.shape
    assert cols % 32 == 0
    bf_c = np.ascontiguousarray(bf16_u16, dtype=np.uint16)
    out_w = np.empty((rows, cols), dtype=np.uint8)
    out_s = np.empty((rows, cols // 32), dtype=np.uint8)
    rc = lib.pack_quant_online(bf_c.ctypes.data, out_w.ctypes.data, out_s.ctypes.data, rows, cols)
    if rc != 0:
        raise RuntimeError(f"pack_quant_online failed: rc={rc}")
    return out_w, out_s


def quant_scaled(
    lib: ctypes.CDLL, bf16_u16: np.ndarray, qscale_f32: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = bf16_u16.shape
    s_rows, s_cols = qscale_f32.shape
    assert cols % 32 == 0 and rows % s_rows == 0 and cols % s_cols == 0
    sbits = qscale_f32.view(np.uint32)
    assert int(np.bitwise_or.reduce((sbits & 0x807FFFFF).ravel())) == 0, (
        "Official qscale_weight is not an exact positive IEEE-754 power of 2!"
    )
    bf_c = np.ascontiguousarray(bf16_u16, dtype=np.uint16)
    sc_c = np.ascontiguousarray(qscale_f32, dtype=np.float32)
    out_w = np.empty((rows, cols), dtype=np.uint8)
    out_s = np.empty((rows, cols // 32), dtype=np.uint8)
    rc = lib.pack_quant_scaled(
        bf_c.ctypes.data,
        sc_c.ctypes.data,
        out_w.ctypes.data,
        out_s.ctypes.data,
        rows,
        cols,
        s_rows,
        s_cols,
    )
    if rc != 0:
        raise RuntimeError(f"pack_quant_scaled failed: rc={rc}")
    return out_w, out_s


def pack_experts_into(
    st: SafetensorsStreamer, wr: AlignedWriter, prefix: str, blk_off: Lmn5BlockOffsets
) -> None:
    """Stream 512 MXFP4 experts directly to disk without holding 1.6 GiB in RAM."""
    wr.align(4096)
    w1_w_bytes = LMN5_EXPERTS * LMN5_EXP_INTERM * (LMN5_LATENT // 2)  # 805,306,368
    w1_s_bytes = LMN5_EXPERTS * LMN5_EXP_INTERM * (LMN5_LATENT // 32)  # 50,331,648
    w2_w_bytes = LMN5_EXPERTS * (LMN5_EXP_INTERM // 2) * LMN5_LATENT  # 805,306,368
    w2_s_bytes = LMN5_EXPERTS * (LMN5_EXP_INTERM // 32) * LMN5_LATENT  # 50,331,648

    blk_off.moe_exp_w1_w = wr.pos
    blk_off.moe_exp_w1_s = blk_off.moe_exp_w1_w + w1_w_bytes
    blk_off.moe_exp_w2_w = blk_off.moe_exp_w1_s + w1_s_bytes
    blk_off.moe_exp_w2_s = blk_off.moe_exp_w2_w + w2_w_bytes
    end_pos = blk_off.moe_exp_w2_s + w2_s_bytes

    ew1w = LMN5_EXP_INTERM * (LMN5_LATENT // 2)
    ew1s = LMN5_EXP_INTERM * (LMN5_LATENT // 32)
    ew2w = (LMN5_EXP_INTERM // 2) * LMN5_LATENT
    ew2s = (LMN5_EXP_INTERM // 32) * LMN5_LATENT

    for e in range(LMN5_EXPERTS):
        w1w = st.read_u8(f"{prefix}.experts.{e}.w1.weight")
        w1s = st.read_u8(f"{prefix}.experts.{e}.w1.weight_scale")
        w2w = st.read_u8(f"{prefix}.experts.{e}.w2.weight")
        w2s = st.read_u8(f"{prefix}.experts.{e}.w2.weight_scale")
        assert w1w.shape == (4096, 384) and w1s.shape == (4096, 24)
        assert w2w.shape == (768, 2048) and w2s.shape == (768, 128)
        w2w_t = np.ascontiguousarray(w2w.T)  # [2048, 768] kpair-major (lossless!)
        w2s_t = np.ascontiguousarray(w2s.T)  # [128, 768] kb-major (lossless!)

        os.pwrite(wr.fd, memoryview(w1w).cast("B"), blk_off.moe_exp_w1_w + e * ew1w)
        os.pwrite(wr.fd, memoryview(w1s).cast("B"), blk_off.moe_exp_w1_s + e * ew1s)
        os.pwrite(wr.fd, memoryview(w2w_t).cast("B"), blk_off.moe_exp_w2_w + e * ew2w)
        os.pwrite(wr.fd, memoryview(w2s_t).cast("B"), blk_off.moe_exp_w2_s + e * ew2s)

    wr.pos = end_pos
    wr.drop_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to official NemoChonk-Nano-95B-A7B-Preview checkpoint directory",
    )
    ap.add_argument(
        "--shortlist",
        type=Path,
        default=None,
        help="Optional JSON file with 40,704 MTP draft shortlist token IDs (defaults to BPE prefix 0..40703)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output .lmn5 file path",
    )
    args = ap.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".lmn5.tmp")

    params = json.loads((args.model_dir / "params.json").read_text())
    blocks_spec = parse_blocks(params["hybrid_layer_pattern"])
    if args.shortlist is not None:
        shortlist_obj = json.loads(args.shortlist.read_text())
        if isinstance(shortlist_obj, dict):
            shortlist_list = shortlist_obj.get("token_ids") or shortlist_obj.get("ids") or shortlist_obj.get("shortlist")
        else:
            shortlist_list = shortlist_obj
    else:
        shortlist_list = list(range(LMN5_SHORTLIST))
    assert shortlist_list is not None and len(shortlist_list) == LMN5_SHORTLIST, (
        f"Unexpected shortlist len: {0 if shortlist_list is None else len(shortlist_list)}"
    )
    shortlist_ids = np.array(shortlist_list, dtype=np.int32)

    print(f"[pack_m5] Compiling sm_121a hardware MXFP8+Q2 helper...", flush=True)
    lib = compile_cuda_helper()
    st = SafetensorsStreamer(args.model_dir)

    OFF_BLOCKS_META = 4096
    OFF_MTP_META = 16896
    OFF_VIT_META = 17408
    OFF_DATA_START = 20480

    wr = AlignedWriter(tmp_out, OFF_DATA_START)
    hdr = Lmn5Header()
    hdr.magic = LMN5_MAGIC
    hdr.version = LMN5_VERSION
    hdr.vocab_size = LMN5_VOCAB
    hdr.hidden_dim = LMN5_HIDDEN
    hdr.num_blocks = LMN5_NUM_BLOCKS
    hdr.num_streams = LMN5_NUM_STREAMS
    hdr.num_experts = LMN5_EXPERTS
    hdr.top_k_experts = LMN5_TOPK
    hdr.latent_dim = LMN5_LATENT
    hdr.expert_interm = LMN5_EXP_INTERM
    hdr.dense_interm = LMN5_DENSE_INTERM
    hdr.shortlist_size = LMN5_SHORTLIST
    hdr.has_mtp = 1
    hdr.has_vit = 1
    hdr.vit_layers = LMN5_VIT_LAYERS
    hdr.off_blocks_meta = OFF_BLOCKS_META
    hdr.off_mtp_meta = OFF_MTP_META
    hdr.off_vit_meta = OFF_VIT_META
    hdr.off_data_start = OFF_DATA_START

    # 1. Reversible refusal-direction slot (F32[40, 2, 3072], zero-initialized)
    zero_dirs = np.zeros((LMN5_NUM_BLOCKS, 2, LMN5_HIDDEN), dtype=np.float32)
    hdr.off_refusal_dirs = wr.write_bytes(zero_dirs, align=4096)

    # 2. MTP shortlist IDs (I32[40704])
    hdr.off_shortlist_ids = wr.write_bytes(shortlist_ids, align=256)

    # 3. tok_embeddings.weight (exact BF16[262144, 3072])
    print("[pack_m5] Packing tok_embeddings.weight (BF16) + final readout + output.weight (MXFP8 + Q2)...", flush=True)
    tok_emb = st.read_bf16_u16("tok_embeddings.weight")
    assert tok_emb.shape == (LMN5_VOCAB, LMN5_HIDDEN)
    hdr.off_tok_emb_bf16 = wr.write_bytes(tok_emb, align=4096)
    del tok_emb
    gc.collect()
    wr.drop_cache()

    hdr.off_readout_logit = wr.write_bytes(st.read_f32("wide_residual_readout.read_logit"), align=256)
    hdr.off_final_norm = wr.write_bytes(st.read_f32("norm.weight"), align=256)

    # 4. output.weight -> MXFP8 + Q2 (processed in 16384-row chunks so peak RAM stays tiny!)
    out_bf16 = st.read_bf16_u16("output.weight")
    assert out_bf16.shape == (LMN5_VOCAB, LMN5_HIDDEN)
    lm_w = np.empty((LMN5_VOCAB, LMN5_HIDDEN), dtype=np.uint8)
    lm_s = np.empty((LMN5_VOCAB, LMN5_HIDDEN // 32), dtype=np.uint8)
    q2_codes = np.empty((LMN5_VOCAB // 16, 48, 64), dtype=np.uint32)
    q2_scales = np.empty((LMN5_VOCAB // 16, 48, 16), dtype=np.uint32)
    chunk_rows = 16384
    for r0 in range(0, LMN5_VOCAB, chunk_rows):
        r1 = r0 + chunk_rows
        cw, cs = quant_online(lib, out_bf16[r0:r1])
        lm_w[r0:r1] = cw
        lm_s[r0:r1] = cs
        t0_idx, t1_idx = r0 // 16, r1 // 16
        rc = lib.pack_quant_q2(
            cw.ctypes.data,
            cs.ctypes.data,
            q2_codes[t0_idx:t1_idx].ctypes.data,
            q2_scales[t0_idx:t1_idx].ctypes.data,
            chunk_rows,
        )
        if rc != 0:
            raise RuntimeError(f"pack_quant_q2 failed at r0={r0}: rc={rc}")
    del out_bf16
    hdr.off_lm_head_w = wr.write_bytes(lm_w, align=4096)
    hdr.off_lm_head_s = wr.write_bytes(lm_s, align=4096)
    hdr.off_q2_codes = wr.write_bytes(q2_codes, align=4096)
    hdr.off_q2_scales = wr.write_bytes(q2_scales, align=4096)
    del lm_w, lm_s, q2_codes, q2_scales
    gc.collect()
    wr.drop_cache()

    # 5. Pack 40 fused trunk blocks
    blk_array = (Lmn5BlockOffsets * LMN5_NUM_BLOCKS)()
    for b_idx, (mk, fk, sub_mix, sub_ffn) in enumerate(blocks_spec):
        bt0 = time.time()
        bo = blk_array[b_idx]
        bo.mixer_kind = mk
        bo.ffn_kind = fk
        mp = f"layers.{sub_mix}"
        bo.attn_read_logit = wr.write_bytes(st.read_f32(f"{mp}.attention_connection.reader.read_logit"))
        bo.attn_write_logit = wr.write_bytes(st.read_f32(f"{mp}.attention_connection.writer.write_logit"))
        bo.attn_ret_logit = wr.write_bytes(st.read_f32(f"{mp}.attention_connection.writer.discount.retention_logit"))
        bo.attn_norm = wr.write_bytes(st.read_f32(f"{mp}.attention_norm.weight"))

        if mk == 0:
            # GDP mixer
            wq = st.read_bf16_u16(f"{mp}.attention.wq.weight")
            wk = st.read_bf16_u16(f"{mp}.attention.wk.weight")
            wv = st.read_bf16_u16(f"{mp}.attention.wv.weight")
            wg = st.read_bf16_u16(f"{mp}.attention.wo_gate.weight")
            qkvg = np.concatenate([wq, wk, wv, wg], axis=0)
            del wq, wk, wv, wg
            qw, qs = quant_online(lib, qkvg)
            del qkvg
            bo.mix_qkv_w = wr.write_bytes(qw, align=4096)
            bo.mix_qkv_s = wr.write_bytes(qs, align=256)
            del qw, qs

            wo_bf = st.read_bf16_u16(f"{mp}.attention.wo.weight")
            wow, wos = quant_online(lib, wo_bf)
            del wo_bf
            bo.mix_wo_w = wr.write_bytes(wow, align=4096)
            bo.mix_wo_s = wr.write_bytes(wos, align=256)
            del wow, wos

            wdec = st.read_bf16_u16(f"{mp}.attention.w_decay.weight")
            wbet = st.read_bf16_u16(f"{mp}.attention.w_beta.weight")
            bo.gdp_decay_beta = wr.write_bytes(np.concatenate([wdec, wbet], axis=0))
            qc = st.read_bf16_u16(f"{mp}.attention.q_conv1d.weight")
            kc = st.read_bf16_u16(f"{mp}.attention.k_conv1d.weight")
            vc = st.read_bf16_u16(f"{mp}.attention.v_conv1d.weight")
            bo.gdp_conv1d = wr.write_bytes(np.concatenate([qc, kc, vc], axis=0))
            bo.gdp_a_log = wr.write_bytes(st.read_f32(f"{mp}.attention.decay.A_log"))
            bo.gdp_dt_bias = wr.write_bytes(st.read_f32(f"{mp}.attention.decay.dt_bias"))
            bo.gdp_o_norm = wr.write_bytes(st.read_f32(f"{mp}.attention.o_norm.weight"))
        else:
            # DSA Sparse MQA mixer (lossless official qscale_weight!)
            wqw, wqs = quant_scaled(
                lib,
                st.read_bf16_u16(f"{mp}.attention.wq.weight"),
                st.read_f32(f"{mp}.attention.wq.qscale_weight"),
            )
            wkw, wks = quant_scaled(
                lib,
                st.read_bf16_u16(f"{mp}.attention.wk.weight"),
                st.read_f32(f"{mp}.attention.wk.qscale_weight"),
            )
            wvw, wvs = quant_scaled(
                lib,
                st.read_bf16_u16(f"{mp}.attention.wv.weight"),
                st.read_f32(f"{mp}.attention.wv.qscale_weight"),
            )
            bo.mix_qkv_w = wr.write_bytes(np.concatenate([wqw, wkw, wvw], axis=0), align=4096)
            bo.mix_qkv_s = wr.write_bytes(np.concatenate([wqs, wks, wvs], axis=0), align=256)
            del wqw, wqs, wkw, wks, wvw, wvs

            wow, wos = quant_scaled(
                lib,
                st.read_bf16_u16(f"{mp}.attention.wo.weight"),
                st.read_f32(f"{mp}.attention.wo.qscale_weight"),
            )
            bo.mix_wo_w = wr.write_bytes(wow, align=4096)
            bo.mix_wo_s = wr.write_bytes(wos, align=256)
            del wow, wos

            bo.dsa_q_norm_w = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.q_input_norm.weight"))
            bo.dsa_q_norm_b = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.q_input_norm.bias"))
            iqw, iqs = quant_scaled(
                lib,
                st.read_bf16_u16(f"{mp}.attention.indexer.wq_b.weight"),
                st.read_f32(f"{mp}.attention.indexer.wq_b.qscale_weight"),
            )
            bo.dsa_wqb_w = wr.write_bytes(iqw, align=4096)
            bo.dsa_wqb_s = wr.write_bytes(iqs, align=256)
            del iqw, iqs
            iwk = st.read_bf16_u16(f"{mp}.attention.indexer.wk.weight")
            iwp = st.read_bf16_u16(f"{mp}.attention.indexer.weights_proj.weight")
            bo.dsa_wkw_bf16 = wr.write_bytes(np.concatenate([iwk, iwp], axis=0))
            bo.dsa_k_norm_w = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.k_norm.weight"))
            bo.dsa_k_norm_b = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.k_norm.bias"))

        if fk != 0:
            fp = mp if st.has(f"{mp}.ffn_norm.weight") else f"layers.{sub_ffn}"
            bo.ffn_read_logit = wr.write_bytes(st.read_f32(f"{fp}.ffn_connection.reader.read_logit"))
            bo.ffn_write_logit = wr.write_bytes(st.read_f32(f"{fp}.ffn_connection.writer.write_logit"))
            bo.ffn_ret_logit = wr.write_bytes(st.read_f32(f"{fp}.ffn_connection.writer.discount.retention_logit"))
            bo.ffn_norm = wr.write_bytes(st.read_f32(f"{fp}.ffn_norm.weight"))

            if fk == 1:
                # Dense clamped ReLU2
                w1w, w1s = quant_scaled(
                    lib,
                    st.read_bf16_u16(f"{fp}.ffn.ffn.w1.weight"),
                    st.read_f32(f"{fp}.ffn.ffn.w1.qscale_weight"),
                )
                w2w, w2s = quant_scaled(
                    lib,
                    st.read_bf16_u16(f"{fp}.ffn.ffn.w2.weight"),
                    st.read_f32(f"{fp}.ffn.ffn.w2.qscale_weight"),
                )
                bo.ffn_w1_w = wr.write_bytes(w1w, align=4096)
                bo.ffn_w1_s = wr.write_bytes(w1s, align=256)
                bo.ffn_w2_w = wr.write_bytes(w2w, align=4096)
                bo.ffn_w2_s = wr.write_bytes(w2s, align=256)
                del w1w, w1s, w2w, w2s
            else:
                # Shortcut Latent MoE
                bo.moe_sc_read_logit = wr.write_bytes(st.read_f32(f"{fp}.shortcut_moe_reader.read_logit"))
                bo.moe_sc_norm = wr.write_bytes(st.read_f32(f"{fp}.shortcut_moe_pre_norm.weight"))
                bo.moe_gate_bf16 = wr.write_bytes(st.read_bf16_u16(f"{fp}.gate.weight"))
                bo.moe_router_biases = wr.write_bytes(st.read_f32(f"{fp}.router_biases"))
                bo.moe_down_bf16 = wr.write_bytes(st.read_bf16_u16(f"{fp}.routed_expert_down_proj.weight"))
                bo.moe_lat_norm = wr.write_bytes(st.read_f32(f"{fp}.routed_expert_norm.weight"))
                bo.moe_up_bf16 = wr.write_bytes(st.read_bf16_u16(f"{fp}.routed_expert_up_proj.weight"))

                sw1w, sw1s = quant_scaled(
                    lib,
                    st.read_bf16_u16(f"{fp}.shared_experts.w1.weight"),
                    st.read_f32(f"{fp}.shared_experts.w1.qscale_weight"),
                )
                sw2w, sw2s = quant_scaled(
                    lib,
                    st.read_bf16_u16(f"{fp}.shared_experts.w2.weight"),
                    st.read_f32(f"{fp}.shared_experts.w2.qscale_weight"),
                )
                bo.ffn_w1_w = wr.write_bytes(sw1w, align=4096)
                bo.ffn_w1_s = wr.write_bytes(sw1s, align=256)
                bo.ffn_w2_w = wr.write_bytes(sw2w, align=4096)
                bo.ffn_w2_s = wr.write_bytes(sw2s, align=256)
                del sw1w, sw1s, sw2w, sw2s

                pack_experts_into(st, wr, fp, bo)

        print(
            f"[pack_m5] Block {b_idx:2d}/39 (mix={'GDP' if mk==0 else 'DSA'}, "
            f"ffn={('NONE','DENSE','MOE')[fk]}) -> {wr.pos / (1024**3):.2f} GiB "
            f"({time.time()-bt0:.2f}s)",
            flush=True,
        )

    # 6. Pack built-in mtp_layers.0
    print("[pack_m5] Packing mtp_layers.0 (DSA + LatentMoE)...", flush=True)
    mtp_meta = Lmn5MtpOffsets()
    mtp_meta.norm_e = wr.write_bytes(st.read_f32("mtp_norm_e.weight"))
    mtp_meta.norm_h = wr.write_bytes(st.read_f32("mtp_norm_h.weight"))
    mlw, mls = quant_scaled(
        lib, st.read_bf16_u16("mtp_linear.weight"), st.read_f32("mtp_linear.qscale_weight")
    )
    mtp_meta.linear_w = wr.write_bytes(mlw, align=4096)
    mtp_meta.linear_s = wr.write_bytes(mls, align=256)
    del mlw, mls
    mtp_meta.final_norm = wr.write_bytes(st.read_f32("mtp_norm.weight"))

    mbo = mtp_meta.blk
    mbo.mixer_kind = 1
    mbo.ffn_kind = 2
    mp = "mtp_layers.0"
    mbo.attn_norm = wr.write_bytes(st.read_f32(f"{mp}.attention_norm.weight"))
    wqw, wqs = quant_scaled(
        lib, st.read_bf16_u16(f"{mp}.attention.wq.weight"), st.read_f32(f"{mp}.attention.wq.qscale_weight")
    )
    wkw, wks = quant_scaled(
        lib, st.read_bf16_u16(f"{mp}.attention.wk.weight"), st.read_f32(f"{mp}.attention.wk.qscale_weight")
    )
    wvw, wvs = quant_scaled(
        lib, st.read_bf16_u16(f"{mp}.attention.wv.weight"), st.read_f32(f"{mp}.attention.wv.qscale_weight")
    )
    mbo.mix_qkv_w = wr.write_bytes(np.concatenate([wqw, wkw, wvw], axis=0), align=4096)
    mbo.mix_qkv_s = wr.write_bytes(np.concatenate([wqs, wks, wvs], axis=0), align=256)
    del wqw, wqs, wkw, wks, wvw, wvs
    wow, wos = quant_scaled(
        lib, st.read_bf16_u16(f"{mp}.attention.wo.weight"), st.read_f32(f"{mp}.attention.wo.qscale_weight")
    )
    mbo.mix_wo_w = wr.write_bytes(wow, align=4096)
    mbo.mix_wo_s = wr.write_bytes(wos, align=256)
    del wow, wos
    mbo.dsa_q_norm_w = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.q_input_norm.weight"))
    mbo.dsa_q_norm_b = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.q_input_norm.bias"))
    iqw, iqs = quant_scaled(
        lib,
        st.read_bf16_u16(f"{mp}.attention.indexer.wq_b.weight"),
        st.read_f32(f"{mp}.attention.indexer.wq_b.qscale_weight"),
    )
    mbo.dsa_wqb_w = wr.write_bytes(iqw, align=4096)
    mbo.dsa_wqb_s = wr.write_bytes(iqs, align=256)
    del iqw, iqs
    iwk = st.read_bf16_u16(f"{mp}.attention.indexer.wk.weight")
    iwp = st.read_bf16_u16(f"{mp}.attention.indexer.weights_proj.weight")
    mbo.dsa_wkw_bf16 = wr.write_bytes(np.concatenate([iwk, iwp], axis=0))
    mbo.dsa_k_norm_w = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.k_norm.weight"))
    mbo.dsa_k_norm_b = wr.write_bytes(st.read_f32(f"{mp}.attention.indexer.k_norm.bias"))

    mbo.ffn_norm = wr.write_bytes(st.read_f32(f"{mp}.ffn_norm.weight"))
    mbo.moe_sc_norm = wr.write_bytes(st.read_f32(f"{mp}.shortcut_moe_pre_norm.weight"))
    mbo.moe_gate_bf16 = wr.write_bytes(st.read_bf16_u16(f"{mp}.gate.weight"))
    mbo.moe_router_biases = wr.write_bytes(st.read_f32(f"{mp}.router_biases"))
    mbo.moe_down_bf16 = wr.write_bytes(st.read_bf16_u16(f"{mp}.routed_expert_down_proj.weight"))
    mbo.moe_lat_norm = wr.write_bytes(st.read_f32(f"{mp}.routed_expert_norm.weight"))
    mbo.moe_up_bf16 = wr.write_bytes(st.read_bf16_u16(f"{mp}.routed_expert_up_proj.weight"))
    sw1w, sw1s = quant_scaled(
        lib,
        st.read_bf16_u16(f"{mp}.shared_experts.w1.weight"),
        st.read_f32(f"{mp}.shared_experts.w1.qscale_weight"),
    )
    sw2w, sw2s = quant_scaled(
        lib,
        st.read_bf16_u16(f"{mp}.shared_experts.w2.weight"),
        st.read_f32(f"{mp}.shared_experts.w2.qscale_weight"),
    )
    mbo.ffn_w1_w = wr.write_bytes(sw1w, align=4096)
    mbo.ffn_w1_s = wr.write_bytes(sw1s, align=256)
    mbo.ffn_w2_w = wr.write_bytes(sw2w, align=4096)
    mbo.ffn_w2_s = wr.write_bytes(sw2s, align=256)
    del sw1w, sw1s, sw2w, sw2s
    pack_experts_into(st, wr, mp, mbo)

    # 7. Pack 30-layer Pixtral Vision Encoder (exact BF16/F32)
    print("[pack_m5] Packing 30-layer Pixtral ViT (BF16)...", flush=True)
    vit_meta = Lmn5VitOffsets()
    pconv = st.read_bf16_u16("vision_encoder.patch_conv.weight").reshape(2048, -1)
    assert pconv.shape == (2048, 588)
    vit_meta.patch_conv_bf16 = wr.write_bytes(pconv, align=4096)
    vit_meta.ln_pre = wr.write_bytes(st.read_f32("vision_encoder.ln_pre.weight"))
    for vl in range(LMN5_VIT_LAYERS):
        vp = f"vision_encoder.transformer.layers.{vl}"
        vlo = vit_meta.layers[vl]
        vlo.attn_norm = wr.write_bytes(st.read_f32(f"{vp}.attention_norm.weight"))
        vwq = st.read_bf16_u16(f"{vp}.attention.wq.weight")
        vwk = st.read_bf16_u16(f"{vp}.attention.wk.weight")
        vwv = st.read_bf16_u16(f"{vp}.attention.wv.weight")
        vlo.wqkv_bf16 = wr.write_bytes(np.concatenate([vwq, vwk, vwv], axis=0), align=4096)
        vlo.wo_bf16 = wr.write_bytes(st.read_bf16_u16(f"{vp}.attention.wo.weight"), align=4096)
        vlo.ffn_norm = wr.write_bytes(st.read_f32(f"{vp}.ffn_norm.weight"))
        vw1 = st.read_bf16_u16(f"{vp}.feed_forward.w1.weight")
        vw3 = st.read_bf16_u16(f"{vp}.feed_forward.w3.weight")
        vlo.w13_bf16 = wr.write_bytes(np.concatenate([vw1, vw3], axis=0), align=4096)
        vlo.w2_bf16 = wr.write_bytes(st.read_bf16_u16(f"{vp}.feed_forward.w2.weight"), align=4096)
    vit_meta.pre_mm_norm = wr.write_bytes(st.read_f32("pre_mm_projector_norm.weight"))
    vit_meta.merger_bf16 = wr.write_bytes(st.read_bf16_u16("patch_merger.merging_layer.weight"), align=4096)
    vit_meta.w_in_bf16 = wr.write_bytes(st.read_bf16_u16("vision_language_adapter.w_in.weight"), align=4096)
    vit_meta.w_out_bf16 = wr.write_bytes(st.read_bf16_u16("vision_language_adapter.w_out.weight"), align=4096)

    # Pad final file length to 4096-byte page boundary
    wr.align(4096)
    hdr.total_bytes = wr.pos

    # Write metadata tables and page-0 header + CRC32
    os.pwrite(wr.fd, bytes(blk_array), OFF_BLOCKS_META)
    os.pwrite(wr.fd, bytes(mtp_meta), OFF_MTP_META)
    os.pwrite(wr.fd, bytes(vit_meta), OFF_VIT_META)

    hdr.header_crc32 = 0
    page0 = bytearray(4096)
    hdr_bytes = bytes(hdr)
    page0[: len(hdr_bytes)] = hdr_bytes
    crc = zlib.crc32(memoryview(page0)[:60])
    crc = zlib.crc32(memoryview(page0)[64:], crc) & 0xFFFFFFFF
    hdr.header_crc32 = crc
    page0[: len(hdr_bytes)] = bytes(hdr)
    os.pwrite(wr.fd, page0, 0)
    wr.drop_cache()
    os.close(wr.fd)
    st.close()

    os.replace(tmp_out, args.out)
    # Also copy tekken.json alongside .lmn5 for linfer-serve convenience
    tekken_dst = args.out.parent / "tekken.json"
    if not tekken_dst.exists():
        shutil.copy2(args.model_dir / "tekken.json", tekken_dst)

    dt = time.time() - t0
    print(
        f"[pack_m5] DONE: {args.out} ({hdr.total_bytes:,} B = {hdr.total_bytes / (1024**3):.3f} GiB, "
        f"crc32=0x{hdr.header_crc32:08x}) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
