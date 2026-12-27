#!/usr/bin/env python3
"""
Pack Qwen4-VL / Qwen3.5-VL (LightOnOCR-3) Vision Transformer weights into a
CRC32-signed `LVIT` v1 `.linfer.vit` sidecar consumed by `cuda/vit.h`.

Supports:
  1. `--basalt PATH.basalt --out PATH.linfer.vit` (`vision/mmproj` GGUF section)
  2. `--hf-dir PATH_TO_HF_DIR --out PATH.linfer.vit` (`model.visual.*` safetensors)
"""
from __future__ import annotations
import argparse
import json
import os
import struct
import time
import zlib
from pathlib import Path
import numpy as np


def align256(buf: bytearray) -> None:
    rem = len(buf) & 255
    if rem:
        buf.extend(b"\x00" * (256 - rem))


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + (np.uint32(0x7FFF) + lsb)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> 16).astype(np.uint16)
    if np.any(nan_mask):
        out[nan_mask] = ((u32[nan_mask] >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return out


def parse_gguf(gguf: bytes) -> tuple[dict[str, object], dict[str, tuple[tuple[int, ...], int, int]], int]:
    off = 0
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", gguf, off)
    assert magic == b"GGUF" and ver in (2, 3), f"unexpected GGUF {magic!r} v{ver}"
    off += 24

    def read_str(b: bytes, o: int) -> tuple[str, int]:
        ln, = struct.unpack_from("<Q", b, o)
        o += 8
        return b[o:o + ln].decode("utf-8", "replace"), o + ln

    def read_val(b: bytes, o: int, t: int) -> tuple[object, int]:
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            fmt = {
                0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
            }[t]
            v, = struct.unpack_from(fmt, b, o)
            return v, o + sz[t]
        if t == 8:
            return read_str(b, o)
        if t == 9:
            et, n = struct.unpack_from("<IQ", b, o)
            o += 12
            arr = []
            for _ in range(n):
                v, o = read_val(b, o, et)
                arr.append(v)
            return arr, o
        raise ValueError(f"unsupported GGUF kv type {t}")

    kv: dict[str, object] = {}
    for _ in range(n_kv):
        k, off = read_str(gguf, off)
        t, = struct.unpack_from("<I", gguf, off)
        off += 4
        kv[k], off = read_val(gguf, off, t)

    tinfo: dict[str, tuple[tuple[int, ...], int, int]] = {}
    for _ in range(n_tensors):
        name, off = read_str(gguf, off)
        nd, = struct.unpack_from("<I", gguf, off)
        off += 4
        dims = struct.unpack_from(f"<{nd}Q", gguf, off)
        off += 8 * nd
        tt, toff = struct.unpack_from("<IQ", gguf, off)
        off += 12
        tinfo[name] = (dims, tt, toff)
    align = int(kv.get("general.alignment", 32))
    data_base = (off + align - 1) & ~(align - 1)
    return kv, tinfo, data_base


def pack_from_basalt(basalt_path: Path) -> tuple[tuple[int, ...], bytearray]:
    with basalt_path.open("rb") as f:
        hdr = f.read(64)
        magic, ver, nsec, _ = struct.unpack("<8sIIQ", hdr[:24])
        assert magic == b"BASALTMF" and ver == 2, f"unexpected basalt {magic!r} v{ver}"
        secs = {}
        for _ in range(nsec):
            ent = f.read(128)
            nm = ent[:64].split(b"\x00", 1)[0].decode()
            secs[nm] = struct.unpack("<QQ", ent[64:80])
        voff, vln = secs["vision/mmproj"]
        f.seek(voff)
        gguf = f.read(vln)

    kv, tinfo, data_base = parse_gguf(gguf)
    depth = int(kv["clip.vision.block_count"])
    hidden = int(kv["clip.vision.embedding_length"])
    ffn_dim = int(kv["clip.vision.feed_forward_length"])
    num_heads = int(kv["clip.vision.attention.head_count"])
    patch_size = int(kv["clip.vision.patch_size"])
    merge_size = int(kv["clip.vision.spatial_merge_size"])
    out_dim = int(kv["clip.vision.projection_dim"])
    pos_dims = tuple(reversed(tinfo["v.position_embd.weight"][0]))
    num_pos = pos_dims[0]
    pos_grid = int(round(num_pos ** 0.5))
    assert pos_grid * pos_grid == num_pos and pos_dims[1] == hidden

    def get_f32(name: str, expected: tuple[int, ...]) -> np.ndarray:
        dims, tt, toff = tinfo[name]
        shape = tuple(reversed(dims))
        assert shape == expected, f"{name}: got {shape}, expected {expected}"
        nel = int(np.prod(shape))
        p = data_base + toff
        if tt == 0:
            return np.frombuffer(gguf, dtype=np.float32, count=nel, offset=p).reshape(shape).copy()
        if tt == 30:
            u16 = np.frombuffer(gguf, dtype=np.uint16, count=nel, offset=p).astype(np.uint32)
            return (u16 << 16).view(np.float32).reshape(shape).copy()
        raise ValueError(f"{name}: unsupported GGUF tensor type {tt}")

    def get_bf16(name: str, expected: tuple[int, ...]) -> np.ndarray:
        dims, tt, toff = tinfo[name]
        shape = tuple(reversed(dims))
        assert shape == expected, f"{name}: got {shape}, expected {expected}"
        nel = int(np.prod(shape))
        p = data_base + toff
        if tt == 30:
            return np.frombuffer(gguf, dtype=np.uint16, count=nel, offset=p).reshape(shape).copy()
        if tt == 0:
            arr = np.frombuffer(gguf, dtype=np.float32, count=nel, offset=p).reshape(shape)
            return f32_to_bf16_u16(arr)
        raise ValueError(f"{name}: unsupported GGUF tensor type {tt}")

    payload = bytearray()
    pw0 = get_f32("v.patch_embd.weight", (hidden, 3, patch_size, patch_size)).astype(np.float64)
    pw1 = get_f32("v.patch_embd.weight.1", (hidden, 3, patch_size, patch_size)).astype(np.float64)
    patch_w = (pw0 + pw1).astype(np.float32).reshape(hidden, 3 * patch_size * patch_size)
    payload.extend(patch_w.tobytes()); align256(payload)
    payload.extend(get_f32("v.patch_embd.bias", (hidden,)).tobytes()); align256(payload)
    payload.extend(get_f32("v.position_embd.weight", (num_pos, hidden)).tobytes()); align256(payload)

    for l in range(depth):
        p = f"v.blk.{l}"
        payload.extend(get_f32(f"{p}.ln1.weight", (hidden,)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.ln1.bias", (hidden,)).tobytes()); align256(payload)
        payload.extend(get_bf16(f"{p}.attn_qkv.weight", (3 * hidden, hidden)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.attn_qkv.bias", (3 * hidden,)).tobytes()); align256(payload)
        payload.extend(get_bf16(f"{p}.attn_out.weight", (hidden, hidden)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.attn_out.bias", (hidden,)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.ln2.weight", (hidden,)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.ln2.bias", (hidden,)).tobytes()); align256(payload)
        payload.extend(get_bf16(f"{p}.ffn_up.weight", (ffn_dim, hidden)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.ffn_up.bias", (ffn_dim,)).tobytes()); align256(payload)
        payload.extend(get_bf16(f"{p}.ffn_down.weight", (hidden, ffn_dim)).tobytes()); align256(payload)
        payload.extend(get_f32(f"{p}.ffn_down.bias", (hidden,)).tobytes()); align256(payload)

    hm = hidden * merge_size * merge_size
    payload.extend(get_f32("v.post_ln.weight", (hidden,)).tobytes()); align256(payload)
    payload.extend(get_f32("v.post_ln.bias", (hidden,)).tobytes()); align256(payload)
    payload.extend(get_bf16("mm.0.weight", (hm, hm)).tobytes()); align256(payload)
    payload.extend(get_f32("mm.0.bias", (hm,)).tobytes()); align256(payload)
    payload.extend(get_bf16("mm.2.weight", (out_dim, hm)).tobytes()); align256(payload)
    payload.extend(get_f32("mm.2.bias", (out_dim,)).tobytes()); align256(payload)

    dims_tuple = (depth, hidden, ffn_dim, num_heads, patch_size, merge_size, pos_grid, out_dim)
    return dims_tuple, payload


def pack_from_hf(hf_dir: Path) -> tuple[tuple[int, ...], bytearray]:
    from safetensors import safe_open
    import torch

    cfg = json.loads((hf_dir / "config.json").read_text())
    vcfg = cfg["vision_config"]
    depth = int(vcfg["depth"])
    hidden = int(vcfg["hidden_size"])
    ffn_dim = int(vcfg["intermediate_size"])
    num_heads = int(vcfg["num_heads"])
    patch_size = int(vcfg["patch_size"])
    merge_size = int(vcfg["spatial_merge_size"])
    num_pos = int(vcfg["num_position_embeddings"])
    pos_grid = int(round(num_pos ** 0.5))
    out_dim = int(vcfg["out_hidden_size"])
    assert pos_grid * pos_grid == num_pos

    idx_file = hf_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        handles = {}

        def load_pt(key: str) -> torch.Tensor:
            cand = [key, f"model.visual.{key}", f"visual.{key}"]
            real = next((c for c in cand if c in wmap), None)
            assert real is not None, f"missing vision key {key}"
            fn = wmap[real]
            if fn not in handles:
                handles[fn] = safe_open(str(hf_dir / fn), framework="pt", device="cpu")
            return handles[fn].get_tensor(real)
    else:
        st_files = sorted(hf_dir.glob("*.safetensors"))
        handles_list = [safe_open(str(p), framework="pt", device="cpu") for p in st_files]
        key_to_h = {}
        for h in handles_list:
            for k in h.keys():
                key_to_h[k] = h

        def load_pt(key: str) -> torch.Tensor:
            cand = [key, f"model.visual.{key}", f"visual.{key}"]
            real = next((c for c in cand if c in key_to_h), None)
            assert real is not None, f"missing vision key {key}"
            return key_to_h[real].get_tensor(real)

    def to_f32_bytes(t: torch.Tensor, expected: tuple[int, ...]) -> bytes:
        assert tuple(t.shape) == expected, f"got {tuple(t.shape)}, expected {expected}"
        return t.detach().float().contiguous().numpy().tobytes()

    def to_bf16_bytes(t: torch.Tensor, expected: tuple[int, ...]) -> bytes:
        assert tuple(t.shape) == expected, f"got {tuple(t.shape)}, expected {expected}"
        return t.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()

    payload = bytearray()
    pw = load_pt("patch_embed.proj.weight").detach().to(torch.float64)
    assert tuple(pw.shape) == (hidden, 3, 2, patch_size, patch_size)
    patch_w = (pw[:, :, 0, :, :] + pw[:, :, 1, :, :]).float().contiguous().view(hidden, 3 * patch_size * patch_size)
    payload.extend(patch_w.numpy().tobytes()); align256(payload)
    payload.extend(to_f32_bytes(load_pt("patch_embed.proj.bias"), (hidden,))); align256(payload)
    payload.extend(to_f32_bytes(load_pt("pos_embed.weight"), (num_pos, hidden))); align256(payload)

    for l in range(depth):
        p = f"blocks.{l}"
        payload.extend(to_f32_bytes(load_pt(f"{p}.norm1.weight"), (hidden,))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.norm1.bias"), (hidden,))); align256(payload)
        payload.extend(to_bf16_bytes(load_pt(f"{p}.attn.qkv.weight"), (3 * hidden, hidden))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.attn.qkv.bias"), (3 * hidden,))); align256(payload)
        payload.extend(to_bf16_bytes(load_pt(f"{p}.attn.proj.weight"), (hidden, hidden))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.attn.proj.bias"), (hidden,))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.norm2.weight"), (hidden,))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.norm2.bias"), (hidden,))); align256(payload)
        payload.extend(to_bf16_bytes(load_pt(f"{p}.mlp.linear_fc1.weight"), (ffn_dim, hidden))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.mlp.linear_fc1.bias"), (ffn_dim,))); align256(payload)
        payload.extend(to_bf16_bytes(load_pt(f"{p}.mlp.linear_fc2.weight"), (hidden, ffn_dim))); align256(payload)
        payload.extend(to_f32_bytes(load_pt(f"{p}.mlp.linear_fc2.bias"), (hidden,))); align256(payload)

    hm = hidden * merge_size * merge_size
    payload.extend(to_f32_bytes(load_pt("merger.norm.weight"), (hidden,))); align256(payload)
    payload.extend(to_f32_bytes(load_pt("merger.norm.bias"), (hidden,))); align256(payload)
    payload.extend(to_bf16_bytes(load_pt("merger.linear_fc1.weight"), (hm, hm))); align256(payload)
    payload.extend(to_f32_bytes(load_pt("merger.linear_fc1.bias"), (hm,))); align256(payload)
    payload.extend(to_bf16_bytes(load_pt("merger.linear_fc2.weight"), (out_dim, hm))); align256(payload)
    payload.extend(to_f32_bytes(load_pt("merger.linear_fc2.bias"), (out_dim,))); align256(payload)

    dims_tuple = (depth, hidden, ffn_dim, num_heads, patch_size, merge_size, pos_grid, out_dim)
    return dims_tuple, payload


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--basalt", type=Path)
    src.add_argument("--hf-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    dims_tuple, payload = (
        pack_from_basalt(args.basalt) if args.basalt is not None else pack_from_hf(args.hf_dir)
    )
    depth, hidden, ffn_dim, num_heads, patch_size, merge_size, pos_grid, out_dim = dims_tuple
    payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr56 = struct.pack(
        "<4s9IQI",
        b"LVIT",
        1,
        depth,
        hidden,
        ffn_dim,
        num_heads,
        patch_size,
        merge_size,
        pos_grid,
        out_dim,
        len(payload),
        payload_crc,
    )
    assert len(hdr56) == 52
    hdr56 += struct.pack("<I", 0)
    assert len(hdr56) == 56
    hdr_crc = zlib.crc32(hdr56) & 0xFFFFFFFF
    header = bytearray(4096)
    header[:56] = hdr56
    header[56:64] = struct.pack("<II", hdr_crc, 0)

    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(header)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.out)
    dt = time.time() - t0
    print(
        f"[pack_vit] wrote {args.out} ({(4096 + len(payload)) / (1024*1024):.2f} MiB) "
        f"depth={depth} hidden={hidden} ffn={ffn_dim} heads={num_heads} out={out_dim} "
        f"hdr_crc=0x{hdr_crc:08x} payload_crc=0x{payload_crc:08x} in {dt:.2f}s"
    )


if __name__ == "__main__":
    main()
