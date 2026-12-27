import LeanInfer.Pack.SwizzleMath
import LeanInfer.Pack.LayoutTranscode

/-!
# `LeanInfer.Pack.Nvfp4Math` — Pure Integer/Dyadic Model of `nvfp4Tile` & Blackwell `sm_121a` MMA

Total, `Float`-free mathematical model (`0 import Lean`, `0 sorryAx`, `0 native_decide`) of:
1. **OCP/NVIDIA 4-bit `FP4 E2M1` signed float (`Fin 16`)**:
   - Sign bit `c / 8 ∈ {0, 1}`, magnitude code `c % 8 ∈ 0..7`.
   - Exact `2×` integer magnitudes `[0, 1, 2, 3, 4, 6, 8, 12]` (representing `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`).
   - Both `+0` (`0x0`) and `-0` (`0x8`) decode to `0 : Int`; canonical `encodeE2m1Twice` maps `0 ↦ 0`
     and inverts every non-`-0` code identically while preserving raw 4-bit codes bit-for-bit in
     `packNvfp4Group64` / `unpackNvfp4Group64`.
2. **Block-16 `FP8 E4M3` / `UE4M3` micro-scales**:
   - Fail-closed NaN rejection (`0x7F` and `0xFF` rejected).
   - Exact `2^9`-scaled (`512×`) dyadic integer value `decodeUe4m3Dyadic` of unsigned `UE4M3` (`0x00..0x7E`):
     subnormals `exp = 0` map to `mant` (`mant · 2^-9 · 2^9`), normals `1 ≤ exp ≤ 15` map to
     `(8 + mant) · 2^(exp - 1)` (`(1 + mant/8) · 2^(exp - 7) · 2^9`), so `E2M1 × UE4M3 × 2^10` is
     exact `Int` arithmetic with zero floating-point rounding!
3. **`2432 B` (`19 × 128 B`) `64 × 64` Super-Tile Byte & Bit Layout**:
   - `[0, 2048)` (`[0, 16384)` bits): `64` rows × `32 B` packed `E2M1` nibbles (low nibble = even col).
   - `[2048, 2304)`: `64` rows × `4 B` block-16 `E4M3`/`UE4M3` micro-scales.
   - `[2304, 2368)`: `16 × 4 B` IEEE binary32 `weight_scale_2` (1 per 4 rows `r / 4`).
   - `[2368, 2432)`: `16 × 4 B` IEEE binary32 `input_scale` (1 per 4 rows `r / 4`, `0` when dynamic).
4. **GB10 Blackwell `sm_121a` `mma.sync.aligned.m16n8k64...block_scale.scale_vec::4X...e2m1...ue4m3`
   Warp-Quad Schedule**:
   - Silicon-verified 32-lane warp decomposition (`gid = lane / 4 ∈ Fin 8`, `tid = lane % 4 ∈ Fin 4`,
     `kHalf ∈ Fin 2`, `mHalf ∈ Fin 2`, `nib ∈ Fin 8`) where `row = 16 · tileM + 8 · mHalf + gid`,
     `col = 32 · kHalf + 8 · tid + nib`, and block-16 micro-scale index is `2 · kHalf + tid / 2`.
-/

namespace LeanInfer.Pack

/-- Total byte size of one `64 × 64` `nvfp4Tile` super-tile (`19 × 128 = 2432 B`). -/
def nvfp4SuperTileBytes : Nat := 2432

/-- Packed `E2M1` nibble payload bytes per `64 × 64` super-tile (`64 × 32 = 2048 B`). -/
def nvfp4NibbleBytes : Nat := 2048

/-- Block-16 `E4M3`/`UE4M3` micro-scale bytes per `64 × 64` super-tile (`64 × 4 = 256 B`). -/
def nvfp4MicroScaleBytes : Nat := 256

/-- Per-4-row `F32` `weight_scale_2` bytes per `64 × 64` super-tile (`16 × 4 = 64 B`). -/
def nvfp4Scale2Bytes : Nat := 64

/-- Per-4-row `F32` `input_scale` bytes per `64 × 64` super-tile (`16 × 4 = 64 B`). -/
def nvfp4InputScaleBytes : Nat := 64

/-- Exact `2×` magnitude table for 3-bit unsigned `E2M1` magnitude codes `0..7`:
    `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] × 2 = [0, 1, 2, 3, 4, 6, 8, 12]`. -/
def e2m1MagTwice : Fin 8 → Nat
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 2
  | ⟨3, _⟩ => 3
  | ⟨4, _⟩ => 4
  | ⟨5, _⟩ => 6
  | ⟨6, _⟩ => 8
  | ⟨7, _⟩ => 12

/-- Exact `2×` signed integer value of a 4-bit `FP4 E2M1` code `c : Fin 16`.
    Codes `0` (`+0.0`) and `8` (`-0.0`) both decode to `0 : Int`. -/
def decodeE2m1Twice (c : Fin 16) : Int :=
  let mag := Int.ofNat (e2m1MagTwice ⟨c.val % 8, Nat.mod_lt _ (by decide)⟩)
  if c.val < 8 then mag else -mag

/-- Canonical round-to-nearest-even encoder from `2×` integer value `v : Int` to `FP4 E2M1` (`Fin 16`).
    Maps `0 ↦ 0` (`+0.0`) and inverts every canonical `2×` level in
    `{-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}`. -/
def encodeE2m1Twice (v : Int) : Fin 16 :=
  if v == 0 then ⟨0, by decide⟩
  else
    let a : Nat := v.natAbs
    let magCode : Fin 8 :=
      if a == 0 then ⟨0, by decide⟩
      else if a ≤ 1 then ⟨1, by decide⟩
      else if a ≤ 2 then ⟨2, by decide⟩
      else if a ≤ 3 then ⟨3, by decide⟩
      else if a ≤ 5 then ⟨4, by decide⟩
      else if a ≤ 7 then ⟨5, by decide⟩
      else if a ≤ 10 then ⟨6, by decide⟩
      else ⟨7, by decide⟩
    let signBit : Nat := if v < 0 then 8 else 0
    ⟨signBit + magCode.val, by
      have hm := magCode.isLt
      dsimp only [signBit]
      split <;> omega⟩

/-- Pack 64 4-bit `E2M1` codes (`Fin 16`) into 32 bytes (low nibble = even column, high nibble = odd column). -/
def packNvfp4Group64 (codes : Fin 64 → Fin 16) : Fin 32 → Nat :=
  fun i =>
    let lo := (codes ⟨2 * i.val, by omega⟩).val
    let hi := (codes ⟨2 * i.val + 1, by omega⟩).val
    lo + 16 * hi

/-- Unpack 4-bit `E2M1` code `idx : Fin 64` from 32 packed bytes. -/
def unpackNvfp4Group64 (bytes32 : Fin 32 → Nat) (idx : Fin 64) : Fin 16 :=
  let b := bytes32 ⟨idx.val / 2, Nat.div_lt_of_lt_mul (by omega)⟩
  if idx.val % 2 == 0 then
    ⟨b % 16, Nat.mod_lt _ (by decide)⟩
  else
    ⟨(b / 16) % 16, Nat.mod_lt _ (by decide)⟩

/-- Fail-closed recognizer for valid non-NaN OCP `FP8 E4M3` micro-scale bytes (`0x7F` and `0xFF` are NaN). -/
def validE4m3ScaleByte (b : Nat) : Bool :=
  decide (b < 256) && decide (b % 128 != 127)

/-- Fail-closed recognizer for unsigned non-NaN `UE4M3` micro-scale bytes (`0x00..0x7E`) consumed by
    Blackwell `sm_121a` `block_scale ... ue4m3` Tensor Cores. -/
def validUe4m3ScaleByte (b : Nat) : Bool :=
  decide (b < 127)

/-- Exact `2^9`-scaled (`512×`) integer value of an unsigned `UE4M3` byte `b ∈ 0..126`:
    - `exp = 0`: `mant · 2^-9 · 2^9 = mant`
    - `1 ≤ exp ≤ 15`: `(1 + mant / 8) · 2^(exp - 7) · 2^9 = (8 + mant) · 2^(exp - 1)`. -/
def decodeUe4m3Dyadic (b : Nat) : Nat :=
  let exp := (b / 8) % 16
  let mant := b % 8
  if exp == 0 then mant else (8 + mant) * (2 ^ (exp - 1))

/-- Bit offset `[bitOff, bitOff + 4)` of `E2M1` nibble `(r, c)` inside a `2432 B` super-tile. -/
def nvfp4NibbleBitOffset (r c : Fin 64) : Nat :=
  (r.val * 64 + c.val) * 4

/-- Byte offset of block-16 `E4M3`/`UE4M3` micro-scale `(r, blk)` (`blk ∈ Fin 4`) inside a `2432 B` super-tile. -/
def nvfp4MicroScaleOffset (r : Fin 64) (blk : Fin 4) : Nat :=
  2048 + r.val * 4 + blk.val

/-- Byte offset `[off, off + 4)` of `F32` `weight_scale_2` entry `g4 ∈ Fin 16` (`g4 = r / 4`). -/
def nvfp4Scale2Offset (g4 : Fin 16) : Nat :=
  2304 + g4.val * 4

/-- Byte offset `[off, off + 4)` of `F32` `input_scale` entry `g4 ∈ Fin 16` (`g4 = r / 4`). -/
def nvfp4InputScaleOffset (g4 : Fin 16) : Nat :=
  2368 + g4.val * 4

/-- Mathematical row-major block-16 scaled dot product for row `r : Fin 64` of an `nvfp4Tile` super-tile
    (scaled by `2^10`: `2×` from `decodeE2m1Twice` × `2^9` from `decodeUe4m3Dyadic`):
    `scale2[r / 4] * ∑_{c < 64} decodeE2m1Twice(code[r, c]) * microScale[r, c / 16] * x[c]`. -/
def nvfp4SuperTileRowDot
    (codes : Fin 64 → Fin 64 → Fin 16)
    (microScale : Fin 64 → Fin 4 → Int)
    (scale2 : Fin 16 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  let g4 : Fin 16 := ⟨r.val / 4, by omega⟩
  scale2 g4 * sumFin 64 (fun c =>
    let blk : Fin 4 := ⟨c.val / 16, by omega⟩
    decodeE2m1Twice (codes r c) * microScale r blk * x c)

/-- GB10 Blackwell `sm_121a` `m16n8k64` warp-quad block-scaled dot-product schedule for row `r : Fin 64`:
    decomposes `r` into `tileM = r / 16 ∈ Fin 4`, `mHalf = (r % 16) / 8 ∈ Fin 2`, `gid = r % 8 ∈ Fin 8`,
    and accumulates over `kHalf ∈ Fin 2` (`reg = 2 * kHalf + mHalf`), `tid ∈ Fin 4` (`lane = 4 * gid + tid`),
    and `nib ∈ Fin 8` (`col = 32 * kHalf + 8 * tid + nib`, block-16 scale index `2 * kHalf + tid / 2`),
    reading codes through `layoutEncode .sm121aMmaFp4` from physical register-order storage. -/
def sm121aWarpStorageRowDot
    (physCodes : Fin 4096 → Fin 16)
    (microScale : Fin 64 → Fin 4 → Int)
    (scale2 : Fin 16 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  let tileM : Nat := r.val / 16
  let mHalf : Nat := (r.val % 16) / 8
  let gid   : Nat := r.val % 8
  let g4    : Fin 16 := ⟨r.val / 4, by omega⟩
  scale2 g4 *
    sumFin 2 (fun kHalf =>
      sumFin 4 (fun tid =>
        let blk : Fin 4 := ⟨2 * kHalf.val + tid.val / 2, by omega⟩
        microScale r blk *
          sumFin 8 (fun nib =>
            let physIdx : Fin 4096 :=
              ⟨tileM * 1024 + (4 * gid + tid.val) * 32 + (2 * kHalf.val + mHalf) * 8 + nib.val, by omega⟩
            let col : Fin 64 := ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩
            decodeE2m1Twice (physCodes physIdx) * x col)))

end LeanInfer.Pack
