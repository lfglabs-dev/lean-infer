import LeanInfer.IR.BlockGraph
import LeanInfer.Pack.Nvfp4Math

/-!
# `LeanInfer.Contracts.Nvfp4Tile` — Plain-Lean Contracts for `nvfp4Tile` & Blackwell `sm_121a` MMA

Follows `formal-specs` Summit criteria (`0 import Lean`, plain Lean `Prop` over modeled values,
parameterized so realistic mutants are kernel-refuted against the exact same statements):

1. `Nvfp4E2m1LevelRoundTrip`: all 16 `FP4 E2M1` codes round-trip on decoded `2×` signed values,
   with canonical `+0` (`0`) vs `-0` (`8`) normalization and identity on all 15 non-`-0` codes.
2. `Nvfp4Group64RoundTrip`: 32-byte nibble packing/unpacking is an exact left inverse on all
   `Fin 64 → Fin 16` code vectors (preserving all 16 bit patterns including `-0` during lossless import).
3. `Nvfp4SuperTileLayoutSound`: `2432 B` super-tile size is 128-byte aligned (`19 × 128 B`), every section
   fits inside `[0, 2432)`, and all nibble 4-bit addresses, block-16 micro-scale byte addresses,
   `weight_scale_2` 4-byte addresses, and `input_scale` 4-byte addresses are pairwise non-aliasing and
   mutually disjoint.
4. `Nvfp4Ue4m3FailClosed`: `E4M3` micro-scale validator rejects NaN (`0x7F`, `0xFF`) and out-of-byte
   inputs fail-closed, and `UE4M3` dyadic decode is `0` at `0` and strictly positive on `1..126`.
5. `Sm121aWarpDotEquiv`: GB10 `sm_121a` `m16n8k64` warp-quad accumulation over `sm121aMmaFp4`-encoded
   super-tile storage equals the mathematical row-major block-16 scaled dot product for all inputs.
-/

namespace LeanInfer.Contracts

open LeanInfer.IR LeanInfer.Pack

/-- Two half-open `Nat` intervals `[a, a + wa)` and `[b, b + wb)` do not overlap. -/
def IntervalsDisjoint (a wa b wb : Nat) : Prop :=
  a + wa ≤ b ∨ b + wb ≤ a

/-- Contract 1: `FP4 E2M1` signed `2×` level codec round-trip across all 16 4-bit codes. -/
def Nvfp4E2m1LevelRoundTrip
    (dec : Fin 16 → Int)
    (enc : Int → Fin 16) : Prop :=
  dec ⟨0, by decide⟩ = 0 ∧
  dec ⟨8, by decide⟩ = 0 ∧
  dec ⟨7, by decide⟩ = 12 ∧
  dec ⟨15, by decide⟩ = -12 ∧
  (∀ c : Fin 16, dec (enc (dec c)) = dec c) ∧
  (∀ c : Fin 16, enc (dec c) = if c.val = 8 then ⟨0, by decide⟩ else c)

/-- Contract 2: Raw 4-bit `E2M1` group-64 byte pack/unpack round-trips bit-for-bit on all 16 codes. -/
def Nvfp4Group64RoundTrip
    (pack : (Fin 64 → Fin 16) → Fin 32 → Nat)
    (unpack : (Fin 32 → Nat) → Fin 64 → Fin 16) : Prop :=
  (∀ codes : Fin 64 → Fin 16, ∀ b : Fin 32, pack codes b < 256) ∧
  (∀ codes : Fin 64 → Fin 16, ∀ i : Fin 64, unpack (pack codes) i = codes i)

/-- Contract 3: `nvfp4Tile` 128-byte super-tile alignment and pairwise non-aliasing bit/byte regions. -/
def Nvfp4SuperTileLayoutSound
    (totalBytes : Nat)
    (nibBitOff : Fin 64 → Fin 64 → Nat)
    (microByteOff : Fin 64 → Fin 4 → Nat)
    (scale2ByteOff : Fin 16 → Nat)
    (inScaleByteOff : Fin 16 → Nat) : Prop :=
  totalBytes = QuantFormat.nvfp4Tile.superTileBytes ∧
  totalBytes = 2432 ∧
  totalBytes % 128 = 0 ∧
  -- Nibble 4-bit slots lie in `[0, 16384)` (`[0, 2048)` bytes) and never alias
  (∀ r c : Fin 64, nibBitOff r c + 4 ≤ 2048 * 8) ∧
  (∀ r1 c1 r2 c2 : Fin 64, (r1, c1) ≠ (r2, c2) →
    IntervalsDisjoint (nibBitOff r1 c1) 4 (nibBitOff r2 c2) 4) ∧
  -- Block-16 micro-scales lie strictly in `[2048, 2304)` and never alias
  (∀ r : Fin 64, ∀ b : Fin 4, 2048 ≤ microByteOff r b ∧ microByteOff r b + 1 ≤ 2304) ∧
  (∀ r1 : Fin 64, ∀ b1 : Fin 4, ∀ r2 : Fin 64, ∀ b2 : Fin 4, (r1, b1) ≠ (r2, b2) →
    microByteOff r1 b1 ≠ microByteOff r2 b2) ∧
  -- Per-4-row F32 `weight_scale_2` entries lie strictly in `[2304, 2368)` and never alias
  (∀ g : Fin 16, 2304 ≤ scale2ByteOff g ∧ scale2ByteOff g + 4 ≤ 2368) ∧
  (∀ g1 g2 : Fin 16, g1 ≠ g2 → IntervalsDisjoint (scale2ByteOff g1) 4 (scale2ByteOff g2) 4) ∧
  -- Per-4-row F32 `input_scale` entries lie strictly in `[2368, 2432)` and never alias
  (∀ g : Fin 16, 2368 ≤ inScaleByteOff g ∧ inScaleByteOff g + 4 ≤ totalBytes) ∧
  (∀ g1 g2 : Fin 16, g1 ≠ g2 → IntervalsDisjoint (inScaleByteOff g1) 4 (inScaleByteOff g2) 4)

/-- Contract 4: Fail-closed `FP8 E4M3` / `UE4M3` micro-scale validation & dyadic positivity. -/
def Nvfp4Ue4m3FailClosed
    (validE4m3 : Nat → Bool)
    (validUe4m3 : Nat → Bool)
    (decodeDyadic : Nat → Nat) : Prop :=
  (∀ b : Nat, validE4m3 b = true ↔ (b < 256 ∧ b ≠ 0x7F ∧ b ≠ 0xFF)) ∧
  (∀ b : Nat, validUe4m3 b = true ↔ b < 127) ∧
  decodeDyadic 0 = 0 ∧
  decodeDyadic 0x38 = 512 ∧
  (∀ b : Nat, 0 < b → validUe4m3 b = true → 0 < decodeDyadic b)

/-- Contract 5: GB10 Blackwell `sm_121a` warp-quad dot-product schedule over `sm121aMmaFp4`-transcoded
    storage equals the row-major block-16 scaled `nvfp4SuperTileRowDot` for every super-tile row. -/
def Sm121aWarpDotEquiv
    (warpDot :
      (Fin 4096 → Fin 16) →
      (Fin 64 → Fin 4 → Int) →
      (Fin 16 → Int) →
      (Fin 64 → Int) →
      Fin 64 → Int) : Prop :=
  ∀ (codes : Fin 64 → Fin 64 → Fin 16)
    (microScale : Fin 64 → Fin 4 → Int)
    (scale2 : Fin 16 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64),
    let rowMajor : Fin 4096 → Fin 16 := fun i => codes (storageRow i) (storageCol i)
    let phys : Fin 4096 → Fin 16 := fun p => rowMajor (layoutDecode .sm121aMmaFp4 p)
    warpDot phys microScale scale2 x r = nvfp4SuperTileRowDot codes microScale scale2 x r

end LeanInfer.Contracts
