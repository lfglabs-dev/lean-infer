import LeanInfer.Pack.LinferFormat
import LeanInfer.Contracts.Nvfp4Tile
import LeanInfer.Proofs.SwizzleProofs
import LeanInfer.Proofs.ModelRegistryProofs

/-!
# `LeanInfer.Proofs.Nvfp4Proofs` — Kernel-Checked Soundness & Mutant Refutations for `nvfp4Tile`

Proves (`0 sorryAx`, `0 native_decide`, `0` meta-axioms):
1. `nvfp4E2m1LevelRoundTrip_holds` — all 16 `FP4 E2M1` codes round-trip on decoded `2×` signed levels.
2. `nvfp4Group64RoundTrip_holds` — 32-byte nibble packing/unpacking is an exact bijection on `Fin 64 → Fin 16`.
3. `nvfp4SuperTileLayoutSound_holds` — 128-byte super-tile alignment (`2432 = 19 × 128`) and pairwise
   non-aliasing bit/byte addresses across nibbles, block-16 `E4M3` scales, `scale_2`, and `input_scale`.
4. `nvfp4Ue4m3FailClosed_holds` — NaN (`0x7F`/`0xFF`) fail-closed rejection and `UE4M3` dyadic positivity.
5. `sm121a_silicon_witnesses` & `sm121aWarpDotEquiv_holds` — silicon-probed GB10 `sm_121a` `m16n8k64`
   register witnesses + full algebraic equivalence of `sm121aWarpStorageRowDot` and `nvfp4SuperTileRowDot`.
6. Five mutant refutations (`e2m1WrongMag7Mutant_not_roundTrip`, `nvfp4SwappedNibbleMutant_not_roundTrip`,
   `overlappingMicroScaleMutant_not_layoutSound`, `nanAcceptingE4m3Mutant_not_failClosed`,
   `naiveContig16Sm121aMutant_not_dotEquiv`).
-/

namespace LeanInfer.Proofs

open LeanInfer.IR LeanInfer.Pack LeanInfer.Contracts

/-! ## 1. `FP4 E2M1` 16-code round-trip -/

theorem nvfp4E2m1LevelRoundTrip_holds :
    Nvfp4E2m1LevelRoundTrip decodeE2m1Twice encodeE2m1Twice := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide⟩

/-! ## 2. Group-64 nibble packing round-trip -/

theorem nvfp4Group64RoundTrip_holds :
    Nvfp4Group64RoundTrip packNvfp4Group64 unpackNvfp4Group64 := by
  constructor
  · intro codes b
    simp only [packNvfp4Group64]
    have hlo := (codes ⟨2 * b.val, by omega⟩).isLt
    have hhi := (codes ⟨2 * b.val + 1, by omega⟩).isLt
    omega
  · intro codes i
    simp only [unpackNvfp4Group64, packNvfp4Group64]
    by_cases hEven : i.val % 2 == 0
    · simp only [hEven, ite_true]
      apply Fin.ext
      dsimp only
      have hidx : (⟨2 * (i.val / 2), by omega⟩ : Fin 64) = i := by
        apply Fin.ext
        dsimp only
        have hm : i.val % 2 = 0 := by simpa using hEven
        omega
      have hlo := (codes ⟨2 * (i.val / 2), by omega⟩).isLt
      have hhi := (codes ⟨2 * (i.val / 2) + 1, by omega⟩).isLt
      have hmod : ((codes ⟨2 * (i.val / 2), by omega⟩).val +
          16 * (codes ⟨2 * (i.val / 2) + 1, by omega⟩).val) % 16 =
          (codes ⟨2 * (i.val / 2), by omega⟩).val := by omega
      rw [hmod, hidx]
    · simp only [hEven, Bool.false_eq_true, ite_false]
      apply Fin.ext
      dsimp only
      have hidx : (⟨2 * (i.val / 2) + 1, by omega⟩ : Fin 64) = i := by
        apply Fin.ext
        dsimp only
        have hm : i.val % 2 ≠ 0 := by simpa using hEven
        omega
      have hlo := (codes ⟨2 * (i.val / 2), by omega⟩).isLt
      have hhi := (codes ⟨2 * (i.val / 2) + 1, by omega⟩).isLt
      have hdiv : (((codes ⟨2 * (i.val / 2), by omega⟩).val +
          16 * (codes ⟨2 * (i.val / 2) + 1, by omega⟩).val) / 16) % 16 =
          (codes ⟨2 * (i.val / 2) + 1, by omega⟩).val := by omega
      rw [hdiv, hidx]

/-! ## 3. `2432 B` (`19 × 128 B`) super-tile alignment & non-aliasing addresses -/

theorem nvfp4_quantTag_roundTrip :
    quantFormatOfTag? (quantFormatToTag .nvfp4Tile) = some .nvfp4Tile ∧
    QuantFormat.nvfp4Tile.tiledBytes 64 64 = 2432 ∧
    QuantFormat.nvfp4Tile.tiledBytes 96 128 = 4 * 2432 := by
  decide

theorem nvfp4SuperTileLayoutSound_holds :
    Nvfp4SuperTileLayoutSound
      nvfp4SuperTileBytes
      nvfp4NibbleBitOffset
      nvfp4MicroScaleOffset
      nvfp4Scale2Offset
      nvfp4InputScaleOffset := by
  refine ⟨rfl, rfl, by decide, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r c
    simp only [nvfp4NibbleBitOffset]
    omega
  · intro r1 c1 r2 c2 hne
    have hpair : r1.val ≠ r2.val ∨ c1.val ≠ c2.val := by
      by_cases hr : r1.val = r2.val
      · right
        intro hc
        exact hne (Prod.ext (Fin.ext hr) (Fin.ext hc))
      · exact Or.inl hr
    simp only [IntervalsDisjoint, nvfp4NibbleBitOffset]
    omega
  · intro r b
    simp only [nvfp4MicroScaleOffset]
    omega
  · intro r1 b1 r2 b2 hne
    have hpair : r1.val ≠ r2.val ∨ b1.val ≠ b2.val := by
      by_cases hr : r1.val = r2.val
      · right
        intro hb
        exact hne (Prod.ext (Fin.ext hr) (Fin.ext hb))
      · exact Or.inl hr
    simp only [nvfp4MicroScaleOffset]
    omega
  · intro g
    simp only [nvfp4Scale2Offset]
    omega
  · intro g1 g2 hne
    have hg : g1.val ≠ g2.val := fun h => hne (Fin.ext h)
    simp only [IntervalsDisjoint, nvfp4Scale2Offset]
    omega
  · intro g
    simp only [nvfp4InputScaleOffset, nvfp4SuperTileBytes]
    omega
  · intro g1 g2 hne
    have hg : g1.val ≠ g2.val := fun h => hne (Fin.ext h)
    simp only [IntervalsDisjoint, nvfp4InputScaleOffset]
    omega

/-! ## 4. Fail-closed `FP8 E4M3` / `UE4M3` micro-scales -/

theorem nvfp4Ue4m3FailClosed_holds :
    Nvfp4Ue4m3FailClosed validE4m3ScaleByte validUe4m3ScaleByte decodeUe4m3Dyadic := by
  refine ⟨?_, ?_, by decide, by decide, ?_⟩
  · intro b
    simp only [validE4m3ScaleByte, Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, ne_eq]
    omega
  · intro b
    simp only [validUe4m3ScaleByte, decide_eq_true_eq]
  · intro b hpos hlt
    simp only [validUe4m3ScaleByte, decide_eq_true_eq] at hlt
    unfold decodeUe4m3Dyadic
    dsimp only
    by_cases hexp : (b / 8) % 16 == 0
    · simp only [hexp, ite_true]
      have he0 : (b / 8) % 16 = 0 := by simpa using hexp
      omega
    · simp only [hexp, Bool.false_eq_true, ite_false]
      have hpow : 0 < 2 ^ (((b / 8) % 16) - 1) := Nat.two_pow_pos _
      have hmant : 0 < 8 + b % 8 := by omega
      exact Nat.mul_pos hmant hpow

/-! ## 5. GB10 Blackwell `sm_121a` warp-quad layout & dot-product equivalence -/

/-- Pin silicon-probed GB10 `sm_121a` `m16n8k64` `(row, col) ↦ (lane, reg, nib)` coordinates:
    - `(row=8, col=0)` (`i = 512`) ↦ `lane = 0, reg = 1, nib = 0` (`phys = 8`)
    - `(row=0, col=32)` (`i = 32`) ↦ `lane = 0, reg = 2, nib = 0` (`phys = 16`)
    - `(row=1, col=16)` (`i = 80`) ↦ `lane = 6, reg = 0, nib = 0` (`phys = 192`) -/
theorem sm121a_silicon_witnesses :
    (layoutEncode .sm121aMmaFp4 ⟨8 * 64 + 0, by decide⟩).val = 0 * 32 + 1 * 8 + 0 ∧
    (layoutEncode .sm121aMmaFp4 ⟨0 * 64 + 32, by decide⟩).val = 0 * 32 + 2 * 8 + 0 ∧
    (layoutEncode .sm121aMmaFp4 ⟨1 * 64 + 16, by decide⟩).val = 6 * 32 + 0 * 8 + 0 := by
  decide

private theorem sm121a_decode_phys_at (r : Fin 64) (kHalf : Fin 2) (tid : Fin 4) (nib : Fin 8) :
    let tileM := r.val / 16
    let mHalf := (r.val % 16) / 8
    let gid := r.val % 8
    let physIdx : Fin 4096 :=
      ⟨tileM * 1024 + (4 * gid + tid.val) * 32 + (2 * kHalf.val + mHalf) * 8 + nib.val, by omega⟩
    storageRow (layoutDecode .sm121aMmaFp4 physIdx) = r ∧
    storageCol (layoutDecode .sm121aMmaFp4 physIdx) = ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩ := by
  dsimp only
  let col : Fin 64 := ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩
  let logIdx : Fin 4096 := storageIdx r col
  have henc : layoutEncode .sm121aMmaFp4 logIdx =
      ⟨(r.val / 16) * 1024 + (4 * (r.val % 8) + tid.val) * 32 +
        (2 * kHalf.val + ((r.val % 16) / 8)) * 8 + nib.val, by omega⟩ := by
    apply Fin.ext
    simp only [layoutEncode, logIdx, storageIdx, col, Fin.val_mk]
    have hdiv64 : (64 * r.val + (32 * kHalf.val + 8 * tid.val + nib.val)) / 64 = r.val := by omega
    have hmod64 : (64 * r.val + (32 * kHalf.val + 8 * tid.val + nib.val)) % 64 =
        32 * kHalf.val + 8 * tid.val + nib.val := by omega
    have hdiv1024 : (64 * r.val + (32 * kHalf.val + 8 * tid.val + nib.val)) / 1024 =
        (64 * r.val + (32 * kHalf.val + 8 * tid.val + nib.val)) / 64 / 16 := by
      rw [Nat.div_div_eq_div_mul]
    have hmod32 : (64 * r.val + (32 * kHalf.val + 8 * tid.val + nib.val)) % 32 =
        8 * tid.val + nib.val := by omega
    have hmod8 : (64 * r.val + (32 * kHalf.val + 8 * tid.val + nib.val)) % 8 = nib.val := by omega
    rw [hdiv1024, hdiv64, hmod64, hmod32, hmod8]
    omega
  rw [← henc, layout_decode_encode]
  constructor <;> apply Fin.ext <;> simp only [logIdx, storageRow, storageCol, storageIdx, col, Fin.val_mk] <;> omega

private theorem sumFin_const_mul (n : Nat) (s : Int) (f : Fin n → Int) :
    s * sumFin n f = sumFin n (fun i => s * f i) := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, Int.mul_add]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]

private theorem sumFin64_as_2x4x8 (f : Fin 64 → Int) :
    sumFin 64 f =
      sumFin 2 (fun kHalf =>
        sumFin 4 (fun tid =>
          sumFin 8 (fun nib =>
            f ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩))) := by
  let g : Nat → Int := fun k => if hk : k < 64 then f ⟨k, hk⟩ else 0
  have h0 : sumFin 64 f = sumFin (2 * 32) (fun c : Fin (2 * 32) => g c.val) := by
    apply sumFin_congr
    intro c
    simp only [g, c.isLt, dite_true]
  rw [h0, sumFin_grid 2 32 g]
  apply sumFin_congr
  intro kHalf
  have h1 : sumFin 32 (fun j : Fin 32 => g (32 * kHalf.val + j.val)) =
      sumFin (4 * 8) (fun j : Fin (4 * 8) => g (32 * kHalf.val + j.val)) := rfl
  rw [h1, sumFin_grid 4 8 (fun u => g (32 * kHalf.val + u))]
  apply sumFin_congr
  intro tid
  apply sumFin_congr
  intro nib
  have hadd : 32 * kHalf.val + (8 * tid.val + nib.val) = 32 * kHalf.val + 8 * tid.val + nib.val := by omega
  have hlt : 32 * kHalf.val + 8 * tid.val + nib.val < 64 := by omega
  simp only [g, hadd, hlt, dite_true]

theorem sm121aWarpDotEquiv_holds : Sm121aWarpDotEquiv sm121aWarpStorageRowDot := by
  intro codes microScale scale2 x r
  dsimp only [sm121aWarpStorageRowDot, nvfp4SuperTileRowDot]
  apply congrArg (fun s => scale2 ⟨r.val / 4, by omega⟩ * s)
  rw [sumFin64_as_2x4x8]
  apply sumFin_congr
  intro kHalf
  apply sumFin_congr
  intro tid
  rw [sumFin_const_mul]
  apply sumFin_congr
  intro nib
  have hdec := sm121a_decode_phys_at r kHalf tid nib
  dsimp only at hdec
  rw [hdec.1, hdec.2]
  have hblk : (⟨(32 * kHalf.val + 8 * tid.val + nib.val) / 16, by omega⟩ : Fin 4) =
      ⟨2 * kHalf.val + tid.val / 2, by omega⟩ := by
    apply Fin.ext
    dsimp only
    omega
  rw [hblk]
  have hmul :
      microScale r ⟨2 * kHalf.val + tid.val / 2, by omega⟩ *
        (decodeE2m1Twice (codes r ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩) *
          x ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩) =
      decodeE2m1Twice (codes r ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩) *
        microScale r ⟨2 * kHalf.val + tid.val / 2, by omega⟩ *
          x ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩ := by
    rw [← Int.mul_assoc, Int.mul_comm (microScale r _) (decodeE2m1Twice _)]
  exact hmul

/-! ## 6. Mutant Refutations -/

/-- Mutant 1: Decode code `7` (`0b0111`) as `10` (`5.0`) instead of `12` (`6.0`). -/
def e2m1WrongMag7Mutant (c : Fin 16) : Int :=
  if c.val == 7 then 10 else if c.val == 15 then -10 else decodeE2m1Twice c

theorem e2m1WrongMag7Mutant_not_roundTrip :
    ¬ Nvfp4E2m1LevelRoundTrip e2m1WrongMag7Mutant encodeE2m1Twice := by
  intro h
  have h7 := h.2.2.1
  revert h7
  decide

/-- Mutant 2: Swap low/high nibbles when packing 64 `E2M1` codes into 32 bytes. -/
def nvfp4SwappedNibbleMutant (codes : Fin 64 → Fin 16) : Fin 32 → Nat :=
  fun i =>
    let lo := (codes ⟨2 * i.val, by omega⟩).val
    let hi := (codes ⟨2 * i.val + 1, by omega⟩).val
    hi + 16 * lo

theorem nvfp4SwappedNibbleMutant_not_roundTrip :
    ¬ Nvfp4Group64RoundTrip nvfp4SwappedNibbleMutant unpackNvfp4Group64 := by
  intro h
  let witness : Fin 64 → Fin 16 := fun i => if i.val == 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩
  have h0 := h.2 witness ⟨0, by decide⟩
  revert h0
  decide

/-- Mutant 3: Place block-16 micro-scales at byte `2044` (overlapping the last 4 bytes of `E2M1` nibbles). -/
def overlappingMicroScaleMutant (r : Fin 64) (blk : Fin 4) : Nat :=
  2044 + r.val * 4 + blk.val

theorem overlappingMicroScaleMutant_not_layoutSound :
    ¬ Nvfp4SuperTileLayoutSound
        nvfp4SuperTileBytes
        nvfp4NibbleBitOffset
        overlappingMicroScaleMutant
        nvfp4Scale2Offset
        nvfp4InputScaleOffset := by
  intro h
  have hm := (h.2.2.2.2.2.1 ⟨0, by decide⟩ ⟨0, by decide⟩).1
  revert hm
  decide

/-- Mutant 4: Forget to reject `0x7F` / `0xFF` NaN encodings in `FP8 E4M3` micro-scales. -/
def nanAcceptingE4m3Mutant (b : Nat) : Bool := decide (b < 256)

theorem nanAcceptingE4m3Mutant_not_failClosed :
    ¬ Nvfp4Ue4m3FailClosed nanAcceptingE4m3Mutant validUe4m3ScaleByte decodeUe4m3Dyadic := by
  intro h
  have hnan := (h.1 0x7F).1 (by decide)
  exact hnan.2.1 rfl

/-- Mutant 5: Naive `16 * tid + 8 * kHalf + nib` column order (assuming quad threads own contiguous
    16-element blocks instead of the silicon-probed `32 * kHalf + 8 * tid + nib` layout). -/
def naiveContig16Sm121aMutant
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
        let blk : Fin 4 := ⟨tid.val, by omega⟩
        microScale r blk *
          sumFin 8 (fun nib =>
            let physIdx : Fin 4096 :=
              ⟨tileM * 1024 + (4 * gid + tid.val) * 32 + (2 * kHalf.val + mHalf) * 8 + nib.val, by omega⟩
            let col : Fin 64 := ⟨16 * tid.val + 8 * kHalf.val + nib.val, by omega⟩
            decodeE2m1Twice (physCodes physIdx) * x col)))

theorem naiveContig16Sm121aMutant_not_dotEquiv :
    ¬ Sm121aWarpDotEquiv naiveContig16Sm121aMutant := by
  intro h
  let codes : Fin 64 → Fin 64 → Fin 16 :=
    fun r c => if r.val == 0 && c.val == 8 then ⟨2, by decide⟩ else ⟨0, by decide⟩
  let microScale : Fin 64 → Fin 4 → Int := fun _ _ => 1
  let scale2 : Fin 16 → Int := fun _ => 1
  let x : Fin 64 → Int := fun c => if c.val == 8 then 1 else 0
  have h0 := h codes microScale scale2 x ⟨0, by decide⟩
  revert h0
  decide

end LeanInfer.Proofs
