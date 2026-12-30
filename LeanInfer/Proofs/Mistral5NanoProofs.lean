import LeanInfer.Pack.LinferFormat
import LeanInfer.Contracts.Mistral5Nano
import LeanInfer.Proofs.Nvfp4Proofs

/-!
# `LeanInfer.Proofs.Mistral5NanoProofs` — Kernel-Checked Soundness & Mutant Refutations for Mistral 5 Nano, OCP `MXFP4`/`MXFP8` (`UE8M0`), GB10 `sm_121a` `kind::mxf4` MMA & Reversible Refusal Projection

Proves (`0 sorryAx`, `0 native_decide`, `0` meta-axioms):
1. `registry_lookup_mistral5_nano` & `mistral5Nano_arch_invariants` — `mistral-5-nano-95b-a7b-mtp`
   passes `ModelPlugin.isValid`, `40` fused blocks, `3` wide-residual streams, `262144` vocab, `1M` max context.
2. `mxfpUe8m0FailClosed_holds` & `e4m3SignedDyadic_properties` — fail-closed `0xFF` NaN rejection,
   exact power-of-two doubling, and signed `E4M3` skew-symmetry (`±448 × 512`).
3. `mxfp_quantTag_roundTrip` & `mxfpSuperTileLayoutSound_holds` — 128-byte super-tile alignment
   (`2176 = 17 × 128`, `4224 = 33 × 128`) and pairwise non-aliasing bit/byte intervals.
4. `sm121aMxfp4WarpDotEquiv_holds` — full algebraic equivalence of GB10 `sm_121a` `kind::mxf4`
   (`scale_vec::2X ... ue8m0`) warp-quad register accumulation and `mxfp4SuperTileRowDot`.
5. `mistral5HybridPatternSound_holds` & `wideResidualRetention_bounds` — fail-closed 72-sublayer
   pattern parsing (`32` GDP + `8` DSA; `4` dense + `8` `M*` none + `28` LatentMoE) and bounded
   3-stream Wide Residual retention (`[1 - max_forget, 1]`).
6. `reversibleOrthogonalProjectionSound_holds` — zero-requantization directional projection proves
   `alpha = 0` immutable base identity, `alpha = 1` exact direction annihilation, and orthogonal-subspace
   invariance across all `alpha`.
7. Five mutant refutations (`nanAcceptingUe8m0Mutant_not_failClosed`,
   `overlappingMxfp4ScaleMutant_not_layoutSound`, `wrongBlock16OnMxfp4Mutant_not_dotEquiv`,
   `permissiveHybridPatternMutant_not_sound`, `alwaysActiveAlphaMutant_not_projectionSound`).
-/

namespace LeanInfer.Proofs

open LeanInfer.IR LeanInfer.Pack LeanInfer.Models LeanInfer.Contracts

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

/-! ## 1. Registry & Ground-Truth Architecture Witnesses -/

theorem registry_lookup_mistral5_nano :
    (lookupModel "mistral-5-nano-95b-a7b-mtp").map ModelPlugin.arch = some mistral5Nano_95b_a7b := by
  decide

theorem mistral5Nano_arch_invariants :
    mistral5Nano_95b_a7b.isValid = true ∧
    mistral5Nano_95b_a7b.numLayers = 40 ∧
    mistral5Nano_95b_a7b.residualStreams = 3 ∧
    mistral5Nano_95b_a7b.vocabSize = 262144 ∧
    mistral5Nano_95b_a7b.hiddenDim = 3072 ∧
    mistral5Nano_95b_a7b.maxContext = 1048576 := by
  decide

/-! ## 2. Fail-Closed OCP `UE8M0` & Signed `FP8 E4M3` Properties -/

theorem mxfpUe8m0FailClosed_holds :
    MxfpUe8m0FailClosed validUe8m0ScaleByte decodeUe8m0Dyadic := by
  refine ⟨?_, by decide, by decide, rfl, ?_, ?_⟩
  · intro b
    simp only [validUe8m0ScaleByte, decide_eq_true_eq]
  · intro b _
    unfold decodeUe8m0Dyadic
    exact Nat.two_pow_pos b
  · intro e
    unfold decodeUe8m0Dyadic
    rw [Nat.pow_succ, Nat.mul_comm]

theorem e4m3SignedDyadic_properties :
    decodeE4m3SignedDyadic 0x00 = 0 ∧
    decodeE4m3SignedDyadic 0x80 = 0 ∧
    decodeE4m3SignedDyadic 0x38 = 512 ∧
    decodeE4m3SignedDyadic 0xB8 = -512 ∧
    decodeE4m3SignedDyadic 0x7E = 448 * 512 ∧
    decodeE4m3SignedDyadic 0xFE = -(448 * 512) := by
  decide

theorem e4m3SignedDyadic_neg_symm (b : Nat) (hb : b < 127) :
    decodeE4m3SignedDyadic (b + 128) = -decodeE4m3SignedDyadic b := by
  unfold decodeE4m3SignedDyadic
  have hmod1 : (b + 128) % 128 = b := by omega
  have hmod2 : b % 128 = b := Nat.mod_eq_of_lt (by omega)
  have hlt1 : ¬ ((b + 128) % 256 < 128) := by omega
  have hlt2 : b % 256 < 128 := by omega
  simp only [hmod1, hmod2, hlt1, hlt2, ite_false, ite_true]

/-! ## 3. `mxfp4Tile` (`2176 B`) & `mxfp8Tile` (`4224 B`) Layout Soundness -/

theorem mxfp_quantTag_roundTrip :
    quantFormatOfTag? (quantFormatToTag .mxfp4Tile) = some .mxfp4Tile ∧
    quantFormatOfTag? (quantFormatToTag .mxfp8Tile) = some .mxfp8Tile ∧
    QuantFormat.mxfp4Tile.tiledBytes 64 64 = 2176 ∧
    QuantFormat.mxfp8Tile.tiledBytes 64 64 = 4224 ∧
    QuantFormat.mxfp4Tile.tiledBytes 4096 768 = 64 * 12 * 2176 := by
  decide

theorem mxfpSuperTileLayoutSound_holds :
    MxfpSuperTileLayoutSound
      mxfp4SuperTileBytes
      mxfp8SuperTileBytes
      mxfp4NibbleBitOffset
      mxfp4ScaleByteOffset
      mxfp8ElemByteOffset
      mxfp8ScaleByteOffset := by
  refine ⟨rfl, rfl, by decide, rfl, rfl, by decide, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r c
    simp only [mxfp4NibbleBitOffset]
    omega
  · intro r1 c1 r2 c2 hne
    have hpair : r1.val ≠ r2.val ∨ c1.val ≠ c2.val := by
      by_cases hr : r1.val = r2.val
      · right; intro hc; exact hne (Prod.ext (Fin.ext hr) (Fin.ext hc))
      · exact Or.inl hr
    simp only [IntervalsDisjoint, mxfp4NibbleBitOffset]
    omega
  · intro r b
    simp only [mxfp4ScaleByteOffset, mxfp4SuperTileBytes]
    omega
  · intro r1 b1 r2 b2 hne
    have hpair : r1.val ≠ r2.val ∨ b1.val ≠ b2.val := by
      by_cases hr : r1.val = r2.val
      · right; intro hb; exact hne (Prod.ext (Fin.ext hr) (Fin.ext hb))
      · exact Or.inl hr
    simp only [mxfp4ScaleByteOffset]
    omega
  · intro r c
    simp only [mxfp8ElemByteOffset]
    omega
  · intro r1 c1 r2 c2 hne
    have hpair : r1.val ≠ r2.val ∨ c1.val ≠ c2.val := by
      by_cases hr : r1.val = r2.val
      · right; intro hc; exact hne (Prod.ext (Fin.ext hr) (Fin.ext hc))
      · exact Or.inl hr
    simp only [mxfp8ElemByteOffset]
    omega
  · intro r b
    simp only [mxfp8ScaleByteOffset, mxfp8SuperTileBytes]
    omega
  · intro r1 b1 r2 b2 hne
    have hpair : r1.val ≠ r2.val ∨ b1.val ≠ b2.val := by
      by_cases hr : r1.val = r2.val
      · right; intro hb; exact hne (Prod.ext (Fin.ext hr) (Fin.ext hb))
      · exact Or.inl hr
    simp only [mxfp8ScaleByteOffset]
    omega

/-! ## 4. GB10 Blackwell `sm_121a` `kind::mxf4` Warp-Quad Dot Equivalence -/

private theorem mxfp_sm121a_decode_phys_at (r : Fin 64) (kHalf : Fin 2) (tid : Fin 4) (nib : Fin 8) :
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

private theorem mxfp_sumFin_const_mul (n : Nat) (s : Int) (f : Fin n → Int) :
    s * sumFin n f = sumFin n (fun i => s * f i) := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, Int.mul_add]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]

private theorem mxfp_sumFin64_as_2x4x8 (f : Fin 64 → Int) :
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

theorem sm121aMxfp4WarpDotEquiv_holds : Sm121aMxfp4WarpDotEquiv sm121aMxfp4WarpStorageRowDot := by
  intro codes blockScale x r
  dsimp only [sm121aMxfp4WarpStorageRowDot, mxfp4SuperTileRowDot]
  rw [mxfp_sumFin64_as_2x4x8]
  apply sumFin_congr
  intro kHalf
  rw [mxfp_sumFin_const_mul]
  apply sumFin_congr
  intro tid
  rw [mxfp_sumFin_const_mul]
  apply sumFin_congr
  intro nib
  have hdec := mxfp_sm121a_decode_phys_at r kHalf tid nib
  dsimp only at hdec
  rw [hdec.1, hdec.2]
  have hblk : (⟨(32 * kHalf.val + 8 * tid.val + nib.val) / 32, by omega⟩ : Fin 2) = kHalf := by
    apply Fin.ext
    dsimp only
    omega
  rw [hblk]
  rw [← Int.mul_assoc, Int.mul_comm (blockScale r kHalf) (decodeE2m1Twice _)]

/-! ## 5. Mistral 5 Nano 72-Sublayer Pattern & 3-Stream Wide Residual Retention Bounds -/

theorem mistral5HybridPatternSound_holds :
    Mistral5HybridPatternSound parseMistral5HybridPattern mistral5SublayerToBlock := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · refine ⟨(parseMistral5HybridPattern mistral5NanoHybridPattern).getD [], ?_⟩
    decide
  · refine ⟨(mistral5SublayerToBlock mistral5NanoHybridPattern).getD [], ?_⟩
    decide

theorem wideResidualRetention_bounds (maxForgetBp sigNegBp : Nat)
    (hMf : maxForgetBp ≤ 1000) (hSig : sigNegBp ≤ 1000) :
    (1000 - maxForgetBp) * 1000 ≤ wideResidualRetentionMillionths maxForgetBp sigNegBp ∧
    wideResidualRetentionMillionths maxForgetBp sigNegBp ≤ 1000000 := by
  unfold wideResidualRetentionMillionths
  have hmul : maxForgetBp * sigNegBp ≤ maxForgetBp * 1000 := Nat.mul_le_mul_left maxForgetBp hSig
  omega

/-! ## 6. Reversible Zero-Requantization Orthogonal Projection Proofs -/

private theorem sumFin_sub (n : Nat) (f g : Fin n → Int) :
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
           (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

theorem reversibleOrthogonalProjectionSound_holds :
    ReversibleOrthogonalProjectionSound projectOutDirectionScaled := by
  refine ⟨?_, ?_, ?_⟩
  · intro n normSq x u i
    simp [projectOutDirectionScaled]
  · intro n x u
    unfold projectOutDirectionScaled intVecDot
    dsimp only
    have hlin :
        sumFin n (fun i => (sumFin n (fun j => u j * u j) * x i -
          1 * sumFin n (fun j => x j * u j) * u i) * u i) =
        sumFin n (fun i => sumFin n (fun j => u j * u j) * (x i * u i) -
          sumFin n (fun j => x j * u j) * (u i * u i)) := by
      apply sumFin_congr
      intro i
      rw [Int.sub_mul, Int.one_mul, Int.mul_assoc, Int.mul_assoc]
    rw [hlin, sumFin_sub, ← mxfp_sumFin_const_mul, ← mxfp_sumFin_const_mul]
    rw [Int.mul_comm (sumFin n (fun j => u j * u j)) (sumFin n (fun i => x i * u i))]
    exact Int.sub_self _
  · intro n normSq alpha v u hOrth i
    simp [projectOutDirectionScaled, hOrth]

theorem steeringRowsIndependent_holds : SteeringRowsIndependent projectOutRows := by
  refine ⟨?_, ?_, ?_⟩
  · intro M n normSq alpha beta x y u m hAlpha hRow
    simp only [projectOutRows, hAlpha, hRow]
  · intro M n normSq alpha x u m i h
    simp [projectOutRows, projectOutDirectionScaled, h]
  · intro M n alpha x u m h
    simp only [projectOutRows, h]
    exact reversibleOrthogonalProjectionSound_holds.2.1 n (x m) u

/-! ## 7. Two-Sided Mutant Refutations -/

/-- Mutant 1: Accept `0xFF` (`255`) NaN scale byte in OCP `UE8M0`. -/
def nanAcceptingUe8m0Mutant (b : Nat) : Bool := decide (b < 256)

theorem nanAcceptingUe8m0Mutant_not_failClosed :
    ¬ MxfpUe8m0FailClosed nanAcceptingUe8m0Mutant decodeUe8m0Dyadic := by
  intro h
  have hff := h.2.1
  revert hff
  decide

/-- Mutant 2: Place `mxfp4Tile` `UE8M0` scales at byte `2046`, overlapping the last 2 bytes of nibbles. -/
def overlappingMxfp4ScaleMutant (r : Fin 64) (blk32 : Fin 2) : Nat :=
  2046 + r.val * 2 + blk32.val

theorem overlappingMxfp4ScaleMutant_not_layoutSound :
    ¬ MxfpSuperTileLayoutSound
        mxfp4SuperTileBytes
        mxfp8SuperTileBytes
        mxfp4NibbleBitOffset
        overlappingMxfp4ScaleMutant
        mxfp8ElemByteOffset
        mxfp8ScaleByteOffset := by
  intro h
  have hm := (h.2.2.2.2.2.2.2.2.1 ⟨0, by decide⟩ ⟨0, by decide⟩).1
  revert hm
  decide

/-- Mutant 3: Index `UE8M0` block-32 scale by `tid % 2` instead of `kHalf` in `sm_121a` `kind::mxf4`. -/
def wrongBlock16OnMxfp4Mutant
    (physCodes : Fin 4096 → Fin 16)
    (blockScale : Fin 64 → Fin 2 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  let tileM : Nat := r.val / 16
  let mHalf : Nat := (r.val % 16) / 8
  let gid   : Nat := r.val % 8
  sumFin 2 (fun kHalf =>
    sumFin 4 (fun tid =>
      let wrongBlk : Fin 2 := ⟨tid.val % 2, by omega⟩
      blockScale r wrongBlk *
        sumFin 8 (fun nib =>
          let physIdx : Fin 4096 :=
            ⟨tileM * 1024 + (4 * gid + tid.val) * 32 + (2 * kHalf.val + mHalf) * 8 + nib.val, by omega⟩
          let col : Fin 64 := ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩
          decodeE2m1Twice (physCodes physIdx) * x col)))

theorem wrongBlock16OnMxfp4Mutant_not_dotEquiv :
    ¬ Sm121aMxfp4WarpDotEquiv wrongBlock16OnMxfp4Mutant := by
  intro h
  let codes : Fin 64 → Fin 64 → Fin 16 :=
    fun r c => if r.val == 0 && c.val == 8 then ⟨2, by decide⟩ else ⟨0, by decide⟩
  let blockScale : Fin 64 → Fin 2 → Int :=
    fun _ b => if b.val == 0 then 1 else 2
  let x : Fin 64 → Int := fun c => if c.val == 8 then 1 else 0
  have h0 := h codes blockScale x ⟨0, by decide⟩
  revert h0
  decide

/-- Mutant 4: Permissive pattern parser that overwrites consecutive FFNs (`M--`) instead of rejecting. -/
def permissiveHybridPatternMutant (pattern : String) :
    Option (List (Mistral5MixerKind × Mistral5FfnKind)) :=
  if pattern == "M--" then some [(.gdpLinear, .denseRelu2)] else parseMistral5HybridPattern pattern

theorem permissiveHybridPatternMutant_not_sound :
    ¬ Mistral5HybridPatternSound permissiveHybridPatternMutant mistral5SublayerToBlock := by
  intro h
  have hm := h.2.2.1
  revert hm
  decide

/-- Mutant 5: Always-on projection mutant that ignores `alpha = 0` and still subtracts `⟨x, u⟩ u`. -/
def alwaysActiveAlphaMutant (n : Nat) (normSq _alpha : Int) (x u : Fin n → Int) : Fin n → Int :=
  let xu := intVecDot n x u
  fun i => normSq * x i - xu * u i

theorem alwaysActiveAlphaMutant_not_projectionSound :
    ¬ ReversibleOrthogonalProjectionSound alwaysActiveAlphaMutant := by
  intro h
  let x : Fin 1 → Int := fun _ => 1
  let u : Fin 1 → Int := fun _ => 1
  have h0 := h.1 1 1 x u ⟨0, by decide⟩
  revert h0
  decide

/-- Mutant 6: One strength for the whole step (that of the last row, as with a value shared by all chats). -/
def sharedAlphaMutant (M n : Nat) (normSq : Int) (alpha : Fin M → Int) (x : Fin M → Fin n → Int)
    (u : Fin n → Int) : Fin M → Fin n → Int :=
  fun m => projectOutDirectionScaled n normSq
    (alpha ⟨M - 1, Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le _) m.isLt) Nat.one_pos⟩) (x m) u

theorem sharedAlphaMutant_not_rowsIndependent : ¬ SteeringRowsIndependent sharedAlphaMutant := by
  intro h
  have h0 := h.2.1 2 1 1 (fun m => if m.val = 0 then 0 else 1) (fun _ _ => 1) (fun _ => 1)
    ⟨0, by decide⟩ ⟨0, by decide⟩ rfl
  revert h0
  decide

/-- Mutant 7: Never steers, whatever the strength is. -/
def neverSteersMutant (M n : Nat) (normSq : Int) (_alpha : Fin M → Int) (x : Fin M → Fin n → Int)
    (_u : Fin n → Int) : Fin M → Fin n → Int :=
  fun m i => normSq * x m i

theorem neverSteersMutant_not_rowsIndependent : ¬ SteeringRowsIndependent neverSteersMutant := by
  intro h
  have h0 := h.2.2 1 1 (fun _ => 1) (fun _ _ => 1) (fun _ => 1) ⟨0, by decide⟩ rfl
  revert h0
  decide

end LeanInfer.Proofs
