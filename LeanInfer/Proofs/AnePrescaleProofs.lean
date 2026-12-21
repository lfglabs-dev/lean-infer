import LeanInfer.Ane.Prescale
import LeanInfer.Ane.Plugin

namespace LeanInfer.Ane

/-- Safe ceiling is strictly below IEEE-754 FP16 maximum finite value. -/
theorem fp16SafeCeiling_lt_maxFinite : fp16SafeCeiling < fp16MaxFinite := by
  decide

/-- Values already within `fp16SafeCeiling` require zero prescaling shift (`2^0 = 1`). -/
theorem computePrescaleShift_zero_of_le (maxAbs : Nat) (h : maxAbs ≤ fp16SafeCeiling) :
    computePrescaleShift maxAbs = 0 := by
  unfold computePrescaleShift
  simp [computePrescaleShift.go, h]

/-- Values exceeding `fp16SafeCeiling` always receive a strictly positive shift (`k >= 1`). -/
theorem computePrescaleShift_pos_of_gt (maxAbs : Nat) (h : fp16SafeCeiling < maxAbs) :
    0 < computePrescaleShift maxAbs := by
  have go_ge : ∀ v k fuel, k ≤ computePrescaleShift.go v k fuel := by
    intro v k fuel
    induction fuel generalizing v k with
    | zero => exact Nat.le_refl k
    | succ fuel' ih =>
      unfold computePrescaleShift.go
      split
      · exact Nat.le_refl k
      · exact Nat.le_trans (Nat.le_succ k) (ih _ (k + 1))
  unfold computePrescaleShift
  unfold computePrescaleShift.go
  have hnot : ¬ (maxAbs ≤ fp16SafeCeiling) := by omega
  simp [hnot]
  exact Nat.lt_of_lt_of_le (Nat.zero_lt_one) (go_ge ((maxAbs + 1) / 2) 1 31)

/-- The canonical dynamic `neMatmul` HWX kernel library stays strictly under `2 MiB`
    for every supported Apple ANE chip family (`H14` ABI v2, `H16`/`H17` ABI v3). -/
theorem defaultNeMatmulLibrary_under_2mib (chip : AneChipFamily) :
    totalHwxLibraryBytes (defaultNeMatmulLibrary chip) < hwxLibraryBudgetBytes := by
  cases chip <;> decide

/-- Hybrid CPU-decode + ANE chunked prefill never routes `M = 1` decode to ANE. -/
theorem shouldDispatchAne_rejects_decode : shouldDispatchAne 1 = false := by
  decide

/-- Every positive chunk returned by `nextPrefillChunkM` is accepted by `shouldDispatchAne`. -/
theorem nextPrefillChunkM_valid (rem : Nat) (h : 16 ≤ rem) :
    shouldDispatchAne (nextPrefillChunkM rem) = true ∧ nextPrefillChunkM rem ≤ rem := by
  unfold nextPrefillChunkM
  split
  · exact ⟨by decide, by omega⟩
  · split
    · exact ⟨by decide, by omega⟩
    · exact ⟨by decide, h⟩

end LeanInfer.Ane
