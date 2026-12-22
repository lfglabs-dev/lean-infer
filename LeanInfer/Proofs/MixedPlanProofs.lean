import LeanInfer.Packer.MixedPlan

namespace LeanInfer.Proofs
open LeanInfer.IR LeanInfer.Pack LeanInfer.Packer

/-- Every width the allocator can return has a tile format. -/
theorem supportedMixedBits_format (bits : Nat) (h : supportedMixedBits bits = true) :
    (quantFormatOfBits? bits).isSome = true := by
  simp only [supportedMixedBits, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ((h | h) | h) | h <;> subst h <;> rfl

/-- Retargeting cannot redirect, rename, move or reshape a tensor. -/
theorem retarget_preserves (e e' : PackPlanEntry) (bits : Nat) (h : retarget? e bits = some e') :
    e'.src = e.src ∧ e'.name = e.name ∧ e'.layerIdx = e.layerIdx ∧
    e'.rows = e.rows ∧ e'.cols = e.cols ∧ e'.expert = e.expert := by
  unfold retarget? at h
  split at h
  · simp at h
  · split at h
    · split at h
      · cases h; simp
      · simp at h
    · cases h; simp

/-- The new format is the one that belongs to the allocated width. -/
theorem retarget_format (e e' : PackPlanEntry) (bits : Nat) (h : retarget? e bits = some e') :
    quantFormatOfBits? bits = some e'.fmt := by
  unfold retarget? at h
  split at h
  · simp at h
  · next hf =>
    split at h
    · split at h
      · cases h; exact hf
      · simp at h
    · cases h; exact hf

/-- A mixable tensor accepts every allocated width. -/
theorem retarget_total (e : PackPlanEntry) (bits : Nat) (hm : isMixable e = true)
    (hb : supportedMixedBits bits = true) : (retarget? e bits).isSome = true := by
  have hc : (e.cols % 64 == 0) = true := by
    simp only [isMixable, Bool.and_eq_true] at hm; exact hm.2
  simp only [supportedMixedBits, Bool.or_eq_true, beq_iff_eq] at hb
  rcases hb with ((h | h) | h) | h <;> subst h <;>
    simp [retarget?, quantFormatOfBits?, isHadamardRotatedQuant, hc]

/-- Unknown widths are rejected. -/
theorem retarget_rejects_five (e : PackPlanEntry) : retarget? e 5 = none := rfl

end LeanInfer.Proofs
