import LeanInfer.Packer.MixedPlan

namespace LeanInfer.Proofs
open LeanInfer.IR LeanInfer.Pack LeanInfer.Packer

/-- Every width the allocator can return has a tile format. -/
theorem supportedMixedBits_format (bits : Nat) (h : supportedMixedBits bits = true) :
    (quantFormatOfBits? bits).isSome = true := by
  simp only [supportedMixedBits, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ((h | h) | h) | h <;> subst h <;> rfl

private theorem retarget_eq (e e' : PackPlanEntry) (bits : Nat) (h : retarget? e bits = some e') :
    ∃ fmt, quantFormatOfBits? bits = some fmt ∧
      e' = { e with fmt := fmt, hadBlock := rotationOfBits bits } := by
  unfold retarget? at h
  split at h
  · simp at h
  · next fmt hf =>
    split at h
    · cases h; exact ⟨fmt, hf, rfl⟩
    · simp at h

/-- Retargeting cannot redirect, rename, move or reshape a tensor. -/
theorem retarget_preserves (e e' : PackPlanEntry) (bits : Nat) (h : retarget? e bits = some e') :
    e'.src = e.src ∧ e'.name = e.name ∧ e'.layerIdx = e.layerIdx ∧
    e'.rows = e.rows ∧ e'.cols = e.cols ∧ e'.expert = e.expert := by
  obtain ⟨_, _, rfl⟩ := retarget_eq e e' bits h
  simp

/-- Two tensors given one width get one format and one rotation, whatever they had before.
    This is the condition the runtime checks on an expert pair. -/
theorem retarget_uniform (a a' b b' : PackPlanEntry) (bits : Nat)
    (ha : retarget? a bits = some a') (hb : retarget? b bits = some b') :
    a'.fmt = b'.fmt ∧ a'.hadBlock = b'.hadBlock := by
  obtain ⟨f, hf, rfl⟩ := retarget_eq a a' bits ha
  obtain ⟨g, hg, rfl⟩ := retarget_eq b b' bits hb
  rw [hf] at hg
  cases hg
  simp

/-- The runtime accepts only these rotations. -/
theorem retarget_rotation (e e' : PackPlanEntry) (bits : Nat) (h : retarget? e bits = some e') :
    e'.hadBlock = 0 ∨ e'.hadBlock = 64 := by
  obtain ⟨_, _, rfl⟩ := retarget_eq e e' bits h
  simp only [rotationOfBits]
  split <;> simp

/-- A mixable tensor accepts every width the allocator can return. -/
theorem retarget_total (e : PackPlanEntry) (bits : Nat) (hm : isMixable e = true)
    (hb : supportedMixedBits bits = true) : (retarget? e bits).isSome = true := by
  have hc : (e.cols % 64 == 0) = true := by
    simp only [isMixable, Bool.and_eq_true] at hm; exact hm.2
  simp only [supportedMixedBits, Bool.or_eq_true, beq_iff_eq] at hb
  rcases hb with ((h | h) | h) | h <;> subst h <;> simp [retarget?, quantFormatOfBits?, hc]

/-- Unknown widths are rejected. -/
theorem retarget_rejects_five (e : PackPlanEntry) : retarget? e 5 = none := rfl

end LeanInfer.Proofs
