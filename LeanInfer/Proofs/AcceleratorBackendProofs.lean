import LeanInfer.Targets.AcceleratorBackend

namespace LeanInfer.Targets

open LeanInfer.IR

/-- All 6 canonical `AcceleratorBackend` descriptors satisfy `AcceleratorBackend.isWellFormed`. -/
theorem allBackends_wellFormed : ∀ b ∈ allBackends, b.isWellFormed := by
  intro b hb
  simp only [allBackends, List.mem_cons, List.not_mem_nil, or_false] at hb
  rcases hb with rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [AcceleratorBackend.isWellFormed, cpuArm64Backend, cdspHexagonV79Backend,
          cudaPtx8Backend, appleAmxBackend, appleAneBackend, metalVulkanBackend,
          TargetProfile.arm64HostRef, TargetProfile.sm8750HexagonV79,
          TargetProfile.nvidiaCudaPtx8, TargetProfile.appleM2Metal]

/-- `M = 1` paged-from-UFS routed MoE experts are never eligible on CDSP Hexagon v79
    (threshold 4), so they remain on CPU/AMX. -/
theorem cdsp_rejects_paged_m1_moe (q : QuantFormat) :
    cdspHexagonV79Backend.eligible .routedMoe 1 q false = false := by
  cases q <;> decide

/-- `M = 1` decode dense projections are never eligible on Apple ANE (chunked prefill `M >= 16`). -/
theorem ane_rejects_m1_decode (q : QuantFormat) (res : Bool) :
    appleAneBackend.eligible .denseGemm 1 q res = false := by
  cases q <;> cases res <;> decide

/-- Chunked prefill `M >= 16` with `HQ4_TILE` is eligible on Apple ANE. -/
theorem ane_accepts_chunked_prefill (mTokens : Nat) (hm : 16 ≤ mTokens) (res : Bool) :
    appleAneBackend.eligible .denseGemm mTokens .hq4Tile res = true := by
  unfold AcceleratorBackend.eligible appleAneBackend
  have hne : (mTokens == 0) = false := by
    cases mTokens with
    | zero => omega
    | succ _ => rfl
  simp [hne, hm]
  cases res <;> decide

/-- `selectBackend` always returns either `.cpuArm64` (fallback) or the kind of an eligible
    backend from `avail`. -/
theorem selectBackend_sound (avail : List AcceleratorBackend) (op : DispatchOp)
    (mTokens : Nat) (quant : QuantFormat) (weightResident : Bool) :
    selectBackend avail op mTokens quant weightResident = .cpuArm64 ∨
    ∃ b ∈ avail, b.kind = selectBackend avail op mTokens quant weightResident ∧
      b.eligible op mTokens quant weightResident = true := by
  unfold selectBackend
  cases h : avail.find? (fun b => b.eligible op mTokens quant weightResident) with
  | none => exact Or.inl rfl
  | some b =>
    have hmem := List.mem_of_find?_eq_some h
    have helig := List.find?_some h
    exact Or.inr ⟨b, hmem, rfl, helig⟩

/-- Zero-token dispatches are never eligible on any backend, guaranteeing `selectBackend`
    falls back cleanly to `.cpuArm64`. -/
theorem selectBackend_zero_tokens (avail : List AcceleratorBackend) (op : DispatchOp)
    (quant : QuantFormat) (weightResident : Bool) :
    selectBackend avail op 0 quant weightResident = .cpuArm64 := by
  unfold selectBackend
  have hnone : avail.find? (fun b => b.eligible op 0 quant weightResident) = none := by
    induction avail with
    | nil => rfl
    | cons b bs ih =>
      simp [List.find?, AcceleratorBackend.eligible]
  rw [hnone]

end LeanInfer.Targets
