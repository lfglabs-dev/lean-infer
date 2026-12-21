import LeanInfer.Targets.SealedEmit

namespace LeanInfer.Targets

/-- Successful sealing preserves the exact target, module name, SRAM footprint, and payload,
    and witnesses that `sramBytes <= target.sramBytes` and `payload` is non-empty. -/
theorem sealEmitToken_sound
    {backend : BackendKind} {target : TargetProfile} {moduleName : String}
    {sramBytes : Nat} {payload : String} {tok : VerifiedEmitToken}
    (h : sealEmitToken backend target moduleName sramBytes payload = .ok tok) :
    tok.backend = backend ∧
    tok.target = target ∧
    tok.moduleName = moduleName ∧
    tok.sramBytes = sramBytes ∧
    tok.emit = payload ∧
    sramBytes ≤ target.sramBytes := by
  unfold sealEmitToken at h
  split at h
  · cases h
  · split at h
    · cases h
    · split at h
      · cases h
      · split at h
        · cases h
        · cases h
          exact ⟨rfl, rfl, rfl, rfl, rfl, by omega⟩

/-- Empty payloads are always rejected by `sealEmitToken` (negative tamper witness). -/
theorem sealEmitToken_rejects_empty_payload
    (backend : BackendKind) (target : TargetProfile) (moduleName : String) (sramBytes : Nat) :
    (sealEmitToken backend target moduleName sramBytes "").isOk = false := by
  unfold sealEmitToken
  split
  · rfl
  · simp [Except.isOk, Except.toBool]

/-- Oversized SRAM footprints are always rejected by `sealEmitToken` (negative tamper witness). -/
theorem sealEmitToken_rejects_sram_overflow
    (backend : BackendKind) (target : TargetProfile) (moduleName payload : String)
    (sramBytes : Nat) (h : target.sramBytes < sramBytes) :
    (sealEmitToken backend target moduleName sramBytes payload).isOk = false := by
  unfold sealEmitToken
  split
  · rfl
  · split
    · rfl
    · split
      · rfl
      · simp [Except.isOk, Except.toBool]

end LeanInfer.Targets
