import LeanInfer.Targets.TargetProfile
import LeanInfer.Targets.AcceleratorBackend
import LeanInfer.Planner.SramArena

namespace LeanInfer.Targets

open LeanInfer.Planner

/-- Sealed emitter token witnessing that a lowered backend artifact (`payload`) passed
    static target-profile, SRAM/VTCM budget, and non-empty payload validation.
    Its constructor `private mk` prevents any module outside `LeanInfer.Targets.SealedEmit`
    from forging an unverified backend emission token (adopting `aurora-silicon/vane`). -/
structure VerifiedEmitToken where
  private mk ::
  backend     : BackendKind
  target      : TargetProfile
  moduleName  : String
  sramBytes   : Nat
  payload     : String
  deriving Repr, DecidableEq, BEq

/-- Seal a backend codegen artifact after validating non-empty module name, non-empty
    emitted payload, positive tile alignment, and SRAM budget compliance. -/
def sealEmitToken (backend : BackendKind) (target : TargetProfile)
    (moduleName : String) (sramBytes : Nat) (payload : String) :
    Except String VerifiedEmitToken :=
  if moduleName.isEmpty then
    .error "sealed emit rejected: empty module name"
  else if payload.isEmpty then
    .error "sealed emit rejected: empty payload"
  else if target.tileAlignBytes == 0 then
    .error "sealed emit rejected: zero tile alignment"
  else if sramBytes > target.sramBytes then
    .error s!"sealed emit rejected: sramBytes ({sramBytes}) exceeds target.sramBytes ({target.sramBytes})"
  else
    .ok { backend, target, moduleName, sramBytes, payload }

/-- Extract the verified payload string from a sealed token. -/
def VerifiedEmitToken.emit (tok : VerifiedEmitToken) : String :=
  tok.payload

end LeanInfer.Targets
