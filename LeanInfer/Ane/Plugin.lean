import LeanInfer.Targets.TargetProfile
import LeanInfer.Targets.AcceleratorBackend
import LeanInfer.Ane.Prescale

namespace LeanInfer.Ane

/-- Opt-in Apple ANE backend plugin descriptor targeting Linux `/dev/accel/accel*`
    via the minimal `-DLINFER_ENABLE_ANE` C ioctl plugin (`c/linfer_backend_ane.h`). -/
def profile : LeanInfer.Targets.TargetProfile :=
  LeanInfer.Targets.TargetProfile.arm64HostRef

def backend : LeanInfer.Targets.AcceleratorBackend :=
  LeanInfer.Targets.appleAneBackend

/-- Select the largest chunk size in `{64, 32, 16}` that fits `remTokens`. -/
def nextPrefillChunkM (remTokens : Nat) : Nat :=
  if 64 ≤ remTokens then 64
  else if 32 ≤ remTokens then 32
  else if 16 ≤ remTokens then 16
  else 0

end LeanInfer.Ane
