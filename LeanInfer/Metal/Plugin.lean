import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Targets.AcceleratorBackend

namespace LeanInfer.Metal

open LeanInfer.IR

def profile : LeanInfer.Targets.TargetProfile :=
  LeanInfer.Targets.TargetProfile.appleM2Metal

def backend : LeanInfer.Targets.AcceleratorBackend :=
  LeanInfer.Targets.metalVulkanBackend

/-- Unified-memory dense projection compute dispatch descriptor for Apple Metal 3.0
    and Linux Vulkan compute (MoltenVK / Mesa Honeykrisp on Apple Silicon Linux). -/
structure UnifiedGpuDispatch where
  useVulkan      : Bool
  tileM          : Nat
  tileN          : Nat
  tileK          : Nat
  sharedMemBytes : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

def defaultUnifiedDispatch (useVulkan : Bool) : UnifiedGpuDispatch := {
  useVulkan      := useVulkan
  tileM          := 32
  tileN          := 64
  tileK          := 64
  sharedMemBytes := 16384
}

/-- Eligibility gate for unified-memory dense projections: requires 64-aligned dims,
    supported quantization (`HQ4`/`HQ8`/`BF16`/`F32`), and shared memory within budget. -/
def unifiedDenseEligible (d : UnifiedGpuDispatch) (rows cols : Nat) (q : QuantFormat) : Bool :=
  rows > 0 && cols > 0 && rows % 64 == 0 && cols % 64 == 0 &&
  d.sharedMemBytes ≤ backend.sramBudgetBytes &&
  backend.nativeQuantLayouts.contains q

end LeanInfer.Metal
