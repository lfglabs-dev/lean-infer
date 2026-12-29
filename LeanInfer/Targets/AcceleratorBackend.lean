import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile

namespace LeanInfer.Targets

open LeanInfer.IR

/-- Concrete runtime accelerator backend families sharing one `.linfer` v2 container
    and `BlockGraph` IR. -/
inductive BackendKind where
  | cpuArm64
  | cdspHexagon
  | cudaPtx
  | appleAmx
  | appleAne
  | metalVulkan
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Memory residency domain for a device buffer. -/
inductive MemoryDomain where
  | hostRam
  | rpcmemPersistentVa
  | cudaDevice
  | unifiedShared
  | aneSurface
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Typed descriptor for a tensor/activation buffer owned by a backend. -/
structure DeviceBuffer where
  bufferId       : Nat
  backend        : BackendKind
  domain         : MemoryDomain
  baseAlignBytes : Nat
  byteLen        : Nat
  resident       : Bool
  readOnly       : Bool
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Unified formal capability contract for every accelerator backend plugin:
    SRAM/VTCM budget, tile alignment, native quantization layouts, DMA granularity,
    and hybrid `M`-threshold routing. -/
structure AcceleratorBackend where
  kind                 : BackendKind
  profile              : TargetProfile
  sramBudgetBytes      : Nat
  tileAlignBytes       : Nat
  nativeQuantLayouts   : List QuantFormat
  dmaGranularityBytes  : Nat
  defaultMThreshold    : Nat
  supportsPersistentVa : Bool
  supportsUnifiedMem   : Bool
  deriving Repr, DecidableEq, Inhabited, BEq

/-- High-level inference operation dispatched through `DispatchPlan`. -/
inductive DispatchOp where
  | denseGemm
  | routedMoe
  | deltaNet
  | qsaFlash
  | embedLookup
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Concrete dispatch plan binding an operation to a selected backend and its buffers. -/
structure DispatchPlan where
  op                 : DispatchOp
  selectedBackend    : BackendKind
  mTokens            : Nat
  rows               : Nat
  cols               : Nat
  quant              : QuantFormat
  inputBuf           : DeviceBuffer
  weightBuf          : DeviceBuffer
  outputBuf          : DeviceBuffer
  estimatedSramBytes : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Well-formedness predicate for an `AcceleratorBackend` capability descriptor. -/
def AcceleratorBackend.isWellFormed (b : AcceleratorBackend) : Prop :=
  0 < b.sramBudgetBytes ∧
  0 < b.tileAlignBytes ∧
  0 < b.dmaGranularityBytes ∧
  0 < b.defaultMThreshold ∧
  b.nativeQuantLayouts ≠ [] ∧
  b.sramBudgetBytes ≤ b.profile.sramBytes

/-- Check whether `b` can execute `(op, mTokens, quant, weightResident)` under its
    native quantization layouts and `M`-threshold routing contract. -/
def AcceleratorBackend.eligible (b : AcceleratorBackend) (op : DispatchOp)
    (mTokens : Nat) (quant : QuantFormat) (weightResident : Bool) : Bool :=
  if mTokens == 0 then
    false
  else if !b.nativeQuantLayouts.contains quant then
    false
  else
    match op with
    | .routedMoe =>
      if b.kind == .cpuArm64 || b.kind == .appleAmx then
        true
      else if b.kind == .appleAne then
        mTokens ≥ b.defaultMThreshold
      else
        weightResident || mTokens ≥ b.defaultMThreshold
    | .denseGemm =>
      if b.kind == .appleAne then
        mTokens ≥ b.defaultMThreshold
      else if b.kind == .cdspHexagon then
        weightResident
      else
        true
    | _ =>
      if b.kind == .cdspHexagon then
        weightResident
      else
        b.kind == .cpuArm64 || b.kind == .appleAmx || b.kind == .cudaPtx

/-- Soundness predicate for a `DispatchPlan` against its chosen `AcceleratorBackend`. -/
def DispatchPlanSound (b : AcceleratorBackend) (p : DispatchPlan) : Prop :=
  p.selectedBackend = b.kind ∧
  p.weightBuf.backend = b.kind ∧
  0 < p.mTokens ∧
  0 < p.rows ∧
  0 < p.cols ∧
  p.quant ∈ b.nativeQuantLayouts ∧
  b.eligible p.op p.mTokens p.quant p.weightBuf.resident = true ∧
  p.estimatedSramBytes ≤ b.sramBudgetBytes ∧
  b.tileAlignBytes ≤ p.weightBuf.baseAlignBytes ∧
  p.weightBuf.baseAlignBytes % b.tileAlignBytes = 0 ∧
  p.weightBuf.byteLen % b.dmaGranularityBytes = 0

/-- Canonical `AcceleratorBackend` registry entries. -/
def cpuArm64Backend : AcceleratorBackend := {
  kind                 := .cpuArm64
  profile              := TargetProfile.arm64HostRef
  sramBudgetBytes      := 8 * 1024 * 1024
  tileAlignBytes       := 64
  nativeQuantLayouts   := [.hq2Had, .hq3Had, .hq4Tile, .hq8Tile, .nvfp4Tile, .mxfp4Tile, .mxfp8Tile, .bf16, .f32]
  dmaGranularityBytes  := 4096
  defaultMThreshold    := 1
  supportsPersistentVa := false
  supportsUnifiedMem   := true
}

def cdspHexagonV79Backend : AcceleratorBackend := {
  kind                 := .cdspHexagon
  profile              := TargetProfile.sm8750HexagonV79
  sramBudgetBytes      := 8 * 1024 * 1024
  tileAlignBytes       := 128
  nativeQuantLayouts   := [.hq2Had, .hq3Had, .hq4Tile, .hq8Tile]
  dmaGranularityBytes  := 4096
  defaultMThreshold    := 4
  supportsPersistentVa := true
  supportsUnifiedMem   := false
}

def cudaPtx8Backend : AcceleratorBackend := {
  kind                 := .cudaPtx
  profile              := TargetProfile.nvidiaCudaPtx8
  sramBudgetBytes      := 128 * 1024
  tileAlignBytes       := 128
  nativeQuantLayouts   := [.hq2Had, .hq3Had, .hq4Tile, .hq8Tile, .nvfp4Tile, .mxfp4Tile, .mxfp8Tile, .bf16, .f32]
  dmaGranularityBytes  := 4096
  defaultMThreshold    := 1
  supportsPersistentVa := true
  supportsUnifiedMem   := true
}

def appleAmxBackend : AcceleratorBackend := {
  kind                 := .appleAmx
  profile              := TargetProfile.arm64HostRef
  sramBudgetBytes      := 4 * 1024 * 1024
  tileAlignBytes       := 64
  nativeQuantLayouts   := [.hq2Had, .hq3Had, .hq4Tile, .hq8Tile, .bf16, .f32]
  dmaGranularityBytes  := 4096
  defaultMThreshold    := 1
  supportsPersistentVa := false
  supportsUnifiedMem   := true
}

def appleAneBackend : AcceleratorBackend := {
  kind                 := .appleAne
  profile              := TargetProfile.arm64HostRef
  sramBudgetBytes      := 8 * 1024 * 1024
  tileAlignBytes       := 64
  nativeQuantLayouts   := [.hq4Tile, .hq8Tile, .bf16]
  dmaGranularityBytes  := 16384
  defaultMThreshold    := 16
  supportsPersistentVa := false
  supportsUnifiedMem   := true
}

def metalVulkanBackend : AcceleratorBackend := {
  kind                 := .metalVulkan
  profile              := TargetProfile.appleM2Metal
  sramBudgetBytes      := 32 * 1024
  tileAlignBytes       := 128
  nativeQuantLayouts   := [.hq4Tile, .hq8Tile, .bf16, .f32]
  dmaGranularityBytes  := 4096
  defaultMThreshold    := 1
  supportsPersistentVa := false
  supportsUnifiedMem   := true
}

/-- All built-in `AcceleratorBackend` descriptors in canonical order. -/
def allBackends : List AcceleratorBackend :=
  [cpuArm64Backend, cdspHexagonV79Backend, cudaPtx8Backend,
   appleAmxBackend, appleAneBackend, metalVulkanBackend]

/-- Deterministic priority router over an ordered list of available backends,
    always falling back to `.cpuArm64`. -/
def selectBackend (avail : List AcceleratorBackend) (op : DispatchOp)
    (mTokens : Nat) (quant : QuantFormat) (weightResident : Bool) : BackendKind :=
  match avail.find? (fun b => b.eligible op mTokens quant weightResident) with
  | some b => b.kind
  | none => .cpuArm64

end LeanInfer.Targets
