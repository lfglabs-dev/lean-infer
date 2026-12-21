namespace LeanInfer.Contracts

/-- Execution target chosen by the hybrid CDSP/CPU dispatcher. -/
inductive CdspDispatchTarget where
  | arm64Cpu
  | cdspPersistentVa
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Default batch-size threshold `M` at which paged-from-UFS MoE experts cross over from
    ARM64 CPU execution to CDSP persistent-VA batched dispatch. -/
def defaultCdspMThreshold : Nat := 4

/-- FastRPC DoorbellState control header size in bytes (locked by `_Static_assert`). -/
def doorbellStateBytes : Nat := 64

/-- Maximum single-direction FastRPC activation window (`BR_VECTOR = 256 KiB`). -/
def fastRpcVectorWindowBytes : Nat := 262144

/-- Total per-invoke FastRPC transfer bytes under persistent CDSP VA mapping:
    only the 64-byte `DoorbellState` plus the active `x_win` and `y_win` strips
    (never the resident weight bank). -/
def persistentInvokeBytes (xBytes yBytes : Nat) : Nat :=
  doorbellStateBytes + xBytes + yBytes

/-- Hybrid M-threshold routing for routed MoE experts:
    - Without an active CDSP session, stay on ARM64 CPU.
    - When `mTokens = 0`, stay on ARM64 CPU (no-op).
    - When experts are paged from UFS (`paged = true`) and `mTokens < mThreshold`,
      keep execution on ARM64 CPU to avoid FastRPC staging overhead on `M = 1` decode.
    - Resident `rpcmem` experts (`paged = false`) and batched prefill/experts
      (`mTokens >= mThreshold`) offload to CDSP persistent VA. -/
def routeMoeDispatch (cdspReady paged : Bool) (mTokens mThreshold : Nat) : CdspDispatchTarget :=
  if !cdspReady || mTokens == 0 then
    .arm64Cpu
  else if paged && mTokens < mThreshold then
    .arm64Cpu
  else
    .cdspPersistentVa

/-- Hybrid routing for dense projections (`linfer_bank_gemm`):
    resident `rpcmem` dense projections of at least `minWeights` (4M) weights offload to CDSP
    persistent VA whenever a CDSP session is active and `mTokens > 0`. -/
def routeDenseDispatch (cdspReady residentRpcmem : Bool) (weightCount minWeights mTokens : Nat) :
    CdspDispatchTarget :=
  if cdspReady && residentRpcmem && mTokens > 0 && weightCount ≥ minWeights then
    .cdspPersistentVa
  else
    .arm64Cpu

end LeanInfer.Contracts
