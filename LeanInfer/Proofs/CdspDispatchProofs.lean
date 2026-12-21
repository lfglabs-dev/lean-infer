import LeanInfer.Contracts.CdspDispatch

namespace LeanInfer.Contracts

/-- `M = 1` paged-from-UFS experts always stay on ARM64 CPU for any threshold `>= 2`. -/
theorem paged_m1_stays_on_cpu (mThreshold : Nat) (h : 2 ≤ mThreshold) :
    routeMoeDispatch true true 1 mThreshold = .arm64Cpu := by
  unfold routeMoeDispatch
  have hlt : 1 < mThreshold := by omega
  simp [hlt]

/-- Batched prefill or multi-token expert hits (`mTokens >= mThreshold`) offload to CDSP
    even when the expert bank is paged from UFS. -/
theorem batched_moe_offloads_to_cdsp (paged : Bool) (mTokens mThreshold : Nat)
    (hm : 0 < mTokens) (hge : mThreshold ≤ mTokens) :
    routeMoeDispatch true paged mTokens mThreshold = .cdspPersistentVa := by
  unfold routeMoeDispatch
  have hne : (mTokens == 0) = false := by
    cases mTokens with
    | zero => omega
    | succ _ => rfl
  have hnotlt : ¬ (mTokens < mThreshold) := by omega
  cases paged <;> simp [hne, hnotlt]

/-- Resident `rpcmem` experts offload to CDSP for any positive batch size `mTokens >= 1`. -/
theorem resident_moe_offloads_to_cdsp (mTokens mThreshold : Nat) (hm : 0 < mTokens) :
    routeMoeDispatch true false mTokens mThreshold = .cdspPersistentVa := by
  unfold routeMoeDispatch
  have hne : (mTokens == 0) = false := by
    cases mTokens with
    | zero => omega
    | succ _ => rfl
  simp [hne]

/-- Without an active CDSP session, routing always falls back to ARM64 CPU. -/
theorem no_cdsp_stays_on_cpu (paged : Bool) (mTokens mThreshold : Nat) :
    routeMoeDispatch false paged mTokens mThreshold = .arm64Cpu := by
  simp [routeMoeDispatch]

/-- Resident dense projections meeting the minimum weight count offload to CDSP. -/
theorem dense_resident_offloads_to_cdsp (weightCount minWeights mTokens : Nat)
    (hm : 0 < mTokens) (hw : minWeights ≤ weightCount) :
    routeDenseDispatch true true weightCount minWeights mTokens = .cdspPersistentVa := by
  simp [routeDenseDispatch, hm, hw]

/-- Under persistent CDSP VA mapping, every invoke transfers at most `64 + 2 * 256 KiB`
    bytes (`<= 524,352 B < 1 MiB`), independent of weight-bank size. -/
theorem persistent_invoke_bounded (xBytes yBytes : Nat)
    (hx : xBytes ≤ fastRpcVectorWindowBytes) (hy : yBytes ≤ fastRpcVectorWindowBytes) :
    persistentInvokeBytes xBytes yBytes ≤ 524352 ∧
    persistentInvokeBytes xBytes yBytes < 1048576 := by
  unfold persistentInvokeBytes doorbellStateBytes fastRpcVectorWindowBytes at *
  omega

end LeanInfer.Contracts
