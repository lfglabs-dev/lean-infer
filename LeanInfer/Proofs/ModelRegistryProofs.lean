import LeanInfer.Models.Registry
import LeanInfer.Pack.LayoutTranscode
import LeanInfer.Packer.HessianMixedPrecision

namespace LeanInfer.Proofs
open LeanInfer.IR LeanInfer.Models LeanInfer.Pack LeanInfer.Packer

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

/-- Kernel evaluation, with no executable oracle, validates every plugin and id. -/
theorem modelRegistry_valid : validateRegistry modelRegistry = true := by decide

theorem registered_models_valid :
    ∀ p ∈ modelRegistry, p.arch.isValid = true := by
  decide

/-- Extending width admission preserves every previously accepted architecture. -/
theorem model_valid_legacy_compatible (m : ModelArchSpec)
    (h : decide (0 < m.vocabSize) && decide (0 < m.residualStreams) &&
      ModelArchSpec.isPowerOfTwo m.hiddenDim && decide (0 < m.layers.length) &&
      m.layers.all (fun l => l.hiddenDim == m.hiddenDim &&
        l.residualStreams == m.residualStreams && l.hcLowRank == m.hcLowRank) = true) :
    m.isValid = true := by
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  simp only [ModelArchSpec.isValid, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]
  exact ⟨⟨⟨⟨h.1.1.1.1, h.1.1.1.2⟩, Or.inl h.1.1.2⟩, h.1.2⟩, h.2⟩

theorem lookupModel_sound (id : String) (p : ModelPlugin)
    (h : lookupModel id = some p) : p.id = id ∧ p.arch.isValid = true := by
  have hm := List.mem_of_find?_eq_some h
  have hp := List.find?_some h
  exact ⟨by simpa using hp, registered_models_valid p hm⟩

/-- Positive/negative registry regression witnesses. -/
theorem registry_lookup_llama : (lookupModel "llama-3-8b").map ModelPlugin.arch = some llama3_8b := by
  decide

theorem registry_unknown : lookupModel "unknown" = none := by decide

theorem duplicate_registry_rejected :
    validateRegistry [modelRegistry.head!, modelRegistry.head!] = false := by decide

theorem zero_width_rejected : ({ llama3_8b with hiddenDim := 0 }).isValid = false := by decide

private theorem hmx_digits (a b c d : Nat) (hb : b < 2) (hc : c < 32) (hd : d < 32) :
    let n := a * 2048 + b * 1024 + c * 32 + d
    n / 2048 = a ∧ n % 1024 / 32 = c ∧ n % 2048 / 1024 = b ∧ n % 32 = d := by
  dsimp
  omega

private theorem row_digits (a b c d : Nat) (hb : b < 2) (hc : c < 32) (hd : d < 32) :
    let n := a * 2048 + c * 64 + b * 32 + d
    n / 2048 = a ∧ n % 64 / 32 = b ∧ n % 2048 / 64 = c ∧ n % 32 = d := by
  dsimp
  omega

/-- Basis checks pin the HMX quadrant order in addition to the generic bijection law. -/
theorem hmx_quadrants :
    (layoutEncode .hexagonHvxHmx128 ⟨32, by decide⟩).val = 1024 ∧
    (layoutEncode .hexagonHvxHmx128 ⟨64, by decide⟩).val = 32 := by decide

theorem layout_decode_encode (l : SuperTileLayout) (i : Fin 4096) :
    layoutDecode l (layoutEncode l i) = i := by
  cases l
  · apply Fin.ext
    have hd := hmx_digits (i.val / 2048) (i.val % 64 / 32) (i.val % 2048 / 64)
      (i.val % 32) (by omega) (by omega) (by omega)
    simp only [layoutDecode, layoutEncode, Fin.val_mk]
    rw [hd.1, hd.2.1, hd.2.2.1, hd.2.2.2]
    omega
  all_goals
    apply Fin.ext
    simp only [layoutDecode, layoutEncode, SuperTileLayout.lanes, Nat.reduceDiv, Fin.val_mk]
    omega

theorem layout_encode_decode (l : SuperTileLayout) (i : Fin 4096) :
    layoutEncode l (layoutDecode l i) = i := by
  cases l
  · apply Fin.ext
    have hd := row_digits (i.val / 2048) (i.val % 2048 / 1024) (i.val % 1024 / 32)
      (i.val % 32) (by omega) (by omega) (by omega)
    simp only [layoutDecode, layoutEncode, Fin.val_mk]
    rw [hd.1, hd.2.1, hd.2.2.1, hd.2.2.2]
    omega
  all_goals
    apply Fin.ext
    simp only [layoutDecode, layoutEncode, SuperTileLayout.lanes, Nat.reduceDiv, Fin.val_mk]
    omega

theorem transcode_destination_roundTrip (p : LayoutTranscodePlan) (i : Fin 4096) :
    p.inverse.destination (p.destination i) = i := by
  simp [LayoutTranscodePlan.destination, LayoutTranscodePlan.inverse,
    layout_decode_encode, layout_encode_decode]

theorem transcode_inverse {α : Type} (p : LayoutTranscodePlan)
    (tensor : Fin p.tiles → Fin 4096 → α) :
    transcodeElements p.inverse (transcodeElements p tensor) = tensor := by
  funext tile i
  simp [transcodeElements, LayoutTranscodePlan.inverse, layout_decode_encode,
    layout_encode_decode]

theorem transcode_bytes_elements (p : LayoutTranscodePlan) :
    p.inverse.byteCount = p.byteCount ∧ p.inverse.elementCount = p.elementCount := by
  exact ⟨rfl, rfl⟩

theorem transcode_tensor_inverse (p : LayoutTranscodePlan)
    (tensor : SuperTileTensor p.tiles p.precision) :
    transcodeTensor p.inverse (transcodeTensor p tensor) = tensor := by
  cases tensor with
  | mk elements scales =>
    exact congrArg (fun values => SuperTileTensor.mk values scales) (transcode_inverse p elements)

theorem transcode_scales_preserved (p : LayoutTranscodePlan)
    (tensor : SuperTileTensor p.tiles p.precision) :
    (transcodeTensor p tensor).scales = tensor.scales := rfl

/-- Every destination occupies a complete element inside the original payload. -/
theorem transcode_bit_bounds (p : LayoutTranscodePlan) (i : Fin 4096) :
    p.destinationBit i + p.precision.bits ≤ 4096 * p.precision.bits := by
  have h := (p.destination i).isLt
  unfold LayoutTranscodePlan.destinationBit
  cases p.precision <;> simp only [TilePrecision.bits] <;> omega

/-- Distinct source elements cannot alias a destination element or nibble. -/
theorem transcode_no_alias (p : LayoutTranscodePlan) (i j : Fin 4096)
    (h : p.destination i = p.destination j) : i = j := by
  have hh := congrArg p.inverse.destination h
  simpa only [transcode_destination_roundTrip] using hh

/-- All canonical payload+scale sizes are exact multiples of the HVX 128B unit. -/
theorem transcode_128B_aligned (p : TilePrecision) : p.tileBytes % 128 = 0 := by
  cases p <;> decide

theorem ane_int8_rejected : planLayoutTranscode .cudaPtx .ane .int8 1 = none := by decide

theorem transcode_positive :
    (planLayoutTranscode .hexagonHvxHmx128 .ane .int4 3).map
      LayoutTranscodePlan.byteCount = some 6528 := by decide

theorem allocatedExtra_le (l : LayerCalibration) (spare : Nat) :
    allocatedExtra l spare ≤ min (requestedBits l - l.minBits) (spare / l.elements) := by
  unfold allocatedExtra
  dsimp only
  split
  · omega
  · split
    · omega
    · split
      · omega
      · exact Nat.zero_le _

theorem allocatedExtra_supported (l : LayerCalibration) (spare : Nat)
    (h : supportedMixedBits l.minBits = true) :
    supportedMixedBits (l.minBits + allocatedExtra l spare) = true := by
  simp only [supportedMixedBits, Bool.or_eq_true, beq_iff_eq] at h ⊢
  unfold allocatedExtra
  dsimp only
  split
  · omega
  · split
    · omega
    · split <;> omega

/-- Per-layer bounds hold even when the remaining budget is zero. -/
theorem allocateExtras_bounds (layers : List LayerCalibration) (spare : Nat)
    (hv : layers.all LayerCalibration.isValid = true) :
    ∀ a ∈ allocateExtras layers spare,
      a.calibration.minBits ≤ a.bits ∧ a.bits ≤ a.calibration.maxBits := by
  induction layers generalizing spare with
  | nil => simp [allocateExtras]
  | cons l rest ih =>
    have hl : 0 < l.elements ∧ 2 ≤ l.minBits ∧ l.minBits ≤ l.maxBits ∧ l.maxBits ≤ 8 := by
      have hb := List.all_eq_true.mp hv l (by simp)
      simp only [LayerCalibration.isValid, Bool.and_eq_true, decide_eq_true_eq] at hb
      exact hb.1
    have hr : rest.all LayerCalibration.isValid = true := by
      exact List.all_eq_true.mpr (fun x hx => List.all_eq_true.mp hv x (by simp [hx]))
    intro a ha
    simp only [allocateExtras, List.mem_cons] at ha
    rcases ha with rfl | ha
    · have hreq : requestedBits l - l.minBits ≤ l.maxBits - l.minBits := by
        simpa [requestedBits] using Nat.min_le_left (l.maxBits - l.minBits) l.score
      have hextra := Nat.le_trans (allocatedExtra_le l spare)
        (Nat.min_le_left (requestedBits l - l.minBits) (spare / l.elements))
      change l.minBits ≤ l.minBits + allocatedExtra l spare ∧
        l.minBits + allocatedExtra l spare ≤ l.maxBits
      constructor
      · exact Nat.le_add_right _ _
      · calc
          _ ≤ l.minBits + (l.maxBits - l.minBits) := Nat.add_le_add_left (Nat.le_trans hextra hreq) _
          _ = l.maxBits := by omega
    · exact ih _ hr a ha

theorem allocateExtras_supported (layers : List LayerCalibration) (spare : Nat)
    (hv : layers.all LayerCalibration.isValid = true) :
    ∀ a ∈ allocateExtras layers spare, supportedMixedBits a.bits = true := by
  induction layers generalizing spare with
  | nil => simp [allocateExtras]
  | cons l rest ih =>
    intro a ha
    simp only [allocateExtras, List.mem_cons] at ha
    rcases ha with rfl | ha
    · have hb := List.all_eq_true.mp hv l (by simp)
      simp only [LayerCalibration.isValid, Bool.and_eq_true] at hb
      exact allocatedExtra_supported l spare hb.2
    · exact ih _ (List.all_eq_true.mpr (fun x hx => List.all_eq_true.mp hv x (by simp [hx]))) a ha

/-- Constructive spending invariant: every promotion is paid from spare capacity. -/
theorem allocateExtras_cost (layers : List LayerCalibration) (spare : Nat) :
    allocationCost (allocateExtras layers spare) ≤ minimumCost layers + spare := by
  induction layers generalizing spare with
  | nil => simp [allocateExtras, allocationCost, minimumCost]
  | cons l rest ih =>
    let extra := allocatedExtra l spare
    have he : extra * l.elements ≤ spare :=
      Nat.le_trans (Nat.mul_le_mul_right l.elements
        (Nat.le_trans (allocatedExtra_le l spare) (Nat.min_le_right _ _)))
        (Nat.div_mul_le_self spare l.elements)
    have hr := ih (spare - extra * l.elements)
    simp only [allocateExtras, allocationCost, minimumCost]
    change (l.minBits + extra) * l.elements +
      allocationCost (allocateExtras rest (spare - extra * l.elements)) ≤
      l.minBits * l.elements + minimumCost rest + spare
    rw [Nat.add_mul]
    omega

/-- Every input layer occurs exactly once, in the chosen priority order. -/
theorem allocateExtras_layers (layers : List LayerCalibration) (spare : Nat) :
    (allocateExtras layers spare).map LayerAllocation.calibration = layers := by
  induction layers generalizing spare with
  | nil => rfl
  | cons l rest ih => simp [allocateExtras, ih]

theorem mixedPrecision_sound (layers : List LayerCalibration) (budget : AverageBitsBudget)
    (allocation : List LayerAllocation) (h : allocateMixedPrecision layers budget = some allocation) :
    (∀ a ∈ allocation, a.calibration.minBits ≤ a.bits ∧ a.bits ≤ a.calibration.maxBits) ∧
    allocationCost allocation * budget.denominator ≤
      budget.numerator * calibrationElements layers := by
  simp only [allocateMixedPrecision] at h
  split at h
  next hv =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hv
    cases h
    constructor
    · exact allocateExtras_bounds _ _ hv.1.1.1
    · have hc := allocateExtras_cost
        (layers.mergeSort (fun a b => a.score ≥ b.score))
        (budget.capacity layers - minimumCost (layers.mergeSort (fun a b => a.score ≥ b.score)))
      have hcap : minimumCost (layers.mergeSort (fun a b => a.score ≥ b.score)) ≤
          budget.capacity layers := hv.2
      have hc' : allocationCost (allocateExtras (layers.mergeSort (fun a b => a.score ≥ b.score))
          (budget.capacity layers - minimumCost (layers.mergeSort (fun a b => a.score ≥ b.score)))) ≤
          budget.capacity layers := by omega
      exact Nat.le_trans (Nat.mul_le_mul_right budget.denominator hc')
        (Nat.div_mul_le_self _ _)
  next => simp at h

theorem mixedPrecision_supported (layers : List LayerCalibration) (budget : AverageBitsBudget)
    (allocation : List LayerAllocation) (h : allocateMixedPrecision layers budget = some allocation) :
    ∀ a ∈ allocation, supportedMixedBits a.bits = true := by
  simp only [allocateMixedPrecision] at h
  split at h
  next hv =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hv
    cases h
    exact allocateExtras_supported _ _ hv.1.1.1
  next => simp at h

/-- Successful allocation neither drops nor duplicates calibration entries. -/
theorem mixedPrecision_preserves_layers (layers : List LayerCalibration) (budget : AverageBitsBudget)
    (allocation : List LayerAllocation) (h : allocateMixedPrecision layers budget = some allocation) :
    (allocation.map LayerAllocation.calibration).Perm layers := by
  simp only [allocateMixedPrecision] at h
  split at h
  next =>
    cases h
    rw [allocateExtras_layers]
    exact List.mergeSort_perm _ _
  next => simp at h

/-- Priority order follows nonincreasing Hessian score (ties are permitted). -/
theorem mixedPrecision_priority (layers : List LayerCalibration) (budget : AverageBitsBudget)
    (allocation : List LayerAllocation) (h : allocateMixedPrecision layers budget = some allocation) :
    (allocation.map LayerAllocation.calibration).Pairwise (fun a b => a.score ≥ b.score) := by
  simp only [allocateMixedPrecision] at h
  split at h
  next =>
    cases h
    rw [allocateExtras_layers]
    have hp : (layers.mergeSort (fun a b => decide (a.score ≥ b.score))).Pairwise
        (fun a b => decide (a.score ≥ b.score) = true) := by
      apply List.pairwise_mergeSort
      · intro a b c hab hbc
        simp only [decide_eq_true_eq] at hab hbc ⊢
        omega
      · intro a b
        simp only [Bool.or_eq_true, decide_eq_true_eq]
        omega
    simpa only [decide_eq_true_eq] using hp
  next => simp at h

/-- Two differently sized layers: high sensitivity gets promoted, low stays at 2 bits. -/
def calibrationExample : List LayerCalibration := [
  ⟨0, 64, 10, 10, 2, 8⟩, ⟨1, 128, 0, 0, 2, 8⟩]

theorem mixedPrecision_positive :
    (allocateMixedPrecision calibrationExample ⟨3, 1⟩).map
      (List.map LayerAllocation.bits) = some [4, 2] := by
  simp [allocateMixedPrecision, calibrationExample,
    LayerCalibration.isValid, LayerCalibration.score, AverageBitsBudget.capacity, calibrationElements,
    minimumCost, allocateExtras, requestedBits, allocatedExtra, supportedMixedBits]

theorem mixedPrecision_infeasible :
    allocateMixedPrecision calibrationExample ⟨1, 1⟩ = none := by
  simp [allocateMixedPrecision, calibrationExample,
    LayerCalibration.isValid, LayerCalibration.score, AverageBitsBudget.capacity, calibrationElements, minimumCost, supportedMixedBits]

theorem mixedPrecision_zero_denominator :
    allocateMixedPrecision calibrationExample ⟨3, 0⟩ = none := by simp [allocateMixedPrecision]

theorem mixedPrecision_duplicate_ids_rejected :
    allocateMixedPrecision [calibrationExample.head!, calibrationExample.head!] ⟨8, 1⟩ = none := by
  simp [allocateMixedPrecision, calibrationExample]

/-- A mutant that grants the requested width without paying from spare capacity
    violates the same weighted budget used by the soundness theorem. -/
theorem unbounded_promotion_mutant_over_budget :
    let mutant := [⟨calibrationExample.head!, 8⟩, ⟨calibrationExample[1]!, 2⟩]
    allocationCost mutant * 1 > 3 * calibrationElements calibrationExample := by decide


theorem mixedPrecision_fractional_budget :
    (allocateMixedPrecision calibrationExample ⟨7, 2⟩).map
      (List.map LayerAllocation.bits) = some [4, 2] := by
  simp [allocateMixedPrecision, calibrationExample, LayerCalibration.isValid,
    LayerCalibration.score, AverageBitsBudget.capacity, calibrationElements,
    minimumCost, allocateExtras, requestedBits, allocatedExtra, supportedMixedBits]

theorem mixedPrecision_zero_elements_rejected :
    allocateMixedPrecision [⟨0, 0, 1, 1, 2, 8⟩] ⟨8, 1⟩ = none := by
  simp [allocateMixedPrecision, LayerCalibration.isValid]

theorem mixedPrecision_unsupported_minimum_rejected :
    allocateMixedPrecision [⟨0, 64, 1, 1, 5, 8⟩] ⟨8, 1⟩ = none := by
  simp [allocateMixedPrecision, LayerCalibration.isValid, supportedMixedBits]


end LeanInfer.Proofs
