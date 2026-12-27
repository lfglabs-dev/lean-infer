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

theorem registry_lookup_cohere_asr :
    (lookupModel "cohere-transcribe-2.0").map ModelPlugin.arch = some cohereTranscribe2_0 := by
  decide

theorem registry_lookup_lighton_ocr3 :
    (lookupModel "lighton-ocr-3-4b").map ModelPlugin.arch = some lightOnOcr3_4b := by
  decide

theorem registry_lookup_qwen3_embed :
    (lookupModel "qwen3-embedding-0.6b").map ModelPlugin.arch = some qwen3Embedding0_6b := by
  decide

theorem registry_lookup_qwen3_rerank :
    (lookupModel "qwen3-reranker-0.6b-seq-cls").map ModelPlugin.arch = some qwen3Reranker0_6b := by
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

private theorem div_mod_step (q m r : Nat) (hm : 0 < m) (hr : r < m) :
    (q * m + r) / m = q ∧ (q * m + r) % m = r := by
  constructor
  · rw [Nat.mul_comm q m, Nat.mul_add_div hm, Nat.div_eq_of_lt hr, Nat.add_zero]
  · rw [Nat.mul_comm q m, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]

private theorem sm121a_phys_extract (a b c d e f : Nat)
    (hb : b < 2) (hc : c < 8) (hd : d < 2) (he : e < 4) (hf : f < 8) :
    let p := a * 1024 + (c * 128 + (e * 32 + (d * 16 + (b * 8 + f))))
    p / 1024 = a ∧ (p % 1024) / 128 = c ∧ (p % 128) / 32 = e ∧
    (p % 32) / 16 = d ∧ (p % 16) / 8 = b ∧ p % 8 = f := by
  intro p
  have s8 := div_mod_step b 8 f (by decide) hf
  have s16 := div_mod_step d 16 (b * 8 + f) (by decide) (by omega)
  have s32 := div_mod_step e 32 (d * 16 + (b * 8 + f)) (by decide) (by omega)
  have s128 := div_mod_step c 128 (e * 32 + (d * 16 + (b * 8 + f))) (by decide) (by omega)
  have s1024 := div_mod_step a 1024 (c * 128 + (e * 32 + (d * 16 + (b * 8 + f)))) (by decide) (by omega)
  have m128 : p % 128 = e * 32 + (d * 16 + (b * 8 + f)) := by
    have : p = (a * 8 + c) * 128 + (e * 32 + (d * 16 + (b * 8 + f))) := by dsimp [p]; omega
    rw [this]; exact (div_mod_step (a * 8 + c) 128 _ (by decide) (by omega)).2
  have m32 : p % 32 = d * 16 + (b * 8 + f) := by
    have : p = (a * 32 + c * 4 + e) * 32 + (d * 16 + (b * 8 + f)) := by dsimp [p]; omega
    rw [this]; exact (div_mod_step (a * 32 + c * 4 + e) 32 _ (by decide) (by omega)).2
  have m16 : p % 16 = b * 8 + f := by
    have : p = (a * 64 + c * 8 + e * 2 + d) * 16 + (b * 8 + f) := by dsimp [p]; omega
    rw [this]; exact (div_mod_step (a * 64 + c * 8 + e * 2 + d) 16 _ (by decide) (by omega)).2
  have m8 : p % 8 = f := by
    have : p = (a * 128 + c * 16 + e * 4 + d * 2 + b) * 8 + f := by dsimp [p]; omega
    rw [this]; exact (div_mod_step (a * 128 + c * 16 + e * 4 + d * 2 + b) 8 _ (by decide) hf).2
  exact ⟨s1024.1, by rw [s1024.2, s128.1], by rw [m128, s32.1], by rw [m32, s16.1], by rw [m16, s8.1], m8⟩

private theorem sm121a_log_extract (a b c d e f : Nat)
    (hb : b < 2) (hc : c < 8) (hd : d < 2) (he : e < 4) (hf : f < 8) :
    let n := a * 1024 + (b * 512 + (c * 64 + (d * 32 + (e * 8 + f))))
    n / 1024 = a ∧ (n / 64) % 8 = c ∧ ((n / 64) % 16) / 8 = b ∧
    (n % 64) / 32 = d ∧ (n % 32) / 8 = e ∧ n % 8 = f := by
  intro n
  have s8 := div_mod_step e 8 f (by decide) hf
  have s32 := div_mod_step d 32 (e * 8 + f) (by decide) (by omega)
  have s1024 := div_mod_step a 1024 (b * 512 + (c * 64 + (d * 32 + (e * 8 + f)))) (by decide) (by omega)
  have d64 : n / 64 = a * 16 + (b * 8 + c) ∧ n % 64 = d * 32 + (e * 8 + f) := by
    have : n = (a * 16 + (b * 8 + c)) * 64 + (d * 32 + (e * 8 + f)) := by dsimp [n]; omega
    rw [this]; exact div_mod_step (a * 16 + (b * 8 + c)) 64 _ (by decide) (by omega)
  have r16 : (a * 16 + (b * 8 + c)) % 16 = b * 8 + c :=
    (div_mod_step a 16 (b * 8 + c) (by decide) (by omega)).2
  have r8 : (a * 16 + (b * 8 + c)) % 8 = c := by
    have : a * 16 + (b * 8 + c) = (a * 2 + b) * 8 + c := by omega
    rw [this]; exact (div_mod_step (a * 2 + b) 8 c (by decide) hc).2
  have rb : (b * 8 + c) / 8 = b := (div_mod_step b 8 c (by decide) hc).1
  have m32 : n % 32 = e * 8 + f := by
    have : n = (a * 32 + b * 16 + c * 2 + d) * 32 + (e * 8 + f) := by dsimp [n]; omega
    rw [this]; exact (div_mod_step (a * 32 + b * 16 + c * 2 + d) 32 _ (by decide) (by omega)).2
  have m8 : n % 8 = f := by
    have : n = (a * 128 + b * 64 + c * 8 + d * 4 + e) * 8 + f := by dsimp [n]; omega
    rw [this]; exact (div_mod_step (a * 128 + b * 64 + c * 8 + d * 4 + e) 8 _ (by decide) hf).2
  exact ⟨s1024.1, by rw [d64.1, r8], by rw [d64.1, r16, rb], by rw [d64.2, s32.1], by rw [m32, s8.1], m8⟩

private theorem sm121a_reconstruct_log (k : Nat) :
    (k / 1024) * 1024 + (((k / 64) % 16) / 8) * 512 + ((k / 64) % 8) * 64 +
    ((k % 64) / 32) * 32 + ((k % 32) / 8) * 8 + (k % 8) = k := by
  let q := k / 64
  let r := k % 64
  have hk : k = q * 64 + r := by dsimp [q, r]; have := Nat.div_add_mod k 64; omega
  have hrlt : r < 64 := Nat.mod_lt k (by decide)
  have h1024 : k / 1024 = q / 16 := by
    have : 1024 = 64 * 16 := rfl
    rw [this, ← Nat.div_div_eq_div_mul]
  have h32 : k % 32 = r % 32 := by rw [hk, Nat.mul_comm q 64]; omega
  have h8 : k % 8 = r % 8 := by rw [hk]; omega
  rw [h1024, h32, h8]
  change (q / 16) * 1024 + ((q % 16) / 8) * 512 + (q % 8) * 64 +
    (r / 32) * 32 + ((r % 32) / 8) * 8 + (r % 8) = k
  have hq : (q / 16) * 1024 + ((q % 16) / 8) * 512 + (q % 8) * 64 = q * 64 := by
    have hq16 := Nat.div_add_mod q 16
    have u16 : q % 16 < 16 := Nat.mod_lt q (by decide)
    generalize q / 16 = qa at hq16
    generalize q % 16 = qr at hq16 u16
    have hqr : (qr / 8) * 512 + (qr % 8) * 64 = qr * 64 ∧ q % 8 = qr % 8 := by
      have : q % 8 = (16 * qa + qr) % 8 := by rw [hq16]
      omega
    rw [hqr.2]
    omega
  have hr : (r / 32) * 32 + ((r % 32) / 8) * 8 + (r % 8) = r := by omega
  omega

private theorem sm121a_reconstruct_phys (k : Nat) :
    (k / 1024) * 1024 + ((k % 1024) / 128) * 128 + ((k % 128) / 32) * 32 +
    ((k % 32) / 16) * 16 + ((k % 16) / 8) * 8 + (k % 8) = k := by
  let q := k / 128
  let r := k % 128
  have hk : k = q * 128 + r := by dsimp [q, r]; have := Nat.div_add_mod k 128; omega
  have hrlt : r < 128 := Nat.mod_lt k (by decide)
  have h1024 : k / 1024 = q / 8 := by
    have : 1024 = 128 * 8 := rfl
    rw [this, ← Nat.div_div_eq_div_mul]
  have hm1024 : (k % 1024) / 128 = q % 8 := by
    have hq8 := Nat.div_add_mod q 8
    have : k = (q / 8) * 1024 + ((q % 8) * 128 + r) := by omega
    have hlt : (q % 8) * 128 + r < 1024 := by have := Nat.mod_lt q (by decide : 0 < 8); omega
    rw [this, (div_mod_step (q / 8) 1024 _ (by decide) hlt).2,
      (div_mod_step (q % 8) 128 r (by decide) hrlt).1]
  have h32 : k % 32 = r % 32 := by rw [hk]; omega
  have h16 : k % 16 = r % 16 := by rw [hk]; omega
  have h8 : k % 8 = r % 8 := by rw [hk]; omega
  rw [h1024, hm1024, h32, h16, h8]
  change (q / 8) * 1024 + (q % 8) * 128 + (r / 32) * 32 +
    ((r % 32) / 16) * 16 + ((r % 16) / 8) * 8 + (r % 8) = k
  have hq : (q / 8) * 1024 + (q % 8) * 128 = q * 128 := by
    have := Nat.div_add_mod q 8
    omega
  have hr : (r / 32) * 32 + ((r % 32) / 16) * 16 + ((r % 16) / 8) * 8 + (r % 8) = r := by omega
  omega

/-- Basis checks pin the HMX quadrant order in addition to the generic bijection law. -/
theorem hmx_quadrants :
    (layoutEncode .hexagonHvxHmx128 ⟨32, by decide⟩).val = 1024 ∧
    (layoutEncode .hexagonHvxHmx128 ⟨64, by decide⟩).val = 32 := by decide

theorem layout_decode_encode (l : SuperTileLayout) (i : Fin 4096) :
    layoutDecode l (layoutEncode l i) = i := by
  cases l with
  | hexagonHvxHmx128 =>
    apply Fin.ext
    have hd := hmx_digits (i.val / 2048) (i.val % 64 / 32) (i.val % 2048 / 64)
      (i.val % 32) (by omega) (by omega) (by omega)
    simp only [layoutDecode, layoutEncode, Fin.val_mk]
    rw [hd.1, hd.2.1, hd.2.2.1, hd.2.2.2]
    omega
  | sm121aMmaFp4 =>
    apply Fin.ext
    have hb : ((i.val / 64) % 16) / 8 < 2 := by
      have : (i.val / 64) % 16 < 16 := Nat.mod_lt _ (by decide)
      omega
    have hc : (i.val / 64) % 8 < 8 := Nat.mod_lt _ (by decide)
    have hd : (i.val % 64) / 32 < 2 := by
      have : i.val % 64 < 64 := Nat.mod_lt _ (by decide)
      omega
    have he : (i.val % 32) / 8 < 4 := by
      have : i.val % 32 < 32 := Nat.mod_lt _ (by decide)
      omega
    have hf : i.val % 8 < 8 := Nat.mod_lt _ (by decide)
    have hi := sm121a_phys_extract (i.val / 1024) (((i.val / 64) % 16) / 8)
      ((i.val / 64) % 8) ((i.val % 64) / 32) ((i.val % 32) / 8) (i.val % 8) hb hc hd he hf
    dsimp only at hi
    simp only [layoutDecode, layoutEncode, Fin.val_mk]
    have hassoc : (i.val / 1024) * 1024 + ((i.val / 64) % 8) * 128 + ((i.val % 32) / 8) * 32 +
        ((i.val % 64) / 32) * 16 + (((i.val / 64) % 16) / 8) * 8 + (i.val % 8) =
        (i.val / 1024) * 1024 + (((i.val / 64) % 8) * 128 + (((i.val % 32) / 8) * 32 +
        (((i.val % 64) / 32) * 16 + ((((i.val / 64) % 16) / 8) * 8 + (i.val % 8))))) := by
      simp only [Nat.add_assoc]
    rw [hassoc, hi.1, hi.2.2.2.2.1, hi.2.1, hi.2.2.2.1, hi.2.2.1, hi.2.2.2.2.2]
    exact sm121a_reconstruct_log i.val
  | _ =>
    apply Fin.ext
    simp only [layoutDecode, layoutEncode, SuperTileLayout.lanes, Nat.reduceDiv, Fin.val_mk]
    omega

theorem layout_encode_decode (l : SuperTileLayout) (i : Fin 4096) :
    layoutEncode l (layoutDecode l i) = i := by
  cases l with
  | hexagonHvxHmx128 =>
    apply Fin.ext
    have hd := row_digits (i.val / 2048) (i.val % 2048 / 1024) (i.val % 1024 / 32)
      (i.val % 32) (by omega) (by omega) (by omega)
    simp only [layoutDecode, layoutEncode, Fin.val_mk]
    rw [hd.1, hd.2.1, hd.2.2.1, hd.2.2.2]
    omega
  | sm121aMmaFp4 =>
    apply Fin.ext
    have hb : (i.val % 16) / 8 < 2 := by
      have : i.val % 16 < 16 := Nat.mod_lt _ (by decide)
      omega
    have hc : (i.val % 1024) / 128 < 8 := by
      have : i.val % 1024 < 1024 := Nat.mod_lt _ (by decide)
      omega
    have hd : (i.val % 32) / 16 < 2 := by
      have : i.val % 32 < 32 := Nat.mod_lt _ (by decide)
      omega
    have he : (i.val % 128) / 32 < 4 := by
      have : i.val % 128 < 128 := Nat.mod_lt _ (by decide)
      omega
    have hf : i.val % 8 < 8 := Nat.mod_lt _ (by decide)
    have hl := sm121a_log_extract (i.val / 1024) ((i.val % 16) / 8)
      ((i.val % 1024) / 128) ((i.val % 32) / 16) ((i.val % 128) / 32) (i.val % 8) hb hc hd he hf
    dsimp only at hl
    simp only [layoutDecode, layoutEncode, Fin.val_mk]
    have hassoc : (i.val / 1024) * 1024 + ((i.val % 16) / 8) * 512 + ((i.val % 1024) / 128) * 64 +
        ((i.val % 32) / 16) * 32 + ((i.val % 128) / 32) * 8 + (i.val % 8) =
        (i.val / 1024) * 1024 + (((i.val % 16) / 8) * 512 + (((i.val % 1024) / 128) * 64 +
        (((i.val % 32) / 16) * 32 + (((i.val % 128) / 32) * 8 + (i.val % 8))))) := by
      simp only [Nat.add_assoc]
    rw [hassoc, hl.1, hl.2.1, hl.2.2.2.2.1, hl.2.2.2.1, hl.2.2.1, hl.2.2.2.2.2]
    exact sm121a_reconstruct_phys i.val
  | _ =>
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
