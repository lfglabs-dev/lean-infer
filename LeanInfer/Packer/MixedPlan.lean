import LeanInfer.Packer.Packer

/-!
# `LeanInfer.Packer.MixedPlan` — apply `allocateMixedPrecision` to a pack plan

Input: a pack plan, a weight for each calibrated tensor and an average-bits budget.
Output: the same plan with new tile formats. Names, sources, shapes and order do not change.

The runtime decodes a layer's `exp_gu` and `exp_dn` with one format and one rotation, so the pair
is one allocation unit. Every other tiled tensor is its own unit. Tensors without a weight keep
their format and stay outside the budget. Weights rank units; they do not predict perplexity.
-/

namespace LeanInfer.Packer

open LeanInfer.IR
open LeanInfer.Pack

/-- Tile format for a supported width. -/
def quantFormatOfBits? : Nat → Option QuantFormat
  | 2 => some .hq2Had
  | 3 => some .hq3Had
  | 4 => some .hq4Tile
  | 8 => some .hq8Tile
  | _ => none

/-- Rotation used for a width. The runtime has kernels for 0 and 64 only, and HQ8 is unrotated. -/
def rotationOfBits (bits : Nat) : Nat := if bits == 8 then 0 else 64

/-- Change only the format and rotation. Both depend on the width alone, so tensors retargeted
    to one width always match. Fails when the shape cannot be rotated. -/
def retarget? (e : PackPlanEntry) (bits : Nat) : Option PackPlanEntry :=
  match quantFormatOfBits? bits with
  | none => none
  | some fmt =>
    if e.cols % 64 == 0 then some { e with fmt := fmt, hadBlock := rotationOfBits bits } else none

/-- Tensors the allocator may change: nonempty, super-tiled and rotatable. -/
def isMixable (e : PackPlanEntry) : Bool :=
  (tileFmtOfQuantFormat? e.fmt).isSome && 0 < e.rows && 0 < e.cols && e.cols % 64 == 0

/-- Runtime names of routed experts: `b.<i>.moe.exp_gu|exp_dn` and `mtp.l.moe.exp_gu|exp_dn`. -/
def routedPair? (name : String) : Option String :=
  if name.endsWith ".moe.exp_gu" || name.endsWith ".moe.exp_dn" then
    some (String.ofList (name.toList.take (name.length - 3)))
  else none

/-- Tensors with equal keys always receive the same format. -/
def mixKey (e : PackPlanEntry) : String := (routedPair? e.name).getD e.name

/-- One allocation unit. `weight` is the element-weighted sum of member weights. -/
structure MixUnit where
  key      : String
  elements : Nat
  weight   : Float
  deriving Inhabited

/-- Group calibrated tensors. `weights` are already scaled to at most 1. -/
def mixUnits (plan : Array PackPlanEntry) (weights : Array (Option Float)) : Array MixUnit := Id.run do
  let mut units : Array MixUnit := #[]
  for (e, w?) in plan.zip weights do
    if let some w := w? then
      let n := QuantFormat.padTo64 e.rows * QuantFormat.padTo64 e.cols
      let key := mixKey e
      match units.findIdx? (·.key == key) with
      | some i =>
        units := units.modify i fun u =>
          { u with elements := u.elements + n, weight := u.weight + w * n.toFloat }
      | none => units := units.push { key, elements := n, weight := w * n.toFloat }
  return units

/-- Fixed-point resolution of the largest mean weight. -/
def mixScoreScale : Nat := 1000000000

/-- Allocate widths for the units and rewrite the plan. -/
def applyMixedPrecision (plan : Array PackPlanEntry) (weights : Array (Option Float))
    (minBits maxBits : Nat) (budget : AverageBitsBudget) :
    Except String (Array PackPlanEntry × Array (MixUnit × Nat)) := do
  if weights.size != plan.size then .error "mixed plan: one weight slot per tensor is required"
  for (e, w?) in plan.zip weights do
    if let some w := w? then
      if !(w.isFinite && w ≥ 0.0) then .error s!"mixed plan: `{e.name}` has an invalid weight"
      if !isMixable e then .error s!"mixed plan: `{e.name}` cannot change format"
    else if (routedPair? e.name).isSome &&
        (plan.zip weights).any (fun p => p.2.isSome && mixKey p.1 == mixKey e) then
      .error s!"mixed plan: only half of the expert pair `{mixKey e}` is calibrated"
  let top := weights.foldl (fun m w => max m (w.getD 0.0)) 0.0
  if !(top > 0.0) then .error "mixed plan: no positive weight"
  let units := mixUnits plan (weights.map (·.map (· / top)))
  -- A positive weight may always request the maximum width. Rank decides who gets the budget.
  let score (u : MixUnit) : Nat :=
    if u.weight > 0.0 then
      8 + (u.weight / u.elements.toFloat * mixScoreScale.toFloat).floor.toUInt64.toNat
    else 0
  let layers := units.toList.zipIdx.map fun (u, i) =>
    { layerId := i, elements := u.elements, hessianTrace := score u, sensitivity := 1,
      minBits := minBits, maxBits := maxBits : LayerCalibration }
  match allocateMixedPrecision layers budget with
  | none => .error "mixed plan: invalid bounds or the budget is below the minimum width"
  | some alloc =>
    let mut bits : Array Nat := Array.replicate units.size 0
    for a in alloc do bits := bits.set! a.calibration.layerId a.bits
    let chosen := units.zip bits
    let out ← (plan.zip weights).mapM fun (e, w?) =>
      if w?.isNone then .ok e
      else
        let key := mixKey e
        match (chosen.find? (·.1.key == key)).bind (fun p => retarget? e p.2) with
        | some e' => .ok e'
        | none => .error s!"mixed plan: no valid format for `{e.name}`"
    .ok (out, chosen)

private def jsonStr (s : String) : String :=
  let hex (n : Nat) : String := String.ofList (Nat.toDigits 16 n)
  "\"" ++ s.foldl (fun acc c =>
    if c == '"' then acc ++ "\\\"" else if c == '\\' then acc ++ "\\\\"
    else if c.toNat < 32 then acc ++ "\\u" ++ "".pushn '0' (4 - (hex c.toNat).length) ++ hex c.toNat
    else acc.push c) "" ++ "\""

/-- Serialize a plan for `parsePackPlan`. -/
def renderPackPlan (plan : Array PackPlanEntry) : String :=
  let row (e : PackPlanEntry) : String :=
    let expert := match e.expert with | some k => s!",\"expert\":{k}" | none => ""
    "{" ++ s!"\"src\":{jsonStr e.src},\"name\":{jsonStr e.name},\"layer\":{e.layerIdx}," ++
    s!"\"fmt\":\"{quantFormatName e.fmt}\",\"rows\":{e.rows},\"cols\":{e.cols}," ++
    s!"\"hadBlock\":{e.hadBlock}{expert}" ++ "}"
  "{\"tensors\":[\n" ++ ",\n".intercalate (plan.toList.map row) ++ "\n]}\n"

end LeanInfer.Packer
