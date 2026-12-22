import LeanInfer.Packer.Packer

/-!
# `LeanInfer.Packer.MixedPlan` — apply `allocateMixedPrecision` to a pack plan

Input: a pack plan, one error weight per quantized tensor and an average-bits budget.
Output: the same plan with new tile formats. Names, sources, shapes and order do not change.

The runtime decodes all routed experts of a layer with one format and one stride, so they form
one allocation unit. Every other quantized tensor is its own unit. The weight is the mean squared
activation times the mean squared weight. It ranks units; it does not predict perplexity.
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

/-- Change only the format and rotation. HQ2/HQ3 need the 64-wide rotation, HQ4 keeps the
    rotation it had and HQ8 has none. Fails when the shape cannot be rotated. -/
def retarget? (e : PackPlanEntry) (bits : Nat) : Option PackPlanEntry :=
  match quantFormatOfBits? bits with
  | none => none
  | some fmt =>
    if isHadamardRotatedQuant fmt then
      if e.cols % 64 == 0 then
        some { e with fmt := fmt, hadBlock := if e.hadBlock == 0 then 64 else e.hadBlock }
      else none
    else some { e with fmt := fmt, hadBlock := if allowsOptionalHadamardQuant fmt then e.hadBlock else 0 }

/-- Tensors the allocator may change: super-tiled and rotatable. -/
def isMixable (e : PackPlanEntry) : Bool :=
  (tileFmtOfQuantFormat? e.fmt).isSome && e.cols % 64 == 0

def isRoutedExpert (e : PackPlanEntry) : Bool :=
  (e.name.splitOn ".routed_exps.").length > 1

/-- Tensors with equal keys always receive the same format. -/
def mixKey (e : PackPlanEntry) : String :=
  if isRoutedExpert e then s!"layer {e.layerIdx} routed experts" else e.name

/-- One allocation unit. `weight` is the element-weighted sum of member weights. -/
structure MixUnit where
  key      : String
  elements : Nat
  weight   : Float
  deriving Inhabited

def mixUnits (plan : Array PackPlanEntry) (weights : Array Float) : Array MixUnit := Id.run do
  let mut units : Array MixUnit := #[]
  for (e, w) in plan.zip weights do
    if isMixable e then
      let n := QuantFormat.padTo64 e.rows * QuantFormat.padTo64 e.cols
      let key := mixKey e
      match units.findIdx? (·.key == key) with
      | some i =>
        units := units.modify i fun u =>
          { u with elements := u.elements + n, weight := u.weight + w * n.toFloat }
      | none =>
        units := units.push { key, elements := n, weight := w * n.toFloat }
  return units

/-- Fixed-point resolution of the largest mean weight. -/
def mixScoreScale : Nat := 1000000000

/-- Allocate widths for the units and rewrite the plan. -/
def applyMixedPrecision (plan : Array PackPlanEntry) (weights : Array Float)
    (minBits maxBits : Nat) (budget : AverageBitsBudget) :
    Except String (Array PackPlanEntry × Array (MixUnit × Nat)) := do
  if weights.size != plan.size then .error "mixed plan: one weight per tensor is required"
  if !(weights.all fun w => w.isFinite && w ≥ 0.0) then
    .error "mixed plan: weights must be finite and non-negative"
  let units := mixUnits plan weights
  if units.isEmpty then .error "mixed plan: no tensor can change format"
  let mean (u : MixUnit) : Float := u.weight / u.elements.toFloat
  let top := units.foldl (fun m u => max m (mean u)) 0.0
  if !(top > 0.0) then .error "mixed plan: all weights are zero"
  let layers := units.toList.zipIdx.map fun (u, i) =>
    { layerId := i, elements := u.elements, sensitivity := 1, minBits := minBits, maxBits := maxBits
      hessianTrace := (mean u / top * mixScoreScale.toFloat).floor.toUInt64.toNat : LayerCalibration }
  match allocateMixedPrecision layers budget with
  | none => .error "mixed plan: invalid bounds or the budget is below the minimum width"
  | some alloc =>
    let mut bits : Array Nat := Array.replicate units.size 0
    for a in alloc do bits := bits.set! a.calibration.layerId a.bits
    let chosen := units.zip bits
    let out ← plan.mapM fun e =>
      if isMixable e then
        let key := mixKey e
        match (chosen.find? (·.1.key == key)).bind (fun p => retarget? e p.2) with
        | some e' => .ok e'
        | none => .error s!"mixed plan: no valid format for `{e.name}`"
      else .ok e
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
