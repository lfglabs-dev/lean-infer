namespace LeanInfer.Packer

/-- Exact, nonnegative fixed-point calibration data. The caller chooses one common
    scale for Hessian trace and sensitivity across layers. No Float enters the policy. -/
structure LayerCalibration where
  layerId : Nat
  elements : Nat
  hessianTrace : Nat
  sensitivity : Nat
  minBits : Nat := 2
  maxBits : Nat := 8
  deriving Repr, DecidableEq, Inhabited

def LayerCalibration.score (l : LayerCalibration) : Nat := l.hessianTrace * l.sensitivity

/-- Widths with existing HQ payload codecs. -/
def supportedMixedBits (bits : Nat) : Bool :=
  bits == 2 || bits == 3 || bits == 4 || bits == 8

def LayerCalibration.isValid (l : LayerCalibration) : Bool :=
  decide (0 < l.elements ∧ 2 ≤ l.minBits ∧ l.minBits ≤ l.maxBits ∧ l.maxBits ≤ 8) &&
    supportedMixedBits l.minBits

structure LayerAllocation where
  calibration : LayerCalibration
  bits : Nat
  deriving Repr, DecidableEq, Inhabited

def allocationCost : List LayerAllocation → Nat
  | [] => 0
  | a :: rest => a.bits * a.calibration.elements + allocationCost rest

def calibrationElements : List LayerCalibration → Nat
  | [] => 0
  | l :: rest => l.elements + calibrationElements rest

/-- Candidate width increases monotonically with sensitivity, within layer bounds.
    A zero score requests only the minimum. The score unit is caller-controlled. -/
def requestedBits (l : LayerCalibration) : Nat :=
  l.minBits + min (l.maxBits - l.minBits) l.score

/-- Round a funded promotion down to an existing codec, never up through the budget. -/
def allocatedExtra (l : LayerCalibration) (spare : Nat) : Nat :=
  let cap := l.minBits + min (requestedBits l - l.minBits) (spare / l.elements)
  if l.minBits ≤ 8 ∧ 8 ≤ cap then 8 - l.minBits
  else if l.minBits ≤ 4 ∧ 4 ≤ cap then 4 - l.minBits
  else if l.minBits ≤ 3 ∧ 3 ≤ cap then 3 - l.minBits
  else 0

/-- Allocate minima first; spend the remaining bit-element budget in descending
    Hessian score order. No global optimum of quantization error is claimed. -/
def allocateExtras : List LayerCalibration → Nat → List LayerAllocation
  | [], _ => []
  | l :: rest, spare =>
    let extra := allocatedExtra l spare
    { calibration := l, bits := l.minBits + extra } ::
      allocateExtras rest (spare - extra * l.elements)

def minimumCost : List LayerCalibration → Nat
  | [] => 0
  | l :: rest => l.minBits * l.elements + minimumCost rest

/-- Rational average-bits budget: numerator / denominator (e.g. 7/2 = 3.5 bits).
    Weighting is by parameter count, not by layer count. Metadata/scales excluded. -/
structure AverageBitsBudget where
  numerator : Nat
  denominator : Nat
  deriving Repr, DecidableEq, Inhabited

def AverageBitsBudget.capacity (b : AverageBitsBudget) (layers : List LayerCalibration) : Nat :=
  b.numerator * calibrationElements layers / b.denominator

/-- Reject invalid statistics, duplicate layer ids, zero denominator, and infeasible
    minima. Return allocations in priority order, retaining the original layer ids. -/
def allocateMixedPrecision (layers : List LayerCalibration) (budget : AverageBitsBudget) :
    Option (List LayerAllocation) :=
  let sorted := layers.mergeSort (fun a b => a.score ≥ b.score)
  if sorted.all LayerCalibration.isValid && decide ((layers.map LayerCalibration.layerId).Nodup) &&
      decide (0 < budget.denominator) && decide (minimumCost sorted ≤ budget.capacity layers) then
    -- Sorting cannot change the mandatory cost; compute spare on that same order.
    some (allocateExtras sorted (budget.capacity layers - minimumCost sorted))
  else none

end LeanInfer.Packer
