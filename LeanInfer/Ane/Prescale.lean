namespace LeanInfer.Ane

/-- IEEE-754 binary16 (FP16) maximum finite magnitude (`65504`). -/
def fp16MaxFinite : Nat := 65504

/-- Safe prescaling ceiling (`32768 = 2^15 <= 65504`) leaving 2x headroom for
    ANE systolic FP16 accumulation before overflow. -/
def fp16SafeCeiling : Nat := 32768

/-- Maximum byte budget for the dynamic `neMatmul` HWX kernel library (`2 MiB`). -/
def hwxLibraryBudgetBytes : Nat := 2 * 1024 * 1024

/-- Linux `/dev/accel/accel*` ANE chip family and ABI version aligned with `aurora-silicon/vane`. -/
inductive AneChipFamily where
  | h14AbiV2   -- M2 / M2 Air (version probe only; its v2 load/exec calls are not declared in C)
  | h16AbiV3   -- M4 / M4 Pro / M4 Max (aurora-silicon/vane ABI v3)
  | h17AbiV3   -- M5 / H17 (aurora-silicon/vane ABI v3)
  deriving Repr, DecidableEq, Inhabited, BEq

def AneChipFamily.abiVersion : AneChipFamily → Nat
  | .h14AbiV2 => 2
  | .h16AbiV3 => 3
  | .h17AbiV3 => 3

def AneChipFamily.chipId : AneChipFamily → Nat
  | .h14AbiV2 => 14
  | .h16AbiV3 => 16
  | .h17AbiV3 => 17

/-- Compute the smallest non-negative power-of-two right-shift `k` (`scale = 2^k`)
    such that `maxAbs / 2^k <= fp16SafeCeiling` (bounded by `k <= 32`).
    Because `2^k` is an exact power of two, prescaling and unscaling incur zero
    IEEE-754 mantissa rounding error in normal range. -/
def computePrescaleShift (maxAbs : Nat) : Nat :=
  let rec go (v k fuel : Nat) : Nat :=
    match fuel with
    | 0 => k
    | fuel' + 1 =>
      if v ≤ fp16SafeCeiling then k
      else go ((v + 1) / 2) (k + 1) fuel'
  go maxAbs 0 32

/-- Descriptor for one precompiled dynamic `neMatmul` HWX kernel in the `< 2 MiB` library. -/
structure HwxKernelEntry where
  chip       : AneChipFamily
  chunkM     : Nat   -- chunked prefill batch size in [16, 64]
  rows       : Nat
  cols       : Nat
  hwxBytes   : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Canonical `< 2 MiB` library of dynamic `neMatmul` HWX kernels for chunked prefill
    (`M = 16, 32, 64`) on Apple Silicon. -/
def defaultNeMatmulLibrary (chip : AneChipFamily) : List HwxKernelEntry :=
  [ { chip, chunkM := 16, rows := 2048, cols := 2048, hwxBytes := 196608 },
    { chip, chunkM := 32, rows := 2048, cols := 2048, hwxBytes := 262144 },
    { chip, chunkM := 64, rows := 2048, cols := 2048, hwxBytes := 393216 },
    { chip, chunkM := 16, rows := 4096, cols := 2048, hwxBytes := 262144 },
    { chip, chunkM := 32, rows := 4096, cols := 2048, hwxBytes := 327680 },
    { chip, chunkM := 64, rows := 4096, cols := 2048, hwxBytes := 458752 } ]

def totalHwxLibraryBytes (lib : List HwxKernelEntry) : Nat :=
  lib.foldl (fun acc e => acc + e.hwxBytes) 0

/-- Hybrid CPU-decode + ANE chunked prefill routing policy:
    `M < 16` stays on ARM64 CPU/AMX; `16 <= M <= 64` (multiple of 16) routes to ANE. -/
def shouldDispatchAne (mTokens : Nat) : Bool :=
  16 ≤ mTokens && mTokens ≤ 64 && mTokens % 16 == 0

end LeanInfer.Ane
