namespace LeanInfer.Pack

/-- Canonical interchange layouts for a 64×64 super-tile. These describe lane
    order, not a vendor ABI. Native kernel adapters must validate their own ABI. -/
inductive SuperTileLayout where
  | hexagonHvxHmx128 | armNeon | armI8mm | armAmx | cudaPtx | ane | sm121aMmaFp4
  deriving Repr, DecidableEq, BEq, Inhabited

inductive TilePrecision where
  | int4 | int8 | fp16 | nvfp4 | mxfp4 | mxfp8
  deriving Repr, DecidableEq, BEq, Inhabited

def TilePrecision.bits : TilePrecision → Nat
  | .int4 | .nvfp4 | .mxfp4 => 4 | .int8 | .mxfp8 => 8 | .fp16 => 16

/-- Quantized tiles carry 64 FP16 group scales (`128 B`), OCP MXFP4/MXFP8 block-32 `UE8M0` scales (`128 B`), or NVFP4 block-16 `E4M3` + `F32` `scale_2`/`input_scale` (`384 B`); FP16 tiles need no scales. -/
def TilePrecision.scaleBytes : TilePrecision → Nat
  | .int4 | .int8 | .mxfp4 | .mxfp8 => 128 | .nvfp4 => 384 | .fp16 => 0

def TilePrecision.tileBytes (p : TilePrecision) : Nat :=
  4096 * p.bits / 8 + p.scaleBytes

/-- Each canonical order groups row-major elements into hardware-sized lanes.
    HMX uses four row-major 32×32 subtiles; HVX payload/scales remain 128-byte aligned.
    `sm121aMmaFp4` models GB10 `sm_121a` `m16n8k64` 32-lane warp register order. -/
def SuperTileLayout.lanes : SuperTileLayout → Nat
  | .hexagonHvxHmx128 => 32
  | .armNeon => 8
  | .armI8mm => 4
  | .armAmx => 64
  | .cudaPtx => 16
  | .ane => 64
  | .sm121aMmaFp4 => 32

def SuperTileLayout.supports (l : SuperTileLayout) (p : TilePrecision) : Bool :=
  match l, p with
  | .ane, .int8 => false
  | .ane, .nvfp4 => false
  | .ane, .mxfp4 => false
  | .ane, .mxfp8 => false
  | _, _ => true

/-- Physical element offset of a logical row-major coordinate in one tile. -/
def layoutEncode (l : SuperTileLayout) (i : Fin 4096) : Fin 4096 :=
  match l with
  | .hexagonHvxHmx128 =>
    ⟨i.val / 2048 * 2048 + (i.val % 64 / 32) * 1024 +
      (i.val % 2048 / 64) * 32 + i.val % 32, by omega⟩
  | .sm121aMmaFp4 =>
    ⟨(i.val / 1024) * 1024 + ((i.val / 64) % 8) * 128 + ((i.val % 32) / 8) * 32 +
      ((i.val % 64) / 32) * 16 + (((i.val / 64) % 16) / 8) * 8 + (i.val % 8), by omega⟩
  | _ =>
    ⟨i.val % l.lanes * (4096 / l.lanes) + i.val / l.lanes, by
      cases l <;> simp [SuperTileLayout.lanes] <;> omega⟩

/-- Logical coordinate of a physical element offset. -/
def layoutDecode (l : SuperTileLayout) (i : Fin 4096) : Fin 4096 :=
  match l with
  | .hexagonHvxHmx128 =>
    ⟨i.val / 2048 * 2048 + (i.val % 1024 / 32) * 64 +
      (i.val % 2048 / 1024) * 32 + i.val % 32, by omega⟩
  | .sm121aMmaFp4 =>
    ⟨(i.val / 1024) * 1024 + ((i.val % 16) / 8) * 512 + ((i.val % 1024) / 128) * 64 +
      ((i.val % 32) / 16) * 32 + ((i.val % 128) / 32) * 8 + (i.val % 8), by omega⟩
  | _ =>
    ⟨i.val % (4096 / l.lanes) * l.lanes + i.val / (4096 / l.lanes), by
      cases l <;> simp [SuperTileLayout.lanes] <;> omega⟩

/-- A plan never changes precision or scale representation. Changing INT4 to FP16
    is numerical conversion, not invertible transcoding, and is deliberately separate. -/
structure LayoutTranscodePlan where
  source : SuperTileLayout
  target : SuperTileLayout
  precision : TilePrecision
  tiles : Nat
  deriving Repr, DecidableEq, Inhabited

def planLayoutTranscode (source target : SuperTileLayout) (precision : TilePrecision)
    (tiles : Nat) : Option LayoutTranscodePlan :=
  if source.supports precision && target.supports precision then
    some ⟨source, target, precision, tiles⟩
  else none

def LayoutTranscodePlan.inverse (p : LayoutTranscodePlan) : LayoutTranscodePlan :=
  { p with source := p.target, target := p.source }

def LayoutTranscodePlan.elementCount (p : LayoutTranscodePlan) : Nat := p.tiles * 4096

def LayoutTranscodePlan.byteCount (p : LayoutTranscodePlan) : Nat :=
  p.tiles * p.precision.tileBytes

/-- Scatter destination for a source physical element. Packed INT4 uses this
    offset's low bit as nibble selector; FP16 moves both bytes together. -/
def LayoutTranscodePlan.destination (p : LayoutTranscodePlan) (i : Fin 4096) : Fin 4096 :=
  layoutEncode p.target (layoutDecode p.source i)

/-- Bit address within a tile's payload (scales follow the payload unchanged). -/
def LayoutTranscodePlan.destinationBit (p : LayoutTranscodePlan) (i : Fin 4096) : Nat :=
  (p.destination i).val * p.precision.bits

/-- Pull a target tile from source elements. The type preserves tile/element
    counts; no padding, dropping, numeric conversion, or scale resampling occurs. -/
def transcodeElements {α : Type} (p : LayoutTranscodePlan)
    (tensor : Fin p.tiles → Fin 4096 → α) : Fin p.tiles → Fin 4096 → α :=
  fun tile i => tensor tile (layoutEncode p.source (layoutDecode p.target i))

/-- Bounded codes and canonical group scales: this reference represents packed
    values before byte serialization. FP16 codes are raw 16-bit patterns. -/
structure SuperTileTensor (tiles : Nat) (precision : TilePrecision) where
  elements : Fin tiles → Fin 4096 → Fin (2 ^ precision.bits)
  scales : Fin tiles → Fin (precision.scaleBytes / 2) → UInt16

def transcodeTensor (p : LayoutTranscodePlan)
    (tensor : SuperTileTensor p.tiles p.precision) : SuperTileTensor p.tiles p.precision :=
  { elements := transcodeElements p tensor.elements, scales := tensor.scales }

end LeanInfer.Pack
