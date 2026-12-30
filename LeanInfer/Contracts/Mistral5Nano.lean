import LeanInfer.IR.BlockGraph
import LeanInfer.Pack.MxfpMath
import LeanInfer.Contracts.Nvfp4Tile
import LeanInfer.Models.Mistral5Nano

/-!
# `LeanInfer.Contracts.Mistral5Nano` — Plain-Lean Contracts for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`), OCP `MXFP4`/`MXFP8` (`UE8M0`) & Reversible Wide-Residual Refusal Projection

Follows `formal-specs` Summit criteria (`0 import Lean`, plain Lean `Prop` over domain types,
parameterized so realistic mutants are kernel-refuted against the exact same statements):

1. `MxfpUe8m0FailClosed`: OCP `UE8M0` block-32 scale validator rejects NaN (`0xFF`) and out-of-byte
   values (`≥ 255`) fail-closed; `decodeUe8m0Dyadic` is strictly positive across `0..254`, maps `127`
   to `2^127` (`1.0`), and satisfies exact power-of-two doubling `decode (e + 1) = 2 * decode e`.
2. `Mxfp4AndMxfp8SuperTileLayoutSound`: `mxfp4Tile` (`2176 B = 17 × 128 B`) and `mxfp8Tile`
   (`4224 B = 33 × 128 B`) are 128-byte aligned with pairwise disjoint, non-aliasing payload and
   block-32 `UE8M0` scale regions.
3. `Sm121aMxfp4WarpDotEquiv`: GB10 Blackwell `sm_121a` `kind::mxf4` (`m16n8k64 ... scale_vec::2X ... ue8m0`)
   warp-quad accumulation over `sm121aMmaFp4`-encoded storage equals the mathematical row-major
   block-32 scaled dot product `mxfp4SuperTileRowDot` for all inputs.
4. `Mistral5HybridPatternSound`: fail-closed `hybrid_layer_pattern` parser accepts the 72-sublayer
   Mistral 5 Nano pattern into exactly `40` decoder blocks (`32` `GDP` + `8` `DSA` mixers; `4` dense
   clamped-`ReLU²` + `8` mixer-only `M*` + `28` `LatentMoE` FFNs), maps all `72` sublayers monotonically
   onto `0..39`, and rejects empty, FFN-leading, or consecutive-FFN malformed patterns.
5. `ReversibleOrthogonalProjectionSound`: zero-requantization directional projection
   `projectOutDirectionScaled` recovers the immutable base vector identically at `alpha = 0`,
   annihilates the target direction (`⟨P(x), u⟩ = 0`) at `alpha = 1` (`normSq = ⟨u, u⟩`), and leaves
   every orthogonal feature (`⟨v, u⟩ = 0`) completely invariant for all `alpha`.
6. `SteeringRowsIndependent`: in a step shared by several chats, a row depends only on its own
   activation and its own chat's strength, and a row of strength `0` is the base activation
   whatever the strengths of the other rows are; a row of strength `1` is orthogonal to `u`.
-/

namespace LeanInfer.Contracts

open LeanInfer.IR LeanInfer.Pack LeanInfer.Models

/-- Contract 1: Fail-closed OCP `UE8M0` block-32 scale validation & exact dyadic power-of-two law. -/
def MxfpUe8m0FailClosed
    (validUe8m0 : Nat → Bool)
    (decodeDyadic : Nat → Nat) : Prop :=
  (∀ b : Nat, validUe8m0 b = true ↔ b < 255) ∧
  validUe8m0 0xFF = false ∧
  decodeDyadic 0 = 1 ∧
  decodeDyadic 127 = 2 ^ 127 ∧
  (∀ b : Nat, validUe8m0 b = true → 0 < decodeDyadic b) ∧
  (∀ e : Nat, decodeDyadic (e + 1) = 2 * decodeDyadic e)

/-- Contract 2: `mxfp4Tile` (`2176 B`) and `mxfp8Tile` (`4224 B`) 128-byte super-tile alignment
    and pairwise non-aliasing bit/byte regions. -/
def MxfpSuperTileLayoutSound
    (mxfp4Bytes mxfp8Bytes : Nat)
    (mxfp4NibBitOff : Fin 64 → Fin 64 → Nat)
    (mxfp4ScaleOff : Fin 64 → Fin 2 → Nat)
    (mxfp8ElemOff : Fin 64 → Fin 64 → Nat)
    (mxfp8ScaleOff : Fin 64 → Fin 2 → Nat) : Prop :=
  mxfp4Bytes = QuantFormat.mxfp4Tile.superTileBytes ∧
  mxfp4Bytes = 2176 ∧
  mxfp4Bytes % 128 = 0 ∧
  mxfp8Bytes = QuantFormat.mxfp8Tile.superTileBytes ∧
  mxfp8Bytes = 4224 ∧
  mxfp8Bytes % 128 = 0 ∧
  -- `mxfp4Tile` 4-bit nibbles lie in `[0, 16384)` bits (`[0, 2048)` B) and never alias
  (∀ r c : Fin 64, mxfp4NibBitOff r c + 4 ≤ 2048 * 8) ∧
  (∀ r1 c1 r2 c2 : Fin 64, (r1, c1) ≠ (r2, c2) →
    IntervalsDisjoint (mxfp4NibBitOff r1 c1) 4 (mxfp4NibBitOff r2 c2) 4) ∧
  -- `mxfp4Tile` block-32 `UE8M0` scales lie strictly in `[2048, 2176)` and never alias
  (∀ r : Fin 64, ∀ b : Fin 2, 2048 ≤ mxfp4ScaleOff r b ∧ mxfp4ScaleOff r b + 1 ≤ mxfp4Bytes) ∧
  (∀ r1 : Fin 64, ∀ b1 : Fin 2, ∀ r2 : Fin 64, ∀ b2 : Fin 2, (r1, b1) ≠ (r2, b2) →
    mxfp4ScaleOff r1 b1 ≠ mxfp4ScaleOff r2 b2) ∧
  -- `mxfp8Tile` `FP8 E4M3` elements lie strictly in `[0, 4096)` and never alias
  (∀ r c : Fin 64, mxfp8ElemOff r c + 1 ≤ 4096) ∧
  (∀ r1 c1 r2 c2 : Fin 64, (r1, c1) ≠ (r2, c2) → mxfp8ElemOff r1 c1 ≠ mxfp8ElemOff r2 c2) ∧
  -- `mxfp8Tile` block-32 `UE8M0` scales lie strictly in `[4096, 4224)` and never alias
  (∀ r : Fin 64, ∀ b : Fin 2, 4096 ≤ mxfp8ScaleOff r b ∧ mxfp8ScaleOff r b + 1 ≤ mxfp8Bytes) ∧
  (∀ r1 : Fin 64, ∀ b1 : Fin 2, ∀ r2 : Fin 64, ∀ b2 : Fin 2, (r1, b1) ≠ (r2, b2) →
    mxfp8ScaleOff r1 b1 ≠ mxfp8ScaleOff r2 b2)

/-- Contract 3: GB10 Blackwell `sm_121a` `kind::mxf4` warp-quad dot-product schedule over
    `sm121aMmaFp4`-transcoded storage equals row-major block-32 scaled `mxfp4SuperTileRowDot`. -/
def Sm121aMxfp4WarpDotEquiv
    (warpDot :
      (Fin 4096 → Fin 16) →
      (Fin 64 → Fin 2 → Int) →
      (Fin 64 → Int) →
      Fin 64 → Int) : Prop :=
  ∀ (codes : Fin 64 → Fin 64 → Fin 16)
    (blockScale : Fin 64 → Fin 2 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64),
    let rowMajor : Fin 4096 → Fin 16 := fun i => codes (storageRow i) (storageCol i)
    let phys : Fin 4096 → Fin 16 := fun p => rowMajor (layoutDecode .sm121aMmaFp4 p)
    warpDot phys blockScale x r = mxfp4SuperTileRowDot codes blockScale x r

/-- Contract 4: Mistral 5 Nano 72-sublayer `hybrid_layer_pattern` fail-closed parser & block schedule. -/
def Mistral5HybridPatternSound
    (parse : String → Option (List (Mistral5MixerKind × Mistral5FfnKind)))
    (subToBlk : String → Option (List Nat)) : Prop :=
  parse "" = none ∧
  parse "-M" = none ∧
  parse "M--" = none ∧
  parse "MEE" = none ∧
  parse "MX" = none ∧
  (∃ specs,
    parse mistral5NanoHybridPattern = some specs ∧
    specs.length = 40 ∧
    (specs.filter (fun p => p.1 == .gdpLinear)).length = 32 ∧
    (specs.filter (fun p => p.1 == .dsaSparseMqa)).length = 8 ∧
    (specs.filter (fun p => p.2 == .denseRelu2)).length = 4 ∧
    (specs.filter (fun p => p.2 == .none)).length = 8 ∧
    (specs.filter (fun p => p.2 == .latentMoeRelu2)).length = 28) ∧
  (∃ blkMap,
    subToBlk mistral5NanoHybridPattern = some blkMap ∧
    blkMap.length = 72 ∧
    blkMap.head? = some 0 ∧
    blkMap.getLast? = some 39)

/-- Contract 5: Reversible zero-requantization orthogonal refusal-direction projection
    (`alpha = 0` exact immutable base identity, `alpha = 1` exact direction annihilation,
    and orthogonal-subspace invariance for all `alpha`). -/
def ReversibleOrthogonalProjectionSound
    (proj : (n : Nat) → Int → Int → (Fin n → Int) → (Fin n → Int) → (Fin n → Int)) : Prop :=
  -- 1. Base-model bit-exact identity when `alpha = 0`
  (∀ (n : Nat) (normSq : Int) (x u : Fin n → Int) (i : Fin n),
    proj n normSq 0 x u i = normSq * x i) ∧
  -- 2. Full direction annihilation (`⟨P(x), u⟩ = 0`) when `alpha = 1` and `normSq = ⟨u, u⟩`
  (∀ (n : Nat) (x u : Fin n → Int),
    intVecDot n (proj n (intVecDot n u u) 1 x u) u = 0) ∧
  -- 3. Zero collateral perturbation on every vector orthogonal to `u` (`⟨v, u⟩ = 0`) for any `alpha`
  (∀ (n : Nat) (normSq alpha : Int) (v u : Fin n → Int),
    intVecDot n v u = 0 → ∀ i : Fin n, proj n normSq alpha v u i = normSq * v i)

/-- Contract 6: Chats of different strengths can share one step (`alpha m` belongs to row `m`). -/
def SteeringRowsIndependent
    (steer : (M n : Nat) → Int → (Fin M → Int) → (Fin M → Fin n → Int) → (Fin n → Int) →
      Fin M → Fin n → Int) : Prop :=
  -- 1. Other rows have no influence, neither through their activations nor through their strengths
  (∀ (M n : Nat) (normSq : Int) (alpha beta : Fin M → Int) (x y : Fin M → Fin n → Int)
      (u : Fin n → Int) (m : Fin M),
    alpha m = beta m → x m = y m → steer M n normSq alpha x u m = steer M n normSq beta y u m) ∧
  -- 2. A row of strength `0` is the base activation
  (∀ (M n : Nat) (normSq : Int) (alpha : Fin M → Int) (x : Fin M → Fin n → Int)
      (u : Fin n → Int) (m : Fin M) (i : Fin n),
    alpha m = 0 → steer M n normSq alpha x u m i = normSq * x m i) ∧
  -- 3. A row of strength `1` has no component left along `u`
  (∀ (M n : Nat) (alpha : Fin M → Int) (x : Fin M → Fin n → Int) (u : Fin n → Int) (m : Fin M),
    alpha m = 1 → intVecDot n (steer M n (intVecDot n u u) alpha x u m) u = 0)

end LeanInfer.Contracts
