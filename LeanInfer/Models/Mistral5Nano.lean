import LeanInfer.IR.BlockGraph
import LeanInfer.Planner.VaBanks

namespace LeanInfer.Models

open LeanInfer.IR
open LeanInfer.Planner

/-!
# `LeanInfer.Models.Mistral5Nano` — Declarative Ground-Truth Specification for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

Verified directly against `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`params.json` + 4 consolidated
`safetensors` shards, `60,861` tensors) and `vllm/models/mistral/mistral_large5/nvidia/model.py`:
- `vocabSize = 262144` (Tekken `n4-v6`), `hiddenDim = 3072`, `maxContext = 1048576` (`1M` tokens).
- **3-stream Wide Residual Highway** (`residualStreams = 3`, `max_forget = 0.1`, standard RMSNorm `eps = 1e-5`).
- **72-sublayer `hybrid_layer_pattern`**:
  `"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"`
  folding fail-closed into **40 decoder blocks (`0..39`)**:
  * `32` **`M` (`gatedDeltaProduct` / GDP)** mixers: `24` QK/V heads, `qkHeadDim = 128`, `valHeadDim = 64`,
    `convKernel = 4`, `numHouseholder = 3`, `softplus` decay, Mamba2 `RMSNormGated` output.
  * `8` **`*` (`dsaSparseMqa` / DSA)** mixers (blocks `3, 7, 12, 17, 22, 27, 32, 36`): `16` Q heads, `1` KV head,
    `headDim = 256`, **NoPE** (`useRope = false`), `topK = 2048`, `4` FP8 `128d` indexer heads, `fp8KvCache = true`.
  * `4` **`-` (`denseClampedRelu2`)** FFNs (blocks `0, 1, 38, 39`): `3072 -> 12288 -> 3072`, tanh-clamped `ReLU²` (`c = 16`).
  * `8` **`none` (`noChannelMix`)** transition blocks (`M*`: blocks `2, 6, 11, 16, 21, 26, 31, 35`).
  * `28` **`E` (`latentShortcutMoeRelu2`)** blocks: `3072 -> 768` latent bottleneck + RMSNorm, `512` routed experts
    (`768 <-> 4096` 2-matrix clamped-`ReLU²` in native OCP `mxfp4Tile`, `topK = 10` normalized sigmoid + score-space
    `router_biases`, `routed_scale = 3.16`), `1` shared expert (`3072 <-> 4096` in `mxfp8Tile`), and `shortcut_moe_pos1 = true`.
- **Built-in `mtp_layers.0` MTP Head** (`depth = 3`, `[RMSNorm_e(embed) || RMSNorm_h(h)] -> mtp_linear (6144 -> 3072)`,
  1 single-stream `DSA + LatentMoE` decoder block sharing `tok_embeddings.weight` and `output.weight`).
- **30-Layer Pixtral Vision Encoder** (`hidden_size = 2048`, `intermediate_size = 6144`, `16` heads, `patch_size = 14`,
  `max_image_size = 1540`, `spatial_merge_size = 2`, image tokens `10 / 12 / 13`).
-/

/--Mixer kind in a Mistral 5 `hybrid_layer_pattern`. -/
inductive Mistral5MixerKind where
  | gdpLinear
  | dsaSparseMqa
  deriving Repr, DecidableEq, Inhabited, BEq

/-- FFN kind attached to a mixer block in a Mistral 5 `hybrid_layer_pattern`. -/
inductive Mistral5FfnKind where
  | none
  | denseRelu2
  | latentMoeRelu2
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Ground-truth 72-character `hybrid_layer_pattern` from `NemoChonk-Nano-95B-A7B-Preview/params.json`. -/
def mistral5NanoHybridPattern : String :=
  "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

private def parsePatternCharsAux :
    List Char → Option (Mistral5MixerKind × Mistral5FfnKind) →
    Option (List (Mistral5MixerKind × Mistral5FfnKind))
  | [], none => some []
  | [], some cur => some [cur]
  | c :: cs, cur? =>
    if c == 'M' then
      match cur? with
      | none => parsePatternCharsAux cs (some (.gdpLinear, .none))
      | some done => (parsePatternCharsAux cs (some (.gdpLinear, .none))).map (done :: ·)
    else if c == '*' then
      match cur? with
      | none => parsePatternCharsAux cs (some (.dsaSparseMqa, .none))
      | some done => (parsePatternCharsAux cs (some (.dsaSparseMqa, .none))).map (done :: ·)
    else if c == '-' then
      match cur? with
      | some (m, .none) => (parsePatternCharsAux cs none).map ((m, .denseRelu2) :: ·)
      | _ => none
    else if c == 'E' then
      match cur? with
      | some (m, .none) => (parsePatternCharsAux cs none).map ((m, .latentMoeRelu2) :: ·)
      | _ => none
    else
      none

/-- Fail-closed parser of Mistral 5's `hybrid_layer_pattern` matching `vllm.models.mistral.common.layer_pattern`:
    each block starts with a mixer (`M` or `*`) followed by at most one FFN (`-` or `E`). Rejects empty
    patterns, leading FFNs, consecutive FFNs (`--`, `EE`, `-E`, `E-`), or unknown symbols. -/
def parseMistral5HybridPattern (pattern : String) : Option (List (Mistral5MixerKind × Mistral5FfnKind)) :=
  match pattern.toList with
  | [] => none
  | cs => parsePatternCharsAux cs none

private def sublayerBlocksAux : List Char → Option Nat → Option (List Nat)
  | [], _ => some []
  | c :: cs, blk? =>
    if c == 'M' || c == '*' then
      let nextBlk := match blk? with | none => 0 | some b => b + 1
      (sublayerBlocksAux cs (some nextBlk)).map (nextBlk :: ·)
    else if c == '-' || c == 'E' then
      match blk? with
      | none => none
      | some b => (sublayerBlocksAux cs (some b)).map (b :: ·)
    else
      none

/-- Map each consolidated sublayer index (`0..71`) in `pattern` to its fused decoder block index (`0..39`),
    matching `blocks_of_sublayers` in `layer_pattern.py`. -/
def mistral5SublayerToBlock (pattern : String) : Option (List Nat) :=
  match parseMistral5HybridPattern pattern with
  | none => none
  | some _ => sublayerBlocksAux pattern.toList none

def mistral5SeqMixOfKind : Mistral5MixerKind → SequenceMixOp
  | .gdpLinear =>
    .gatedDeltaProduct
      (numValHeads    := 24)
      (numQkHeads     := 24)
      (qkHeadDim      := 128)
      (valHeadDim     := 64)
      (convKernel     := 4)
      (numHouseholder := 3)
      (projQuant      := .mxfp8Tile)
  | .dsaSparseMqa =>
    .dsaSparseMqa
      (numQHeads      := 16)
      (numKvHeads     := 1)
      (headDim        := 256)
      (topK           := 2048)
      (indexerHeads   := 4)
      (indexerHeadDim := 128)
      (useRope        := false)
      (fp8KvCache     := true)
      (projQuant      := .mxfp8Tile)

def mistral5ChanMixOfKind : Mistral5FfnKind → ChannelMixOp
  | .none => .noChannelMix
  | .denseRelu2 =>
    .denseClampedRelu2
      (hiddenDim  := 3072)
      (intermDim  := 12288)
      (clampScale := 16)
      (quant      := .mxfp8Tile)
  | .latentMoeRelu2 =>
    .latentShortcutMoeRelu2
      (hiddenDim       := 3072)
      (latentDim       := 768)
      (expertIntermDim := 4096)
      (sharedIntermDim := 4096)
      (numRoutedExps   := 512)
      (topK            := 10)
      (clampScale      := 16)
      (hasShortcutPos1 := true)
      (routedQuant     := .mxfp4Tile)
      (latentQuant     := .mxfp8Tile)
      (sharedQuant     := .mxfp8Tile)

private def buildMistral5LayersAux : Nat → List (Mistral5MixerKind × Mistral5FfnKind) → List LayerBlock
  | _, [] => []
  | idx, (mixK, ffnK) :: rest =>
    { layerIdx         := idx
      hiddenDim        := 3072
      residualStreams  := 3
      hcLowRank        := 0
      offsetOneRmsNorm := false
      rmsEpsMicro      := 10
      seqMix           := mistral5SeqMixOfKind mixK
      chanMix          := mistral5ChanMixOfKind ffnK
      hasEngram        := false } :: buildMistral5LayersAux (idx + 1) rest

/-- All 40 fused wide-residual decoder blocks of Mistral 5 Nano derived from `mistral5NanoHybridPattern`. -/
def mistral5NanoLayers : List LayerBlock :=
  match parseMistral5HybridPattern mistral5NanoHybridPattern with
  | some specs => buildMistral5LayersAux 0 specs
  | none => []

/-- Built-in `mtp_layers.0` 3-step Multi-Token Prediction head (`[RMSNorm_e || RMSNorm_h] -> mtp_linear`). -/
def mistral5NanoMtpHead : MtpHeadSpec := {
  mtpLayerIdx  := 40
  maxDraftTree := 3
  ehProjInDim  := 6144
  ehProjQuant  := .mxfp8Tile
  seqMix       := mistral5SeqMixOfKind .dsaSparseMqa
  chanMix      := mistral5ChanMixOfKind .latentMoeRelu2
}

/-- Declarative 30-layer Pixtral vision encoder metadata accompanying Mistral 5 Nano. -/
structure PixtralVitSpec where
  numLayers        : Nat := 30
  hiddenDim        : Nat := 2048
  intermDim        : Nat := 6144
  numHeads         : Nat := 16
  patchSize        : Nat := 14
  maxImageSize     : Nat := 1540
  spatialMergeSize : Nat := 2
  imageTokenId     : Nat := 10
  imageBreakId     : Nat := 12
  imageEndId       : Nat := 13
  deriving Repr, DecidableEq, Inhabited, BEq

def mistral5PixtralVitSpec : PixtralVitSpec := {}

/-- Complete ground-truth `Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)` specification. -/
def mistral5Nano_95b_a7b : ModelArchSpec := {
  name             := "mistral-5-nano-95b-a7b-mtp"
  vocabSize        := 262144
  hiddenDim        := 3072
  residualStreams  := 3
  hcLowRank        := 0
  offsetOneRmsNorm := false
  maxContext       := 1048576
  embedQuant       := .bf16
  lmHeadQuant      := .mxfp8Tile
  layers           := mistral5NanoLayers
  engram?          := none
  mtp?             := some mistral5NanoMtpHead
}

end LeanInfer.Models
