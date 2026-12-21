import LeanInfer.IR.BlockGraph

namespace LeanInfer.Models
open LeanInfer.IR

/-- Shared declarative layer builder; indices are contiguous from zero. -/
def decoderLayers (count hidden : Nat) (seq : Nat → SequenceMixOp)
    (chan : Nat → ChannelMixOp) (offsetNorm : Bool := false) (rmsEpsMicro : Nat := 1) : List LayerBlock :=
  (List.range count).map fun i =>
    { layerIdx := i, hiddenDim := hidden, offsetOneRmsNorm := offsetNorm, rmsEpsMicro := rmsEpsMicro,
      seqMix := seq i, chanMix := chan i }

/-- Text decoder of Meta-Llama-3-8B (not the multimodal frontend). -/
def llama3_8b : ModelArchSpec := {
  name := "llama-3-8b", vocabSize := 128256, hiddenDim := 4096, maxContext := 8192
  embedQuant := .hq4Tile, lmHeadQuant := .hq4Tile
  layers := decoderLayers 32 4096 (fun _ => .denseCausalAttn 32 8 128 .hq4Tile)
    (fun _ => .denseSwiGlu 4096 14336 .hq4Tile) false 10
}

/-- Scout text decoder: 48 layers, 16 routed experts/top-1, one shared expert;
    every fourth layer uses global NoPE (interleaved RoPE/NoPE). -/
def llama4Scout : ModelArchSpec := {
  name := "llama-4-scout", vocabSize := 202048, hiddenDim := 5120, maxContext := 10485760
  embedQuant := .hq4Tile, lmHeadQuant := .hq4Tile
  layers := decoderLayers 48 5120
    (fun i => .windowedCausalAttn 40 8 128 0 (i % 4 != 3) .hq4Tile)
    (fun _ => .fusedMoeSwiGlu 5120 8192 8192 16 1 false .none .none .hq4Tile .hq4Tile) false 10
}
end LeanInfer.Models
