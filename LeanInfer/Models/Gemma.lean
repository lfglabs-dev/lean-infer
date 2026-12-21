import LeanInfer.Models.Llama

namespace LeanInfer.Models
open LeanInfer.IR

/-- Gemma-3-4B text decoder: five local sliding-window layers per global layer,
    GeGLU, offset RMSNorm. Vision encoder and tokenizer behavior are outside BlockGraph. -/
def gemma3_4b : ModelArchSpec := {
  name := "gemma-3-4b", vocabSize := 262208, hiddenDim := 2560, maxContext := 131072
  offsetOneRmsNorm := true
  embedQuant := .hq4Tile, lmHeadQuant := .hq4Tile
  layers := decoderLayers 34 2560
    (fun i => .windowedCausalAttn 8 4 256 (if i % 6 == 5 then 0 else 1024) true .hq4Tile)
    (fun _ => .denseGeGlu 2560 10240 .hq4Tile) true
}
end LeanInfer.Models
