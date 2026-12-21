import LeanInfer.Models.Llama

namespace LeanInfer.Models
open LeanInfer.IR

/-- DeepSeek-V3 text backbone: MLA and three initial dense layers followed by
    256 routed experts/top-8 plus a shared expert. Auxiliary training heads are omitted. -/
def deepSeekV3 : ModelArchSpec := {
  name := "deepseek-v3", vocabSize := 129280, hiddenDim := 7168, maxContext := 163840
  embedQuant := .hq4Tile, lmHeadQuant := .hq4Tile
  layers := decoderLayers 61 7168
    (fun _ => .multiLatentAttn 128 1536 512 128 64 128 .hq4Tile)
    (fun i => if i < 3 then .denseSwiGlu 7168 18432 .hq4Tile
      else .fusedMoeSwiGlu 7168 2048 2048 256 8 false .none .none .hq4Tile .hq4Tile)
}
end LeanInfer.Models
