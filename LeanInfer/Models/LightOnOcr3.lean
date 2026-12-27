import LeanInfer.IR.BlockGraph
import LeanInfer.Models.Llama

namespace LeanInfer.Models
open LeanInfer.IR

/-- Sequence-mixing schedule for LightOnOCR-3-4B (`Qwen3_5ForConditionalGeneration`):
    32 single-stream layers (`H = 2560`) alternating 3 Gated DeltaNet blocks (`32` V heads,
    `16` QK heads, `head_dim = 128`, `conv_kernel = 4`) with 1 gated full GQA block (`16` Q heads,
    `4` KV heads, `head_dim = 256`, 3D M-RoPE `[11, 11, 10]` on `64` dims). -/
def lightOnOcr3SeqMix (layerIdx : Nat) : SequenceMixOp :=
  if layerIdx % 4 == 3 then
    .denseCausalAttn 16 4 256 .nvfp4Tile
  else
    .gatedDeltaNet 32 16 128 4 .nvfp4Tile

/-- LightOnOCR-3-4B (`Qwen3_5` 32L backbone + 24L Qwen3.5 ViT + hot-swappable LoRA support). -/
def lightOnOcr3_4b : ModelArchSpec := {
  name := "lighton-ocr-3-4b"
  vocabSize := 248320
  hiddenDim := 2560
  offsetOneRmsNorm := true
  maxContext := 65536
  embedQuant := .hq8Tile
  lmHeadQuant := .hq8Tile
  layers := decoderLayers 32 2560 lightOnOcr3SeqMix
    (fun _ => .denseSwiGlu 2560 9216 .nvfp4Tile) true 1
}

end LeanInfer.Models
