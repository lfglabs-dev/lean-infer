import LeanInfer.IR.BlockGraph
import LeanInfer.Models.Llama

namespace LeanInfer.Models
open LeanInfer.IR

/-- 48-layer Macaron FastConformer audio encoder of Cohere Transcribe 2.0 (`H = 1280`,
    `8` heads x `160`, `k = 9` GLU depthwise conv in BF16, two half-step SwiGLU FFNs `I = 3840`). -/
def cohereTranscribe2_0Encoder : ModelArchSpec := {
  name := "cohere-transcribe-2.0-encoder"
  vocabSize := 14965
  hiddenDim := 1280
  maxContext := 5000
  embedQuant := .bf16
  lmHeadQuant := .bf16
  layers := decoderLayers 48 1280
    (fun _ => .conformerBiAttnConv 8 160 9 .nvfp4Tile .bf16)
    (fun _ => .denseSwiGlu 1280 3840 .nvfp4Tile)
}

/-- 8-layer GQA (`8/4`) + cross-attention (`8/8`) autoregressive text decoder of Cohere Transcribe 2.0
    (`H = 1024`, `I = 3072`, `16384` SentencePiece BPE vocabulary, tied BF16 embeddings). -/
def cohereTranscribe2_0 : ModelArchSpec := {
  name := "cohere-transcribe-2.0"
  vocabSize := 16384
  hiddenDim := 1024
  maxContext := 4096
  embedQuant := .bf16
  lmHeadQuant := .bf16
  layers := decoderLayers 8 1024
    (fun _ => .causalCrossAttn 8 4 8 128 .nvfp4Tile)
    (fun _ => .denseSwiGlu 1024 3072 .nvfp4Tile)
}

end LeanInfer.Models
