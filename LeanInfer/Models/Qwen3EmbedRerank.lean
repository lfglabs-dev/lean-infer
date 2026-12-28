import LeanInfer.IR.BlockGraph
import LeanInfer.Models.Llama

namespace LeanInfer.Models
open LeanInfer.IR

/-- Qwen3-Embedding-0.6B (`28` layers, `H = 1024`, `I = 3072`, GQA `16/8` with `head_dim = 128`
    and per-head QK RMSNorm, producing L2-normalized last-token `1024d` embeddings). -/
def qwen3Embedding0_6b : ModelArchSpec := {
  name := "qwen3-embedding-0.6b"
  vocabSize := 151669
  hiddenDim := 1024
  maxContext := 32768
  embedQuant := .hq8Tile
  lmHeadQuant := .bf16
  layers := decoderLayers 28 1024
    (fun _ => .denseCausalAttn 16 8 128 .nvfp4Tile)
    (fun _ => .denseSwiGlu 1024 3072 .nvfp4Tile)
}

/-- Qwen3-Reranker-0.6B-seq-cls (`28` layers, `H = 1024`, `I = 3072`, GQA `16/8` with `head_dim = 128`,
    single-logit sequence classification head `score: 1024 -> 1` with sigmoid activation). -/
def qwen3Reranker0_6b : ModelArchSpec := {
  name := "qwen3-reranker-0.6b-seq-cls"
  vocabSize := 151669
  hiddenDim := 1024
  maxContext := 40960
  embedQuant := .hq8Tile
  lmHeadQuant := .bf16
  layers := decoderLayers 28 1024
    (fun _ => .denseCausalAttn 16 8 128 .nvfp4Tile)
    (fun _ => .denseSwiGlu 1024 3072 .nvfp4Tile)
}

end LeanInfer.Models
