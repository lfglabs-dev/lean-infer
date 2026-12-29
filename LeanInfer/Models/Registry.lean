import LeanInfer.Models.Qwen4
import LeanInfer.Models.Mistral5Nano
import LeanInfer.Models.Llama
import LeanInfer.Models.DeepSeekV3
import LeanInfer.Models.Gemma
import LeanInfer.Models.CohereAsr
import LeanInfer.Models.LightOnOcr3
import LeanInfer.Models.Qwen3EmbedRerank

namespace LeanInfer.Models
open LeanInfer.IR

/-- Qwen3-8B dense text decoder. -/
def qwen3_8b : ModelArchSpec := {
  name := "qwen3-8b", vocabSize := 151936, hiddenDim := 4096, maxContext := 40960
  embedQuant := .hq4Tile, lmHeadQuant := .hq4Tile
  layers := decoderLayers 36 4096 (fun _ => .denseCausalAttn 32 8 128 .hq4Tile)
    (fun _ => .denseSwiGlu 4096 12288 .hq4Tile)
}

/-- Plugins describe architecture, not backend support or checkpoint compatibility. -/
structure ModelPlugin where
  id : String
  family : String
  upstream : String
  arch : ModelArchSpec
  deriving Repr, DecidableEq, Inhabited

/-- Operator shape checks independent of a backend's implementation support. -/
def validSequenceMix : SequenceMixOp → Bool
  | .denseCausalAttn nq nk hd _ | .windowedCausalAttn nq nk hd _ _ _ =>
    decide (0 < nq ∧ 0 < nk ∧ nq % nk = 0 ∧ 0 < hd)
  | .multiLatentAttn nh qr kr nd rd vd _ =>
    decide (0 < nh ∧ 0 < qr ∧ 0 < kr ∧ 0 < nd ∧ 0 < rd ∧ 0 < vd)
  | .gatedDeltaNet nv nk hd ck _ => decide (0 < nv ∧ 0 < nk ∧ 0 < hd ∧ 0 < ck)
  | .qwenSparseAttn nq nk hd rd _ ih id bt ab _ =>
    decide (0 < nq ∧ 0 < nk ∧ nq % nk = 0 ∧ 0 < hd ∧ rd ≤ hd ∧
      0 < ih ∧ 0 < id ∧ 0 < bt ∧ 0 < ab)
  | .conformerBiAttnConv nh hd ck _ _ =>
    decide (0 < nh ∧ 0 < hd ∧ 0 < ck ∧ ck % 2 = 1)
  | .causalCrossAttn nq nk nck hd _ =>
    decide (0 < nq ∧ 0 < nk ∧ 0 < nck ∧ nq % nk = 0 ∧ nq % nck = 0 ∧ 0 < hd)
  | .gatedDeltaProduct nv nk qkd vd ck nhh _ =>
    decide (0 < nv ∧ 0 < nk ∧ 0 < qkd ∧ 0 < vd ∧ 0 < ck ∧ 0 < nhh)
  | .dsaSparseMqa nq nk hd tk ih id _ _ _ =>
    decide (0 < nq ∧ 0 < nk ∧ nq % nk = 0 ∧ 0 < hd ∧ 0 < tk ∧ 0 < ih ∧ 0 < id)

def validChannelMix (hidden : Nat) : ChannelMixOp → Bool
  | .denseSwiGlu h i _ | .denseGeGlu h i _ => decide (h = hidden ∧ 0 < i)
  | .fusedMoeSwiGlu h ei _ ne k _ _ _ _ _ =>
    decide (h = hidden ∧ 0 < ei ∧ 0 < k ∧ k ≤ ne)
  | .noChannelMix => true
  | .denseClampedRelu2 h i cs _ => decide (h = hidden ∧ 0 < i ∧ 0 < cs)
  | .latentShortcutMoeRelu2 h lat ei si ne k cs _ _ _ _ =>
    decide (h = hidden ∧ 0 < lat ∧ lat ≤ h ∧ 0 < ei ∧ 0 < si ∧ 0 < k ∧ k ≤ ne ∧ 0 < cs)

def ModelPlugin.isValid (p : ModelPlugin) : Bool :=
  !p.id.isEmpty && !p.family.isEmpty && !p.upstream.isEmpty &&
  p.id == p.arch.name && p.arch.isValid && decide (0 < p.arch.maxContext) &&
  (p.arch.layers.map LayerBlock.layerIdx == List.range p.arch.numLayers) &&
  p.arch.layers.all (fun l => validSequenceMix l.seqMix && validChannelMix l.hiddenDim l.chanMix &&
    l.offsetOneRmsNorm == p.arch.offsetOneRmsNorm)

/-- One canonical id per architecture. Unknown ids fail without a fallback. -/
def modelRegistry : List ModelPlugin := [
  ⟨"qwen3-8b", "Qwen3", "Qwen/Qwen3-8B", qwen3_8b⟩,
  ⟨"qwen4-35b-a3b-engram20b-mtp", "Qwen4", "Qwen/Qwen4-35B-A3B", qwen4_35b_a3b⟩,
  ⟨"mistral-5-nano-95b-a7b-mtp", "Mistral5", "mistralai/NemoChonk-Nano-95B-A7B-Preview", mistral5Nano_95b_a7b⟩,
  ⟨"cohere-transcribe-2.0", "CohereAsrV2", "CohereLabs/cohere-transcribe-2.0", cohereTranscribe2_0⟩,
  ⟨"cohere-transcribe-2.0-encoder", "CohereAsrV2Encoder", "CohereLabs/cohere-transcribe-2.0", cohereTranscribe2_0Encoder⟩,
  ⟨"lighton-ocr-3-4b", "Qwen3_5VL", "lightonai/LightOnOCR-3-4B", lightOnOcr3_4b⟩,
  ⟨"qwen3-embedding-0.6b", "Qwen3Embed", "Qwen/Qwen3-Embedding-0.6B", qwen3Embedding0_6b⟩,
  ⟨"qwen3-reranker-0.6b-seq-cls", "Qwen3Rerank", "tomaarsen/Qwen3-Reranker-0.6B-seq-cls", qwen3Reranker0_6b⟩,
  ⟨"llama-3-8b", "Llama3", "meta-llama/Meta-Llama-3-8B", llama3_8b⟩,
  ⟨"llama-4-scout", "Llama4", "meta-llama/Llama-4-Scout-17B-16E", llama4Scout⟩,
  ⟨"deepseek-v3", "DeepSeekV3", "deepseek-ai/DeepSeek-V3", deepSeekV3⟩,
  ⟨"gemma-3-4b", "Gemma3", "google/gemma-3-4b-pt", gemma3_4b⟩]

def lookupModel (id : String) : Option ModelPlugin :=
  modelRegistry.find? (fun p => p.id == id)

/-- Validate metadata, architectures, and uniqueness of canonical ids. -/
def validateRegistry (plugins : List ModelPlugin) : Bool :=
  plugins.all ModelPlugin.isValid && decide ((plugins.map ModelPlugin.id).Nodup)

end LeanInfer.Models
