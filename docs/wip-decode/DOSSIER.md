# lean-infer decode speed: facts for an architecture consultation (2026-12-22)
Repo lfglabs-dev/lean-infer main 4b8ca9e; Spark prototype branch feat/cuda-resident (local), files engine.cu, kern.h, SPARK_LEDGER.md and RAZR_LEDGER.md in this directory.
Model: Qwen4-35B-A3B, 40 layers (30 Gated DeltaNet, 10 QSA attention), hidden 2048, 4 hyper-connection streams (low rank 256), 256 experts top 8 per layer, 20B Engram table at layer 1, one MTP layer (blk.40), vocab 248,320.
Weights: experts HQ3 (3-bit, 64-wide Hadamard), dense HQ4, hyper down/up and lm_head HQ8. Activations int8 per 64-group. Per W=1 token: lm_head 500 MiB, qkv 255, hyper down/up 330, dn.out 127.5, dn.z 127.5, QSA ~140, shared+gate ~90, experts 390 MiB; ~2.0 GiB (calc).
PPL, frozen 8x512 protocol: BF16 7.5204, HQ3 CPU 7.7317, GPU prototype 7.7140, HQ2 9.0867, llama.cpp IQ2_XXS 7.3428. Constraints: greedy output must be the exact argmax of the full model; quantization no worse than HQ3; no skipped layers/experts.

## DGX Spark (GB10), target >= 120 tok/s effective, single stream
GPU read bandwidth measured 215-237 GB/s. llama.cpp CUDA IQ2_XXS tg64 60.3 tok/s (median of 5).
Prototype now (ledger V3): W=1 83.1 tok/s, 12.03 ms per step; adaptive MTP 118.6 and 119.6 tok/s sustained over six prompts at tg128, 2.03 tokens per step, 2.13 drafts per step at ~0.8 ms.
Per-kernel times, bytes and excess: see the ledger (clean profile note, S19-S25). Bandwidth reached by the heavy kernels: 214-225 GB/s.
Refuted: draft trees (+3% at most in an offline model), n-gram drafts (+1%), 4-6 bit re-quantization of the HQ8 matrices (fails the PPL gate), grouped expert loads (the L2 already absorbs repeats), L2 prefetch, kernel fusion of SwiGLU into the experts.

## Motorola Razr 60 Ultra (SM8750, Adreno 830, Hexagon v79, 15.5 GB RAM, ~5.5 GB available), target >= 20 tok/s
lean-infer main: decode 2.8 tok/s. New whole-layer Vulkan prototype (see RAZR_LEDGER.md): 5.0 tok/s in one 8-token run, 48 ms GPU per token with every expert cached, the rest is flash.
Expert pack is 12.5 GiB, so it cannot all be resident. HQ3 total pack 15.4 GB, Engram 10.9 GB on flash.
Hard rules: no killing of user apps (lmkd), no thermal or governor changes, no flashing.
