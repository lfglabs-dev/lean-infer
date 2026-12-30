# Spec Card — `Mistral5Nano`: Declarative Mistral 5 Nano (`95B-A7B`) Plugin, OCP `MXFP4`/`MXFP8` (`UE8M0`) Super-Tiles, GB10 `sm_121a` `kind::mxf4` MMA & Reversible Refusal Projection

- **Repository**: `lfglabs-dev/lean-infer` (`Th0rgal/lean-infer`)
- **Covered Files**:
  - `LeanInfer/IR/BlockGraph.lean` (`QuantFormat.mxfp4Tile = 2176 B`, `QuantFormat.mxfp8Tile = 4224 B`, `SequenceMixOp.gatedDeltaProduct`, `SequenceMixOp.dsaSparseMqa`, `ChannelMixOp.noChannelMix`, `ChannelMixOp.denseClampedRelu2`, `ChannelMixOp.latentShortcutMoeRelu2`)
  - `LeanInfer/Pack/LinferFormat.lean` (`.linfer` v2 format tags `8 <-> .mxfp4Tile`, `9 <-> .mxfp8Tile`)
  - `LeanInfer/Pack/LayoutTranscode.lean` (`TilePrecision.mxfp4` `2176 B`, `TilePrecision.mxfp8` `4224 B`)
  - `LeanInfer/Pack/MxfpMath.lean` (`Float`-free OCP `UE8M0` scale validator `validUe8m0ScaleByte` & dyadic decode `decodeUe8m0Dyadic`, signed `FP8 E4M3` dyadic decode `decodeE4m3SignedDyadic`, `mxfp4Tile`/`mxfp8Tile` bit/byte layouts, GB10 `sm_121a` `kind::mxf4` warp-quad schedule `sm121aMxfp4WarpStorageRowDot`, 3-stream Wide Residual retention `wideResidualRetentionMillionths`, and reversible directional projection `projectOutDirectionScaled`)
  - `LeanInfer/Models/Mistral5Nano.lean` & `LeanInfer/Models/Registry.lean` (`mistral5NanoHybridPattern`, fail-closed `parseMistral5HybridPattern`, `mistral5SublayerToBlock`, `mistral5Nano_95b_a7b`, `mistral5NanoMtpHead`, `mistral5PixtralVitSpec`, `"mistral-5-nano-95b-a7b-mtp"` registry plugin)
  - `LeanInfer/Contracts/Mistral5Nano.lean` (plain-Lean `Prop` contracts: `MxfpUe8m0FailClosed`, `MxfpSuperTileLayoutSound`, `Sm121aMxfp4WarpDotEquiv`, `Mistral5HybridPatternSound`, `ReversibleOrthogonalProjectionSound`, `SteeringRowsIndependent`; `0 import Lean`)
  - `LeanInfer/Proofs/Mistral5NanoProofs.lean` (kernel-checked proofs + seven two-sided mutant refutations; `0 sorryAx`, `0 native_decide`)

## 1. Super-Tile Binary Layouts (`0%` 128-Byte Alignment Waste)

| Format (`tag`) | Total Size | Payload Section | Block-32 `UE8M0` Scale Section | Effective Bits/Weight |
| :--- | :--- | :--- | :--- | :--- |
| **`mxfp4Tile` (`8`)** | **`2176 B`** (`17 × 128 B`) | `[0, 2048)`: `64 × 32 B` packed `FP4 E2M1` nibbles (`0` requantization error from official `U8 [E, N, K/2]`) | `[2048, 2176)` (`128 B`): `64 × 2 B` `UE8M0` exponent bytes (`0xFF` NaN fail-closed) | **`4.25` bpw** |
| **`mxfp8Tile` (`9`)** | **`4224 B`** (`33 × 128 B`) | `[0, 4096)`: `64 × 64 B` `FP8 E4M3` elements (`0x7F`/`0xFF` NaN fail-closed) | `[4096, 4224)` (`128 B`): `64 × 2 B` `UE8M0` exponent bytes (`0xFF` NaN fail-closed) | **`8.25` bpw** |

## 2. Plain-Lean Domain Requirements & Kernel Proofs

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **Fail-closed OCP `UE8M0` block-32 scales** | `MxfpUe8m0FailClosed` (`mxfpUe8m0FailClosed_holds`) | `0xFF` (`255`) NaN and `> 255` inputs are rejected fail-closed; `decodeUe8m0Dyadic` maps `0 ↦ 1`, `127 ↦ 2^127` (`1.0`), is strictly positive on `0..254`, and satisfies `decode (e + 1) = 2 * decode e`. Refutes `nanAcceptingUe8m0Mutant`. |
| **`2176 B` & `4224 B` 128B alignment & non-aliasing** | `MxfpSuperTileLayoutSound` (`mxfpSuperTileLayoutSound_holds`) | `2176 % 128 = 0`, `4224 % 128 = 0`, and all payload bit/byte slots and block-32 `UE8M0` scale byte slots are pairwise disjoint and non-aliasing. Refutes `overlappingMxfp4ScaleMutant`. |
| **GB10 `sm_121a` `kind::mxf4` warp-MMA dot equivalence** | `Sm121aMxfp4WarpDotEquiv` (`sm121aMxfp4WarpDotEquiv_holds`) | `sm_121a` `m16n8k64 ... scale_vec::2X ... ue8m0` warp-quad accumulation over `sm121aMmaFp4` register storage equals row-major block-32 scaled `mxfp4SuperTileRowDot`. Refutes `wrongBlock16OnMxfp4Mutant`. |
| **72-sublayer `hybrid_layer_pattern` fail-closed schedule** | `Mistral5HybridPatternSound` (`mistral5HybridPatternSound_holds`) | Folds `"M-M-M*EMEMEM*...M-M-"` (`72` sublayers) into `40` valid blocks (`32` GDP + `8` DSA; `4` dense `ReLU²` + `8` `M*` mixer-only + `28` `LatentMoE`), maps sublayers `0..71 -> 0..39`, and rejects empty/leading-FFN/consecutive-FFN patterns. Refutes `permissiveHybridPatternMutant`. |
| **Reversible zero-requantization refusal projection** | `ReversibleOrthogonalProjectionSound` (`reversibleOrthogonalProjectionSound_holds`) | At `alpha = 0`, `projectOutDirectionScaled` reproduces the immutable base activation identically; at `alpha = 1` (`normSq = ⟨u, u⟩`), `⟨P(x), u⟩ = 0`; and for any `v` with `⟨v, u⟩ = 0`, `P(v) = normSq * v` for all `alpha`. Refutes `alwaysActiveAlphaMutant`. |
| **Chats of different strength in one step** | `SteeringRowsIndependent` (`steeringRowsIndependent_holds`) | In a shared step a row depends only on its own activation and its own chat's `alpha`; a row with `alpha = 0` is the base activation whatever the other chats use; a row with `alpha = 1` is orthogonal to the direction. Refutes `sharedAlphaMutant` (one value for the whole step) and `neverSteersMutant`. |

## 3. Epistemic Partition & Reachable Positive Trace

- **Reachable Positive Trace**: `lookupModel "mistral-5-nano-95b-a7b-mtp" = some ⟨..., mistral5Nano_95b_a7b⟩` (`registry_lookup_mistral5_nano`), `mistral5Nano_95b_a7b.isValid = true` (`40` layers, `3` wide-residual streams, `3072` hidden, `262144` Tekken vocab, `1048576` max context).
- **Proved (`LeanInferProofs`, `leanchecker` independent kernel replay, `0 sorryAx`, `0 native_decide`)**: All six contracts in `LeanInfer/Contracts/Mistral5Nano.lean`, seven mutant refutations in `LeanInfer/Proofs/Mistral5NanoProofs.lean`, `TilePrecision.{mxfp4,mxfp8}` 128B transcoding bijection in `ModelRegistryProofs.lean`, and `.linfer` v2 container validator soundness in `LinferManifestProofs.lean`.
- **Differentially & End-to-End Tested**: Lossless `U8 + UE8M0` `MXFP4` import (`0.0` requantization error) and `BF16 + qscale_weight` `MXFP8` import, plus PyTorch/vLLM reference parity on Wide Residual, 3-Householder GDP, DSA Sparse MQA + FP8 Indexer, Shortcut Latent MoE, Pixtral 30L ViT, Tekken `n4-v6`, and built-in MTP.
- **Steering of parallel chats** (`tests/cuda_mistral5.sh`): `alpha` is fixed by a chat's prompt, limited to `[0, 1]`, and sent per row. The host code runs over a stub driver with eight chats of different strengths, drafts, replayed graphs and steps between prompt chunks; every row must carry its own chat's value. With `gpu` as argument, the write kernel's mixed rows are compared bit for bit with single rows, and `alpha = 0` with no steering. This covers the write kernel, not whole generations.
- **What the direction table is**: 28 unit rows (post-attention in blocks 16-31, post-FFN in blocks 17-20, 22-25 and 27-30), the mean difference of 20 paired prompts minus the top 8 principal directions of 40 other prompts. The significance test used the pairs it was fitted on, so it selects nothing. In the first evaluation the base model refused 0 of 36 legitimate prompts with and without steering: a benefit of the steered alias is **not shown**.
- **Outside Scope / Trusted (TCB — [`TRUSTED.md`](../TRUSTED.md))**: IEEE floating-point rounding in host C / CUDA kernels (`tanh`, `softplus`, `expf`, `rsqrtf`), Clang NVPTX / CUDA 13.0 PTX JIT on GB10 `sm_121a`, and empirical task-level refusal/intelligence trade-offs (governed by Phase 3 & Phase 4 evaluation suites, never claimed from projection algebra alone).
