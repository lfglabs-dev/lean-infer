# `lean-infer`

`lean-infer` is a Lean 4 (`v4.37.1`) inference compiler and runtime for chat, vision, speech recognition, OCR, embeddings and reranking. It builds on [`Th0rgal/lean-sys`](https://github.com/Th0rgal/lean-sys) and [`Th0rgal/lean-native`](https://github.com/Th0rgal/lean-native). Lean proofs cover specific layout, scheduling and arithmetic contracts, not end-to-end model accuracy or hardware performance.

## Which models can I run?

The following `linfer-serve` paths have been run by the maintainers on a single NVIDIA DGX Spark (GB10, `sm_121a`). Each needs a **model-specific packed artifact**. A matching architecture name alone does not make an arbitrary Hugging Face checkpoint or GGUF file loadable.

| Model | Architecture and features | Server inputs | HTTP POST routes |
| --- | --- | --- | --- |
| [Qwen4-35B-A3B](LeanInfer/Models/Qwen4.lean), including Heretic-v3 | Gated DeltaNet + sparse attention, routed MoE, 20B Engram, MTP or [DFlash 2](scripts/pack_dflash2.py), optional [vision encoder](scripts/pack_qwen4_vit.py) | `--model` (`.linfer`), `--engram`, `--tokenizer` | `/v1/chat/completions` |
| [Mistral 5 Nano / NemoChonk 95B-A7B Preview](SPEC_CARDS/MISTRAL5_NANO.md) | Gated Delta Product, sparse multi-query attention, latent MoE, Pixtral vision, MTP, optional reversible activation steering | `LINFER_RESIDENT=cuda`, `--model` ([`.lmn5`](scripts/pack_mistral5_nano.py)), `--tokenizer` (Tekken); no Engram shard | `/v1/chat/completions` |
| [Cohere Transcribe 2.0](LeanInfer/Models/CohereAsr.lean) | Speech recognition with CTC word timestamps | `--asr-model` ([`.lcas`](scripts/pack_cohere_asr.py)) | `/v1/audio/transcriptions` |
| [LightOnOCR-3-4B](LeanInfer/Models/LightOnOcr3.lean) | Qwen3.5-VL document recognition with optional hot-swappable LoRA | `--ocr-model` ([`.locr`](scripts/pack_lighton_ocr3.py)), `--vit-model`, optional `--lora-adapter` | `/v1/ocr`, `/v1/lora/reload` |
| [Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B-seq-cls](LeanInfer/Models/Qwen3EmbedRerank.lean) | Shared embedding and sequence-classification service | `--tei-model` ([`.ltei`](scripts/pack_qwen3_tei.py)) | `/v1/embeddings`, `/embed`, `/rerank` |

See the [CLI options](LeanInfer/Host/ServeCli.lean) and [HTTP handlers](LeanInfer/Host/Serve.lean) for request formats. `thinking_token_budget` in a chat request [limits the reasoning](SPEC_CARDS/THINKING_LIMIT.md). `GET /health` checks server availability; test the relevant task route to validate inference.

**Architecture declarations vs. serving.** The [registry](LeanInfer/Models/Registry.lean) also describes Qwen3-8B, Llama 3 8B, Llama 4 Scout, DeepSeek-V3 and Gemma 3 4B for graph validation and planning. These entries do not imply end-to-end serving support. See [packing policies](docs/MODEL_REGISTRY.md).

**Other targets.** The CPU reference kernels, [Qwen4 Vulkan backend](SPEC_CARDS/VULKAN_RESIDENT.md) and [Hexagon expert offload](SPEC_CARDS/CDSP_EXPERTS.md) have different coverage. The CUDA table is not a mobile compatibility list. Metal is a target profile, not a complete inference backend.

## Single DGX Spark measurements

Lowest and highest result of two (Qwen4) and three (Mistral) runs on one GB10 with speculative decoding, each with four prompts of 256 generated tokens. Decode counts generated tokens; prefill counts input tokens. Eight-request throughput is **aggregate**, not per request. Models were measured separately. The run records are not part of this repository, so these numbers cannot be checked from it; a reproducible campaign with published receipts is planned.

| Configuration | Single-request decode (tok/s) | 8 concurrent (tok/s) | 2,048-token prefill (tok/s) | Resident memory delta (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 Heretic-v3, NVFP4 + DFlash 2 | 116-119 | 214-221 | 1,024-1,031 | 42 |
| Mistral 5 Nano, [MXFP4 hybrid](scripts/pack_mistral5_nano_mxfp4_hybrid.py) + one MTP draft | 56-61 | 141-145 | 1,637-1,648 | 61 |

An optimized vLLM fork was faster on the same chip: 67 alone, 182 for eight, about 3,500 reading long prompts ([earlier results and their limits](docs/MISTRAL5_EARLIER_RESULTS.md)). These are example measurements, not guaranteed rates. Prompt mix and speculative acceptance affect throughput. On a cut-down pack, activation steering cost [below 1% of a step](SPEC_CARDS/MISTRAL5_NANO.md). See [benchmark guidance](BENCHMARKS.md).

A later version, measured with [other prompts and longer answers](docs/MISTRAL5_FIRST_TRIAL.md), wrote 58 tok/s alone and 165-171 for eight, and read 2,048 tokens at about 2,440 tok/s. In the [held-out evaluation](docs/HELD_OUT_EVALUATION.md), with refusals judged by language models, activation steering answered 9 points more harmless requests but declined 7 points fewer harmful ones. It failed the safety gate fixed beforehand. **The original remains the recommended variant.**

## Compiler and runtime architecture

`lean-infer` separates **declarative model plugins** (`LeanInfer/Models/*`, e.g., `Qwen4-35B-A3B + 20B Engram + blk.40 MTP`) from **opt-in hardware backend targets** (`LeanInferHexagon`, `LeanInferCpu`, `LeanInferMetal`, `LeanInferCuda`), statically proving on-chip SRAM/VTCM ping-pong DMA disjointness, 32-bit CDSP `< 2 GiB` (`1920 MiB`, signed-`i32`-safe) FastRPC VA bank bounds, zero-straddle 4 KB UFS `O_DIRECT` flash-page lookups, and zero-allocation freestanding CDSP `LLVMAst` codegen (`0 sorryAx`, `0 native_decide`, zero Rust, line + FNV-1a-64 content-locked minimal C TCB in [`TRUSTED.md`](TRUSTED.md)).

Full-model quality and folded-device performance require separate receipts. See [the roadmap](ROADMAP.md) and [the transport Spec Card](SPEC_CARDS/CDSP_TRANSPORT.md).

## Extending the toolkit

1. **Hardware profile.** Add a `TargetProfile` in [Targets](LeanInfer/Targets/TargetProfile.lean). Specify the pointer width, SRAM size, guard bands, bank and pinned-memory limits, page alignment and LLVM layout. Check the planner against the new limits. Keep device detection out of the model.
2. **Model.** Declare dimensions and graph operations under [Models](LeanInfer/Models/). Follow Qwen4 for the tensor and layer layout. Supply a packing plan, tokenizer and runtime implementation for new operations, then compare against a CPU reference. A declaration alone does not provide inference kernels.
3. **Backend.** Implement lowering in a separate opt-in Lake target. Reuse the IR and planners, and keep hardware calls in small leaf shims. Hexagon uses [the closed ABI](c/linfer_abi.h). Add proof obligations, a human-readable Spec Card and an audit root for new execution paths. Register each trusted source in [TRUSTED.md](TRUSTED.md) with its line count and FNV-1a-64 digest. Run `linfer lint`.
4. **Host.** Linux and Android use `O_DIRECT`. macOS and iOS request `F_NOCACHE` on each descriptor. A failed request closes the descriptor. Verify cache behavior on the target filesystem. Metal remains a target profile. The optional Linux CUDA build dispatches [quantized bank projections](SPEC_CARDS/CUDA_PROJECTION.md) and can batch [resident routed expert projections](SPEC_CARDS/CUDA_MOE.md). For Qwen4-35B-A3B it can also run [the whole model on the GPU](SPEC_CARDS/CUDA_RESIDENT.md). The measurements above apply to GB10 only.

### CDSP deployment

Build `linfer-hexagon-emit` and run `bash scripts/build-cdsp.sh` with a v79-capable LLVM installation. Set `CLANG` and `LLD` for explicit compiler paths. Install only `liblinfer_cdsp_skel.so` and `linfer-cdsp-bionic` from `.lake/build/cdsp`. The two link stubs are build inputs.

On Android, a Bionic host opens `libcdsprpc.so` directly. Under glibc NixOS set `LINFER_CDSP_BIONIC` to the absolute helper path and expose Android's linker, vendor libraries and FastRPC devices. Set `ADSP_LIBRARY_PATH` to include the skeleton directory. Run `linfer-serve --cdsp` with the model, tokenizer and Engram paths. Check the probe in `/health` before recording any CDSP benchmark. By default, the server may continue on CPU after a failed probe.

For off-device qualification, `LINFER_CDSP_EXPERTS=1` requires a live CDSP handle and sends both routed expert projections through Method 2. Host routing, SwiGLU and combine remain on CPU. This option supports paged and cached experts and logs command counts at session close. See [the expert transport card](SPEC_CARDS/CDSP_EXPERTS.md) for staging costs, mock evidence and limitations. Physical qualification is pending.

## Qwen4 Engram shard

Supply `--engram PATH.hqpage` alongside `--model` for Qwen4-35B-A3B serving, perplexity and tuning. The loader requires the layer-1 PLE anchor and at least 10,922,913,792 bytes for all 16 hash heads. Missing or truncated shards fail before weight preload. The loader verifies CRCs on demand, so keep the full model and shard hashes with quality receipts. See the [Engram Spec Card](SPEC_CARDS/ENGRAM_GUARD.md) for diagnostic fixtures.

## Limiting bank preloads

Use `linfer-serve --model MODEL --engram ENGRAM --preload-limit-mib 2048` to cap the total resident bank payload at 2048 MiB. Each bank rounds up independently to a whole MiB. The loader checks current headroom before each candidate and pages banks that would leave less than 2560 MiB plus 8 MiB staging. A later smaller bank can still fit. With a cap, missing headroom data forces paging. Set the cap to zero to page every bank, including bank zero. This removes resident CDSP weight buffers even if the probe succeeds.

Omit the flag for the original automatic policy. Combining it with `--paged-moe` retains forced paging and applies the cap to any remaining candidates. Monitor actual device memory separately because activations, FastRPC scratch and other processes are outside the [bank budget](SPEC_CARDS/BANK_PRELOAD.md).

For packs with dense weights in several banks, try `--page-expert-banks --preload-limit-mib 3072 --expert-cache-mib 1024`. This forces paging for nonempty banks containing only routed expert projections, including MTP. Dense and mixed banks keep the usual admission checks in manifest order. The cache uses only the remaining budget and sampled headroom. The new mode requires an explicit cap and excludes `--paged-moe`, which also pages any bank above ID zero and any bank tagged for paged I/O.

## Modular Lake Targets

| Target | Default | Purpose |
| :--- | :---: | :--- |
| `LeanInfer` & `linfer` | **Yes** (`@[default_target]`) | Clean inference IR (`BlockGraph`), [declarative model registry](LeanInfer/Models/Registry.lean), static SRAM/VA-bank/`O_DIRECT` planner, plain Lean 4 contracts (`Spec.lean`), and `TRUSTED.md` linter (`0 import Lean`). |
| `LeanInferHexagon` | Opt-in | Qualcomm Hexagon CDSP (`v79` / `v81`) freestanding `hexagon-unknown-none-elf` `LLVMAst` emitter and admission gate. |
| `LeanInferCpu` | Opt-in | Executable ARM64 / host CPU reference kernels (RMSNorm, Walsh-Hadamard `FWHT`, quantized tile GEMM, DeltaNet, QSA) for differential validation. |
| `LeanInferMetal` | Opt-in | Apple Silicon Metal 3.0 backend plugin profile. |
| `LeanInferCuda` | Opt-in | NVIDIA target profile. Build the host with `-R -KlinferCuda=1` and the generated PTX include for hybrid inference. |
| `LeanInferProofs` | Opt-in | Pure-kernel soundness theorems (`0 sorryAx`), two-sided regression mutants, and `#verify_lean_infer_axioms_all`; `LeanInferAudit` audits every executable closure. |
| `LeanInferAudit` | Opt-in | Whole-tree axiom audit: one root per executable closure plus the backend libraries (`lake build LeanInferAudit`). |
| `LeanInferPacker` | Opt-in | Offline `BF16 + Hessian → .linfer` packer: safetensors / importance-matrix readers, Hessian-aware group-64 quantization, per-layer mixed-precision policy, memory-bounded container emitter (`lake build LeanInferPacker`). |
| `LeanInferHost` | Opt-in | Host runtime: `O_DIRECT` Engram row reader and async prefetcher, linked to the `TRUSTED.md`-locked `c/linfer_host_shim.c` (`lake build LeanInferHost`). |

## License

MIT — see [`LICENSE`](LICENSE).
