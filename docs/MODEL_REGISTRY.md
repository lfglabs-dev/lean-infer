# Declarative model plugins and packing policies

Import `LeanInfer.Models.Registry` (also exported by `LeanInfer`) and call
`lookupModel id : Option ModelPlugin`. A plugin's `arch` is the existing
`ModelArchSpec` / `LayerBlock` / `SequenceMixOp` / `ChannelMixOp` IR. Unknown ids
return `none`. `validateRegistry` checks canonical id uniqueness, metadata,
architecture validity, consecutive layer indices, normalization mode, and operator
shape constraints. Adding a plugin requires no changes to registry consumers.

| Canonical id | Layers | Width | Decoder operators |
| --- | ---: | ---: | --- |
| `qwen3-8b` | 36 | 4096 | GQA, dense SwiGLU |
| `qwen4-35b-a3b-engram20b-mtp` | 40 + MTP | 2048 × 4 streams | Existing DeltaNet/QSA, MoE, Engram |
| `llama-3-8b` | 32 | 4096 | GQA, dense SwiGLU |
| `llama-4-scout` | 48 | 5120 | GQA with interleaved RoPE/NoPE, 16-expert top-1 MoE + shared |
| `deepseek-v3` | 61 | 7168 | MLA; 3 dense layers, then 256-expert top-8 MoE + shared |
| `gemma-3-4b` | 34 | 2560 | 5 local / 1 global attention pattern, GeGLU |

Width validation retains all legacy power-of-two widths and additionally accepts
positive multiples of 64. `model_valid_legacy_compatible` proves preservation of
the previous validity contract, including small diagnostic widths.

Architecture geometry was checked against these Hugging Face `config.json`
revisions (the mirrors provide public configs for gated upstream models):

| Config source | Revision |
| --- | --- |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` |
| `NousResearch/Meta-Llama-3-8B` | `315b20096dc791d381d514deb5f8bd9c8d6d3061` |
| `unsloth/Llama-4-Scout-17B-16E-Instruct` | `afd8e498c87bda51c7ea8ec68ea2f7c066e6340b` |
| `unsloth/gemma-3-4b-pt` | `52aba93981c6ad7712b030eb6dd496ece1d279d6` |

Qwen4 retains the existing specification and provenance. Quantization choices
are compiler policy, not properties of the original checkpoints. These specs
cover decoder geometry. Tokenizers, vision encoders, complete normalization and
RoPE numerics, Q/K normalization, router scoring/grouping, training auxiliary
heads, and backend execution support are outside this IR's current scope.

## Layout plans

`planLayoutTranscode source target precision tiles` returns a pure plan for
canonical 64×64 tiles. The HMX layout is four row-major 32×32 subtiles in quadrant
order. The other interchange layouts transpose into lane widths 8 (NEON),
4 (I8MM), 64 (AMX), 16 (PTX), and 64 (ANE). These are explicit compiler storage
conventions; they do not claim compatibility with opaque vendor tensor ABIs.

`destination` maps a source physical element to its target offset;
`destinationBit` gives its bit address. `transcodeElements` is the executable
functional reference on arbitrary element types. INT4 uses packed nibbles,
INT8 bytes, FP16 two-byte elements. A transcode keeps precision fixed; ANE admits
FP16 and INT4. Payload plus canonical group-64 FP16 scales occupies 2176, 4224,
or 8192 bytes per tile, all 128-byte aligned. Scales retain logical group order
and consumers locate the group through the layout decoder. Native byte-buffer
materialization and vendor kernel adapters remain separate from this plan API.

## Hessian allocation

Import `LeanInfer.Packer` or `LeanInfer.Packer.HessianMixedPrecision`.
`allocateMixedPrecision layers budget` uses nonnegative fixed-point
`hessianTrace * sensitivity` scores, sorted in descending order. It reserves
all layer minima, then funds score-driven promotions from remaining capacity.
Layer ids survive sorting. Ties are allowed. The policy is deterministic and
may leave budget unused; it does not claim optimal quantization error.

Budgets are rational average bits, weighted by layer parameter counts:

```
allocationCost * denominator ≤ numerator * totalParameters
```

Metadata/scales do not enter this parameter-bit budget. Each layer has explicit
integer bounds from 2 through 8 bits; its minimum must have an existing codec.
Promotions round down to a supported width: 2, 3, 4, or 8. `mixedPrecision_supported`
proves every returned width has a codec. Invalid
bounds, unsupported minima, zero elements, duplicate layer ids,
zero budget denominators, and infeasible minima return `none`.

A reachable trace is `calibrationExample` with 64 high-score parameters and 128
zero-score parameters: a 3-bit average budget returns widths `[4, 2]`, whose
weighted cost is `512 ≤ 576 = 3 × 192`. The remaining budget cannot fund the next
supported width (8). A 1-bit budget is rejected.

### Applying the policy to a checkpoint

```sh
linfer-pack mix plan.json model.safetensors imatrix.dat 2 4 2.75 mixed.json
linfer-pack pack mixed.json model.safetensors imatrix.dat out.linfer
linfer-pack verify mixed.json model.safetensors out.linfer 0.9
```

`mix` changes only `fmt` and `hadBlock`. A layer's `exp_gu` and `exp_dn` form one
unit because the runtime decodes them with one format and rotation. Each other
tiled tensor is its own unit. Widths 2, 3 and 4 use the 64-wide rotation and
width 8 uses none, including for tensors that had another rotation before.

The score is the mean squared activation per calibration token times the mean
squared weight. An expert reached by few tokens counts for little, and one that
was never reached counts for zero. This needs token counts, so `mix` takes the
legacy matrix written by [CALIBRATION.md](CALIBRATION.md) and rejects GGUF ones.

A tiled tensor without calibration data, such as the MTP layer, is reported,
keeps its format and does not count toward the budget. A source that is missing
from the checkpoint, has another shape, or has data for only some experts is an
error.

`MixedPlanProofs` proves properties of `retarget?`: it preserves the source,
name, layer, shape and expert index, equal widths give equal format and rotation,
and only HQ8 is unrotated. Scoring, grouping, the budget of the rewritten plan
and JSON output are not proved; `linfer-pack selftest` checks them on small
synthetic files. The score
does not predict perplexity, and a unit too large for the remaining budget is left
at its width, so the average can end below the budget. Measure any new mix with [QUALITY.md](QUALITY.md)
before use. `mix` reads one safetensors file and accepts merged `[E, rows, cols]`
experts. `pack` accepts 2-D sources only, so it cannot pack merged experts.

## Human Spec Card

- Repository: `lfglabs-dev/lean-infer`; sync commit:
  `efbe2ab9b1c786a3a2f7f5a42ca8e6d37cbe2103`.
- Covered files: `IR/BlockGraph.lean`, `Models/{Llama,DeepSeekV3,Gemma,Registry}.lean`,
  `Models/Qwen4.lean`, `Pack/LayoutTranscode.lean`,
  `Packer/{HessianMixedPrecision,MixedPlan}.lean`,
  `Proofs/{ModelRegistryProofs,MixedPlanProofs}.lean`, and the
  Core, proofs, packer, and packer-audit import roots.
- **Kernel-checked:** `modelRegistry_valid`, `registered_models_valid`,
  `lookupModel_sound`, and `model_valid_legacy_compatible` establish registry
  validation, lookup soundness, and legacy validity preservation.
- **Kernel-checked:** `layout_decode_encode`, `layout_encode_decode`,
  `transcode_destination_roundTrip`, and `transcode_inverse` establish a
  bijection and tensor round trips for every layout pair and tile count.
  `transcode_tensor_inverse`, `transcode_scales_preserved`, `transcode_bit_bounds`,
  `transcode_no_alias`, `transcode_bytes_elements`, and `transcode_128B_aligned`
  cover bounded codes, scales, nonaliasing, and storage invariants.
- **Kernel-checked:** `allocateExtras_bounds`, `allocateExtras_cost`, and
  `mixedPrecision_sound` establish bounds and the weighted rational budget.
  `mixedPrecision_preserves_layers` prevents dropping/duplicating inputs;
  `mixedPrecision_priority` establishes Hessian priority order, and
  `mixedPrecision_supported` establishes codec availability.
- **Kernel-checked:** `retarget_preserves`, `retarget_uniform`, `retarget_rotation`,
  `retarget_total` and `retarget_rejects_unsupported` cover the change of one plan
  entry. Scoring, grouping and the rewritten plan as a whole are tested only.
- **Mutant-refuted / regression witnesses:** duplicate registry ids, zero hidden
  width, unsupported ANE INT8, duplicate calibration ids, infeasible minima,
  zero denominator, and an unbounded-promotion mutant that exceeds the budget.
  `hmx_quadrants` pins two nonidentity HMX basis mappings.
- **Source-derived:** checkpoint geometry at the config revisions above.
  Config correspondence is not a kernel theorem.
- **Unchecked / outside scope:** checkpoint loading, complete model numerical
  semantics, native device ABIs, bitstream materialization, mixed-plan scoring and grouping,
  Float calibration accuracy, quantization quality, and optimality. No hardware
  execution or end-to-end equivalence is claimed.

All new proofs use the Lean kernel; the existing aggregate axiom audit checks
their transitive closure. Core imports neither `Lean` nor proof modules.
