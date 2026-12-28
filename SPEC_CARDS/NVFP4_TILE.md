# Spec Card — `nvfp4Tile`: Calibrated `FP4 E2M1 + UE4M3` Super-Tile Codec, Lossless NVFP4 Importers & GB10 `sm_121a` MMA Layout

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Track 1 — Calibrated `nvfp4Tile` Codec & Lossless NVFP4 Importer (`dgx-spark` NVIDIA GB10 Blackwell `sm_121a`)
- **Covered Files**:
  - `LeanInfer/IR/BlockGraph.lean` (`QuantFormat.nvfp4Tile`, `superTileBytes = 2432 = 19 × 128 B`, `tiledBytes`)
  - `LeanInfer/Pack/LinferFormat.lean` (`.linfer` v2 format tag `7 <-> .nvfp4Tile`, `allowsOptionalHadamardQuant .nvfp4Tile = true`)
  - `LeanInfer/Pack/Nvfp4Math.lean` (`Float`-free exact `2×` integer `FP4 E2M1` codec `decodeE2m1Twice`/`encodeE2m1Twice`, 32-byte nibble packer `packNvfp4Group64`/`unpackNvfp4Group64`, fail-closed `FP8 E4M3`/`UE4M3` NaN validator `validE4m3ScaleByte`/`validUe4m3ScaleByte`, `2^9`-scaled exact dyadic `decodeUe4m3Dyadic`, `2432 B` super-tile bit/byte offsets, and silicon-probed GB10 `sm_121a` `m16n8k64` warp-quad schedule `sm121aWarpStorageRowDot`)
  - `LeanInfer/Pack/LayoutTranscode.lean` (`TilePrecision.nvfp4` with `scaleBytes = 384`, `tileBytes = 2432`; `SuperTileLayout.sm121aMmaFp4` modeling GB10 `sm_121a` `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` warp register order)
  - `LeanInfer/Targets/TargetProfile.lean` & `LeanInfer/Targets/AcceleratorBackend.lean` (`TargetProfile.gb10BlackwellSm121a`, `.nvfp4Tile` registered in `cpuArm64Backend` and `cudaPtx8Backend`)
  - `LeanInfer/Contracts/Nvfp4Tile.lean` (plain-Lean `Prop` contracts: `Nvfp4E2m1LevelRoundTrip`, `Nvfp4Group64RoundTrip`, `Nvfp4SuperTileLayoutSound`, `Nvfp4Ue4m3FailClosed`, `Sm121aWarpDotEquiv`; `0 import Lean`)
  - `LeanInfer/Proofs/Nvfp4Proofs.lean` & `LeanInfer/Proofs/ModelRegistryProofs.lean` (kernel-checked proofs + five mutant refutations; `0 sorryAx`, `0 native_decide`)
  - `LeanInfer/Cpu/TileRef.lean` & `LeanInfer/Cpu/SwizzleParity.lean` (`Nvfp4` CPU reference codec, FourOverSix `max ∈ {4.0, 6.0}` MSE block-16 `UE4M3` search, optional `FWHT-64`/`FWHT-128` rotation, fail-closed `0x7F`/`0xFF` NaN scale rejection, differential tests tying `Nvfp4Math` to `TileRef.Nvfp4`)
  - `LeanInfer/Packer/Safetensors.lean`, `LeanInfer/Packer/Packer.lean`, `LeanInfer/Packer/PackCli.lean` (`F8_E4M3` safetensors dtype, lossless `0`-error ModelOpt `(U8, F8_E4M3, F32)` and Basalt v2 `36 B/group` importers, FourOverSix diagonal-Hessian & rotated-Hessian `H' = R diag(h) R` coordinate-descent packer, activation-outlier detector `isOutlierSensitiveProjection`)
  - `c/linfer_backend.h`, `c/linfer_backend_cpu.h`, `c/linfer_backend_cuda.h`, `c/linfer_host_shim.c`, `cuda/projection.cu`, `cuda/driver.h` (`fmt_tag == 7` / `bits == 7` host C + CUDA execution and fail-closed `0x7F`/`0xFF` NaN micro-scale validation)

## 1. Super-Tile Binary Layout (`2432 B = 19 × 128 B` per `64 × 64` Super-Tile)

Each `[rows, cols]` `nvfp4Tile` tensor is zero-padded to `[padTo64 rows, padTo64 cols]` and stored as a row-major grid of `64 × 64` super-tiles (`4096` weights per super-tile, `4.75` effective bits/weight, `0%` 128-byte alignment waste):

| Byte Range | Size | Alignment | Contents |
| :--- | :--- | :--- | :--- |
| `[0, 2048)` | `2048 B` (`16 × 128 B`) | `128 B` | `64` rows × `32 B` packed `FP4 E2M1` nibbles (low nibble = even col `2c`, high nibble = odd col `2c + 1`; bit 3 = sign, bits `2..0` = `2×` magnitude `[0, 1, 2, 3, 4, 6, 8, 12]`). |
| `[2048, 2304)` | `256 B` (`2 × 128 B`) | `128 B` | `64` rows × `4 B` block-16 `FP8 E4M3` / `UE4M3` micro-scales (`1` byte per `16` K-weights; `0x7F`/`0xFF` NaN rejected fail-closed). |
| `[2304, 2368)` | `64 B` | `128 B` | `16 × F32` IEEE binary32 `weight_scale_2` (`scale2[r / 4]`, preserving exact per-tensor and stacked per-expert/per-projection global scales with `0` re-quantization error). |
| `[2368, 2432)` | `64 B` | `64 B` | `16 × F32` IEEE binary32 optional static `input_scale` (`0.0` when dynamic). |

## 2. Plain-Lean Domain Requirements & Kernel Proofs

| Requirement | Lean Declaration | Guarantee |
| :--- | :--- | :--- |
| **`FP4 E2M1` 16-code signed level round-trip** | `Nvfp4E2m1LevelRoundTrip` (`nvfp4E2m1LevelRoundTrip_holds`) | All 16 4-bit codes decode to exact `2×` integers in `[-12, 12]`, `decode (encode (decode c)) = decode c`, `+0` (`0`) and `-0` (`8`) canonicalize to `0`, and all 15 non-`-0` codes invert identically. Refutes `e2m1WrongMag7Mutant`. |
| **Group-64 raw nibble bit-preservation** | `Nvfp4Group64RoundTrip` (`nvfp4Group64RoundTrip_holds`) | `packNvfp4Group64` emits bytes `< 256` and `unpackNvfp4Group64` inverts every `Fin 64 → Fin 16` code vector bit-for-bit (including `-0` during lossless checkpoint import). Refutes `nvfp4SwappedNibbleMutant`. |
| **`2432 B` (`19 × 128 B`) alignment & non-aliasing** | `Nvfp4SuperTileLayoutSound` (`nvfp4SuperTileLayoutSound_holds`) | `2432 % 128 = 0`, and all 4096 4-bit nibble intervals `[0, 16384)`, 256 micro-scale bytes `[2048, 2304)`, 16 `weight_scale_2` words `[2304, 2368)`, and 16 `input_scale` words `[2368, 2432)` are pairwise disjoint and non-aliasing. Refutes `overlappingMicroScaleMutant`. |
| **Fail-closed `FP8 E4M3`/`UE4M3` micro-scales** | `Nvfp4Ue4m3FailClosed` (`nvfp4Ue4m3FailClosed_holds`) | `0x7F` and `0xFF` NaN bytes and `≥ 256` inputs are rejected fail-closed; `decodeUe4m3Dyadic` equals `0` at `0x00`, `512` (`1.0 × 2^9`) at `0x38`, and is strictly positive across `0x01..0x7E`. Refutes `nanAcceptingE4m3Mutant`. |
| **GB10 `sm_121a` `m16n8k64` warp-MMA bijection & dot equivalence** | `layout_decode_encode`, `layout_encode_decode`, `Sm121aWarpDotEquiv` (`sm121aWarpDotEquiv_holds`) | Silicon-probed GB10 `sm_121a` `m16n8k64` register permutation (`row = 16·tileM + 8·mHalf + gid`, `col = 32·kHalf + 8·tid + nib`, micro-scale `2·kHalf + tid/2`) is an invertible bijection on `Fin 4096` and computes the exact row-major block-16 scaled dot product. Refutes `naiveContig16Sm121aMutant`. |

## 3. Epistemic Partition

- **Proved (`LeanInferProofs`, `leanchecker` independent replay, `0 sorryAx`, `0 native_decide`)**:
  - All five contracts in `LeanInfer/Contracts/Nvfp4Tile.lean`, their five mutant refutations in `LeanInfer/Proofs/Nvfp4Proofs.lean`, `sm121aMmaFp4` / `TilePrecision.nvfp4` transcoding bijection & 128B alignment in `LeanInfer/Proofs/ModelRegistryProofs.lean`, and optional-Hadamard container soundness in `LeanInfer/Proofs/LinferManifestProofs.lean`.
- **Differentially & End-to-End Tested (`linfer-cpu-test`, `linfer-pack selftest`, `linfer-host-test`, real ModelOpt & Basalt checkpoints)**:
  - Exact Float/dyadic agreement across all 16 `E2M1` codes, all 127 valid `UE4M3` bytes, 256 random nibble groups, and 64-row `sm_121a` warp-quad dot products on packed `nvfp4Tile` bytes (`0` mismatches).
  - Lossless ModelOpt `safetensors` import verified on real `Haki0x/cohere-transcribe-2.0-NVFP4` (`3840 × 1280` projections: `maxAbsDiff = 0.0`, `cos = 1.000000`) and `RadixArk/Qwen4-35B-A3B-NVFP4`, plus lossless Basalt v2 `36 B/group` import on `Delamain21/Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4-Basalt` (`maxAbsDiff = 0.0`).
  - Native FourOverSix (`max ∈ {4.0, 6.0}`) diagonal-Hessian & rotated-Hessian (`FWHT-64`/`FWHT-128`) packing from `BF16`.
- **Trusted (TCB — line + FNV-1a-64 locked in [`TRUSTED.md`](../TRUSTED.md))**:
  - IEEE `Float` rounding in host/GPU execution, `c/linfer_host_shim.c` (`fmt_tag == 7`), `cuda/projection.cu` (`bits == 7`), and GB10 `sm_121a` PTX hardware execution.
