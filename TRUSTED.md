# Trusted code

Everything `lean-infer` trusts and does not prove in the pure Lean 4 kernel is listed here.
Every C/header file under `c/` must appear here with its exact line count, verified mechanically by `linfer lint`.

`linfer lint` also enforces `0 sorry` / `0 sorryAx`, `0 native_decide` (`0 ofReduceBool`),
`0 trustCompiler`, and strict Core `layering` (`LeanInfer` core links `0 import Lean`, zero proof modules,
and zero vendor-specific accelerator backends by default).

## Trusted by every Lean program and native build

The Lean 4 (`v4.37.1`) kernel, compiler, and runtime (`libleanrt.a`), `Th0rgal/lean-sys`,
`Th0rgal/lean-native` (`LLVMAst`), `clang` / Qualcomm Hexagon LLVM (`hexagon-clang`), Linux / Android
FastRPC (`libcdsprpc.so`), and target hardware (`SM8750` Hexagon CDSP v79, ARM64 CPU).

## Leaf CDSP / Host C ABI Header

`c/linfer_abi.h`, 108 lines, fnv1a64=0xa838635fd3f44abd

- **Does:** Declares the 8 closed CDSP leaf micro-kernel C prototypes (`linfer_hvx_rmsnorm_fwht`,
  `linfer_hmx_gemm_qtile`, `linfer_hvx_moe_route_topk`, `linfer_hvx_swiglu_fwht`,
  `linfer_hvx_hc_weighted_accum`, `linfer_hmx_deltanet_chunk`, `linfer_hvx_qsa_block4_flash`,
  `linfer_vtcm_dma_transfer`) corresponding 1-to-1 to `LeanInfer/Hexagon/ABI.lean` (`cdspLeafExterns`).
- **Trusted:** Each leaf C prototype matches the exact pointer/32-bit integer calling convention emitted
  by `LeanInfer.Hexagon.Lower` into `hexagon-unknown-none-elf` `LLVMModule`s.
- **Not tested:** On-device QuRT user-DMA cycle timing and HMX crouton execution (the leaf kernels are
  implemented and verified on device from Wave 3 onward).

## Hexagon v79 CDSP FastRPC Skeleton & Closed 8-Leaf Micro-Kernels

`c/linfer_cdsp_skel.c`, 1301 lines, fnv1a64=0x9637c14abd7e6396
`c/hexagon_skel.lds`, 25 lines, fnv1a64=0x91fb632686a07ea4

- **Does:** Freestanding Hexagon v79 (`hexagon-unknown-none-elf`, `-mcpu=hexagonv79 -mhvx -mhvx-length=128b`)
  FastRPC unsigned-PD skeleton and all 8 closed CDSP leaf micro-kernels (`linfer_vtcm_dma_transfer`,
  `linfer_hvx_rmsnorm_fwht`, `linfer_hmx_gemm_qtile`, `linfer_hvx_moe_route_topk`,
  `linfer_hvx_swiglu_fwht`, `linfer_hvx_hc_weighted_accum`, `linfer_hmx_deltanet_chunk`,
  `linfer_hvx_qsa_block4_flash`), linked directly with the Lean-emitted `moe.o`, `deltanet.o`, and
  `qsa.o` object files using `c/hexagon_skel.lds` (classic 3-PHDR `PT_LOAD`/`PT_DYNAMIC` QuRT ELF
  layout, zero Qualcomm Hexagon SDK headers or libraries, zero `GLOBAL UND` dynamic symbols). Because upstream
  LLVM 18–23 omits `-mhmx`, the default `linfer_hmx_*` entry points run HVX/scalar code, while Method 5
  (`hmx_v79_fp16_crouton_reversed` / `hmx_v79_probe_and_bench`) issues **reversed** Hexagon v79 FP16 HMX
  32×32 crouton `.word` opcodes (`0x9203c3fe`, `0xa6e0c013`, `0x920e49e2`, `0x920de9ef`, `0xa6ece804`)
  strictly gated behind QuRT `compute_resource_acquire` (`hmx=1`) and `compute_resource_hmx_lock` (see
  `SPEC_CARDS/WAVE3_CDSP_SKEL.md`). Exposes
  `linfer_cdsp_skel_handle_invoke` with Method 0 (DCVS_v3 BURST vote + persistent 5+1=6-HVX-thread
  pool startup + 8 MB VTCM probe + HVX unit count + dry-run link probe of the Lean-emitted
  MoE/DeltaNet/QSA graphs), Method 1 (bounds-checked 6-HVX-thread `HQ8`/`HQ4`/`HQ3_HAD`/`HQ2_HAD`
  super-tile GEMV + `FWHT_64` in 8 MB VTCM: 4-row simultaneous `vmemu` `HQ4` nibble split and 2-row
  HVX register-splat `HQ2`/`HQ3`/`HQ8` bit-plane combine before single `vrmpybusv` reduction), and Method 2
  (persistent `rpcmem` doorbell supporting `cmd == 1` 1-token GEMV, `cmd == 2` batched `M`-token GEMM via
  `pad[0] = M` and `pad[1] & 1 = accumulate`, `cmd == 3` fused multi-pair routed-expert `gate_up -> SwiGLU -> down`
  batch in VTCM/`.bss` via copied `MoePairDesc` descriptors, and `cmd == 0xFFFFFFFF` shutdown).
- **Trusted:** Weak QuRT/HAP symbols (`HAP_request_VTCM`, `HAP_release_VTCM`, `HAP_power_set`,
  `sysmon_set_dcvs_v3_protected_bus_corners`, `sysmon_set_ddr_perf_mode`, `qurt_hvx_get_units`,
  `qurt_hvx_lock`, `qurt_hvx_unlock`, `qurt_thread_create`, `qurt_thread_get_id`,
  `qurt_thread_get_priority`, `qurt_futex_wait`, `qurt_futex_wake`, `qurt_sysclock_get_hw_ticks`,
  `memcpy`, `sqrtf`) resolved at load time by `/vendor/dsp/cdsp/fastrpc_shell_unsigned_3` with
  freestanding fallbacks (`byte_copy`, Newton-Raphson `linfer_sqrtf`, range-reduced `linfer_expf`,
  shift-subtract `u32_div`), `spin_lock`-serialized worker-pool dispatch and `.bss` leaf staging
  (stack frames `< 2 KiB`), worker startup gating (`pool_worker_main` exits with `-1` before joining
  `g_pool_n_workers` if `qurt_hvx_lock(1)` fails), BF16 VTCM activation layouts matching
  `moeActFootprint` / `DeltaNet.lean` (`1 MiB` state + causal `tree_parent_idx` branching) /
  `QsaFlash.lean` (interleaved BF16 `ddr_kv_cache` + per-element sigmoid gate), and `uint64_t`
  overflow-checked FastRPC & `DoorbellState` bounds.
- **Tested:** Compiled with LLVM 23.1.7 (`-Wall -Wextra -Werror -Wframe-larger-than=2048`, `0 NEEDED`,
  `0 GLOBAL UND`), ASan+UBSan differential-tested on host (`M=8` vs `M=1` bit-exact across `HQ4` &
  `HQ2_HAD`, NaN-safe MoE top-K router, branching MTP tree `DeltaNet`, block-4 causal `QSA`), and
  benchmarked on live SM8750 CDSP v79 (`HQ4` `512×2048` `0.535 ms`, `HQ8` `256×2048` `1.62 ms`,
  `HQ2_HAD` `512×2048` `1.67 ms`, `HQ3_HAD` `512×2048` `1.96 ms`; `0 adsp_ssr`, `0 lmkd`).
- **Not tested:** Full 40-layer end-to-end decode/prefill throughput gates on packed `.linfer`.

## Host O_DIRECT shim, VA-Bank Loader, & Parallel Host/CDSP Runtime Kernels

`c/linfer_bridge.h`, 93 lines, fnv1a64=0xcbcdb1c228456c2d
`c/linfer_cdsp_bionic.c`, 163 lines, fnv1a64=0xa65d7117a65a778b
`c/linfer_host_shim.c`, 4208 lines, fnv1a64=0xcaefb1063eab58d6
`c/linfer_backend.h`, 150 lines, fnv1a64=0x89babca6ff1ccf2e
`c/linfer_backend_cpu.h`, 28 lines, fnv1a64=0x85bf43c0c8f8b916
`c/linfer_backend_cdsp.h`, 30 lines, fnv1a64=0xf96c68f0c1e0ac3f
`c/linfer_backend_cuda.h`, 42 lines, fnv1a64=0x37d905752a4268f6
`c/linfer_backend_amx.h`, 209 lines, fnv1a64=0x1b09d601569856a1
`c/linfer_backend_ane.h`, 131 lines, fnv1a64=0x01343d2d2095d4b0
`c/linfer_backend_gpu.h`, 691 lines, fnv1a64=0x732a9545c8daaf36
`LeanInfer/Host/OdirectFfi.lean`, 237 lines, fnv1a64=0x61dc280fe979398d

- **Does:** Forty-three Lean FFI exports (`linfer_odirect_open`, `linfer_odirect_open_rw`,
  `linfer_odirect_size`, `linfer_odirect_pread`, `linfer_odirect_pwrite`, `linfer_odirect_close`,
  `linfer_cdsp_open`, `linfer_cdsp_probe`, `linfer_cdsp_gemv`, `linfer_cdsp_close`,
  `linfer_bank_open`, `linfer_bank_close`, `linfer_bank_read_f32`, `linfer_bank_embed_row`,
  `linfer_bank_gemm`, `linfer_deltanet_step`, `linfer_qsa_attend`, `linfer_logits_eval`,
  `linfer_telemetry_set`, `linfer_telemetry_get`, `linfer_hyper_op`, `linfer_causal_conv1d`,
  `linfer_moe_routed`, `linfer_bank_cache_set`, `linfer_bank_cache_get`, `linfer_resident_session_open`, `linfer_resident_session_close`,
  `linfer_resident_session_prefill`, `linfer_resident_session_draft`,
  `linfer_resident_session_verify`, `linfer_resident_session_accept`,
  `linfer_resident_session_chats`, `linfer_resident_session_take`, `linfer_resident_session_release`,
  `linfer_resident_session_crowded`, `linfer_resident_session_reused`, `linfer_resident_session_move`, `linfer_resident_session_step`,
  `linfer_resident_session_keep`,
  `linfer_resident_session_drop`,
  `linfer_cohere_asr_session_open`, `linfer_cohere_asr_session_close`,
  `linfer_cohere_asr_session_transcribe`)
  bound by `LeanInfer/Host/OdirectFfi.lean`, the only module allowed to declare `@[extern]`.
  `linfer lint` checks that the bound symbols equal the shim's `LEAN_EXPORT` symbols, that every
  `extern` token there is an `@[extern "sym"]` attribute, and that each export takes as many C
  parameters as its Lean binding has binders (no `IO` world argument). Those structural checks read
  raw source and are not a parser, so the binding module itself is also line- and FNV-locked here
  (lint fails if it is not listed): any edit to it, including comments, needs a `TRUSTED.md` update.
  Paths containing a NUL byte are rejected; `off_t` is 64-bit.
  Built with `-O3 -pthread -Wall -Wextra -Werror` into `liblinfer_host_shim.a`.
- **Trusted:** Read-only files and `.linfer` VA banks are opened `O_RDONLY | O_DIRECT | O_CLOEXEC`.
  Prefix-cache files are opened `O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC` with mode `0600`
  (`linfer_odirect_open_rw`; empty paths rejected). Apple uses `fcntl(fd, F_NOCACHE, 1)` instead of `O_DIRECT`. Unsupported platforms and failed cache requests fail closed,
  never silently falling back to buffered I/O. `pread` returns a `ByteArray` of exactly `len` bytes or
  an IO error: it rejects offsets or lengths that are not multiples of 4096, `len = 0`, `len > 1 MiB`
  and offset overflow, retries `EINTR`, fails on EOF, and reads through a 4096-aligned `posix_memalign`
  bounce buffer. `pwrite` (`linfer_odirect_pwrite`) writes exactly `data.size` bytes at `offset` or an
  IO error through a 4096-aligned bounce buffer. No `FILE*` is ever used.
  Native Android FastRPC exports `dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL)` by bare name under `g_cdsp_mu`
  and resolve `remote_session_control`, `remote_handle64_open`, `remote_handle64_invoke`,
  `remote_handle64_close`, and optional `rpcmem_init` / `rpcmem_alloc` / `rpcmem_free` once.
  On glibc Linux with an absolute `LINFER_CDSP_BIONIC`, a private sequenced-packet
  socket connects one host session to the helper via `/system/bin/linker64`. The helper owns
  FastRPC and rpcmem lifetimes. The host maps each exported DMA-BUF including the 64-byte
  control slot and separate vector scratch. Method 2 accepts a preposted command for a
  synchronous call or polls an initially idle slot. The helper and Android runtime are
  trusted to return valid descriptors, preserve mappings and maintain DMA coherence.
  See [the transport card](SPEC_CARDS/CDSP_TRANSPORT.md) for boundaries and tests.
  `linfer_bank_open` / `linfer_bank_close` manage a 32-slot generation-counted and reference-counted
  (`active_ops` + condition variable) VA-bank table (`paged = 0` preloads via `O_DIRECT` into `rpcmem`
  when `cdsp_h64 != 0` and the weight extent fits 1920 MiB (`BR_LIMIT = 1920 MiB + BR_EXTRA`), falling back to 4096-aligned anonymous RAM if `rpcmem` returns `NULL`; `paged = 1` keeps the
  uncached descriptor for on-demand reads). `linfer_bank_read_f32`,
  `linfer_bank_embed_row`, and `linfer_bank_gemm` validate `uint64_t` slice bounds against `byte_len`,
  use `memcpy`/byte loads (zero strict-aliasing UB), dispatch zero-copy `rpcmem` super-tile GEMVs
  (at least 4,194,304 weights and up to two tokens) to CDSP Method 2 with an active session.
  With `LINFER_CDSP_BATCH=1`, eligible larger batches use the same path. Each command
  fits up to eight tokens and 65,536 floats per shared window. Other cases execute
  `HQ2_HAD`/`HQ3_HAD`/`HQ4`/`HQ8`/`BF16`/`F32` `M`-token batched GEMMs on a persistent `<= 16`-thread
  POSIX worker pool (`par_run`, startup-barrier synchronized, honoring Linux `sched_getaffinity`
  CPU masks before falling back to `_SC_NPROCESSORS_ONLN`, with CPU workers polling an
  atomic job word, and the caller the count of unfinished workers, for 50 us before they sleep, a separate condition variable keeping overflow I/O
  workers idle until paged `O_DIRECT` MoE dispatch requests `par_run_ext`, and atomic
  row/token work-stealing in `linfer_bank_gemm` and `moe_routed_par`) with hoisted `g_byte_expand[256]` 64-weight
  group unpacking and runtime-checked x86_64 AVX2 (`vpmaddubsw`/`vpmaddwd`) or ARM64 NEON (`vmull_s8`/
  `vpadalq_s16`) int8 dot products (7-bit `u_lo + 2*u_hi` split for `HQ8` preventing `int16_t` saturation).
  On ARM64 Linux and Android the hardware capability bit ASIMDDP enables one SDOT kernel for HQ2, HQ3,
  HQ4 and HQ8. It unpacks bit planes or nibbles in the cheapest order and permutes each activation tile once to
  match, 4 rows at a time. HQ8 levels are shifted by -128 and corrected with `128 * sum(x)`. For finite
  scales the results are bit-identical to the NEON fallback, which fuses the same operations. Other ARM64 platforms require compile-time dot-product support.
  `linfer_deltanet_step` (supporting bit 16 on `headDim` for `m_tok <= 8` causal prefix-state emission), `linfer_qsa_attend`, `linfer_logits_eval`, `linfer_hyper_op`,
  `linfer_causal_conv1d`, and `linfer_moe_routed` check exact `ByteArray` tags and `uint64_t` byte sizes,
  never mutate `@& ByteArray` inputs in place (preserving immutable `blk.40` MTP cache rollback), and
  run Gated DeltaNet recurrence, block-4 QSA online-softmax attention, argmax / double-precision
  log-sum-exp NLL, 4-stream Hyper-Connection RMSNorm/gate/inject, dilated causal depthwise Conv1d,
  and single-quantize parallel active-expert MoE routing/SwiGLU/combine across `par_run`.
  `moe_routed_par` borrows the quantized token row on singleton hits and reuses
  private activation storage within each worker. See the [MoE scratch card](SPEC_CARDS/MOE_SCRATCH.md)
  for bounds, allocation and lifetime assumptions.
  A nonzero expert handle prefetches paged active experts in parallel across
  `par_run_ext` and dispatches fused multi-pair `gate_up -> SwiGLU -> down`
  batches to CDSP Method 2 `cmd == 3`, retaining host routing and combine. See
  the [expert transport card](SPEC_CARDS/CDSP_EXPERTS.md) for staging ownership,
  counters and fail-closed behavior.
  `linfer_logits_eval` rejects a batch containing any nonfinite logit or
  out-of-vocabulary scoring target. Trace mode 2 returns the same FP64 sum
  as scoring mode 1 plus the validated row losses in order. Workers signal invalid rows with reserved
  values and the caller checks each one after the join. See the
  [host scoring card](SPEC_CARDS/LOGITS_EVAL.md).
  `linfer_bank_cache_set` configures a paged gate/up bank's optional expert pair cache
  while idle. One anonymous mapping charges header, slots, alignment and OS page rounding
  to its byte budget. Existing worker scratch is separate. Both paged projections are
  keyed by exact offsets and sizes plus down bank identity and generation. The owner
  lease pins the cache while the bank mutex serializes slot assignment, publication
  and `linfer_bank_cache_get` counters. A worker exclusively holds its slot through both
  GEMMs. Failed fills invalidate their slot. Closing a bank drains leases, frees its
  cache and invalidates dependent entries. Model files must remain immutable while open.
  `moe_read_expert` reads aligned paged projections directly into private scratch or leased slots
  on Linux and Android. See [the paged expert card](SPEC_CARDS/PAGED_EXPERT_IO.md)
  for fallback paths, ownership and tests.
  `linfer_telemetry_set` / `linfer_telemetry_get` publish `/health`
  `(phase, tok_s, tokens_generated)` counters via C11 `__atomic` loads/stores (zero cross-thread
  `IO.Ref` sharing).
- **Tested:** `linfer-host-test` (75/75 checks including bounded expert reuse, `O_DIRECT` Engram shard + negative boundary tests,
  doorbell state machine, `O_DIRECT` prefix cache, `/health` & `/v1/chat/completions` & SSE, Qwen4
  248k `tiktoken.model` 36-token golden sequence, `enable_thinking` `<think></think>` chat prompt
  toggle, SIMD `bankGemm` vs `bankEmbedRow` parity across `HQ8`/`HQ4`/`HQ3_HAD`/`HQ2_HAD`, and
  end-to-end 2-layer miniature `.linfer` + `HQ_PAGE`
  runtime test covering `sm8750HexagonV79` `LinferManifestSound`, lossless `blk.40` MTP `width=4 == width=1`
  greedy equivalence with prompt warmup and rollback, `--paged-moe` parity, `evalPerplexity`, 11-run
  `runLiveTuneCampaign`, and `linfer-serve` with loaded `Qwen4Runtime`).
- **Not tested:** Full 40-layer Qwen4 WikiText-2 PPL `< 5.25` and folded-Razr Wave 3–5 throughput gates.

## Standalone host test fixture

`tests/logits_eval.c`, 43 lines, fnv1a64=0x2aff3783e51a9704

`tests/logits_eval.sh` exercises the scoring worker on Linux with synthetic rows,
including nonfinite inputs, extreme finite offsets and invalid targets.

`tests/par_pool.c`, 28 lines, fnv1a64=0x5e8637243217dfc7

`tests/par_pool.sh` checks that every thread index runs exactly once per call, with three callers, with and without ThreadSanitizer.

`tests/arm_dot.c`, 87 lines, fnv1a64=0xe42b29eb839d547c

`tests/arm_dot.sh` compares the runtime NEON fallback with SDOT on the same core. The test binary never links into the runtime.

`tests/expert_read.c`, 187 lines, fnv1a64=0xbc86e1aa985464c7

`tests/expert_read.sh` builds an isolated Linux test executable with read and allocation
instrumentation. The fixture is locked for audit and is never linked into the runtime.

`tests/expert_cache.c`, 177 lines, fnv1a64=0x99e9520b086a55f5

`tests/expert_cache.sh` exercises the cache on Linux with real direct reads,
resident output parity, forced contention, eviction, read failure and cleanup.

`tests/cdsp_replay.c`, 355 lines, fnv1a64=0x386dd4c1e77326f2

`tests/cdsp_replay.sh` builds an isolated host fixture for the scalar CDSP skeleton.
See [replay coverage and limits](docs/CDSP_REPLAY.md). The fixture stays outside the runtime.

`tests/moe_scratch.c`, 134 lines, fnv1a64=0xb8d7f1f771c453ce

`tests/moe_scratch.sh` checks worker allocations, input gathering and output
parity in a standalone Linux executable.

`tests/expert_dsp.c`, 254 lines, fnv1a64=0xca0c446fcc8d253a
`tests/backend_vtable.c`, 144 lines, fnv1a64=0x759f01fc6fddb56e
`tests/apple_silicon.c`, 87 lines, fnv1a64=0x3fa8e1460d5fc386
`tests/diff_oracle.c`, 255 lines, fnv1a64=0xa5b74b3882be1439

`tests/expert_dsp.sh` compares the exported host and CDSP expert paths
using the scalar skeleton behind a mock provider in an isolated executable.

## Axiom-audit modules

`LeanInfer/Proofs/AuditCore.lean`, 54 lines, fnv1a64=0xa9da9cb2f510a102
`LeanInfer/Proofs/AxiomAudit.lean`, 142 lines, fnv1a64=0xd2a2ad8f8b965dbc

- **Does:** Define the `#verify_lean_infer_axioms*` commands (`Lean.collectAxioms` over every
  `LeanInfer.*` constant) and the hand-listed theorem audit.
- **Trusted:** They are the only modules of the package allowed to `import Lean` or define `elab` commands, so they
  run arbitrary code at elaboration time; they are line- and FNV-locked here (lint fails if either is
  unlisted or stale). Every other Lean file is banned from elaboration-time code execution:
  `run_cmd`, `run_elab`, `run_meta`, `by_elab`, `elab`, `elab_rules`, `macro`, `macro_rules`,
  `syntax`, `initialize`, `builtin_initialize`, user simprocs, `runParserCategory`, `evalExpr`,
  `evalConst`, `addDecl`, `addAndCompile`.

## Proof checker of the model evaluation

`scripts/eval/verdict.lean`, 97 lines, fnv1a64=0xebfc539d6f1d959c

- **Does:** Decide whether a compiled Lean file written by a model proves the statement it was asked for, with Lean's
  standard axioms only. [`scripts/eval/lean_check.py`](scripts/eval/lean_check.py) runs it in a sandbox. It
  sends the file's declarations through Lean's kernel again and judges only what the kernel accepted.
- **Trusted:** For evaluation results only. It is a stand-alone program outside the package: no module can import it and
  nothing in the engine or its proofs depends on it. It may `import Lean`; every other ban of the lint applies to it.

## Axiom-audit scope

Every `LeanInfer.*` module is audited for non-standard axioms by `Lean.collectAxioms` at build time:
`LeanInferProofs.lean` (`#verify_lean_infer_axioms_all`, proof modules and their imports) plus the
four `LeanInferAudit` roots `LeanInfer/Audit/{Driver,Cpu,Hexagon,Packer}.lean`
(`#verify_lean_infer_axioms_closure`, one per executable closure, since each `lean_exe` root defines
`main`). `linfer lint` fails if any `LeanInfer.*` module lies outside the import closure of these
roots, if a root does not run its audit command, or if any source contains the tokens `native`
(`decide +native`, `native := true`), `bv_decide` or `skipKernelTC`, regardless of spacing or `«»`
quoting. Lean core, `lean-sys` and `lean-native` are outside the audit.

## Unchecked model gap (Wave 2)

The Wave 2 theorems (`LeanInfer/Proofs/SwizzleProofs.lean`, `LeanInfer/Proofs/Wave2Proofs.lean`) are
about the Float-free integer models in `LeanInfer/Pack/SwizzleMath.lean`. The following links are
**not** proved and are trusted, or checked only by executable tests:

- **Float reference vs. integer model.** `LeanInfer.Cpu.fwhtStage` / `fwhtNormalized?`
  (`LeanInfer/Cpu/RefEval.lean`) apply the same butterflies as `HVec.fwht` in IEEE `Float`, then scale
  by `1 / √(2^k)`. The normalization (total `1 / 2^k` across weights and activations, i.e.
  `1 / √(2^k)` per side), the irrational factor and all Float rounding are outside the model.
  Evidence: `linfer-cpu-test` FWHT involution checks only.
- **Float row scales.** The contracts use an exact `Int` row scale. On disk each group-64 row scale
  is an IEEE binary16 value (`TileRef.fp16Bits` / `fp16ToFloat`); FP16 rounding is not modeled.
- **CPU codec vs. pure codec.** `TileRef.packGroup64` / `unpackGroup64` are intended to equal
  `packHq{2,3,4}Group64` / `unpackHq{2,3,4}Group64`; this is checked by the executable differential
  `LeanInfer.Cpu.testCodecDifferential` in `linfer-cpu-test` (258 groups per format, pack byte
  equality and both cross-unpack directions, plus a swapped-nibble negative control), not by a refinement
  proof. `TileRef.groupPlaneOffset` placing group `r` at `r * groupBytes` is the byte-level form of
  `storageIdx` (row-major by group); that correspondence is by inspection only.
- **Code-to-level map.** The contracts take integer levels. `TileRef.QuantGrid.level` maps a code `u`
  to `u + offset` in `Float`: `HQ4` `[-8, 7]`, `HQ8` `[-128, 127]`, `HQ3_HAD` `[-4, 3]` are integers,
  but `HQ2_HAD` uses the half-integer grid `{±0.5, ±1.5}` (offset `-1.5`). The integer model covers
  `HQ2_HAD` only after scaling levels by `2` (absorbed into the row scale); this map is not modeled.
- **Container validator.** `LinferFormat.checkLinferManifestBool` is proved to decide
  `LinferManifestSound` exactly (`linferValidatorExact_holds`). The byte-level decoder
  (`decodeAndValidateLinferDirectory?`) that produces the manifest is not modeled; it is exercised by
  the `linfer-pack selftest` positive and negative container checks.
- **Hexagon C leaf kernels.** All 8 closed leaf micro-kernels declared in `c/linfer_abi.h` are
  implemented in `c/linfer_cdsp_skel.c` as trusted C code, related to `hmxStorageRowDot`
  (`hmxStorageRowDot_eq_ref`) / `multiSuperTileGemvHmx` and the Wave 3–5 contracts by the one-layer
  parity gate (`cosine >= 0.9995`, verified on Qwen4 Layer 0) and host ASan+UBSan differential tests;
  the full-model WikiText-2 perplexity gate (`< 5.25`) and 40-layer Razr throughput gates remain
  tracked in `ROADMAP.md`.

## Optional CUDA projection probe

`cuda/projection.cu`, 168 lines, fnv1a64=0xb6c9f56083ba82ae
`tests/cuda_projection.c`, 53 lines, fnv1a64=0x99fdb8182b2288d8
`tests/cuda_grouped.c`, 136 lines, fnv1a64=0x99090659e6e6d8a1

The standalone probe trusts Clang NVPTX, the CUDA driver JIT, caller-provided
buffer sizes and the launch geometry in [CUDA_PROJECTION](SPEC_CARDS/CUDA_PROJECTION.md).
The dense fixture uses the host shim as its numerical oracle. The grouped
fixture decodes one code at a time for an independent scalar reference.
The host must validate the full route list, pitched bank extent and scratch
sizes before launch. Host differential tests cover lane arithmetic and
addressing. PTX compilation alone leaves GPU execution and parity unverified.

## Optional Linux CUDA driver adapter

`cuda/driver.h`, 239 lines, fnv1a64=0x840bcce2ec4f7702
`cuda/embed.py`, 90 lines, fnv1a64=0x284db487b9d319e3
`tests/cuda_driver.c`, 207 lines, fnv1a64=0x55342fb95f3f9520

The driver adapter is excluded unless `LINFER_ENABLE_CUDA` is defined. The
generator compiles the SHA-256-pinned projection into a private build include.
Trust the compiler, generated include directory, LP64 Linux driver ABI and
context lifecycle, dynamic loader, external serialization and immutable bank
leases. The caller must enforce the [projection buffer contract](SPEC_CARDS/CUDA_PROJECTION.md)
and invalidate weight keys before bank identity reuse. Mock tests check dispatch,
residency, failure handling and output bytes on the CPU. Driver and GPU behavior
remain unverified.

`cuda/dispatch.h`, 75 lines, fnv1a64=0x831bf5e804ef25d4

The optional projection dispatcher serializes one CUDA context per process.
Bank leases protect immutable slices during lookup, reads and execution.
After the final lease drains, close invalidates keys for that bank. The last
bank close destroys the context. See [runtime scope](SPEC_CARDS/CUDA_PROJECTION.md).

`cuda/moe.h`, 54 lines, fnv1a64=0x06880c10a56255f2
`tests/cuda_moe.c`, 142 lines, fnv1a64=0xa94de4abb57a62e3

The optional grouped dispatcher holds both resident expert leases for the
entire call, including SwiGLU, quantization and host readback. The CPU
driver double exercises the exported interface in a separate test process.
See [routed CUDA projections](SPEC_CARDS/CUDA_MOE.md) for proof scope.

## Optional GPU-resident Qwen4 engine

`cuda/sm121a.cu`, 355 lines, fnv1a64=0x30562029c4ef9922
`cuda/vit.cu`, 609 lines, fnv1a64=0x416680cab5b8ceea
`cuda/vit.h`, 646 lines, fnv1a64=0x8f42790f0bfba3d2
`cuda/resident.cu`, 1890 lines, fnv1a64=0x5ff5e7429871d03d
`cuda/resident.h`, 1428 lines, fnv1a64=0xab5d3289c765f463
`cuda/mistral5_format.h`, 151 lines, fnv1a64=0x07fbe52d53e664a3
`cuda/mistral5_cuda.cu`, 3430 lines, fnv1a64=0x9b2e541d15da3aab
`cuda/mistral5_cuda.h`, 1937 lines, fnv1a64=0xe1e8e747e696f418
`cuda/cohere_asr.cu`, 1015 lines, fnv1a64=0x1f99f0b0dba37733
`cuda/cohere_asr.h`, 2035 lines, fnv1a64=0x493aedcd16d7d45c
`cuda/qwen35_ocr.cu`, 1616 lines, fnv1a64=0xf5897f5465f4192e
`cuda/qwen35_ocr.h`, 2243 lines, fnv1a64=0x21ece710c4df09a5
`cuda/qwen3_tei.cu`, 656 lines, fnv1a64=0x70fc530b84cb95bf
`cuda/qwen3_tei.h`, 1113 lines, fnv1a64=0x27dc93ccc13d69b5
`cuda/share.h`, 61 lines, fnv1a64=0xab4790e3c9a3f4e3
`tests/cuda_resident.c`, 313 lines, fnv1a64=0x03d762df9d916457
`tests/cuda_head.c`, 99 lines, fnv1a64=0x02daa88a4edf33a6
`tests/cuda_attention.c`, 105 lines, fnv1a64=0xfaab71e7ab8c6c52
`tests/cuda_experts.c`, 101 lines, fnv1a64=0xcf7d35bb40ab8282
`tests/cuda_parallel.c`, 83 lines, fnv1a64=0x02329b88ba79db48
`tests/cuda_mistral5.c`, 549 lines, fnv1a64=0xc6bd2dd1a32a6d99
`scripts/eval/steer_record.c`, 91 lines, fnv1a64=0x695e027df9757d2e
`scripts/eval/steer_cost.c`, 79 lines, fnv1a64=0x9989d01d59a856d2
`scripts/eval/step_bytes.c`, 123 lines, fnv1a64=0x9d7c6a108bac47f0

Excluded unless `LINFER_ENABLE_CUDA` is defined, and idle unless
`LINFER_CUDA_RESIDENT=1`. Trust the kernels, Clang NVPTX, the driver JIT and the
address arithmetic. The host checks tensor names, shapes, formats and file spans
before any launch. Lean decides which drafts are accepted. See
[the resident engine](SPEC_CARDS/CUDA_RESIDENT.md) for limits and evidence.

## Optional resident Vulkan session

`vulkan/resident.comp`, 309 lines, fnv1a64=0x4cdaf1084577c2c0
`vulkan/resident.h`, 690 lines, fnv1a64=0x7c45d41acdf53c92
`vulkan/pager.h`, 152 lines, fnv1a64=0xe945275f0f065395
`vulkan/guard.h`, 80 lines, fnv1a64=0xc212826ae0db5db0
`vulkan/embed.py`, 55 lines, fnv1a64=0xf058e200bfa809fe
`tests/vulkan_resident.c`, 327 lines, fnv1a64=0xb665dc3101b425f8
`tests/vulkan_head.c`, 82 lines, fnv1a64=0x390b13ef344e9423

Excluded unless `LINFER_ENABLE_VULKAN` is defined, and idle unless
`LINFER_RESIDENT=vulkan`. Trust the shaders, the GLSL compiler, the driver, the direct
reads into mapped GPU memory and the address arithmetic. The host checks tensor names,
shapes, formats and file spans before it loads the driver. Lean decides which drafts are
accepted. See [the Vulkan session](SPEC_CARDS/VULKAN_RESIDENT.md) for limits and evidence.
