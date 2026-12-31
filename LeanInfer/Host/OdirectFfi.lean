/-!
# O_DIRECT & Host Bank / CDSP FFI bindings

The only `@[extern]` declarations in `lean-infer`. Each symbol is defined by `c/linfer_host_shim.c`
(trusted, locked in `TRUSTED.md`); `linfer lint` checks that the two symbol sets are equal.
-/

namespace LeanInfer.Host

/-- Open a file read-only with `O_DIRECT | O_CLOEXEC`; returns the raw descriptor. -/
@[extern "linfer_odirect_open"]
opaque odirectOpen (path : @& String) : IO UInt32

/-- Open `path` read-write with `O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC` (mode `0600`). -/
@[extern "linfer_odirect_open_rw"]
opaque odirectOpenRw (path : @& String) : IO UInt32

/-- File size in bytes (`fstat`). -/
@[extern "linfer_odirect_size"]
opaque odirectSize (fd : UInt32) : IO UInt64

/-- Read exactly `len` bytes at `off`. Fails unless `off` and `len` are multiples of 4096,
    `0 < len ≤ 1 MiB`, and the whole range lies before end of file. -/
@[extern "linfer_odirect_pread"]
opaque odirectPread (fd : UInt32) (off : UInt64) (len : USize) : IO ByteArray

/-- Write `data` at `offset` with `pwrite` on an `O_DIRECT` descriptor. Fails unless `offset` and
    `data.size` are positive multiples of 4096. -/
@[extern "linfer_odirect_pwrite"]
opaque odirectPwrite (fd : UInt32) (offset : UInt64) (data : @& ByteArray) : IO Unit

/-- Close the descriptor. -/
@[extern "linfer_odirect_close"]
opaque odirectClose (fd : UInt32) : IO Unit

/-- Open unsigned-PD FastRPC session `uri` on CDSP domain 3. Fails if `libcdsprpc.so` is absent. -/
@[extern "linfer_cdsp_open"]
opaque cdspOpen (uri : @& String) : IO UInt64

/-- Method 0: 32-byte receipt (`magic, arch, hvx_units, vtcm_ok, dma, hmx, hvx, rc_sum`). -/
@[extern "linfer_cdsp_probe"]
opaque cdspProbe (h64 : UInt64) : IO ByteArray

/-- Method 1 super-tile GEMV. `rows` must be a positive multiple of 64 and at most 65536. -/
@[extern "linfer_cdsp_gemv"]
opaque cdspGemv (h64 : UInt64) (fmt rows cols hadBlock : UInt32) (w x : @& ByteArray) : IO ByteArray

/-- Close a FastRPC handle. -/
@[extern "linfer_cdsp_close"]
opaque cdspClose (h64 : UInt64) : IO Unit

/-- Open a `.linfer` VA bank via `O_DIRECT` (`0 MB` page cache): preloaded into `rpcmem` / aligned
    anonymous RAM when `paged = 0`, or kept as an on-demand `O_DIRECT` descriptor when `paged = 1`. -/
@[extern "linfer_bank_open"]
opaque bankOpen (path : @& String) (fileOff byteLen cdspH64 : UInt64) (paged : UInt32) : IO UInt64

/-- Release a loaded/paged VA bank handle after draining any in-flight operations. -/
@[extern "linfer_bank_close"]
opaque bankClose (bankId : UInt64) : IO Unit

/-- Configure an idle paged expert bank. A zero budget releases the mapping. -/
@[extern "linfer_bank_cache_set"]
opaque bankCacheSet (bankId budgetBytes guBytes dnBytes : UInt64) : IO UInt64

/-- Per-bank counters, indexed by the tags documented in SPEC_CARDS/EXPERT_CACHE.md. -/
@[extern "linfer_bank_cache_get"]
opaque bankCacheGet (bankId : UInt64) (tag : UInt32) : IO UInt64

/-- Read `count` elements from `inBankOff` (`dtypeTag`: `5` = BF16→F32, `6` = F32, `0` = raw bytes). -/
@[extern "linfer_bank_read_f32"]
opaque bankReadF32 (bankId inBankOff : UInt64) (count dtypeTag : UInt32) : IO ByteArray

/-- Dequantize one embedding row `rowIdx` (`cols` IEEE F32 floats) from a packed or BF16/F32 tensor. -/
@[extern "linfer_bank_embed_row"]
opaque bankEmbedRow (bankId inBankOff : UInt64) (fmtTag rows cols hadBlock rowIdx : UInt32) : IO ByteArray

/-- Evaluate `Y[mTokens, rows] = X[mTokens, cols] @ W[rows, cols]^T` on CDSP (`cdspH64 != 0`) or host threads. -/
@[extern "linfer_bank_gemm"]
opaque bankGemm (cdspH64 srcBankId inBankOff : UInt64) (fmtTag mTokens rows cols hadBlock : UInt32) (xF32 : @& ByteArray) : IO ByteArray

/-- Batched Gated DeltaNet recurrence + `RMSNormGated(sigmoid(z))`; returns `coreOutF32 ++ nextRecStateF32`. -/
@[extern "linfer_deltanet_step"]
opaque deltanetStep (mTokens numKHeads numVHeads headDim : UInt32) (eps : Float) (convOutF32 aF32 bF32 zF32 aLogF32 dtBiasF32 normWF32 recInF32 : @& ByteArray) : IO ByteArray

/-- Batched QSA per-head `(1+w)` `q_norm` + half-split RoPE + masked online softmax + `sigmoid(gate)`. -/
@[extern "linfer_qsa_attend"]
opaque qsaAttend (mTokens numQHeads numKvHeads headDim ropeDim totalKv : UInt32) (eps : Float) (qgF32 qNormF32 cosSinF32 kCacheF32 vCacheF32 maskU8 : @& ByteArray) : IO ByteArray

/-- Mode 0 returns `mTokens` UInt32 argmax IDs. Mode 1 returns the Float64 NLL sum.
    Mode 2 returns that same sum followed by the `mTokens` Float64 losses in input order. -/
@[extern "linfer_logits_eval"]
opaque logitsEval (mTokens vocabSize mode : UInt32) (logitsF32 targetsU32 : @& ByteArray) : IO ByteArray

/-- Atomically publish `(phase, tokPerSecTenths, tokensGenerated)` (`phase`: `0`=idle, `1`=prefilling, `2`=decoding). -/
@[extern "linfer_telemetry_set"]
opaque telemetrySet (phase tokPerSecTenths tokensGenerated : UInt32) : IO Unit

/-- Atomically read the 12-byte little-endian `(phase, tokPerSecTenths, tokensGenerated)` snapshot. -/
@[extern "linfer_telemetry_get"]
opaque telemetryGet (tag : UInt32) : IO ByteArray

/-- Unboxed IEEE F32 Hyper-Connection & SwiGLU operations (`op`: `0`=group RMSNorm `(1+w)`,
    `1`=sigmoid-gated stream mean, `2`=residual stream inject, `3`=`silu(x/hc)`, `4`=`silu(a)*b`,
    `5`=broadcast stream add `a[m,s,i] + b[m,i]`). -/
@[extern "linfer_hyper_op"]
opaque hyperOp (op mTokens hcCount dim : UInt32) (eps : Float) (aF32 bF32 cF32 : @& ByteArray) : IO ByteArray

/-- Depthwise causal 1D convolution (`dilation >= 1`, SiLU when `applySilu != 0`); returns `convOutF32 ++ nextHistF32`. -/
@[extern "linfer_causal_conv1d"]
opaque causalConv1d (mTokens channels kernel dilation applySilu : UInt32) (histF32 xF32 weightF32 : @& ByteArray) : IO ByteArray

/-- Host routing, SwiGLU and combine with CPU projections or mandatory Method 2 projections for a nonzero expert handle. -/
@[extern "linfer_moe_routed"]
opaque moeRouted (guBankId guInBankOff dnBankId dnInBankOff : UInt64) (fmtTag hadBlock mTokens hiddenDim numExperts topK moeInterm : UInt32) (xF32 routerLogitsF32 shOutF32 shGateF32 : @& ByteArray) (expertCdsp : UInt64 := 0) : IO ByteArray

/-- Open a model and its Engram shard on the GPU backend that `LINFER_RESIDENT` names (`SPEC_CARDS/CUDA_RESIDENT.md`,
`SPEC_CARDS/VULKAN_RESIDENT.md`). One session per process. -/
@[extern "linfer_resident_session_open"]
opaque residentOpen (modelPath engramPath : @& String) (ropeF32 : @& ByteArray) : IO Unit

@[extern "linfer_resident_session_close"]
opaque residentClose (tag : UInt32) : IO Unit

/-- Reset the session, run the prompt (UInt32 tokens) and return the greedy next token. Nonzero `mtp` also fills the drafter's cache. -/
@[extern "linfer_resident_session_prefill"]
opaque residentPrefill (tokensU32 : @& ByteArray) (mtp : UInt32) : IO UInt32

/-- Multimodal prefill: decodes `imagesBlob` (`u32 n_img` + `[u32 len, bytes]...`), expands `<|image_pad|>`
    placeholders via the CUDA ViT + 3D interleaved M-RoPE, and returns `(expandedLen <<< 32) ||| nextTok`. -/
@[extern "linfer_resident_session_prefill_mm"]
opaque residentPrefillMm (tokensU32 imagesBlob : @& ByteArray) (mtp : UInt32) : IO UInt64

/-- Draft the token after `token`. Low 32 bits: the draft. High 32 bits: its probability as Binary32. -/
@[extern "linfer_resident_session_draft"]
opaque residentDraft (token : UInt32) : IO UInt64

/-- Run 1 to 8 tokens. Returns the greedy UInt32 token after each, then their F32 logits when `logits` is 1.
    When it is 2 (only if `residentTop` is not 0): then the best tokens after each, as `residentTop` describes. -/
@[extern "linfer_resident_session_verify"]
opaque residentVerify (tokensU32 : @& ByteArray) (logits : UInt32) : IO ByteArray

/-- Keep the first `n` tokens of the last `residentVerify`; the others leave no trace. -/
@[extern "linfer_resident_session_accept"]
opaque residentAccept (n : UInt32) : IO Unit

/-- Set the reversible Phase-3 orthogonal refusal-projection strength `alpha` of the next prompt only; call it while holding the session (IEEE Binary32 bits; `0` = bit-exact official base model). -/
@[extern "linfer_resident_session_set_alpha"]
opaque residentSetAlpha (alphaBits : UInt32) : IO Unit

/-! Parallel chats (`cuda/share.h`). A request takes the session, runs its prompt, and either keeps the session
    or moves to a slot. Slots decode together: each step runs the next token of every slot, with drafts. -/

/-- Allocate `n` slots, 1 to 64. Once per session. -/
@[extern "linfer_resident_session_chats"]
opaque residentChats (n : UInt32) : IO Unit

/-- Wait until the session is free and own it. -/
@[extern "linfer_resident_session_take"]
opaque residentTake (tag : UInt32) : IO Unit

@[extern "linfer_resident_session_release"]
opaque residentRelease (tag : UInt32) : IO Unit

/-- Nonzero if slots exist and another request waits for the session or decodes in a slot. -/
@[extern "linfer_resident_session_crowded"]
opaque residentCrowded (tag : UInt32) : IO UInt32

/-- How many tokens at the start of the last prompt came from an earlier one and were not run again. -/
@[extern "linfer_resident_session_reused"]
opaque residentReused (tag : UInt32) : IO UInt32

/-- How many of the best tokens `residentVerify` and `residentStep` can return after each token, for sampling; 0 if the engine cannot.
    Each is a UInt32 token and its F32 score, highest score first; places without a token have score -inf. -/
@[extern "linfer_resident_session_top"]
opaque residentTop (tag : UInt32) : IO UInt32

/-- Copy the owned session into a free slot and release it. Returns the slot. -/
@[extern "linfer_resident_session_move"]
opaque residentMove (tag : UInt32) : IO UInt32

/-- Run `token` and up to `width - 1` drafts in `slot`. Waits until every other slot has asked too.
    Returns UInt32 values: the n tokens run, the greedy token after each, the number of drafts made, and,
    if 256 was added to `width`, the best tokens after each (`residentTop`). `residentKeep` must follow. -/
@[extern "linfer_resident_session_step"]
opaque residentStep (slot token width : UInt32) : IO ByteArray

/-- Keep the first `n` tokens of the last `residentStep` of `slot`; the others leave no trace. -/
@[extern "linfer_resident_session_keep"]
opaque residentKeep (slot n : UInt32) : IO Unit

@[extern "linfer_resident_session_drop"]
opaque residentDrop (slot : UInt32) : IO Unit

/-! GPU-resident Cohere Transcribe 2.0 (`cuda/cohere_asr.h`) Speech-to-Text session. -/

@[extern "linfer_cohere_asr_session_open"]
opaque asrOpen (path : @& String) : IO Unit

@[extern "linfer_cohere_asr_session_close"]
opaque asrClose (tag : UInt32 := 0) : IO Unit

@[extern "linfer_cohere_asr_session_transcribe"]
opaque asrTranscribe (audio : @& ByteArray) (lang : @& String)
    (cleanMode wantWords streamFd : UInt32) : IO ByteArray

/-! GPU-resident LightOnOCR-3-4B (`cuda/qwen35_ocr.h`) persistent OCR + hot-swappable LoRA session. -/

@[extern "linfer_qwen35_ocr_session_open"]
opaque ocrOpen (locrPath vitPath loraPath : @& String) : IO Unit

@[extern "linfer_qwen35_ocr_session_close"]
opaque ocrClose (tag : UInt32 := 0) : IO Unit

@[extern "linfer_qwen35_ocr_session_reload_lora"]
opaque ocrReloadLora (loraPath : @& String) (force : UInt32 := 1) : IO String

@[extern "linfer_qwen35_ocr_session_run"]
opaque ocrRun (img : @& ByteArray) (maxTokens maxEdge : UInt32)
    (loraOverride : @& String) (streamFd : UInt32) : IO ByteArray

/-! GPU-resident shared Qwen3-0.6B (`cuda/qwen3_tei.h`) TEI Embeddings & Reranker session. -/

@[extern "linfer_qwen3_tei_session_open"]
opaque teiOpen (lteiPath : @& String) : IO Unit

@[extern "linfer_qwen3_tei_session_close"]
opaque teiClose (tag : UInt32 := 0) : IO Unit

@[extern "linfer_qwen3_tei_session_rerank"]
opaque teiRerank (query instruction : @& String) (docsPacked : @& ByteArray)
    (maxLen rawScores returnText topN : UInt32) : IO ByteArray

@[extern "linfer_qwen3_tei_session_embed"]
opaque teiEmbed (docsPacked : @& ByteArray) (modelName : @& String)
    (maxLen normalize outFormat : UInt32) : IO ByteArray

end LeanInfer.Host
