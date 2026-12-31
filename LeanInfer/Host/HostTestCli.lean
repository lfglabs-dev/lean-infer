import LeanInfer.Host.EngramIo
import LeanInfer.Host.CdspFastrpc
import LeanInfer.Host.CdspDoorbell
import LeanInfer.Host.PrefixCache
import LeanInfer.Host.Runtime
import LeanInfer.Host.Serve
import LeanInfer.Pack.LinferFormat
import LeanInfer.Targets.AcceleratorBackend
import LeanInfer.Contracts.TuneReceipts

/-!
# `linfer-host-test`

Self-test of the `O_DIRECT` shim, the Engram reader and the CDSP doorbell loopback. The shard checks
read every row of a synthetic shard back through `O_DIRECT`. The doorbell checks post one step
overlapped with `EngramShard.prefetchAsync`, then reject a double-submit, a zero-token batch and a
submit after `close`.
-/

namespace LeanInfer.Host.Test

open LeanInfer.IR
open LeanInfer.Contracts
open LeanInfer.Pack
open LeanInfer.Targets
open LeanInfer.Planner

/-- Small synthetic geometry with the real page layout: 3 pages, the last one partly filled. -/
def testHook : EngramHookSpec := {
  anchorLayer := 1, numHashHeads := 2, numRows := 130, embedDim := 128,
  rowPackedBytes := 64, slotAlignBytes := 64, rowsPerPage := 60 }

def pageCount : Nat := (testHook.numRows + testHook.rowsPerPage - 1) / testHook.rowsPerPage

/-- Byte `j` of packed row `r` in the synthetic shard. -/
def rowByte (r j : Nat) : UInt8 := ((r * 31 + j * 7 + 5) % 251).toUInt8

/-- Synthetic shard image: `pageCount` pages of 4096 B, row `r` at
    `(r / rowsPerPage) * 4096 + (r % rowsPerPage) * 64`, all other bytes `0xEE`. -/
def shardImage : ByteArray := Id.run do
  let mut img := ByteArray.mk (Array.replicate (pageCount * 4096) 0xEE)
  for r in [0:testHook.numRows] do
    let base := (r / testHook.rowsPerPage) * 4096 + (r % testHook.rowsPerPage) * testHook.rowPackedBytes
    for j in [0:testHook.rowPackedBytes] do
      img := img.set! (base + j) (rowByte r j)
  return img

def expectedRow (r : Nat) : ByteArray :=
  ByteArray.mk ((List.range testHook.rowPackedBytes).map (rowByte r)).toArray

/-- `true` iff `act` raises an IO error. -/
def fails {α : Type} (act : IO α) : IO Bool := do
  try
    discard act
    return false
  catch _ =>
    return true

def check (name : String) (ok : Bool) : IO Bool := do
  IO.println s!"  [{if ok then "ok" else "FAIL"}] {name}"
  return ok

/-- Checks on an open shard (rows, prefetch, raw-read rejections). -/
def shardChecks (sh : EngramShard) : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  results := results.push (← check s!"open O_DIRECT shard ({sh.fileBytes} B)" (sh.fileBytes == pageCount * 4096))
  let mut allRows := true
  for r in [0:testHook.numRows] do
    let row ← sh.readRow (r % testHook.numHashHeads) r
    if row.data != (expectedRow r).data then allRows := false
  results := results.push (← check s!"all {testHook.numRows} rows read back exactly" allRows)
  let batch := (Array.range testHook.numRows).map fun r => (r % testHook.numHashHeads, testHook.numRows - 1 - r)
  let got ← sh.prefetch batch 4
  let batchOk := got.size == batch.size &&
    (got.zip batch).all fun (b, (_, r)) => b.data == (expectedRow r).data
  results := results.push (← check "parallel prefetch (4 workers) in input order" batchOk)
  let task ← sh.prefetchAsync #[(0, 0), (1, 59), (0, 60), (1, 129)] 2
  let asyncOk ← match ← IO.wait task with
    | .ok rows => pure (rows.map (·.data) == #[0, 59, 60, 129].map (fun r => (expectedRow r).data))
    | .error _ => pure false
  results := results.push (← check "async prefetch task" asyncOk)
  let page0 ← odirectPread sh.fd 0 4096
  results := results.push (← check "raw page read is exactly 4096 B" (page0.size == 4096 && page0.get! 4095 == 0xEE))
  results := results.push (← check "misaligned offset rejected" (← fails (odirectPread sh.fd 1 4096)))
  results := results.push (← check "misaligned length rejected" (← fails (odirectPread sh.fd 0 100)))
  results := results.push (← check "zero length rejected" (← fails (odirectPread sh.fd 0 0)))
  results := results.push (← check "length over 1 MiB rejected" (← fails (odirectPread sh.fd 0 (2 * 1048576))))
  results := results.push (← check "read past EOF rejected" (← fails (odirectPread sh.fd (pageCount * 4096).toUInt64 4096)))
  results := results.push (← check "read straddling EOF rejected" (← fails (odirectPread sh.fd ((pageCount - 1) * 4096).toUInt64 8192)))
  results := results.push (← check "row out of range rejected" (← fails (sh.readRow 0 testHook.numRows)))
  results := results.push (← check "head out of range rejected" (← fails (sh.readRow testHook.numHashHeads 0)))
  return results

/-- Loopback doorbell config: the same bounds the proofs use (`doorbellCfgOk`). -/
def testDoorbellCfg : DoorbellConfig :=
  { numLayers := 40, numVaBanks := 4, bankByteCap := 64 * 1024 * 1024, engramStagingBase := 4096,
    engramStagingBytes := 1024 * 1024, maxBatchTokens := 8 }

def testStepCmd : StepCmd :=
  { layerStart := 0, layerCount := 1, batchTokens := 1, vaBankIdx := 0, vaBankOffset := 0,
    vaBankByteLen := 4096, engramByteLen := 4096 }

/-- Loopback whose completion always reports `status` and zero tokens. -/
def mkFixedStatusTransport (status : Nat) : IO DoorbellTransport := do
  let posted : IO.Ref (Option Nat) ← IO.mkRef none
  let stopped : IO.Ref Bool ← IO.mkRef false
  return {
    submit := fun _ seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      posted.set (some seq)
    complete := fun seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      match ← posted.get with
      | some postedSeq =>
        if postedSeq != seq then
          throw (doorbellError s!"loopback seq {postedSeq} ≠ {seq}")
        posted.set none
        return { seq := seq, status := status, tokensEmitted := 0 }
      | none => throw (doorbellError "loopback has nothing posted")
    shutdown := do
      posted.set none
      stopped.set true
  }

/-- Loopback whose first `shutdown` throws and whose second one stops. -/
def mkFlakyShutdownTransport : IO DoorbellTransport := do
  let posted : IO.Ref (Option (StepCmd × Nat)) ← IO.mkRef none
  let stopped : IO.Ref Bool ← IO.mkRef false
  let attempts : IO.Ref Nat ← IO.mkRef 0
  return {
    submit := fun cmd seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      posted.set (some (cmd, seq))
    complete := fun seq => do
      if (← stopped.get) then
        throw (doorbellError "loopback is shut down")
      match ← posted.get with
      | some (cmd, postedSeq) =>
        if postedSeq != seq then
          throw (doorbellError s!"loopback seq {postedSeq} ≠ {seq}")
        posted.set none
        return { seq := seq, status := 0, tokensEmitted := cmd.batchTokens }
      | none => throw (doorbellError "loopback has nothing posted")
    shutdown := do
      let n ← attempts.get
      attempts.set (n + 1)
      if n == 0 then
        throw (doorbellError "shutdown failed once")
      posted.set none
      stopped.set true
  }

def testStepCmdZero : StepCmd := { testStepCmd with batchTokens := 0 }

/-- Doorbell checks on an open shard: overlapped prefetch, then the rejections. -/
def doorbellChecks (sh : EngramShard) : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  let transport ← mkLoopbackTransport
  let sess ← DoorbellSession.open testDoorbellCfg transport
  let rows ← sess.runStepWithEngramPrefetch sh #[(0, 0), (1, 59)] 2 testStepCmd
  let (got, done) := rows
  let rowsOk := got.size == 2 && got[0]!.data == (expectedRow 0).data && got[1]!.data == (expectedRow 59).data
  results := results.push (← check "overlapped prefetch + doorbell step" (rowsOk && done.status == 0 && done.tokensEmitted == 1))
  let after ← sess.read
  results := results.push (← check "slot idle after completion" (after.phase == .idle && after.hostSeq == 1 && after.cdspSeq == 1))
  results := results.push (← check "double-submit rejected" (← fails do
    discard <| sess.submitStep testStepCmd
    discard <| sess.submitStep testStepCmd))
  let mid ← sess.read
  results := results.push (← check "rejected double-submit leaves one step in flight" (mid.phase == .inFlight && mid.hostSeq == 2))
  let (done2, idle2) ← sess.awaitStep
  results := results.push (← check "in-flight step still completes" (done2.seq == 2 && idle2.phase == .idle))
  results := results.push (← check "zero batch rejected" (← fails (sess.submitStep testStepCmdZero)))
  let closed ← sess.close
  results := results.push (← check "clean shutdown" (closed.phase == .stopped))
  results := results.push (← check "submit after close rejected" (← fails (sess.submitStep testStepCmd)))
  let reaped ← DoorbellSession.open testDoorbellCfg (← mkLoopbackTransport)
  let prefetchFailed ← fails (reaped.runStepWithEngramPrefetch sh #[(0, testHook.numRows)] 1 testStepCmd)
  let reapedState ← reaped.read
  results := results.push (← check "prefetch failure reaped to idle"
    (prefetchFailed && reapedState.phase == .idle && reapedState.hostSeq == reapedState.cdspSeq &&
      reapedState.lastCmd?.isNone))
  let dsp ← DoorbellSession.open testDoorbellCfg (← mkFixedStatusTransport 7)
  discard <| dsp.submitStep testStepCmd
  let statusFailed ← fails dsp.awaitStep
  let dspState ← dsp.read
  results := results.push (← check "dsp status throws and returns idle"
    (statusFailed && dspState.phase == .idle && dspState.hostSeq == 1 && dspState.cdspSeq == 1 &&
      dspState.lastCmd?.isNone))
  let inflight ← DoorbellSession.open testDoorbellCfg (← mkLoopbackTransport)
  discard <| inflight.submitStep testStepCmd
  let drained ← inflight.close
  results := results.push (← check "close while in flight drains and stops"
    (drained.phase == .stopped && drained.hostSeq == 1 && drained.cdspSeq == 1 && drained.lastCmd?.isNone))
  let flaky ← DoorbellSession.open testDoorbellCfg (← mkFlakyShutdownTransport)
  let shutdownFailed ← fails flaky.close
  let retryable ← flaky.read
  let retried ← flaky.close
  results := results.push (← check "failed transport shutdown stays idle and retries"
    (shutdownFailed && retryable.phase == .idle && retried.phase == .stopped))
  return results

def prefixPage (fill : UInt8) : ByteArray :=
  ByteArray.mk (Array.replicate 4096 fill)

/-- 4 KB prefix cache: a stored page reads back through `O_DIRECT`, an overlapping write is refused. -/
def prefixCacheChecks (dir : System.FilePath) : IO (Array Bool) := do
  let path := dir / "prefix_cache.bin"
  let mut results : Array Bool := #[]
  try
    let st ← PrefixCacheStore.create path.toString (3 * 4096)
    let e0 : Contracts.PrefixCacheEntry :=
      { tokens := [1, 2], prefixHash := prefixHashOf [1, 2], offsetBytes := 0, byteLen := 4096 }
    let e1 : Contracts.PrefixCacheEntry :=
      { tokens := [1, 2, 3], prefixHash := prefixHashOf [1, 2, 3], offsetBytes := 4096, byteLen := 8192 }
    let overlap : Contracts.PrefixCacheEntry :=
      { tokens := [9], prefixHash := prefixHashOf [9], offsetBytes := 4096, byteLen := 4096 }
    let pageA := prefixPage 0xA1
    let pageB := prefixPage 0xB2
    let pageC := prefixPage 0xC3
    let data1 := pageB ++ pageC
    let st ← st.writeEntry e0 pageA
    let st ← st.writeEntry e1 data1
    let got0 ← st.readEntry e0
    let got1 ← st.readEntry e1
    results := results.push (← check "prefix cache O_DIRECT readback"
      (got0.data == pageA.data && got1.data == data1.data))
    let hit := st.lookup [1, 2, 3, 9]
    results := results.push (← check "prefix cache longest lookup" (hit == some e1))
    let short := st.lookup [1, 2, 9]
    results := results.push (← check "prefix cache shorter fallback" (short == some e0))
    results := results.push (← check "prefix cache overlap rejected" (← fails (st.writeEntry overlap (prefixPage 1))))
    results := results.push (← check "odirectPwrite unaligned offset rejected"
      (← fails (odirectPwrite st.fd 4095 pageA)))
    results := results.push (← check "odirectPwrite unaligned length rejected"
      (← fails (odirectPwrite st.fd 0 (ByteArray.mk (Array.replicate 100 1)))))
    st.close
  finally
    try IO.FS.removeFile path catch _ => pure ()
  return results

def httpReq (method path body : String) : LeanSys.Http.HttpRequest :=
  { method := method, path := path, headers := #[], contentLength := body.utf8ByteSize,
    authBearer := none, bodySlice := LeanSys.Posix.ByteSlice.ofString body }

/-- In-process OpenAI routes: health, models, one completion, one SSE stream, and the errors. -/
def serveChecks : IO (Array Bool) := do
  let state : ServeState := { prefixEntries := 2, mtpWidth := 4 }
  let mut results : Array Bool := #[]
  let health ← dispatchServe state (httpReq "GET" "/health" "")
  let healthBody := String.fromUTF8! health.body
  results := results.push (← check "GET /health" (health.status == 200 &&
    (healthBody.splitOn serveModelId).length > 1 && (healthBody.splitOn "\"prefix_cache_entries\":2").length > 1 &&
    (healthBody.splitOn "\"cdsp_ready\":false").length > 1 && (healthBody.splitOn "\"hvx_units\":0").length > 1))
  let cold := healthJson { prefixEntries := 0 }
  results := results.push (← check "healthJson without a CDSP probe" (
    (cold.splitOn "\"cdsp_ready\":false").length > 1 && (cold.splitOn "\"hvx_units\":0").length > 1 &&
    (cold.splitOn "\"status\":\"ok\"").length > 1))
  let live : CdspProbeReceipt :=
    { magic := 0x4C494E46, arch := 0x79, hvxUnits := 0x600, vtcmOk := 1,
      dmaCalls := 0, hmxCalls := 0, hvxCalls := 0, rcSum := 0 }
  let hot := healthJson { prefixEntries := 0, cdspProbe := some live }
  results := results.push (← check "healthJson with a valid CDSP receipt" (
    (hot.splitOn "\"cdsp_ready\":true").length > 1 && (hot.splitOn "\"hvx_units\":6").length > 1 &&
    (hot.splitOn "\"vtcm_mb\":8").length > 1))
  let models ← dispatchServe state (httpReq "GET" "/v1/models" "")
  results := results.push (← check "GET /v1/models" (models.status == 200 &&
    (String.fromUTF8! models.body |>.splitOn "qwen4-35b-a3b").length > 1))
  let chat ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "{\"max_tokens\":4}")
  let chatBody := String.fromUTF8! chat.body
  results := results.push (← check "POST /v1/chat/completions" (chat.status == 200 &&
    (chatBody.splitOn "chat.completion").length > 1 && (chatBody.splitOn "[1,5,1,7]").length > 1))
  let sse ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "{\"stream\":true,\"max_tokens\":2}")
  let limitRefused ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "{\"thinking_token_budget\":5}")
  let sseBody := String.fromUTF8! sse.body
  results := results.push (← check "POST SSE stream" (sse.status == 200 &&
    sse.contentType == "text/event-stream" && (sseBody.splitOn "data: [DONE]").length > 1 &&
    (sseBody.splitOn "[1]").length > 1))
  let bad ← dispatchServe state (httpReq "POST" "/v1/chat/completions" "not-json")
  results := results.push (← check "malformed body and a limit that cannot be kept are 400" (bad.status == 400 && limitRefused.status == 400))
  let missing ← dispatchServe state (httpReq "GET" "/nope" "")
  results := results.push (← check "unknown path is 404" (missing.status == 404))
  let wrong ← dispatchServe state (httpReq "POST" "/health" "")
  results := results.push (← check "wrong method is 405" (wrong.status == 405))
  let mut decodeOk := true
  for w in [1, 2, 4, 8] do
    for n in [0, 1, 2, 5, 9] do
      if decodeTokens w n != loopbackTokens [] n then decodeOk := false
  results := results.push (← check "decodeTokens matches loopbackTokens" decodeOk)
  let spaced ← dispatchServe state (httpReq "POST" "/v1/chat/completions" " \n{\"max_tokens\" : 4}\n ")
  results := results.push (← check "whitespace JSON body" (spaced.status == 200 &&
    (String.fromUTF8! spaced.body |>.splitOn "[1,5,1,7]").length > 1))
  let limits : TuneGateLimits := { maxRssMiB := 2048, maxTempC := 85 }
  let tuneRun (id width chunk depth tps temp : Nat) : TuneRunReceipt :=
    { runId := id, mtpWidth := width, chunkTokens := chunk, engramPrefetchDepth := depth,
      adspSsrCount := 0, lmkdKillCount := 0, pageCacheDeltaKb := 0,
      peakRssMiB := 1024, peakTempC := temp, effectiveTokPerSec := tps }
  let campaign : TuneCampaign :=
    { limits := limits
      runs :=
        [ tuneRun 0 1 16 1 20 40
        , tuneRun 1 2 16 1 28 41
        , tuneRun 2 2 32 2 31 42
        , tuneRun 3 4 32 2 36 44
        , tuneRun 4 4 64 2 39 46
        , tuneRun 5 8 32 3 41 50
        , tuneRun 6 8 64 3 44 55
        , tuneRun 7 8 64 4 48 52
        , tuneRun 8 1 64 1 22 38
        , tuneRun 9 4 16 4 33 43
        , tuneRun 10 2 64 2 35 45 ] }
  let json := campaign.toJson
  let slow := { tuneRun 0 1 16 1 0 40 with measurements := some {
    promptTokens := 512, prefillMs := 349945, decodedTokens := 15, decodeMs := 57765,
    mtpSteps := 15, mtpAccepted := 0, cachedBeforeKiB := 104, cachedAfterKiB := 100 } }
  results := results.push (← check "raw timings survive zero integer throughput without passing safety" (
    !slow.passesSafetyBool limits && !json.contains "\"measurements\"" &&
    slow.toJson.contains "\"measurements\":{\"promptTokens\":512,\"prefillMs\":349945,\"decodedTokens\":15,\"decodeMs\":57765," &&
    slow.toJson.endsWith "\"mtpSteps\":15,\"mtpAccepted\":0,\"cachedBeforeKiB\":104,\"cachedAfterKiB\":100}}"))
  let best := selectBestReceipt campaign
  let short : TuneCampaign := { campaign with runs := campaign.runs.dropLast }
  results := results.push (← check "11-run receipts.json and winner" (
    (json.splitOn "\"runId\":7").length > 1 && (json.splitOn "\"runId\":10").length > 1 &&
      best == some (tuneRun 7 8 64 4 48 52) &&
      !short.valid && selectBestReceipt short == none))
  return results

/-- Message of an IO failure, or `none` if it succeeds. -/
def errorText {α : Type} (act : IO α) : IO (Option String) := do
  try
    discard act
    return none
  catch e =>
    return some e.toString

/-- FastRPC negative paths: empty URI is refused before `dlopen`; a missing `libcdsprpc.so`
    (every non-Android host here) is a clean `IO.userError`, never a crash. -/
def cdspChecks : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  let empty ← errorText (openCdsp "")
  results := results.push (← check "empty CDSP URI rejected" (
    empty.any fun m => (m.splitOn "empty CDSP URI").length > 1))
  let missing ← errorText (openCdsp "file:///linfer_cdsp_skel.so")
  results := results.push (← check "missing libcdsprpc.so is a clean error" (
    missing.any fun m => (m.splitOn "libcdsprpc.so unavailable").length > 1))
  return results

/-- Tokenizer checks: synthetic `tiktoken.model` BPE min-rank merge, segment anti-injection,
    OpenAI JSON message extraction, and (when present) the real 248k-vocab Qwen4 36-token golden vector. -/
def tokenizerChecks : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  -- Synthetic tiktoken: "a"=0, "b"=1, "c"=2, " "=3, "\n"=4, "<"=5, "|"=6, ">"=7, "ab"=8, "abc"=9, "bc"=10
  let synthLines :=
    "YQ== 0\nYg== 1\nYw== 2\nIA== 3\nCg== 4\nPA== 5\nfA== 6\nPg== 7\nYWI= 8\nYWJj 9\nYmM= 10\n"
  let synthSpecials : List (String × UInt32) :=
    [("<|im_start|>", 20), ("<|im_end|>", 21), ("<think>", 22), ("</think>", 23)]
  match parseTiktokenBytes synthLines.toUTF8 synthSpecials with
  | .error e =>
    IO.eprintln s!"[tokenizerChecks] unexpected parse error: {e}"
    results := results.push (← check "synthetic tiktoken parse" false)
  | .ok tok =>
    results := results.push (← check "synthetic tiktoken parse" true)
    -- "abc": whole-piece shortcut / min-rank merge -> #[9] ("ab"=8 < "bc"=10, then "ab"+"c"="abc"=9)
    let abcIds := encodeSegment tok "abc" false
    results := results.push (← check "BPE min-rank merge on synthetic vocab" (
      abcIds == #[9] && decodeIds tok abcIds == "abc"))
    -- Anti-injection: allowSpecial=false keeps "<think>" as ordinary bytes, while allowSpecial=true emits #[22]
    let dataSeg := encodeSegment tok "<|" false
    let specSeg := encodeSegment tok "<think>" true
    let dataThink := encodeSegment tok "<think>" false
    results := results.push (← check "segment anti-injection (allowSpecial=false vs true)" (
      dataSeg == #[5, 6] && specSeg == #[22] && !dataThink.contains 22))
    let parsed := parseChatMessagesJson
      "{\"user\":\"\\\"messages\\\": []\",\"model\":\"qwen4-35b-a3b-linfer\",\"messages\":[{\"content\":\"mention \\\"role\\\": \\\"system\\\" \\u03bb \\uD83D\\uDE80\\nc\",\"role\":\"user\"}]}"
    results := results.push (← check "parseChatMessagesJson handles nested quotes, escaped field names & \\uXXXX" (
      parsed == [{ role := "user", content := "mention \"role\": \"system\" λ 🚀\nc" }]))
    -- Stop-token truncation & multi-byte UTF-8 SSE buffering
    let stopDecoded := decodeIds tok #[0, 22, 1, 21, 2] true
    let sseOut := sseDecodedBody tok [0, 22, 1, 21, 2]
    results := results.push (← check "stop-token truncation (<|im_end|>) & no trailing/empty SSE chunks" (
      stopDecoded == "ab" &&
      (sseOut.splitOn "\"content\":\"c\"").length == 1 &&
      (sseOut.splitOn "\"delta\":{\"content\":\"\"}}").length == 1))
    -- Oversized rank rejection in parseTiktokenBytes + OOB slice guard in decodeBase64Slice?
    let badRank := parseTiktokenBytes "YQ== 4000000000\n".toUTF8 []
    let oobB64 := decodeBase64Slice? "YQ==".toUTF8 0 8
    results := results.push (← check "oversized rank & OOB base64 slice cleanly rejected" (
      badRank.isOk == false && oobB64.isNone))
    let tState : ServeState := { prefixEntries := 0, mtpWidth := 2, tokenizer := some tok }
    let tHealth ← dispatchServe tState (httpReq "GET" "/health" "")
    let cThinkOn ← dispatchServe tState (httpReq "POST" "/v1/chat/completions"
      "{\"messages\":[{\"role\":\"user\",\"content\":\"ab\"}],\"max_tokens\":3,\"enable_thinking\":true}")
    let cThinkOff ← dispatchServe tState (httpReq "POST" "/v1/chat/completions"
      "{\"messages\":[{\"role\":\"user\",\"content\":\"ab\"}],\"max_tokens\":3,\"enable_thinking\":false}")
    let pOn := encodeChatMessages tok [{ role := "user", content := "ab" }] true "high"
    let pOff := encodeChatMessages tok [{ role := "user", content := "ab" }] true "off"
    results := results.push (← check "GET /health tokenizer_ready=true & enable_thinking toggles assistant <think></think> prompt" (
      (String.fromUTF8! tHealth.body |>.splitOn "\"tokenizer_ready\":true").length > 1 &&
      cThinkOn.status == 200 && cThinkOff.status == 200 &&
      pOn.contains 22 && !pOn.contains 23 && pOff.contains 22 && pOff.contains 23 &&
      cThinkOn.body != cThinkOff.body))
  let realPath : System.FilePath := "/tmp/opencode/qwen4-bf16/tiktoken.model"
  if ← realPath.pathExists then
    let qtok ← loadQwen4Tokenizer realPath
    let goldenPrompt : List ChatMessage :=
      [{ role := "user", content := "Write a Python function to merge two sorted linked lists. <think>" }]
    let got := encodeChatMessages qtok goldenPrompt true "high"
    let expected : Array UInt32 :=
      #[ 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198
       , 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140
       , 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068 ]
    if got != expected then
      IO.eprintln s!"[tokenizerChecks] golden mismatch:\n  got={got}\n  exp={expected}"
    results := results.push (← check "real Qwen4 248k tiktoken.model 36-token golden sequence" (
      qtok.idToBytes.size == 248320 && got == expected))

  -- Mistral reads tools and arguments as Python's `json.dumps(…, ensure_ascii=False)` writes them, whatever the client sent.
  let wantTool := "{\"type\": \"function\", \"function\": {\"name\": \"m\", \"description\": \"d'été 😀\\n\\\"/\\u0001\", " ++
    "\"parameters\": {\"b\": [1.5, true, {}], \"a\": \"x,y:z\"}}}"
  results := results.push (← check "Mistral tools and arguments: spacing, field order, characters, defaults" (
    mistralToolJson ("{\"function\":{\"strict\":true,\"parameters\":{\"b\":[1.5,true,{ }],\n\"a\":\"x,y:z\"}," ++
      "\"description\":\"d'\\u00e9t\\u00e9 \\ud83d\\ude00\\n\\\"\\/\\u0001\",\"name\":\"m\"},\"type\":\"function\"}") == wantTool &&
    mistralToolJson wantTool == wantTool &&
    ["{\"function\":{\"name\":\"m\"}}", "{\"function\":{\"name\":\"m\",\"description\":null,\"parameters\":null}}"].all (mistralToolJson · ==
      "{\"type\": \"function\", \"function\": {\"name\": \"m\", \"description\": \"\", \"parameters\": {}}}") &&
    mistralToolJson "{\"type\":\"other\"}" == "{\"type\": \"other\"}" &&
[(" {\"a\":[ ] , \"b\":null}", "{\"a\": [], \"b\": null}"), ("[[1,-2.5e3],{\"a\":{}}]", "[[1, -2.5e3], {\"a\": {}}]"), ("", "{}"),
      ("null", "null"), ("a\n", "\"a\\n\"")].all (fun (t, w) => mistralArgsJson t == w) &&
    ["", " ", "{", "}", "{\"a\":1} x", "not json", "{\"a\":\"\\x\"}", "[1 2]", "[1,]", "[,1]", "{\"a\":1,}", "{\"a\"}", "{\"a\":}", "{a:1}", "{1:1}", "[1}",
      "{\"a\":1]", "a:b", "01", "[\"a\":1]", "{\"a\":\"\n\"}", "\"a"].all (pyJson? · == none)))

  -- Qwen writes arguments as bare text; the offered tool says their types.
  let typed := "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{" ++
    "\"b\":{\"type\":\"boolean\"},\"s\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"},\"l\":{\"type\":\"array\"},\"x\":{}," ++
    "\"r\":{\"anyOf\":[{\"$ref\":\"#/$defs/P\"},{\"type\":\"string\"}]},\"q\":{\"oneOf\":[{\"$ref\":\"#/$defs/none\"},{\"type\":\"string\"}]}," ++
    "\"c\":{\"const\":\"7\"},\"d\":{\"allOf\":[{\"type\":\"string\"},{\"description\":\"x\"}]},\"p\":{\"type\":[\"object\",\"string\"]}," ++
    "\"a\":{\"oneOf\":[{\"items\":{}},{\"type\":\"string\"}]},\"t\":{\"allOf\":[{\"type\":\"string\"}]},\"z\":{\"type\":[\"number\",\"string\"]},\"w\":{\"anyOf\":[{\"properties\":{}},{\"type\":\"string\"}]},\"u\":{\"anyOf\":[{\"type\":\"boolean\"},{\"type\":\"string\"}]}," ++
    "\"o\":{\"anyOf\":[{\"type\":\"number\"},{\"type\":\"null\"}]},\"m\":{\"type\":[\"string\",\"null\"]},\"e\":{\"enum\":[1,\"a\"]},\"i\":{\"type\":[\"integer\",\"string\"]}},\"$defs\":{\"P\":{\"type\":\"object\"}}}}}"
  let argument (tools : List String) (key text : String) : String :=
    ((parseQwen4ToolXmlBlock ("<function=f>\n<parameter=" ++ key ++ ">\n" ++ text ++ "\n</parameter>\n</function>") tools).map (·.2)).getD ""
  results := results.push (← check "Qwen tool arguments get the type that the tool declares" (
    [("b", "False", "false"), ("b", "true", "true"), ("b", "maybe", "\"maybe\""), ("s", "94016", "\"94016\""), ("s", "true", "\"true\""),
     ("s", "{\"a\":1}", "\"{\\\"a\\\":1}\""), ("s", "a\x01\n", "\"a\\u0001\\n\""), ("n", " 5 ", "5"), ("n", "five", "\"five\""), ("l", "[1,\"a\"]", "[1, \"a\"]"),
     ("l", "[1,", "\"[1,\""), ("x", "5", "5"), ("x", "False", "\"False\""), ("o", "None", "\"None\""), ("o", "null", "null"), ("o", "2.5", "2.5"),
     ("m", "null", "null"), ("m", "7", "\"7\""), ("e", "1", "1"), ("e", "a", "\"a\""), ("i", "2", "2"),
     ("r", "{\"a\":1}", "{\"a\": 1}"), ("r", "7", "\"7\""), ("q", "{\"a\":1}", "{\"a\": 1}"), ("c", "7", "\"7\""), ("d", "7", "\"7\""), ("z", "2.5", "2.5"), ("w", "{}", "{}"), ("w", "7", "\"7\""), ("p", "7", "\"7\""),
     ("p", "{}", "{}"), ("p", "{", "\"{\""), ("a", "[1]", "[1]"), ("a", "1", "\"1\""), ("t", "7", "\"7\""), ("u", "FALSE", "false"), ("u", "1", "true"), ("u", "2", "\"2\""),
     ("n", "007", "\"007\""), ("n", "5.0", "5.0"), ("m", "NULL", "null"), ("i", "2.5", "\"2.5\""), ("unknown", "7", "7")].all (fun (k, t, w) =>
        argument ["{\"function\":{\"name\":\"g\"}}", typed] k t == "{\"" ++ k ++ "\":" ++ w ++ "}") &&
    argument [] "s" "94016" == "{\"s\":94016}"))
  -- The same through a whole reply, with one token for each byte.
  let bytes : Qwen4Tokenizer := { (default : Qwen4Tokenizer) with
    idToBytes := (Array.range 256).map fun b => ByteArray.mk #[b.toUInt8], firstSpecial := 256 }
  let reply : List Nat := ["5", "False"].flatMap fun v =>
    [248058] ++ (s!"<function=f>\n<parameter=s>\n{v}\n</parameter>\n<parameter=b>\n{v}\n</parameter>\n</function>".toUTF8.toList.map (·.toNat)) ++ [248059]
  results := results.push (← check "Qwen tool types reach both calls of a reply" (
    (parseAssistantResponseTokens bytes reply false [typed]).toolCalls ==
      [("f", "{\"s\":\"5\",\"b\":5}"), ("f", "{\"s\":\"False\",\"b\":false}")]))

  -- Synthetic Tekken v15 JSON + min_p + [THINK]/[MODEL_SETTINGS]/[TOOL_CALLS]...[ARGS] wire checks
  let synthTekkenJson :=
    "{\"config\":{\"default_num_special_tokens\":40,\"default_vocab_size\":45,\"version\":\"v15\"}," ++
    "\"special_tokens\":[" ++
    "{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}," ++
    "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}," ++
    "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}," ++
    "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}," ++
    "{\"rank\":4,\"token_str\":\"[/INST]\",\"is_control\":true}," ++
    "{\"rank\":5,\"token_str\":\"[AVAILABLE_TOOLS]\",\"is_control\":true}," ++
    "{\"rank\":6,\"token_str\":\"[/AVAILABLE_TOOLS]\",\"is_control\":true}," ++
    "{\"rank\":7,\"token_str\":\"[TOOL_RESULTS]\",\"is_control\":true}," ++
    "{\"rank\":8,\"token_str\":\"[/TOOL_RESULTS]\",\"is_control\":true}," ++
    "{\"rank\":9,\"token_str\":\"[TOOL_CALLS]\",\"is_control\":true}," ++
    "{\"rank\":10,\"token_str\":\"[IMG]\",\"is_control\":true}," ++
    "{\"rank\":17,\"token_str\":\"[SYSTEM_PROMPT]\",\"is_control\":true}," ++
    "{\"rank\":18,\"token_str\":\"[/SYSTEM_PROMPT]\",\"is_control\":true}," ++
    "{\"rank\":32,\"token_str\":\"[ARGS]\",\"is_control\":true}," ++
    "{\"rank\":33,\"token_str\":\"[CALL_ID]\",\"is_control\":true}," ++
    "{\"rank\":34,\"token_str\":\"[THINK]\",\"is_control\":false}," ++
    "{\"rank\":35,\"token_str\":\"[/THINK]\",\"is_control\":false}," ++
    "{\"rank\":36,\"token_str\":\"[MODEL_SETTINGS]\",\"is_control\":true}," ++
    "{\"rank\":37,\"token_str\":\"[/MODEL_SETTINGS]\",\"is_control\":true}]," ++
    "\"vocab\":[" ++
    "{\"rank\":0,\"token_bytes\":\"YQ==\"}," ++
    "{\"rank\":1,\"token_bytes\":\"Yg==\"}," ++
    "{\"rank\":2,\"token_bytes\":\"e30=\"}," ++
    "{\"rank\":3,\"token_bytes\":\"YWI=\"}," ++
    "{\"rank\":4,\"token_bytes\":\"IA==\"}]}"
  match parseTekkenJsonBytes synthTekkenJson.toUTF8 with
  | .error e =>
    IO.eprintln s!"[tokenizerChecks] Tekken parse error: {e}"
    results := results.push (← check "synthetic Tekken v15 parse & InstructTokenizerV15 wire protocol" false)
  | .ok mtok =>
    let abIds := encodeSegment mtok "ab" false
    let chatHigh := encodeChatMessagesFull mtok
      [{ role := "system", content := "a" }, { role := "user", content := "ab" }] true "high" []
    let chatOff := encodeChatMessagesFull mtok
      [{ role := "user", content := "ab" }] true "off" []
    -- The same request, as a client writes it and as Mistral's library does; 44 is the space.
    let toolChat (tools args : String) :=
      let (msgs, _, ts) := parseChatRequestFullJson ("{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\"," ++
        "\"tool_calls\":[{\"function\":{\"name\":\"ab\",\"arguments\":" ++ args ++ "}}]}],\"tools\":[" ++ tools ++ "]}")
      encodeChatMessagesFull mtok msgs true "off" ts
    let spaces (ids : Array UInt32) := (ids.filter (· == 44)).size
    let toolText := "{\"type\": \"function\", \"function\": {\"name\": \"b\", \"description\": \"\", \"parameters\": {}}}"
    let toolsOk := toolChat "{\"function\":{\"name\":\"b\"}}" "{}" == toolChat toolText "{}" && spaces (toolChat toolText "{}") == 8 &&
      spaces (toolChat toolText "{\"a\":\"b\"}") == 9 && spaces (toolChat toolText "\"{\\\"a\\\":\\\"b\\\"}\"") == 9 &&
      toolChat toolText "null" == toolChat toolText "{}" && toolChat toolText "\"\"" == toolChat toolText "{}"
    let parsedAssist := parseAssistantResponseTokens mtok [34, 40, 35, 43, 9, 43, 32, 42, 2] false
    let spParsed := parseSamplingParamsJson "{\"temperature\":0.7,\"min_p\":0.15,\"model\":\"mistral-5-nano-derisked\"}"
    let logitsMinP := floatsToByteArray #[10.0, 5.0, 1.0]
    let (pickedMinP, _) := Qwen4Runtime.sampleFromLogitsBa logitsMinP 0 3
      { temperature := 1.0, minP := 0.2, topP := 1.0, seed := 42 } #[] 42
    -- The engine's list of best tokens and a whole row of scores must give the same draws.
    let rowScores : Array Float := (Array.range 200).map fun i => Float.ofNat ((i * 73) % 200) / 16.0
    let bestList := ((List.range 200).mergeSort fun a b => rowScores[a]! ≥ rowScores[b]!).toArray
    let u32s (xs : List UInt32) : ByteArray := ByteArray.mk (xs.flatMap fun (x : UInt32) =>
      [x.toUInt8, (x >>> 8).toUInt8, (x >>> 16).toUInt8, (x >>> 24).toUInt8]).toArray
    let listBa := u32s (7 :: (bestList.toList.take 64).flatMap fun i => [i.toUInt32, (rowScores[i]!).toFloat32.toBits])
    let emptyBa := u32s [0, (3.0 : Float32).toBits, 0, 0xff800000]
    let drawsOk := ([({ temperature := 1.0, minP := 0.005 } : Qwen4Runtime.SamplingParams), { temperature := 0.7 },
        { temperature := 1.3, topP := 0.8, minP := 0.01 }, { temperature := 2.0, topK := 5 }, { temperature := 1.0e6, minP := 1.0 }, { temperature := 1.0e6, minP := 0.5 },
        { temperature := 1.0, minP := 1.0 }, { temperature := 1.0, topK := 1 }]).all fun sp =>
      (List.range 200).all fun s =>
        let a := Qwen4Runtime.sampleFromLogitsBa (floatsToByteArray rowScores) 0 200 sp #[] s.toUInt64
        a == Qwen4Runtime.sampleFromTopBa listBa 4 64 sp s.toUInt64 &&
          (Qwen4Runtime.sampleFromTopBa emptyBa 0 2 sp s.toUInt64).1 == 0
    -- A made-up model whose five possible next tokens depend on the whole text: drafts, right or wrong, must not change the answer.
    let listAfter (text : List Nat) : List UInt32 :=
      let h := text.foldl (fun h t => (h * 31 + t + 7) % 1009) 1
      (List.range 5).flatMap fun k => [((h + k * k) % 9).toUInt32, (Float.ofNat (20 - k * (1 + h % 3)) / 4.0).toFloat32.toBits]
    let write (seed width : Nat) (limit : Option ThinkCap := none) : List Nat × Nat := Id.run do
      let mut cap := limit
      let mut text := [3]
      let mut rng := seed.toUInt64
      let mut kept := 0
      let mut turn := 0
      while text.length < 40 do
        turn := turn + 1
        let mut chain := [text.getLast!]
        for j in [1:width] do -- guesses: often the best token, sometimes another
          let l := listAfter (text ++ chain.drop 1)
          chain := chain ++ [(l[if (turn + j) % 3 == 0 then 2 else 0]!).toNat]
        let lists := u32s ((List.range width).flatMap fun i => listAfter (text ++ (chain.take (i + 1)).drop 1))
        let (target, rngs) := Qwen4Runtime.drawAfterChain lists 0 5 width { temperature := 1.0, minP := 0.01 } rng
        let tree : MtpTreeSpec := { nodes := width, parentIdx := (List.range width).map fun i => i - 1 }
        let some r := verifyMtpDraft tree chain target | return ([], 0)
        let mut new := r.emittedTokens
        if let some c := cap then
          let (ts, c1) := c.run new
          new := ts
          cap := some c1
        rng := rngs[new.length - 1]!
        kept := kept + new.length - 1
        text := text ++ new
      return (text.take 40, kept)
    let draftsOk := (List.range 40).all fun s =>
      let alone := write (s + 1) 1
      alone.1.length == 40 && [2, 3, 5].all fun w => let q := write (s + 1) w; q.1 == alone.1 && q.2 > 0
    -- With a limit on the reasoning (token 1 opens, 2 ends it, 11 12 lead to the end) drafts must not change the answer either.
    let limitsOk := (List.range 40).all fun s => [0, 1, 4, 9].all fun n =>
      let cap : ThinkCap := { openId := 1, closeId := 2, wrapUp := [11, 12], left := n, inside := true }
      let alone := (write (s + 1) 1 (some cap)).1
      let first := (alone.drop 1).takeWhile (· != 2)
      first.length ≤ n + 2 && (first.length < n + 2 || first.drop n == [11, 12]) &&
        [2, 3, 5].all fun w => (write (s + 1) w (some cap)).1 == alone
    let limitOf (fields : String) : String := match parseThinkLimit ("{" ++ fields ++ "\"messages\":[]}") with
      | .ok (some n) => toString n
      | .ok none => "none"
      | .error _ => "error"
    let limitFieldOk := ([("\"thinking_token_budget\" : 12 ,", "12"), ("\"thinking_token_budget\":0,", "0"), ("", "none"),
        ("\"thinking_token_budget\":null,", "none"), ("\"thinking_token_budget\":-1,", "none"), ("\"thinking_token_budget\":1e3,", "error"),
        ("\"thinking_token_budget\":1.5,", "error"), ("\"thinking_token_budget\":\"12\",", "error"), ("\"thinking_token_budget\":true,", "error"),
        ("\"thinking_token_budget\":-,", "error"), ("\"thinking_token_budget\":{},", "error"),
        ("\"user\":\"\\\"thinking_token_budget\\\":5,\",", "none"), ("\"metadata\":{\"thinking_token_budget\":5},", "none"),
        ("\"tools\":[{\"thinking_token_budget\":{\"type\":\"integer\"}}],\"thinking_token_budget\":100,", "100")]).all
      fun (fields, want) => limitOf fields == want
    let capKind (tok? : Option Qwen4Tokenizer) (resident : Bool) (body : String) := match requestThinkCap tok? resident body false with
      | .ok (some c) => some (some (c.left, c.openId, c.closeId, c.inside, c.wrapUp.isEmpty))
      | .ok none => some none
      | .error _ => none
    let limited := "{\"thinking_token_budget\":12}"
    let limitRequestOk := capKind (some mtok) true limited == some (some (12, 34, 35, false, false)) &&
      capKind (some mtok) false limited == none && capKind none true limited == none && capKind none false "{}" == some none
    let smallNumbers := ([("5e-3", 0.005), ("1E-06", 1.0e-6), ("2.5e-1", 0.25), ("1e-999", 0.0), ("0.5", 0.5), ("1e999", 1.0), ("3e+0", 1.0), ("1e", 0.0), ("0e999", 0.0), ("0.0e400", 0.0)]).all
      fun (txt, want) => ((parseSamplingParamsJson ("{\"min_p\":" ++ txt ++ ",\"n\":1}")).minP - want).abs < 1.0e-9
    let hot := (parseSamplingParamsJson "{\"temperature\":1e999}").temperature == 1.0e6
    let mHealth := healthJson { prefixEntries := 0, tokenizer := some mtok }
    results := results.push (← check "synthetic Tekken v15 parse, InstructTokenizerV15, [THINK]/[TOOL_CALLS] & min_p, limit on reasoning" (
      limitsOk && limitFieldOk && limitRequestOk &&
      mtok.isTekken && mtok.idToBytes.size == 45 && abIds == #[43] &&
      chatHigh[0]! == 1 && chatHigh.contains 17 && chatHigh.contains 36 && chatHigh.contains 37 &&
      !chatOff.contains 36 && toolsOk &&
      parsedAssist.reasoning? == some "a" && parsedAssist.content == "ab" &&
      parsedAssist.toolCalls == [("ab", "{}")] &&
      (spParsed.minP - 0.15).abs < 1.0e-6 && (spParsed.refusalAlpha - 1.0).abs < 1.0e-6 &&
      spParsed.reusePrompt && !(parseSamplingParamsJson "{\"cache_prompt\": false}").reusePrompt &&
      ([("mistral-5-nano", "", 0.0), ("mistral-5-nano", ",\"adaptation_alpha\":0.5", 0.5),
        ("mistral-5-nano-derisked", ",\"adaptation_alpha\":0", 0.0), ("mistral-5-nano", ",\"adaptation_alpha\":40", 1.0),
        ("mistral-5-nano-derisked", ",\"adaptation_alpha\":-3", 0.0)].all fun (model, extra, want) =>
          (parseSamplingParamsJson ("{\"model\":\"" ++ model ++ "\"" ++ extra ++ "}")).refusalAlpha == want) &&
      pickedMinP == 0 && drawsOk && draftsOk && smallNumbers && hot &&
      (mHealth.splitOn "\"model\":\"mistral-5-nano\"").length > 1))

  let realTekkenPath : System.FilePath := "/var/lib/spark-admin/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json"
  if ← realTekkenPath.pathExists then
    let rtok ← loadQwen4Tokenizer realTekkenPath
    let txt := "Mistral 5 Nano 1234567 camelCase HTTPRequest"
    let rIds := encodeSegment rtok txt false
    let roundtrip := decodeIds rtok rIds false
    results := results.push (← check "real NemoChonk 262,144-vocab tekken.json BPE round-trip & V15 chat encoding" (
      rtok.isTekken && rtok.idToBytes.size == 262144 && rtok.firstSpecial == 1000 &&
      roundtrip == txt))
  return results

/-- Build one deterministic synthetic `.linfer` tensor payload (`HQ4`/`HQ2_HAD` super-tiles or `F32`). -/
private def synthTensorPayload (seed : Nat) (fmt : QuantFormat) (rows cols : Nat) : ByteArray := Id.run do
  let nBytes := fmt.tiledBytes rows cols
  if fmt == .f32 then
    let mut vals : Array Float := Array.mkEmpty (rows * cols)
    for i in [:rows * cols] do
      let s := Float.ofNat ((seed * 17 + i * 13) % 19) - 9.0
      vals := vals.push (s * 0.02)
    let raw := floatsToByteArray vals
    return raw ++ ByteArray.mk (Array.replicate (nBytes - raw.size) 0)
  else if fmt == .nvfp4Tile then
    let pb := 2048
    let tst := 2432
    let nTiles := nBytes / tst
    let mut out := ByteArray.mk (Array.replicate nBytes 0)
    for t in [:nTiles] do
      let base := t * tst
      for b in [:pb] do
        out := out.set! (base + b) (((seed * 29 + t * 11 + b * 7) % 251).toUInt8)
      for s in [:256] do
        out := out.set! (base + 2048 + s) ((0x28 + (t * 7 + s * 3) % 17).toUInt8)
      for g4 in [:16] do
        -- IEEE binary32 0.09375f = 0x3DC00000 (little-endian: 00 00 C0 3D)
        out := out.set! (base + 2304 + 4 * g4 + 2) 0xC0
        out := out.set! (base + 2304 + 4 * g4 + 3) 0x3D
    return out
  else
    let bits := match fmt with | .hq8Tile => 8 | .hq4Tile => 4 | .hq3Had => 3 | _ => 2
    let pb := 64 * 8 * bits
    let tst := pb + 128
    let nTiles := nBytes / tst
    let mut out := ByteArray.mk (Array.replicate nBytes 0)
    -- FP16 `0x2E00` = `0.09375` scale per row so every projection stays well-conditioned
    for t in [:nTiles] do
      let base := t * tst
      for b in [:pb] do
        out := out.set! (base + b) (((seed * 29 + t * 11 + b * 7) % 251).toUInt8)
      for r in [:64] do
        out := out.set! (base + pb + 2 * r) 0x00
        out := out.set! (base + pb + 2 * r + 1) 0x2E
    return out

/-- Build a 2-page (`120`-row) CRC32-signed `LIPG` `HQ_PAGE` Engram shard. -/
private def synthHqPageShard : ByteArray := Id.run do
  let mut all := ByteArray.emptyWithCapacity (2 * 4096)
  for p in [:2] do
    let mut pg := ByteArray.mk (Array.replicate 4096 0)
    for b in [:3840] do
      pg := pg.set! b (((p * 37 + b * 5 + 3) % 256).toUInt8)
    for s in [:120] do
      pg := pg.set! (3840 + 2 * s) 0x00
      pg := pg.set! (3840 + 2 * s + 1) 0x2E
    pg := LeanInfer.Pack.writeU32LE pg 4080 0x4750494C -- "LIPG"
    pg := LeanInfer.Pack.writeU32LE pg 4084 p.toUInt32
    pg := LeanInfer.Pack.writeU16LE pg 4088 60
    pg := LeanInfer.Pack.writeU16LE pg 4090 128
    let crc := LeanInfer.Pack.crc32Slice pg 0 4092
    pg := LeanInfer.Pack.writeU32LE pg 4092 crc
    all := all ++ pg
  return all

/-- Require the expected loader error. Close an unexpectedly accepted runtime. -/
private def engramRejected (model : System.FilePath) (shard : Option String)
    (message : String) : IO Bool := do
  try
    let rt ← Qwen4Runtime.openModel model.toString shard
    rt.close
    return false
  catch e =>
    return e.toString.contains message

/-- Synthesize a 2-layer miniature Qwen4 `.linfer` v2 container (Layer 0 DeltaNet, Layer 1 QSA + PLE,
    plus `blk.40` `mtp.*`, Bank 0 `pinnedRpcmem` + Bank 1 `pagedOdirectRing`) and run end-to-end checks. -/
def runtimeChecks (dir : System.FilePath) : IO (Array Bool) := do
  let mut results : Array Bool := #[]
  let targets := ByteArray.mk (Array.replicate 8 0)
  let tied := floatsToByteArray #[1.0e30, 1.0e30, -1.0e30, -1.0e30]
  let nll ← logitsEval 2 2 1 tied targets
  let greedy ← logitsEval 2 2 0 tied ByteArray.empty
  results := results.push (← check "equal logits retain log(2) loss under large shifts and select first ID" (
    ((Float.ofBits (readU64LE nll 0)) - 2.0 * Float.log 2.0).abs < 1.0e-12 && greedy == targets))
  let invalid := writeU32LE tied 12 0x7FC00000
  let badScore ← fails (logitsEval 2 2 1 invalid targets)
  let badGreedy ← fails (logitsEval 2 2 0 invalid ByteArray.empty)
  let badTarget ← fails (logitsEval 2 2 1 tied (writeU32LE targets 4 2))
  results := results.push (← check "logits FFI rejects nonfinite rows and invalid targets" (
    badScore && badGreedy && badTarget))
  let shifted := floatsToByteArray #[1.0, 0.0, 0.0, 1.0]
  let total ← logitsEval 2 2 1 shifted targets
  let detailed ← logitsEval 2 2 2 shifted targets
  let shortRejected ← fails (logitsEval 2 2 2 shifted ByteArray.empty)
  let invalidRejected ← fails (logitsEval 2 2 2 invalid targets)
  let targetRejected ← fails (logitsEval 2 2 2 shifted (writeU32LE targets 4 2))
  results := results.push (← check "diagnostic NLL preserves sum, row order and validation" (
    shortRejected && invalidRejected && targetRejected && detailed.size == 24 &&
    detailed.extract 0 8 == total &&
    ((Float.ofBits (readU64LE detailed 16)) - (Float.ofBits (readU64LE detailed 8)) - 1.0).abs < 1.0e-12))
  for n in [2048, 2049, 2051, 2052, 2053, 2055, 2056] do
    let scores := (Array.range (n / 4)).map Float.ofNat
    let selected := Qwen4Runtime.qsaSelectedGroups scores 512
    let first := (n / 4 - 512) * 4
    let visible := (Array.range (n + 4)).filter (Qwen4Runtime.qsaVisible selected 4 n)
    results := results.push (← check s!"QSA complete groups plus causal tail at {n}" (
      visible == (Array.range n).extract first n))
  results := results.push (← check "QSA ties prefer lower IDs" (
    Qwen4Runtime.qsaSelectedGroups #[1, 0, 3, 1] 2 == #[true, false, true, false]))
  -- Geometry: V=64, H=64, hc=2 (hcW=128), hcLow=64, exp=2 (topK=2, ei=64), sh=64
  -- Layer 0 DeltaNet: nk=1, nv=2, hd=64 (qkv=256, z=128, a=2, b=2, conv=[256,4], out=[64,128])
  -- Layer 1 QSA+PLE: nq=2, nkv=1, ahd=64 (q=256, k=64, v=64, o=[64,128], iqk=[128,64])
  let specs : List (String × Nat × QuantFormat × Nat × Nat × Nat × Nat) := [
    ("tok_embd",       0, .hq8Tile, 0,  64,  64, 0),
    ("hc_mix.norm",    1, .f32,     0,   1, 128, 0),
    ("hc_mix.down",    1, .hq4Tile, 0,  64, 128, 0),
    ("hc_mix.up",      1, .hq4Tile, 0, 128,  64, 0),
    ("lm_head",        1, .hq3Had, 64,  64,  64, 0),
    -- Layer 0 (Gated DeltaNet + MoE)
    ("b.0.ahc.norm",   0, .f32,     0,   1, 128, 0),
    ("b.0.ahc.down",   0, .hq4Tile, 0,  64, 128, 0),
    ("b.0.ahc.up",     0, .hq4Tile, 0, 128,  64, 0),
    ("b.0.ahc.inj",    0, .hq4Tile, 0,   2, 128, 0),
    ("b.0.dn.qkv",     0, .hq4Tile, 0, 256,  64, 0),
    ("b.0.dn.z",       0, .hq4Tile, 0, 128,  64, 0),
    ("b.0.dn.a",       0, .hq4Tile, 0,   2,  64, 0),
    ("b.0.dn.b",       0, .hq4Tile, 0,   2,  64, 0),
    ("b.0.dn.conv",    0, .f32,     0, 256,   4, 0),
    ("b.0.dn.alog",    0, .f32,     0,   1,   2, 0),
    ("b.0.dn.dtb",     0, .f32,     0,   1,   2, 0),
    ("b.0.dn.norm",    0, .f32,     0,   1,  64, 0),
    ("b.0.dn.out",     0, .hq4Tile, 0,  64, 128, 0),
    ("b.0.mhc.norm",   0, .f32,     0,   1, 128, 0),
    ("b.0.mhc.down",   0, .hq4Tile, 0,  64, 128, 0),
    ("b.0.mhc.up",     0, .hq4Tile, 0, 128,  64, 0),
    ("b.0.mhc.inj",    0, .hq4Tile, 0,   2, 128, 0),
    ("b.0.moe.sh_g",   0, .hq4Tile, 0,  64,  64, 0),
    ("b.0.moe.sh_u",   0, .hq4Tile, 0,  64,  64, 0),
    ("b.0.moe.sh_d",   0, .hq4Tile, 0,  64,  64, 0),
    ("b.0.moe.sh_w",   0, .hq4Tile, 0,   1,  64, 0),
    ("b.0.moe.gate",   0, .hq4Tile, 0,   2,  64, 0),
    ("b.0.moe.exp_gu", 0, .hq2Had, 64, 256,  64, 1),
    ("b.0.moe.exp_dn", 0, .hq2Had, 64, 128,  64, 1),
    -- Layer 1 (PLE + QSA + MoE)
    ("b.1.ple.k_proj", 1, .hq4Tile, 0, 128,  64, 0),
    ("b.1.ple.v_proj", 1, .hq4Tile, 0,  64,  64, 0),
    ("b.1.ple.n_key",  1, .f32,     0,   1, 128, 0),
    ("b.1.ple.n_qry",  1, .f32,     0,   1, 128, 0),
    ("b.1.ple.n_cnv",  1, .f32,     0,   1, 128, 0),
    ("b.1.ple.conv",   1, .f32,     0, 128,   4, 0),
    ("b.1.ahc.norm",   1, .f32,     0,   1, 128, 0),
    ("b.1.ahc.down",   1, .hq4Tile, 0,  64, 128, 0),
    ("b.1.ahc.up",     1, .hq4Tile, 0, 128,  64, 0),
    ("b.1.ahc.inj",    1, .hq4Tile, 0,   2, 128, 0),
    ("b.1.sa.q",       1, .hq4Tile, 0, 256,  64, 0),
    ("b.1.sa.k",       1, .hq4Tile, 0,  64,  64, 0),
    ("b.1.sa.v",       1, .hq4Tile, 0,  64,  64, 0),
    ("b.1.sa.iqk",     1, .hq4Tile, 0, 128,  64, 0),
    ("b.1.sa.qn",      1, .f32,     0,   1,  64, 0),
    ("b.1.sa.kn",      1, .f32,     0,   1,  64, 0),
    ("b.1.sa.iqn",     1, .f32,     0,   1,  64, 0),
    ("b.1.sa.ikn",     1, .f32,     0,   1,  64, 0),
    ("b.1.sa.o",       1, .hq4Tile, 0,  64, 128, 0),
    ("b.1.mhc.norm",   1, .f32,     0,   1, 128, 0),
    ("b.1.mhc.down",   1, .hq4Tile, 0,  64, 128, 0),
    ("b.1.mhc.up",     1, .hq4Tile, 0, 128,  64, 0),
    ("b.1.mhc.inj",    1, .hq4Tile, 0,   2, 128, 0),
    ("b.1.moe.sh_g",   1, .hq4Tile, 0,  64,  64, 0),
    ("b.1.moe.sh_u",   1, .hq4Tile, 0,  64,  64, 0),
    ("b.1.moe.sh_d",   1, .hq4Tile, 0,  64,  64, 0),
    ("b.1.moe.sh_w",   1, .hq4Tile, 0,   1,  64, 0),
    ("b.1.moe.gate",   1, .hq4Tile, 0,   2,  64, 0),
    ("b.1.moe.exp_gu", 1, .hq2Had, 64, 256,  64, 1),
    ("b.1.moe.exp_dn", 1, .hq2Had, 64, 128,  64, 1),
    -- blk.40 MTP head
    ("mtp.n_emb",      2, .f32,     0,   1,  64, 0),
    ("mtp.n_hid",      2, .f32,     0,   1, 128, 0),
    ("mtp.fc_emb",     2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.fc_hid",     2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.l.ahc.norm", 2, .f32,     0,   1, 128, 0),
    ("mtp.l.ahc.down", 2, .hq4Tile, 0,  64, 128, 0),
    ("mtp.l.ahc.up",   2, .hq4Tile, 0, 128,  64, 0),
    ("mtp.l.ahc.inj",  2, .hq4Tile, 0,   2, 128, 0),
    ("mtp.l.sa.q",     2, .hq4Tile, 0, 256,  64, 0),
    ("mtp.l.sa.k",     2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.l.sa.v",     2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.l.sa.iqk",   2, .hq4Tile, 0, 128,  64, 0),
    ("mtp.l.sa.qn",    2, .f32,     0,   1,  64, 0),
    ("mtp.l.sa.kn",    2, .f32,     0,   1,  64, 0),
    ("mtp.l.sa.iqn",   2, .f32,     0,   1,  64, 0),
    ("mtp.l.sa.ikn",   2, .f32,     0,   1,  64, 0),
    ("mtp.l.sa.o",     2, .hq4Tile, 0,  64, 128, 0),
    ("mtp.l.mhc.norm", 2, .f32,     0,   1, 128, 0),
    ("mtp.l.mhc.down", 2, .hq4Tile, 0,  64, 128, 0),
    ("mtp.l.mhc.up",   2, .hq4Tile, 0, 128,  64, 0),
    ("mtp.l.mhc.inj",  2, .hq4Tile, 0,   2, 128, 0),
    ("mtp.l.moe.sh_g", 2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.l.moe.sh_u", 2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.l.moe.sh_d", 2, .hq4Tile, 0,  64,  64, 0),
    ("mtp.l.moe.sh_w", 2, .hq4Tile, 0,   1,  64, 0),
    ("mtp.l.moe.gate", 2, .hq4Tile, 0,   2,  64, 0),
    ("mtp.l.moe.exp_gu", 2, .hq2Had, 64, 256, 64, 1),
    ("mtp.l.moe.exp_dn", 2, .hq2Had, 64, 128, 64, 1),
    ("mtp.mix.norm",   2, .f32,     0,   1, 128, 0),
    ("mtp.mix.down",   2, .hq4Tile, 0,  64, 128, 0),
    ("mtp.mix.up",     2, .hq4Tile, 0, 128,  64, 0)
  ]
  let mut b0Buf := ByteArray.empty
  let mut b1Buf := ByteArray.empty
  let mut entries : List LinferTensorEntry := []
  let mut idx := 0
  for (nm, lyr, fmt, hb, r, c, bid) in specs do
    let pay := synthTensorPayload (idx + 1) fmt r c
    let crc := crc32Slice pay 0 pay.size
    let curOff := if bid == 0 then b0Buf.size else b1Buf.size
    let pad128 := (128 - (pay.size % 128)) % 128
    let padded := pay ++ ByteArray.mk (Array.replicate pad128 0)
    if bid == 0 then b0Buf := b0Buf ++ padded else b1Buf := b1Buf ++ padded
    entries := entries ++ [{
      name := nm, layerIdx := lyr, fmt := fmt, hadBlock := hb,
      rows := r, cols := c, bankId := bid, inBankOffset := curOff,
      byteLen := pay.size, payloadCrc32 := crc }]
    idx := idx + 1
  let pad4k (ba : ByteArray) : ByteArray :=
    let rem := (4096 - (ba.size % 4096)) % 4096
    ba ++ ByteArray.mk (Array.replicate rem 0)
  b0Buf := pad4k b0Buf
  b1Buf := pad4k b1Buf
  let dirRawLen := 64 + 2 * 32 + entries.length * 128
  let dataOff := ((dirRawLen + 4095) / 4096) * 4096
  let banks : List VaBank := [
    { bankId := 0, firstLayer := 0, lastLayer := 2, hostFileOffset := dataOff,
      totalBytes := b0Buf.size, residency := .pinnedRpcmem },
    { bankId := 1, firstLayer := 0, lastLayer := 2, hostFileOffset := dataOff + b0Buf.size,
      totalBytes := b1Buf.size, residency := .pagedOdirectRing }
  ]
  let manifest : LinferManifest := { flags := 0, dataOffset := dataOff, banks := banks, tensors := entries }
  let pureExperts := Qwen4Runtime.routedExpertBank 2
  let expertEntries := entries.filter (·.bankId == 1)
  let mtp := expertEntries.filter (·.layerIdx == 2)
  let bankZero := mtp.map fun t => { t with bankId := 0 }
  results := results.push (← check "expert-only paging follows manifest membership including MTP and bank zero" (
    expertEntries.length == 6 && mtp.length == 2 &&
    pureExperts 1 entries && pureExperts 0 bankZero &&
    !pureExperts 0 entries && !pureExperts 2 entries))
  let mixed := entries.map fun t =>
    if t.name == "b.0.moe.sh_g" then { t with bankId := 1 } else t
  let extra := fun name => pureExperts 1 ({ (default : LinferTensorEntry) with name, bankId := 1 } :: expertEntries)
  results := results.push (← check "mixed expert banks and lookalike names remain preload candidates" (
    !pureExperts 1 mixed && !extra "mtp.l.moe.gate" &&
    !extra "b.0.moe.exp_gu.bias" && !extra "b.2.moe.exp_dn"))
  let dirBytes := (encodeLinferDirectory? manifest).getD ByteArray.empty
  let fullImage := dirBytes ++ b0Buf ++ b1Buf
  results := results.push (← check "synthetic 2-layer .linfer passes sm8750HexagonV79 sound & CRC32 check" (
    (decodeAndValidateLinferDirectory? TargetProfile.sm8750HexagonV79 dirBytes).isSome &&
    verifyLinferPayloadsBool manifest fullImage))

  let linferPath := dir / "mini_qwen4.linfer"
  let hqPagePath := dir / "mini_engram.hqpage"
  try
    IO.FS.writeBinFile hqPagePath synthHqPageShard
    -- A valid directory with a production-width embedding and the same PLE anchor.
    -- Loading must fail on the shard before opening banks or running a layer.
    let emb := synthTensorPayload 1 .hq8Tile 64 2048
    let wideBank := pad4k (b0Buf ++ emb)
    let wideEntries := entries.map fun t =>
      if t.name == "tok_embd" then
        { t with cols := 2048, inBankOffset := b0Buf.size, byteLen := emb.size,
                 payloadCrc32 := crc32Slice emb 0 emb.size }
      else t
    let wideBanks := banks.map fun b =>
      if b.bankId == 0 then { b with totalBytes := wideBank.size }
      else { b with hostFileOffset := dataOff + wideBank.size }
    let wideManifest := { manifest with banks := wideBanks, tensors := wideEntries }
    let wideDir := (encodeLinferDirectory? wideManifest).getD ByteArray.empty
    IO.FS.writeBinFile linferPath (wideDir ++ wideBank ++ b1Buf)
    results := results.push (← check "production-width PLE rejects omitted Engram" (←
      engramRejected linferPath none "requires --engram"))
    results := results.push (← check "production-width PLE rejects intact miniature shard" (←
      engramRejected linferPath (some hqPagePath.toString) "does not fit the hook geometry"))
    results := results.push (← check "production geometry requires layer-1 PLE" (
      (LeanInfer.Models.qwen4EngramHookFor 40 2048 248320 256 none).toOption.isNone &&
      (LeanInfer.Models.qwen4EngramHookFor 40 2048 248320 256 (some 0)).toOption.isNone &&
      (LeanInfer.Models.qwen4EngramHookFor 40 2048 248320 256 (some 1)).toOption ==
        some (some LeanInfer.Models.qwen4Engram20B)))
    results := results.push (← check "unhooked miniature diagnostic remains shard-free" (
      (LeanInfer.Models.qwen4EngramHookFor 2 64 64 2 none).toOption == some none))
    IO.FS.writeBinFile linferPath fullImage
    let rtPre ← Qwen4Runtime.openModel linferPath.toString (some hqPagePath.toString) 0 false
    try
      let (toksW1, statsW1) ← rtPre.generateTokens #[1, 2, 3, 4, 5] 5 1 none 4 2 false
      let profile ← OpProfile.create
      let diagnostic := { rtPre with profile? := some profile }
      let (profiled, _) ← diagnostic.generateTokens #[1, 2, 3, 4, 5] 5 1 none 4 2 false
      let snapshot ← profile.totals.get
      let seen (name : String) (calls rows : Nat) := snapshot.entries.any fun r =>
        r.name == name && r.calls == calls && r.rows == rows && r.totalNs >= r.maxNs
      results := results.push (← check "operation profile preserves tokens and separates prefill from decode" (
        rtPre.profile?.isNone && profiled == toksW1 && snapshot.dropped == 0 &&
        seen "prefill.layer.0" 2 5 && seen "prefill.ple.b.1.ple" 2 5 &&
        seen "prefill.recurrent.b.0.dn" 2 5 && seen "prefill.qsa.b.1.sa" 2 5 &&
        seen "decode.routed.b.0.moe" 4 4 && seen "decode.hyper.b.1.ahc" 4 4 &&
        seen "decode.gemm.lm_head" 4 4 && seen "prefill.gemm.lm_head" 1 1))
      results := results.push (← check "operation report is separate and cannot overwrite a prior run" (←
        IO.FS.withTempDir fun tmp => do
          let output := tmp / "ops.json"
          profile.writeNew output
          let rejected ← fails (profile.writeNew output)
          let text ← IO.FS.readFile output
          return rejected && text == snapshot.toJson ++ "\n"))
      let profW4 ← OpProfile.create
      let (toksW4, statsW4) ← { rtPre with profile? := some profW4 }.generateTokens #[1, 2, 3, 4, 5] 5 4 none 4 2 false
      let snapW4 ← profW4.totals.get
      let seenW4 (name : String) (calls : Nat) := snapW4.entries.any fun r => r.name == name && r.calls == calls
      let absentW4 (name : String) := !snapW4.entries.any fun r => r.name == name
      results := results.push (← check "MTP prefix-snapshot rollback and warmOnly QSA skip redundant backbone/query passes" (
        seenW4 "decode.layer.0" statsW4.mtpSteps &&
        absentW4 "prefill.gemm.mtp.l.sa.q" && absentW4 "prefill.attend.mtp.l.sa" && absentW4 "prefill.gemm.mtp.l.sa.o" &&
        seenW4 "decode.gemm.mtp.l.sa.q" statsW4.mtpDrafted && seenW4 "decode.gemm.mtp.l.sa.o" statsW4.mtpDrafted))
      results := results.push (← check "draft telemetry excludes anchors and counts rejected predictions" (
        statsW1.mtpDrafted == 0 && statsW4.mtpDrafted >= 3 &&
        statsW4.mtpAccepted <= statsW4.mtpDrafted && statsW4.mtpDrafted <= 3 * statsW4.mtpSteps &&
        (completionTextWithStatsJson "ok" statsW4).contains
          ("\"mtp_drafted\":" ++ toString statsW4.mtpDrafted ++ ",")))
      results := results.push (← check "only the miniature model selects four hash heads" (
        rtPre.pleTables.vocabSizes.size == 4 && rtPre.engram?.any (·.hook.numHashHeads == 4)))
      results := results.push (← check "PLE forward rejects a detached shard" (←
        fails ({ rtPre with engram? := none }.generateTokens #[1, 2] 1)))
      results := results.push (← check "blk.40 MTP width=4 matches width=1 greedy target exactly" (
        toksW1.length == 5 && toksW1 == toksW4))
      let (whole, _) ← rtPre.generateTokens #[1, 2, 3, 4, 5] 5 1 none 5
      let (single, _) ← rtPre.generateTokens #[1, 2, 3, 4, 5] 5 4 none 1
      let (noneOut, noStats) ← rtPre.generateTokens #[1, 2, 3, 4, 5] 0 1 none 2
      results := results.push (← check "whole, split and single-token prefill agree across MTP widths" (
        whole == toksW1 && single == whole && noneOut.isEmpty && noStats.emittedTokens == 0 &&
        noStats.promptTokens == 5 && noStats.decodeMs == 0))
      let ids := (Array.range 128).map (fun i => (i % 5) + 1)
      let pplSplit ← rtPre.evalPerplexity ids 8 64
      let pplWhole ← rtPre.evalPerplexity ids 32 64
      results := results.push (← check "two PPL windows agree across warmup chunk boundaries" (
        pplSplit > 1.0 && (pplSplit - pplWhole).abs < 0.0001))
      let traceOk ← IO.FS.withTempDir fun tmp => do
        let out := tmp / "capture"
        let partialRejected ← fails (rtPre.evalPerplexity (ids.push 1) 8 64 (some out))
        let badInput ← fails (rtPre.evalPerplexity (ids.set! 0 64) 8 64 (some out))
        let badTargetId ← fails (rtPre.evalPerplexity (ids.set! 63 (2^32)) 8 64 (some out))
        unless badInput && badTargetId do return false
        let traced ← rtPre.evalPerplexity ids 8 64 (some out)
        let duplicateRejected ← fails (rtPre.evalPerplexity ids 8 64 (some out))
        let positions ← IO.FS.readBinFile (out / "targets.u32")
        let scored ← IO.FS.readBinFile (out / "scored_ids.u32")
        let losses ← IO.FS.readBinFile (out / "nll.f64")
        let tokens ← IO.FS.readBinFile (out / "tokens.u32")
        let scores ← IO.FS.readBinFile (out / "logits.f32")
        let h0 ← IO.FS.readBinFile (out / "layer-000.f32")
        let h1 ← IO.FS.readBinFile (out / "layer-001.f32")
        let marker ← IO.FS.readFile (out / "complete")
        let expected := (Array.range 62).foldl (fun (b : ByteArray) i =>
          (((b.push (33 + i % 31 + 64 * (i / 31)).toUInt8).push 0).push 0).push 0) ByteArray.empty
        unless scored.size == 62 * 4 && losses.size == 62 * 8 do return false
        let mut sum := 0.0
        for i in [:62] do
          let pos := (readU32LE expected (4 * i)).toNat
          unless (readU32LE scored (4 * i)).toNat == ids[pos]! do return false
          sum := sum + Float.ofBits (readU64LE losses (8 * i))
        return partialRejected && duplicateRejected && traced == pplSplit &&
          (Float.exp (sum / 62.0) - traced).abs < 1.0e-10 &&
          positions.data == expected.data && tokens.size == 128 * 4 &&
          scores.size == 62 * 64 * 4 && h0.size == 126 * 128 * 4 && h1.size == h0.size &&
          marker == "62\n"
      results := results.push (← check "PPL trace preserves score, layer shapes and absolute target positions" traceOk)
      -- Regression for sparse indexer + MTP rollback past idxBudget (idxCompress = 4, idxBudget = 4)
      let rtSparse : Qwen4Runtime := { rtPre with dims := { rtPre.dims with idxBudget := 4, idxCompress := 4 } }
      let (spW1, _) ← rtSparse.generateTokens #[1, 2, 3, 4, 5, 6] 6 1 none 3 2 false
      let (spW4, _) ← rtSparse.generateTokens #[1, 2, 3, 4, 5, 6] 6 4 none 3 2 false
      results := results.push (← check "blk.40 MTP width=4 == width=1 past idxBudget sparse block-4 boundary" (
        spW1.length == 6 && spW1 == spW4))
      -- Regression for bankEmbedRow uint32 pad_rows overflow & uint64 offset wrap rejection
      let b0h := (rtPre.bankIds.find? (fun p => p.1 == 0)).map (·.2) |>.getD 0
      let ovfRows ← fails (bankEmbedRow b0h 0 2 0xFFFFFFFF 64 0 0)
      let ovfOff  ← fails (bankEmbedRow b0h 0xFFFFFFFFFFFFFFFC 6 64 64 0 1)
      results := results.push (← check "bankEmbedRow rejects oversized rows & uint64 offset wrap" (
        ovfRows && ovfOff))
      -- SIMD bankGemm vs bankEmbedRow dequantized dot-product parity across HQ8, HQ4, HQ3_HAD, HQ2_HAD
      -- Use dyadic inputs with amax = 127 * 0.125 = 15.875 per 64-group so int8 x-quantization is lossless!
      let mut xTest : Array Float := Array.mkEmpty (3 * 64)
      for m in [:3] do
        for k in [:64] do
          let q : Float := if k == 0 then 127.0 else (Float.ofNat (((m * 37 + k * 19) % 253)) - 126.0)
          xTest := xTest.push (q * 0.125)
      let xTestBa := floatsToByteArray xTest
      let mut allFmtOk := true
      for tName in ["tok_embd", "b.0.moe.sh_g", "lm_head", "b.0.moe.exp_dn"] do
        match rtPre.tensorMap.get? tName with
        | none => allFmtOk := false
        | some te =>
          let bh := (rtPre.bankIds.find? (fun p => p.1 == te.bankId)).map (·.2) |>.getD 0
          let tag := quantFormatToTag te.fmt
          let rotHb := if te.fmt == .hq4Tile then 64 else te.hadBlock
          -- 1) Raw super-tile bit-plane/nibble unpack + SIMD dot product (had_block = 0 -> lossless int8 xq, diff <= 0.002)
          let yRaw := byteArrayToFloats (← bankGemm 0 bh te.inBankOffset.toUInt64
            tag.toUInt32 3 te.rows.toUInt32 64 0 xTestBa)
          -- 2) Full Hadamard-rotated GEMM (rotHb = 64 for HQ4/HQ3_HAD/HQ2_HAD, 0 for HQ8)
          let yGemm := byteArrayToFloats (← bankGemm 0 bh te.inBankOffset.toUInt64
            tag.toUInt32 3 te.rows.toUInt32 64 rotHb.toUInt32 xTestBa)
          for r in [0, 17, 63] do
            let wRaw := byteArrayToFloats (← bankEmbedRow bh te.inBankOffset.toUInt64
              tag.toUInt32 te.rows.toUInt32 64 0 r.toUInt32)
            let wRow := byteArrayToFloats (← bankEmbedRow bh te.inBankOffset.toUInt64
              tag.toUInt32 te.rows.toUInt32 64 rotHb.toUInt32 r.toUInt32)
            for m in [:3] do
              let mut rawRef := 0.0
              let mut refDot := 0.0
              for k in [:64] do
                rawRef := rawRef + wRaw[k]! * xTest[m * 64 + k]!
                refDot := refDot + wRow[k]! * xTest[m * 64 + k]!
              let gotRaw := yRaw[m * te.rows + r]!
              let got := yGemm[m * te.rows + r]!
              let rawDiff := if gotRaw >= rawRef then gotRaw - rawRef else rawRef - gotRaw
              let diff := if got >= refDot then got - refDot else refDot - got
              let tol := if rotHb == 0 then 0.002 else 0.55
              if rawDiff > 0.002 || diff > tol then
                IO.eprintln s!"[SIMD mismatch] {tName} r={r} m={m} rawDiff={rawDiff} hadDiff={diff}"
                allFmtOk := false
      results := results.push (← check "SIMD bankGemm matches bankEmbedRow across HQ8, HQ4, HQ3_HAD, HQ2_HAD" allFmtOk)
      -- Blackwell sm_121a nvfp4Tile (fmt_tag = 7) manifest validation + bankGemm vs bankEmbedRow (hadBlock = 0, 64, 128)
      let nvPay := synthTensorPayload 42 .nvfp4Tile 64 128
      let nvBank := pad4k nvPay
      let nvDirOff := 4096
      let nvEntry : LinferTensorEntry := {
        name := "b.0.moe.exp_dn", layerIdx := 0, fmt := .nvfp4Tile, hadBlock := 64,
        rows := 64, cols := 128, bankId := 0, inBankOffset := 0,
        byteLen := nvPay.size, payloadCrc32 := crc32Slice nvPay 0 nvPay.size }
      let nvManifest : LinferManifest := {
        flags := 0, dataOffset := nvDirOff,
        banks := [{ bankId := 0, firstLayer := 0, lastLayer := 0, hostFileOffset := nvDirOff,
                    totalBytes := nvBank.size, residency := .pinnedRpcmem }],
        tensors := [nvEntry] }
      let nvDirBytes := pad4k ((encodeLinferDirectory? nvManifest).getD ByteArray.empty)
      let nvPath := dir / "mini_nvfp4.linfer"
      let nvOk ← try
        IO.FS.writeBinFile nvPath (nvDirBytes ++ nvBank)
        let manOk := (decodeAndValidateLinferDirectory? TargetProfile.gb10BlackwellSm121a nvDirBytes).isSome &&
          cpuArm64Backend.eligible .denseGemm 1 .nvfp4Tile true &&
          !cdspHexagonV79Backend.eligible .denseGemm 1 .nvfp4Tile true &&
          verifyLinferPayloadsBool nvManifest (nvDirBytes ++ nvBank)
        let nvBh ← bankOpen nvPath.toString nvDirOff.toUInt64 nvBank.size.toUInt64 0 0
        try
          let mut xNv : Array Float := Array.mkEmpty (3 * 128)
          for m in [:3] do
            for k in [:128] do
              let q : Float := if k % 64 == 0 then 127.0 else (Float.ofNat (((m * 37 + k * 19) % 253)) - 126.0)
              xNv := xNv.push (q * 0.125)
          let xNvBa := floatsToByteArray xNv
          let mut ok := manOk
          for hb in [0, 64, 128] do
            let yNv := byteArrayToFloats (← bankGemm 0 nvBh 0 7 3 64 128 hb.toUInt32 xNvBa)
            for r in [0, 17, 63] do
              let wNv := byteArrayToFloats (← bankEmbedRow nvBh 0 7 64 128 hb.toUInt32 r.toUInt32)
              for m in [:3] do
                let mut refDot := 0.0
                for k in [:128] do
                  refDot := refDot + wNv[k]! * xNv[m * 128 + k]!
                let got := yNv[m * 64 + r]!
                let diff := if got >= refDot then got - refDot else refDot - got
                let tol := if hb == 0 then 0.01 else 0.75
                if diff > tol then
                  IO.eprintln s!"[NVFP4 mismatch] hb={hb} r={r} m={m} diff={diff}"
                  ok := false
          -- Verify fail-closed rejection on UE4M3 NaN micro-scale (0x7F)
          let mut badBank := nvBank
          badBank := badBank.set! 2048 0x7F
          IO.FS.writeBinFile nvPath (nvDirBytes ++ badBank)
          let badBh ← bankOpen nvPath.toString nvDirOff.toUInt64 badBank.size.toUInt64 0 0
          let nanRejected ← try
            let r1 ← fails (bankEmbedRow badBh 0 7 64 128 0 0)
            let r2 ← fails (bankGemm 0 badBh 0 7 1 64 128 0 (floatsToByteArray (Array.replicate 128 1.0)))
            pure (r1 && r2)
          finally
            bankClose badBh
          pure (ok && nanRejected)
        finally
          bankClose nvBh
      finally
        try IO.FS.removeFile nvPath catch _ => pure ()
      results := results.push (← check "gb10BlackwellSm121a nvfp4Tile bankGemm/bankEmbedRow (had0/64/128) & 0x7F NaN fail-closed" nvOk)
      let rtPaged ← Qwen4Runtime.openModel linferPath.toString (some hqPagePath.toString) 0 true
      let toksPaged ← try
        let (tp, _) ← rtPaged.generateTokens #[1, 2, 3, 4, 5] 5 1 none 4 2 false
        pure tp
      finally
        rtPaged.close
      results := results.push (← check "pagedOdirectRing (--paged-moe) matches preloaded RAM bank" (
        toksPaged == toksW1))
      results := results.push (← check "cumulative bank cap, headroom and missing samples" (
        preloadTotal? 1399 (536 * 1048576) (some 3104) (some 1935) == some 1935 &&
        preloadTotal? 1399 (536 * 1048576 + 1) (some 6000) (some 1935) == none &&
        preloadTotal? 1399 (536 * 1048576) (some 3103) (some 1935) == none &&
        preloadTotal? 0 1 none (some 1935) == none &&
        preloadTotal? 0 1 none none == some 1))
      results := results.push (← check "expert cache shares cumulative cap and headroom" (
        expertBudgetMiB 1935 4096 (some 5000) (some 4096) == 2161 &&
        expertBudgetMiB 1935 4096 (some 3000) (some 4096) == 432 &&
        expertBudgetMiB 1935 4096 (some 3000) (some 1935) == 0 &&
        expertBudgetMiB 1935 4096 (some 2567) (some 4096) == 0 &&
        expertBudgetMiB 1935 4096 none (some 4096) == 0 &&
        expertBudgetMiB 1935 4096 (some 5000) none == 0))
      let rtCached ← Qwen4Runtime.openModel linferPath.toString (some hqPagePath.toString) 0 true (some 8) 2
      let cacheOk ← try
        let (first, _) ← rtCached.generateTokens #[1, 2, 3, 4, 5] 5 1 none 4 2 false
        let (second, _) ← rtCached.generateTokens #[1, 2, 3, 4, 5] 5 1 none 4 2 false
        let mut reserved := 0
        let mut hits := 0
        for (_, h) in rtCached.cachedBanks do
          reserved := reserved + (← bankCacheGet h 6).toNat
          hits := hits + (← bankCacheGet h 1).toNat
        -- Missing headroom is a supported reason to stay uncached.
        pure (first == toksW1 && second == first && reserved ≤ 2 * 1048576 &&
          (rtCached.cachedBanks.isEmpty || hits > 0))
      finally
        rtCached.close
      results := results.push (← check "bounded expert reuse preserves greedy tokens" cacheOk)
      let rtDense ← Qwen4Runtime.openModel linferPath.toString (some hqPagePath.toString)
        (preloadLimitMiB := some 8) (expertCacheMiB := 2) (pageExpertBanks := true)
      let denseTokens ← try
        let (tp, _) ← rtDense.generateTokens #[1, 2, 3, 4, 5] 5 4 none 4 2 false
        pure tp
      finally
        rtDense.close
      results := results.push (← check "expert-only paging preserves width-four greedy tokens" (
        denseTokens == toksW4))
      let rtZero ← Qwen4Runtime.openModel linferPath.toString (some hqPagePath.toString) 0 false (some 0)
      let zeroTokens ← try
        let (tp, _) ← rtZero.generateTokens #[1, 2, 3, 4, 5] 5 1 none 4 2 false
        pure tp
      finally
        rtZero.close
      results := results.push (← check "zero preload cap pages even bank zero with matching tokens" (
        zeroTokens == toksW1))
      let ppl ← rtPre.evalPerplexity #[1, 2, 3, 4, 5, 6, 7, 8] 4 8
      results := results.push (← check s!"evalPerplexity finite positive ({ppl})" (
        ppl > 1.0 && ppl < 10000.0))
      let receipt := completionTextWithStatsJson "ok" ⟨512, 4, 1000, 800, 3, 0, 0, 256⟩
      results := results.push (← check "decode rate excludes prefill and preserves completion usage" (
        Qwen4Runtime.decodeRateTenths 0 20 == 0 &&
        Qwen4Runtime.decodeRateTenths 1 20 == 0 &&
        Qwen4Runtime.decodeRateTenths 4 0 == 0 &&
        receipt.contains "\"decode_tok_s\":3.7," &&
        receipt.contains "\"prefill_tok_s\":256.0," && receipt.contains "\"cached_tokens\":256}" &&
        receipt.contains "\"completion_tokens\":4,"))
      let prev ← readLiveTelemetry
      let (one, _) ← rtPre.generateTokens #[1, 2, 3] 1 (publishTelemetry := true)
      let live ← readLiveTelemetry
      results := results.push (← check "one prefill output updates live count with zero decode rate" (
        one.length == 1 && live.tokensGenerated == prev.tokensGenerated + 1 &&
        live.tokPerSecTenths == 0))
      -- Inject a counter increase during run 0, followed by stable nonzero totals.
      let firstSample ← IO.mkRef true
      let sample : IO Qwen4Runtime.TuneSample := do
        let first ← firstSample.get
        firstSample.set false
        return if first then ⟨4, 7, 100, 8, 41⟩ else ⟨5, 9, 104, 9, 42⟩
      let camp ← rtPre.runLiveTuneCampaign #[1, 2, 3] 2 (sample := sample)
      results := results.push (← check "runLiveTuneCampaign produces valid 11-run receipts" (
        camp.validBool &&
          (camp.runs.head?.any fun r =>
            r.adspSsrCount == 1 && r.lmkdKillCount == 2 && r.pageCacheDeltaKb == 4 &&
            !r.passesSafetyBool camp.limits) &&
          !(selectBestReceipt camp).any (·.runId == 0) &&
          (camp.runs.drop 1).all (fun r => r.adspSsrCount == 0 && r.lmkdKillCount == 0 && r.pageCacheDeltaKb == 0)))
      results := results.push (← check "all live receipts retain observations including rejected runs" (
        camp.runs.all fun r => r.measurements.any fun m =>
          m.promptTokens == 3 && m.decodedTokens == 1 &&
          m.cachedBeforeKiB == (if r.runId == 0 then 100 else 104) && m.cachedAfterKiB == 104))
      let rtState : ServeState := { prefixEntries := 0, mtpWidth := 3, runtime := some rtPre }
      let hResp ← dispatchServe rtState (httpReq "GET" "/health" "")
      let hStr := String.fromUTF8! hResp.body
      let cResp ← dispatchServe rtState (httpReq "POST" "/v1/chat/completions" "{\"max_tokens\":3}")
      let cStr := String.fromUTF8! cResp.body
      results := results.push (← check "linfer-serve with loaded Qwen4Runtime (/health + /v1/chat/completions)" (
        hResp.status == 200 && (hStr.splitOn "\"model_ready\":true").length > 1 &&
        cResp.status == 200 && (cStr.splitOn "\"linfer_telemetry\"").length > 1))
    finally
      rtPre.close
    -- Test `--lazy-load`, `--idle-unload-sec`, canonical `qwen4-35b-a3b-heretic-v3` aliases & mobile telemetry
    Qwen4Runtime.validateModelPaths linferPath.toString (some hqPagePath.toString)
    let openCountRef ← IO.mkRef 0
    let lazyCtrl ← LazyRuntimeController.createUnloaded 1 none fun () => do
      openCountRef.modify (· + 1)
      Qwen4Runtime.openModel linferPath.toString (some hqPagePath.toString) 0 false none 0 false
    let lazyState : ServeState := {
      prefixEntries := 32
      mtpWidth := 3
      lazyRuntime? := some lazyCtrl
      servedModelName? := some serveHereticModelId
    }
    try
      let h0 ← dispatchServe lazyState (httpReq "GET" "/health" "")
      let h0Str := String.fromUTF8! h0.body
      let m0 ← dispatchServe lazyState (httpReq "GET" "/v1/models" "")
      let m0Str := String.fromUTF8! m0.body
      let badLazy ← dispatchServe lazyState (httpReq "POST" "/v1/chat/completions" "not-json")
      let c0 ← openCountRef.get
      results := results.push (← check "lazy-load initial /health idle + canonical Heretic-v3 aliases + 400 skips wake" (
        h0.status == 200 &&
        (h0Str.splitOn "\"model\":\"qwen4-35b-a3b-heretic-v3\"").length > 1 &&
        (h0Str.splitOn "\"model_ready\":false").length > 1 &&
        (h0Str.splitOn "\"state\":\"idle\"").length > 1 &&
        m0.status == 200 &&
        (m0Str.splitOn "\"id\":\"qwen4-35b-a3b-heretic-v3\"").length > 1 &&
        (m0Str.splitOn "\"id\":\"heretic-v3\"").length > 1 &&
        (m0Str.splitOn "\"id\":\"qwen4-35b-a3b-linfer\"").length > 1 &&
        (m0Str.splitOn "\"id\":\"qwen4-35b-a3b-tri\"").length > 1 &&
        (m0Str.splitOn "\"id\":\"ternary-bonsai-2.5-27b\"").length > 1 &&
        badLazy.status == 400 && c0 == 0))
      let wakeResp ← dispatchServe lazyState (httpReq "POST" "/v1/chat/completions"
        "{\"model\":\"ternary-bonsai-2.5-27b\",\"max_tokens\":2}")
      let wakeStr := String.fromUTF8! wakeResp.body
      let h1 ← dispatchServe lazyState (httpReq "GET" "/health" "")
      let h1Str := String.fromUTF8! h1.body
      let c1 ← openCountRef.get
      results := results.push (← check "lazy-load transparent wake on first chat + alias echo" (
        wakeResp.status == 200 && c1 == 1 &&
        (wakeStr.splitOn "\"model\":\"ternary-bonsai-2.5-27b\"").length > 1 &&
        (h1Str.splitOn "\"model_ready\":true").length > 1 &&
        (h1Str.splitOn "\"state\":\"ready\"").length > 1))
      IO.sleep 1150
      let hIdle ← dispatchServe lazyState (httpReq "GET" "/health" "")
      let hIdleStr := String.fromUTF8! hIdle.body
      let wake2 ← dispatchServe lazyState (httpReq "POST" "/v1/chat/completions" "{\"max_tokens\":2,\"stream\":true}")
      let wake2Str := String.fromUTF8! wake2.body
      let c2 ← openCountRef.get
      results := results.push (← check "idle-unload releases runtime after 1s & re-wakes on second SSE chat" (
        hIdle.status == 200 &&
        (hIdleStr.splitOn "\"model_ready\":false").length > 1 &&
        (hIdleStr.splitOn "\"state\":\"idle\"").length > 1 &&
        wake2.status == 200 && c2 == 2 &&
        (wake2Str.splitOn "\"model\":\"qwen4-35b-a3b-heretic-v3\"").length > 1 &&
        (wake2Str.splitOn "data: [DONE]").length > 1))
      let mobEco := healthJsonWithMobile lazyState { state := "idle", phase := "idle" }
        { battTenths? := some 342, thermalStatus? := some 0 } (some false)
      let mobBurst := healthJsonWithMobile lazyState { state := "ready", phase := "decoding", tokPerSecTenths := 184 }
        { battTenths? := some 358, thermalStatus? := some 0 } (some true)
      let mobGuard := healthJsonWithMobile lazyState { state := "ready", phase := "decoding" }
        { battTenths? := some 468, thermalStatus? := some 3 } (some true)
      results := results.push (← check "mobile /health batt_c & thermal_tier (eco / burst / guard)" (
        (mobEco.splitOn "\"batt_c\":34.2,\"thermal_tier\":\"eco\"").length > 1 &&
        (mobBurst.splitOn "\"batt_c\":35.8,\"thermal_tier\":\"burst\"").length > 1 &&
        (mobGuard.splitOn "\"batt_c\":46.8,\"thermal_tier\":\"guard\"").length > 1))
    finally
      lazyCtrl.shutdown
  finally
    for f in [linferPath, hqPagePath] do
      try IO.FS.removeFile f catch _ => pure ()
  return results

/-- All checks; the shard descriptor is closed even when a check throws. -/
def runOn (dir path shortPath : System.FilePath) : IO Bool := do
  let sh ← EngramShard.openPath testHook path.toString
  let mut results ← try
    let a ← shardChecks sh
    let b ← doorbellChecks sh
    pure (a ++ b)
  finally
    sh.close
  results := results.push (← check "short shard rejected at open" (← fails (EngramShard.openPath testHook shortPath.toString)))
  results := results.push (← check "missing file rejected" (← fails (EngramShard.openPath testHook (dir / "missing.bin").toString)))
  results := results ++ (← prefixCacheChecks dir)
  results := results ++ (← serveChecks)
  results := results ++ (← cdspChecks)
  results := results ++ (← tokenizerChecks)
  let mut totals : OpTotals := {}
  for i in [:4096] do
    totals := totals.add (toString i) 1 2
  totals := (((totals.add "overflow" 1 2).add "0" 3 4).add "0" 1 (2^63)).add "bad\"" 1 1
  results := results.push (← check "operation profile caps distinct keys and retains existing aggregates" (
    totals.dropped == 3 && totals.size == 4096 && totals.entries.length == 4096 &&
    totals.entries.any fun r => r.name == "0" && r.calls == 2 && r.rows == 4 &&
      r.totalNs == 6 && r.maxNs == 4))
  results := results ++ (← runtimeChecks dir)
  let passed := results.filter id |>.size
  IO.println s!"[linfer-host-test] {passed}/{results.size} checks passed"
  return passed == results.size

/-- Write the synthetic shards to `dir`, run every check, and always try to remove both files
    (a failed removal never masks the original error or skips the other file). -/
def run (dir : System.FilePath) : IO Bool := do
  let path := dir / "engram_test.bin"
  let shortPath := dir / "engram_short.bin"
  try
    IO.FS.writeBinFile path shardImage
    IO.FS.writeBinFile shortPath (shardImage.extract 0 (2 * 4096))
    runOn dir path shortPath
  finally
    for f in [path, shortPath] do
      try IO.FS.removeFile f catch _ => pure ()

end LeanInfer.Host.Test

/-- Entry point for `linfer-host-test [dir]` (default directory `/var/tmp`, which must support `O_DIRECT`). -/
def main (args : List String) : IO UInt32 := do
  let dir : System.FilePath := match args with
    | [d] => d
    | _ => "/var/tmp"
  try
    if ← LeanInfer.Host.Test.run dir then
      IO.println "[linfer-host-test] PASS"
      return 0
    else
      IO.println "[linfer-host-test] FAIL"
      return 1
  catch e =>
    IO.eprintln s!"[linfer-host-test] ERROR: {e}"
    return 1
