import LeanInfer.Contracts.MtpTree
import LeanInfer.Contracts.TuneReceipts
import LeanInfer.Host.CdspFastrpc
import LeanInfer.Host.PrefixCache
import LeanInfer.Host.Tokenizer
import LeanInfer.Host.Runtime
import LeanSys.Http
import LeanSys.Posix

/-!
# `linfer serve`

OpenAI-compatible HTTP over `LeanSys.Http`. `GET /health` and `GET /v1/models` describe the
Qwen4 35B-A3B linfer build and live C11-atomic prefill/decode telemetry (`state`, `phase`, `tok_s`,
`tokens_generated`). `POST /v1/chat/completions` returns either one JSON object or an SSE stream:
when `state.runtime` is loaded (`--model`), it executes the real 40-layer + Engram + `blk.40` MTP
`.linfer` forward pass; with no weights loaded it falls back to the deterministic MTP loopback.
-/

namespace LeanInfer.Host

open LeanInfer.Contracts
open LeanSys.Http
open LeanSys.Posix

def serveModelId : String := "qwen4-35b-a3b-linfer"

def serveHereticModelId : String := "qwen4-35b-a3b-heretic-v3"

def serveAliases : List String :=
  [ "qwen4-35b-a3b-heretic-v3"
  , "heretic-v3"
  , "qwen4-35b-a3b-uncensored-heretic-v3"
  , "qwen4-35b-a3b-linfer"
  , "qwen4-35b-a3b-tri"
  , "qwen4-35b-a3b"
  , "qwen4-35b-a3b-engram"
  , "ternary-bonsai-2.5-27b"
  , "qwen3.8-flash-next" ]

def serveMistralModelId : String := "mistral-5-nano"

def serveMistralAliases : List String :=
  [ "nemochonk"
  , "mistral-5-nano-95b-a7b"
  , "mistral-5-nano-95b-a7b-mtp"
  , "mistralai/NemoChonk-Nano-95B-A7B-Preview"
  , "mistralai/nemochonk-nano-95b-a7b-preview"
  , "mistral-5-nano-derisked"
  , "mistral-5-nano-uncensored" ]

/-- Loopback next token. Same recurrence the CPU MTP oracle uses. -/
def loopbackNext (history : List Nat) : Nat :=
  match history.reverse.head? with
  | none => 1
  | some last => (last * 3 + history.length) % 17 + 1

/-- `count` loopback tokens. `history` is what has already been committed. -/
def loopbackTokens (history : List Nat) (count : Nat) : List Nat :=
  let rec go (fuel : Nat) (acc : List Nat) : List Nat :=
    match fuel with
    | 0 => acc.reverse
    | fuel + 1 =>
      let tok := loopbackNext (history ++ acc.reverse)
      go fuel (tok :: acc)
  go count []

/-- One MTP step of width `width` (`1..8`). -/
def mtpStep (history : List Nat) (width : Nat) : List Nat :=
  let w := if width == 0 then 1 else min width mtpMaxTreeNodes
  let anchor := match history.reverse.head? with
    | none => loopbackNext []
    | some last => last
  let committed := history.dropLast
  let rec go (fuel i : Nat) (draft : List Nat) : List Nat :=
    match fuel with
    | 0 => draft
    | fuel + 1 =>
      if i ≥ w then draft
      else
        let seen := draft.take i
        let tok := if i == 0 then anchor else loopbackNext (committed ++ seen)
        go fuel (i + 1) (draft ++ [tok])
  let draft := go w 0 []
  let target := List.range w |>.map fun i =>
    loopbackNext (committed ++ draft.take (i + 1))
  let tree : MtpTreeSpec :=
    { nodes := w, parentIdx := List.range w |>.map fun i => if i == 0 then 0 else i - 1 }
  match verifyMtpDraft tree draft target with
  | some res => res.emittedTokens
  | none => loopbackTokens history w

/-- Decode `count` loopback tokens, `width` at a time. -/
def decodeTokens (width count : Nat) : List Nat :=
  if count == 0 then
    []
  else
    let rec go (fuel : Nat) (history : List Nat) : List Nat :=
      match fuel with
      | 0 => history
      | fuel + 1 =>
        if history.length >= count then history
        else
          let step := mtpStep history (min width (count - history.length))
          go fuel (history ++ step)
    (go count [loopbackNext []]).take count

def jsonEscape (s : String) : String :=
  let rec go : List Char → String
    | [] => ""
    | c :: cs =>
      let piece :=
        if c == '\"' then "\\\""
        else if c == '\\' then "\\\\"
        else if c == '\n' then "\\n"
        else if c == '\r' then "\\r"
        else if c == '\t' then "\\t"
        else String.singleton c
      piece ++ go cs
  go s.toList

def joinComma (xs : List String) : String :=
  match xs with
  | [] => ""
  | [x] => x
  | x :: xs => x ++ "," ++ joinComma xs

def natListJson (xs : List Nat) : String :=
  "[" ++ joinComma (xs.map toString) ++ "]"

def modelObject (id : String) : String :=
  "{\"id\":\"" ++ jsonEscape id ++ "\",\"object\":\"model\",\"owned_by\":\"lean-infer\"}"

/-- State machine for `--lazy-load` and `--idle-unload-sec` resident model lifecycle. -/
inductive LazySlotState where
  | unloaded
  | loading
  | unloading
  | loaded (rt : Qwen4Runtime) (activeReqs : Nat) (lastIdleMs : Nat)

private inductive LazyAcquireStep where
  | claimLoad
  | waitBusy
  | ready (rt : Qwen4Runtime)

/-- Thread-safe controller managing on-demand model wake, active-request reference counting,
    optional `LINFER_ACTIVE_POWER_HOOK` transitions, and idle resident memory release. -/
structure LazyRuntimeController where
  slotRef       : IO.Ref LazySlotState
  idleUnloadSec : Nat := 0
  openRuntime   : Unit → IO Qwen4Runtime
  powerHook?    : Option String := none

/-- Run optional `LINFER_ACTIVE_POWER_HOOK <mode>` (`"active"` on wake, `"idle"` on unload).
    Prefers `/system/bin/sh` on bare Android hosts where `/bin/sh` is absent. -/
def runPowerHook (hook? : Option String) (mode : String) : IO Unit := do
  let some raw := hook? | return
  let cmd := raw.trimAscii.toString
  if cmd.isEmpty then return
  let shPath ← if ← System.FilePath.mk "/system/bin/sh" |>.pathExists then
    pure "/system/bin/sh"
  else
    pure "/bin/sh"
  try
    discard <| IO.Process.output { cmd := shPath, args := #["-c", cmd ++ " " ++ mode] }
  catch e =>
    IO.eprintln s!"[linfer-serve] WARNING: power hook ({mode}) failed: {e}"

namespace LazyRuntimeController

def createUnloaded (idleUnloadSec : Nat) (powerHook? : Option String)
    (openRuntime : Unit → IO Qwen4Runtime) : IO LazyRuntimeController := do
  let slotRef ← IO.mkRef LazySlotState.unloaded
  return { slotRef, idleUnloadSec, openRuntime, powerHook? }

def createLoaded (rt : Qwen4Runtime) (idleUnloadSec : Nat) (powerHook? : Option String)
    (openRuntime : Unit → IO Qwen4Runtime) : IO LazyRuntimeController := do
  let now ← IO.monoMsNow
  let slotRef ← IO.mkRef (LazySlotState.loaded rt 0 now)
  return { slotRef, idleUnloadSec, openRuntime, powerHook? }

/-- Non-blocking health inspection: `(isLoaded, stateLabel)` without waking or resetting idle timers. -/
def peekHealthState (ctrl : LazyRuntimeController) : IO (Bool × String) := do
  match ← ctrl.slotRef.get with
  | .unloaded | .unloading => return (false, "idle")
  | .loading => return (false, "loading")
  | .loaded _ _ _ => return (true, "ready")

private def releaseOne (ctrl : LazyRuntimeController) : IO Unit := do
  let now ← IO.monoMsNow
  ctrl.slotRef.modify fun st =>
    match st with
    | .loaded rt n _ => .loaded rt (n - 1) now
    | other => other

/-- Acquire the live `Qwen4Runtime` (waking it transparently if `.unloaded`), execute `k`, and
    decrement the active reference count on completion or exception. -/
partial def withAcquiredRuntime {α : Type} (ctrl : LazyRuntimeController)
    (k : Qwen4Runtime → IO α) : IO α := do
  let step ← ctrl.slotRef.modifyGet fun st =>
    match st with
    | .unloaded => (LazyAcquireStep.claimLoad, .loading)
    | .loading | .unloading => (LazyAcquireStep.waitBusy, st)
    | .loaded rt n lastMs => (LazyAcquireStep.ready rt, .loaded rt (n + 1) lastMs)
  match step with
  | .waitBusy =>
    IO.sleep 10
    ctrl.withAcquiredRuntime k
  | .ready rt =>
    try
      k rt
    finally
      ctrl.releaseOne
  | .claimLoad =>
    runPowerHook ctrl.powerHook? "active"
    let rt ← try
      ctrl.openRuntime ()
    catch e =>
      ctrl.slotRef.set .unloaded
      runPowerHook ctrl.powerHook? "idle"
      throw e
    let now ← IO.monoMsNow
    ctrl.slotRef.set (.loaded rt 1 now)
    try
      k rt
    finally
      ctrl.releaseOne

/-- Release the resident runtime if `idleUnloadSec > 0`, zero requests are active, and at least
    `idleUnloadSec * 1000` milliseconds have elapsed since the last completed request. -/
def maybeUnloadIdle (ctrl : LazyRuntimeController) : IO Bool := do
  if ctrl.idleUnloadSec == 0 then return false
  let now ← IO.monoMsNow
  let thresholdMs := ctrl.idleUnloadSec * 1000
  let victim? ← ctrl.slotRef.modifyGet fun st =>
    match st with
    | .loaded rt 0 lastMs =>
      if now - lastMs ≥ thresholdMs then
        (some rt, .unloading)
      else
        (none, st)
    | _ => (none, st)
  match victim? with
  | none => return false
  | some rt =>
    try
      let prev ← readLiveTelemetry
      rt.close
      telemetrySet 0 0 prev.tokensGenerated.toUInt32
    finally
      ctrl.slotRef.set .unloaded
      runPowerHook ctrl.powerHook? "idle"
    IO.println s!"[linfer-serve] idle-unload released resident model after {ctrl.idleUnloadSec}s idle"
    return true

/-- Cleanly tear down any currently loaded runtime when the server exits. -/
partial def shutdown (ctrl : LazyRuntimeController) : IO Unit := do
  let st ← ctrl.slotRef.get
  match st with
  | .loading | .unloading =>
    IO.sleep 10
    ctrl.shutdown
  | .unloaded => pure ()
  | .loaded _ _ _ =>
    let victim? ← ctrl.slotRef.modifyGet fun cur =>
      match cur with
      | .loaded rt _ _ => (some rt, .unloaded)
      | other => (none, other)
    if let some rt := victim? then
      rt.close
      runPowerHook ctrl.powerHook? "idle"

end LazyRuntimeController

/-- Mobile battery and thermal snapshot read from `LINFER_VULKAN_GUARD` or sysfs (`GET /health`). -/
structure MobileThermalTelemetry where
  battTenths?    : Option Nat := none
  thermalStatus? : Option Nat := none
  deriving Repr, Inhabited

/-- Static server description. `cdspProbe`, `tokenizer`, and `runtime` default to `none`. -/
structure ServerConfig where
  prefixEntries : Nat
  mtpWidth : Nat := 8
  cdspProbe : Option CdspProbeReceipt := none
  tokenizer : Option Qwen4Tokenizer := none
  runtime : Option Qwen4Runtime := none
  lazyRuntime? : Option LazyRuntimeController := none
  servedModelName? : Option String := none
  asrReady : Bool := false
  ocrReady : Bool := false
  teiReady : Bool := false
  /-- Completions that may run at the same time. More than one needs the CUDA session. -/
  parallel : Nat := 1
  deriving Inhabited

/-- Method 0 receipt that names a live unsigned-PD skel (`LINF`, VTCM mapped, `rcSum = 0`). -/
def cdspReady (r : CdspProbeReceipt) : Bool :=
  r.magic == 0x4C494E46 && r.vtcmOk == 1 && r.rcSum == 0

private def formatTenthsJson (tenths : Nat) : String :=
  toString (tenths / 10) ++ "." ++ toString (tenths % 10)

private def parseTempTenthsToken? (tok : String) : Option Nat := Id.run do
  let s := tok.trimAscii.toString
  if s.isEmpty then return none
  match s.splitOn "." with
  | [whole] =>
    let some n := whole.toNat? | return none
    if n == 0 then return none
    -- Sysfs millidegrees (34200 -> 342), tenths (342 -> 342), or whole degrees (34 -> 340)
    if n ≥ 1000 then return some (n / 100)
    else if n > 120 then return some n
    else return some (n * 10)
  | [whole, frac] =>
    let some w := whole.toNat? | return none
    let d0 : Nat := match frac.toList with
      | c :: _ => if '0' ≤ c && c ≤ '9' then c.toNat - '0'.toNat else 0
      | [] => 0
    return some (w * 10 + d0)
  | _ => return none

/-- Read live battery temperature (`batt_c`) and Android thermal status (`0..6`) from
    `LINFER_VULKAN_GUARD` (`"<status> [temp_c]"`) and/or `LINFER_BATTERY_TEMP_PATH` /
    `/sys/class/power_supply/battery/temp` without spawning subprocesses. -/
def readMobileThermalTelemetry : IO MobileThermalTelemetry := do
  let mut status? : Option Nat := none
  let mut batt? : Option Nat := none
  if let some guardPath ← IO.getEnv "LINFER_VULKAN_GUARD" then
    let gp := guardPath.trimAscii.toString
    if !gp.isEmpty && gp != "off" then
      try
        let raw ← IO.FS.readFile gp
        let toks := (raw.replace "\n" " " |>.replace "\t" " " |>.replace "\r" " ").splitOn " "
          |>.filter (!·.isEmpty)
        match toks with
        | stStr :: rest =>
          if let some st := stStr.toNat? then
            if st ≤ 9 then status? := some st
          if let tStr :: _ := rest then
            batt? := parseTempTenthsToken? tStr
        | [] => pure ()
      catch _ => pure ()
  if batt?.isNone then
    let sysfsPath ← match ← IO.getEnv "LINFER_BATTERY_TEMP_PATH" with
      | some p => pure p.trimAscii.toString
      | none => pure "/sys/class/power_supply/battery/temp"
    if !sysfsPath.isEmpty && sysfsPath != "off" then
      try
        if ← System.FilePath.mk sysfsPath |>.pathExists then
          let raw ← IO.FS.readFile sysfsPath
          batt? := parseTempTenthsToken? raw
      catch _ => pure ()
  return { battTenths? := batt?, thermalStatus? := status? }

def classifyThermalTier (mob : MobileThermalTelemetry) (modelActive : Bool) : Option String :=
  if mob.battTenths?.isNone && mob.thermalStatus?.isNone then none
  else
    let st := mob.thermalStatus?.getD 0
    let bt := mob.battTenths?.getD 0
    if st ≥ 3 || bt ≥ 450 then some "guard"
    else if !modelActive then some "eco"
    else if st == 0 && (bt == 0 || bt < 400) then some "burst"
    else some "cruise"

def isMistralServeConfig (cfg : ServerConfig) : Bool :=
  cfg.tokenizer.any (·.isTekken) || cfg.runtime.any (·.dims.vocabSize == 262144)

private def dedupStrings (xs : List String) : List String :=
  xs.foldl (fun acc x => if acc.contains x then acc else acc ++ [x]) []

def activeModelIdFor (cfg : ServerConfig) : String :=
  match cfg.servedModelName? with
  | some name => if name.isEmpty then serveModelId else name
  | none => if isMistralServeConfig cfg then serveMistralModelId else serveModelId

def activeAliasesFor (cfg : ServerConfig) : List String :=
  let mid := activeModelIdFor cfg
  let pool :=
    if isMistralServeConfig cfg then serveMistralModelId :: serveMistralAliases
    else serveModelId :: serveAliases
  (dedupStrings pool).filter (· != mid)

def healthJsonWithMobile (cfg : ServerConfig) (tl : LiveTelemetry)
    (mob : MobileThermalTelemetry := {}) (modelReadyOverride? : Option Bool := none) : String :=
  let mid := activeModelIdFor cfg
  let aliases := joinComma ((activeAliasesFor cfg).map fun a => "\"" ++ jsonEscape a ++ "\"")
  let ready := match cfg.cdspProbe with
    | some r => cdspReady r
    | none => false
  let hvx := match cfg.cdspProbe with
    | some r => (r.hvxUnits >>> 8).toNat
    | none => 0
  let vtcm := match cfg.cdspProbe with
    | some r => if r.vtcmOk == 1 then 8 else 0
    | none => 0
  let modelReady := match modelReadyOverride? with
    | some b => b
    | none => cfg.runtime.isSome || cfg.asrReady || cfg.ocrReady || cfg.teiReady
  let battField := match mob.battTenths? with
    | some bt => ",\"batt_c\":" ++ formatTenthsJson bt
    | none => ""
  let tierField := match classifyThermalTier mob (modelReady && tl.state == "ready") with
    | some tier => ",\"thermal_tier\":\"" ++ jsonEscape tier ++ "\""
    | none => ""
  "{\"status\":\"ok\",\"model\":\"" ++ mid ++ "\",\"aliases\":[" ++ aliases ++
    "],\"backend\":\"lean-infer\",\"mtp_max_width\":" ++ toString mtpMaxTreeNodes ++
    ",\"prefix_cache_entries\":" ++ toString cfg.prefixEntries ++
    ",\"cdsp_ready\":" ++ (if ready then "true" else "false") ++
    ",\"hvx_units\":" ++ toString hvx ++
    ",\"vtcm_mb\":" ++ toString vtcm ++
    ",\"tokenizer_ready\":" ++ (if cfg.tokenizer.isSome then "true" else "false") ++
    ",\"model_ready\":" ++ (if modelReady then "true" else "false") ++
    ",\"asr_ready\":" ++ (if cfg.asrReady then "true" else "false") ++
    ",\"ocr_ready\":" ++ (if cfg.ocrReady then "true" else "false") ++
    ",\"tei_ready\":" ++ (if cfg.teiReady then "true" else "false") ++
    (if cfg.teiReady then ",\"model_id\":\"tomaarsen/Qwen3-Reranker-0.6B-seq-cls\",\"device\":\"cuda\"" else "") ++
    battField ++ tierField ++
    ",\"state\":\"" ++ jsonEscape tl.state ++
    "\",\"phase\":\"" ++ jsonEscape tl.phase ++
    "\",\"tok_s\":" ++ formatTenthsJson tl.tokPerSecTenths ++
    ",\"tokens_generated\":" ++ toString tl.tokensGenerated ++ "}"

def healthJsonWithTelemetry (cfg : ServerConfig) (tl : LiveTelemetry) : String :=
  healthJsonWithMobile cfg tl {} none

def healthJson (cfg : ServerConfig) : String :=
  healthJsonWithTelemetry cfg {}

def modelsJsonFor (cfg : ServerConfig) : String :=
  let mid := activeModelIdFor cfg
  let baseAliases := activeAliasesFor cfg
  let asrExtra := if cfg.asrReady then ["cohere-transcribe", "cohere-transcribe-2.0"] else []
  let ocrExtra := if cfg.ocrReady then ["lighton-ocr-3-4b", "LightOnOCR-3-4B", "thomas-handwriting-specialist"] else []
  let teiExtra := if cfg.teiReady then
    ["Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B", "Qwen3-Reranker-0.6B-seq-cls", "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"]
  else []
  "{\"object\":\"list\",\"data\":[" ++
    joinComma ((mid :: (baseAliases ++ asrExtra ++ ocrExtra ++ teiExtra)).map modelObject) ++ "]}"

def modelsJson : String :=
  modelsJsonFor { prefixEntries := 0 }

def errorJson (msg : String) : String :=
  "{\"error\":{\"message\":\"" ++ jsonEscape msg ++ "\",\"type\":\"invalid_request_error\"}}"

/-- Drop spaces, newlines, carriage returns, and tabs so `"stream" : true` still parses. -/
def stripJsonWs (s : String) : String :=
  String.ofList (s.toList.filter fun c => c != ' ' && c != '\n' && c != '\r' && c != '\t')

/-- `true` when the JSON object contains `"stream":true` with optional whitespace. -/
def jsonStreamFlag (body : String) : Bool :=
  let compact := stripJsonWs body
  (compact.splitOn "\"stream\":true").length > 1

/-- `true` when `"include_usage":true` is requested inside `stream_options`. -/
def jsonIncludeUsageFlag (body : String) : Bool :=
  let compact := stripJsonWs body
  (compact.splitOn "\"include_usage\":true").length > 1

/-- `false` only when `"enable_thinking":false` or `"reasoning_effort":"off"` / `"none"` is requested. -/
def jsonThinkingFlag (body : String) : Bool :=
  let compact := stripJsonWs body
  (compact.splitOn "\"enable_thinking\":false").length ≤ 1 &&
  (compact.splitOn "\"reasoning_effort\":\"off\"").length ≤ 1 &&
  (compact.splitOn "\"reasoning_effort\":\"none\"").length ≤ 1

/-- Extract effective Qwen4 `reasoning_effort` (`"xhigh" | "high" | "low" | "off"`). -/
def jsonReasoningEffort (body : String) : String :=
  if !jsonThinkingFlag body then "off"
  else
    let compact := stripJsonWs body
    if (compact.splitOn "\"reasoning_effort\":\"xhigh\"").length > 1 ||
       (compact.splitOn "\"reasoning_effort\":\"max\"").length > 1 then "xhigh"
    else if (compact.splitOn "\"reasoning_effort\":\"low\"").length > 1 ||
            (compact.splitOn "\"reasoning_effort\":\"minimal\"").length > 1 then "low"
    else if (compact.splitOn "\"reasoning_effort\":\"medium\"").length > 1 ||
            (compact.splitOn "\"reasoning_effort\":\"high\"").length > 1 then "high"
    else "high"

/-- Value of the first `"max_tokens":N` or `"max_completion_tokens":N` field, or `default`. -/
def jsonMaxTokens (body : String) (default : Nat) : Nat := Id.run do
  let compact := stripJsonWs body
  for key in ["\"max_completion_tokens\":", "\"max_tokens\":"] do
    let parts := compact.splitOn key
    match parts with
    | _ :: rest :: _ =>
      let digits := (rest.takeWhile fun c => '0' ≤ c && c ≤ '9')
      if let some n := digits.toNat? then
        return n
    | _ => pure ()
  return default

private def parseAsciiFloat? (s : String) : Option Float := Id.run do
  if s.isEmpty then return none
  let mut cs := s.toList
  let mut neg := false
  match cs with
  | '-' :: rest => neg := true; cs := rest
  | '+' :: rest => cs := rest
  | _ => pure ()
  let mut intPart : Nat := 0
  let mut hasDigits := false
  while !cs.isEmpty && '0' ≤ cs.head! && cs.head! ≤ '9' do
    intPart := intPart * 10 + (cs.head!.toNat - '0'.toNat)
    hasDigits := true
    cs := cs.tail!
  let mut frac : Float := 0.0
  let mut scale : Float := 0.1
  if !cs.isEmpty && cs.head! == '.' then
    cs := cs.tail!
    while !cs.isEmpty && '0' ≤ cs.head! && cs.head! ≤ '9' do
      frac := frac + Float.ofNat (cs.head!.toNat - '0'.toNat) * scale
      scale := scale * 0.1
      hasDigits := true
      cs := cs.tail!
  if !hasDigits then return none
  let mut val := Float.ofNat intPart + frac
  -- Exponent, as Python writes small numbers (1e-06); beyond 400 every Binary64 is 0 or infinite.
  if !cs.isEmpty && (cs.head! == 'e' || cs.head! == 'E') then
    cs := cs.tail!
    let small := !cs.isEmpty && cs.head! == '-'
    if !cs.isEmpty && (cs.head! == '-' || cs.head! == '+') then cs := cs.tail!
    let some e := (String.ofList (cs.takeWhile fun c => '0' ≤ c && c ≤ '9')).toNat? | return none
    if val != 0.0 then -- 0 times an infinite power is not a number
      val := val * Float.pow 10.0 (if small then -(Float.ofNat (min e 400)) else Float.ofNat (min e 400))
  return some (if neg then -val else val)

private def jsonFloatField (compact key : String) (default : Float) : Float :=
  match compact.splitOn key with
  | _ :: rest :: _ =>
    let tok := (rest.takeWhile fun c => ('0' ≤ c && c ≤ '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E').toString
    (parseAsciiFloat? tok).getD default
  | _ => default

private def jsonNatField (compact key : String) (default : Nat) : Nat :=
  match compact.splitOn key with
  | _ :: rest :: _ =>
    let tok := rest.takeWhile fun c => '0' ≤ c && c ≤ '9'
    tok.toNat?.getD default
  | _ => default

def parseSamplingParamsJson (body : String) : Qwen4Runtime.SamplingParams :=
  let compact := stripJsonWs body
  let temp := jsonFloatField compact "\"temperature\":" 0.0
  let temp := if temp > 1.0e6 then 1.0e6 else temp -- all tokens are equally likely long before; keeps the sums finite
  let topP := jsonFloatField compact "\"top_p\":" 1.0
  let minP := jsonFloatField compact "\"min_p\":" 0.0
  let topK := jsonNatField compact "\"top_k\":" 0
  let pres := jsonFloatField compact "\"presence_penalty\":" 0.0
  let freq := jsonFloatField compact "\"frequency_penalty\":" 0.0
  let seedNat := jsonNatField compact "\"seed\":" 0
  let aliasAlpha : Float :=
    if (compact.splitOn "\"model\":\"mistral-5-nano-derisked\"").length > 1 ||
       (compact.splitOn "\"model\":\"mistral-5-nano-uncensored\"").length > 1 then 1.0
    else 0.0
  let alpha := jsonFloatField compact "\"adaptation_alpha\":" aliasAlpha
  { temperature      := if temp < 0.0 then 0.0 else temp
    topP             := if topP ≤ 0.0 || topP > 1.0 then 1.0 else topP
    minP             := if minP < 0.0 then 0.0 else if minP > 1.0 then 1.0 else minP
    topK             := topK
    presencePenalty  := pres
    frequencyPenalty := freq
    seed             := seedNat.toUInt64
    reusePrompt      := (compact.splitOn "\"cache_prompt\":false").length ≤ 1
    refusalAlpha     := if alpha > 0.0 then (if alpha < 1.0 then alpha else 1.0) else 0.0 }

/-- The sentence that leads from a reasoning cut short to the answer. -/
def thinkWrapUp : String := "\n\nI have to give the solution based on the reasoning directly now.\n"

/-- Tokens requested for one loopback completion (capped at 32). -/
def requestedTokens (body : String) : Nat :=
  let n := jsonMaxTokens body 8
  if n == 0 then 1 else min n 32

/-- Tokens requested when a real `.linfer` model is loaded (capped at 32768, default 256). -/
def requestedRuntimeTokens (body : String) : Nat :=
  let n := jsonMaxTokens body 256
  if n == 0 then 1 else min n 32768

private def pushU32LE (ba : ByteArray) (v : UInt32) : ByteArray :=
  ba |>.push v.toUInt8
     |>.push (v >>> 8).toUInt8
     |>.push (v >>> 16).toUInt8
     |>.push (v >>> 24).toUInt8

/-- Resolve a single image URL / data URI / file path / base64 string into raw image bytes. -/
def resolveSingleImageBytes (u : String) : IO ByteArray := do
  let trimmed := u.trimAscii.toString
  let imgBytes ←
    if trimmed.startsWith "data:" then
      match trimmed.splitOn ";base64," with
      | _ :: b64 :: tail =>
        let payload := String.intercalate ";base64," (b64 :: tail)
        match decodeBase64Flex? payload with
        | some ba => pure ba
        | none => throw (IO.userError "invalid base64 data URI in image_url")
      | _ => throw (IO.userError "unsupported data URI in image_url (expected ;base64,)")
    else if trimmed.startsWith "http://" || trimmed.startsWith "https://" then
      let tmpPath := s!"/tmp/linfer_img_{← IO.monoNanosNow}.bin"
      try
        let res ← IO.Process.output {
          cmd := "/usr/bin/curl"
          args := #["-fsSL", "--max-time", "15", "-o", tmpPath, trimmed]
        }
        if res.exitCode != 0 then
          throw (IO.userError s!"failed to fetch image_url ({res.exitCode})")
        IO.FS.readBinFile tmpPath
      finally
        try IO.FS.removeFile tmpPath catch _ => pure ()
    else if trimmed.startsWith "file://" then
      IO.FS.readBinFile (trimmed.drop 7).toString
    else if trimmed.startsWith "/" then
      IO.FS.readBinFile trimmed
    else
      match decodeBase64Flex? trimmed with
      | some ba => pure ba
      | none => throw (IO.userError "unrecognized image_url scheme")
  if imgBytes.isEmpty then
    throw (IO.userError "empty image payload")
  return imgBytes

/-- Resolve `image_url` entries (`data:image/...;base64,...`, `file://...`, local path, or `http(s)://...`)
    into the length-prefixed `imagesBlob` consumed by `residentPrefillMm`. -/
def resolveImagesBlob (urls : List String) : IO ByteArray := do
  if urls.isEmpty then return ByteArray.empty
  let mut out := pushU32LE ByteArray.empty urls.length.toUInt32
  for u in urls do
    let imgBytes ← resolveSingleImageBytes u
    out := pushU32LE out imgBytes.size.toUInt32
    out := out ++ imgBytes
  return out

def maxServeBodyBytes : Nat := 67108864 -- 64 MiB (multimodal base64 images, 64k+ tool contexts, audio uploads)

/-- Resolve the response `"model"` field: echoes a valid requested alias (`qwen4-35b-a3b-heretic-v3`,
    `qwen4-35b-a3b-linfer`, `heretic-v3`, `qwen4-35b-a3b-tri`, `ternary-bonsai-2.5-27b`, etc.) when
    present in `body`, otherwise defaults to `activeModelIdFor cfg`. -/
def responseModelIdFor (cfg : ServerConfig) (body : String) : String :=
  let mid := activeModelIdFor cfg
  let allowed := mid :: activeAliasesFor cfg
  let compact := stripJsonWs body
  match compact.splitOn "\"model\":\"" with
  | _ :: rest :: _ =>
    let reqModel := (rest.takeWhile fun c => c != '"' && c != '\\').toString
    if allowed.contains reqModel then reqModel else mid
  | _ => mid

def completionTextJson (text : String) (modelId : String := serveModelId) : String :=
  "{\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion\",\"model\":\"" ++ jsonEscape modelId ++
    "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" ++
    jsonEscape text ++ "\"},\"finish_reason\":\"stop\"}]}"

private def formatToolCallsJson (tcs : List (String × String)) : String := Id.run do
  let mut items : Array String := #[]
  let mut idx := 0
  for (fnName, argsJson) in tcs do
    items := items.push (
      "{\"id\":\"call_" ++ toString idx ++ "\",\"type\":\"function\",\"function\":{\"name\":\"" ++
      jsonEscape fnName ++ "\",\"arguments\":\"" ++ jsonEscape argsJson ++ "\"}}")
    idx := idx + 1
  return "[" ++ joinComma items.toList ++ "]"

private def cachedTokensField (st : Qwen4Runtime.RuntimeGenStats) : String :=
  ",\"prompt_tokens_details\":{\"cached_tokens\":" ++ toString st.reusedTokens ++ "}"

def completionParsedWithStatsJson (parsed : ParsedAssistantResponse) (st : Qwen4Runtime.RuntimeGenStats)
    (maxNewTokens : Nat) (modelId : String := serveModelId) : String :=
  let preMs := max st.prefillMs 1
  let decTenths := Qwen4Runtime.decodeRateTenths st.emittedTokens st.decodeMs
  let preTenths := ((st.promptTokens - st.reusedTokens) * 10000) / preMs
  let hasTools := !parsed.toolCalls.isEmpty
  let finishReason :=
    if hasTools then "tool_calls"
    else if st.emittedTokens ≥ maxNewTokens then "length"
    else "stop"
  let reasoningField := match parsed.reasoning? with
    | some r => ",\"reasoning_content\":\"" ++ jsonEscape r ++ "\""
    | none => ""
  let toolsField := if hasTools then ",\"tool_calls\":" ++ formatToolCallsJson parsed.toolCalls else ""
  let contentField :=
    if hasTools && parsed.content.isEmpty then "\"content\":null"
    else "\"content\":\"" ++ jsonEscape parsed.content ++ "\""
  "{\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion\",\"model\":\"" ++ jsonEscape modelId ++
    "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"," ++ contentField ++
    reasoningField ++ toolsField ++ "},\"finish_reason\":\"" ++ finishReason ++ "\"}]," ++
    "\"usage\":{\"prompt_tokens\":" ++ toString st.promptTokens ++
    ",\"completion_tokens\":" ++ toString st.emittedTokens ++
    ",\"total_tokens\":" ++ toString (st.promptTokens + st.emittedTokens) ++ cachedTokensField st ++ "}," ++
    "\"linfer_telemetry\":{\"prefill_ms\":" ++ toString st.prefillMs ++
    ",\"decode_ms\":" ++ toString st.decodeMs ++
    ",\"prefill_tok_s\":" ++ formatTenthsJson preTenths ++
    ",\"decode_tok_s\":" ++ formatTenthsJson decTenths ++
    ",\"mtp_steps\":" ++ toString st.mtpSteps ++
    ",\"mtp_drafted\":" ++ toString st.mtpDrafted ++
    ",\"mtp_accepted\":" ++ toString st.mtpAccepted ++ "}}"

def completionTextWithStatsJson (text : String) (st : Qwen4Runtime.RuntimeGenStats)
    (modelId : String := serveModelId) : String :=
  completionParsedWithStatsJson { content := text } st (st.emittedTokens + 1) modelId

def completionJson (tokens : List Nat) (modelId : String := serveModelId) : String :=
  completionTextJson (natListJson tokens) modelId

def sseTextChunk (piece : String) (finish : Bool) (modelId : String := serveModelId) : String :=
  let finishField := if finish then ",\"finish_reason\":\"stop\"" else ""
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    jsonEscape modelId ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" ++
    jsonEscape piece ++ "\"}" ++ finishField ++ "}]}\n\n"

def sseReasoningChunk (piece : String) (modelId : String := serveModelId) : String :=
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    jsonEscape modelId ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" ++
    jsonEscape piece ++ "\"},\"finish_reason\":null}]}\n\n"

def sseRoleChunk (modelId : String := serveModelId) : String :=
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    jsonEscape modelId ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n"

def sseToolCallChunk (idx : Nat) (fnName argsJson : String) (modelId : String := serveModelId) : String :=
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    jsonEscape modelId ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" ++
    toString idx ++ ",\"id\":\"call_" ++ toString idx ++
    "\",\"type\":\"function\",\"function\":{\"name\":\"" ++ jsonEscape fnName ++
    "\",\"arguments\":\"" ++ jsonEscape argsJson ++ "\"}}]},\"finish_reason\":null}]}\n\n"

def sseFinishChunk (reason : String) (modelId : String := serveModelId) : String :=
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    jsonEscape modelId ++ "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" ++
    jsonEscape reason ++ "\"}]}\n\n"

def sseUsageChunk (st : Qwen4Runtime.RuntimeGenStats) (modelId : String := serveModelId) : String :=
  "data: {\"id\":\"chatcmpl-linfer\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++
    jsonEscape modelId ++ "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" ++ toString st.promptTokens ++
    ",\"completion_tokens\":" ++ toString st.emittedTokens ++
    ",\"total_tokens\":" ++ toString (st.promptTokens + st.emittedTokens) ++ cachedTokensField st ++ "}}\n\n"

def sseChunk (tokens : List Nat) (finish : Bool) (modelId : String := serveModelId) : String :=
  sseTextChunk (natListJson tokens) finish modelId

/-- SSE body: one chunk per emitted token, then the stop chunk, then `[DONE]`. -/
def sseBody (tokens : List Nat) (modelId : String := serveModelId) : String :=
  (tokens.map fun t => sseChunk [t] false modelId).foldl (· ++ ·) "" ++
    sseChunk [] true modelId ++
    "data: [DONE]\n\n"

def sseDecodedBody (tok : Qwen4Tokenizer) (tokens : List Nat) (modelId : String := serveModelId) : String := Id.run do
  let valid := truncateAtStopToken tok tokens
  let mut pending := ByteArray.empty
  let mut chunks := ""
  for t in valid do
    let tid := t.toUInt32
    if !isSpecialTokenId tok tid then
      if h : tid.toNat < tok.idToBytes.size then
        pending := pending ++ tok.idToBytes[tid.toNat]
        let (ready, rem) := splitCompleteUtf8Prefix pending
        pending := rem
        if !ready.isEmpty then
          let piece := String.fromUTF8Lossy ready
          if !piece.isEmpty then
            chunks := chunks ++ sseTextChunk piece false modelId
  if !pending.isEmpty then
    let tail := String.fromUTF8Lossy pending
    if !tail.isEmpty then
      chunks := chunks ++ sseTextChunk tail false modelId
  return chunks ++ sseTextChunk "" true modelId ++ "data: [DONE]\n\n"

/-- Decode up to `count` loopback tokens seeded from `promptIds`, halting early on Qwen4 stop tokens. -/
def decodeTokensSeeded (promptIds : Array UInt32) (width count : Nat)
    (tok? : Option Qwen4Tokenizer := none) : List Nat :=
  let isStop (t : Nat) : Bool :=
    match tok? with
    | some tok => isQwen4StopToken tok t.toUInt32
    | none => t == qwen4ImEndId.toNat || t == qwen4EndOfTextId.toNat
  let rec takeUntilStop : List Nat → List Nat
    | [] => []
    | x :: xs => if isStop x then [] else x :: takeUntilStop xs
  if count == 0 then []
  else if promptIds.isEmpty then takeUntilStop (decodeTokens width count)
  else
    let seedHist := promptIds.toList.map (·.toNat)
    let first := loopbackNext seedHist
    if isStop first then []
    else
      let rec go (fuel : Nat) (gen : List Nat) : List Nat :=
        match fuel with
        | 0 => gen
        | fuel + 1 =>
          if gen.length >= count then gen
          else
            let rawStep := mtpStep (seedHist ++ gen) (min width (count - gen.length))
            let cleanStep := takeUntilStop rawStep
            if cleanStep.length < rawStep.length then
              gen ++ cleanStep
            else
              go fuel (gen ++ cleanStep)
      (go count [first]).take count

abbrev ServeState := ServerConfig

structure AsrFormRequest where
  fileBytes      : ByteArray := ByteArray.empty
  language       : String := ""
  responseFormat : String := "json"
  wantWords      : Bool := false
  cleanMode      : Bool := false
  stream         : Bool := false

structure AsrTimedWord where
  word    : String
  startCs : Nat
  endCs   : Nat

structure AsrDecodedPacket where
  wasAuto      : Bool
  durationMs   : Nat
  detectedLang : String
  text         : String
  words        : Array AsrTimedWord

private def readU32LE (ba : ByteArray) (off : Nat) : Nat :=
  if off + 4 > ba.size then 0
  else
    (ba.get! off).toNat +
    ((ba.get! (off + 1)).toNat <<< 8) +
    ((ba.get! (off + 2)).toNat <<< 16) +
    ((ba.get! (off + 3)).toNat <<< 24)

private def decodeAsrPacket (pkt : ByteArray) : AsrDecodedPacket := Id.run do
  if pkt.size < 20 then
    return { wasAuto := true, durationMs := 0, detectedLang := "en", text := "", words := #[] }
  let wasAuto := readU32LE pkt 0 != 0
  let durMs := readU32LE pkt 4
  let langLen := readU32LE pkt 8
  let textLen := readU32LE pkt 12
  let nWords := readU32LE pkt 16
  let mut off := 20
  let lang :=
    if off + langLen ≤ pkt.size then String.fromUTF8Lossy (pkt.extract off (off + langLen)) else "en"
  off := off + langLen
  let txt :=
    if off + textLen ≤ pkt.size then String.fromUTF8Lossy (pkt.extract off (off + textLen)) else ""
  off := off + textLen
  let mut words : Array AsrTimedWord := #[]
  for _ in [:nWords] do
    if off + 12 ≤ pkt.size then
      let scs := readU32LE pkt off
      let ecs := readU32LE pkt (off + 4)
      let wl := readU32LE pkt (off + 8)
      off := off + 12
      if off + wl ≤ pkt.size then
        let w := String.fromUTF8Lossy (pkt.extract off (off + wl))
        words := words.push { word := w, startCs := scs, endCs := ecs }
        off := off + wl
  return { wasAuto := wasAuto, durationMs := durMs, detectedLang := lang, text := txt, words := words }

private def formatCentisec (cs : Nat) : String :=
  let s := cs / 100
  let rem := cs % 100
  let pad := if rem < 10 then "0" else ""
  s!"{s}.{pad}{rem}"

private def formatMillisec (ms : Nat) : String :=
  let s := ms / 1000
  let rem := ms % 1000
  let pad := if rem < 10 then "00" else if rem < 100 then "0" else ""
  s!"{s}.{pad}{rem}"

private def findSubBytes? (hay needle : ByteArray) (start : Nat) : Option Nat := Id.run do
  if needle.isEmpty || start + needle.size > hay.size then return none
  let b0 := needle.get! 0
  let last := hay.size - needle.size
  for i in [start : last + 1] do
    if hay.get! i == b0 then
      let mut ok := true
      for j in [1 : needle.size] do
        if hay.get! (i + j) != needle.get! j then
          ok := false
          break
      if ok then return some i
  return none

private def extractMultipartBoundary? (headers : Array (String × String)) : Option String := Id.run do
  for (k, v) in headers do
    if asciiEqIgnoreCase k "content-type" then
      let parts := v.splitOn "boundary="
      match parts with
      | _ :: b :: _ =>
        let raw := (b.splitOn ";" |>.headD b).trimAscii.toString
        let clean :=
          if raw.startsWith "\"" && raw.endsWith "\"" && raw.length ≥ 2 then
            ((raw.drop 1).dropEnd 1).toString
          else raw
        if !clean.isEmpty then return some clean
      | _ => pure ()
  return none

private def extractFormFieldName? (partHeaders : String) : Option String := Id.run do
  for ln in partHeaders.splitOn "\r\n" do
    let low := ln.toLower
    if low.startsWith "content-disposition:" then
      match ln.splitOn "name=\"" with
      | _ :: rest :: _ =>
        let nm := rest.splitOn "\"" |>.headD ""
        if !nm.isEmpty then return some nm
      | _ => pure ()
  return none

private def parseAsrMultipart? (headers : Array (String × String)) (rawBody : ByteArray) : Option AsrFormRequest := Id.run do
  let some boundary := extractMultipartBoundary? headers | return none
  let delim := ("--" ++ boundary).toUTF8
  let crlf2 := "\r\n\r\n".toUTF8
  let some firstPos := findSubBytes? rawBody delim 0 | return none
  let mut pos := firstPos + delim.size
  let mut out : AsrFormRequest := {}
  let mut safety := 0
  while pos + 2 ≤ rawBody.size && safety < 64 do
    safety := safety + 1
    if rawBody.get! pos == 45 && rawBody.get! (pos + 1) == 45 then
      break
    if rawBody.get! pos == 13 && rawBody.get! (pos + 1) == 10 then
      pos := pos + 2
    let some hdrEnd := findSubBytes? rawBody crlf2 pos | break
    let hdrStr := String.fromUTF8Lossy (rawBody.extract pos hdrEnd)
    let valStart := hdrEnd + 4
    let nextDelim? := findSubBytes? rawBody delim valStart
    let valEndRaw := match nextDelim? with | some nd => nd | none => rawBody.size
    let valEnd :=
      if valEndRaw ≥ valStart + 2 &&
         rawBody.get! (valEndRaw - 2) == 13 &&
         rawBody.get! (valEndRaw - 1) == 10 then
        valEndRaw - 2
      else valEndRaw
    if let some name := extractFormFieldName? hdrStr then
      let sliceBytes := rawBody.extract valStart valEnd
      if name == "file" then
        out := { out with fileBytes := sliceBytes }
      else
        let vStr := (String.fromUTF8Lossy sliceBytes).trimAscii.toString
        if name == "language" then
          out := { out with language := vStr }
        else if name == "response_format" then
          out := { out with responseFormat := vStr.toLower }
        else if name == "timestamp_granularities[]" || name == "timestamp_granularities" then
          if vStr.toLower == "word" then out := { out with wantWords := true }
        else if name == "transcript_mode" then
          if vStr.toLower == "clean" then out := { out with cleanMode := true }
        else if name == "stream" then
          let vl := vStr.toLower
          if vl == "true" || vl == "1" then out := { out with stream := true }
    match nextDelim? with
    | some nd => pos := nd + delim.size
    | none => break
  if out.fileBytes.isEmpty then return none
  if out.responseFormat == "verbose_json" then
    out := { out with wantWords := true }
  return some out

private def asrSparkHeaders (pkt : AsrDecodedPacket) : Array (String × String) :=
  let src := if pkt.wasAuto then "auto" else "explicit"
  let base := #[
    ("X-Spark-Language-Source", src),
    ("X-Spark-Audio-Duration-Seconds", formatMillisec pkt.durationMs)
  ]
  if pkt.detectedLang.isEmpty then base
  else #[("X-Spark-Detected-Language", pkt.detectedLang)] ++ base

private def formatAsrBody (form : AsrFormRequest) (pkt : AsrDecodedPacket) : (String × String) :=
  if form.responseFormat == "text" then
    ("text/plain; charset=utf-8", pkt.text)
  else if form.responseFormat == "verbose_json" || form.wantWords then
    let wordsJson := joinComma (pkt.words.toList.map fun w =>
      "{\"word\":\"" ++ jsonEscape w.word ++
      "\",\"start\":" ++ formatCentisec w.startCs ++
      ",\"end\":" ++ formatCentisec w.endCs ++ "}")
    let durStr := formatMillisec pkt.durationMs
    let body :=
      "{\"task\":\"transcribe\",\"language\":\"" ++ jsonEscape pkt.detectedLang ++
      "\",\"duration\":" ++ durStr ++
      ",\"text\":\"" ++ jsonEscape pkt.text ++
      "\",\"words\":[" ++ wordsJson ++ "]" ++
      ",\"usage\":{\"type\":\"duration\",\"seconds\":" ++ durStr ++ "}}"
    ("application/json", body)
  else
    ("application/json", "{\"text\":\"" ++ jsonEscape pkt.text ++ "\"}")

private def runAsrHttp (state : ServeState) (req : HttpRequest) : IO (HttpResponse × Array (String × String)) := do
  if !state.asrReady then
    return (HttpResponse.json 503 (errorJson "ASR model not loaded (--asr-model)"), #[])
  let rawBytes := req.bodySlice.ba.extract req.bodySlice.off (req.bodySlice.off + req.bodySlice.len)
  let some form := parseAsrMultipart? req.headers rawBytes
    | return (HttpResponse.json 400 (errorJson "expected multipart/form-data with non-empty 'file'"), #[])
  try
    let pktRaw ← asrTranscribe form.fileBytes form.language
      (if form.cleanMode then 1 else 0) (if form.wantWords then 1 else 0) 0
    let pkt := decodeAsrPacket pktRaw
    let (ctype, bodyStr) := formatAsrBody form pkt
    return ({ status := 200, contentType := ctype, body := bodyStr.toUTF8 }, asrSparkHeaders pkt)
  catch e =>
    return (HttpResponse.json 400 (errorJson (toString e)), #[])

private def writeResponseWithExtraHeaders (fd : Fd) (resp : HttpResponse) (extra : Array (String × String)) : IO Unit := do
  if extra.isEmpty then
    discard <| writeAll fd resp.toWireBytes false
  else
    let statusText := if resp.status == 200 then "OK" else "Bad Request"
    let mut head :=
      s!"HTTP/1.1 {resp.status} {statusText}\r\n" ++
      s!"Content-Type: {resp.contentType}\r\n" ++
      s!"Content-Length: {resp.body.size}\r\n"
    for (k, v) in extra do
      head := head ++ s!"{k}: {v}\r\n"
    head := head ++ "Connection: close\r\n\r\n"
    discard <| writeAll fd (head.toUTF8 ++ resp.body) false

structure OcrFormRequest where
  imgBytes       : ByteArray := ByteArray.empty
  maxTokens      : Nat := 1024
  maxEdge        : Nat := 1024
  loraOverride   : String := ""
  responseFormat : String := "json"

structure OcrDecodedPacket where
  visualTokens     : Nat
  promptTokens     : Nat
  completionTokens : Nat
  verifySteps      : Nat
  loraActive       : Bool
  vitUs            : Nat
  prefillUs        : Nat
  decodeUs         : Nat
  elapsedUs        : Nat
  loraName         : String
  text             : String

private def decodeOcrPacket (pkt : ByteArray) : OcrDecodedPacket := Id.run do
  if pkt.size < 44 then
    return { visualTokens := 0, promptTokens := 0, completionTokens := 0, verifySteps := 0,
             loraActive := false, vitUs := 0, prefillUs := 0, decodeUs := 0, elapsedUs := 0,
             loraName := "", text := "" }
  let nvis := readU32LE pkt 0
  let ptok := readU32LE pkt 4
  let gtok := readU32LE pkt 8
  let step := readU32LE pkt 12
  let lact := readU32LE pkt 16 != 0
  let vitU := readU32LE pkt 20
  let pfU  := readU32LE pkt 24
  let decU := readU32LE pkt 28
  let totU := readU32LE pkt 32
  let lnL  := readU32LE pkt 36
  let txL  := readU32LE pkt 40
  let ln :=
    if 44 + lnL ≤ pkt.size then String.fromUTF8Lossy (pkt.extract 44 (44 + lnL)) else ""
  let txOff := 44 + lnL
  let tx :=
    if txOff + txL ≤ pkt.size then String.fromUTF8Lossy (pkt.extract txOff (txOff + txL)) else ""
  return { visualTokens := nvis, promptTokens := ptok, completionTokens := gtok,
           verifySteps := step, loraActive := lact, vitUs := vitU, prefillUs := pfU,
           decodeUs := decU, elapsedUs := totU, loraName := ln, text := tx }

private def formatMicrosecMs (us : Nat) : String :=
  let tenths := (us + 50) / 100
  toString (tenths / 10) ++ "." ++ toString (tenths % 10)

private def extractJsonStringField? (body field : String) : Option String := Id.run do
  let pat := "\"" ++ field ++ "\""
  match body.splitOn pat with
  | _ :: afterKey :: _ =>
    let rest0 := afterKey.trimAscii.toString
    if !rest0.startsWith ":" then return none
    let rest1 := (rest0.drop 1).trimAscii.toString
    if !rest1.startsWith "\"" then return none
    let mut cs : List Char := (rest1.drop 1).toString.toList
    let mut out : Array Char := #[]
    let mut closed := false
    while !cs.isEmpty && !closed do
      let c := cs.head!
      cs := cs.tail!
      if c == '"' then
        closed := true
      else if c == '\\' && !cs.isEmpty then
        let n := cs.head!
        cs := cs.tail!
        if n == 'n' then out := out.push '\n'
        else if n == 'r' then out := out.push '\r'
        else if n == 't' then out := out.push '\t'
        else out := out.push n
      else
        out := out.push c
    if closed then return some (String.ofList out.toList) else return none
  | _ => return none

private def parseOcrMultipart? (headers : Array (String × String)) (rawBody : ByteArray) : Option OcrFormRequest := Id.run do
  let some boundary := extractMultipartBoundary? headers | return none
  let delim := ("--" ++ boundary).toUTF8
  let crlf2 := "\r\n\r\n".toUTF8
  let some firstPos := findSubBytes? rawBody delim 0 | return none
  let mut pos := firstPos + delim.size
  let mut out : OcrFormRequest := {}
  let mut safety := 0
  while pos + 2 ≤ rawBody.size && safety < 64 do
    safety := safety + 1
    if rawBody.get! pos == 45 && rawBody.get! (pos + 1) == 45 then break
    if rawBody.get! pos == 13 && rawBody.get! (pos + 1) == 10 then pos := pos + 2
    let some hdrEnd := findSubBytes? rawBody crlf2 pos | break
    let hdrStr := String.fromUTF8Lossy (rawBody.extract pos hdrEnd)
    let valStart := hdrEnd + 4
    let nextDelim? := findSubBytes? rawBody delim valStart
    let valEndRaw := match nextDelim? with | some nd => nd | none => rawBody.size
    let valEnd :=
      if valEndRaw ≥ valStart + 2 &&
         rawBody.get! (valEndRaw - 2) == 13 &&
         rawBody.get! (valEndRaw - 1) == 10 then valEndRaw - 2
      else valEndRaw
    if let some name := extractFormFieldName? hdrStr then
      let sliceBytes := rawBody.extract valStart valEnd
      if name == "file" || name == "image" then
        out := { out with imgBytes := sliceBytes }
      else
        let vStr := (String.fromUTF8Lossy sliceBytes).trimAscii.toString
        if name == "max_tokens" then
          out := { out with maxTokens := vStr.toNat?.getD out.maxTokens }
        else if name == "max_edge" then
          out := { out with maxEdge := vStr.toNat?.getD out.maxEdge }
        else if name == "lora_path" then
          out := { out with loraOverride := vStr }
        else if name == "response_format" then
          out := { out with responseFormat := vStr.toLower }
    match nextDelim? with
    | some nd => pos := nd + delim.size
    | none => break
  if out.imgBytes.isEmpty then return none
  return some out

private def formatOcrJson (pkt : OcrDecodedPacket) : String :=
  let lines := if pkt.text.isEmpty then [] else pkt.text.splitOn "\n"
  let linesJson := joinComma (lines.map fun l => "\"" ++ jsonEscape l ++ "\"")
  "{\"text\":\"" ++ jsonEscape pkt.text ++
  "\",\"lines\":[" ++ linesJson ++ "]" ++
  ",\"model\":\"lighton-ocr-3-4b\",\"device\":\"cuda\"" ++
  ",\"lora_active\":" ++ (if pkt.loraActive then "true" else "false") ++
  ",\"lora_name\":\"" ++ jsonEscape pkt.loraName ++ "\"" ++
  ",\"visual_tokens\":" ++ toString pkt.visualTokens ++
  ",\"prompt_tokens\":" ++ toString pkt.promptTokens ++
  ",\"completion_tokens\":" ++ toString pkt.completionTokens ++
  ",\"verify_steps\":" ++ toString pkt.verifySteps ++
  ",\"vit_ms\":" ++ formatMicrosecMs pkt.vitUs ++
  ",\"prefill_ms\":" ++ formatMicrosecMs pkt.prefillUs ++
  ",\"decode_ms\":" ++ formatMicrosecMs pkt.decodeUs ++
  ",\"elapsed_ms\":" ++ formatMicrosecMs pkt.elapsedUs ++ "}"

private def parseOcrRequest (req : HttpRequest) : IO OcrFormRequest := do
  let rawBytes := req.bodySlice.ba.extract req.bodySlice.off (req.bodySlice.off + req.bodySlice.len)
  if rawBytes.isEmpty then
    throw (IO.userError "empty OCR request body")
  if let some form := parseOcrMultipart? req.headers rawBytes then
    return form
  let bodyStr := req.bodySlice.toStringLossy
  let trimmed := bodyStr.trimAscii.toString
  if trimmed.startsWith "{" then
    let compact := stripJsonWs bodyStr
    let maxTok := jsonMaxTokens bodyStr 1024
    let maxEdge := jsonNatField compact "\"max_edge\":" 1024
    let respFmt := (extractJsonStringField? bodyStr "response_format" |>.getD "json").toLower
    let loraOv := match extractJsonStringField? bodyStr "lora_path" with
      | some lp => if lp.isEmpty then "__NONE__" else lp
      | none => ""
    let imgSpec? :=
      match extractJsonStringField? bodyStr "image_base64" with
      | some s => some s
      | none =>
        match extractJsonStringField? bodyStr "image_url" with
        | some s => some s
        | none =>
          match extractJsonStringField? bodyStr "image_path" with
          | some s => some s
          | none => extractJsonStringField? bodyStr "file"
    let some imgSpec := imgSpec?
      | throw (IO.userError "JSON /v1/ocr requires 'image_base64', 'image_url', or 'image_path'")
    let imgBytes ← resolveSingleImageBytes imgSpec
    return { imgBytes := imgBytes, maxTokens := maxTok, maxEdge := maxEdge,
             loraOverride := loraOv, responseFormat := respFmt }
  return { imgBytes := rawBytes }

private def runOcrHttp (state : ServeState) (req : HttpRequest) : IO HttpResponse := do
  if !state.ocrReady then
    return HttpResponse.json 503 (errorJson "OCR model not loaded (--ocr-model)")
  try
    let form ← parseOcrRequest req
    let rawPkt ← ocrRun form.imgBytes form.maxTokens.toUInt32 form.maxEdge.toUInt32 form.loraOverride 0
    let pkt := decodeOcrPacket rawPkt
    if form.responseFormat == "text" then
      return { status := 200, contentType := "text/plain; charset=utf-8", body := pkt.text.toUTF8 }
    else
      return HttpResponse.json 200 (formatOcrJson pkt)
  catch e =>
    return HttpResponse.json 400 (errorJson (toString e))

private def runOcrLoraReloadHttp (state : ServeState) (req : HttpRequest) : IO HttpResponse := do
  if !state.ocrReady then
    return HttpResponse.json 503 (errorJson "OCR model not loaded (--ocr-model)")
  let bodyStr := req.bodySlice.toStringLossy
  let trimmed := bodyStr.trimAscii.toString
  if !trimmed.isEmpty && (!trimmed.startsWith "{" || !trimmed.endsWith "}") then
    return HttpResponse.json 400 (errorJson "expected JSON body {\"lora_path\": \"...\"}")
  let loraPath :=
    if trimmed.isEmpty then "__CURRENT__"
    else match extractJsonStringField? bodyStr "lora_path" with
      | some p => p
      | none => "__CURRENT__"
  try
    let info ← ocrReloadLora loraPath 1
    let active := info.startsWith "1:"
    let lname := if info.length ≥ 2 then (info.drop 2).toString else ""
    let respJson :=
      "{\"status\":\"ok\",\"lora_active\":" ++ (if active then "true" else "false") ++
      ",\"lora_name\":\"" ++ jsonEscape lname ++
      "\",\"lora_path\":\"" ++ jsonEscape loraPath ++ "\"}"
    return HttpResponse.json 200 respJson
  catch e =>
    return HttpResponse.json 400 (errorJson (toString e))

private def formatOcrChatCompletionJson (pkt : OcrDecodedPacket) : String :=
  "{\"id\":\"chatcmpl-ocr\",\"object\":\"chat.completion\",\"model\":\"lighton-ocr-3-4b\"," ++
  "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" ++
  jsonEscape pkt.text ++ "\"},\"finish_reason\":\"stop\"}]," ++
  "\"usage\":{\"prompt_tokens\":" ++ toString pkt.promptTokens ++
  ",\"completion_tokens\":" ++ toString pkt.completionTokens ++
  ",\"total_tokens\":" ++ toString (pkt.promptTokens + pkt.completionTokens) ++ "}," ++
  "\"linfer_telemetry\":{\"vit_ms\":" ++ formatMicrosecMs pkt.vitUs ++
  ",\"prefill_ms\":" ++ formatMicrosecMs pkt.prefillUs ++
  ",\"decode_ms\":" ++ formatMicrosecMs pkt.decodeUs ++
  ",\"elapsed_ms\":" ++ formatMicrosecMs pkt.elapsedUs ++
  ",\"verify_steps\":" ++ toString pkt.verifySteps ++
  ",\"lora_active\":" ++ (if pkt.loraActive then "true" else "false") ++
  ",\"lora_name\":\"" ++ jsonEscape pkt.loraName ++ "\"}}"

/-! TEI (`/info`, `/rerank`, `/embed`) and OpenAI (`/v1/embeddings`) HTTP handlers for shared Qwen3-0.6B. -/

private def teiSkipWs (b : ByteArray) (idx : Nat) : Nat := Id.run do
  let mut i := idx
  while i < b.size do
    let c := b.get! i
    if c == 32 || c == 9 || c == 10 || c == 13 then
      i := i + 1
    else
      break
  return i

private def teiHexDigit? (c : UInt8) : Option Nat :=
  if 48 ≤ c && c ≤ 57 then some (c.toNat - 48)
  else if 97 ≤ c && c ≤ 102 then some (c.toNat - 87)
  else if 65 ≤ c && c ≤ 70 then some (c.toNat - 55)
  else none

private def teiPushUtf8Codepoint (out : ByteArray) (cp : Nat) : ByteArray :=
  if cp < 0x80 then
    out.push cp.toUInt8
  else if cp < 0x800 then
    (out.push (0xC0 + (cp >>> 6)).toUInt8).push (0x80 + (cp &&& 0x3F)).toUInt8
  else if cp < 0x10000 then
    ((out.push (0xE0 + (cp >>> 12)).toUInt8).push (0x80 + ((cp >>> 6) &&& 0x3F)).toUInt8).push
      (0x80 + (cp &&& 0x3F)).toUInt8
  else
    (((out.push (0xF0 + (cp >>> 18)).toUInt8).push (0x80 + ((cp >>> 12) &&& 0x3F)).toUInt8).push
      (0x80 + ((cp >>> 6) &&& 0x3F)).toUInt8).push (0x80 + (cp &&& 0x3F)).toUInt8

private def teiParseHex4? (b : ByteArray) (i : Nat) : Option Nat := do
  if i + 4 > b.size then none
  let d0 ← teiHexDigit? (b.get! i)
  let d1 ← teiHexDigit? (b.get! (i + 1))
  let d2 ← teiHexDigit? (b.get! (i + 2))
  let d3 ← teiHexDigit? (b.get! (i + 3))
  some (((d0 * 16 + d1) * 16 + d2) * 16 + d3)

private def teiParseJsonStringAt? (b : ByteArray) (idx : Nat) : Option (String × Nat) := Id.run do
  let i0 := teiSkipWs b idx
  if i0 ≥ b.size || b.get! i0 != 34 then return none
  let mut i := i0 + 1
  let mut out := ByteArray.empty
  while i < b.size do
    let c := b.get! i
    if c == 34 then
      return some (String.fromUTF8Lossy out, i + 1)
    else if c == 92 then
      if i + 1 ≥ b.size then return none
      let e := b.get! (i + 1)
      i := i + 2
      if e == 34 then out := out.push 34
      else if e == 92 then out := out.push 92
      else if e == 47 then out := out.push 47
      else if e == 98 then out := out.push 8
      else if e == 102 then out := out.push 12
      else if e == 110 then out := out.push 10
      else if e == 114 then out := out.push 13
      else if e == 116 then out := out.push 9
      else if e == 117 then
        let some u1 := teiParseHex4? b i | return none
        i := i + 4
        if 0xD800 ≤ u1 && u1 ≤ 0xDBFF && i + 6 ≤ b.size && b.get! i == 92 && b.get! (i + 1) == 117 then
          if let some u2 := teiParseHex4? b (i + 2) then
            if 0xDC00 ≤ u2 && u2 ≤ 0xDFFF then
              i := i + 6
              let cp := 0x10000 + ((u1 - 0xD800) <<< 10) + (u2 - 0xDC00)
              out := teiPushUtf8Codepoint out cp
            else
              out := teiPushUtf8Codepoint out 0xFFFD
          else
            return none
        else
          out := teiPushUtf8Codepoint out u1
      else
        out := out.push e
    else
      out := out.push c
      i := i + 1
  return none

private def teiSkipJsonValue? (b : ByteArray) (idx : Nat) : Option Nat := Id.run do
  let i0 := teiSkipWs b idx
  if i0 ≥ b.size then return none
  let c0 := b.get! i0
  if c0 == 34 then
    match teiParseJsonStringAt? b i0 with
    | some (_, nxt) => return some nxt
    | none => return none
  if c0 == 123 || c0 == 91 then
    let mut depth : Nat := 1
    let mut i := i0 + 1
    while i < b.size && depth > 0 do
      let c := b.get! i
      if c == 34 then
        match teiParseJsonStringAt? b i with
        | some (_, nxt) => i := nxt
        | none => return none
      else if c == 123 || c == 91 then
        depth := depth + 1
        i := i + 1
      else if c == 125 || c == 93 then
        depth := depth - 1
        i := i + 1
      else
        i := i + 1
    if depth == 0 then return some i else return none
  let mut i := i0
  while i < b.size do
    let c := b.get! i
    if c == 44 || c == 125 || c == 93 || c == 32 || c == 9 || c == 10 || c == 13 then
      break
    i := i + 1
  if i > i0 then return some i else return none

/-- Locate the value byte-offset of a top-level field in a JSON object `{ ... }`.
    Returns `Except.error` if the outer JSON object is malformed. -/
private def teiTopLevelFields (b : ByteArray) : Except String (Array (String × Nat)) := Id.run do
  let i0 := teiSkipWs b 0
  if i0 ≥ b.size || b.get! i0 != 123 then
    return .error "JSON object body required"
  let mut i := teiSkipWs b (i0 + 1)
  let mut out : Array (String × Nat) := #[]
  if i < b.size && b.get! i == 125 then
    let endIdx := teiSkipWs b (i + 1)
    if endIdx == b.size then return .ok out else return .error "trailing bytes after JSON object"
  let mut done := false
  let mut steps : Nat := 0
  while i < b.size && !done && steps ≤ b.size do
    steps := steps + 1
    let some (key, afterKey) := teiParseJsonStringAt? b i
      | return .error "malformed JSON object key"
    let colonIdx := teiSkipWs b afterKey
    if colonIdx ≥ b.size || b.get! colonIdx != 58 then
      return .error "expected ':' after JSON key"
    let valIdx := teiSkipWs b (colonIdx + 1)
    out := out.push (key, valIdx)
    let some afterVal := teiSkipJsonValue? b valIdx
      | return .error s!"malformed JSON value for '{key}'"
    let sepIdx := teiSkipWs b afterVal
    if sepIdx ≥ b.size then
      return .error "unterminated JSON object"
    let sep := b.get! sepIdx
    if sep == 44 then
      i := teiSkipWs b (sepIdx + 1)
    else if sep == 125 then
      let endIdx := teiSkipWs b (sepIdx + 1)
      if endIdx != b.size then
        return .error "trailing bytes after JSON object"
      done := true
    else
      return .error "expected ',' or '}' in JSON object"
  if done then return .ok out else return .error "unterminated JSON object"

private def teiLookupField? (fields : Array (String × Nat)) (name : String) : Option Nat := Id.run do
  for (k, v) in fields do
    if k == name then return some v
  return none

/-- The limit in the field `"thinking_token_budget"` of a chat request (the name vLLM uses). None if the field is missing, `null` or
    negative; an error if it is anything else than a whole number. Only the request's own fields count, not those of tools or texts. -/
def parseThinkLimit (body : String) : Except String (Option Nat) := do
  let b := body.toUTF8
  if (body.splitOn "thinking_token_budget").length ≤ 1 then return none
  let some at_ := teiLookupField? (← teiTopLevelFields b) "thinking_token_budget" | return none
  let value := (String.fromUTF8? (b.extract at_ ((teiSkipJsonValue? b at_).getD at_))).getD "" |>.trimAscii.toString
  if value == "null" then return none
  if let some n := value.toInt? then
    if value.all fun c => ('0' ≤ c && c ≤ '9') || c == '-' then return if n < 0 then none else some n.toNat
  throw "thinking_token_budget must be a whole number"

/-- The limit on the reasoning of an answer; an error if this server cannot keep it. `inside`: the prompt already starts the reasoning. -/
def requestThinkCap (tok? : Option Qwen4Tokenizer) (resident : Bool) (body : String) (inside : Bool) : Except String (Option ThinkCap) := do
  let some n ← parseThinkLimit body | return none
  let some tok := tok? | throw "thinking_token_budget needs a model with a tokenizer"
  if !resident then throw "thinking_token_budget needs LINFER_RESIDENT"
  return some {
    openId := (if tok.isTekken then tekkenThinkOId else qwen4ThinkOId).toNat
    closeId := (if tok.isTekken then tekkenThinkCId else qwen4ThinkCId).toNat
    wrapUp := (encodeSegment tok thinkWrapUp false).toList.map (·.toNat)
    left := n, inside := inside }

private def teiMatchesLitAt (b : ByteArray) (idx : Nat) (lit : String) : Bool := Id.run do
  let lb := lit.toUTF8
  if idx + lb.size > b.size then return false
  for k in [:lb.size] do
    if b.get! (idx + k) != lb.get! k then return false
  let nxt := idx + lb.size
  if nxt == b.size then return true
  let c := b.get! nxt
  return c == 44 || c == 125 || c == 93 || c == 32 || c == 9 || c == 10 || c == 13

private def teiParseBoolAt? (b : ByteArray) (idx : Nat) : Option Bool :=
  let i := teiSkipWs b idx
  if teiMatchesLitAt b i "true" then some true
  else if teiMatchesLitAt b i "false" then some false
  else none

private def teiParseNatAt? (b : ByteArray) (idx : Nat) : Option Nat := Id.run do
  let i0 := teiSkipWs b idx
  if i0 ≥ b.size then return none
  let mut i := i0
  let mut acc : Nat := 0
  while i < b.size do
    let c := b.get! i
    if 48 ≤ c && c ≤ 57 then
      acc := acc * 10 + (c.toNat - 48)
      i := i + 1
    else
      break
  if i == i0 then return none
  return some acc

private def teiParseStringArrayAt? (b : ByteArray) (idx : Nat) : Option (Array String) := Id.run do
  let i0 := teiSkipWs b idx
  if i0 ≥ b.size || b.get! i0 != 91 then return none
  let mut i := teiSkipWs b (i0 + 1)
  let mut out : Array String := #[]
  if i < b.size && b.get! i == 93 then
    return some out
  let mut steps : Nat := 0
  while i < b.size && steps ≤ b.size do
    steps := steps + 1
    let some (s, afterS) := teiParseJsonStringAt? b i | return none
    out := out.push s
    let sepIdx := teiSkipWs b afterS
    if sepIdx ≥ b.size then return none
    let sep := b.get! sepIdx
    if sep == 44 then
      i := teiSkipWs b (sepIdx + 1)
    else if sep == 93 then
      return some out
    else
      return none
  return none

private def teiPushU32LE (ba : ByteArray) (v : UInt32) : ByteArray :=
  (((ba.push (v &&& 0xFF).toUInt8).push ((v >>> 8) &&& 0xFF).toUInt8).push
    ((v >>> 16) &&& 0xFF).toUInt8).push ((v >>> 24) &&& 0xFF).toUInt8

private def teiPackStringArray (xs : Array String) : ByteArray := Id.run do
  let mut out := teiPushU32LE ByteArray.empty xs.size.toUInt32
  for s in xs do
    let sb := s.toUTF8
    out := teiPushU32LE out sb.size.toUInt32
    out := out ++ sb
  return out

private def teiInfoJson : String :=
  "{\"model_id\":\"tomaarsen/Qwen3-Reranker-0.6B-seq-cls\"," ++
  "\"model_dtype\":\"nvfp4\"," ++
  "\"model_type\":{\"reranker\":{}}," ++
  "\"embedding_model_id\":\"Qwen/Qwen3-Embedding-0.6B\"," ++
  "\"embedding_dim\":1024," ++
  "\"max_input_length\":2048," ++
  "\"device\":\"cuda\"}"

private def runTeiInfoHttp (state : ServeState) : HttpResponse :=
  if !state.teiReady then
    HttpResponse.json 503 (errorJson "TEI model not loaded (--tei-model)")
  else
    HttpResponse.json 200 teiInfoJson

private def runTeiRerankHttp (state : ServeState) (req : HttpRequest) : IO HttpResponse := do
  if !state.teiReady then
    return HttpResponse.json 503 (errorJson "TEI model not loaded (--tei-model)")
  let raw := req.bodySlice.ba.extract req.bodySlice.off (req.bodySlice.off + req.bodySlice.len)
  let fields ← match teiTopLevelFields raw with
    | .ok fs => pure fs
    | .error msg => return HttpResponse.json 400 (errorJson msg)
  let some qIdx := teiLookupField? fields "query"
    | return HttpResponse.json 400 (errorJson "'query' must be a string")
  let some (query, _) := teiParseJsonStringAt? raw qIdx
    | return HttpResponse.json 400 (errorJson "'query' must be a string")
  let some tIdx := teiLookupField? fields "texts"
    | return HttpResponse.json 400 (errorJson "'texts' must be a list of strings")
  let some texts := teiParseStringArrayAt? raw tIdx
    | return HttpResponse.json 400 (errorJson "'texts' must be a list of strings")
  if texts.isEmpty then
    return HttpResponse.json 200 "[]"
  let truncate : Bool := match teiLookupField? fields "truncate" with
    | some idx => (teiParseBoolAt? raw idx).getD true
    | none => true
  let returnText : Bool := match teiLookupField? fields "return_text" with
    | some idx => (teiParseBoolAt? raw idx).getD false
    | none => false
  let rawScores : Bool := match teiLookupField? fields "raw_scores" with
    | some idx => (teiParseBoolAt? raw idx).getD false
    | none => false
  let topN : Nat := match teiLookupField? fields "top_n" with
    | some idx => (teiParseNatAt? raw idx).getD 0
    | none => 0
  let instruction : String ← match teiLookupField? fields "instruction" with
    | none => pure ""
    | some idx =>
      if teiMatchesLitAt raw (teiSkipWs raw idx) "null" then
        pure ""
      else
        match teiParseJsonStringAt? raw idx with
        | some (inst, _) => pure inst
        | none => return HttpResponse.json 400 (errorJson "'instruction' must be a string when provided")
  let maxLen : UInt32 := if truncate then 1024 else 2048
  let packed := teiPackStringArray texts
  try
    let jsonBytes ← teiRerank query instruction packed maxLen
      (if rawScores then 1 else 0) (if returnText then 1 else 0) topN.toUInt32
    return { status := 200, contentType := "application/json; charset=utf-8", body := jsonBytes }
  catch e =>
    return HttpResponse.json 500 (errorJson (toString e))

private def runTeiEmbeddingsHttp (state : ServeState) (req : HttpRequest) (isTeiWire : Bool) : IO HttpResponse := do
  if !state.teiReady then
    return HttpResponse.json 503 (errorJson "TEI model not loaded (--tei-model)")
  let raw := req.bodySlice.ba.extract req.bodySlice.off (req.bodySlice.off + req.bodySlice.len)
  let fields ← match teiTopLevelFields raw with
    | .ok fs => pure fs
    | .error msg => return HttpResponse.json 400 (errorJson msg)
  let inIdx? :=
    if isTeiWire then
      match teiLookupField? fields "inputs" with
      | some idx => some idx
      | none => teiLookupField? fields "input"
    else
      match teiLookupField? fields "input" with
      | some idx => some idx
      | none => teiLookupField? fields "inputs"
  let some inIdx := inIdx?
    | return HttpResponse.json 400 (errorJson "missing 'input' or 'inputs' string / list of strings")
  let texts : Array String ←
    if let some (single, _) := teiParseJsonStringAt? raw inIdx then
      pure #[single]
    else if let some arr := teiParseStringArrayAt? raw inIdx then
      if arr.isEmpty then
        return HttpResponse.json 400 (errorJson "'input' list must not be empty")
      else
        pure arr
    else
      return HttpResponse.json 400 (errorJson "'input' must be a string or list of strings")
  let modelName : String := match teiLookupField? fields "model" with
    | some idx => match teiParseJsonStringAt? raw idx with | some (m, _) => m | none => "Qwen/Qwen3-Embedding-0.6B"
    | none => "Qwen/Qwen3-Embedding-0.6B"
  let truncate : Bool := match teiLookupField? fields "truncate" with
    | some idx => (teiParseBoolAt? raw idx).getD true
    | none => true
  let normalize : Bool := match teiLookupField? fields "normalize" with
    | some idx => (teiParseBoolAt? raw idx).getD true
    | none => true
  let outFmt : UInt32 ←
    if isTeiWire then
      pure 2
    else
      match teiLookupField? fields "encoding_format" with
      | none => pure 0
      | some idx =>
        match teiParseJsonStringAt? raw idx with
        | some ("float", _) => pure 0
        | some ("base64", _) => pure 1
        | _ => return HttpResponse.json 400 (errorJson "'encoding_format' must be 'float' or 'base64'")
  let maxLen : UInt32 := if truncate then 2048 else 2048
  let packed := teiPackStringArray texts
  try
    let jsonBytes ← teiEmbed packed modelName maxLen (if normalize then 1 else 0) outFmt
    return { status := 200, contentType := "application/json; charset=utf-8", body := jsonBytes }
  catch e =>
    return HttpResponse.json 500 (errorJson (toString e))

def handleRequest (state : ServeState) (req : HttpRequest) : IO HttpResponse := do
  let body := req.bodySlice.toStringLossy
  if req.method == "GET" && req.path == "/health" then
    if let some ctrl := state.lazyRuntime? then
      discard <| ctrl.maybeUnloadIdle
    let tl ← readLiveTelemetry
    let mob ← readMobileThermalTelemetry
    let (lazyLoaded, lazyState) ← match state.lazyRuntime? with
      | some ctrl => ctrl.peekHealthState
      | none => pure (false, tl.state)
    let effReady := state.runtime.isSome || lazyLoaded || state.asrReady || state.ocrReady || state.teiReady
    let effState := if state.lazyRuntime?.isSome then lazyState else tl.state
    let effPhase :=
      if effState == "loading" then "loading"
      else if !effReady && state.lazyRuntime?.isSome then "idle"
      else tl.phase
    let effTl : LiveTelemetry := { tl with state := effState, phase := effPhase }
    return HttpResponse.json 200 (healthJsonWithMobile state effTl mob (some effReady))
  if req.method == "GET" && req.path == "/v1/models" then
    return HttpResponse.json 200 (modelsJsonFor state)
  if req.method == "GET" && req.path == "/info" then
    return runTeiInfoHttp state
  if req.method == "POST" && req.path == "/rerank" then
    return (← runTeiRerankHttp state req)
  if req.method == "POST" && req.path == "/v1/embeddings" then
    return (← runTeiEmbeddingsHttp state req false)
  if req.method == "POST" && req.path == "/embed" then
    return (← runTeiEmbeddingsHttp state req true)
  if req.method == "POST" && req.path == "/v1/audio/transcriptions" then
    let (resp, _) ← runAsrHttp state req
    return resp
  if req.method == "POST" && req.path == "/v1/ocr" then
    return (← runOcrHttp state req)
  if req.method == "POST" && req.path == "/v1/lora/reload" then
    return (← runOcrLoraReloadHttp state req)
  if req.method == "POST" && req.path == "/v1/chat/completions" then
    if req.bodySlice.len > maxServeBodyBytes then
      return HttpResponse.json 413 (errorJson "request body too large")
    let trimmed := body.trimAscii.toString
    if trimmed.isEmpty || !trimmed.startsWith "{" || !trimmed.endsWith "}" then
      return HttpResponse.json 400 (errorJson "malformed body")
    if state.runtime.isNone && state.lazyRuntime?.isNone then
      if let .error e := requestThinkCap none false body false then
        return HttpResponse.json 400 (errorJson e)
    let respModelId := responseModelIdFor state body
    let runWithRt (rt : Qwen4Runtime) : IO HttpResponse := do
      let effort := jsonReasoningEffort body
      let isTek := state.tokenizer.any (·.isTekken)
      let thinkPrefilled := !isTek && effort != "off"
      let thinkCap? ← match requestThinkCap state.tokenizer rt.resident body thinkPrefilled with
        | .ok cap? => pure cap?
        | .error e => return HttpResponse.json 400 (errorJson e)
      let (promptIds, imgUrls, tools) : Array UInt32 × List String × List String := match state.tokenizer with
        | some tok =>
          let (msgs, urls, tools) := parseChatRequestFullJson body
          (encodeChatMessagesFull tok msgs true effort tools, urls, tools)
        | none =>
          (#[rt.dims.eosTokenId.toUInt32], [], [])
      let imagesBlob ← resolveImagesBlob imgUrls
      let sampling := { parseSamplingParamsJson body with thinkCap? := thinkCap? }
      let maxNew := requestedRuntimeTokens body
      let (tokens, stats) ← try
        rt.generateTokensStream promptIds maxNew state.mtpWidth state.tokenizer 64 8 true imagesBlob sampling none
      catch e =>
        telemetrySet 0 0 0
        throw e
      match state.tokenizer with
      | some tok =>
        if jsonStreamFlag body then
          return { status := 200, contentType := "text/event-stream", body := sseDecodedBody tok tokens respModelId |>.toUTF8 }
        else
          let parsed := parseAssistantResponseTokens tok tokens thinkPrefilled tools
          return HttpResponse.json 200 (completionParsedWithStatsJson parsed stats maxNew respModelId)
      | none =>
        if jsonStreamFlag body then
          return { status := 200, contentType := "text/event-stream", body := sseBody tokens respModelId |>.toUTF8 }
        else
          return HttpResponse.json 200 (completionTextWithStatsJson (natListJson tokens) stats respModelId)
    match state.runtime, state.lazyRuntime? with
    | some rt, _ => return (← runWithRt rt)
    | none, some ctrl =>
      try
        return (← ctrl.withAcquiredRuntime runWithRt)
      catch e =>
        return HttpResponse.json 503 (errorJson (toString e))
    | none, none =>
      if state.ocrReady then
        let (_, urls, _) := parseChatRequestFullJson body
        match urls with
        | u :: _ =>
          try
            let imgBytes ← resolveSingleImageBytes u
            let maxNew := jsonMaxTokens body 1024
            let rawPkt ← ocrRun imgBytes maxNew.toUInt32 1024 "" 0
            let pkt := decodeOcrPacket rawPkt
            if jsonStreamFlag body then
              let sse := sseRoleChunk "lighton-ocr-3-4b" ++ sseTextChunk pkt.text false "lighton-ocr-3-4b" ++ sseFinishChunk "stop" "lighton-ocr-3-4b" ++ "data: [DONE]\n\n"
              return { status := 200, contentType := "text/event-stream", body := sse.toUTF8 }
            else
              return HttpResponse.json 200 (formatOcrChatCompletionJson pkt)
          catch e =>
            return HttpResponse.json 400 (errorJson (toString e))
        | [] =>
          return HttpResponse.json 400 (errorJson "LightOnOCR-3-4B /v1/chat/completions requires an image_url content part")
      match state.tokenizer with
      | none =>
        let tokens := decodeTokens state.mtpWidth (requestedTokens body)
        if jsonStreamFlag body then
          return { status := 200, contentType := "text/event-stream", body := sseBody tokens respModelId |>.toUTF8 }
        else
          return HttpResponse.json 200 (completionJson tokens respModelId)
      | some tok =>
        let (msgs, _, tools) := parseChatRequestFullJson body
        let promptIds := encodeChatMessagesFull tok msgs true (jsonReasoningEffort body) tools
        let tokens := decodeTokensSeeded promptIds state.mtpWidth (requestedTokens body) (some tok)
        if jsonStreamFlag body then
          return { status := 200, contentType := "text/event-stream", body := sseDecodedBody tok tokens respModelId |>.toUTF8 }
        else
          let text := decodeIds tok (tokens.toArray.map (·.toUInt32)) true
          return HttpResponse.json 200 (completionTextJson text respModelId)
  if req.path == "/health" || req.path == "/v1/models" || req.path == "/info" ||
     req.path == "/v1/chat/completions" || req.path == "/v1/audio/transcriptions" ||
     req.path == "/v1/ocr" || req.path == "/v1/lora/reload" ||
     req.path == "/rerank" || req.path == "/v1/embeddings" || req.path == "/embed" then
    return HttpResponse.json 405 (errorJson "method not allowed")
  return HttpResponse.json 404 (errorJson "not found")

/-- Route table used by `dispatchRoutes`. -/
def serveRoutes (state : ServeState) : Array RouteEntry :=
  #[ { method := "GET", path := "/health", handler := handleRequest state }
   , { method := "GET", path := "/v1/models", handler := handleRequest state }
   , { method := "GET", path := "/info", handler := handleRequest state }
   , { method := "POST", path := "/v1/chat/completions", handler := handleRequest state }
   , { method := "POST", path := "/v1/audio/transcriptions", handler := handleRequest state }
   , { method := "POST", path := "/v1/ocr", handler := handleRequest state }
   , { method := "POST", path := "/v1/lora/reload", handler := handleRequest state }
   , { method := "POST", path := "/rerank", handler := handleRequest state }
   , { method := "POST", path := "/v1/embeddings", handler := handleRequest state }
   , { method := "POST", path := "/embed", handler := handleRequest state } ]

/-- In-process dispatch. Unknown paths are 404; a body the parser already rejected is 400. -/
def dispatchServe (state : ServeState) (req : HttpRequest) : IO HttpResponse :=
  dispatchRoutes (serveRoutes state) req

private def parseHexAscii? (s : String) : Option Nat := Id.run do
  let bytes := (s.splitOn ";" |>.headD "").trimAscii.toString.toUTF8
  if bytes.isEmpty then return none
  let mut acc : Nat := 0
  for i in [:bytes.size] do
    let b := bytes.get! i
    let d? :=
      if 48 ≤ b && b ≤ 57 then some (b.toNat - 48)
      else if 97 ≤ b && b ≤ 102 then some (b.toNat - 87)
      else if 65 ≤ b && b ≤ 70 then some (b.toNat - 55)
      else none
    let some d := d? | return none
    acc := acc * 16 + d
  return some acc

private def findCrLf? (ba : ByteArray) (start : Nat) : Option Nat := Id.run do
  if start + 1 ≥ ba.size then return none
  for i in [start : ba.size - 1] do
    if ba.get! i == 13 && ba.get! (i + 1) == 10 then
      return some i
  return none

/-- Bounded 64 MiB HTTP/1.1 request reader supporting `Content-Length` and `Transfer-Encoding: chunked`. -/
def readLargeHttpRequestFromFd (fd : Fd) (expectedBearer? : Option String := none) :
    IO (Except String HttpRequest) := do
  let mut buf ← readStreamChunk fd 65536
  if buf.isEmpty then
    return .error "empty_socket_read"
  let mut tries := 0
  while (findHeaderEnd? buf).isNone && tries < 32 && buf.size < 65536 do
    let more ← readStreamChunk fd 16384
    if more.isEmpty then break
    buf := buf ++ more
    tries := tries + 1
  let some bodyStart := findHeaderEnd? buf
    | return .error "missing_header_terminator"
  let headStr := String.fromUTF8Lossy (buf.extract 0 (bodyStart - 4))
  let lines := headStr.splitOn "\r\n"
  let reqLine :: hdrLines := lines
    | return .error "empty_request_line"
  let parts := reqLine.trimAscii.toString.splitOn " "
  let (method, rawPath) ← match parts with
    | m :: p :: _ => pure (m.trimAscii.toString, p.trimAscii.toString)
    | _ => return .error "malformed_request_line"
  let path := rawPath.splitOn "?" |>.headD rawPath
  if method != "GET" && method != "POST" then
    return .error s!"unsupported_method:{method}"
  let mut headers : Array (String × String) := #[]
  let mut contentLen : Nat := 0
  let mut isChunked := false
  let mut authBearer : Option String := none
  for ln in hdrLines do
    let t := ln.trimAscii.toString
    if !t.isEmpty then
      match t.splitOn ":" with
      | k :: rest =>
        let kTrim := k.trimAscii.toString
        let vTrim := (String.intercalate ":" rest).trimAscii.toString
        headers := headers.push (kTrim, vTrim)
        if asciiEqIgnoreCase kTrim "content-length" then
          contentLen := parseNatAscii vTrim
        else if asciiEqIgnoreCase kTrim "transfer-encoding" then
          if (vTrim.toLower.splitOn "chunked").length > 1 then isChunked := true
        else if asciiEqIgnoreCase kTrim "authorization" then
          if vTrim.startsWith "Bearer " then
            authBearer := some (vTrim.drop 7).trimAscii.toString
      | [] => pure ()
  if headers.size > 64 then
    return .error "too_many_headers"
  if let some reqTok := expectedBearer? then
    if authBearer != some reqTok then
      return .error "unauthorized_bearer_token"
  if isChunked then
    let mut rawBody := buf.extract bodyStart buf.size
    let mut decoded := ByteArray.empty
    let mut pos := 0
    let mut done := false
    let mut chunkSafety := 0
    while !done && chunkSafety < 131072 do
      chunkSafety := chunkSafety + 1
      while (findCrLf? rawBody pos).isNone do
        let more ← readStreamChunk fd 65536
        if more.isEmpty then return .error "truncated_chunked_header"
        rawBody := rawBody ++ more
      let some lineEnd := findCrLf? rawBody pos
        | return .error "truncated_chunked_header"
      let szLine := String.fromUTF8Lossy (rawBody.extract pos lineEnd)
      let some csz := parseHexAscii? szLine
        | return .error "invalid_chunk_size"
      pos := lineEnd + 2
      if csz == 0 then
        done := true
      else
        if decoded.size + csz > maxServeBodyBytes then
          return .error "payload_too_large"
        while rawBody.size < pos + csz + 2 do
          let more ← readStreamChunk fd 65536
          if more.isEmpty then return .error "truncated_chunk_body"
          rawBody := rawBody ++ more
        decoded := decoded ++ rawBody.extract pos (pos + csz)
        pos := pos + csz + 2
        if pos > 1048576 then
          rawBody := rawBody.extract pos rawBody.size
          pos := 0
    return .ok {
      method := method, path := path, headers := headers
      contentLength := decoded.size, authBearer := authBearer
      bodySlice := ByteSlice.ofByteArray decoded }
  else
    if contentLen > maxServeBodyBytes then
      return .error "payload_too_large"
    let mut bodyTries := 0
    while buf.size - bodyStart < contentLen && bodyTries < 65536 do
      let rem := contentLen - (buf.size - bodyStart)
      let chunk ← readStreamChunk fd (Nat.min rem 262144)
      if chunk.isEmpty then break
      buf := buf ++ chunk
      bodyTries := bodyTries + 1
    if buf.size - bodyStart < contentLen then
      return .error "content_length_mismatch"
    let effLen := if method == "GET" && contentLen == 0 then buf.size - bodyStart else contentLen
    let rootSlice := ByteSlice.ofByteArray buf
    let some bodySlice := ByteSlice.subSlice? rootSlice bodyStart effLen
      | return .error "invalid_body_slice"
    return .ok {
      method := method, path := path, headers := headers
      contentLength := effLen, authBearer := authBearer
      bodySlice := bodySlice }

private structure SseStreamCursor where
  inThink       : Bool
  stripLeadNl   : Bool := false
  inToolCall    : Bool := false
  pendingUtf8   : ByteArray := ByteArray.empty
  toolTokens    : Array UInt32 := #[]
  toolCount     : Nat := 0

/-- Stream `/v1/chat/completions` incrementally over `clientFd`, flushing SSE chunks after every speculative verify step. -/
private def streamChatCompletionFd (clientFd : Fd) (state : ServeState) (rt : Qwen4Runtime) (body : String) : IO Unit := do
  let trimmed := body.trimAscii.toString
  if trimmed.isEmpty || !trimmed.startsWith "{" || !trimmed.endsWith "}" then
    let resp := HttpResponse.json 400 (errorJson "malformed body")
    discard <| writeAll clientFd resp.toWireBytes false
    return
  let respModelId := responseModelIdFor state body
  let effort := jsonReasoningEffort body
  let isTek := state.tokenizer.any (·.isTekken)
  let thinkPrefilled := !isTek && effort != "off"
  let thinkCap? ← match requestThinkCap state.tokenizer rt.resident body thinkPrefilled with
    | .ok cap? => pure cap?
    | .error e =>
      discard <| writeAll clientFd (HttpResponse.json 400 (errorJson e)).toWireBytes false
      return
  let includeUsage := jsonIncludeUsageFlag body
  let (promptIds, imgUrls, tools) : Array UInt32 × List String × List String := match state.tokenizer with
    | some tok =>
      let (msgs, urls, tools) := parseChatRequestFullJson body
      (encodeChatMessagesFull tok msgs true effort tools, urls, tools)
    | none =>
      (#[rt.dims.eosTokenId.toUInt32], [], [])
  let imagesBlob ← try
    resolveImagesBlob imgUrls
  catch e =>
    let resp := HttpResponse.json 400 (errorJson (toString e))
    discard <| writeAll clientFd resp.toWireBytes false
    return
  let sampling := { parseSamplingParamsJson body with thinkCap? := thinkCap? }
  let maxNew := requestedRuntimeTokens body
  let sseHead :=
    "HTTP/1.1 200 OK\r\n" ++
    "Content-Type: text/event-stream; charset=utf-8\r\n" ++
    "Cache-Control: no-cache\r\n" ++
    "X-Accel-Buffering: no\r\n" ++
    "Connection: close\r\n\r\n" ++
    sseRoleChunk respModelId
  match ← writeAll clientFd sseHead.toUTF8 false with
  | .error _ => return
  | .ok _ => pure ()
  let curRef ← IO.mkRef ({ inThink := thinkPrefilled } : SseStreamCursor)
  let onStep (stepToks : List Nat) : IO Unit := do
    match state.tokenizer with
    | none =>
      let mut wire := ""
      for t in stepToks do
        wire := wire ++ sseChunk [t] false respModelId
      if !wire.isEmpty then
        discard <| writeAll clientFd wire.toUTF8 false
    | some tok =>
      let thinkO := if tok.isTekken then tekkenThinkOId else qwen4ThinkOId
      let thinkC := if tok.isTekken then tekkenThinkCId else qwen4ThinkCId
      let toolO  := if tok.isTekken then tekkenToolCallsId else qwen4ToolCallOId
      let mut cur ← curRef.get
      let mut wire := ""
      let flushPending (c : SseStreamCursor) : (SseStreamCursor × String) :=
        if c.pendingUtf8.isEmpty then (c, "")
        else
          let tail := String.fromUTF8Lossy c.pendingUtf8
          let chunk :=
            if tail.isEmpty then ""
            else if c.inThink then sseReasoningChunk tail respModelId
            else sseTextChunk tail false respModelId
          ({ c with pendingUtf8 := ByteArray.empty }, chunk)
      for tNat in stepToks do
        let tid := tNat.toUInt32
        if !isQwen4StopToken tok tid then
          if cur.inThink then
            if tid == thinkC then
              let (c1, extra) := flushPending cur
              wire := wire ++ extra
              cur := { c1 with inThink := false, stripLeadNl := true }
            else if !isSpecialTokenId tok tid && tid.toNat < tok.idToBytes.size then
              cur := { cur with pendingUtf8 := cur.pendingUtf8 ++ tok.idToBytes[tid.toNat]! }
              let (ready, rem) := splitCompleteUtf8Prefix cur.pendingUtf8
              cur := { cur with pendingUtf8 := rem }
              if !ready.isEmpty then
                let piece := String.fromUTF8Lossy ready
                if !piece.isEmpty then wire := wire ++ sseReasoningChunk piece respModelId
          else if cur.inToolCall then
            if tok.isTekken then
              if tid == tekkenToolCallsId then
                let mut nextCount := cur.toolCount
                for (fnName, argsJson) in parseMistralToolCallTokens tok cur.toolTokens do
                  wire := wire ++ sseToolCallChunk nextCount fnName argsJson respModelId
                  nextCount := nextCount + 1
                cur := { cur with toolTokens := #[], toolCount := nextCount }
              else
                cur := { cur with toolTokens := cur.toolTokens.push tid }
            else if tid == qwen4ToolCallCId then
              let inner := decodeIds tok cur.toolTokens true
              if let some (fnName, argsJson) := parseQwen4ToolXmlBlock inner tools then
                wire := wire ++ sseToolCallChunk cur.toolCount fnName argsJson respModelId
                cur := { cur with inToolCall := false, toolTokens := #[], toolCount := cur.toolCount + 1 }
              else
                cur := { cur with inToolCall := false, toolTokens := #[] }
            else
              cur := { cur with toolTokens := cur.toolTokens.push tid }
          else
            if tid == thinkO then
              let (c1, extra) := flushPending cur
              wire := wire ++ extra
              cur := { c1 with inThink := true }
            else if tid == toolO then
              let (c1, extra) := flushPending cur
              wire := wire ++ extra
              cur := { c1 with inToolCall := true, toolTokens := #[] }
            else if !isSpecialTokenId tok tid && tid.toNat < tok.idToBytes.size then
              cur := { cur with pendingUtf8 := cur.pendingUtf8 ++ tok.idToBytes[tid.toNat]! }
              let (ready, rem) := splitCompleteUtf8Prefix cur.pendingUtf8
              cur := { cur with pendingUtf8 := rem }
              if !ready.isEmpty then
                let mut piece := String.fromUTF8Lossy ready
                if cur.stripLeadNl && piece.startsWith "\n" then
                  piece := (piece.drop 1).toString
                cur := { cur with stripLeadNl := false }
                if !piece.isEmpty then wire := wire ++ sseTextChunk piece false respModelId
      curRef.set cur
      if !wire.isEmpty then
        discard <| writeAll clientFd wire.toUTF8 false
  try
    let (_, stats) ← rt.generateTokensStream promptIds maxNew state.mtpWidth state.tokenizer 64 8 true imagesBlob sampling (some onStep)
    let mut cur ← curRef.get
    let mut tailWire := ""
    if !cur.pendingUtf8.isEmpty then
      let remTxt := String.fromUTF8Lossy cur.pendingUtf8
      if !remTxt.isEmpty then
        tailWire := tailWire ++ (if cur.inThink then sseReasoningChunk remTxt respModelId else sseTextChunk remTxt false respModelId)
    if tok? : state.tokenizer.any (·.isTekken) then
      let _ := tok?
      if cur.inToolCall && !cur.toolTokens.isEmpty then
        if let some tok := state.tokenizer then
          let mut nextCount := cur.toolCount
          for (fnName, argsJson) in parseMistralToolCallTokens tok cur.toolTokens do
            tailWire := tailWire ++ sseToolCallChunk nextCount fnName argsJson respModelId
            nextCount := nextCount + 1
          cur := { cur with toolTokens := #[], toolCount := nextCount, inToolCall := false }
    let finishReason :=
      if cur.toolCount > 0 then "tool_calls"
      else if stats.emittedTokens ≥ maxNew then "length"
      else "stop"
    tailWire := tailWire ++ sseFinishChunk finishReason respModelId
    if includeUsage then
      tailWire := tailWire ++ sseUsageChunk stats respModelId
    tailWire := tailWire ++ "data: [DONE]\n\n"
    discard <| writeAll clientFd tailWire.toUTF8 false
  catch e =>
    telemetrySet 0 0 0
    let errChunk := "data: " ++ errorJson (toString e) ++ "\n\ndata: [DONE]\n\n"
    discard <| writeAll clientFd errChunk.toUTF8 false

private def handleAsrConnectionFd (clientFd : Fd) (state : ServeState) (req : HttpRequest) : IO Unit := do
  if !state.asrReady then
    let resp := HttpResponse.json 503 (errorJson "ASR model not loaded (--asr-model)")
    discard <| writeAll clientFd resp.toWireBytes false
    return
  let rawBytes := req.bodySlice.ba.extract req.bodySlice.off (req.bodySlice.off + req.bodySlice.len)
  let some form := parseAsrMultipart? req.headers rawBytes
    | do
      let resp := HttpResponse.json 400 (errorJson "expected multipart/form-data with non-empty 'file'")
      discard <| writeAll clientFd resp.toWireBytes false
      return
  if form.stream then
    let sseHead :=
      "HTTP/1.1 200 OK\r\n" ++
      "Content-Type: text/event-stream; charset=utf-8\r\n" ++
      "Cache-Control: no-cache\r\n" ++
      "X-Accel-Buffering: no\r\n" ++
      "Connection: close\r\n\r\n"
    match ← writeAll clientFd sseHead.toUTF8 false with
    | .error _ => return
    | .ok _ => pure ()
    try
      discard <| asrTranscribe form.fileBytes form.language
        (if form.cleanMode then 1 else 0) 0 clientFd.raw
      let doneWire :=
        "data: {\"id\":\"chatcmpl-asr\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
      discard <| writeAll clientFd doneWire.toUTF8 false
    catch e =>
      let errWire := "data: " ++ errorJson (toString e) ++ "\n\ndata: [DONE]\n\n"
      discard <| writeAll clientFd errWire.toUTF8 false
  else
    let (resp, hdrs) ← runAsrHttp state req
    writeResponseWithExtraHeaders clientFd resp hdrs

/-- Daemon accept loop: serves `GET /health` and `GET /v1/models` immediately on the accept thread
    while running at most `state.parallel` `POST` generations on dedicated background tasks,
    with 64 MiB request support, incremental per-step SSE socket flushing, and `--idle-unload-sec` sweeps. -/
private def serveDaemonConcurrent (listenFd : Fd) (state : ServeState) : IO Unit := do
  let mut active : Array (Task (Except IO.Error Unit)) := #[]
  try
    while true do
      if let some ctrl := state.lazyRuntime? then
        discard <| ctrl.maybeUnloadIdle
      match ← tcpAcceptPoll listenFd 1000 with
      | .ok clientFd =>
        match ← readLargeHttpRequestFromFd clientFd none with
        | .error errMsg =>
          let code :=
            if errMsg == "unauthorized_bearer_token" then 401
            else if errMsg == "payload_too_large" then 413
            else 400
          let resp := HttpResponse.json code s!"\{\"ok\":false,\"error\":\"{jsonEscape errMsg}\"}"
          discard <| writeAll clientFd resp.toWireBytes false
          discard <| closeFd clientFd
        | .ok req =>
          if req.method == "POST" then
            active ← active.filterM fun t => return !(← IO.hasFinished t)
            while active.size ≥ max state.parallel 1 do
              if h : 0 < active.toList.length then discard <| IO.waitAny active.toList h
              active ← active.filterM fun t => return !(← IO.hasFinished t)
            let t ← IO.asTask (prio := .dedicated) do
              try
                if req.path == "/v1/audio/transcriptions" then
                  handleAsrConnectionFd clientFd state req
                else
                  let bodyStr := req.bodySlice.toStringLossy
                  match state.runtime, state.lazyRuntime? with
                  | some rt, _ =>
                    if req.path == "/v1/chat/completions" && jsonStreamFlag bodyStr then
                      streamChatCompletionFd clientFd state rt bodyStr
                    else
                      let resp ← try
                        dispatchServe state req
                      catch e =>
                        pure (HttpResponse.json 500 (errorJson (toString e)))
                      discard <| writeAll clientFd resp.toWireBytes false
                  | none, some ctrl =>
                    if req.path == "/v1/chat/completions" && jsonStreamFlag bodyStr then
                      let trimmed := bodyStr.trimAscii.toString
                      if trimmed.isEmpty || !trimmed.startsWith "{" || !trimmed.endsWith "}" then
                        let resp := HttpResponse.json 400 (errorJson "malformed body")
                        discard <| writeAll clientFd resp.toWireBytes false
                      else
                        try
                          ctrl.withAcquiredRuntime fun rt =>
                            streamChatCompletionFd clientFd state rt bodyStr
                        catch e =>
                          let resp := HttpResponse.json 503 (errorJson (toString e))
                          discard <| writeAll clientFd resp.toWireBytes false
                    else
                      let resp ← try
                        dispatchServe state req
                      catch e =>
                        pure (HttpResponse.json 500 (errorJson (toString e)))
                      discard <| writeAll clientFd resp.toWireBytes false
                  | none, none =>
                    if state.ocrReady && req.path == "/v1/chat/completions" && jsonStreamFlag bodyStr then
                      let (_, urls, _) := parseChatRequestFullJson bodyStr
                      match urls with
                      | u :: _ =>
                        try
                          let imgBytes ← resolveSingleImageBytes u
                          let maxNew := jsonMaxTokens bodyStr 1024
                          let sseHead :=
                            "HTTP/1.1 200 OK\r\n" ++
                            "Content-Type: text/event-stream; charset=utf-8\r\n" ++
                            "Cache-Control: no-cache\r\n" ++
                            "X-Accel-Buffering: no\r\n" ++
                            "Connection: close\r\n\r\n" ++
                            "data: {\"id\":\"chatcmpl-ocr\",\"object\":\"chat.completion.chunk\",\"model\":\"lighton-ocr-3-4b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n"
                          match ← writeAll clientFd sseHead.toUTF8 false with
                          | .error _ => pure ()
                          | .ok _ =>
                            discard <| ocrRun imgBytes maxNew.toUInt32 1024 "" clientFd.raw
                            let doneWire :=
                              "data: {\"id\":\"chatcmpl-ocr\",\"object\":\"chat.completion.chunk\",\"model\":\"lighton-ocr-3-4b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                            discard <| writeAll clientFd doneWire.toUTF8 false
                        catch e =>
                          let resp := HttpResponse.json 400 (errorJson (toString e))
                          discard <| writeAll clientFd resp.toWireBytes false
                      | [] =>
                        let resp := HttpResponse.json 400 (errorJson "LightOnOCR-3-4B /v1/chat/completions requires an image_url content part")
                        discard <| writeAll clientFd resp.toWireBytes false
                    else
                      let resp ← try
                        dispatchServe state req
                      catch e =>
                        pure (HttpResponse.json 500 (errorJson (toString e)))
                      discard <| writeAll clientFd resp.toWireBytes false
              finally
                discard <| closeFd clientFd
            active := active.push t
          else
            try
              let resp ← try
                dispatchServe state req
              catch e =>
                pure (HttpResponse.json 500 (errorJson (toString e)))
              discard <| writeAll clientFd resp.toWireBytes false
            finally
              discard <| closeFd clientFd
      | .error _ =>
        active ← active.filterM fun t => return !(← IO.hasFinished t)
  finally
    for t in active do
      discard <| IO.wait t

/-- Bind `host:port` and serve. `maxRequests = 0` runs continuously as a daemon across idle poll
    timeouts; a positive count serves up to `maxRequests` connections synchronously. -/
def serveBound (host : String) (port : UInt16) (state : ServeState) (maxRequests : Nat) : IO UInt16 := do
  match ← tcpListen host port with
  | .error _ => throw (IO.userError s!"linfer-serve: bind {host}:{port} failed")
  | .ok (fd, bound) =>
    try
      if maxRequests == 0 then
        serveDaemonConcurrent fd state
      else
        serveLoop fd maxRequests 5000 none (dispatchServe state)
      return bound
    finally
      discard <| closeFd fd

end LeanInfer.Host
