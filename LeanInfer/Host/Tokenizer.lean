/-!
# Qwen4 `tiktoken.model` BPE & Chat Protocol Encoder

100% pure Lean 4 (`Init`-only) implementation of the Qwen4 byte-level BPE tokenizer (`tiktoken.model`,
248,044 base tokens + 276 special/reserved tokens = 248,320 total vocabulary) and segment-isolated
`Qwen4ChatEncoder` (`allowSpecial = true` only on protocol scaffolding; user/data segments never
match special tokens, preventing control-token injection).
-/

namespace LeanInfer.Host

/-- FNV-1a-64 hash of a `ByteArray`. -/
def fnv1aBytes (b : ByteArray) : UInt64 := Id.run do
  let mut h : UInt64 := 0xcbf29ce484222325
  for i in [:b.size] do
    h := (h ^^^ (b.get! i).toUInt64) * 0x100000001b3
  return h

/-- Compact open-addressed power-of-two `ByteArray → UInt32` rank table (`Init`-only). -/
structure BpeRankMap where
  mask  : Nat
  count : Nat
  keys  : Array ByteArray
  vals  : Array UInt32
  used  : Array Bool
  deriving Inhabited

namespace BpeRankMap

def emptyWithCapacity (n : Nat) : BpeRankMap := Id.run do
  let mut cap := 16
  while cap < n * 2 + 8 do
    cap := cap * 2
  return {
    mask  := cap - 1
    count := 0
    keys  := Array.replicate cap ByteArray.empty
    vals  := Array.replicate cap 0
    used  := Array.replicate cap false }

private def insertRaw (m : BpeRankMap) (k : ByteArray) (v : UInt32) : BpeRankMap := Id.run do
  let ⟨mask, count, keys0, vals0, used0⟩ := m
  if used0.isEmpty then return ⟨mask, count, keys0, vals0, used0⟩
  let mut idx := (fnv1aBytes k).toNat &&& mask
  let mut keys := keys0
  let mut vals := vals0
  let mut used := used0
  let cap := used.size
  for _ in [:cap] do
    if !used[idx]! then
      keys := keys.set! idx k
      vals := vals.set! idx v
      used := used.set! idx true
      return ⟨mask, count + 1, keys, vals, used⟩
    else if keys[idx]! == k then
      vals := vals.set! idx v
      return ⟨mask, count, keys, vals, used⟩
    idx := (idx + 1) &&& mask
  return ⟨mask, count, keys, vals, used⟩

/-- Insert `(k, v)`, doubling capacity whenever load factor would exceed `0.5`. -/
def insert (m : BpeRankMap) (k : ByteArray) (v : UInt32) : BpeRankMap := Id.run do
  let mut m1 := m
  if m1.used.isEmpty then
    m1 := emptyWithCapacity 8
  else if (m1.count + 1) * 2 > m1.used.size then
    let oldKeys := m1.keys
    let oldVals := m1.vals
    let oldUsed := m1.used
    let mut grown := emptyWithCapacity m1.used.size
    for i in [:oldUsed.size] do
      if oldUsed[i]! then
        grown := insertRaw grown oldKeys[i]! oldVals[i]!
    m1 := grown
  return insertRaw m1 k v

def get? (m : BpeRankMap) (k : ByteArray) : Option UInt32 := Id.run do
  if m.used.isEmpty then return none
  let mut idx := (fnv1aBytes k).toNat &&& m.mask
  for _ in [:m.used.size] do
    if !m.used[idx]! then return none
    if m.keys[idx]! == k then return some m.vals[idx]!
    idx := (idx + 1) &&& m.mask
  return none

end BpeRankMap

/-- Maximum accepted BPE / special token ID (`1,000,000`; Qwen4 uses `0..248319`), preventing OOM on malformed files. -/
def maxTiktokenRank : Nat := 1000000

/-- Maximum single pre-tokenizer piece character run (`512`) so pathological whitespace-free inputs cannot trigger $O(L^3)$ BPE merges. -/
def maxBpePieceChars : Nat := 512

/-- Canonical Qwen4 control-token IDs (`248044..248076`). -/
def qwen4EndOfTextId  : UInt32 := 248044
def qwen4ImStartId    : UInt32 := 248045
def qwen4ImEndId      : UInt32 := 248046
def qwen4VisionStartId : UInt32 := 248053
def qwen4VisionEndId  : UInt32 := 248054
def qwen4ImagePadId   : UInt32 := 248056
def qwen4ToolCallOId  : UInt32 := 248058
def qwen4ToolCallCId  : UInt32 := 248059
def qwen4ThinkOId     : UInt32 := 248068
def qwen4ThinkCId     : UInt32 := 248069

/-- Canonical Mistral Tekken `v15` control-token IDs (`0..37`, `num_special_tokens = 1000`). -/
def tekkenUnkId        : UInt32 := 0
def tekkenBosId        : UInt32 := 1
def tekkenEosId        : UInt32 := 2
def tekkenInstOId      : UInt32 := 3
def tekkenInstCId      : UInt32 := 4
def tekkenAvailToolsOId : UInt32 := 5
def tekkenAvailToolsCId : UInt32 := 6
def tekkenToolResOId   : UInt32 := 7
def tekkenToolResCId   : UInt32 := 8
def tekkenToolCallsId  : UInt32 := 9
def tekkenImgId        : UInt32 := 10
def tekkenPadId        : UInt32 := 11
def tekkenImgBreakId   : UInt32 := 12
def tekkenImgEndId     : UInt32 := 13
def tekkenSysOId       : UInt32 := 17
def tekkenSysCId       : UInt32 := 18
def tekkenToolContentId : UInt32 := 19
def tekkenArgsId       : UInt32 := 32
def tekkenCallId       : UInt32 := 33
def tekkenThinkOId     : UInt32 := 34
def tekkenThinkCId     : UInt32 := 35
def tekkenSettingsOId  : UInt32 := 36
def tekkenSettingsCId  : UInt32 := 37

/-- Built-in Mistral Tekken `v15` named special tokens (`tekken.json`). -/
def tekkenDefaultSpecials : List (String × UInt32) :=
  [ ("<unk>", 0), ("<s>", 1), ("</s>", 2), ("[INST]", 3), ("[/INST]", 4)
  , ("[AVAILABLE_TOOLS]", 5), ("[/AVAILABLE_TOOLS]", 6)
  , ("[TOOL_RESULTS]", 7), ("[/TOOL_RESULTS]", 8), ("[TOOL_CALLS]", 9)
  , ("[IMG]", 10), ("<pad>", 11), ("[IMG_BREAK]", 12), ("[IMG_END]", 13)
  , ("[PREFIX]", 14), ("[MIDDLE]", 15), ("[SUFFIX]", 16)
  , ("[SYSTEM_PROMPT]", 17), ("[/SYSTEM_PROMPT]", 18), ("[TOOL_CONTENT]", 19)
  , ("[AUDIO]", 24), ("[BEGIN_AUDIO]", 25)
  , ("[ARGS]", 32), ("[CALL_ID]", 33), ("[THINK]", 34), ("[/THINK]", 35)
  , ("[MODEL_SETTINGS]", 36), ("[/MODEL_SETTINGS]", 37) ]

/-- Built-in Qwen4 special tokens (`tokenizer_config.json` `added_tokens_decoder`). -/
def qwen4SpecialTokens : List (String × UInt32) :=
  [ ("<|endoftext|>", 248044), ("<|im_start|>", 248045), ("<|im_end|>", 248046)
  , ("<|object_ref_start|>", 248047), ("<|object_ref_end|>", 248048)
  , ("<|box_start|>", 248049), ("<|box_end|>", 248050)
  , ("<|quad_start|>", 248051), ("<|quad_end|>", 248052)
  , ("<|vision_start|>", 248053), ("<|vision_end|>", 248054)
  , ("<|vision_pad|>", 248055), ("<|image_pad|>", 248056), ("<|video_pad|>", 248057)
  , ("<tool_call>", 248058), ("</tool_call>", 248059)
  , ("<|fim_prefix|>", 248060), ("<|fim_middle|>", 248061)
  , ("<|fim_suffix|>", 248062), ("<|fim_pad|>", 248063)
  , ("<|repo_name|>", 248064), ("<|file_sep|>", 248065)
  , ("<tool_response>", 248066), ("</tool_response>", 248067)
  , ("<think>", 248068), ("</think>", 248069)
  , ("<|audio_start|>", 248070), ("<|audio_end|>", 248071)
  , ("<tts_pad>", 248072), ("<tts_text_bos>", 248073)
  , ("<tts_text_eod>", 248074), ("<tts_text_bos_single>", 248075)
  , ("<|audio_pad|>", 248076) ]

/-- Loaded BPE merge table, reverse byte vocabulary, and special-token table
    (supports both Qwen4 `tiktoken.model` and Mistral 5 Nano Tekken `v15` `tekken.json`). -/
structure Qwen4Tokenizer where
  ranks : BpeRankMap
  idToBytes : Array ByteArray
  firstSpecial : UInt32
  specials : List (String × UInt32)
  isTekken : Bool := false

instance : Inhabited Qwen4Tokenizer where
  default := { ranks := default, idToBytes := #[], firstSpecial := 0, specials := [], isTekken := false }

/-- True when `id` is a stop token (`</s>` for Tekken `v15`; `<|im_end|>` / `<|endoftext|>` for Qwen4). -/
def isQwen4StopToken (tok : Qwen4Tokenizer) (id : UInt32) : Bool :=
  if tok.isTekken then
    id == tekkenEosId || tok.specials.any fun (s, sid) => sid == id && s == "</s>"
  else
    id == qwen4ImEndId || id == qwen4EndOfTextId ||
    tok.specials.any fun (s, sid) => sid == id && (s == "<|im_end|>" || s == "<|endoftext|>")

/-- True when `id` is a control/special token to omit during `skipSpecial = true` text decoding.
    Note: in Tekken `v15`, special tokens occupy `[0, firstSpecial)` (`0..999`), whereas in Qwen4
    they occupy `[firstSpecial, vocabSize)`. -/
@[inline] def isSpecialTokenId (tok : Qwen4Tokenizer) (id : UInt32) : Bool :=
  if tok.isTekken then id < tok.firstSpecial else id ≥ tok.firstSpecial

private def b64Val (b : UInt8) : Option UInt32 :=
  if 65 ≤ b && b ≤ 90 then some (b.toUInt32 - 65)
  else if 97 ≤ b && b ≤ 122 then some (b.toUInt32 - 71)
  else if 48 ≤ b && b ≤ 57 then some (b.toUInt32 + 4)
  else if b == 43 then some 62
  else if b == 47 then some 63
  else none

private def b64ValFlex (b : UInt8) : Option UInt32 :=
  if 65 ≤ b && b ≤ 90 then some (b.toUInt32 - 65)
  else if 97 ≤ b && b ≤ 122 then some (b.toUInt32 - 71)
  else if 48 ≤ b && b ≤ 57 then some (b.toUInt32 + 4)
  else if b == 43 || b == 45 then some 62
  else if b == 47 || b == 95 then some 63
  else none

/-- Decode standard or URL-safe Base64 string (ignoring whitespace and optional `=` padding). -/
def decodeBase64Flex? (s : String) : Option ByteArray := Id.run do
  let raw := s.toUTF8
  let mut clean : Array UInt8 := Array.mkEmpty raw.size
  for i in [:raw.size] do
    let b := raw.get! i
    if b != 32 && b != 10 && b != 13 && b != 9 && b != 61 then
      clean := clean.push b
  let n := clean.size
  if n == 0 then return some ByteArray.empty
  if n % 4 == 1 then return none
  let mut out := ByteArray.emptyWithCapacity ((n * 3) / 4 + 3)
  let mut i := 0
  while i + 4 ≤ n do
    let some v0 := b64ValFlex clean[i]! | return none
    let some v1 := b64ValFlex clean[i + 1]! | return none
    let some v2 := b64ValFlex clean[i + 2]! | return none
    let some v3 := b64ValFlex clean[i + 3]! | return none
    let w := (v0 <<< 18) ||| (v1 <<< 12) ||| (v2 <<< 6) ||| v3
    out := out.push ((w >>> 16).toUInt8)
    out := out.push (((w >>> 8) &&& 0xFF).toUInt8)
    out := out.push ((w &&& 0xFF).toUInt8)
    i := i + 4
  let rem := n - i
  if rem == 2 then
    let some v0 := b64ValFlex clean[i]! | return none
    let some v1 := b64ValFlex clean[i + 1]! | return none
    let w := (v0 <<< 18) ||| (v1 <<< 12)
    out := out.push ((w >>> 16).toUInt8)
  else if rem == 3 then
    let some v0 := b64ValFlex clean[i]! | return none
    let some v1 := b64ValFlex clean[i + 1]! | return none
    let some v2 := b64ValFlex clean[i + 2]! | return none
    let w := (v0 <<< 18) ||| (v1 <<< 12) ||| (v2 <<< 6)
    out := out.push ((w >>> 16).toUInt8)
    out := out.push (((w >>> 8) &&& 0xFF).toUInt8)
  return some out

/-- Decode standard padded Base64 bytes `[start, stop)` from `raw`. -/
def decodeBase64Slice? (raw : ByteArray) (start stop : Nat) : Option ByteArray := Id.run do
  if start ≥ stop || stop > raw.size then return none
  let len := stop - start
  if len == 0 || len % 4 != 0 then return none
  let mut out := ByteArray.emptyWithCapacity ((len / 4) * 3)
  let mut i := start
  while i + 4 ≤ stop do
    let c0 := raw.get! i
    let c1 := raw.get! (i + 1)
    let c2 := raw.get! (i + 2)
    let c3 := raw.get! (i + 3)
    let some v0 := b64Val c0 | return none
    let some v1 := b64Val c1 | return none
    if c2 == 61 then
      if c3 != 61 || i + 4 != stop then return none
      let w := (v0 <<< 18) ||| (v1 <<< 12)
      out := out.push ((w >>> 16).toUInt8)
    else if c3 == 61 then
      if i + 4 != stop then return none
      let some v2 := b64Val c2 | return none
      let w := (v0 <<< 18) ||| (v1 <<< 12) ||| (v2 <<< 6)
      out := out.push ((w >>> 16).toUInt8)
      out := out.push (((w >>> 8) &&& 0xFF).toUInt8)
    else
      let some v2 := b64Val c2 | return none
      let some v3 := b64Val c3 | return none
      let w := (v0 <<< 18) ||| (v1 <<< 12) ||| (v2 <<< 6) ||| v3
      out := out.push ((w >>> 16).toUInt8)
      out := out.push (((w >>> 8) &&& 0xFF).toUInt8)
      out := out.push ((w &&& 0xFF).toUInt8)
    i := i + 4
  return some out

private def parseDecimalSlice? (raw : ByteArray) (start stop : Nat) : Option UInt32 := Id.run do
  if start ≥ stop || stop > raw.size then return none
  let mut acc : Nat := 0
  for i in [start:stop] do
    let b := raw.get! i
    if b < 48 || b > 57 then return none
    acc := acc * 10 + (b.toNat - 48)
    if acc > maxTiktokenRank then return none
  return some acc.toUInt32

/-- Parse `tiktoken.model` raw bytes (`<base64> <rank>` per line) + attach `specials`. -/
def parseTiktokenBytes (raw : ByteArray)
    (specials : List (String × UInt32) := qwen4SpecialTokens) : Except String Qwen4Tokenizer := Id.run do
  let mut entries : Array (ByteArray × UInt32) := Array.mkEmpty 256
  let mut maxId : Nat := 0
  let mut pos : Nat := 0
  let n := raw.size
  while pos < n do
    let mut lineEnd := pos
    while lineEnd < n && raw.get! lineEnd != 10 do
      lineEnd := lineEnd + 1
    let mut stop := lineEnd
    if stop > pos && raw.get! (stop - 1) == 13 then
      stop := stop - 1
    if stop > pos then
      let mut sp := pos
      while sp < stop && raw.get! sp != 32 do
        sp := sp + 1
      if sp ≥ stop then
        return .error s!"tiktoken.model: missing space separator near byte {pos}"
      let some tokBytes := decodeBase64Slice? raw pos sp
        | return .error s!"tiktoken.model: invalid base64 near byte {pos}"
      let mut rankStart := sp + 1
      while rankStart < stop && raw.get! rankStart == 32 do
        rankStart := rankStart + 1
      let some rank := parseDecimalSlice? raw rankStart stop
        | return .error s!"tiktoken.model: invalid or out-of-range rank near byte {pos}"
      if entries.size ≥ maxTiktokenRank then
        return .error "tiktoken.model: entry count exceeds maxTiktokenRank"
      entries := entries.push (tokBytes, rank)
      if rank.toNat > maxId then maxId := rank.toNat
    pos := lineEnd + 1
  if entries.isEmpty then
    return .error "tiktoken.model: empty vocabulary"
  let baseCount := entries.size
  if maxId > baseCount + 1024 then
    return .error s!"tiktoken.model: sparse rank {maxId} exceeds baseCount ({baseCount}) + 1024"
  for (_, sid) in specials do
    if sid.toNat > maxTiktokenRank then
      return .error s!"tiktoken.model: special token ID {sid} exceeds maxTiktokenRank"
    if sid.toNat > maxId then maxId := sid.toNat
  let vocabSize := max maxId (baseCount + 275) + 1
  if vocabSize > maxTiktokenRank + 277 then
    return .error s!"tiktoken.model: vocabSize {vocabSize} exceeds cap"
  let mut idToBytes := Array.replicate vocabSize ByteArray.empty
  let mut ranks := BpeRankMap.emptyWithCapacity entries.size
  for (tb, rk) in entries do
    ranks := ranks.insert tb rk
    if rk.toNat < idToBytes.size then
      idToBytes := idToBytes.set! rk.toNat tb
  for i in [baseCount : vocabSize] do
    let placeholder := s!"<|reserved_token_{i}|>".toUTF8
    idToBytes := idToBytes.set! i placeholder
  for (s, sid) in specials do
    if sid.toNat < idToBytes.size then
      idToBytes := idToBytes.set! sid.toNat s.toUTF8
  return .ok { ranks, idToBytes, firstSpecial := baseCount.toUInt32, specials, isTekken := false }

private def skipJsonWsBytes (raw : ByteArray) (pos0 : Nat) : Nat := Id.run do
  let mut p := pos0
  let n := raw.size
  while p < n do
    let b := raw.get! p
    if b == 32 || b == 10 || b == 13 || b == 9 then
      p := p + 1
    else
      return p
  return p

private def hexValByte? (b : UInt8) : Option Nat :=
  if 48 ≤ b && b ≤ 57 then some (b.toNat - 48)
  else if 97 ≤ b && b ≤ 102 then some (b.toNat - 87)
  else if 65 ≤ b && b ≤ 70 then some (b.toNat - 55)
  else none

private def parseHex4Bytes? (raw : ByteArray) (p : Nat) : Option Nat :=
  if p + 4 > raw.size then none
  else
    match hexValByte? (raw.get! p), hexValByte? (raw.get! (p + 1)),
          hexValByte? (raw.get! (p + 2)), hexValByte? (raw.get! (p + 3)) with
    | some a, some b, some c, some d => some (a * 4096 + b * 256 + c * 16 + d)
    | _, _, _, _ => none

private def pushUtf8Codepoint (out : ByteArray) (cp : Nat) : ByteArray :=
  if cp ≤ 0x7F then
    out.push cp.toUInt8
  else if cp ≤ 0x7FF then
    (out.push (0xC0 ||| (cp >>> 6)).toUInt8).push (0x80 ||| (cp &&& 0x3F)).toUInt8
  else if cp ≤ 0xFFFF then
    ((out.push (0xE0 ||| (cp >>> 12)).toUInt8).push (0x80 ||| ((cp >>> 6) &&& 0x3F)).toUInt8).push
      (0x80 ||| (cp &&& 0x3F)).toUInt8
  else
    (((out.push (0xF0 ||| (cp >>> 18)).toUInt8).push (0x80 ||| ((cp >>> 12) &&& 0x3F)).toUInt8).push
      (0x80 ||| ((cp >>> 6) &&& 0x3F)).toUInt8).push (0x80 ||| (cp &&& 0x3F)).toUInt8

/-- Parse a JSON string starting at `openQuote` (`raw[openQuote] == '\"'`), returning `(utf8Bytes, posAfterCloseQuote)`. -/
private def parseJsonStringBytes? (raw : ByteArray) (openQuote : Nat) : Option (ByteArray × Nat) := Id.run do
  let n := raw.size
  if openQuote ≥ n || raw.get! openQuote != 34 then return none
  let mut p := openQuote + 1
  -- Fast scan for unescaped ASCII/UTF-8 strings without `\`
  let mut hasEsc := false
  let mut scan := p
  while scan < n && raw.get! scan != 34 do
    if raw.get! scan == 92 then
      hasEsc := true
      scan := n
    else
      scan := scan + 1
  if !hasEsc then
    if scan ≥ n then return none
    return some (raw.extract p scan, scan + 1)
  let mut out := ByteArray.emptyWithCapacity 32
  while p < n do
    let b := raw.get! p
    if b == 34 then
      return some (out, p + 1)
    else if b == 92 then
      if p + 1 ≥ n then return none
      let e := raw.get! (p + 1)
      if e == 34 then out := out.push 34; p := p + 2
      else if e == 92 then out := out.push 92; p := p + 2
      else if e == 47 then out := out.push 47; p := p + 2
      else if e == 98 then out := out.push 8; p := p + 2
      else if e == 102 then out := out.push 12; p := p + 2
      else if e == 110 then out := out.push 10; p := p + 2
      else if e == 114 then out := out.push 13; p := p + 2
      else if e == 116 then out := out.push 9; p := p + 2
      else if e == 117 then
        let some hi := parseHex4Bytes? raw (p + 2) | return none
        if 0xD800 ≤ hi && hi ≤ 0xDBFF && p + 12 ≤ n && raw.get! (p + 6) == 92 && raw.get! (p + 7) == 117 then
          match parseHex4Bytes? raw (p + 8) with
          | some lo =>
            if 0xDC00 ≤ lo && lo ≤ 0xDFFF then
              let cp := 0x10000 + (hi - 0xD800) * 1024 + (lo - 0xDC00)
              out := pushUtf8Codepoint out cp
              p := p + 12
            else
              out := pushUtf8Codepoint out 0xFFFD
              p := p + 6
          | none => return none
        else
          let cp := if 0xD800 ≤ hi && hi ≤ 0xDFFF then 0xFFFD else hi
          out := pushUtf8Codepoint out cp
          p := p + 6
      else return none
    else
      out := out.push b
      p := p + 1
  return none

private def parseJsonNatBytes? (raw : ByteArray) (pos0 : Nat) : Option (Nat × Nat) := Id.run do
  let p0 := skipJsonWsBytes raw pos0
  let n := raw.size
  if p0 ≥ n then return none
  let b0 := raw.get! p0
  if b0 < 48 || b0 > 57 then return none
  let mut p := p0
  let mut acc : Nat := 0
  while p < n do
    let b := raw.get! p
    if 48 ≤ b && b ≤ 57 then
      acc := acc * 10 + (b.toNat - 48)
      if acc > maxTiktokenRank then return none
      p := p + 1
    else
      return some (acc, p)
  return some (acc, p)

private def skipJsonValBytes? (raw : ByteArray) (pos0 : Nat) : Option Nat := Id.run do
  let p0 := skipJsonWsBytes raw pos0
  let n := raw.size
  if p0 ≥ n then return none
  let c0 := raw.get! p0
  if c0 == 34 then
    let mut p := p0 + 1
    while p < n do
      let b := raw.get! p
      if b == 34 then return some (p + 1)
      else if b == 92 then p := p + 2
      else p := p + 1
    return none
  else if c0 == 123 || c0 == 91 then
    let mut p := p0 + 1
    let mut depth : Nat := 1
    let mut inStr := false
    while p < n && depth > 0 do
      let b := raw.get! p
      if inStr then
        if b == 92 then p := p + 2
        else
          if b == 34 then inStr := false
          p := p + 1
      else
        if b == 34 then inStr := true; p := p + 1
        else if b == 123 || b == 91 then depth := depth + 1; p := p + 1
        else if b == 125 || b == 93 then depth := depth - 1; p := p + 1
        else p := p + 1
    return if depth == 0 then some p else none
  else
    let mut p := p0
    while p < n do
      let b := raw.get! p
      if b == 44 || b == 125 || b == 93 || b == 32 || b == 10 || b == 13 || b == 9 then
        return if p > p0 then some p else none
      p := p + 1
    return if p > p0 then some p else none

private def eqAsciiBytes (ba : ByteArray) (lit : String) : Bool :=
  ba == lit.toUTF8

/-- Parse Mistral Tekken `v15` `tekken.json` raw bytes (`special_tokens` `[0..numSpecial)` + `vocab` `[numSpecial..vocabSize)`). -/
def parseTekkenJsonBytes (raw : ByteArray) : Except String Qwen4Tokenizer := Id.run do
  let n := raw.size
  let p0 := skipJsonWsBytes raw 0
  if p0 ≥ n || raw.get! p0 != 123 then
    return .error "tekken.json: expected top-level JSON object"
  let mut numSpecial : Nat := 1000
  let mut vocabSize : Nat := 262144
  let mut rawSpecials : Array (Nat × ByteArray) := Array.mkEmpty 1000
  let mut rawVocab : Array (Nat × ByteArray) := Array.mkEmpty 262144
  let mut p := skipJsonWsBytes raw (p0 + 1)
  if p < n && raw.get! p == 125 then
    return .error "tekken.json: empty JSON object"
  while p < n do
    p := skipJsonWsBytes raw p
    let some (topKey, afterKey) := parseJsonStringBytes? raw p
      | return .error s!"tekken.json: expected top-level key near byte {p}"
    let colonPos := skipJsonWsBytes raw afterKey
    if colonPos ≥ n || raw.get! colonPos != 58 then
      return .error s!"tekken.json: expected ':' after top-level key near byte {afterKey}"
    let valPos := skipJsonWsBytes raw (colonPos + 1)
    if eqAsciiBytes topKey "config" then
      if valPos ≥ n || raw.get! valPos != 123 then
        return .error "tekken.json: config must be an object"
      let mut cp := skipJsonWsBytes raw (valPos + 1)
      let mut cfgDone := cp < n && raw.get! cp == 125
      if cfgDone then cp := cp + 1
      while !cfgDone && cp < n do
        cp := skipJsonWsBytes raw cp
        let some (ck, afterCk) := parseJsonStringBytes? raw cp
          | return .error "tekken.json: malformed config key"
        let cColon := skipJsonWsBytes raw afterCk
        if cColon ≥ n || raw.get! cColon != 58 then
          return .error "tekken.json: expected ':' in config"
        let cvPos := skipJsonWsBytes raw (cColon + 1)
        if eqAsciiBytes ck "default_num_special_tokens" then
          let some (ns, afterCv) := parseJsonNatBytes? raw cvPos
            | return .error "tekken.json: invalid default_num_special_tokens"
          numSpecial := ns
          cp := afterCv
        else if eqAsciiBytes ck "default_vocab_size" then
          let some (vs, afterCv) := parseJsonNatBytes? raw cvPos
            | return .error "tekken.json: invalid default_vocab_size"
          vocabSize := vs
          cp := afterCv
        else
          let some afterCv := skipJsonValBytes? raw cvPos
            | return .error "tekken.json: malformed config value"
          cp := afterCv
        cp := skipJsonWsBytes raw cp
        if cp < n && raw.get! cp == 44 then cp := cp + 1
        else if cp < n && raw.get! cp == 125 then cp := cp + 1; cfgDone := true
        else return .error "tekken.json: expected ',' or '}' in config"
      p := cp
    else if eqAsciiBytes topKey "special_tokens" then
      if valPos ≥ n || raw.get! valPos != 91 then
        return .error "tekken.json: special_tokens must be an array"
      let mut sp := skipJsonWsBytes raw (valPos + 1)
      let mut arrDone := sp < n && raw.get! sp == 93
      if arrDone then sp := sp + 1
      while !arrDone && sp < n do
        sp := skipJsonWsBytes raw sp
        if sp ≥ n || raw.get! sp != 123 then
          return .error s!"tekken.json: expected special_token object near byte {sp}"
        let mut op := skipJsonWsBytes raw (sp + 1)
        let mut rk? : Option Nat := none
        let mut tstr? : Option ByteArray := none
        let mut objDone := op < n && raw.get! op == 125
        if objDone then op := op + 1
        while !objDone && op < n do
          op := skipJsonWsBytes raw op
          let some (fk, afterFk) := parseJsonStringBytes? raw op
            | return .error "tekken.json: malformed special_token key"
          let fColon := skipJsonWsBytes raw afterFk
          if fColon ≥ n || raw.get! fColon != 58 then
            return .error "tekken.json: expected ':' in special_token"
          let fvPos := skipJsonWsBytes raw (fColon + 1)
          if eqAsciiBytes fk "rank" then
            let some (rVal, afterFv) := parseJsonNatBytes? raw fvPos
              | return .error "tekken.json: invalid special_token rank"
            rk? := some rVal
            op := afterFv
          else if eqAsciiBytes fk "token_str" then
            let some (sVal, afterFv) := parseJsonStringBytes? raw fvPos
              | return .error "tekken.json: invalid special_token token_str"
            tstr? := some sVal
            op := afterFv
          else
            let some afterFv := skipJsonValBytes? raw fvPos
              | return .error "tekken.json: malformed special_token field"
            op := afterFv
          op := skipJsonWsBytes raw op
          if op < n && raw.get! op == 44 then op := op + 1
          else if op < n && raw.get! op == 125 then op := op + 1; objDone := true
          else return .error "tekken.json: expected ',' or '}' in special_token"
        match rk?, tstr? with
        | some rk, some ts => rawSpecials := rawSpecials.push (rk, ts)
        | _, _ => return .error "tekken.json: special_token missing rank or token_str"
        sp := skipJsonWsBytes raw op
        if sp < n && raw.get! sp == 44 then sp := sp + 1
        else if sp < n && raw.get! sp == 93 then sp := sp + 1; arrDone := true
        else return .error "tekken.json: expected ',' or ']' in special_tokens"
      p := sp
    else if eqAsciiBytes topKey "vocab" then
      if valPos ≥ n || raw.get! valPos != 91 then
        return .error "tekken.json: vocab must be an array"
      let mut vp := skipJsonWsBytes raw (valPos + 1)
      let mut arrDone := vp < n && raw.get! vp == 93
      if arrDone then vp := vp + 1
      while !arrDone && vp < n do
        vp := skipJsonWsBytes raw vp
        if vp ≥ n || raw.get! vp != 123 then
          return .error s!"tekken.json: expected vocab object near byte {vp}"
        let mut op := skipJsonWsBytes raw (vp + 1)
        let mut rk? : Option Nat := none
        let mut tb? : Option ByteArray := none
        let mut objDone := op < n && raw.get! op == 125
        if objDone then op := op + 1
        while !objDone && op < n do
          op := skipJsonWsBytes raw op
          let some (fk, afterFk) := parseJsonStringBytes? raw op
            | return .error "tekken.json: malformed vocab key"
          let fColon := skipJsonWsBytes raw afterFk
          if fColon ≥ n || raw.get! fColon != 58 then
            return .error "tekken.json: expected ':' in vocab entry"
          let fvPos := skipJsonWsBytes raw (fColon + 1)
          if eqAsciiBytes fk "rank" then
            let some (rVal, afterFv) := parseJsonNatBytes? raw fvPos
              | return .error "tekken.json: invalid vocab rank"
            rk? := some rVal
            op := afterFv
          else if eqAsciiBytes fk "token_bytes" then
            if fvPos ≥ n || raw.get! fvPos != 34 then
              return .error "tekken.json: token_bytes must be a string"
            let mut closeQ := fvPos + 1
            while closeQ < n && raw.get! closeQ != 34 do
              closeQ := closeQ + 1
            if closeQ ≥ n then return .error "tekken.json: unterminated token_bytes"
            let some decoded := decodeBase64Slice? raw (fvPos + 1) closeQ
              | return .error s!"tekken.json: invalid base64 token_bytes near byte {fvPos}"
            tb? := some decoded
            op := closeQ + 1
          else
            let some afterFv := skipJsonValBytes? raw fvPos
              | return .error "tekken.json: malformed vocab field"
            op := afterFv
          op := skipJsonWsBytes raw op
          if op < n && raw.get! op == 44 then op := op + 1
          else if op < n && raw.get! op == 125 then op := op + 1; objDone := true
          else return .error "tekken.json: expected ',' or '}' in vocab entry"
        match rk?, tb? with
        | some rk, some tb =>
          if rawVocab.size ≥ maxTiktokenRank then
            return .error "tekken.json: vocab exceeds maxTiktokenRank"
          rawVocab := rawVocab.push (rk, tb)
        | _, _ => return .error "tekken.json: vocab entry missing rank or token_bytes"
        vp := skipJsonWsBytes raw op
        if vp < n && raw.get! vp == 44 then vp := vp + 1
        else if vp < n && raw.get! vp == 93 then vp := vp + 1; arrDone := true
        else return .error "tekken.json: expected ',' or ']' in vocab"
      p := vp
    else
      let some afterVal := skipJsonValBytes? raw valPos
        | return .error s!"tekken.json: malformed top-level value near byte {valPos}"
      p := afterVal
    p := skipJsonWsBytes raw p
    if p < n && raw.get! p == 44 then p := p + 1
    else if p < n && raw.get! p == 125 then p := n
    else return .error s!"tekken.json: expected ',' or '}' at top level near byte {p}"
  if rawVocab.isEmpty then
    return .error "tekken.json: empty vocab"
  if vocabSize ≤ numSpecial || vocabSize > maxTiktokenRank then
    return .error s!"tekken.json: invalid vocabSize={vocabSize} numSpecial={numSpecial}"
  let baseLimit := vocabSize - numSpecial
  let mut idToBytes := Array.replicate vocabSize ByteArray.empty
  for i in [:numSpecial] do
    idToBytes := idToBytes.set! i s!"<SPECIAL_{i}>".toUTF8
  let mut specialsList : Array (String × UInt32) := #[]
  for (rk, ts) in rawSpecials do
    if rk < numSpecial then
      idToBytes := idToBytes.set! rk ts
      let s := String.fromUTF8Lossy ts
      if !s.startsWith "<SPECIAL_" then
        specialsList := specialsList.push (s, rk.toUInt32)
  if specialsList.isEmpty then
    for (s, sid) in tekkenDefaultSpecials do
      if sid.toNat < numSpecial then
        idToBytes := idToBytes.set! sid.toNat s.toUTF8
        specialsList := specialsList.push (s, sid)
  let mut ranks := BpeRankMap.emptyWithCapacity baseLimit
  for (rk, tb) in rawVocab do
    if rk < baseLimit then
      let tid := numSpecial + rk
      ranks := ranks.insert tb tid.toUInt32
      idToBytes := idToBytes.set! tid tb
  return .ok {
    ranks
    idToBytes
    firstSpecial := numSpecial.toUInt32
    specials := specialsList.toList
    isTekken := true }

/-- Load `tiktoken.model` or Mistral Tekken `v15` `tekken.json` from a file or directory path. -/
def loadQwen4Tokenizer (path : System.FilePath) : IO Qwen4Tokenizer := do
  let file ←
    if ← path.isDir then
      let tek := path / "tekken.json"
      let tik := path / "tiktoken.model"
      if (← tek.pathExists) && !(← tik.pathExists) then pure tek else pure tik
    else pure path
  let raw ← IO.FS.readBinFile file
  let firstNonWs := skipJsonWsBytes raw 0
  let isJson := file.toString.endsWith ".json" || (firstNonWs < raw.size && raw.get! firstNonWs == 123)
  let parsed := if isJson then parseTekkenJsonBytes raw else parseTiktokenBytes raw qwen4SpecialTokens
  match parsed with
  | .ok tok => return tok
  | .error msg => throw (IO.userError msg)

private def isCrLf (c : Char) : Bool := c == '\r' || c == '\n'

private def isWs (c : Char) : Bool :=
  c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\x0b' || c == '\x0c' ||
  c.toNat == 0x00A0 || c.toNat == 0x2000 || c.toNat == 0x3000

private def isDigitChar (c : Char) : Bool :=
  ('0' ≤ c && c ≤ '9') || (0x0660 ≤ c.toNat && c.toNat ≤ 0x0669) ||
  (0xFF10 ≤ c.toNat && c.toNat ≤ 0xFF19)

private def isLetterOrMark (c : Char) : Bool :=
  ('A' ≤ c && c ≤ 'Z') || ('a' ≤ c && c ≤ 'z') ||
  let u := c.toNat
  (0x00C0 ≤ u && u ≤ 0x02AF && u != 0x00D7 && u != 0x00F7) ||
  (0x0300 ≤ u && u ≤ 0x1FFF) ||
  (0x3040 ≤ u && u ≤ 0x9FFF) ||
  (0xAC00 ≤ u && u ≤ 0xD7AF)

private def isUpperLetter (c : Char) : Bool :=
  ('A' ≤ c && c ≤ 'Z') ||
  let u := c.toNat
  (0x00C0 ≤ u && u ≤ 0x00DE && u != 0x00D7) ||
  (0x0100 ≤ u && u ≤ 0x017E && u % 2 == 0) ||
  (0x0391 ≤ u && u ≤ 0x03A9) ||
  (0x0410 ≤ u && u ≤ 0x042F) || (0x0400 ≤ u && u ≤ 0x040F)

private def isLowerLetter (c : Char) : Bool :=
  ('a' ≤ c && c ≤ 'z') ||
  let u := c.toNat
  (0x00DF ≤ u && u ≤ 0x00FF && u != 0x00F7) ||
  (0x0100 ≤ u && u ≤ 0x017F && u % 2 == 1) ||
  (0x03B1 ≤ u && u ≤ 0x03C9) ||
  (0x0430 ≤ u && u ≤ 0x044F) || (0x0450 ≤ u && u ≤ 0x045F)

private def isOtherLetterOrMark (c : Char) : Bool :=
  isLetterOrMark c && !isUpperLetter c && !isLowerLetter c

private def toLowerAscii (c : Char) : Char :=
  if 'A' ≤ c && c ≤ 'Z' then Char.ofNat (c.toNat + 32) else c

private def contractionLen (cs : Array Char) (i : Nat) : Nat :=
  if h0 : i < cs.size then
    if cs[i] != '\'' then 0
    else if i + 2 < cs.size then
      let c1 := toLowerAscii (cs.getD (i + 1) ' ')
      let c2 := toLowerAscii (cs.getD (i + 2) ' ')
      if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') then 3
      else if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' then 2
      else 0
    else if i + 1 < cs.size then
      let c1 := toLowerAscii (cs.getD (i + 1) ' ')
      if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' then 2 else 0
    else 0
  else 0

private def isPunctSym (c : Char) : Bool :=
  !isWs c && !isLetterOrMark c && !isDigitChar c

private def pushChunkedUtf8 (out : Array ByteArray) (cs : Array Char) (start stop : Nat) : Array ByteArray := Id.run do
  let mut res := out
  let mut p := start
  while p < stop do
    let q := min stop (p + maxBpePieceChars)
    let mut s := ""
    for k in [p:q] do
      s := s.push (cs.getD k ' ')
    res := res.push s.toUTF8
    p := q
  return res

/-- Qwen4 `pat_str` pre-tokenizer producing UTF-8 pieces (runs capped to `maxBpePieceChars`). -/
def preTokenize (text : String) : Array ByteArray := Id.run do
  let cs := text.toList.toArray
  let n := cs.size
  let mut out : Array ByteArray := #[]
  let mut i : Nat := 0
  while i < n do
    let c := cs.getD i ' '
    let cl := contractionLen cs i
    if cl > 0 then
      out := pushChunkedUtf8 out cs i (i + cl)
      i := i + cl
    else if isLetterOrMark c ||
        (!isCrLf c && !isDigitChar c && i + 1 < n && isLetterOrMark (cs.getD (i + 1) ' ')) then
      let mut j := if isLetterOrMark c then i + 1 else i + 2
      while j < n && isLetterOrMark (cs.getD j ' ') do
        j := j + 1
      out := pushChunkedUtf8 out cs i j
      i := j
    else if isDigitChar c then
      out := pushChunkedUtf8 out cs i (i + 1)
      i := i + 1
    else if isPunctSym c || (c == ' ' && i + 1 < n && isPunctSym (cs.getD (i + 1) ' ')) then
      let mut j := if c == ' ' then i + 2 else i + 1
      while j < n && isPunctSym (cs.getD j ' ') do
        j := j + 1
      while j < n && isCrLf (cs.getD j ' ') do
        j := j + 1
      out := pushChunkedUtf8 out cs i j
      i := j
    else if isWs c then
      let mut wsEnd := i + 1
      let mut lastNl : Option Nat := if isCrLf c then some (i + 1) else none
      while wsEnd < n && isWs (cs.getD wsEnd ' ') do
        if isCrLf (cs.getD wsEnd ' ') then
          lastNl := some (wsEnd + 1)
        wsEnd := wsEnd + 1
      match lastNl with
      | some nlStop =>
        out := pushChunkedUtf8 out cs i nlStop
        i := nlStop
      | none =>
        if wsEnd == n then
          out := pushChunkedUtf8 out cs i wsEnd
          i := wsEnd
        else if wsEnd - i > 1 then
          out := pushChunkedUtf8 out cs i (wsEnd - 1)
          i := wsEnd - 1
        else
          out := pushChunkedUtf8 out cs i wsEnd
          i := wsEnd
    else
      out := pushChunkedUtf8 out cs i (i + 1)
      i := i + 1
  return out

/-- Standard tiktoken byte-pair merge on one pre-tokenized byte piece. -/
def bpeEncodePiece (tok : Qwen4Tokenizer) (piece : ByteArray) : Array UInt32 := Id.run do
  if piece.isEmpty then return #[]
  if let some id := tok.ranks.get? piece then
    return #[id]
  let mut parts : Array ByteArray := Array.mkEmpty piece.size
  for i in [:piece.size] do
    parts := parts.push (ByteArray.mk #[piece.get! i])
  let mut fuel := piece.size
  while fuel > 0 && parts.size > 1 do
    fuel := fuel - 1
    let mut bestIdx : Option Nat := none
    let mut bestRank : UInt32 := 0xFFFFFFFF
    for i in [:parts.size - 1] do
      let merged := (parts.getD i ByteArray.empty) ++ (parts.getD (i + 1) ByteArray.empty)
      if let some rk := tok.ranks.get? merged then
        if bestIdx.isNone || rk < bestRank then
          bestRank := rk
          bestIdx := some i
    match bestIdx with
    | none => fuel := 0
    | some idx =>
      let mut nextParts : Array ByteArray := Array.mkEmpty (parts.size - 1)
      for k in [:idx] do
        nextParts := nextParts.push (parts.getD k ByteArray.empty)
      nextParts := nextParts.push ((parts.getD idx ByteArray.empty) ++ (parts.getD (idx + 1) ByteArray.empty))
      for k in [idx + 2 : parts.size] do
        nextParts := nextParts.push (parts.getD k ByteArray.empty)
      parts := nextParts
  let mut ids : Array UInt32 := Array.mkEmpty parts.size
  for p in parts do
    if let some id := tok.ranks.get? p then
      ids := ids.push id
    else
      for i in [:p.size] do
        if let some bid := tok.ranks.get? (ByteArray.mk #[p.get! i]) then
          ids := ids.push bid
  return ids

/-- Mistral Tekken `v15` pre-tokenizer (`CamelCase` + right-aligned 3-digit `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` + ` ?[^\s\p{L}\p{N}]+[\r\n/]*`). -/
def preTokenizeTekken (text : String) : Array ByteArray := Id.run do
  let cs := text.toList.toArray
  let n := cs.size
  let mut out : Array ByteArray := #[]
  let mut i : Nat := 0
  while i < n do
    let c := cs.getD i ' '
    if isLetterOrMark c ||
        (!isCrLf c && !isDigitChar c && i + 1 < n && isLetterOrMark (cs.getD (i + 1) ' ')) then
      let startL := if isLetterOrMark c then i else i + 1
      let mut uEnd := startL
      let mut sawOther := false
      while uEnd < n do
        let cu := cs.getD uEnd ' '
        if isUpperLetter cu then
          uEnd := uEnd + 1
        else if isOtherLetterOrMark cu then
          sawOther := true
          uEnd := uEnd + 1
        else
          break
      if uEnd < n && (isLowerLetter (cs.getD uEnd ' ') || isOtherLetterOrMark (cs.getD uEnd ' ')) then
        let mut j := uEnd + 1
        while j < n do
          let cl := cs.getD j ' '
          if isLowerLetter cl || isOtherLetterOrMark cl then
            j := j + 1
          else
            break
        out := pushChunkedUtf8 out cs i j
        i := j
      else if sawOther || uEnd > startL then
        out := pushChunkedUtf8 out cs i uEnd
        i := uEnd
      else
        let mut j := startL + 1
        while j < n && (isLowerLetter (cs.getD j ' ') || isOtherLetterOrMark (cs.getD j ' ')) do
          j := j + 1
        out := pushChunkedUtf8 out cs i j
        i := j
    else if isDigitChar c then
      let mut dEnd := i + 1
      while dEnd < n && isDigitChar (cs.getD dEnd ' ') do
        dEnd := dEnd + 1
      let mut p := i
      while p < dEnd do
        let rem := dEnd - p
        let k := if rem % 3 == 0 then 3 else rem % 3
        out := pushChunkedUtf8 out cs p (p + k)
        p := p + k
      i := dEnd
    else if isPunctSym c || (c == ' ' && i + 1 < n && isPunctSym (cs.getD (i + 1) ' ')) then
      let mut j := if c == ' ' then i + 2 else i + 1
      while j < n && isPunctSym (cs.getD j ' ') do
        j := j + 1
      while j < n && (isCrLf (cs.getD j ' ') || cs.getD j ' ' == '/') do
        j := j + 1
      out := pushChunkedUtf8 out cs i j
      i := j
    else if isWs c then
      let mut wsEnd := i + 1
      let mut lastNl : Option Nat := if isCrLf c then some (i + 1) else none
      while wsEnd < n && isWs (cs.getD wsEnd ' ') do
        if isCrLf (cs.getD wsEnd ' ') then
          lastNl := some (wsEnd + 1)
        wsEnd := wsEnd + 1
      match lastNl with
      | some nlStop =>
        out := pushChunkedUtf8 out cs i nlStop
        i := nlStop
      | none =>
        if wsEnd == n then
          out := pushChunkedUtf8 out cs i wsEnd
          i := wsEnd
        else if wsEnd - i > 1 then
          out := pushChunkedUtf8 out cs i (wsEnd - 1)
          i := wsEnd - 1
        else
          out := pushChunkedUtf8 out cs i wsEnd
          i := wsEnd
    else
      out := pushChunkedUtf8 out cs i (i + 1)
      i := i + 1
  return out

private def encodeOrdinary (tok : Qwen4Tokenizer) (text : String) : Array UInt32 := Id.run do
  let mut out : Array UInt32 := #[]
  let pieces := if tok.isTekken then preTokenizeTekken text else preTokenize text
  for piece in pieces do
    out := out ++ bpeEncodePiece tok piece
  return out

private def findEarliestSpecial (specials : List (String × UInt32)) (s : String) :
    Option (String × String × UInt32) := Id.run do
  let mut best : Option (Nat × String × String × UInt32) := none
  for (pat, sid) in specials do
    if !pat.isEmpty then
      let parts := s.splitOn pat
      match parts with
      | pre :: rest :: tail =>
        let after := String.intercalate pat (rest :: tail)
        let preLen := pre.utf8ByteSize
        match best with
        | none => best := some (preLen, pre, after, sid)
        | some (curLen, _, _, _) =>
          if preLen < curLen then
            best := some (preLen, pre, after, sid)
      | _ => pure ()
  return best.map fun (_, pre, after, sid) => (pre, after, sid)

/-- Tokenize one segment. When `allowSpecial = false`, control-looking text stays ordinary bytes. -/
def encodeSegment (tok : Qwen4Tokenizer) (text : String) (allowSpecial : Bool := false) : Array UInt32 :=
  if text.isEmpty then #[]
  else if !allowSpecial then encodeOrdinary tok text
  else Id.run do
    let mut rem := text
    let mut out : Array UInt32 := #[]
    let mut fuel := text.utf8ByteSize + 1
    while fuel > 0 && !rem.isEmpty do
      fuel := fuel - 1
      match findEarliestSpecial tok.specials rem with
      | none =>
        out := out ++ encodeOrdinary tok rem
        rem := ""
      | some (pre, after, sid) =>
        if !pre.isEmpty then
          out := out ++ encodeOrdinary tok pre
        out := out.push sid
        rem := after
    return out

/-- One OpenAI-compatible chat message (supports text, multimodal content parts, and tool calls). -/
structure ChatMessage where
  role : String
  content : String
  reasoningContent : String := ""
  /-- Optional ordered `(allowSpecial, text)` segments for multimodal content parts. -/
  segments : List (Bool × String) := []
  /-- Optional historical assistant tool calls `(functionName, argumentsBodyXml)`. -/
  toolCallsXml : List String := []
  /-- Optional historical assistant tool calls `(functionName, rawArgumentsJson)` for Tekken `v15`. -/
  toolCallsRaw : List (String × String) := []
  deriving Repr, Inhabited, BEq

private def encodeMessageBody (tok : Qwen4Tokenizer) (m : ChatMessage) (trimOuter : Bool := false) : Array UInt32 := Id.run do
  if m.segments.isEmpty then
    let txt := if trimOuter then m.content.trimAscii.toString else m.content
    return if txt.isEmpty then #[] else encodeSegment tok txt false
  else
    let mut out : Array UInt32 := #[]
    for (allowSp, txt) in m.segments do
      if tok.isTekken && allowSp && txt == "<|vision_start|><|image_pad|><|vision_end|>" then
        out := out.push tekkenImgId
      else
        let piece := if trimOuter && !allowSp then txt.trimAscii.toString else txt
        if !piece.isEmpty then
          out := out ++ encodeSegment tok piece allowSp
    return out

private def encodeTekkenUserBody (tok : Qwen4Tokenizer) (m : ChatMessage) : Array UInt32 := Id.run do
  if m.segments.isEmpty then
    return if m.content.isEmpty then #[] else encodeSegment tok m.content false
  else
    -- `InstructTokenizerV15` sets `force_img_first = True` on user messages with `[img, text]` pairs
    let mut imgIds : Array UInt32 := #[]
    let mut txtIds : Array UInt32 := #[]
    for (allowSp, txt) in m.segments do
      if allowSp && (txt == "<|vision_start|><|image_pad|><|vision_end|>" || txt == "[IMG]") then
        imgIds := imgIds.push tekkenImgId
      else if !txt.isEmpty then
        txtIds := txtIds ++ encodeSegment tok txt allowSp
    return imgIds ++ txtIds

private def normalizeTekkenEffort? (effort : String) : Option String :=
  if effort == "off" || effort == "none" then none
  else if effort == "low" || effort == "minimal" then some "low"
  else if effort == "max" || effort == "xhigh" then some "max"
  else some "high"

private def skipWsChars : List Char → List Char
  | ' ' :: cs | '\n' :: cs | '\r' :: cs | '\t' :: cs => skipWsChars cs
  | cs => cs

private def hexDigitVal? (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

private def parseHex4? : List Char → Option (Nat × List Char)
  | c0 :: c1 :: c2 :: c3 :: rest =>
    match hexDigitVal? c0, hexDigitVal? c1, hexDigitVal? c2, hexDigitVal? c3 with
    | some v0, some v1, some v2, some v3 =>
      some ((v0 * 4096) + (v1 * 256) + (v2 * 16) + v3, rest)
    | _, _, _, _ => none
  | _ => none

private def parseJsonStringBodyGo : Nat → List Char → List Char → Option (String × List Char)
  | 0, _, _ => none
  | _ + 1, [], _ => none
  | _ + 1, '\"' :: rest, acc => some (String.ofList acc.reverse, rest)
  | fuel + 1, '\\' :: '\"' :: rest, acc => parseJsonStringBodyGo fuel rest ('\"' :: acc)
  | fuel + 1, '\\' :: '\\' :: rest, acc => parseJsonStringBodyGo fuel rest ('\\' :: acc)
  | fuel + 1, '\\' :: '/' :: rest, acc => parseJsonStringBodyGo fuel rest ('/' :: acc)
  | fuel + 1, '\\' :: 'b' :: rest, acc => parseJsonStringBodyGo fuel rest ('\x08' :: acc)
  | fuel + 1, '\\' :: 'f' :: rest, acc => parseJsonStringBodyGo fuel rest ('\x0c' :: acc)
  | fuel + 1, '\\' :: 'n' :: rest, acc => parseJsonStringBodyGo fuel rest ('\n' :: acc)
  | fuel + 1, '\\' :: 'r' :: rest, acc => parseJsonStringBodyGo fuel rest ('\r' :: acc)
  | fuel + 1, '\\' :: 't' :: rest, acc => parseJsonStringBodyGo fuel rest ('\t' :: acc)
  | fuel + 1, '\\' :: 'u' :: rest, acc =>
    match parseHex4? rest with
    | none => none
    | some (hi, rest1) =>
      if 0xD800 ≤ hi && hi ≤ 0xDBFF then
        match rest1 with
        | '\\' :: 'u' :: rest2 =>
          match parseHex4? rest2 with
          | some (lo, rest3) =>
            if 0xDC00 ≤ lo && lo ≤ 0xDFFF then
              let cp := 0x10000 + ((hi - 0xD800) * 1024) + (lo - 0xDC00)
              parseJsonStringBodyGo fuel rest3 (Char.ofNat cp :: acc)
            else
              parseJsonStringBodyGo fuel rest1 ('\uFFFD' :: acc)
          | none => none
        | _ => parseJsonStringBodyGo fuel rest1 ('\uFFFD' :: acc)
      else if 0xDC00 ≤ hi && hi ≤ 0xDFFF then
        parseJsonStringBodyGo fuel rest1 ('\uFFFD' :: acc)
      else
        parseJsonStringBodyGo fuel rest1 (Char.ofNat hi :: acc)
  | _ + 1, '\\' :: _ :: _, _ => none
  | fuel + 1, c :: rest, acc => parseJsonStringBodyGo fuel rest (c :: acc)

/-- Steps that reading a string takes at most: its characters up to the closing quote, not the whole rest of the input. -/
private def jsonStringSteps : List Char → Nat → Nat
  | [], n | '\"' :: _, n => n + 1
  | '\\' :: _ :: rest, n => jsonStringSteps rest (n + 2)
  | _ :: rest, n => jsonStringSteps rest (n + 1)

private def parseJsonStringBody (cs : List Char) (acc : List Char) : Option (String × List Char) :=
  parseJsonStringBodyGo (jsonStringSteps cs 0) cs acc

/-- Skip one arbitrary JSON value (`string`, `object`, `array`, `number`, `bool`, `null`) respecting quotes & escapes. -/
private def skipJsonValue (input : List Char) : Option (List Char) := Id.run do
  let cs0 := skipWsChars input
  match cs0 with
  | [] => return none
  | '\"' :: strRest =>
    return (parseJsonStringBody strRest []).map (·.2)
  | '{' :: objRest =>
    let mut cs := objRest
    let mut depth : Nat := 1
    let mut inStr := false
    let mut esc := false
    while depth > 0 do
      match cs with
      | [] => return none
      | c :: tail =>
        cs := tail
        if inStr then
          if esc then esc := false
          else if c == '\\' then esc := true
          else if c == '\"' then inStr := false
        else
          if c == '\"' then inStr := true
          else if c == '{' then depth := depth + 1
          else if c == '}' then depth := depth - 1
    return some cs
  | '[' :: arrRest =>
    let mut cs := arrRest
    let mut depth : Nat := 1
    let mut inStr := false
    let mut esc := false
    while depth > 0 do
      match cs with
      | [] => return none
      | c :: tail =>
        cs := tail
        if inStr then
          if esc then esc := false
          else if c == '\\' then esc := true
          else if c == '\"' then inStr := false
        else
          if c == '\"' then inStr := true
          else if c == '[' then depth := depth + 1
          else if c == ']' then depth := depth - 1
    return some cs
  | _ =>
    let mut cs := cs0
    let mut consumed := false
    let mut stop := false
    while !stop do
      match cs with
      | [] => stop := true
      | c :: tail =>
        if c == ',' || c == '}' || c == ']' || c == ' ' || c == '\n' || c == '\r' || c == '\t' then
          stop := true
        else
          consumed := true
          cs := tail
    return if consumed then some cs else none

/-- Capture the exact raw JSON slice of one JSON value (`object`, `array`, `string`, `primitive`). -/
private def takeJsonValueRaw (input : List Char) : Option (String × List Char) := do
  let cs0 := skipWsChars input
  let rest ← skipJsonValue cs0
  let taken := cs0.length - rest.length
  return (String.ofList (cs0.take taken), rest)

/-- Quote a string the way Python's `json.dumps(…, ensure_ascii=False)` does. -/
private def pyJsonQuote (s : String) : String := Id.run do
  let mut out := "\""
  for c in s.toList do
    if c == '\"' then out := out ++ "\\\""
    else if c == '\\' then out := out ++ "\\\\"
    else if c == '\n' then out := out ++ "\\n"
    else if c == '\r' then out := out ++ "\\r"
    else if c == '\t' then out := out ++ "\\t"
    else if c == '\x08' then out := out ++ "\\b"
    else if c == '\x0c' then out := out ++ "\\f"
    else if c.toNat < 32 then
      out := out ++ "\\u00" ++ (if c.toNat < 16 then "0" else "1") ++ String.singleton (Nat.digitChar (c.toNat % 16))
    else out := out.push c
  return out.push '\"'

private def isValidJsonNumber (s : String) : Bool := Id.run do
  let cs0 := s.toList
  let cs1 := match cs0 with | '-' :: r => r | r => r
  if cs1.isEmpty then return false
  let mut cs := cs1
  let mut intDigits := 0
  while !cs.isEmpty && '0' ≤ cs.head! && cs.head! ≤ '9' do
    intDigits := intDigits + 1
    cs := cs.tail!
  if intDigits == 0 then return false
  if intDigits > 1 && cs1.head! == '0' then return false
  if !cs.isEmpty && cs.head! == '.' then
    cs := cs.tail!
    let mut fracDigits := 0
    while !cs.isEmpty && '0' ≤ cs.head! && cs.head! ≤ '9' do
      fracDigits := fracDigits + 1
      cs := cs.tail!
    if fracDigits == 0 then return false
  if !cs.isEmpty && (cs.head! == 'e' || cs.head! == 'E') then
    cs := cs.tail!
    if !cs.isEmpty && (cs.head! == '+' || cs.head! == '-') then
      cs := cs.tail!
    let mut expDigits := 0
    while !cs.isEmpty && '0' ≤ cs.head! && cs.head! ≤ '9' do
      expDigits := expDigits + 1
      cs := cs.tail!
    if expDigits == 0 then return false
  return cs.isEmpty

/-- A number, `true`, `false` or `null` at the start of the text. -/
private def takeJsonWord (cs : List Char) : Option (String × List Char) :=
  let (word, rest) := cs.span fun c => c.isAlphanum || c == '-' || c == '+' || c == '.'
  let w := String.ofList word
  if w == "true" || w == "false" || w == "null" || isValidJsonNumber w then some (w, rest) else none

/-- What may come next while `pyJson?` reads. -/
private inductive JsonNext
  | value | valueOrEnd | key | keyOrEnd | colon | commaOrEnd

/-- Rewrite one JSON value the way Python's `json.dumps(…, ensure_ascii=False)` writes it: `", "` and
    `": "` between parts, no other space outside strings, and characters instead of `\uXXXX`.
    Numbers keep their spelling, repeated keys stay. `none` if the text is not one JSON value. -/
def pyJson? (raw : String) : Option String := Id.run do
  let mut cs := skipWsChars raw.toList
  let mut out := ""
  let mut open_ : List Char := []  -- the closing characters still to come
  let mut next := JsonNext.value
  let mut fuel := raw.length + 1
  while fuel > 0 do
    fuel := fuel - 1
    match cs, next with
    | [], .commaOrEnd => return if open_.isEmpty then some out else none
    | ':' :: rest, .colon => out := out ++ ": "; next := .value; cs := skipWsChars rest
    | ',' :: rest, .commaOrEnd =>
      match open_ with
      | '}' :: _ => next := .key
      | _ :: _ => next := .value
      | [] => return none
      out := out ++ ", "
      cs := skipWsChars rest
    | c :: rest, now =>
      let atValue := now matches .value | .valueOrEnd
      if c == '}' || c == ']' then
        if !(now matches .commaOrEnd | .valueOrEnd | .keyOrEnd) || open_.head? != some c then return none
        out := out.push c
        open_ := open_.tail
        next := .commaOrEnd
        cs := skipWsChars rest
      else if c == '\"' then
        if !(atValue || now matches .key | .keyOrEnd) then return none
        if (rest.take (jsonStringSteps rest 0)).any (·.toNat < 32) then return none
        let some (str, afterStr) := parseJsonStringBody rest [] | return none
        out := out ++ pyJsonQuote str
        next := if atValue then .commaOrEnd else .colon
        cs := skipWsChars afterStr
      else if !atValue then return none
      else if c == '{' || c == '[' then
        out := out.push c
        open_ := (if c == '{' then '}' else ']') :: open_
        next := if c == '{' then .keyOrEnd else .valueOrEnd
        cs := skipWsChars rest
      else
        let some (word, afterWord) := takeJsonWord cs | return none
        out := out ++ word
        next := .commaOrEnd
        cs := skipWsChars afterWord
    | _, _ => return none
  return none

/-- Fields of one JSON object with their raw values, last one first. -/
private def jsonFields (raw : String) : Option (List (String × String)) := Id.run do
  let '{' :: rest := skipWsChars raw.toList | return none
  let mut cs := skipWsChars rest
  if let '}' :: _ := cs then return some []
  let mut out : List (String × String) := []
  let mut fuel := cs.length + 1
  while fuel > 0 do
    fuel := fuel - 1
    let '\"' :: keyBody := skipWsChars cs | return none
    let some (key, afterKey) := parseJsonStringBody keyBody [] | return none
    let ':' :: valStart := skipWsChars afterKey | return none
    let some (val, afterVal) := takeJsonValueRaw valStart | return none
    out := (key, val) :: out
    match skipWsChars afterVal with
    | ',' :: more => cs := more
    | '}' :: _ => return some out
    | _ => return none
  return none

/-- One tool as Mistral's `InstructTokenizerV15` writes it: type, name, description and parameters, in
    this order and nothing else. A tool of another shape keeps its fields. -/
def mistralToolJson (raw : String) : String := Id.run do
  let asIs := (pyJson? raw).getD raw
  let some f := (jsonFields raw).bind (·.lookup "function") | return asIs
  let some fields := jsonFields f | return asIs
  let some name := fields.lookup "name" | return asIs
  let get (key dflt : String) : String :=
    match fields.lookup key with
    | some v => if v == "null" then dflt else (pyJson? v).getD v
    | none => dflt
  return "{\"type\": \"function\", \"function\": {\"name\": " ++ (pyJson? name).getD name ++ ", \"description\": " ++
    get "description" "\"\"" ++ ", \"parameters\": " ++ get "parameters" "{}" ++ "}}"

/-- Arguments of an earlier tool call as `InstructTokenizerV15` writes them. Broken JSON becomes a JSON string. -/
def mistralArgsJson (raw : String) : String :=
  if raw.isEmpty then "{}" else (pyJson? raw).getD (pyJsonQuote raw)

/-- Mistral Tekken `v15` `InstructTokenizerV15` chat encoder (`<s>`, `[SYSTEM_PROMPT]`, first-user
    `[AVAILABLE_TOOLS]` + `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]` + `[INST]`,
    assistant `[THINK]...[/THINK]` + `[TOOL_CALLS]name[ARGS]{...}` + `</s>`, tool `[TOOL_RESULTS]...[/TOOL_RESULTS]`). -/
def encodeTekkenChatMessagesFull (tok : Qwen4Tokenizer) (messages : List ChatMessage)
    (addGenerationPrompt : Bool := true) (reasoningEffort : String := "high")
    (toolsJson : List String := []) : Array UInt32 := Id.run do
  let _ := addGenerationPrompt
  let normRole (r : String) : String := if r == "developer" then "system" else r
  let msgs := messages.map fun m => { m with role := normRole m.role }
  let mut out : Array UInt32 := #[tekkenBosId]
  let mut seenFirstUser := false
  for m in msgs do
    if m.role == "system" then
      out := out.push tekkenSysOId
      out := out ++ encodeMessageBody tok m false
      out := out.push tekkenSysCId
    else if m.role == "user" then
      if !seenFirstUser then
        seenFirstUser := true
        if !toolsJson.isEmpty then
          out := out.push tekkenAvailToolsOId
          let toolsArrJson := "[" ++ String.intercalate ", " (toolsJson.map mistralToolJson) ++ "]"
          out := out ++ encodeSegment tok toolsArrJson false
          out := out.push tekkenAvailToolsCId
        if let some eff := normalizeTekkenEffort? reasoningEffort then
          out := out.push tekkenSettingsOId
          let settingsJson := "{\"reasoning_effort\": \"" ++ eff ++ "\"}"
          out := out ++ encodeSegment tok settingsJson false
          out := out.push tekkenSettingsCId
      out := out.push tekkenInstOId
      out := out ++ encodeTekkenUserBody tok m
      out := out.push tekkenInstCId
    else if m.role == "tool" || m.role == "tool_results" then
      out := out.push tekkenToolResOId
      out := out ++ encodeMessageBody tok m false
      out := out.push tekkenToolResCId
    else if m.role == "assistant" then
      if !m.reasoningContent.isEmpty then
        out := out.push tekkenThinkOId
        out := out ++ encodeSegment tok m.reasoningContent false
        out := out.push tekkenThinkCId
      let bodyIds := encodeMessageBody tok m false
      out := out ++ bodyIds
      for (fnName, argsJson) in m.toolCallsRaw do
        if !fnName.isEmpty then
          out := out.push tekkenToolCallsId
          out := out ++ encodeSegment tok fnName false
          out := out.push tekkenArgsId
          out := out ++ encodeSegment tok (mistralArgsJson argsJson) false
      out := out.push tekkenEosId
  return out

private def renderToolsSystemSegments (tok : Qwen4Tokenizer) (toolsJson : List String) : Array UInt32 := Id.run do
  if toolsJson.isEmpty then return #[]
  let mut out : Array UInt32 := #[]
  out := out ++ encodeSegment tok
    ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" ++
     "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n") true
  for t in toolsJson do
    out := out ++ encodeSegment tok t false
    out := out ++ encodeSegment tok "\n" true
  out := out ++ encodeSegment tok "</tools>\n\nIf you choose to call a function, use exactly this format:\n" true
  out := out ++ encodeSegment tok "<tool_call>\n" true
  out := out ++ encodeSegment tok
    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n" false
  out := out ++ encodeSegment tok "</tool_call>" true
  return out

/-- Qwen4 (`encoding_qwen4.py`) or Mistral Tekken `v15` (`InstructTokenizerV15`) segment-isolated chat protocol encoder. -/
def encodeChatMessagesFull (tok : Qwen4Tokenizer) (messages : List ChatMessage)
    (addGenerationPrompt : Bool := true) (reasoningEffort : String := "high")
    (toolsJson : List String := []) : Array UInt32 := Id.run do
  if tok.isTekken then
    return encodeTekkenChatMessagesFull tok messages addGenerationPrompt reasoningEffort toolsJson
  let normRole (r : String) : String := if r == "developer" then "system" else r
  let mut msgs := messages.map fun m => { m with role := normRole m.role }
  if reasoningEffort == "xhigh" || reasoningEffort == "high" ||
     reasoningEffort == "low" || reasoningEffort == "off" then
    msgs := { role := "system", content := s!"Reasoning effort is set to {reasoningEffort}." } :: msgs
  else if !toolsJson.isEmpty then
    match msgs with
    | m0 :: _ =>
      if m0.role != "system" then
        msgs := { role := "system", content := "" } :: msgs
    | [] =>
      msgs := [{ role := "system", content := "" }]
  let mut out : Array UInt32 := #[]
  let mut injectedTools := toolsJson.isEmpty
  for m in msgs do
    if m.role == "system" then
      out := out ++ encodeSegment tok "<|im_start|>system\n" true
      let bodyIds := encodeMessageBody tok m false
      out := out ++ bodyIds
      if !injectedTools then
        if !bodyIds.isEmpty then
          out := out ++ encodeSegment tok "\n\n" true
        out := out ++ renderToolsSystemSegments tok toolsJson
        injectedTools := true
      out := out ++ encodeSegment tok "<|im_end|>\n" true
    else if m.role == "user" then
      out := out ++ encodeSegment tok "<|im_start|>user\n" true
      out := out ++ encodeMessageBody tok m false
      out := out ++ encodeSegment tok "<|im_end|>\n" true
    else if m.role == "tool" then
      out := out ++ encodeSegment tok "<|im_start|>tool\n" true
      out := out ++ encodeMessageBody tok m false
      out := out ++ encodeSegment tok "\n<|im_end|>\n" true
    else if m.role == "assistant" then
      out := out ++ encodeSegment tok "<|im_start|>assistant\n" true
      out := out ++ encodeSegment tok "<think>" true
      let rTrim := m.reasoningContent.trimAscii.toString
      if !rTrim.isEmpty then
        out := out ++ encodeSegment tok rTrim false
      out := out ++ encodeSegment tok "</think>" true
      out := out ++ encodeMessageBody tok m true
      for tcBody in m.toolCallsXml do
        out := out ++ encodeSegment tok "<tool_call>\n" true
        out := out ++ encodeSegment tok tcBody false
        out := out ++ encodeSegment tok "</tool_call>" true
      out := out ++ encodeSegment tok "<|im_end|>\n" true
  if addGenerationPrompt then
    out := out ++ encodeSegment tok "<|im_start|>assistant\n<think>" true
    if reasoningEffort == "off" then
      out := out ++ encodeSegment tok "</think>" true
  return out

/-- Qwen4 segment-isolated chat protocol encoder (`encoding_qwen4.py`). -/
def encodeChatMessages (tok : Qwen4Tokenizer) (messages : List ChatMessage)
    (addGenerationPrompt : Bool := true) (reasoningEffort : String := "high") : Array UInt32 :=
  encodeChatMessagesFull tok messages addGenerationPrompt reasoningEffort []

/-- Truncate a generated token list at the first Qwen4 stop token (`<|im_end|>` or `<|endoftext|>`). -/
def truncateAtStopToken (tok : Qwen4Tokenizer) (ids : List Nat) : List Nat :=
  match ids with
  | [] => []
  | t :: rest =>
    if isQwen4StopToken tok t.toUInt32 then []
    else t :: truncateAtStopToken tok rest

/-- Decode token IDs back to UTF-8 text (`skipSpecial = true` omits control/special IDs and stops at stop token). -/
def decodeIds (tok : Qwen4Tokenizer) (ids : Array UInt32) (skipSpecial : Bool := false) : String := Id.run do
  let mut raw := ByteArray.empty
  let mut stopped := false
  for id in ids do
    if !stopped then
      if skipSpecial && isQwen4StopToken tok id then
        stopped := true
      else if !(skipSpecial && isSpecialTokenId tok id) then
        if h : id.toNat < tok.idToBytes.size then
          raw := raw ++ tok.idToBytes[id.toNat]
  return String.fromUTF8Lossy raw

/-- Split `buf` into `(completeUtf8Prefix, incompleteTrailingBytes)` so SSE token streaming
    never corrupts multi-byte UTF-8 sequences split across adjacent BPE tokens. -/
def splitCompleteUtf8Prefix (buf : ByteArray) : ByteArray × ByteArray := Id.run do
  let n := buf.size
  if n == 0 then return (ByteArray.empty, ByteArray.empty)
  -- Inspect up to the last 3 bytes for an unfinished UTF-8 multi-byte starter
  let mut checkIdx := n
  let minIdx := if n > 3 then n - 3 else 0
  let mut i := n
  while i > minIdx do
    i := i - 1
    let b := buf.get! i
    if (b &&& 0xC0) != 0x80 then
      -- Found leading byte at index `i`
      let needed : Nat :=
        if (b &&& 0x80) == 0 then 1
        else if (b &&& 0xE0) == 0xC0 then 2
        else if (b &&& 0xF0) == 0xE0 then 3
        else if (b &&& 0xF8) == 0xF0 then 4
        else 1
      if i + needed > n then
        checkIdx := i
      i := minIdx
  if checkIdx == n then
    return (buf, ByteArray.empty)
  else
    return (buf.extract 0 checkIdx, buf.extract checkIdx n)

private def parseImageUrlSubObj (input : List Char) : Option (String × List Char) := Id.run do
  match skipWsChars input with
  | '\"' :: sBody =>
    return parseJsonStringBody sBody []
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut urlStr : String := ""
    match cs with
    | '}' :: afterEmpty => return some ("", afterEmpty)
    | _ => pure ()
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      let '\"' :: keyBody := cs | return none
      let some (key, afterKey) := parseJsonStringBody keyBody [] | return none
      let ':' :: afterColon := skipWsChars afterKey | return none
      let valStart := skipWsChars afterColon
      if key == "url" || key == "image" || key == "base64" || key == "path" then
        match valStart with
        | '\"' :: uBody =>
          let some (uStr, afterVal) := parseJsonStringBody uBody [] | return none
          if urlStr.isEmpty then urlStr := uStr
          cs := afterVal
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else
        let some afterVal := skipJsonValue valStart | return none
        cs := afterVal
      match skipWsChars cs with
      | ',' :: nextField => cs := nextField
      | '}' :: afterObj => return some (urlStr, afterObj)
      | _ => return none
    return none
  | _ => return none

private def parseOneContentPartObj (input : List Char) : Option ((Bool × String) × Option String × List Char) := Id.run do
  match skipWsChars input with
  | '\"' :: sBody =>
    let some (txt, afterS) := parseJsonStringBody sBody [] | return none
    return some ((false, txt), none, afterS)
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut ptype : String := ""
    let mut txt : String := ""
    let mut imgUrl : String := ""
    match cs with
    | '}' :: afterEmpty => return some ((false, ""), none, afterEmpty)
    | _ => pure ()
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      let '\"' :: keyBody := cs | return none
      let some (key, afterKey) := parseJsonStringBody keyBody [] | return none
      let ':' :: afterColon := skipWsChars afterKey | return none
      let valStart := skipWsChars afterColon
      if key == "type" then
        match valStart with
        | '\"' :: tBody =>
          let some (tStr, afterVal) := parseJsonStringBody tBody [] | return none
          ptype := tStr
          cs := afterVal
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "text" then
        match valStart with
        | '\"' :: txBody =>
          let some (txStr, afterVal) := parseJsonStringBody txBody [] | return none
          txt := txStr
          cs := afterVal
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "image_url" || key == "image" || key == "url" || key == "base64" then
        match parseImageUrlSubObj valStart with
        | some (uStr, afterVal) =>
          if imgUrl.isEmpty && !uStr.isEmpty then imgUrl := uStr
          cs := afterVal
        | none =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else
        let some afterVal := skipJsonValue valStart | return none
        cs := afterVal
      match skipWsChars cs with
      | ',' :: nextField => cs := nextField
      | '}' :: afterObj =>
        if ptype == "image_url" || ptype == "image" || ptype == "input_image" then
          return some ((true, "<|vision_start|><|image_pad|><|vision_end|>"),
                       if imgUrl.isEmpty then none else some imgUrl, afterObj)
        else
          return some ((false, txt), none, afterObj)
      | _ => return none
    return none
  | _ => return none

private def parseContentPartsArray (arrStart : List Char) : Option (List (Bool × String) × List String × List Char) := Id.run do
  let mut cs := skipWsChars arrStart
  match cs with
  | ']' :: afterEmpty => return some ([], [], afterEmpty)
  | _ => pure ()
  let mut segs : Array (Bool × String) := #[]
  let mut imgs : Array String := #[]
  let mut fuel := cs.length + 1
  while fuel > 0 do
    fuel := fuel - 1
    match parseOneContentPartObj cs with
    | some (seg, img?, afterElem) =>
      segs := segs.push seg
      if let some u := img? then imgs := imgs.push u
      match skipWsChars afterElem with
      | ',' :: nextElem => cs := nextElem
      | ']' :: afterArr => return some (segs.toList, imgs.toList, afterArr)
      | _ => return none
    | none =>
      let some afterElem := skipJsonValue cs | return none
      match skipWsChars afterElem with
      | ',' :: nextElem => cs := nextElem
      | ']' :: afterArr => return some (segs.toList, imgs.toList, afterArr)
      | _ => return none
  return none

private def jsonArgsObjToXmlParams (argsJson : String) : String := Id.run do
  match skipWsChars argsJson.toList with
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    match cs with
    | '}' :: _ => return ""
    | _ => pure ()
    let mut out := ""
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      let '\"' :: keyBody := cs | return out
      let some (k, afterKey) := parseJsonStringBody keyBody [] | return out
      let ':' :: afterColon := skipWsChars afterKey | return out
      let valStart := skipWsChars afterColon
      let mut valText := ""
      let mut nextCs : List Char := []
      match valStart with
      | '\"' :: sBody =>
        let some (vStr, afterVal) := parseJsonStringBody sBody [] | return out
        valText := vStr
        nextCs := afterVal
      | _ =>
        let some (rawVal, afterVal) := takeJsonValueRaw valStart | return out
        valText := rawVal
        nextCs := afterVal
      out := out ++ "<parameter=" ++ k ++ ">\n" ++ valText ++ "\n</parameter>\n"
      match skipWsChars nextCs with
      | ',' :: more => cs := more
      | '}' :: _ => return out
      | _ => return out
    return out
  | _ => ""

private def parseOneToolCallHistory (input : List Char) : Option (String × (String × String) × List Char) := Id.run do
  match skipWsChars input with
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut fnName : String := ""
    let mut fnArgs : String := ""
    match cs with
    | '}' :: afterEmpty => return some ("", ("", ""), afterEmpty)
    | _ => pure ()
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      let '\"' :: keyBody := cs | return none
      let some (key, afterKey) := parseJsonStringBody keyBody [] | return none
      let ':' :: afterColon := skipWsChars afterKey | return none
      let valStart := skipWsChars afterColon
      if key == "function" then
        match valStart with
        | '{' :: fRest =>
          let mut fcs := skipWsChars fRest
          let mut fFuel := fcs.length + 1
          let mut closedFn : Option (List Char) := none
          match fcs with
          | '}' :: afterFn => closedFn := some afterFn; fFuel := 0
          | _ => pure ()
          while fFuel > 0 do
            fFuel := fFuel - 1
            fcs := skipWsChars fcs
            let '\"' :: fkBody := fcs | return none
            let some (fkey, afterFKey) := parseJsonStringBody fkBody [] | return none
            let ':' :: afterFColon := skipWsChars afterFKey | return none
            let fVal := skipWsChars afterFColon
            if fkey == "name" then
              let '\"' :: nBody := fVal | return none
              let some (nStr, afterN) := parseJsonStringBody nBody [] | return none
              fnName := nStr
              fcs := afterN
            else if fkey == "arguments" then
              match fVal with
              | '\"' :: aBody =>
                let some (aStr, afterA) := parseJsonStringBody aBody [] | return none
                fnArgs := aStr
                fcs := afterA
              | _ =>
                let some (rawA, afterA) := takeJsonValueRaw fVal | return none
                fnArgs := if rawA == "null" then "" else rawA
                fcs := afterA
            else
              let some afterOther := skipJsonValue fVal | return none
              fcs := afterOther
            match skipWsChars fcs with
            | ',' :: nextF => fcs := nextF
            | '}' :: afterFn => closedFn := some afterFn; fFuel := 0
            | _ => return none
          let some afterFnObj := closedFn | return none
          cs := afterFnObj
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "name" && fnName.isEmpty then
        match valStart with
        | '\"' :: nBody =>
          let some (nStr, afterN) := parseJsonStringBody nBody [] | return none
          fnName := nStr
          cs := afterN
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "arguments" && fnArgs.isEmpty then
        match valStart with
        | '\"' :: aBody =>
          let some (aStr, afterA) := parseJsonStringBody aBody [] | return none
          fnArgs := aStr
          cs := afterA
        | _ =>
          let some (rawA, afterA) := takeJsonValueRaw valStart | return none
          fnArgs := if rawA == "null" then "" else rawA
          cs := afterA
      else
        let some afterVal := skipJsonValue valStart | return none
        cs := afterVal
      match skipWsChars cs with
      | ',' :: nextField => cs := nextField
      | '}' :: afterObj =>
        let xml :=
          if fnName.isEmpty then ""
          else "<function=" ++ fnName ++ ">\n" ++ jsonArgsObjToXmlParams fnArgs ++ "</function>\n"
        return some (xml, (fnName, fnArgs), afterObj)
      | _ => return none
    return none
  | _ => return none

private def parseToolCallsHistoryArray (arrStart : List Char) :
    Option (List String × List (String × String) × List Char) := Id.run do
  let mut cs := skipWsChars arrStart
  match cs with
  | ']' :: afterEmpty => return some ([], [], afterEmpty)
  | _ => pure ()
  let mut outXml : Array String := #[]
  let mut outRaw : Array (String × String) := #[]
  let mut fuel := cs.length + 1
  while fuel > 0 do
    fuel := fuel - 1
    match parseOneToolCallHistory cs with
    | some (xml, rawPair, afterElem) =>
      if !xml.isEmpty then outXml := outXml.push xml
      if !rawPair.1.isEmpty then outRaw := outRaw.push rawPair
      match skipWsChars afterElem with
      | ',' :: nextElem => cs := nextElem
      | ']' :: afterArr => return some (outXml.toList, outRaw.toList, afterArr)
      | _ => return none
    | none =>
      let some afterElem := skipJsonValue cs | return none
      match skipWsChars afterElem with
      | ',' :: nextElem => cs := nextElem
      | ']' :: afterArr => return some (outXml.toList, outRaw.toList, afterArr)
      | _ => return none
  return none

/-- Parse one JSON `{ "role": "...", "content": "..." | [...], "reasoning_content": "...", "tool_calls": [...] }` message object. -/
private def parseOneChatMessageObj (input : List Char) : Option (ChatMessage × List String × List Char) := Id.run do
  match skipWsChars input with
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut role? : Option String := none
    let mut content : String := ""
    let mut reasoning : String := ""
    let mut segs : List (Bool × String) := []
    let mut imgs : List String := []
    let mut tcXml : List String := []
    let mut tcRaw : List (String × String) := []
    match cs with
    | '}' :: _ => return none
    | _ => pure ()
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      let '\"' :: keyBody := cs | return none
      let some (key, afterKey) := parseJsonStringBody keyBody [] | return none
      let ':' :: afterColon := skipWsChars afterKey | return none
      let valStart := skipWsChars afterColon
      if key == "role" then
        let '\"' :: rBody := valStart | return none
        let some (rStr, afterVal) := parseJsonStringBody rBody [] | return none
        role? := some rStr
        cs := afterVal
      else if key == "content" then
        match valStart with
        | '\"' :: cBody =>
          let some (cStr, afterVal) := parseJsonStringBody cBody [] | return none
          content := cStr
          segs := []
          cs := afterVal
        | '[' :: arrStart =>
          let some (parsedSegs, parsedImgs, afterArr) := parseContentPartsArray arrStart | return none
          segs := parsedSegs
          imgs := parsedImgs
          content := String.intercalate "" (parsedSegs.filterMap fun (sp, t) => if sp then none else some t)
          cs := afterArr
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "reasoning_content" || key == "reasoning" then
        match valStart with
        | '\"' :: rcBody =>
          let some (rcStr, afterVal) := parseJsonStringBody rcBody [] | return none
          if reasoning.isEmpty then reasoning := rcStr
          cs := afterVal
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else if key == "tool_calls" then
        match valStart with
        | '[' :: tcStart =>
          let some (xmls, raws, afterTc) := parseToolCallsHistoryArray tcStart | return none
          tcXml := xmls
          tcRaw := raws
          cs := afterTc
        | _ =>
          let some afterVal := skipJsonValue valStart | return none
          cs := afterVal
      else
        let some afterVal := skipJsonValue valStart | return none
        cs := afterVal
      match skipWsChars cs with
      | ',' :: nextField => cs := nextField
      | '}' :: afterObj =>
        return role?.map fun r =>
          ({ role := r, content := content, reasoningContent := reasoning, segments := segs,
             toolCallsXml := tcXml, toolCallsRaw := tcRaw },
           imgs, afterObj)
      | _ => return none
    return none
  | _ => return none

private def parseRawJsonArrayItems (arrStart : List Char) : Option (List String × List Char) := Id.run do
  let mut cs := skipWsChars arrStart
  match cs with
  | ']' :: afterEmpty => return some ([], afterEmpty)
  | _ => pure ()
  let mut items : Array String := #[]
  let mut fuel := cs.length + 1
  while fuel > 0 do
    fuel := fuel - 1
    let some (rawItem, afterElem) := takeJsonValueRaw cs | return none
    items := items.push rawItem
    match skipWsChars afterElem with
    | ',' :: nextElem => cs := nextElem
    | ']' :: afterArr => return some (items.toList, afterArr)
    | _ => return none
  return none

/-- Extract `(messages, imageUrlsInOrder, rawToolSchemas)` from an OpenAI chat request JSON body. -/
def parseChatRequestFullJson (body : String) : List ChatMessage × List String × List String := Id.run do
  let mut msgs : Array ChatMessage := #[]
  let mut imgs : Array String := #[]
  let mut tools : List String := []
  match skipWsChars body.toList with
  | '{' :: rest0 =>
    let mut cs := skipWsChars rest0
    let mut fuel := cs.length + 1
    while fuel > 0 do
      fuel := fuel - 1
      cs := skipWsChars cs
      match cs with
      | '}' :: _ => return (msgs.toList, imgs.toList, tools)
      | '\"' :: keyBody =>
        let some (key, afterKey) := parseJsonStringBody keyBody [] | return (msgs.toList, imgs.toList, tools)
        let ':' :: afterColon := skipWsChars afterKey | return (msgs.toList, imgs.toList, tools)
        let valStart := skipWsChars afterColon
        if key == "messages" then
          let '[' :: arrStart := valStart | return (msgs.toList, imgs.toList, tools)
          let mut arrCs := skipWsChars arrStart
          let mut arrDone := false
          match arrCs with
          | ']' :: afterEmpty =>
            cs := afterEmpty
            arrDone := true
          | _ => pure ()
          let mut arrFuel := arrCs.length + 1
          while !arrDone && arrFuel > 0 do
            arrFuel := arrFuel - 1
            match parseOneChatMessageObj arrCs with
            | some (m, mImgs, afterMsg) =>
              msgs := msgs.push m
              for u in mImgs do imgs := imgs.push u
              match skipWsChars afterMsg with
              | ',' :: nextElem => arrCs := nextElem
              | ']' :: afterArr => cs := afterArr; arrDone := true
              | _ => return (msgs.toList, imgs.toList, tools)
            | none =>
              let some afterElem := skipJsonValue arrCs | return (msgs.toList, imgs.toList, tools)
              match skipWsChars afterElem with
              | ',' :: nextElem => arrCs := nextElem
              | ']' :: afterArr => cs := afterArr; arrDone := true
              | _ => return (msgs.toList, imgs.toList, tools)
        else if key == "tools" then
          match valStart with
          | '[' :: tStart =>
            let some (tItems, afterTools) := parseRawJsonArrayItems tStart | return (msgs.toList, imgs.toList, tools)
            tools := tItems
            cs := afterTools
          | _ =>
            let some afterVal := skipJsonValue valStart | return (msgs.toList, imgs.toList, tools)
            cs := afterVal
        else
          let some afterVal := skipJsonValue valStart | return (msgs.toList, imgs.toList, tools)
          cs := afterVal
        match skipWsChars cs with
        | ',' :: nextKey => cs := nextKey
        | '}' :: _ => return (msgs.toList, imgs.toList, tools)
        | _ => return (msgs.toList, imgs.toList, tools)
      | _ => return (msgs.toList, imgs.toList, tools)
    return (msgs.toList, imgs.toList, tools)
  | _ => return ([], [], [])

/-- Extract `[{"role":"...","content":"..."}]` from an OpenAI chat request JSON body,
    scanning top-level object keys with full quote/escape/nesting awareness. -/
def parseChatMessagesJson (body : String) : List ChatMessage :=
  (parseChatRequestFullJson body).1

/-- Structured assistant output decoded from Qwen4 `<think>...</think>` and `<tool_call>...</tool_call>` control IDs. -/
structure ParsedAssistantResponse where
  reasoning? : Option String := none
  content    : String := ""
  /-- `(functionName, argumentsJsonObjectString)` pairs. -/
  toolCalls  : List (String × String) := []
  deriving Repr, Inhabited

private def isValidJsonLiteral (s : String) : Bool :=
  let t := s.trimAscii.toString
  if t.isEmpty then false
  else if t == "true" || t == "false" || t == "null" then true
  else if t.startsWith "{" || t.startsWith "[" || t.startsWith "\"" then
    match skipJsonValue t.toList with
    | some rest => (skipWsChars rest).isEmpty
    | none => false
  else isValidJsonNumber t

private def jsonText? (raw : String) : Option String :=
  match skipWsChars raw.toList with
  | '\"' :: body => (parseJsonStringBody body []).map (·.1)
  | _ => none

private def jsonItems (raw : String) : List String :=
  match skipWsChars raw.toList with
  | '[' :: rest => ((parseRawJsonArrayItems rest).map (·.1)).getD []
  | _ => []

/-- The part of a JSON Schema that `#/$defs/Name` or a similar reference names. -/
private def schemaRef? (root ref : String) : Option String := do
  let "#" :: path := ref.splitOn "/" | none
  path.foldlM (fun at_ key => (jsonFields at_).bind (·.lookup key)) root

/-- The types that a JSON Schema allows: `type`, the kinds of `enum` and `const`, those of `anyOf`, `oneOf` and `allOf`, and of what a
    `$ref` names inside `root`. A part that says nothing about the type gives "any". -/
private def schemaTypes (root : String) : Nat → String → List String
  | 0, _ => ["any"]
  | depth + 1, raw =>
    let fields := (jsonFields raw).getD []
    let named := match fields.lookup "type" with
      | some t => match jsonText? t with
        | some name => [name]
        | none => (jsonItems t).filterMap jsonText?
      | none => (if (fields.lookup "properties").isSome then ["object"] else []) ++ (if (fields.lookup "items").isSome then ["array"] else [])
    let values := (jsonItems ((fields.lookup "enum").getD "") ++ (fields.lookup "const").toList).map fun v =>
      if v.startsWith "\"" then "string" else if v == "true" || v == "false" then "boolean" else if v == "null" then "null"
      else if v.startsWith "[" then "array" else if v.startsWith "{" then "object"
      else if v.all fun c => c.isDigit || c == '-' then "integer" else "number"
    let parts (key : String) := (jsonItems ((fields.lookup key).getD "")).flatMap (schemaTypes root depth)
    let ref := match (fields.lookup "$ref").bind jsonText? with
      | some r => schemaTypes root depth ((schemaRef? root r).getD "{}")
      | none => []
    match named ++ values ++ ref ++ parts "anyOf" ++ parts "oneOf" ++ (parts "allOf").filter (· != "any") with
    | [] => ["any"]
    | types => types

/-- The JSON Schema of the arguments of a function among the offered tools. -/
private def describedArguments (tools : List String) (fnName : String) : String :=
  (tools.findSome? fun tool => do
    let fields ← jsonFields tool
    let fn ← jsonFields ((fields.lookup "function").getD tool)
    guard ((fn.lookup "name").bind jsonText? == some fnName)
    fn.lookup "parameters").getD "{}"

/-- The JSON value for the text of one argument. Qwen writes all of them as bare text, so `False`, `5` and `94016` mean what the tool's
    description says: the first of null, number, boolean, object and array that is allowed and fits, else a string if that is allowed.
    If nothing allowed fits, or the type is not known, the text itself decides. -/
private def argumentJson (types : List String) (text : String) : String :=
  let t := text.trimAscii.toString
  let low := if t.length ≤ 5 then t.toLower else ""
  let has (names : List String) := types.any names.contains
  let asString := has ["string"] && !has ["any"]
  if has ["null"] && low == "null" then "null"
  else if isValidJsonNumber t && (has ["number"] || has ["integer"] && (!has ["string"] || t.all fun c => c.isDigit || c == '-')) then t
  else if has ["boolean"] && (low == "true" || low == "1") then "true"
  else if has ["boolean"] && (low == "false" || low == "0") then "false"
  else if asString && !(has ["object"] && t.startsWith "{" || has ["array"] && t.startsWith "[") then pyJsonQuote text
  else if isValidJsonLiteral text then (pyJson? t).getD (pyJsonQuote text)
  else pyJsonQuote text

/-- Parse Qwen4 `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>` inner markup
    into `(NAME, "{\"KEY\":...}")`. `tools`: the raw JSON of the offered tools, which say the type of each value. -/
def parseQwen4ToolXmlBlock (raw : String) (tools : List String := []) : Option (String × String) := Id.run do
  let parts := raw.splitOn "<function="
  let _ :: afterFn :: _ := parts | return none
  let fnSplit := afterFn.splitOn ">"
  let fnNameRaw :: bodyRest := fnSplit | return none
  let fnName := fnNameRaw.trimAscii.toString
  if fnName.isEmpty then return none
  let body := (String.intercalate ">" bodyRest).splitOn "</function>" |>.headD ""
  let paramChunks := body.splitOn "<parameter="
  let described := describedArguments tools fnName
  let properties := ((jsonFields described).bind (·.lookup "properties")).bind jsonFields |>.getD []
  let mut kvPairs : Array String := #[]
  for chunk in paramChunks.drop 1 do
    let kSplit := chunk.splitOn ">"
    match kSplit with
    | kRaw :: vRest =>
      let k := kRaw.trimAscii.toString
      let vFull := (String.intercalate ">" vRest).splitOn "</parameter>" |>.headD ""
      let mut v := vFull
      if v.startsWith "\r\n" then v := (v.drop 2).toString
      else if v.startsWith "\n" then v := (v.drop 1).toString
      if v.endsWith "\r\n" then v := (v.dropEnd 2).toString
      else if v.endsWith "\n" then v := (v.dropEnd 1).toString
      let types := ((properties.lookup k).map (schemaTypes described 8)).getD ["any"]
      kvPairs := kvPairs.push (pyJsonQuote k ++ ":" ++ argumentJson types v)
    | [] => pure ()
  return some (fnName, "{" ++ String.intercalate "," kvPairs.toList ++ "}")

/-- Parse one Mistral `v11..v15` `[TOOL_CALLS]` token slice (`name [CALL_ID id] [ARGS] {...}`
    or legacy JSON array `[{"name": "...", "arguments": {...}}]`) into `(fnName, argsJson)` pairs. -/
def parseMistralToolCallTokens (tok : Qwen4Tokenizer) (slice : Array UInt32) : List (String × String) := Id.run do
  if slice.isEmpty then return []
  let mut argsPos? : Option Nat := none
  let mut callIdPos? : Option Nat := none
  for i in [:slice.size] do
    if callIdPos?.isNone && slice[i]! == tekkenCallId then
      callIdPos? := some i
    if argsPos?.isNone && slice[i]! == tekkenArgsId then
      argsPos? := some i
  match argsPos? with
  | some aIdx =>
    let nameEnd := match callIdPos? with
      | some cIdx => min cIdx aIdx
      | none => aIdx
    let fnName := (decodeIds tok (slice.extract 0 nameEnd) true).trimAscii.toString
    if fnName.isEmpty then return []
    let rawArgs := (decodeIds tok (slice.extract (aIdx + 1) slice.size) true).trimAscii.toString
    let cleanArgs :=
      match takeJsonValueRaw rawArgs.toList with
      | some (jsonVal, _) => jsonVal
      | none => if rawArgs.isEmpty then "{}" else rawArgs
    return [(fnName, cleanArgs)]
  | none =>
    -- Fallback: `[TOOL_CALLS][{"name": "...", "arguments": {...}}]` or `name[ARGS]{...}` in literal text
    let txt := (decodeIds tok slice true).trimAscii.toString
    if txt.startsWith "[" then
      match parseToolCallsHistoryArray (txt.drop 1).toString.toList with
      | some (_, raws, _) => return raws.map fun (nm, ar) => (nm, if ar.trimAscii.toString.isEmpty then "{}" else ar)
      | none => return []
    else
      let parts := txt.splitOn "[ARGS]"
      match parts with
      | nmRaw :: argRest :: tail =>
        let nm := (nmRaw.splitOn "[CALL_ID]" |>.headD nmRaw).trimAscii.toString
        let ar := (String.intercalate "[ARGS]" (argRest :: tail)).trimAscii.toString
        if nm.isEmpty then return []
        else return [(nm, if ar.isEmpty then "{}" else ar)]
      | _ => return []

/-- Split generated assistant tokens (`thinkPrefilled = true` when prompt ended with `<think>`)
    into `reasoning_content`, visible `content`, and structured `tool_calls`
    (supporting both Qwen4 `<think>/<tool_call>` and Mistral Tekken `v15` `[THINK]/[TOOL_CALLS]...[ARGS]`). -/
def parseAssistantResponseTokens (tok : Qwen4Tokenizer) (tokens : List Nat)
    (thinkPrefilled : Bool := false) (tools : List String := []) : ParsedAssistantResponse := Id.run do
  let valid := (truncateAtStopToken tok tokens).toArray.map (·.toUInt32)
  let n := valid.size
  if tok.isTekken then
    let mut idx := 0
    let mut reasoning? : Option String := none
    -- Skip leading whitespace-only tokens before `[THINK]` if any
    let mut leadThink? : Option Nat := none
    for i in [:min n 4] do
      if leadThink?.isNone then
        if valid[i]! == tekkenThinkOId then
          leadThink? := some i
        else if !(decodeIds tok #[valid[i]!] true).trimAscii.isEmpty then
          break
    if thinkPrefilled || leadThink?.isSome then
      let startR := match leadThink? with | some ti => ti + 1 | none => 0
      let mut closeIdx? : Option Nat := none
      for i in [startR:n] do
        if closeIdx?.isNone && valid[i]! == tekkenThinkCId then
          closeIdx? := some i
      match closeIdx? with
      | some ci =>
        reasoning? := some (decodeIds tok (valid.extract startR ci) true)
        idx := ci + 1
      | none =>
        reasoning? := some (decodeIds tok (valid.extract startR n) true)
        idx := n
    let mut firstTc := n
    for i in [idx:n] do
      if firstTc == n && valid[i]! == tekkenToolCallsId then
        firstTc := i
    let contentRaw := decodeIds tok (valid.extract idx firstTc) true
    let content := if reasoning?.isSome && contentRaw.startsWith "\n" then (contentRaw.drop 1).toString else contentRaw
    let mut toolCalls : Array (String × String) := #[]
    let mut p := firstTc
    while p < n do
      if valid[p]! == tekkenToolCallsId then
        let mut nextTc := n
        for j in [p + 1 : n] do
          if nextTc == n && valid[j]! == tekkenToolCallsId then
            nextTc := j
        for tc in parseMistralToolCallTokens tok (valid.extract (p + 1) nextTc) do
          toolCalls := toolCalls.push tc
        p := nextTc
      else
        p := p + 1
    return { reasoning?, content, toolCalls := toolCalls.toList }
  let mut idx := 0
  let mut reasoning? : Option String := none
  if thinkPrefilled || (n > 0 && valid[0]! == qwen4ThinkOId) then
    let startR := if n > 0 && valid[0]! == qwen4ThinkOId then 1 else 0
    let mut closeIdx? : Option Nat := none
    for i in [startR:n] do
      if closeIdx?.isNone && valid[i]! == qwen4ThinkCId then
        closeIdx? := some i
    match closeIdx? with
    | some ci =>
      if thinkPrefilled && ci == startR then
        -- Empty think block (`reasoning_effort = off` prefilled `</think>` or immediate `</think>`)
        reasoning? := none
      else
        reasoning? := some (decodeIds tok (valid.extract startR ci) true)
      idx := ci + 1
    | none =>
      if thinkPrefilled then
        -- Budget exhausted inside `<think>` before `</think>`: expose partial reasoning cleanly
        reasoning? := some (decodeIds tok (valid.extract startR n) true)
        idx := n
  let mut firstTc := n
  for i in [idx:n] do
    if firstTc == n && valid[i]! == qwen4ToolCallOId then
      firstTc := i
  let contentRaw := decodeIds tok (valid.extract idx firstTc) true
  let content := if reasoning?.isSome && contentRaw.startsWith "\n" then (contentRaw.drop 1).toString else contentRaw
  let mut toolCalls : Array (String × String) := #[]
  let mut p := firstTc
  while p < n do
    if valid[p]! == qwen4ToolCallOId then
      let mut closeTc := n
      for j in [p + 1 : n] do
        if closeTc == n && valid[j]! == qwen4ToolCallCId then
          closeTc := j
      let inner := decodeIds tok (valid.extract (p + 1) closeTc) true
      if let some tc := parseQwen4ToolXmlBlock inner tools then
        toolCalls := toolCalls.push tc
      p := closeTc + 1
    else
      p := p + 1
  return { reasoning?, content, toolCalls := toolCalls.toList }

end LeanInfer.Host
