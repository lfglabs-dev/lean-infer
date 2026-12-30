import Lean
/-! `verdict REF.olean ANSWER.olean NAME`: does the second file prove the theorem `NAME` of the first? Both were compiled as a module
`Answer`, so that private names agree. Prints `ok`, or `no: ` and a reason.

`ok` means: the kernel accepts every declaration of the answer on top of the libraries it imports; the answer imports every module
the reference imports and declares nothing those modules declare, so library constants are the same ones; every constant of the
reference file that the statement depends on, directly or not, is identical in the answer; `NAME` is a theorem there with the same
type; and it rests on Lean's three standard axioms alone. The comparison is syntactic: an equivalent but different statement is
refused. Runs no code of either file.

The answer may be forged: code run while it was compiled can write any file. Nothing in such a file is believed. Its declarations
only say what to send to the kernel (`replay`, the core of `leanchecker`), and everything is then judged by the environment that the
kernel built from them. The answer is never imported, and neither is anything else outside the search path. -/
open Lean

private def allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]

private def uses (c : ConstantInfo) (proof : Bool) : List Name :=
  c.type.getUsedConstants.toList ++ match c with
    | .inductInfo v => v.all ++ v.ctors
    | .ctorInfo v => [v.induct]
    | .recInfo v => v.all
    | .thmInfo v => if proof then v.value.getUsedConstants.toList else []
    | .defnInfo v => v.value.getUsedConstants.toList
    | .opaqueInfo v => v.value.getUsedConstants.toList
    | _ => []

/-- The same declaration up to the proof of a theorem and new names for universe parameters (in another alphabetical order, Lean
sorts them differently inside `max`, and the declaration counts as another one). -/
private def same (a b : ConstantInfo) : Bool :=
  let eq (x y : Expr) := y.instantiateLevelParams b.levelParams (a.levelParams.map .param) == x
  a.levelParams.length == b.levelParams.length && eq a.type b.type && match a, b with
    | .thmInfo _, .thmInfo _ | .quotInfo _, .quotInfo _ | .axiomInfo _, .axiomInfo _ => true
    | .defnInfo v, .defnInfo w => v.safety == w.safety && eq v.value w.value
    | .opaqueInfo v, .opaqueInfo w => v.isUnsafe == w.isUnsafe && eq v.value w.value
    | .inductInfo v, .inductInfo w => v.all == w.all && v.ctors == w.ctors && v.numParams == w.numParams && v.isUnsafe == w.isUnsafe
    | .ctorInfo v, .ctorInfo w => v.induct == w.induct && v.cidx == w.cidx
    | .recInfo v, .recInfo w => v.all == w.all
    | _, _ => false

/-- An ordinary module name. Lean turns a name into a path as it is, so `/in/Ref` or `..` would leave the search path. -/
private def plain : Name → Bool
  | .str p s => s != "" && s != "." && s != ".." && !s.contains '/' && (p.isAnonymous || plain p)
  | _ => false

private abbrev Consts := Std.HashMap Name ConstantInfo

private def consts (m : ModuleData) : Consts :=
  (m.constNames.zip m.constants).foldl (fun s (n, c) => s.insert n c) {}

/-- Every constant of the reference file among `todo` and what they depend on is the same in the answer. -/
private partial def statement (ref : Consts) (ans : Kernel.Environment) (todo : List Name) (seen : NameHashSet) : Except String Unit := do
  match todo with
  | [] => return ()
  | n :: rest =>
    if seen.contains n then return ← statement ref ans rest seen
    let some a := ref[n]? | statement ref ans rest (seen.insert n) -- of a library
    let some b := ans.find? n | throw s!"{n} is missing"
    unless same a b do throw s!"{n} is different"
    statement ref ans (uses a false ++ rest) (seen.insert n)

private partial def axioms (env : Kernel.Environment) (todo : List Name) (seen : NameHashSet) (out : List Name) :
    Except String (List Name) := do
  match todo with
  | [] => return out
  | n :: rest =>
    if seen.contains n then return ← axioms env rest seen out
    let some c := env.find? n | throw s!"unknown constant {n}"
    axioms env (uses c true ++ rest) (seen.insert n) (if c matches .axiomInfo _ then n :: out else out)

private def judge (ref : Consts) (env : Kernel.Environment) (name : Name) : Except String Unit := do
  statement ref env [name] {}
  unless env.find? name matches some (.thmInfo _) do throw "not a theorem"
  if let bad :: _ := (← axioms env [name] {} []).filter (!allowed.contains ·) then throw s!"uses the axiom {bad}"

def main (args : List String) : IO UInt32 := do
  let [reference, file, name] := args | throw (IO.userError "usage: REF.olean ANSWER.olean NAME")
  initSearchPath (← findSysroot)
  searchPathRef.modify (·.filter (·.isAbsolute)) -- an empty LEAN_PATH is one empty entry, which means `/`
  let (r, _) ← readModuleData reference
  unless (consts r).contains name.toName do throw (IO.userError "the reference has no such theorem")
  let answer : IO (Except String Unit) := do
    let (a, _) ← readModuleData file
    if a.isModule then return .error "uses the module system"
    unless a.imports.all (plain ·.module) do return .error "cannot be loaded"
    let libraries ← importModules a.imports {} (loadExts := false)
    for i in r.imports do
      unless libraries.header.moduleNames.contains i.module do return .error s!"does not import {i.module}"
    for c in a.constants do
      if (libraries.find? c.name).isSome then return .error s!"declares {c.name} of a library again"
    match ← (libraries.toKernelEnv.replay (consts a)).toBaseIO with
    | .ok env => return judge (consts r) env name.toName
    | .error _ => return .error "the kernel refuses it"
  match ← (try answer catch _ => return .error "cannot be loaded") with
  | .ok _ => IO.println "ok"
  | .error e => IO.println s!"no: {e}"
  return 0
