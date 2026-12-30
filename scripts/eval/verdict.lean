import Lean
/-! `verdict REF.olean ANSWER.olean NAME`: does the second file prove the theorem `NAME` of the first? Both were compiled as a module
`Answer`, so that private names agree. Prints `ok`, or `no: ` and a reason.

`ok` means: the answer imports every module the reference imports and declares nothing those modules declare, so library constants
are the same ones; every constant of the reference file that the statement depends on, directly or not, is identical in the
answer; `NAME` is a theorem there with the same type; and it rests on Lean's three standard axioms alone. The comparison is
syntactic: an equivalent but different statement is refused. Runs no code of either file. It says nothing
about the proof itself: that needs `leanchecker`, which replays the answer through the kernel.

The answer may be forged: code run while it was compiled can write any file. Lean's import reads the constants from a search tree
in the file, `leanchecker` from two arrays, and nothing makes them agree. So the answer is never imported here: its constants come
from the arrays, under the names the kernel saw, and everything else from the libraries alone. -/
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

/-- The same declaration, up to the names of universe parameters and, for a theorem, up to its proof. -/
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

private abbrev Consts := Std.HashMap Name ConstantInfo

/-- The constants `leanchecker` replays. Fails unless each is listed once and under its own name. -/
private def consts (m : ModuleData) : Except String Consts := do
  let all : Consts := (m.constNames.zip m.constants).foldl (fun s (n, c) => s.insert n c) {}
  unless m.constNames == m.constants.map (·.name) && all.size == m.constants.size do throw "lists its constants wrongly"
  return all

/-- Every constant of the reference file among `todo` and what they depend on is the same in the answer. -/
private partial def statement (ref ans : Consts) (todo : List Name) (seen : NameHashSet) : Except String Unit := do
  match todo with
  | [] => return ()
  | n :: rest =>
    if seen.contains n then return ← statement ref ans rest seen
    let some a := ref[n]? | statement ref ans rest (seen.insert n) -- of a library
    let some b := ans[n]? | throw s!"{n} is missing"
    unless same a b do throw s!"{n} is different"
    statement ref ans (uses a false ++ rest) (seen.insert n)

private partial def axioms (find? : Name → Option ConstantInfo) (todo : List Name) (seen : NameHashSet) (out : List Name) :
    Except String (List Name) := do
  match todo with
  | [] => return out
  | n :: rest =>
    if seen.contains n then return ← axioms find? rest seen out
    let some c := find? n | throw s!"unknown constant {n}"
    axioms find? (uses c true ++ rest) (seen.insert n) (if c matches .axiomInfo _ then n :: out else out)

private def judge (ref : Consts) (imports : Array Import) (mine : Consts) (libraries : Environment) (name : Name) :
    Except String Unit := do
  for i in imports do
    unless libraries.header.moduleNames.contains i.module do throw s!"does not import {i.module}"
  for (n, _) in mine do
    if (libraries.find? n).isSome then throw s!"declares {n} of a library again"
  statement ref mine [name] {}
  unless mine[name]? matches some (.thmInfo _) do throw "not a theorem"
  let used ← axioms (fun n => mine[n]? <|> libraries.find? n) [name] {} []
  if let bad :: _ := used.filter (!allowed.contains ·) then throw s!"uses the axiom {bad}"

def main (args : List String) : IO UInt32 := do
  let [reference, file, name] := args | throw (IO.userError "usage: REF.olean ANSWER.olean NAME")
  initSearchPath (← findSysroot)
  let (r, _) ← readModuleData reference
  let ref ← IO.ofExcept (consts r)
  unless ref.contains name.toName do throw (IO.userError "the reference has no such theorem")
  let answer : IO (Except String Unit) := do
    let (a, _) ← readModuleData file
    if a.isModule then return .error "uses the module system"
    match consts a with
    | .error e => return .error e
    -- The search path holds the libraries only: a file that imports itself does not load.
    | .ok mine => return judge ref r.imports mine (← importModules a.imports {} (loadExts := false)) name.toName
  match ← (try answer catch _ => return .error "cannot be loaded") with
  | .ok _ => IO.println "ok"
  | .error e => IO.println s!"no: {e}"
  return 0
