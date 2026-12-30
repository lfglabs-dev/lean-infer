import Lean
/-! `verdict REF.olean NAME`: does the module `Answer` on the search path prove the theorem `NAME` of the compiled file `REF.olean`,
which was compiled as a module `Answer` too (so private names agree)? Prints `ok`, or `no: ` and a reason.

`ok` means: `Answer` imports every module the reference imports and declares nothing those modules declare, so library constants
are the same ones; every constant of the reference file that the statement depends on, directly or not, is identical in `Answer`;
`NAME` is a theorem there with the same type; and it rests on Lean's three standard axioms alone. The comparison is
syntactic: an equivalent but different statement is refused. Reads both files as data and runs none of their code. Run it
only after `leanchecker` has replayed `Answer` through the kernel. -/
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

private def consts (m : ModuleData) : Consts :=
  (m.constNames.zip m.constants).foldl (fun s (n, c) => s.insert n c) {}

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

private partial def axioms (env : Environment) (todo : List Name) (seen : NameHashSet) (out : List Name) :
    Except String (List Name) := do
  match todo with
  | [] => return out
  | n :: rest =>
    if seen.contains n then return ← axioms env rest seen out
    let some c := env.find? n | throw s!"unknown constant {n}"
    axioms env (uses c true ++ rest) (seen.insert n) (if c matches .axiomInfo _ then n :: out else out)

private def judge (ref ans : ModuleData) (env : Environment) (name : Name) : Except String Unit := do
  for i in ref.imports do
    unless env.header.moduleNames.contains i.module do throw s!"does not import {i.module}"
  for n in ans.constNames do
    unless (env.getModuleIdxFor? n).bind (env.header.moduleNames[·.toNat]?) == some `Answer do throw s!"declares {n} of a library again"
  let mine := consts ans
  statement (consts ref) mine [name] {}
  unless mine[name]? matches some (.thmInfo _) do throw "not a theorem"
  if let bad :: _ := (← axioms env [name] {} []).filter (!allowed.contains ·) then throw s!"uses the axiom {bad}"

def main (args : List String) : IO UInt32 := do
  let [file, name] := args | throw (IO.userError "usage: REF.olean NAME")
  initSearchPath (← findSysroot)
  let (ref, _) ← readModuleData file
  unless (consts ref).contains name.toName do throw (IO.userError "the reference has no such theorem")
  let answer : IO (Except String Unit) := do
    let (ans, _) ← readModuleData (← findOLean `Answer)
    if ans.isModule then return .error "uses the module system"
    return judge ref ans (← importModules #[{ module := `Answer }] {} (loadExts := false)) name.toName
  match ← (try answer catch _ => return .error "cannot be loaded") with
  | .ok _ => IO.println "ok"
  | .error e => IO.println s!"no: {e}"
  return 0
