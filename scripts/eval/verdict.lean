import Lean
/-! `verdict Ref.olean Cand NAME`: does the module `Cand` on the search path prove the theorem `NAME` of the compiled file `Ref.olean`?
Prints `ok` only if every declaration of `Ref` has the same type in `Cand` (definitions also the same value), `NAME` is a theorem
there, and it rests on Lean's three standard axioms alone. Reads both modules as data and runs none of their code. The proof
term itself is checked by `leanchecker`, not here. -/
open Lean

private def allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]

private def same (a b : ConstantInfo) (x y : Expr) : Bool :=
  a.levelParams.length == b.levelParams.length &&
    y.instantiateLevelParams b.levelParams (a.levelParams.map .param) == x

/-- Axioms the constants in `todo` rest on. -/
private partial def axioms (env : Environment) (todo : List Name) (seen : NameHashSet) (out : List Name) :
    Except String (List Name) := do
  match todo with
  | [] => return out
  | n :: rest =>
    if seen.contains n then return ← axioms env rest seen out
    let some c := env.find? n | throw s!"unknown constant {n}"
    let more := match c with
      | .inductInfo v => v.ctors
      | .axiomInfo _ => []
      | _ => ((c.value? (allowOpaque := true)).map (·.getUsedConstants.toList)).getD []
    axioms env (c.type.getUsedConstants.toList ++ more ++ rest) (seen.insert n)
      (if c matches .axiomInfo _ then n :: out else out)

private def judge (ref cand : ModuleData) (env : Environment) (name : Name) : Except String Unit := do
  let mine : Std.HashMap Name ConstantInfo := (cand.constNames.zip cand.constants).foldl (fun m (n, c) => m.insert n c) {}
  for (n, a) in ref.constNames.zip ref.constants do
    -- helpers of the placeholder proof are not part of the statement
    if n != name && (name.isPrefixOf n || n.isInternalDetail) then continue
    let some b := mine[n]? | throw s!"{n} is missing"
    unless same a b a.type b.type do throw s!"{n} has another type"
    if n == name then
      unless b matches .thmInfo _ do throw "not a theorem"
      continue
    match a.value?, b.value? with
    | some x, some y => unless same a b x y do throw s!"{n} has another value"
    | none, none => pure ()
    | _, _ => throw s!"{n} is another kind of declaration"
  unless mine.contains name do throw "the theorem is missing"
  if let bad :: _ := (← axioms env [name] {} []).filter (!allowed.contains ·) then throw s!"uses the axiom {bad}"

def main (args : List String) : IO UInt32 := do
  let [ref, cand, name] := args | throw (IO.userError "usage: Ref.olean Cand NAME")
  initSearchPath (← findSysroot)
  let (refData, _) ← readModuleData ref
  let (candData, _) ← readModuleData (← findOLean cand.toName)
  match judge refData candData (← importModules #[{ module := cand.toName }] {} (loadExts := false)) name.toName with
  | .ok _ => IO.println "ok"
  | .error e => IO.println s!"no: {e}"
  return 0
