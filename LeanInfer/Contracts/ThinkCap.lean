/-!
# A limit on the length of a model's reasoning

A request may allow only so many tokens of reasoning. After them the server writes the rest itself: a short sentence that leads
to the answer, then the token that ends the reasoning. The model goes on from there with its answer.

Tokens arrive in steps of one or more, because drafts are checked together. What the model wrote after a replaced token was
a continuation of another text, so a step ends at the first token that the limit changed.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- Where an answer stands with respect to its limit. -/
structure ThinkCap where
  /-- Token that starts reasoning. -/
  openId  : Nat
  /-- Token that ends it. -/
  closeId : Nat
  /-- The sentence written before `closeId` when the limit is reached. -/
  wrapUp  : List Nat
  /-- Reasoning tokens that the model may still write in this answer. -/
  left    : Nat
  /-- The model is reasoning now. -/
  inside  : Bool
  /-- Tokens that the server still has to write. -/
  forced  : List Nat := []
  deriving Repr, DecidableEq, Inhabited

namespace ThinkCap

/-- The token written when the model proposes `tok`, and the state after it. -/
def step (c : ThinkCap) (tok : Nat) : Nat × ThinkCap :=
  match c.forced with
  | t :: ts => (t, { c with forced := ts, inside := !ts.isEmpty })
  | [] =>
    if c.inside then
      if tok = c.closeId then (tok, { c with inside := false })
      else match c.left with
        | n + 1 => (tok, { c with left := n })
        | 0 => match c.wrapUp with
          | [] => (c.closeId, { c with inside := false })
          | t :: ts => (t, { c with forced := ts ++ [c.closeId] })
    else if tok = c.openId then (tok, { c with inside := true })
    else (tok, c)

/-- The tokens kept of one step of the model: all, or those up to and including the first that the limit changed. -/
def run (c : ThinkCap) : List Nat → List Nat × ThinkCap
  | [] => ([], c)
  | t :: ts =>
    if (c.step t).1 = t then
      let r := (c.step t).2.run ts
      (t :: r.1, r.2)
    else ([(c.step t).1], (c.step t).2)

/-- An upper bound of the tokens until the reasoning ends; 0 if the model is not reasoning. -/
def remaining (c : ThinkCap) : Nat :=
  match c.forced with
  | _ :: _ => c.forced.length
  | [] => if c.inside then c.left + c.wrapUp.length + 1 else 0

end ThinkCap
end LeanInfer.Contracts
