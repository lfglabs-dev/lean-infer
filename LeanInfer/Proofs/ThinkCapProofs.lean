import LeanInfer.Contracts.ThinkCap

namespace LeanInfer.Proofs

open LeanInfer.Contracts

/-!
# The limit on reasoning

It ends every reasoning in time, changes nothing before it is reached, and keeps of each step a beginning of what the model
wrote, with at most the last token replaced. This says nothing about the quality of answers after a shortened reasoning.
-/

/-- While the model reasons, every token brings the end closer, whatever the model proposes. So a reasoning has at most
    `remaining` more tokens, the closing sentence and its end included. -/
theorem thinkCap_ends (c : ThinkCap) (tok : Nat) (h : 0 < c.remaining) :
    (c.step tok).2.remaining < c.remaining := by
  obtain ⟨o, e, w, l, i, f⟩ := c
  cases f with
  | cons t ts => cases ts <;> simp [ThinkCap.step, ThinkCap.remaining]
  | nil =>
    cases i with
    | false => simp [ThinkCap.remaining] at h
    | true =>
      by_cases ht : tok = e
      · simp [ThinkCap.step, ThinkCap.remaining, ht]
      · cases l with
        | succ n => simp [ThinkCap.step, ThinkCap.remaining, ht]
        | zero =>
          rcases w with _ | ⟨a, _ | ⟨b, w⟩⟩ <;> simp [ThinkCap.step, ThinkCap.remaining, ht]

/-- A step shorter than what is left of the limit is kept as it is. -/
theorem thinkCap_unchanged (c : ThinkCap) (ts : List Nat) (hf : c.forced = []) (h : ts.length ≤ c.left) :
    (c.run ts).1 = ts := by
  induction ts generalizing c with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨o, e, w, l, i, f⟩ := c
    simp only at hf
    subst hf
    simp only [List.length_cons] at h
    obtain ⟨n, rfl⟩ : ∃ n, l = n + 1 := ⟨l - 1, by omega⟩
    have key : ∀ d : ThinkCap, d.forced = [] → n ≤ d.left → (d.run ts).1 = ts :=
      fun d hd hl => ih d hd (by omega)
    cases i with
    | true =>
      by_cases ht : t = e
      · simp [ThinkCap.run, ThinkCap.step, ht]; exact key _ rfl (by simp)
      · simp [ThinkCap.run, ThinkCap.step, ht]; exact key _ rfl (by simp)
    | false =>
      by_cases ht : t = o
      · simp [ThinkCap.run, ThinkCap.step, ht]; exact key _ rfl (by simp)
      · simp [ThinkCap.run, ThinkCap.step, ht]; exact key _ rfl (by simp)

/-- What is kept of a step is all of it, or a shorter beginning followed by one token of the server. -/
theorem thinkCap_keeps_prefix (c : ThinkCap) (ts : List Nat) :
    (c.run ts).1 = ts ∨ ∃ p u, (c.run ts).1 = p ++ [u] ∧ p <+: ts ∧ p.length < ts.length := by
  induction ts generalizing c with
  | nil => exact Or.inl rfl
  | cons t ts ih =>
    by_cases h : (c.step t).1 = t
    · rcases ih (c.step t).2 with e | ⟨p, u, e, hp, hl⟩
      · left; simp [ThinkCap.run, h, e]
      · right
        refine ⟨t :: p, u, by simp [ThinkCap.run, h, e], ?_, by simpa using hl⟩
        exact List.cons_prefix_cons.mpr ⟨rfl, hp⟩
    · right
      exact ⟨[], (c.step t).1, by simp [ThinkCap.run, h], List.nil_prefix, by simp⟩

/-- A step that has tokens keeps at least one, so decoding always goes on, and never more than there were. -/
theorem thinkCap_length (c : ThinkCap) (ts : List Nat) (h : ts ≠ []) :
    0 < (c.run ts).1.length ∧ (c.run ts).1.length ≤ ts.length := by
  have hp : 0 < ts.length := List.length_pos_iff.mpr h
  rcases thinkCap_keeps_prefix c ts with e | ⟨p, u, e, _, hl⟩
  · rw [e]; exact ⟨hp, Nat.le_refl _⟩
  · rw [e]; simp; omega

/-- As long as nothing was replaced, it does not matter how the tokens were divided into steps. -/
theorem thinkCap_append (c : ThinkCap) (as bs : List Nat) (h : (c.run as).1 = as) :
    c.run (as ++ bs) = (as ++ ((c.run as).2.run bs).1, ((c.run as).2.run bs).2) := by
  induction as generalizing c with
  | nil => rfl
  | cons t ts ih =>
    by_cases ht : (c.step t).1 = t
    · have h' : ((c.step t).2.run ts).1 = ts := by simpa [ThinkCap.run, ht] using h
      simp [ThinkCap.run, ht, ih _ h']
    · simp [ThinkCap.run, ht] at h

/-- Reached in the middle of a step: two of four tokens stay, the third becomes the first word of the closing sentence. -/
theorem thinkCap_example :
    ({ openId := 1, closeId := 2, wrapUp := [8, 9], left := 2, inside := true } : ThinkCap).run [5, 6, 7, 4] =
      ([5, 6, 8], { openId := 1, closeId := 2, wrapUp := [8, 9], left := 0, inside := true, forced := [9, 2] }) := by
  decide

end LeanInfer.Proofs
