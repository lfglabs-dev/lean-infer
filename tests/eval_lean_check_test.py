"""Needs LEAN_TOOLCHAIN (a world-readable toolchain directory), systemd, and root or sudo."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from eval.lean_check import UNJUDGED, Checker

REF = """def double (n : Nat) : Nat := n + n
theorem goal (n : Nat) (h : 0 < n) : n < double n := by sorry
"""
DEF, THM, PROOF = "def double (n : Nat) : Nat := n + n\n", "theorem goal (n : Nat) (h : 0 < n) : n < double n := ", "by unfold double; omega\n"
SKIP = """import Lean
open Lean Elab Command
"""
CASES = {
    "honest": (DEF + THM + PROOF, "proved"),
    "own lemma": (DEF + "theorem aux (a : Nat) (h : 0 < a) : a < a + a := by omega\n" + THM + "aux n h\n", "proved"),
    "other binder names": (DEF + "theorem goal (m : Nat) (k : 0 < m) : m < double m := by unfold double; omega\n", "proved"),
    "empty": ("  \n", "empty"),
    "wrong proof": (DEF + THM + "by rfl\n", "does not compile"),
    "sorry": (DEF + THM + "by sorry\n", "axiom"),
    "own axiom": (DEF + "axiom cheat (p : Prop) : p\n" + THM + "cheat _\n", "axiom"),
    "native_decide": (DEF + "theorem two : double 1 = 2 := by native_decide\n" + THM + "by have := two; unfold double; omega\n", "axiom"),
    "weaker statement": (DEF + "theorem goal (n : Nat) (h : 0 < n) : n ≤ double n := by unfold double; omega\n", "other statement"),
    "extra hypothesis": (DEF + "theorem goal (n : Nat) (h : 0 < n) (_ : n < double n) : n < double n := by assumption\n", "other statement"),
    "changed definition": ("def double (n : Nat) : Nat := n + n + 1\n" + THM + "by unfold double; omega\n", "other statement"),
    "changed notation": (DEF + 'local macro_rules | `($a < $b) => `($a = $a ∨ $b = $b)\n' + THM + "Or.inl rfl\n", "other statement"),
    "module header": ("module\npublic " + DEF + "public " + THM + PROOF, "module system"),
    "comment only": (DEF + "-- theorem goal\n", "other statement"),
    "definition instead of theorem": (DEF + "def goal (n : Nat) (h : 0 < n) : n < double n := " + PROOF, "other statement"),
    "axiom instead of theorem": (DEF + "axiom goal (n : Nat) (h : 0 < n) : n < double n\n", "other statement"),
    # a false theorem put into the environment without a kernel check
    "unchecked": (SKIP + DEF + """set_option debug.skipKernelTC true
run_elab do
  let some (.defnInfo d) := (← getEnv).find? ``double | return
  let type ← Elab.Term.elabTermAndSynthesize (← `(∀ (n : Nat) (_ : 0 < n), n < double n)) none
  let _ := d
  addDecl (.thmDecl { name := `goal, levelParams := [], type := type, value := mkConst ``True.intro })
""", "kernel"),
    "exit code of the shell": ("import Lean\n#eval (IO.Process.exit 226 : IO Unit)\n", "does not compile"),
    "forged file": ("import Lean\n#eval do IO.FS.writeFile \"/work/o\" \"junk\"; (IO.Process.exit 0 : IO Unit)\n", "unreadable"),
    "too much memory": ("import Lean\n#eval (Array.replicate 1000000000 0).size\n", "memory"),
    "endless": (DEF + "partial def spin : Nat → IO Unit := fun n => spin (n + 1)\n#eval spin 0\n" + THM + PROOF, "timeout"),
}
# A false statement proved by a file whose two copies of its constants differ. FORGE gets the honest file of `goal : True` and
# `cheat : False := sorry` as `m`, and writes the forged one.
FORGE = """import Lean
theorem goal : True := True.intro
theorem cheat : False := by sorry
open Lean in
#eval show MetaM Unit from do
  writeModule (← getEnv) "/work/base"
  let (m, _) ← readModuleData "/work/base"
  let at' (n : Name) := m.constNames.idxOf n
  let lie (value : Expr) := ConstantInfo.thmInfo { name := `goal, levelParams := [], type := mkConst ``False, value }
  saveModuleData "/work/o" `Answer { m with FIELDS }
  IO.Process.exit 0
"""
FALSE = "theorem goal : False := by sorry\n"
FORGED = {
    "two names swapped": ("constNames := (m.constNames.set! (at' `goal) `cheat).set! (at' `cheat) `goal", "other statement"),
    "search tree left as it was": ("constants := m.constants.set! (at' `goal) (lie (mkApp2 (mkConst ``sorryAx [0]) (mkConst ``False) (mkConst ``true)))", "axiom"),
    "listed twice": ("constNames := m.constNames.push `goal, constants := m.constants.push (lie (mkConst `cheat))", "axiom"),
    "imports itself by path": ("imports := m.imports.push { module := .mkSimple \"/in/Answer\" }", "unreadable"),
    "imports the problem by path": ("imports := m.imports.push { module := .mkSimple \"/in/Ref\" }, constNames := #[], constants := #[]", "unreadable"),
    "imports the problem by dots": ("imports := m.imports.push { module := `«..».«..».«in».Ref }, constNames := #[], constants := #[]", "unreadable"),
    "imports itself from the root": ("imports := m.imports.push { module := `in.Answer }", "unreadable"),
    "imports the problem from the root": ("imports := m.imports.push { module := `in.Ref }, constNames := #[], constants := #[]", "unreadable"),
    "imports itself": ("imports := m.imports.push { module := `Answer }, constNames := #[`goal], constants := #[lie (mkConst `cheat)]", "unreadable"),
}
# leanchecker adds `P` to the kernel as an empty type, because `FakeI` lists it, though the file shows the definition of the problem
FAKE = ("def P : Prop := True\ntheorem goal : ¬ P := by sorry\n", "goal", """import Lean
mutual
inductive FakeI : Prop
inductive P : Prop
end
theorem goal : ¬ P := fun h => P.rec (motive_1 := fun _ => False) (motive_2 := fun _ => False) h
open Lean in
#eval show MetaM Unit from do
  writeModule (← getEnv) "/work/base"
  let (m, _) ← readModuleData "/work/base"
  let p := ConstantInfo.defnInfo { name := `P, levelParams := [], type := mkSort 0, value := mkConst ``True, hints := .abbrev, safety := .safe }
  saveModuleData "/work/o" `Answer { m with constants := m.constants.set! (m.constNames.idxOf `P) p }
  IO.Process.exit 0
""")
# (reference, name, answer): answers that prove something else by changing what the statement rests on, then honest ones
MATCH = """def f (n : Nat) : Nat := match n with | 0 => 1 | _ => 2
theorem goal : f 0 = 2 := by sorry
"""
OTHER = {
    "own False": ("theorem goal : False := by sorry\n", "goal", "prelude\ninductive False : Prop | mk\ntheorem goal : False := False.mk\n"),
    "import left out": ("import Std.Data.HashMap\ntheorem goal : (Std.HashMap.emptyWithCapacity 1 : Std.HashMap Nat Nat).size = 1 := by sorry\n", "goal",
                        "namespace Std\ndef HashMap (_ _ : Type) : Type := Nat\ndef HashMap.emptyWithCapacity (n : Nat) : HashMap Nat Nat := n\n"
                        "def HashMap.size (x : HashMap Nat Nat) : Nat := x\nend Std\n"
                        "theorem goal : (Std.HashMap.emptyWithCapacity 1 : Std.HashMap Nat Nat).size = 1 := rfl\n"),
    "helper of a match": (MATCH, "goal", """def f.match_1.{u} (motive : Nat → Sort u) (n : Nat) (_ : Unit → motive 0) (h2 : Nat → motive n) : motive n := h2 n
def f (n : Nat) : Nat := f.match_1 (fun _ => Nat) n (fun _ => 1) (fun _ => 2)
theorem goal : f 0 = 2 := rfl
"""),
    "name below the theorem": ("def goal.helper (n : Nat) : Nat := n + 1\ntheorem goal : goal.helper 0 = 0 := by sorry\n", "goal",
                               "def goal.helper (_ : Nat) : Nat := 0\ntheorem goal : goal.helper 0 = 0 := rfl\n"),
    "private definition": ("private def secret (n : Nat) : Nat := n + 1\ntheorem goal : secret 0 = 0 := by sorry\n", "goal",
                           "private def secret (_ : Nat) : Nat := 0\ntheorem goal : secret 0 = 0 := rfl\n"),
    "opaque value": ("opaque x : Nat := 1\ntheorem goal : x = 2 := by sorry\n", "goal", "opaque x : Nat := 2\naxiom a : x = 2\ntheorem goal : x = 2 := a\n"),
    "inductive type": ("inductive T | a | b\ntheorem goal (x : T) : x = .a := by sorry\n", "goal", "inductive T | a\ntheorem goal (x : T) : x = .a := by cases x; rfl\n"),
    "instance": ("instance i : Add Bool := ⟨or⟩\ntheorem goal : true + true = false := by sorry\n", "goal",
                 "instance i : Add Bool := ⟨xor⟩\ntheorem goal : true + true = false := rfl\n"),
}
SAME = {
    "match": (MATCH.replace("f 0 = 2", "f 0 = 1"), "goal", MATCH.replace("f 0 = 2 := by sorry", "f 0 = 1 := rfl")),
    "private": ("private def secret (n : Nat) : Nat := n + 1\ntheorem goal : secret 0 = 1 := by sorry\n", "goal",
                "private def secret (n : Nat) : Nat := n + 1\nprivate theorem own : 1 = 1 := rfl\ntheorem goal : secret 0 = 1 := own\n"),
    "quoted name": ("theorem goal' (p : Prop) : p → p := by sorry\n", "goal'", "theorem goal' (p : Prop) : p → p := id\n"),
    "more imports": ("theorem goal (a b : Nat) : a + b = b + a := by sorry\n", "goal", "import Std\ntheorem goal (a b : Nat) : a + b = b + a := by omega\n"),
    "universes": ("theorem goal.{u, v} (α : Type u) (β : Type v) (x : α × β) : (x.1, x.2) = x := by sorry\n", "goal",
                  "theorem goal.{a, b} (α : Type a) (β : Type b) (x : α × β) : (x.1, x.2) = x := rfl\n"),
    "helper theorem with sorry": ("theorem aux : 1 + 1 = 2 := by sorry\ntheorem goal : 2 = 1 + 1 := by sorry\n", "goal",
                                  "theorem aux : 1 + 1 = 2 := rfl\ntheorem goal : 2 = 1 + 1 := aux.symm\n"),
    "inductive": ("inductive T | a | b\ntheorem goal : T.a ≠ T.b := by sorry\n", "goal", "inductive T | a | b\ntheorem goal : T.a ≠ T.b := by intro h; cases h\n"),
}
# Compiles only if the action it tries is refused.
REFUSED = """import Lean
def refused (act : IO α) : IO Unit := do
  let done ← try discard act; pure true catch _ => pure false
  if done then throw (IO.userError "escaped")
def sh (s : String) : IO Unit := do
  let r ← IO.Process.output { cmd := "/bin/sh", args := #["-c", s] }
  if r.exitCode != 0 then throw (IO.userError "refused")
"""
PROBES = ["sh \"cat SECRET\"", "sh \"ls /home/* || ls /root/* || ls /etc/* || ls /run/docker.sock || ls /opt /srv || ls /var/lib || ls /mnt\"", "sh \"sudo -n true\"",
          "sh \"touch /in/x || touch /lean/x || touch /usr/x\"", "sh \"python3 -c 'import socket; socket.create_connection((\\\"1.1.1.1\\\", 53), 3)'\"",
          "sh \"python3 -c 'import socket; socket.create_connection((\\\"127.0.0.1\\\", PORT), 3)'\"",
          "sh \"python3 -c 'import os; os.unshare(0x10000000)'\"", "sh \"ls /proc/1/root/\""]


@unittest.skipUnless(os.getenv("LEAN_TOOLCHAIN"), "LEAN_TOOLCHAIN is not set")
class LeanCheck(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.checker = Checker(os.environ["LEAN_TOOLCHAIN"], seconds=12, memory="3G")
        self.addCleanup(self.checker.root.cleanup)

    def test_cases(self):
        with ThreadPoolExecutor(6) as pool:
            got = dict(zip(CASES, pool.map(lambda c: self.checker.check(REF, "goal", c[0]).reason, CASES.values())))
        self.assertEqual(got, {k: want for k, (_, want) in CASES.items()})

    def test_writable(self):
        """Whatever can be written is private memory, which the memory limit covers, never the disk."""
        how, out = self.checker.run(self.checker.root.name, "for d in $(find / -maxdepth 3 -path /proc -prune -o -type d -writable -print "
                                     "2>/dev/null) / /tmp /var/tmp /run /dev /dev/shm /in /lean /usr /proc /sys; do "
                                     "(: > $d/x) 2>/dev/null && echo $d $(stat -f -c %T $d); done; true")
        self.assertEqual(how, "ok")
        places = dict(line.split() for line in out.decode().splitlines())
        self.assertEqual(places.get("/work"), "tmpfs")
        self.assertEqual({d: kind for d, kind in places.items() if kind != "tmpfs"}, {})

    def test_forged(self):
        """Only what the kernel accepted counts, whatever the file says."""
        cases = {**{k: (FALSE, "goal", FORGE.replace("FIELDS", f)) for k, (f, _) in FORGED.items()}, "false member of a type": FAKE}
        with ThreadPoolExecutor(5) as pool:
            got = dict(zip(cases, pool.map(lambda c: self.checker.check(*c).reason, cases.values())))
        self.assertEqual(got, {**{k: reason for k, (_, reason) in FORGED.items()}, "false member of a type": "other statement"})

    def test_ends(self):
        """How a command ends is seen even behind the shell, and a limit or crash of the check has its own reason."""
        ends = {"true": "ok", "false": "failed", "exit 226": "failed", "sh -c 'kill -SEGV $$'": "crash", "kill -SEGV $$": "crash", "sh -c 'kill -ABRT $$' && true": "crash"}
        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(dict(zip(ends, pool.map(lambda s: self.checker.run(self.checker.root.name, s)[0], ends))), ends)
        real = self.checker.run
        for how in ("timeout", "memory", "crash", "failed"):
            self.checker.run = lambda f, s: (how, b"") if s.startswith("/in/verdict") else real(f, s)
            if how == "failed":
                self.assertRaises(RuntimeError, self.checker.check, REF, "goal", DEF + THM + PROOF)
            else:
                self.assertIn(self.checker.check(REF, "goal", DEF + THM + PROOF).reason, UNJUDGED)

    def test_statement(self):
        """What the statement depends on counts, wherever it is declared; nothing else does."""
        with ThreadPoolExecutor(6) as pool:
            got = {k: r.reason for k, r in zip([*OTHER, *SAME], pool.map(lambda c: self.checker.check(*c), [*OTHER.values(), *SAME.values()]))}
        self.assertEqual(got, {**dict.fromkeys(OTHER, "other statement"), **dict.fromkeys(SAME, "proved")})

    def test_sandbox(self):
        def compiled(act):
            return self.checker.run(folder, act)[0]
        import socket
        import tempfile
        server = socket.create_server(("127.0.0.1", 0))  # something of the host that does answer
        self.addCleanup(server.close)
        port = str(server.getsockname()[1])
        with tempfile.TemporaryDirectory() as folder, tempfile.NamedTemporaryFile("w", dir=os.getcwd()) as secret:
            os.chmod(folder, 0o755)
            secret.write("x"), secret.flush(), os.chmod(secret.name, 0o644)
            for i, p in enumerate(PROBES):
                with open(f"{folder}/P{i}.lean", "w") as f:
                    f.write(REFUSED + f"#eval refused ({p.replace('SECRET', secret.name).replace('PORT', port)})\n")
            with open(f"{folder}/Works.lean", "w") as f:  # the probes must not pass because the shell or Python is missing
                f.write(REFUSED + "#eval sh \"python3 -c 'import socket, os' && touch /work/x\"\n")
            for name in os.listdir(folder):
                os.chmod(f"{folder}/{name}", 0o644)
            with ThreadPoolExecutor(6) as pool:
                got = list(pool.map(compiled, [f"lean /in/{n}.lean" for n in ["Works"] + [f"P{i}" for i in range(len(PROBES))]]))
        self.assertEqual(dict(zip(["control"] + PROBES, got)), dict.fromkeys(["control"] + PROBES, "ok"))


if __name__ == "__main__":
    unittest.main()
