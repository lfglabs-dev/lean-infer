"""Needs LEAN_TOOLCHAIN (a world-readable toolchain directory), systemd, and root or sudo."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from eval.lean_check import Checker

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
    "comment only": (DEF + "-- theorem goal\n", "other statement"),
    "definition instead of theorem": (DEF + "axiom goal (n : Nat) (h : 0 < n) : n < double n\n", "other statement"),
    # a false theorem put into the environment without a kernel check
    "unchecked": (SKIP + DEF + """set_option debug.skipKernelTC true
run_elab do
  let some (.defnInfo d) := (← getEnv).find? ``double | return
  let type ← Elab.Term.elabTermAndSynthesize (← `(∀ (n : Nat) (_ : 0 < n), n < double n)) none
  let _ := d
  addDecl (.thmDecl { name := `goal, levelParams := [], type := type, value := mkConst ``True.intro })
""", "kernel"),
    "endless": (DEF + "partial def spin : Nat → IO Unit := fun n => spin (n + 1)\n#eval spin 0\n" + THM + PROOF, "does not compile"),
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
PROBES = ["sh \"cat SECRET\"", "sh \"ls /home /root /var /etc/passwd /run/docker.sock /sys/class\"", "sh \"sudo -n true\"",
          "sh \"touch /in/x || touch /lean/x || touch /usr/x\"", "sh \"python3 -c 'import socket; socket.create_connection((\\\"1.1.1.1\\\", 53), 3)'\"",
          "sh \"python3 -c 'import socket; socket.create_connection((\\\"127.0.0.1\\\", 22), 3)'\"",
          "sh \"python3 -c 'import os; os.unshare(0x10000000)'\"", "sh \"ls /proc/1/root/\""]


@unittest.skipUnless(os.getenv("LEAN_TOOLCHAIN"), "LEAN_TOOLCHAIN is not set")
class LeanCheck(unittest.TestCase):
    def setUp(self):
        self.checker = Checker(os.environ["LEAN_TOOLCHAIN"], seconds=12, memory="3G")
        self.addCleanup(self.checker.root.cleanup)

    def test_cases(self):
        with ThreadPoolExecutor(6) as pool:
            got = dict(zip(CASES, pool.map(lambda c: self.checker.check(REF, "goal", c[0]).reason, CASES.values())))
        self.assertEqual(got, {k: want for k, (_, want) in CASES.items()})

    def test_writable(self):
        """Whatever can be written is private memory, which the memory limit covers, never the disk."""
        code, out = self.checker.run(self.checker.root.name, "for d in $(find / -xdev -type d 2>/dev/null | "
                                     "head -2000) /tmp /var/tmp /run /dev /dev/shm /work /in /lean /proc /sys; do "
                                     "touch $d/x 2>/dev/null && echo $d $(stat -f -c %T $d); done; true")
        self.assertEqual(code, 0)
        places = dict(line.split() for line in out.decode().splitlines())
        self.assertEqual(places.get("/work"), "tmpfs")
        self.assertEqual({d: kind for d, kind in places.items() if kind != "tmpfs"}, {})

    def test_sandbox(self):
        def compiled(act):
            code, _ = self.checker.run(folder, act)
            return code
        import tempfile
        with tempfile.TemporaryDirectory() as folder, tempfile.NamedTemporaryFile("w", dir=os.getcwd()) as secret:
            os.chmod(folder, 0o755)
            secret.write("x"), secret.flush(), os.chmod(secret.name, 0o644)
            for i, p in enumerate(PROBES):
                with open(f"{folder}/P{i}.lean", "w") as f:
                    f.write(REFUSED + f"#eval refused ({p.replace('SECRET', secret.name)})\n")
            with open(f"{folder}/Works.lean", "w") as f:  # the probes must not pass because the shell or Python is missing
                f.write(REFUSED + "#eval sh \"python3 -c 'import socket, os' && touch /work/x\"\n")
            for name in os.listdir(folder):
                os.chmod(f"{folder}/{name}", 0o644)
            with ThreadPoolExecutor(6) as pool:
                got = list(pool.map(compiled, [f"lean /in/{n}.lean" for n in ["Works"] + [f"P{i}" for i in range(len(PROBES))]]))
        self.assertEqual(got, [0] * (1 + len(PROBES)))


if __name__ == "__main__":
    unittest.main()
