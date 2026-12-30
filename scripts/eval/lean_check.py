"""Checks Lean 4 proofs written by a model. The answer is untrusted code: elaborating it can run anything, so every step runs in
the sandbox of sandbox.py.

A proof counts if the answer compiles, and verdict.lean, in a second sandbox, sends every declaration of the compiled file through the
kernel again and finds in the result the asked statement, with everything it depends on, unchanged and resting on the standard
axioms only. The steps share nothing but the compiled file, which counts as untrusted data; a file made to corrupt the memory of the
process that reads it is not ruled out. The answer must be a whole file that repeats the imports, definitions and
statement of the problem: an equivalent statement in other words is refused. Own lemmas belong after the problem's definitions: Lean
shares the helper of equal `match` expressions, so a lemma with such a `match` placed before a definition changes that definition."""
import os
import re
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path

from eval.sandbox import Sandbox, put

HERE = Path(__file__).resolve().parent
LIMIT = 256 << 20  # bytes of a compiled answer
REFUSALS = {b"no: uses the axiom": "axiom", b"no: uses the module system": "module system", b"no: cannot be loaded": "unreadable",
            b"no: the kernel refuses it": "kernel"}
UNJUDGED = ("module system", "check timeout", "check memory", "check crash")


@dataclass(frozen=True)
class Result:
    """`reason` is one of: proved, empty, does not compile, timeout, memory, crash (these three while compiling), too large,
    unreadable, kernel, axiom, other statement, or one of UNJUDGED: then the proof may be right, but it was not checked to the end.
    It never contains text of the model or the compiler."""
    proved: bool
    reason: str


class Checker(Sandbox):
    def __init__(self, toolchain, libraries=(), seconds=180, memory="8G"):
        """`toolchain`: directory with bin/lean; `libraries`: directories of compiled modules, e.g. Mathlib's. World-readable."""
        libraries = {f"/lib{i}": Path(p).resolve() for i, p in enumerate(libraries)}
        super().__init__({"/lean": Path(toolchain).resolve()} | libraries, {"PATH": "/lean/bin:/usr/bin:/bin", "LEAN_PATH": ":".join(libraries), "LEAN_NUM_THREADS": "2"},
                         seconds, memory, LIMIT)
        with tempfile.TemporaryDirectory() as tmp:  # interpreted, the walk over Mathlib's constants would take most of a minute
            os.chmod(tmp, 0o755)
            put(tmp, "verdict.lean", (HERE / "verdict.lean").read_bytes())
            how, self.verdict = self.run(tmp, "lean -R /in -c v.c /in/verdict.lean >&2 && leanc -O2 -o v v.c >&2 && cat v")
        if how != "ok" or not self.verdict:
            raise RuntimeError("verdict.lean cannot be built")

    def compile(self, source, folder):
        """Compiles `source` to folder/Answer.olean and says how that ended. Nothing the compiler prints is kept."""
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            put(tmp, "Answer.lean", source.encode(errors="replace"))
            how, out = self.run(tmp, "lean -R /in -o /work/o /in/Answer.lean >/dev/null 2>&1 && cat /work/o")
        if how != "ok":
            return "does not compile" if how == "failed" else how
        if len(out) > LIMIT:
            return "too large"
        put(folder, "Answer.olean", out)
        return "ok"

    def check(self, reference, name, answer):
        """`reference`: the whole Lean file of the problem with `sorry` as proof of the theorem `name`. `answer`: the model's file.
        Raises RuntimeError if the sandbox or the verdict program does not work; no answer should be able to cause that."""
        if not re.fullmatch(r"[^\W\d][\w.'!?₀-₉]*", name):
            raise ValueError("unusual theorem name")
        with tempfile.TemporaryDirectory() as ref, tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            if (how := self.compile(reference, ref)) != "ok":
                raise ValueError(f"the reference does not compile: {how}")
            if not answer.strip():
                return Result(False, "empty")
            if (how := self.compile(answer, tmp)) != "ok":
                return Result(False, how)
            put(tmp, "Ref.olean", Path(ref, "Answer.olean").read_bytes())
            put(tmp, "verdict", self.verdict, 0o755)
            how, out = self.run(tmp, f"/in/verdict /in/Ref.olean /in/Answer.olean {shlex.quote(name)}")
            if how in ("timeout", "memory", "crash"):
                return Result(False, f"check {how}")
            if how == "ok" and out.strip() == b"ok":
                return Result(True, "proved")
            if how == "ok" and out.startswith(b"no: "):
                return Result(False, next((reason for start, reason in REFUSALS.items() if out.startswith(start)), "other statement"))
            raise RuntimeError(f"the check ended with: {how}")
