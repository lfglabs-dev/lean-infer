"""Checks Lean 4 proofs written by a model. The answer is untrusted code: elaborating it can run anything, so every step runs in
a transient systemd unit with a throwaway user, no network, no view of the host's files, and limits on time, memory
and processes. The hardware listing in /sys stays readable.
Needs Linux with systemd, and root or sudo.

A proof counts if the answer compiles, and verdict.lean, in a second sandbox, sends every declaration of the compiled file through the
kernel again and finds in the result the asked statement, with everything it depends on, unchanged and resting on the standard
axioms only. The steps share nothing but the compiled file, which counts as untrusted data; a file made to corrupt the memory of the
process that reads it is not ruled out. The answer must be a whole file that repeats the imports, definitions and
statement of the problem: an equivalent statement in other words is refused. Own lemmas belong after the problem's definitions: Lean
shares the helper of equal `match` expressions, so a lemma with such a `match` placed before a definition changes that definition."""
import os
import re
import secrets
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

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


def put(folder, name, data, mode=0o644):
    path = Path(folder, name)
    path.write_bytes(data)
    path.chmod(mode)  # the throwaway user reads it


class Checker:
    def __init__(self, toolchain, libraries=(), seconds=180, memory="8G"):
        """`toolchain`: directory with bin/lean; `libraries`: directories of compiled modules, e.g. Mathlib's. World-readable."""
        self.toolchain, self.libraries = Path(toolchain).resolve(), [Path(p).resolve() for p in libraries]
        self.seconds, self.memory = seconds, memory
        self.sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
        self.root = tempfile.TemporaryDirectory()  # becomes / inside: nothing but mount points
        for name in ["usr", "lib", "lib64", "bin", "lean", "in", "work", "proc", "sys", "dev", "run", "tmp", "etc", "root", "var",
                     "var/tmp"] + [f"lib{i}" for i in range(len(self.libraries))]:
            Path(self.root.name, name).mkdir()
        os.chmod(self.root.name, 0o755)
        with tempfile.TemporaryDirectory() as tmp:  # interpreted, the walk over Mathlib's constants would take most of a minute
            os.chmod(tmp, 0o755)
            put(tmp, "verdict.lean", (HERE / "verdict.lean").read_bytes())
            how, self.verdict = self.run(tmp, "lean -R /in -c v.c /in/verdict.lean >&2 && leanc -O2 -o v v.c >&2 && cat v")
        if how != "ok" or not self.verdict:
            raise RuntimeError("verdict.lean cannot be built")

    def run(self, folder, script):
        """Runs a shell command with `folder` as read-only /in, and an empty /work. Returns how it ended (ok, failed, timeout,
        memory, crash) and its output. How it ended comes from systemd, where the command cannot change it."""
        binds = [f"{self.toolchain}:/lean", f"{folder}:/in"] + [f"{p}:/lib{i}" for i, p in enumerate(self.libraries)]
        path = ":".join(f"/lib{i}" for i in range(len(self.libraries)))
        props = ["DynamicUser=yes", "InaccessiblePaths=/tmp /var/tmp", "PrivateNetwork=yes", "PrivateDevices=yes", "PrivateIPC=yes",
                 "PrivateMounts=yes", "ProtectSystem=strict", "ProtectProc=invisible", "ProcSubset=pid", "ProtectKernelTunables=yes",
                 "ProtectControlGroups=yes", "RestrictNamespaces=yes", "RestrictAddressFamilies=AF_UNIX", "RestrictSUIDSGID=yes",
                 "SystemCallArchitectures=native", "SystemCallFilter=~@privileged @mount @debug @keyring",
                 "NoNewPrivileges=yes", "CapabilityBoundingSet=", "LimitCORE=0", "LimitMSGQUEUE=0", f"LimitFSIZE={2 * LIMIT}", "TasksMax=256", "CPUQuota=200%",
                 f"MemoryMax={self.memory}", "MemorySwapMax=0", "OOMPolicy=kill", f"RuntimeMaxSec={self.seconds}", "TimeoutStopSec=2",
                 f"RootDirectory={self.root.name}", "MountAPIVFS=yes", "TemporaryFileSystem=/work:size=512M,mode=1777",
                 "WorkingDirectory=/work", "BindReadOnlyPaths=/usr /lib -/lib64 /bin " + " ".join(binds)]
        unit = f"lean-check-{secrets.token_hex(8)}.service"
        command = self.sudo + ["systemd-run", "--quiet", "--wait", "--pipe", "--expand-environment=no", f"--unit={unit}", "--service-type=exec"]
        for p in props:
            command += ["-p", p]
        for name, value in (("PATH", "/lean/bin:/usr/bin:/bin"), ("LEAN_PATH", path), ("HOME", "/work"), ("TMPDIR", "/work"), ("LEAN_NUM_THREADS", "2")):
            command.append(f"--setenv={name}={value}")
        with tempfile.TemporaryFile() as out:
            # 3 and 4 are the only exit codes of a command that ran and failed; systemd uses others when it cannot start one
            shell = f"({script}\n)\ns=$?; [ $s = 0 ] && exit 0; [ $s -gt 128 ] && [ $s -le 192 ] && exit 4; exit 3"
            code = subprocess.run(command + ["/bin/sh", "-c", shell], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL).returncode
            out.seek(0)
            data = out.read(LIMIT + 1)
        if code == 0:
            return "ok", data
        show = subprocess.run(["systemctl", "show", unit, "--property=Result,ExecMainStatus"], capture_output=True, text=True).stdout
        subprocess.run(self.sudo + ["systemctl", "reset-failed", unit], capture_output=True)
        state = dict(line.split("=", 1) for line in show.splitlines() if "=" in line)
        result = state.get("Result")
        if result == "exit-code" and state.get("ExecMainStatus") == "3":
            return "failed", data
        if result == "exit-code" and state.get("ExecMainStatus") == "4":  # a process of the command died from a signal
            return "crash", data
        how = {"timeout": "timeout", "oom-kill": "memory", "signal": "crash", "core-dump": "crash"}.get(result)
        if how is None:
            raise RuntimeError(f"the sandbox did not start (code {code}, {result}, {state.get('ExecMainStatus')})")
        return how, data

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
