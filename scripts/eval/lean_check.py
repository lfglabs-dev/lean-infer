"""Checks Lean 4 proofs written by a model. The answer is untrusted code: elaborating it can run anything, so every step runs in
a transient systemd unit with a throwaway user, no network, no view of the host's data, and limits on time, memory and processes.
Needs Linux with systemd, and root or sudo.

A proof counts if (1) the answer compiles, (2) verdict.lean finds the asked statement unchanged and only the standard axioms,
and (3) leanchecker replays every declaration of the answer through the kernel. The steps share nothing but the compiled
file, which counts as untrusted data."""
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 256 << 20  # bytes of a compiled answer


@dataclass(frozen=True)
class Result:
    proved: bool
    reason: str  # one of a few fixed words, never text of the model or the compiler


def put(folder, name, data):
    path = Path(folder, name)
    path.write_bytes(data)
    path.chmod(0o644)  # the throwaway user reads it


class Checker:
    def __init__(self, toolchain, libraries=(), seconds=180, memory="8G"):
        """`toolchain`: directory with bin/lean; `libraries`: directories of compiled modules, e.g. Mathlib's. World-readable."""
        self.toolchain, self.libraries = Path(toolchain).resolve(), [Path(p).resolve() for p in libraries]
        self.seconds, self.memory = seconds, memory
        self.sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
        self.root = tempfile.TemporaryDirectory()  # becomes / inside: nothing but mount points
        for name in ["usr", "lib", "lib64", "bin", "lean", "in", "work", "proc", "sys", "dev", "run", "tmp", "etc", "root", "var", "var/tmp"] + [f"lib{i}" for i in range(len(self.libraries))]:
            Path(self.root.name, name).mkdir()
        os.chmod(self.root.name, 0o755)
        with tempfile.TemporaryDirectory() as tmp:  # interpreted, the walk over Mathlib's constants would take most of a minute
            os.chmod(tmp, 0o755)
            put(tmp, "verdict.lean", (HERE / "verdict.lean").read_bytes())
            code, self.verdict = self.run(tmp, "lean -R /in -c v.c /in/verdict.lean >&2 && leanc -O2 -o v v.c >&2 && cat v")
        if code or not self.verdict:
            raise RuntimeError("verdict.lean cannot be built")

    def run(self, folder, script, seconds=None):
        """Runs a shell script with `folder` as read-only /in and an empty /work. Returns (exit code, output)."""
        binds = [f"{self.toolchain}:/lean", f"{folder}:/in"] + [f"{p}:/lib{i}" for i, p in enumerate(self.libraries)]
        path = ":".join(["/in"] + [f"/lib{i}" for i in range(len(self.libraries))])
        props = ["DynamicUser=yes", "InaccessiblePaths=/tmp /var/tmp", "PrivateNetwork=yes", "PrivateDevices=yes", "PrivateIPC=yes", "PrivateMounts=yes",
                 "ProtectSystem=strict", "ProtectProc=invisible", "ProcSubset=pid", "ProtectKernelTunables=yes",
                 "ProtectControlGroups=yes", "RestrictNamespaces=yes", "RestrictAddressFamilies=AF_UNIX", "RestrictSUIDSGID=yes",
                 "SystemCallArchitectures=native", "SystemCallFilter=~@privileged @mount @debug @keyring",
                 "NoNewPrivileges=yes", "CapabilityBoundingSet=", "LimitCORE=0", f"LimitFSIZE={LIMIT}", "TasksMax=256",
                 f"MemoryMax={self.memory}", "MemorySwapMax=0", f"RuntimeMaxSec={seconds or self.seconds}",
                 f"RootDirectory={self.root.name}", "MountAPIVFS=yes", "TemporaryFileSystem=/work:size=512M,mode=1777",
                 "WorkingDirectory=/work", "BindReadOnlyPaths=/usr /lib -/lib64 /bin " + " ".join(binds)]
        command = self.sudo + ["systemd-run", "--quiet", "--wait", "--pipe", "--collect", "--service-type=exec"]
        for p in props:
            command += ["-p", p]
        for name, value in (("PATH", "/lean/bin:/usr/bin:/bin"), ("LEAN_PATH", path), ("HOME", "/work"), ("TMPDIR", "/work"), ("LEAN_NUM_THREADS", "2")):
            command.append(f"--setenv={name}={value}")
        with tempfile.TemporaryFile() as out:
            code = subprocess.run(command + ["/bin/sh", "-c", script], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL).returncode
            out.seek(0)
            return code, out.read(LIMIT + 1)

    def compile(self, source, folder, module):
        """Compiles `source` to folder/module.olean. Nothing the compiler prints is kept."""
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            put(tmp, module + ".lean", source.encode())
            code, out = self.run(tmp, f"cd /in && lean -R /in -o /work/o /in/{module}.lean >/dev/null 2>&1 && cat /work/o")
        if code or not out or len(out) > LIMIT:
            return False
        put(folder, module + ".olean", out)
        return True

    def check(self, reference, name, answer):
        """`reference`: the whole Lean file of the problem with `sorry` as proof of the theorem `name`. `answer`: the model's file."""
        if not re.fullmatch(r"[A-Za-z_][\w.']*", name):
            raise ValueError("unusual theorem name")
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            if not self.compile(reference, tmp, "Ref"):
                raise ValueError("the reference does not compile")
            if not answer.strip():
                return Result(False, "empty")
            if not self.compile(answer, tmp, "Cand"):
                return Result(False, "does not compile")
            put(tmp, "verdict", self.verdict)
            Path(tmp, "verdict").chmod(0o755)
            code, out = self.run(tmp, f"/in/verdict /in/Ref.olean Cand '{name}'")
            if code or not out.startswith((b"ok", b"no: ")):
                raise RuntimeError(f"the verdict program ended with code {code}")  # no memory or time: says nothing about the proof
            if out.strip() != b"ok":
                return Result(False, "axiom" if out.startswith(b"no: uses the axiom") else "other statement")
            code, _ = self.run(tmp, "leanchecker Cand")
            return Result(True, "proved") if code == 0 else Result(False, "kernel")
