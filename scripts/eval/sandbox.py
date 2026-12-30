"""Runs a command on untrusted code in a transient systemd unit with a throwaway user, no network, no view of the host's files except
/usr, nor of its processes and services, and limits on time, memory and processes. The rest of /sys, such as the hardware listing, stays
readable. Needs Linux with systemd, and root or sudo."""
import os
import secrets
import subprocess
import tempfile
from pathlib import Path


def put(folder, name, data, mode=0o644):
    path = Path(folder, name)
    path.write_bytes(data)
    path.chmod(mode)  # the throwaway user reads it


class Sandbox:
    def __init__(self, binds, env, seconds, memory, limit):
        """`binds`: directories to show read-only, by their name inside, world-readable; `env`: variables; `limit`: bytes of output that
        are read, and half of the size a file may have."""
        self.binds, self.env, self.seconds, self.memory, self.limit = binds, env, seconds, memory, limit
        self.sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
        self.root = tempfile.TemporaryDirectory()  # becomes / inside: nothing but mount points
        for name in ["usr", "lib", "lib64", "bin", "in", "work", "proc", "sys", "dev", "run", "tmp", "etc", "root", "var", "var/tmp"] + [b.strip("/") for b in binds]:
            Path(self.root.name, name).mkdir()
            os.chmod(Path(self.root.name, name), 0o755)  # the same view of the empty folders under every umask
        os.chmod(self.root.name, 0o755)

    def run(self, folder, script):
        """Runs a shell command with `folder` as read-only /in, and an empty /work. Returns how it ended (ok, failed, timeout,
        memory, crash) and its output. How it ended comes from systemd, where the command cannot change it."""
        binds = [f"{folder}:/in"] + [f"{host}:{inside}" for inside, host in self.binds.items()]
        # /tmp and /var/tmp: DynamicUser would otherwise put writable folders of the host's disk there. /dev/shm: PrivateDevices and PrivateIPC
        # leave the host's in place.
        # LimitCORE=1: with 0 Linux still starts the host's crash reporter, outside of the sandbox and for one crash at a time
        props = ["DynamicUser=yes", "InaccessiblePaths=/tmp /var/tmp -+/dev/pts -+/dev/hugepages -+/sys/fs/cgroup", "PrivateNetwork=yes", "PrivateDevices=yes", "PrivateIPC=yes",
                 "PrivateMounts=yes", "ProtectSystem=strict", "ProtectProc=invisible", "ProcSubset=pid", "ProtectKernelTunables=yes",
                 "ProtectControlGroups=yes", "RestrictNamespaces=yes", "RestrictAddressFamilies=AF_UNIX", "RestrictSUIDSGID=yes",
                 "SystemCallArchitectures=native", "SystemCallFilter=~@privileged @mount @debug @keyring",
                 "NoNewPrivileges=yes", "CapabilityBoundingSet=", "LimitCORE=1", "LimitMSGQUEUE=0", f"LimitFSIZE={2 * self.limit}", "TasksMax=256", "CPUQuota=200%",
                 f"MemoryMax={self.memory}", "MemorySwapMax=0", "OOMPolicy=kill", f"RuntimeMaxSec={self.seconds}", "TimeoutStopSec=2",
                 f"RootDirectory={self.root.name}", "MountAPIVFS=yes", "TemporaryFileSystem=/work:size=512M,mode=1777 /dev/shm:size=64M,mode=1777",
                 "WorkingDirectory=/work", "BindReadOnlyPaths=/usr /lib -/lib64 /bin " + " ".join(binds)]
        unit = f"eval-check-{secrets.token_hex(8)}.service"
        command = self.sudo + ["systemd-run", "--quiet", "--wait", "--pipe", "--expand-environment=no", f"--unit={unit}", "--service-type=exec"]
        for p in props:
            command += ["-p", p]
        for name, value in ({"PATH": "/usr/bin:/bin", "HOME": "/work", "TMPDIR": "/work"} | self.env).items():
            command.append(f"--setenv={name}={value}")
        with tempfile.TemporaryFile() as out:
            # 3 and 4 are the only exit codes of a command that ran and failed; systemd uses others when it cannot start one
            shell = f"({script}\n)\ns=$?; [ $s = 0 ] && exit 0; [ $s -gt 128 ] && [ $s -le 192 ] && exit 4; exit 3"
            code = subprocess.run(command + ["/bin/sh", "-c", shell], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL).returncode
            out.seek(0)
            data = out.read(self.limit + 1)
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
