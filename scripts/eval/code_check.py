"""Runs a Python program written by a model against the tests of its problem, in the sandbox of sandbox.py. The tests of HumanEval+ and
MBPP+ need numpy, installed system-wide.

The program and the tests share one process, as in other runners of these sets: this keeps the host safe from the program, but a program
that sets out to deceive its test could pass. Leaving early does not count as passing."""
import json
import os
import secrets
import tempfile

from eval.sandbox import Sandbox, put

# The tests see the helpers that the problem gives and the asked function, not the program's other names, which could hide their own.
DRIVER = """import json, os, sys, types
job = json.load(open("/in/job"))
done = os.dup(1)
os.dup2(2, 1)
module = sys.modules["answer"] = types.ModuleType("answer")
exec(compile(job["before"], "before", "exec"), module.__dict__)
names = dict(module.__dict__)
exec(compile(job["program"], "answer", "exec"), module.__dict__)
names[job["entry"]] = module.__dict__[job["entry"]]
exec(compile(job["tests"], "tests", "exec"), names)
if job["check"]:
    names["check"](names[job["entry"]])
os.write(done, job["token"].encode())
os._exit(0)
"""


class Runner(Sandbox):
    def __init__(self, seconds=60, memory="4G"):
        super().__init__({}, {"OPENBLAS_NUM_THREADS": "1"}, seconds, memory, 1 << 20)

    def ready(self):
        """Whether the tests can run at all: without numpy every program would fail."""
        return self.check({"before": "", "answer": "import numpy", "entry": "f", "check": False}, "f = 1") == "passed"

    def check(self, item, program):
        """How the program did: passed, failed, timeout, memory or crash. Never text of the program."""
        token = secrets.token_hex(16)
        job = {"before": item["before"], "program": program, "tests": item["answer"], "entry": item["entry"], "check": item["check"], "token": token}
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            put(tmp, "job", json.dumps(job).encode())
            put(tmp, "driver.py", DRIVER.encode())
            how, out = self.run(tmp, "python3 -I -B /in/driver.py 2>/dev/null")
        if how == "ok":
            return "passed" if out == token.encode() else "failed"
        return how
