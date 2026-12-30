"""Runs a Python program written by a model against the tests of its problem, in the sandbox of sandbox.py.

Runner: HumanEval+ and MBPP+. Their tests need numpy, installed system-wide. The program and the tests share one process, as in other runners of these sets: this keeps the host safe from the program, but a program
that sets out to deceive its test could pass. Leaving early does not count as passing.

Contest: LiveCodeBench. The program runs once per test, and what it wrote is compared outside of the sandbox."""
import base64
import io
import json
import os
import pickle
import secrets
import tempfile
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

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


class Plain(pickle.Unpickler):
    """Reads strings and other plain values. A pickle could otherwise run any code."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError("not a plain value")


def contest_tests(item):
    """The inputs and right outputs of a problem: the public ones, then the others, which are published as a packed pickle of JSON."""
    public, packed = json.loads(item["answer"])
    hidden = Plain(io.BytesIO(zlib.decompress(base64.b64decode(packed)))).load()
    return [(t["input"], t["output"]) for t in json.loads(public) + json.loads(hidden)]


def numbers(line):
    """The numbers of a line, or None if it holds anything else. A signalling NaN is none: comparing it is an error."""
    try:
        values = [Decimal(x) for x in line.split()]
    except InvalidOperation:
        return None
    return None if any(x.is_snan() for x in values) else values


def same_output(got, want, method):
    """The rule of the official runner: equal JSON values for a method, otherwise equal lines without the spaces around them, or lines of equal
    numbers. There is no tolerance for rounding."""
    if method:
        return json.loads(got) == json.loads(want)
    got, want = ([line.strip() for line in x.strip().split("\n")] for x in (got, want))
    return len(got) == len(want) and all(a == b or (n := numbers(a)) is not None and n == numbers(b) for a, b in zip(got, want))


class Contest(Sandbox):
    def __init__(self, seconds=6, total=300, memory="4G", limit=64 << 20):
        """`seconds` for one test, as in the official runner; `total` for all tests of a problem; `limit`: bytes of all outputs."""
        super().__init__({}, {"OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}, total, memory, 2 * limit)
        self.each, self.most = seconds, limit

    def check(self, item, program):
        """How the program did: passed, failed, timeout, memory or crash. Never text of the program."""
        tests = contest_tests(item)
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            for k, (given, _) in enumerate(tests):
                put(tmp, str(k), given.encode())
            put(tmp, "program", program.encode(errors="replace"))
            put(tmp, "job", json.dumps({"count": len(tests), "seconds": self.each, "limit": self.most, "method": item["method"]}).encode())
            put(tmp, "run.py", Path(__file__).with_name("contest_run.py").read_bytes())
            how, out = self.run(tmp, "python3 -s -P -B /in/run.py 2>/dev/null")
        if how != "ok":
            return how
        try:
            said = json.loads(out)
            if said["how"] in ("failed", "timeout", "crash"):
                return said["how"]
            good = all(same_output(got, want, item["method"]) for got, (_, want) in zip(said["outputs"], tests, strict=True))
        except (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, RecursionError):  # the program can write anything, also in the place of the runner
            return "failed"
        return "passed" if good else "failed"
