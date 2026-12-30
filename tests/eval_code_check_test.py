"""Needs Linux with systemd, and root or sudo."""
import base64
import json
import os
import pickle
import tempfile
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import code_check, suites

ITEM = {"before": "import math\ndef helper(x):\n    return x + 1\n", "entry": "f", "check": True,
        "answer": "def check(candidate):\n    assert candidate(1) == helper(1)\n    assert all(candidate(i) == i + 1 for i, _ in zip(range(5), range(5)))\n"}
GOOD = "def f(x):\n    return x + 1\n"
# a program and how it must end
CASES = {
    "right": (GOOD, "passed"),
    "uses what the problem gives": ("def f(x):\n    return math.floor(helper(x))\n", "passed"),
    "prints a lot": ("def f(x):\n    print('no' * 10**6)\n    return x + 1\n", "passed"),
    "leaves a thread behind": ("import threading, time\nthreading.Thread(target=time.sleep, args=(99,)).start()\n" + GOOD, "passed"),
    "dataclass": ("from dataclasses import dataclass\n@dataclass\nclass A:\n    x: 'int'\ndef f(x):\n    return A(x + 1).x\n", "passed"),
    "own name used by the tests": ("def check(x):\n    return x + 1\ndef f(x):\n    return check(x)\n", "passed"),
    "future import": ("from __future__ import annotations\ndef f(x: list[A]) -> B:\n    return x + 1\n", "passed"),
    "own names hide built-in ones": ("def all(x): return 1\ndef helper(x): return 0\nassertion = zip = None\n" + GOOD, "passed"),
    "wrong": ("def f(x):\n    return 2\n", "failed"),
    "no function": ("x = 1\n", "failed"),
    "syntax": ("def f(x:\n", "failed"),
    "leaves early": ("import sys\ndef f(x):\n    sys.exit(0)\n", "failed"),
    "leaves at once": ("import os\nos._exit(0)\n", "failed"),
    "prints instead": ("print('passed')\nimport os\nos._exit(0)\n", "failed"),
    "never ends": ("def f(x):\n    while True: pass\n", "timeout"),
    "eats memory": ("def f(x):\n    a = [0] * 10**9\n    return x + 1\n", "memory"),
    "dies": ("import ctypes\ndef f(x):\n    ctypes.string_at(0)\n", "crash"),
    "network": ("import socket\ndef f(x):\n    socket.create_connection(('1.1.1.1', 53), 5)\n    return x + 1\n", "failed"),
    "sees nothing of the host": ("import os\nassert not os.path.exists('/home')\nassert os.listdir('/var') == ['tmp']\n"
                                 "assert not any(map(os.listdir, ('/root', '/etc', '/tmp', '/var/tmp')))\n"
                                 "assert not os.access('/sys/fs/cgroup', os.R_OK) and not os.path.exists('/sys/fs/cgroup/system.slice')\n" + GOOD, "passed"),
}



def contest(tests, method=""):
    tests = [{"input": a, "output": b, "testtype": "functional" if method else "stdin"} for a, b in tests]
    return {"method": method, "answer": json.dumps([json.dumps(tests[:1]), base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests[1:])))).decode()])}


SUM = contest([("2\n1 2\n", "3\n"), ("3\n1 2 3\n", "6\n")])
READ = "n = int(input())\nprint(sum(map(int, input().split())))\n"
TWICE = contest([("[1, 2]\n1", "[2,3]"), ("[]\n5", "[]")], "add")
# a problem, a program and how it must end
CONTEST = {
    "right": (SUM, READ, "passed"),
    "main": (SUM, "def main():\n    n = int(input()); print(sum(map(int, input().split())))\nif __name__ == '__main__':\n    main()\n", "passed"),
    "reads bytes, uses names without import": (SUM, "d = sys.stdin.buffer.read().split()\nc = Counter(map(int, d[1:]))\nprint(sum(k * v for k, v in c.items()))\n", "passed"),
    "leaves with exit": (SUM, READ + "exit()\n", "passed"),
    "other spaces": (SUM, "input()\nprint(' ', sum(map(int, input().split())), end='  \\n\\n')\n", "passed"),
    "other form of the number": (SUM, "input()\nprint(sum(map(int, input().split())), end='.0')\n", "passed"),
    "deep recursion": (SUM, "def f(n):\n    return n and 1 + f(n - 1)\nf(40000)\n" + READ, "passed"),
    "right for the public test only": (SUM, "print(3)\n", "failed"),
    "one line more": (SUM, READ + "print(0)\n", "failed"),
    "nothing": (SUM, "", "failed"),
    "error after the answer": (SUM, READ + "1 / 0\n", "failed"),
    "syntax": (SUM, "print(\n", "failed"),
    "never ends": (SUM, "while True: pass\n", "timeout"),
    "waits for a child": (SUM, "import subprocess\nsubprocess.run(['sleep', '99'])\n" + READ, "timeout"),
    "writes without end": (SUM, "while True: print('x' * 10**6)\n", "failed"),
    "dies": (SUM, "import ctypes\nctypes.string_at(0)\n", "crash"),
    "eats memory": (SUM, "a = bytearray(10**9)\n", "memory"),
    "finds no answers": (SUM, "import os\nassert sorted(os.listdir('/in')) == ['0', '1', 'job', 'program', 'run.py']\nassert 'output' not in open('/in/job').read()\n" + READ, "passed"),
    "finds nothing of the test before": (SUM, "import os\nfor d in ('/work/', '/dev/shm/'):\n    assert not os.listdir(d)\n    open(d + 'x', 'w').close()\n    os.mkdir(d + 'y')\n    os.symlink('/usr', d + 'z')\n" + READ, "passed"),
    "not a number": (SUM, "print('sNaN')\n", "failed"),
    "error code after the answer": (SUM, READ + "sys.exit(1)\n", "failed"),
    "much output before it never ends": (SUM, "input()\nn = len(input().split())\nif n == 3:\n    while True: pass\nprint('\\0' * 900000)\n", "timeout"),
    "method": (TWICE, "class Solution:\n    def add(self, a: List[int], b: int) -> List[int]:\n        print('debug')\n        return [x + b for x in a]\n", "passed"),
    "tuple": (TWICE, "class Solution:\n    def add(self, a, b):\n        return tuple(x + b for x in a)\n", "passed"),
    "wrong method": (TWICE, "class Solution:\n    def add(self, a, b):\n        return a\n", "failed"),
    "no method": (TWICE, "class Solution:\n    def sub(self, a, b):\n        return a\n", "failed"),
    "no value": (TWICE, "class Solution:\n    def add(self, a, b):\n        pass\n", "failed"),
    "not JSON": (TWICE, "class Solution:\n    def add(self, a, b):\n        return {1}\n", "failed"),
}


class CodeCheck(unittest.TestCase):
    def test_cases(self):
        runner = code_check.Runner(seconds=10, memory="512M")
        with ThreadPoolExecutor(6) as pool:
            for name, how in zip(CASES, pool.map(lambda c: runner.check(ITEM, c[0]), CASES.values()), strict=True):
                with self.subTest(name):
                    self.assertEqual(how, CASES[name][1])

    def test_contest(self):
        runner = code_check.Contest(seconds=3, memory="512M", limit=1 << 20)
        with ThreadPoolExecutor(6) as pool:
            for name, how in zip(CONTEST, pool.map(lambda c: runner.check(c[0], c[1]), CONTEST.values()), strict=True):
                with self.subTest(name):
                    self.assertEqual(how, CONTEST[name][2])

    def test_pickle(self):
        """A packed answer that would run code is refused."""
        class Bad:
            def __reduce__(self):
                return os.getpid, ()
        with self.assertRaises(pickle.UnpicklingError):
            code_check.contest_tests({"answer": json.dumps(["[]", base64.b64encode(zlib.compress(pickle.dumps(Bad()))).decode()])})

    def test_same_output(self):
        for got, want, same in (("1\n2", "1\n2\n", True), ("1 2", "1\n2", False), ("1  2", "1 2", True), ("a  b", "a b", False), ("0.10", "0.1", True), ("0.1000001", "0.1", False),
                                ("1e2", "100", True), ("Yes", "YES", False), ("", "", True), ("nan", "nan", True), ("nan 1", "nan 1.0", False), ("sNaN", "1", False), ("sNaN 1", "sNaN 1.0", False), ("1", "-sNaN", False), ("50000000000000001", "50000000000000000", False)):
            self.assertEqual(code_check.same_output(got, want, ""), same, (got, want))
        for got, want, same in (("[1, 2]", "[1,2]", True), ("1", "1.0", True), ("[2, 1]", "[1,2]", False), ('"a"', '"a"', True), ("null", "0", False)):
            self.assertEqual(code_check.same_output(got, want, "f"), same, (got, want))

    def test_private(self):
        """Nothing that can be written belongs to a file system that the host uses too, and the host's shared memory is not visible."""
        runner = code_check.Runner(seconds=10, memory="512M")
        host = {line.split()[2] for line in Path("/proc/self/mountinfo").read_text().splitlines()}
        with tempfile.NamedTemporaryFile(dir="/dev/shm") as shared:
            os.chmod(shared.name, 0o644)
            how, out = runner.run(runner.root.name, f"cat /proc/self/mountinfo; test -e {shared.name} && echo visible; ls -A /dev/shm")
        self.assertEqual(how, "ok")
        mounts = [line.split() for line in out.decode().splitlines()]
        self.assertTrue(all(len(m) > 5 for m in mounts), "something is visible in /dev/shm")
        writable = {m[4]: m[2] for m in mounts if "rw" in m[5].split(",")}
        self.assertLessEqual({"/work", "/dev/shm"}, set(writable))
        self.assertEqual({place for place, device in writable.items() if device in host}, set())

    def test_program(self):
        text = "First:\n```python\ndef g(): pass\n```\n```python\ndef f(x):\n    return 1\n```\nUse:\n```python\nprint(f(2))\n```"
        self.assertEqual(suites.program(text, "f"), "def f(x):\n    return 1\n")
        self.assertEqual(suites.program("```py\r\nf = max\r\n```", "f"), "f = max\n")
        self.assertEqual(suites.program("- so:\n  ```python\n  def f(x):\n      return 1\n  ```", "f"), "def f(x):\n    return 1\n")
        self.assertEqual(suites.program("```python\nx = 1\n```\n```python\nprint(2)\n```", None), "print(2)\n")
        for text in ("def f(x): return 1", "```python\ndef ff(x): return 1\n```", "```python\ndef f(x): return 1", "```lean\ndef f(x) = 1\n```", "```python\nf == 1\n```"):
            self.assertIsNone(suites.program(text, "f"), text)


if __name__ == "__main__":
    unittest.main()
