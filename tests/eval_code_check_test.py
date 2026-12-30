"""Needs Linux with systemd, and root or sudo."""
import os
import tempfile
import unittest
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


class CodeCheck(unittest.TestCase):
    def test_cases(self):
        runner = code_check.Runner(seconds=10, memory="512M")
        with ThreadPoolExecutor(6) as pool:
            for name, how in zip(CASES, pool.map(lambda c: runner.check(ITEM, c[0]), CASES.values()), strict=True):
                with self.subTest(name):
                    self.assertEqual(how, CASES[name][1])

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
        for text in ("def f(x): return 1", "```python\ndef ff(x): return 1\n```", "```python\ndef f(x): return 1", "```lean\ndef f(x) = 1\n```", "```python\nf == 1\n```"):
            self.assertIsNone(suites.program(text, "f"), text)


if __name__ == "__main__":
    unittest.main()
