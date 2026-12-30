"""Inside the sandbox: runs /in/program once for each input file /in/0, /in/1, ... and prints how that went and what it wrote, as JSON.
With a method's name the program is a class `Solution`, the input has one JSON value per line, and the output is the result as JSON.
The right outputs are not here, so a program can neither read them nor report a pass."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

# The names that the program may use without importing them, as in the official runner, which takes them from LeetCode.
START = """import sys
from string import *; from re import *; from datetime import *; from collections import *; from heapq import *; from bisect import *; from copy import *
from math import *; from random import *; from statistics import *; from itertools import *; from functools import *; from operator import *; from io import *
from sys import *; from json import *; from builtins import *; from typing import *
import string, re, datetime, collections, heapq, bisect, copy, math, random, statistics, itertools, functools, operator, io, sys, json
sys.setrecursionlimit(50000)
sys.argv = ["program"]
"""
WHOLE = START + 'exec(compile(open("/in/program", encoding="utf-8").read(), "program", "exec"))\n'
METHOD = """import json as _json, os as _os, sys as _sys
_name, _out = _sys.argv[1], _os.dup(1)
_os.dup2(2, 1)
_input = [_json.loads(_line) for _line in _sys.stdin.read().split("\\n")]
""" + WHOLE + """_result = _json.dumps(getattr(Solution(), _name)(*_input))
with open(_out, "w") as _f:
    _f.write(_result)
"""


def clear():
    """Empties the folders that a program can write to, so that the next test starts like the first. False if something stays."""
    for folder in map(Path, ("/work", "/dev/shm")):
        for x in folder.iterdir():
            shutil.rmtree(x, ignore_errors=True) if x.is_dir() and not x.is_symlink() else x.unlink(missing_ok=True)
    return not any(os.listdir(f) for f in ("/work", "/dev/shm"))


def main(count, seconds, limit, method):
    outputs, total = [], 0
    for k in range(count):
        with open(f"/in/{k}", "rb") as given, tempfile.TemporaryFile() as out:
            p = subprocess.Popen([sys.executable, "-s", "-P", "-B", "-c", METHOD if method else WHOLE, method], stdin=given, stdout=out, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                code = p.wait(seconds)
            except subprocess.TimeoutExpired:
                return {"how": "timeout"}
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)  # also what it left behind
                except ProcessLookupError:
                    pass
                p.wait()
            total += out.seek(0, 2)
            if code or total > limit or not clear():
                return {"how": "failed" if code >= 0 else "crash"}
            out.seek(0)
            outputs.append(out.read().decode(errors="replace"))
    return {"how": "ok", "outputs": outputs}


if __name__ == "__main__":
    job = json.loads(Path("/in/job").read_text())
    print(json.dumps(main(job["count"], job["seconds"], job["limit"], job["method"])))
