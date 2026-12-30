import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from eval import run, suites

ITEMS = [{"id": f"s/{i}", "suite": "s", "group": f"question {i}", "kind": "number", "prompt": f"question {i}", "answer": str(i)} for i in range(400)]


class Rules(unittest.TestCase):
    def test_number(self):
        for text, want in (("1,234.50", 1234.5), ("1 234,5", 1234.5), ("\\$18", 18), ("12,5 €", 12.5), ("72.0", 72), ("-3", -3), ("1,000,000", 1000000),
                           ("5 km/h", 5), ("18\\text{ dollars}", 18), ("3 to 4", None), ("", None), ("x", None), ("1.2.3", None)):
            got = suites.number(text)
            self.assertEqual(None if got is None else float(got), want, text)

    def test_boxed(self):
        self.assertEqual(suites.boxed("\\boxed{1} then \\boxed{\\frac{1}{2}}."), "\\frac{1}{2}")
        self.assertIsNone(suites.boxed("the answer is 3"))
        self.assertIsNone(suites.boxed("\\boxed{\\frac{1}{2}"))

    def test_right(self):
        def r(kind, answer, text):
            return suites.right({"kind": kind, "answer": answer}, f"so \\boxed{{{text}}}")
        for a, b in (("\\frac{1}{2}", "\\dfrac12"), ("\\frac{1}{2}", "0.5"), ("90^\\circ", "90"), ("x=5", "5"), ("\\text{Evelyn}", "Evelyn"),
                     ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"), ("10,080", "10080")):
            self.assertIs(r("math", a, b), True, (a, b))
        for a, b in (("\\frac{1}{2}", "\\frac{1}{3}"), ("(1,2)", "(2,1)"), ("5", "-5"), ("1,2", "12")):
            self.assertIs(r("math", a, b), False, (a, b))
        self.assertIs(r("choice", "B", "B"), True)
        self.assertIs(r("choice", "B", "(B)"), True)
        self.assertIs(r("choice", "B", "\\text{B}"), True)
        self.assertIs(r("choice", "B", "C. Blue"), False)
        self.assertIsNone(r("choice", "B", "Blue"))
        self.assertIsNone(suites.right({"kind": "choice", "answer": "B"}, "B"))

    def test_lean(self):
        text, name = suites.lean_reference("theorem a.b' (x : Nat) : x = x := by")
        self.assertEqual((text, name), ("import Mathlib\ntheorem a.b' (x : Nat) : x = x := by sorry\n", "a.b'"))
        self.assertEqual(suites.lean_reference(text)[0], text)
        self.assertEqual(suites.lean_file("```lean\nold\n```\n```lean4\nnew\n```\n```python\nx\n```"), "new\n")
        self.assertIsNone(suites.lean_file("```lean\nnot closed"))


class Model(BaseHTTPRequestHandler):
    """Answers question i: 0 right, 1 wrong, 2 without a box, 3 empty, 4 cut off with the right answer in the text, 5 no JSON, 6 status 500."""
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        n = int(body["messages"][0]["content"].split()[1])
        k = n % 7 if body["model"] == "a" else 0
        text = {1: "\\boxed{-1}", 2: str(n), 3: " "}.get(k, f"\\boxed{{{n}}}")
        reply = {"model": body["model"], "usage": {"completion_tokens": 10}, "choices": [{"message": {"content": text}, "finish_reason": "length" if k == 4 else "stop"}]}
        self.send_response(500 if k == 6 else 200)
        self.end_headers()
        self.wfile.write(b"?" if k == 5 else json.dumps(reply).encode())

    def log_message(self, *a):
        pass


class Run(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        self.server.bodies = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close), self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patch = mock.patch.object(suites, "items", lambda data, name: iter(ITEMS))
        patch.start(), self.addCleanup(patch.stop)

    def ask(self, model, **k):
        a = SimpleNamespace(**{"url": f"http://127.0.0.1:{self.server.server_port}", "model": model, "suites": "s", "set": "heldout", "count": 70, "seed": 1, "data": None,
                               "max_tokens": 99, "temperature": 0.0, "effort": "low", "parallel": 4, "timeout": 5, "toolchain": None, "libraries": None,
                               "out": str(self.folder / model)} | k)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.run(a)
        return a.out, out.getvalue()

    def test_states(self):
        path, text = self.ask("a")
        head, lines = run.load(path)
        want = ("right", "wrong", "no answer", "empty", "cut off", "error", "error")
        self.assertEqual([x["state"] for x in lines], [want[int(x["id"][2:]) % 7] for x in lines])
        self.assertEqual({x["state"] for x in lines}, set(want))
        self.assertEqual(Path(path).stat().st_mode & 0o077, 0)
        self.assertNotIn("question", text)  # totals only
        self.assertNotIn("boxed", text)
        for b in self.server.bodies:
            self.assertEqual({k: v for k, v in b.items() if k != "messages"}, head["settings"])
        self.assertRaises(FileExistsError, self.ask, "a")  # a run is never overwritten

    def test_compare(self):
        a, b = self.ask("a")[0], self.ask("b")[0]
        self.assertEqual([x["id"] for x in run.load(a)[1]], [x["id"] for x in run.load(b)[1]])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.report([a, b])
        solved = sum(x["state"] == "right" for x in run.load(a)[1])
        self.assertIn(f"only first 0, only second {70 - solved}", out.getvalue())
        for name, change in (("c", {"seed": 2}), ("d", {"max_tokens": 98}), ("e", {"parallel": 2})):
            other = self.ask(name, **change)[0]
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                run.report([a, other])

    def test_choose(self):
        sets = {s: {i["id"] for i in run.choose(None, ["s"], s, 1000, 1)} for s in ("calibration", "validation", "heldout")}
        self.assertEqual(sum(map(len, sets.values())), len(set.union(*sets.values())))
        few, many = (run.choose(None, ["s"], "heldout", n, 1) for n in (10, 50))
        self.assertEqual(few, many[:10])
        self.assertNotEqual(few, run.choose(None, ["s"], "heldout", 10, 2))
        with mock.patch.object(suites, "items", lambda data, name: iter(ITEMS + [i | {"id": "again" + i["id"]} for i in ITEMS])):
            self.assertEqual(len(run.choose(None, ["s"], "heldout", 1000, 1)), len(sets["heldout"]))


if __name__ == "__main__":
    unittest.main()
