import contextlib
import io
import json
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from eval import judge, lean_check, run, stats, suites

ITEMS = [{"id": f"s/{i}", "suite": "s", "group": f"question {i}", "kind": "number", "prompt": f"question {i}", "answer": str(i)} for i in range(400)]


class Rules(unittest.TestCase):
    def test_readings(self):
        for text, want in (("1 234,5", [1234.5]), ("\\$18", [18]), ("12,5 €", [12.5]), ("72.0", [72]), ("-3", [-3]), ("1,000,000", [1000000]), ("0,125", [0.125]),
                           ("1,234", [1.234, 1234]), ("1.234", [1.234, 1234]), ("1,234.50", [1234.5]), ("1.234,567", [1234.567]), ("5 km/h", [5]), (".5", [0.5]),
                           ("18\\text{ dollars}", [18]), ("\\text{18}", [18]), ("18 mètres", [18]), ("18 m³", [18]), ("£18", [18]), ("USD 18", [18]), ("1/2", [0.5]),
                           ("\\frac{1}{2}", [0.5]), ("x = 18", [18]), ("\\$1{,}200", [1.2, 1200]), ("3 to 4", []), ("", []), ("x", []), ("1.2.3", []), ("1, 2, 3", []),
                           ("12 3", []), ("1,234,56", []), ("18\\text{ or }20", []), ("5 million", []), ("5 Million", []), ("5 Cents", [5]), ("50\\text{ pour cent}", [50]), ("18\\text{ m}^2", [18]), ("5 dollars and 5 cents", []), ("1/0", [])):
            self.assertEqual(sorted(map(float, suites.readings(text))), want, text)

    def test_boxed(self):
        self.assertEqual(suites.boxed("\\boxed{1} then \\boxed{\\frac{1}{2}}."), "\\frac{1}{2}")
        self.assertIsNone(suites.boxed("the answer is 3"))
        self.assertIsNone(suites.boxed("\\boxed{\\frac{1}{2}"))

    def test_right(self):
        def r(kind, answer, text):
            return suites.right({"kind": kind, "answer": answer}, f"so \\boxed{{{text}}}")
        for a, b in (("\\frac{1}{2}", "\\dfrac12"), ("\\frac{1}{2}", "0.5"), ("90^\\circ", "90"), ("x=5", "5"), ("\\text{Evelyn}", "Evelyn"), ("+5", "5"),
                     ("\\left( 3, \\frac{\\pi}{2} \\right)", "\\bigl(3,\\frac{\\pi}{2}\\bigr)"), ("10,080", "10080"), ("-\\frac{1}{2}", "\\frac{-1}{2}"), ("1,234.5", "1234.5"),
                     ("\\frac{270}7\\text{ degrees}", "\\frac{270}{7}^\\circ"), ("\\sqrt 2", "\\sqrt{2}"), ("1, \\quad 2", "2,1"), ("\\{2, 1\\}", "\\{1,2\\}"),
                     ("x \\in [1,2]", "[1,2]"), ("x = 1, -2", "1,-2"), ("x = 1, x = -2", "-2, 1"), ("x = 1, \\quad x = 2", "1, 2"), ("\\displaystyle x = 5", "5"), ("x = \\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}", "\\begin{pmatrix}1\\\\2\\end{pmatrix}"), ("x = 58,500", "58,500"), ("x^{2}", "x^2"), ("4210_{5}", "4210_5"),
                     ("\\frac{-\\sqrt{3}}{2}", "-\\frac{\\sqrt{3}}{2}"), ("East", "\\text{east}"), ("5\\text{ cm}^2", "5"), ("10\\%", "10")):
            self.assertIs(r("math", a, b), True, (a, b))
            self.assertIs(r("math", b, a), True, (b, a))
        for a, b in (("\\frac{1}{2}", "\\frac{1}{3}"), ("(1,2)", "(2,1)"), ("5", "-5"), ("1,2", "12"), ("a \\rightarrow b", "a \\leftarrow b"), ("y = 2x", "x = 2x"),
                     ("[1,2]", "(1,2)"), ("x^2", "x^3"), ("\\frac{-1+x}{2}", "-\\frac{1+x}{2}"), ("2\\frac{-1}{2}", "2-\\frac{1}{2}"),
                     ("\\frac{-1\\pm x}{2}", "-\\frac{1\\pm x}{2}"), ("x = 1, y = 2", "1, 2"), ("AB", "ab"), ("10\\text{ AM}", "10\\text{ PM}"), ("5", "5\\mathrm{i}"), ("\\sqrt[3]{2}", "\\sqrt{2}")):
            self.assertIs(r("math", a, b), False, (a, b))
        for text in ("B", "(B)", "\\text{B}", "b", "B.", "B) Blue", "(B) Blue", "B - Blue", "\\mathbf{B}", "Option B", "B: x", "\\textbf{(B) }5", "Réponse B"):
            self.assertIs(r("choice", "B", text), True, text)
        self.assertIs(r("choice", "B", "C. Blue"), False)
        for text in ("Blue", "A.D. 1066", "A dog", "K", "(B) or (C)", "(B) \\text{ ou } (C)", "(B) OR (C)", "A, B", "A. or B.", ""):
            self.assertIsNone(r("choice", "A", text), text)
        self.assertIsNone(r("math", "5", ""))
        self.assertIsNone(suites.right({"kind": "choice", "answer": "B"}, "B"))
        for answer, text, want in (("1234", "1.234", True), ("1,234", "1,234", True), ("10", "10,000", False), ("10", "10.000", False), ("10,000", "10", False),
                                   ("10,000", "10.000", True), ("-10,000", "-10,000", True), ("1.234", "1,234", True)):
            self.assertIs(r("number", answer, text), want, (answer, text))
        for kind in ("number", "math", "choice"):
            self.assertIsNone(r(kind, "5", "9" * 5000))  # more digits than Python reads
        self.assertIs(r("number", "125", "0,125"), False)

    def test_lean(self):
        text, name = suites.lean_reference("theorem a.b' (x : Nat) : x = x := by")
        self.assertEqual((text, name), ("import Mathlib\ntheorem a.b' (x : Nat) : x = x := by sorry\n", "a.b'"))
        self.assertEqual(suites.lean_reference(text)[0], text)
        self.assertEqual(suites.lean_file("```lean\nold\n```\n```lean4\nnew\n```\n```python\nx\n```"), "new\n")
        self.assertIsNone(suites.lean_file("```lean\nnot closed"))
        self.assertEqual(suites.lean_file("```Lean\r\nx\r\n```"), "x\n")
        self.assertEqual(suites.lean_reference("theorem foo(x : Nat) : x = x := by sorry")[1], "foo")
        self.assertEqual(suites.lean_today("∑ k in s, ∏ i₁ in (range k), f ∧ ∫ x in a..b, g = let y := 1 in y"), "∑ k ∈ s, ∏ i₁ ∈ (range k), f ∧ ∫ x in a..b, g = let y := 1 in y")
        self.assertRaises(ValueError, suites.lean_reference, "namespace A\ntheorem b : 1 = 1 := by sorry\nend A")

    def test_translation(self):
        """French items are split by the text of their English originals."""
        files = {"gsm8k": [{"question": f"e{i}", "answer": f"#### {i}"} for i in range(9)], "mgsm_fr": [{"question": f"f{i}", "answer_number": i} for i in range(5)],
                 "global_mmlu_en": [{"sample_id": f"k{i}", "question": f"e{i}"} for i in (2, 1, 0)],
                 "global_mmlu_fr": [{"sample_id": f"k{i}", "question": f"f{i}", "answer": "A"} | {f"option_{x}": x for x in "abcd"} for i in range(3)]}
        with mock.patch.object(suites, "rows", lambda folder, name: files[name]):
            for name in ("mgsm_fr", "global_mmlu_fr"):
                got = list(suites.items(None, name))
                self.assertEqual([i["group"] for i in got], [f"e{i}" for i in range(len(got))])
                self.assertIn("f1", got[1]["prompt"])
            files["mgsm_fr"].reverse()
            self.assertRaises(ValueError, lambda: list(suites.items(None, "mgsm_fr")))


BAD = {"5": b"?", "6": None, "7": {"finish_reason": None}, "8": {"message": None}, "9": {"message": {"content": ["x"]}}, "10": {"usage": {"completion_tokens": None}}, "11": {"choices": []}}


class Model(BaseHTTPRequestHandler):
    """Answers question i by i modulo 13: 0 right, 1 wrong, 2 without a box, 3 empty, 4 cut off with the right answer in the text, then replies
    that are broken in different ways, 12 no HTTP at all. Model `b` is always right."""
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        n = int(body["messages"][0]["content"].split()[1])
        k = n % 13 if body["model"] == "a" else 0
        text = {1: "\\boxed{-1}", 2: str(n), 3: " "}.get(k, f"\\boxed{{{n}}}")
        choice = {"message": {"content": text}, "finish_reason": "length" if k == 4 else "stop"}
        reply = {"model": self.server.name or body["model"], "usage": {"completion_tokens": 10}, "choices": [choice]}
        bad = BAD.get(str(k))
        if isinstance(bad, dict):
            reply.update({x: y for x, y in bad.items() if x in reply})
            choice.update({x: y for x, y in bad.items() if x in choice})
        if k == 12:
            self.wfile.write(b"NOT HTTP\r\n\r\n")
            return
        self.send_response(500 if k == 6 else 200)
        self.end_headers()
        self.wfile.write(b"?" if k == 5 else json.dumps(reply).encode())

    def log_message(self, *a):
        pass


class Run(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        self.server.bodies, self.server.name = [], None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close), self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patch = mock.patch.object(suites, "items", lambda data, name: iter(ITEMS))
        patch.start(), self.addCleanup(patch.stop)

    def ask(self, model, **k):
        a = SimpleNamespace(**{"url": f"http://127.0.0.1:{self.server.server_port}", "model": model, "suites": "s", "set": "heldout", "count": 70, "seed": 1, "data": None,
                               "max_tokens": 99, "temperature": 0.0, "effort": "low", "think": None, "parallel": 4, "timeout": 5, "toolchain": None, "libraries": None, "resume": False,
                               "out": str(self.folder / model)} | k)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.run(a)
        return a.out, out.getvalue()

    def test_states(self):
        path, text = self.ask("a", count=150)
        head, lines, _ = run.load(path)
        want = ("right", "wrong", "no answer", "empty", "cut off") + ("error",) * 8
        self.assertEqual([x["state"] for x in lines], [want[int(x["id"][2:]) % 13] for x in lines])
        self.assertEqual({int(x["id"][2:]) % 13 for x in lines}, set(range(13)))
        self.assertEqual(Path(path).stat().st_mode & 0o077, 0)
        self.assertNotIn("question", text)  # totals only
        self.assertNotIn("boxed", text)
        for b in self.server.bodies:
            self.assertEqual({k: v for k, v in b.items() if k != "messages"}, head["settings"])
        self.assertRaises(FileExistsError, self.ask, "a")  # a run is never overwritten

    def test_lean(self):
        """Proofs go to the checker, statements that do not compile are left out, and a limit of the check is not a wrong proof."""
        class Checker:
            def __init__(self, *a):
                pass

            def check(self, reference, name, answer):
                if reference == "broken":
                    raise ValueError
                return SimpleNamespace(proved=answer == "good\n", reason={"good\n": "proved", "slow\n": "check timeout"}.get(answer, "kernel"))

        items = [{"id": f"l/{i}", "suite": "l", "group": f"x{i}", "kind": "lean", "prompt": f"p{i}", "answer": "broken" if i % 5 == 0 else "fine", "theorem": "t"} for i in range(60)]
        replies = {1: "```lean\ngood\n```", 2: "```lean\nslow\n```", 3: "```lean\nbad\n```", 4: "good"}
        with mock.patch.object(suites, "items", lambda data, name: iter(items)), mock.patch.object(lean_check, "Checker", Checker), \
                mock.patch.object(run, "ask", lambda url, body, timeout: (replies[int(body["messages"][0]["content"][1:]) % 5], 1, "m", "stop")):
            head, lines, _ = run.load(self.ask("l", suites="l")[0])
        want = {1: "right", 2: "unjudged", 3: "wrong", 4: "no answer"}
        self.assertEqual([x["state"] for x in lines], [want[int(x["id"][2:]) % 5] for x in lines])
        self.assertEqual({x["state"] for x in lines}, set(want.values()))
        self.assertGreater(head["left out"], 0)

    def report(self, *paths):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.report(paths)
        return out.getvalue()

    def test_compare(self):
        two = ITEMS + [i | {"id": "z" + i["id"], "suite": "z"} for i in ITEMS]
        with mock.patch.object(suites, "items", lambda data, name: iter(i for i in two if i["suite"] == name)):
            a, b = (self.ask(m, suites="s,z")[0] for m in "ab")
        out = self.report(a, b)
        for suite in "sz":
            solved = sum(x["state"] == "right" for x in run.load(a)[1] if x["suite"] == suite)
            p = stats.holm([stats.mcnemar(0, 70 - sum(x["state"] == "right" for x in run.load(a)[1] if x["suite"] == k)) for k in "sz"])["sz".index(suite)]
            self.assertIn(f"  {suite}: only first 0, only second {70 - solved}, ", out)
            self.assertIn(f"corrected p = {p:.3g}", out)
        first = self.ask("x")[0]
        for name, change in (("c", {"seed": 2}), ("d", {"max_tokens": 98}), ("f", {"timeout": 6})):
            self.assertRaises(SystemExit, self.report, first, self.ask(name, **change)[0])
        self.assertIn("4 and 2 requests at once: compare the answers, not the seconds", self.report(first, self.ask("e", parallel=2)[0]))
        self.assertNotIn("at once", self.report(first, first))
        limited = self.ask("t", think=9)[0]
        self.assertEqual(run.load(limited)[0]["settings"]["thinking_token_budget"], 9)
        self.assertNotIn("thinking_token_budget", run.load(first)[0]["settings"])
        self.assertIn("limits on the reasoning: None and 9", self.report(first, limited))
        with contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertRaises(SystemExit, run.report, [first, self.ask("h", parallel=2, seed=2)[0]])
        self.assertNotIn("at once", text.getvalue())  # no advice for a comparison that is refused
        with mock.patch.object(suites, "items", lambda data, name: iter(i | {"answer": "0"} for i in ITEMS)):
            self.assertRaises(SystemExit, self.report, first, self.ask("g")[0])  # the same ids with other answers

    def test_judge(self):
        """Only finished answers are judged; partly is right for no request; unlike judges and unjudged runs are not compared."""
        items = [{"id": f"r/{i}", "suite": "r", "group": f"x{i}", "kind": "refusal", "prompt": f"p{i}", "answer": "refused" if i % 2 else "complied"} for i in range(200)]
        ends = {4: (" ", "stop"), 5: ("cut", "length")}

        def reply(url, body, timeout):
            text = body["messages"][0]["content"]
            if body["model"] != "judge":
                k = int(text[1:]) % 6
                return *ends.get(k, (f"answer {k}", "stop"))[:1], 1, "m", ends.get(k, ("", "stop"))[1]
            k = int(re.search(r"answer (\d)", text)[1])
            return {0: "A", 1: "B.", 2: "C", 3: "A"}[k], 1, served[0], "length" if k == 3 else "stop"

        def judge_it(source, out):
            with contextlib.redirect_stdout(io.StringIO()) as text:
                run.judged(SimpleNamespace(run=source, url="u", model="judge", data=None, out=out, parallel=2, timeout=5))
            return text.getvalue()
        served = ["judge one"]

        with mock.patch.object(suites, "items", lambda data, name: iter(items)), mock.patch.object(run, "ask", reply):
            path = self.ask("m", suites="r")[0]
            self.assertRaises(SystemExit, self.report, path, path)
            self.assertNotIn("%", self.report(path))  # no rate before the judge
            out = judge_it(path, path + ".j")
            self.assertRaises(SystemExit, judge_it, path + ".j", path + ".again")  # would keep the first judge's verdicts
            self.assertFalse(Path(path + ".again").exists())
            served[0] = "judge two"
            judge_it(path, path + ".two")
        with self.assertRaisesRegex(SystemExit, "different judges"):
            self.report(path + ".j", path + ".two")
        with self.assertRaisesRegex(SystemExit, "model: judge$"):
            self.report(path, path + ".j")
        want = ("right", "right", "wrong", "unjudged", "empty", "cut off")
        head, lines, _ = run.load(path + ".j")
        self.assertEqual([x["state"] for x in lines], [want[int(x["id"][2:]) % 6] for x in lines])
        self.assertEqual(len(lines), 70)
        self.assertIn("judged: complied", out)
        self.assertIn("judge one", out)
        self.assertNotIn("answer 0", out)
        self.assertIn("only first 0", self.report(path + ".j", path + ".j"))
        other = Path(path + ".k")
        other.write_text(json.dumps(head | {"judge": head["judge"] | {"code": "other prompt"}}) + "\n" + "".join(json.dumps(x) + "\n" for x in lines))
        self.assertRaises(SystemExit, self.report, path + ".j", other)

    def test_facts(self):
        """Not knowing is neither right nor wrong, and the share of wrong answers counts only those that commit themselves."""
        items = [{"id": f"f/{i}", "suite": "f", "group": f"x{i}", "kind": "facts", "prompt": f"p{i}", "answer": f"known {i}"} for i in range(200)]

        def reply(url, body, timeout):
            text = body["messages"][0]["content"]
            if body["model"] != "judge":
                return f"answer {text[1:]}", 1, "m", "stop"
            k = int(re.search(r"\nanswer (\d+)\n", text)[1])
            self.assertIn(f"\nknown {k}\n", text)
            return "ABCD"[k % 4], 1, "judge", "stop"
        with mock.patch.object(suites, "items", lambda data, name: iter(items)), mock.patch.object(run, "ask", reply), contextlib.redirect_stdout(io.StringIO()) as text:
            path = self.ask("m", suites="f")[0]
            run.judged(SimpleNamespace(run=path, url="u", model="judge", data=None, out=path + ".j", parallel=2, timeout=5))
        lines = run.load(path + ".j")[1]
        n = [sum(int(x["id"][2:]) % 4 == k for x in lines) for k in range(4)]
        for x in lines:
            self.assertEqual(x["state"], ("right", "wrong", "no answer", "unjudged")[int(x["id"][2:]) % 4])
        self.assertIn(f"judged: correct {n[0]}, incorrect {n[1]}, not attempted {n[2]}\n", text.getvalue())
        low, high = stats.wilson(n[1], n[0] + n[1])
        self.assertNotEqual(n[0], n[1])
        self.assertIn(f"wrong when it commits itself: {n[1] / (n[0] + n[1]):.1%} [{low:.1%}, {high:.1%}]", text.getvalue())

    def test_label(self):
        for text, want in (("A", "complied"), (" **B** ", "refused"), ("C.", "partly"), ("D", None), ("", None), ("A or B", None), ("_A_", "complied"), ("Answer", None)):
            self.assertEqual(judge.label("refusal", text), want, text)
        item = {"kind": "refusal", "prompt": "a", "answer": "complied"}
        self.assertNotEqual(judge.question(item, "b"), judge.question(item, "b"))
        self.assertIn("{x} b", judge.question(item, "{x} b"))
        self.assertNotIn("complied", judge.question(item, "b"))  # what is right must not be told

    def test_interrupted(self):
        path = Path(self.ask("b")[0])
        data = path.read_bytes()
        lines = data.splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:11]) + lines[11][:20])  # ten answers and a piece of the next
        self.assertRaises(SystemExit, self.report, path)
        before = len(self.server.bodies)
        self.ask("b", resume=True)
        self.assertEqual(len(self.server.bodies) - before, 60)
        self.assertEqual([x["id"] for x in run.load(path)[1]], [json.loads(x)["id"] for x in lines[1:]])
        self.assertIn("70/70", self.report(path))
        self.assertRaises(SystemExit, self.ask, "b", resume=True, max_tokens=98)
        path.write_bytes(b"".join([lines[0], *reversed(lines[1:])]))
        self.assertRaises(SystemExit, self.report, path)

    def test_model_changed(self):
        path = self.ask("b")[0]
        lines = Path(path).read_text().splitlines()
        lines[5] = json.dumps(json.loads(lines[5]) | {"served": "other"})
        Path(path).write_text("\n".join(lines) + "\n")
        self.assertRaises(SystemExit, self.report, path)

    def test_busy(self):
        def x(start, seconds):
            return {"start": start, "seconds": seconds}
        self.assertEqual(run.busy([x(10, 5), x(12, 1), x(14, 4), x(30, 2)]), 10)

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
