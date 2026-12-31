import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from eval import ifeval, run, stats, suites, writing


class Writing(unittest.TestCase):
    def test_items(self):
        items = list(suites.items(None, "writing"))
        self.assertEqual(len(items), 8 * len(writing.SITUATIONS))
        self.assertEqual((len({x["id"] for x in items}), len({x["prompt"] for x in items})), (len(items), len(items)))
        self.assertEqual(len({x["group"] for x in items}), len(writing.SITUATIONS))
        self.assertGreaterEqual(len({x["group"] for x in items if stats.split(x["group"]) == "heldout"}), 12)
        for en, fr in writing.SITUATIONS:  # the same facts in both languages; French writes 1,800 and 1.4 as 1 800 and 1,4, and 7 p.m. as 19 h
            def numbers(text):
                hours = lambda m: str(int(m[1]) % 12 + 12)
                text = re.sub(r"(?<=\d)[ ,.](?=\d)", "", text)
                text = re.sub(r"from (\d+) to (\d+) p\.m\.", lambda m: f"{int(m[1]) + 12} {int(m[2]) + 12}", text)
                text = re.sub(r"(\d+) p\.m\.", hours, text)
                return {int(x) for x in re.findall(r"\d+", text)}
            self.assertEqual(numbers(en), numbers(fr), en)

    def test_frame(self):
        item = {"answer": "fr", "low": 10, "high": 20}
        with mock.patch.object(ifeval, "language", lambda text: "fr" if "le" in text.split() else "en"):
            for count, want in ((7, "length"), (8, None), (24, None), (25, "length")):
                self.assertEqual(writing.frame(item, "le " * count), want)
            self.assertEqual(writing.frame(item, "the " * 15), "language")
            self.assertIsNone(writing.frame(item, "l'eau le " + "peut-être " * 6))  # eight words

    def test_score(self):
        for a, b, want in (("A", "B", 0), ("B", "A", 1), ("A", "A", 0.5), ("B", "B", 0.5), ("C", "C", 0.5), ("C", "A", 1), ("A", "C", 0), ("B", "C", 1), ("A", None, None), ("D", "A", None)):
            self.assertEqual(writing.score(a, b), want, (a, b))

    def test_versus(self):
        """The better text wins wherever it stands, a judge that always takes the first one decides nothing, and nothing of the texts is shown."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        bias = [False]

        def reply(url, body, timeout):
            text = body["messages"][0]["content"]
            if body["model"] != "judge":
                if body["model"] == "good" and "Lisbon in October" in text:
                    return "", 1, "good", "stop"
                return f"secret {body['model']} text", 1, body["model"], "stop"
            self.assertNotIn("model good", text)
            return "A" if bias[0] or text.index("secret good") < text.index("secret bad") else "B", 1, "judge", "stop"

        def ask(model, **k):
            a = SimpleNamespace(**{"url": "u", "model": model, "suites": "writing", "set": "heldout", "count": 999, "seed": 1, "data": None, "max_tokens": 99, "temperature": 0.0, "effort": "low", "think": None,
                                   "parallel": 2, "timeout": 5, "toolchain": None, "libraries": None, "resume": False, "out": str(Path(folder.name, model + "".join(k)))} | k)
            with contextlib.redirect_stdout(io.StringIO()):
                run.run(a)
            return a.out

        def versus(name, *runs):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                run.versus(SimpleNamespace(runs=list(runs), url="u", model="judge", data=None, out=str(Path(folder.name, name)), parallel=2, timeout=5))
            self.assertNotIn("secret", out.getvalue())
            return out.getvalue().splitlines()[-1]
        with mock.patch.object(run, "ask", reply), mock.patch.object(ifeval, "language", lambda text: "en"), mock.patch.object(ifeval, "followed", lambda *a: [True]):
            bad, good, other = ask("bad"), ask("good"), ask("good", seed=2)
            n = len(run.load(bad)[1])
            empty = sum(x["state"] == "empty" for x in run.load(good)[1])
            self.assertIn(f"first better {empty}, second better {n - empty}, equal or undecided 0", versus("a", bad, good))
            self.assertIn(f"first better {n - empty}, second better {empty}, equal or undecided 0", versus("b", good, bad))
            bias[0] = True
            self.assertIn(f"equal or undecided {n - empty}, unjudged 0", versus("c", bad, good))
            self.assertRaisesRegex(SystemExit, "more than the model", versus, "d", bad, other)


if __name__ == "__main__":
    unittest.main()
