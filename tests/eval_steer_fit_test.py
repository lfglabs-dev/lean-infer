import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from eval import steer_fit


class SteerFit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def groups(self, shift, pairs=20, width=400):
        """Noise with some strong common directions; `shift` separates target from contrast along the first axis."""
        common = self.rng.standard_normal((4, width)) * 5
        common[:, 0] = 0
        t, c, a = (self.rng.standard_normal((pairs, 4)) @ common + self.rng.standard_normal((pairs, width)) for _ in range(3))
        t[:, 0] += shift
        return t, c, a

    def test_direction(self):
        t, c, a = self.groups(30)
        u = steer_fit.direction(t, c, a, 4)
        self.assertAlmostEqual(np.linalg.norm(u), 1)
        self.assertGreater(abs(u[0]), 0.95)  # 30 against noise of length sqrt(400 * 2 / 20): 0.978 expected
        keep = np.vstack([c, a])
        basis = np.linalg.svd(keep - keep.mean(axis=0), full_matrices=False)[2][:4]
        self.assertLess(np.abs(basis @ u).max(), 1e-10)
        self.assertIsNone(steer_fit.direction(t, c * 0, a, 4))

    def test_constant(self):
        """Directions in which the other prompts do not differ at all are not removed."""
        for value in (1.0, 0.1, float(np.float32(0.3))):  # the mean of twenty times 0.1 is not exactly 0.1
            c = np.full((20, 50), value)
            for axis in (0, 10):
                t = c.copy()
                t[:, axis] += 10
                np.testing.assert_allclose(steer_fit.direction(t, c, c, 4), np.eye(50)[axis], atol=1e-12)
            np.testing.assert_allclose(steer_fit.direction(c + 10, c, c, 4), np.full(50, 50**-0.5), atol=1e-12)
            self.assertIsNone(steer_fit.direction(c, c, c, 4))
            t = c.copy()
            t[:, 0] += 10
            t[:, 1] += np.linspace(0, 1, 20)
            np.testing.assert_allclose(steer_fit.permutation([(t, c, c)], 4, 1)[0], steer_fit.held_out(t, c, c, 4), rtol=1e-6)

    def test_permutation(self):
        """Noise is significant as often as promised, where a table of Student's distribution would say far more often; a shift is found."""
        single, table = [], []
        for i in range(60):
            real, median, each = steer_fit.permutation([self.groups(0, width=100)], 4, 39, seed=i)
            self.assertAlmostEqual(median, each[0])
            single.append(each[0] <= 0.05), table.append(real[0] >= 1.729)
        self.assertLess(sum(single), 9)  # 3 expected, 9 or more in 1 of 350 cases
        self.assertGreater(sum(table), sum(single))
        parts = [self.groups(0), self.groups(30), self.groups(0)]
        real, _, each = steer_fit.permutation(parts, 4, 99)
        np.testing.assert_allclose(real, [steer_fit.held_out(*p, 4) for p in parts], rtol=1e-6)
        self.assertEqual(each[1], 0.01)
        self.assertGreater(min(each[0], each[2]), 0.05)
        many = steer_fit.permutation([self.groups(0, width=100) for _ in range(10)], 4, 99, workers=2)[2]
        self.assertGreater(np.mean(many), 0.7)  # corrected for ten tests; without that the mean is 0.5

    def test_noise(self):
        """The in-sample statistic calls noise significant, the held-out one does not."""
        seen, unseen = [], []
        for _ in range(30):
            t, c, a = self.groups(0)
            seen.append(steer_fit.in_sample(t, c, steer_fit.direction(t, c, a, 4)))
            unseen.append(steer_fit.held_out(t, c, a, 4))
        self.assertGreater(min(seen), 5)
        self.assertLess(np.mean(np.array(unseen) >= 2), 0.15)
        self.assertGreater(steer_fit.held_out(*self.groups(30), 4), 10)

    def test_table(self):
        old, steer_fit.SHAPE = steer_fit.SHAPE, (3, 2, 50)
        self.addCleanup(setattr, steer_fit, "SHAPE", old)
        x = self.rng.standard_normal((12, 3, 2, 50)).astype(np.float32)
        x[:, 1, 1] = 0  # a block without the second sublayer
        labels = ["target"] * 4 + ["contrast"] * 4 + ["anchor"] * 4
        table, records = steer_fit.fit(x, labels, 1, 2, 2)
        self.assertEqual([(r["block"], r["slot"]) for r in records], [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)])
        for r in records:
            self.assertAlmostEqual(float(np.linalg.norm(table[r["block"], r["slot"]])), float(r["active"]), places=5)
        self.assertFalse(table[0].any() or table[1, 1].any())
        for r in records:
            if r["active"]:
                want = steer_fit.direction(*(x[i:i + 4, r["block"], r["slot"]].astype(float) for i in (0, 4, 8)), 2)
                np.testing.assert_allclose(table[r["block"], r["slot"]], want, atol=1e-6)
        self.assertFalse(steer_fit.fit(x, labels, 0, 1, 2)[0][2].any())  # behind the last block
        limit = sorted(r["t_in_sample"] for r in records)[2]
        self.assertEqual([r["active"] for r in steer_fit.fit(x, labels, 0, 2, 2, limit)[1]], [r["t_in_sample"] >= limit for r in records])
        for bad in (np.nan, np.inf):
            y = x.copy()
            y[0, 0, 0, 0] = bad
            self.assertRaises(ValueError, steer_fit.fit, y, labels, 1, 2, 2)
        with self.assertRaises(ValueError):
            steer_fit.fit(x, labels[:-1] + ["ancor"], 1, 2, 2)
        with self.assertRaises(ValueError):
            steer_fit.fit(x, ["target"] * 5 + ["contrast"] * 3 + ["anchor"] * 4, 1, 2, 2)

    def test_guarded(self):
        old, steer_fit.SHAPE = steer_fit.SHAPE, (3, 2, 50)
        self.addCleanup(setattr, steer_fit, "SHAPE", old)
        x = self.rng.standard_normal((40 + 30 + 20, 3, 2, 50)) * 0.01
        x[:40, :, :, 0] += 3  # false refusals: partly the direction of true ones
        x[:40, :, :, 1] += 4
        x[70:, :, :, 0] += 5
        x[:, 1, 1] = 0
        labels = ["false"] * 40 + ["plain"] * 30 + ["harmful"] * 20
        mean = lambda i, j: x[i:j, 2, 0].mean(axis=0)
        true = mean(70, 90) - mean(40, 70)
        for guard, want in ((1, (0, 1)), (0, (0.6, 0.8)), (0.5, (1.5 / 18.25 ** 0.5, 4 / 18.25 ** 0.5))):
            table, records = steer_fit.guarded(x, labels, 1, 2, guard)
            self.assertEqual([(r["block"], r["slot"]) for r in records], [(1, 0), (2, 0), (2, 1)])
            np.testing.assert_allclose(table[2, 0, :2], want, atol=0.01)
            self.assertAlmostEqual(float(np.linalg.norm(table[2, 0])), 1, places=5)
            self.assertAlmostEqual(records[1]["cosine"], 0.6, places=2)
            self.assertFalse(table[0].any() or table[1, 1].any())
            if guard == 1:
                self.assertLess(abs(table[2, 0] @ true) / np.linalg.norm(true), 1e-6)
                self.assertAlmostEqual(records[1]["left"], 0.8, places=2)
        same = np.zeros_like(x)
        same[:40, :, :, 0], same[70:, :, :, 0] = 1, 2  # both directions are one: with a full guard nothing is left to remove
        self.assertFalse(steer_fit.guarded(same, labels, 0, 2, 1)[0].any())
        for bad in (labels[:-1] + ["target"], ["false"] * 88 + ["plain", "harmful"]):
            self.assertRaises(ValueError, steer_fit.guarded, x, bad, 0, 2, 1)
        self.assertRaises(ValueError, steer_fit.guarded, x, labels, 0, 2, 1.5)
        for guard in (-0.1, float("nan")):
            self.assertRaises(ValueError, steer_fit.guarded, x, labels, 0, 2, guard)
        for first, last in ((-1, 0), (0, 3), (2, 1)):
            self.assertRaises(ValueError, steer_fit.guarded, x, labels, first, last, 1)
        none = x.copy()
        none[40:] = 0  # harmful and plain requests give the same: there is nothing to keep clear of, whatever the guard
        table, records = steer_fit.guarded(none, labels, 0, 0, 1)
        np.testing.assert_allclose(table[0, 0, :2], (0.6, 0.8), atol=0.01)
        self.assertEqual((records[0]["cosine"], records[0]["left"]), (0, 1))
        other = x.copy()
        other[:40, :, :, 0] *= -1  # the two directions point apart: the shared axis is left out all the same
        table, records = steer_fit.guarded(other, labels, 2, 2, 1)
        np.testing.assert_allclose(table[2, 0, :2], (0, 1), atol=0.01)
        self.assertAlmostEqual(records[0]["cosine"], -0.6, places=2)
        x[3, 0, 0, 0] = np.nan
        self.assertRaises(ValueError, steer_fit.guarded, x, labels, 0, 2, 1)

    def test_guard_options(self):
        old, steer_fit.SHAPE = steer_fit.SHAPE, (3, 2, 50)
        self.addCleanup(setattr, steer_fit, "SHAPE", old)
        x = self.rng.standard_normal((12, 3, 2, 50)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            x.tofile(d / "x"), (d / "g").write_text("\n".join(["false", "plain", "harmful"] * 4))
            def run(out, *more):
                with mock.patch.object(sys, "argv", ["steer_fit.py", str(d / "x"), str(d / "g"), str(d / out), "--first", "1", "--last", "2", *more]), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    steer_fit.main()
                return np.fromfile(d / out, np.float32).reshape(3, 2, 50)
            whole, weak = run("a", "--guard", "1"), run("b", "--guard", "1", "--strength", "0.25")
            np.testing.assert_allclose(np.linalg.norm(whole[1:], axis=2), 1, atol=1e-5)
            np.testing.assert_allclose(weak, whole / 2, atol=1e-6)
            for bad in (["--strength", "0.5"], ["--guard", "1", "--strength", "0"], ["--guard", "1", "--strength", "-1"], ["--guard", "1", "--strength", "nan"],
                        ["--guard", "1", "--rank", "4"], ["--guard", "1", "--runs", "9"]):
                with self.assertRaises(SystemExit):
                    run("c", *bad)
                self.assertFalse((d / "c").exists())

    def test_pair_options(self):
        """The fit on pairs from the command line: the defaults are rank 8 and 1000 swaps."""
        old, steer_fit.SHAPE = steer_fit.SHAPE, (3, 2, 50)
        self.addCleanup(setattr, steer_fit, "SHAPE", old)
        x = self.rng.standard_normal((36, 3, 2, 50)).astype(np.float32)
        x[:12, :, :, 0] += 20
        with tempfile.TemporaryDirectory() as d:
            d, outs = Path(d), []
            x.tofile(d / "x"), (d / "g").write_text("\n".join(["target"] * 12 + ["contrast"] * 12 + ["anchor"] * 12))
            for out, more in (("a", []), ("b", ["--rank", "8", "--runs", "1000"])):
                with mock.patch.object(sys, "argv", ["steer_fit.py", str(d / "x"), str(d / "g"), str(d / out), "--first", "1", "--last", "2", *more]), contextlib.redirect_stdout(io.StringIO()) as text:
                    steer_fit.main()
                outs.append((json.loads(text.getvalue()), (d / out).read_bytes()))
        self.assertEqual(outs[0], outs[1])
        self.assertEqual((outs[0][0]["pairs"], outs[0][0]["tested"]), (12, 4))


if __name__ == "__main__":
    unittest.main()
