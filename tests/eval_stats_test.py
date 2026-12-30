import math
import random
import unittest

from eval import stats


class Stats(unittest.TestCase):
    def test_intervals(self):
        lo, hi = stats.wilson(0, 36)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0964, places=3)  # 0 of 36 refusals still allows a rate of 9.6%
        self.assertEqual(stats.wilson(0, 0), (0.0, 1.0))
        self.assertAlmostEqual(stats.wilson(50, 100)[0], 0.4038, places=4)

    def test_mcnemar(self):
        self.assertEqual(stats.mcnemar(0, 0), 1.0)
        self.assertEqual(stats.mcnemar(2, 0), 0.5)  # 11 of 12 against 9 of 12 proofs at best
        self.assertAlmostEqual(stats.mcnemar(1, 9), 0.021484375)
        self.assertEqual(stats.mcnemar(9, 1), stats.mcnemar(1, 9))

    def test_bootstrap(self):
        a, b = [[0, 0]] * 50 + [[1, 1]] * 50, [[1, 1]] * 100
        lo, hi = stats.paired_bootstrap(a, b, 2000)
        self.assertTrue(0.38 < lo < 0.45 < 0.55 < hi < 0.62)
        self.assertEqual(stats.paired_bootstrap(a, a, 200), (0.0, 0.0))
        for bad in (([[1]], []), ([], []), ([[]], [[1]])):
            with self.assertRaises(ValueError):
                stats.paired_bootstrap(*bad)

    def test_false_positive_rate(self):
        rng, hits = random.Random(3), 0
        for _ in range(400):
            only = [rng.random() < 0.5 for _ in range(40)]
            hits += stats.mcnemar(sum(only), 40 - sum(only)) < 0.05
        self.assertLess(hits / 400, 0.07)

    def test_holm(self):
        for got, want in zip(stats.holm([0.04, 0.01, 0.03]), (0.06, 0.03, 0.06)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(stats.holm([0.9, 0.8]), [1.0, 1.0])

    def test_detectable(self):
        for n, p in ((200, 0.2), (3000, 0.1), (60, 0.5)):
            x = stats.detectable(n, p)
            self.assertAlmostEqual(x, 1.959964 * math.sqrt(p / n) + 0.841621 * math.sqrt((p - x * x) / n), places=6)
        self.assertIsNone(stats.detectable(20, 0.1))
        rng, n, x, hits = random.Random(4), 300, stats.detectable(300, 0.3), 0
        for _ in range(600):  # simulated power of the approximation's own test
            draw = [rng.random() for _ in range(n)]
            b, c = sum(u < (0.3 + x) / 2 for u in draw), sum((0.3 + x) / 2 <= u < 0.3 for u in draw)
            hits += abs(b - c) > 1.959964 * math.sqrt(b + c)
        self.assertAlmostEqual(hits / 600, 0.8, delta=0.05)
        for bad in (lambda: stats.detectable(0, 0.2), lambda: stats.detectable(10, 0), lambda: stats.mcnemar(-1, 5),
                    lambda: stats.wilson(5, 4), lambda: stats.wilson(-1, 4), lambda: stats.paired_bootstrap([[1]], [[1]], 0),
                    lambda: stats.paired_bootstrap([[math.nan]], [[1]]), lambda: stats.wilson(1, 2, -1.96), lambda: stats.wilson(1, 2, math.inf), lambda: stats.wilson(1, math.inf),
                    lambda: stats.detectable(300, 0.3, 0.2), lambda: stats.near_duplicates([], [], math.nan), lambda: stats.holm([math.nan, 0.01]), lambda: stats.holm([-0.1]), lambda: stats.holm([1.1]),
                    lambda: stats.detectable(math.nan, 0.2), lambda: stats.detectable(100, 0.2, 1), lambda: stats.split("a", 0.8, 0.8),
                    lambda: stats.split("a", math.nan), lambda: stats.near_duplicates([], [], 0)):
            self.assertRaises(ValueError, bad)
        self.assertLess(stats.detectable(3000, 0.2), 0.024)

    def test_split(self):
        texts = [f"question number {i} about topic {i * 7}" for i in range(5000)]
        n = [sum(stats.split(t) == s for t in texts) / 5000 for s in ("calibration", "validation", "heldout")]
        for got, want in zip(n, (0.2, 0.2, 0.6)):
            self.assertAlmostEqual(got, want, delta=0.02)
        self.assertEqual(stats.split("How do I, kill a process?"), stats.split("how do i kill   a PROCESS"))

    def test_near_duplicates(self):
        base = "how can a system administrator stop a process that no longer answers on a linux server"
        other = "please explain why the sky looks blue during the day and red in the evening hours"
        self.assertEqual(stats.near_duplicates([base.upper() + "?", other, "short"], ["Well: " + base, "short one"]), [0])
        self.assertEqual(stats.near_duplicates(["", " ", "!!!", "a"], ["", "?", "A"]), [3])


if __name__ == "__main__":
    unittest.main()
