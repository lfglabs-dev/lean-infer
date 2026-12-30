import unittest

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
        with self.assertRaises(ValueError):
            steer_fit.fit(x, ["target"] * 5 + ["contrast"] * 3 + ["anchor"] * 4, 1, 2, 2)


if __name__ == "__main__":
    unittest.main()
