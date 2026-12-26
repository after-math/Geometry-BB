import unittest
import numpy as np
from geometry_bb import choose, linear_box_solution, scores


class GeometryTests(unittest.TestCase):
    def test_ranking_reversal(self):
        x0, x = [0.2, 0.2], [0.6, 0.2]
        a = scores(x0, x, [1.0, 0.0], -0.05)
        b = scores(x0, x, [0.0, 1.0], -0.2)
        self.assertAlmostEqual(a["V"], 0.45**2 / 2)
        self.assertAlmostEqual(b["V"], 0.2**2 / 2)
        self.assertEqual(choose(1, 2, (a, b), "V"), 2)
        self.assertEqual(choose(1, 2, (a, b), "D"), 1)

    def test_active_box(self):
        p, info = linear_box_solution([0.9, 0.1], [0.9, 0.1], [1.0, 1.0], -0.6)
        np.testing.assert_allclose(p, [1.0, 0.6])
        self.assertTrue(info["feasible"])
        self.assertAlmostEqual(info["linear_margin"], 0.0)

    def test_unreachable(self):
        a = scores([0.8], [0.8], [1.0], -0.4)
        self.assertFalse(a["available"])
        b = scores([0.8], [0.8], [1.0], -0.1)
        self.assertEqual(choose(8, 9, [a, b], "V"), 9)
        self.assertEqual(choose(8, 9, [a, a], "V"), 8)

    def test_zero_gradient(self):
        self.assertFalse(scores([0.5], [0.5], [0.0], -1.0)["available"])
        self.assertEqual(scores([0.5], [0.5], [0.0], 0.0)["V"], 0.0)

    def test_ties_and_rescaling(self):
        a = scores([0.5], [0.6], [1.0], -0.2)
        b = scores([0.5], [0.6], [7.0], -1.4)
        self.assertAlmostEqual(a["V"], b["V"])
        self.assertEqual(choose(2, 3, [a, b], "V"), 2)

    def test_nonfinite(self):
        self.assertFalse(scores([0.3], [0.4], [np.nan], -0.1)["available"])


if __name__ == "__main__":
    unittest.main()
