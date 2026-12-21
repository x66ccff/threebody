import unittest
from threebody import classify, example


class TestRules(unittest.TestCase):
    def test_cases(self):
        for k, who in [(0, None), (48, 1), (-48, 2), (192, 3)]:
            r = classify(**example(k))
            self.assertEqual(
                (r.label, r.single), ("HYPERBOLIC_ESCAPE" if who else "BOUNDED", who)
            )

    def test_bounds(self):
        q = classify(**example())
        self.assertTrue(q.distance_bounds)
        self.assertEqual(classify(**example(), mode="analytic").label, "UNKNOWN")

    def test_change(self):
        d = example()
        d["masses"][0] = "4.00000000000001"
        self.assertEqual(classify(**d).label, "UNKNOWN")

    def test_controls(self):
        d = example()
        d["velocities"][0][0] = 100
        self.assertEqual(classify(**d).label, "NOT_BOUNDED")
        d["positions"][0] = d["positions"][1]
        self.assertEqual(classify(**d).label, "INITIAL_COLLISION")

    def test_invalid(self):
        for k, v in [
            ("G", 0),
            ("masses", [-1, -2, -3]),
            ("precision", 2),
            ("positions", [[1]]),
            ("velocities", ["123"] * 3),
            ("G", float("nan")),
            ("mode", "ml"),
        ]:
            with self.assertRaises(ValueError):
                classify(**{**example(), k: v})

    def test_translation(self):
        d = example()
        from fractions import Fraction

        for key in ("positions", "velocities"):
            d[key] = [[Fraction(v) + j for j, v in enumerate(row, 1)] for row in d[key]]
        self.assertEqual(classify(**d, precision=128).label, "BOUNDED")


if __name__ == "__main__":
    unittest.main()
