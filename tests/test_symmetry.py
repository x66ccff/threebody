import unittest
from fractions import Fraction as F
from itertools import permutations
from threebody import classify, miracle1, scalar_features, direction_features

q = [("1/2", 0, 0), ("-1/2", 0, 0), (0, "3/4", 0)]
b = [(0, 0, "1/2"), (0, 0, "-1/2"), (0, -1, 0)]
c = [("-1/2", 0, 0), ("1/2", 0, 0), (0, 0, 1)]


class TestMirror(unittest.TestCase):
    def test_rational_twins(self):
        for mode in ("analytic", "research"):
            for p in permutations(range(3)):

                def apply(v):
                    return classify(
                        [1] * 3, [q[i] for i in p], [v[i] for i in p], mode=mode
                    )

                self.assertEqual(apply(b).label, "BOUNDED")
                r = apply(c)
                self.assertEqual(r.label, "NOT_BOUNDED")
                self.assertEqual(r.details["collision_time_upper"], "1")
        self.assertAlmostEqual(miracle1([1] * 3, q, b), miracle1([1] * 3, q, c))

    def test_not_almost_symmetric(self):
        u = list(c)
        u[0] = ("-1/2", "1/1000000000000", 0)
        self.assertEqual(classify([1] * 3, q, u, mode="analytic").label, "UNKNOWN")
        self.assertEqual(classify([1, 2, 3], q, c, mode="analytic").label, "UNKNOWN")
        bad = list(c)
        bad[2] = ("1/1000000000000", 0, 1)
        self.assertEqual(classify([1] * 3, q, bad, mode="analytic").label, "UNKNOWN")

    def test_symmetric_expansion(self):
        w = [[1, 0, 0], [-1, 0, 0], [0, 0, 0]]
        r = classify([1] * 3, q, w, mode="analytic")
        self.assertEqual(r.label, "NOT_BOUNDED")
        self.assertGreater(F(r.details["collision_time_upper"]), 0)

    def test_shifted(self):
        def offset(rows):
            return [tuple(F(t) + i + 2 for i, t in enumerate(row)) for row in rows]

        r = classify([1] * 3, offset(q), offset(c), G="2/3")
        self.assertEqual(r.label, "NOT_BOUNDED")
        self.assertEqual(r.details["collision_time_upper"], "1")

    def test_line(self):
        r = classify([1, 2, 3], [[0, 0], [2, 2], [3, 3]], [[1, 1], [0, 0], [0, 0]])
        self.assertEqual(r.label, "NOT_BOUNDED")
        self.assertIn("rectilinear", r.reason)

    def test_scalar_agreement(self):
        state = (
            [1, 1, 1],
            [(0, 0), (1, 0), (0, "1/2")],
            [("1/10", "4/5"), ("3/10", "-1/5"), ("-2/5", "-3/5")],
        )
        x = scalar_features(*state)
        for k, t in direction_features(*state).items():
            self.assertAlmostEqual(x[k], t)

    def test_equiangular_rates(self):
        from math import sqrt

        L = sqrt(3) / 2
        pos = q[:2] + [(0, L, 0)]
        x = scalar_features([1] * 3, pos, b[:2] + [(0, -L, 0)])
        y = scalar_features([1] * 3, pos, c[:2] + [(0, 0, L)])
        for k in ["flow", "stretch", "ratio", "score"]:
            self.assertAlmostEqual(x[k], y[k])
        self.assertAlmostEqual(x["cubic_rate"] - y["cubic_rate"], 3 / 16)


if __name__ == "__main__":
    unittest.main()
