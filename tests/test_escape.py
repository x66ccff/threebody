import unittest
from fractions import Fraction as F
from threebody import search_escape, classify
from threebody.escape import step, Wide


class TestEscape(unittest.TestCase):
    def test_approach(self):
        d = dict(
            masses=[1] * 3,
            positions=[[0, -1], [0, 1], [10, 0]],
            velocities=[["-1/2", 0], ["1/2", 0], [".77", ".6"]],
        )
        self.assertEqual(classify(**d, mode="analytic", refine=False).label, "UNKNOWN")
        c = classify(**d, mode="analytic", refine=True)
        self.assertEqual((c.label, c.single), ("HYPERBOLIC_ESCAPE", 3))
        self.assertEqual(search_escape(**d, max_level=1).label, "UNKNOWN")
        r = search_escape(**d, max_level=5)
        self.assertEqual((r.label, r.single), ("HYPERBOLIC_ESCAPE", 3))
        self.assertGreater(r.details["step"], 0)
        p = dict(
            masses=[2] * 3,
            G="1/2",
            positions=[[y + 1, x + 2] for x, y in reversed(d["positions"])],
            velocities=[[F(y) - 1, F(x) + 2] for x, y in reversed(d["velocities"])],
        )
        self.assertEqual(search_escape(**p, max_level=6).single, 1)

    def test_no_false_success(self):
        q = [[0, -1], [0, 1], [0, 0]]
        v = [["-1/2", 0], ["1/2", 0], [0, 0]]
        self.assertEqual(search_escape([1] * 3, q, v, max_level=4).label, "UNKNOWN")
        q[0] = q[1]
        self.assertEqual(search_escape([1] * 3, q, v).label, "INITIAL_COLLISION")
        with self.assertRaises(ValueError):
            search_escape([1] * 3, q, v, max_level=0)

    def test_circle_tube(self):
        # Euler's rotating collinear solution, angular speed 1, end masses 2 and central mass 1/2
        S = 2**96
        M = [F(2), F(2), F(1, 2)]

        def pts(A):
            return [[(x * S, x * S) for x in row] for row in A]

        q = pts([[1, 0, 0], [-1, 0, 0], [0, 0, 0]])
        v = pts([[0, 1, 0], [0, -1, 0], [0, 0, 0]])
        with self.assertRaises(Wide):
            step(S, 1, M, q, v)
        for _ in range(8):
            q, v = step(S, 64, M, q, v)
        # sin/cos(1/8) alternating-series brackets enclosed in output
        t = F(1, 8)
        c = 1 - t**2 / 2 + t**4 / 24
        s = t - t**3 / 6 + t**5 / 120
        for (lo, hi), L, H in [
            (q[0][0], c - t**6 / 720, c),
            (q[0][1], s - t**7 / 5040, s),
            (v[0][0], -s, -s + t**7 / 5040),
            (v[0][1], c - t**6 / 720, c),
        ]:
            self.assertTrue(lo <= L * S <= H * S <= hi)
