import unittest
from fractions import Fraction as F
from itertools import permutations
from threebody import (
    classify,
    search_escape,
    search_unbounded,
    distance_envelope,
    growth_index,
)
from threebody._outgoing import _cube_upper
from threebody._rules import bits


def state():
    return dict(
        masses=["1/2"] * 3,
        positions=[("1/2", 0), ("-1/2", 0), (12, 0)],
        velocities=[(0, "1/2"), (0, "-1/2"), (0, ".68")],
    )


class TestOutgoing(unittest.TestCase):
    def test_tangent(self):
        d = state()
        self.assertEqual(classify(**d).label, "UNKNOWN")
        for order in permutations(range(3)):
            s = {k: [v[i] for i in order] for k, v in d.items()}
            r = classify(**s, refine=True, mode="analytic", precision=64)
            self.assertEqual(
                (r.label, r.single), ("HYPERBOLIC_ESCAPE", order.index(2) + 1)
            )
            lo, hi = map(F, r.details["speed_squared_bounds"])
            self.assertTrue(F(".18") < lo < F(".2124") < hi < F(".25"))
            self.assertTrue(2 < F(r.details["inner_cap"]) < 3)

    def test_unequal_spatial(self):
        d = dict(
            masses=["1/4", "3/4", "3/8"],
            positions=[(".75", 0, 0), ("-.25", 0, 0), ("9.6", 0, "12.8")],
            velocities=[(0, ".75", 0), (0, "-.25", 0), (0, ".58", 0)],
        )
        self.assertEqual(classify(**d, refine=True).single, 3)
        d["positions"] = [[4 * F(x) + 1 for x in row] for row in d["positions"]]
        d["velocities"] = [[F(x) / 2 - 3 for x in row] for row in d["velocities"]]
        r = classify(**d, refine=True)
        self.assertEqual(r.single, 3)
        lo, hi = map(F, r.details["speed_squared_bounds"])
        self.assertTrue(lo * 4 < F(".16") < hi * 4)

    def test_initially_approaching(self):
        d = state()
        d["velocities"][2] = ("-.08", ".68")
        r = classify(**d, refine=True)
        self.assertEqual((r.label, r.single), ("HYPERBOLIC_ESCAPE", 3))

    def test_nearby_unresolved(self):
        d = state()
        d["velocities"][2] = (0, ".5")
        self.assertEqual(classify(**d, refine=True).label, "UNKNOWN")
        # Previously unresolved. A separate interval run reached an
        # outgoing radial escape condition at t = 25.58859 (flyarb9.log).
        d["velocities"][2] = ("-.15", ".68")
        self.assertEqual(classify(**d).label, "UNKNOWN")
        r = classify(**d, refine=True)
        self.assertTrue(r.details["incoming"])
        self.assertEqual((r.label, r.single), ("HYPERBOLIC_ESCAPE", 3))

    def test_singular_allowed(self):
        d = dict(
            masses=[1] * 3,
            positions=[(0, -1), (0, 1), (15, 0)],
            velocities=[(0, 0), (0, 0), (".8", 0)],
        )
        self.assertEqual(search_escape(**d, max_level=1).label, "UNKNOWN")
        r = search_unbounded(**d, max_level=1)
        self.assertEqual((r.label, r.single), ("NOT_BOUNDED", None))
        d["velocities"][2] = (5, 0)
        self.assertEqual(search_unbounded(**d, max_level=1).label, "NOT_BOUNDED")
        d["positions"][0] = (0, 1)
        self.assertEqual(search_unbounded(**d, max_level=1).label, "INITIAL_COLLISION")

    def test_finite_search(self):
        d = dict(
            masses=[1] * 3,
            positions=[[0, -1], [0, 1], [10, 0]],
            velocities=[["-1/2", 0], ["1/2", 0], [".77", ".6"]],
        )
        self.assertEqual(search_unbounded(**d, max_level=1).label, "UNKNOWN")
        r = search_unbounded(**d, max_level=5)
        self.assertEqual(r.label, "NOT_BOUNDED")
        self.assertGreater(r.details["step"], 0)

    def test_readings(self):
        self.assertEqual(growth_index([1, 1, 1], [1, 3], 2), F(1, 2))
        self.assertEqual(growth_index([1, 1, 1], [4, 12, 2], 16), F(1, 2))
        with self.assertRaises(ValueError):
            growth_index([1] * 3, [1], 10)
        with self.assertRaises(ValueError):
            growth_index([1] * 3, [1, 2], 0)

    def test_envelope(self):
        d = state()
        self.assertTrue(30 < distance_envelope(**d, elapsed=10) < 31)
        self.assertEqual(bits.get(), 384)
        for v in [F(2, 3), F(1 << 2100, 3), F(3, 1 << 2100)]:
            self.assertGreater(_cube_upper(v) ** 3, v)
        with self.assertRaises(ValueError):
            distance_envelope(**d, elapsed=-1)
        d["velocities"][2] = (0, 30)
        with self.assertRaises(ValueError):
            distance_envelope(**d, elapsed=1)
