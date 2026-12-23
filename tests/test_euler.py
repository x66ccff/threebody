import unittest
from fractions import Fraction as F
from itertools import permutations
from math import pi, cos
from threebody import classify, euler_band


def launch(speed="1e-300"):
    return dict(
        masses=[4, 4, 8],
        positions=[(1, 0, 0), (-1, 0, 0), (0, 0, 0)],
        velocities=[("4.05", 1, 0), ("-4.05", -1, 0), (0, 0, speed)],
    )


class TestEuler(unittest.TestCase):
    def test_half_return(self):
        # Raw true anomaly integrations from hillarb.log
        for k, E, tr in [
            (1, "-1/2", -0.2426214771843685),
            (1, "-47/384", -1.4670594458930747),
            (2, "-7/24", 1.2835320889094166),
            (4, "-1/8", 1.9343468819091448),
            ("1/2", "-3/8", -1.886877265905677),
            (8, "-1/128", -0.19734951669886657),
        ]:
            band = euler_band(k, E, depth=16)
            self.assertEqual(band["regime"], "elliptic")
            lo, hi = band["turns"]
            self.assertLess(2 * cos(2 * pi * hi), tr)
            self.assertGreater(2 * cos(2 * pi * lo), tr)

    def test_local_instability_only(self):
        self.assertEqual(euler_band(8, "-1/8")["regime"], "hyperbolic")
        self.assertEqual(euler_band(20, "-1/8")["regime"], "hyperbolic")
        # A hyperbolic Euler ellipse is itself bounded.
        d = launch(0)
        d["masses"][2] = 32
        d["velocities"][:2] = [("8.03", 1, 0), ("-8.03", -1, 0)]
        self.assertEqual(classify(**d, refine=True).label, "BOUNDED")

    def test_tiny_crossing(self):
        d = launch()
        for perm in permutations(range(3)):
            x = {k: [row[p] for p in perm] for k, row in d.items()}
            ans = classify(**x, refine=True, precision=128)
            self.assertEqual(ans.label, "BOUNDED")
            self.assertEqual(ans.details["family"], "Euler-Bloch")
            self.assertEqual(
                set(ans.details["pair"]), {perm.index(j) + 1 for j in (0, 1)}
            )
            self.assertEqual(ans.distance_bounds, ("1/256", "640"))
        self.assertEqual(classify(**d, mode="analytic", refine=True).label, "UNKNOWN")
        self.assertEqual(classify(**d).label, "UNKNOWN")

    def test_velocity_boundary(self):
        self.assertEqual(classify(**launch("1e-24"), refine=True).label, "UNKNOWN")
        x = launch()
        x["velocities"][2] = ("1e-309", 0, "1e-300")
        self.assertNotEqual(classify(**x, refine=True).label, "BOUNDED")

    def test_scale_boost(self):
        d = launch()
        d["positions"] = [[4 * F(x) + 12 for x in r] for r in d["positions"]]
        d["velocities"] = [[F(x) / 2 - 1 for x in r] for r in d["velocities"]]
        self.assertEqual(classify(**d, refine=True).distance_bounds, ("1/64", "2560"))

    def test_budget(self):
        self.assertEqual(euler_band(8, "-1/128", cutoff=4)["regime"], "unresolved")
        self.assertNotIn("transverse_limit", euler_band(1, "-1/8", depth=1))

    def test_invalid(self):
        for a, b in [(0, "-1/2"), (1, 0), (1, "-.501"), (True, "-1/8")]:
            with self.assertRaises(ValueError):
                euler_band(a, b)
