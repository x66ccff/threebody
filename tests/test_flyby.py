import unittest
from fractions import Fraction as F
from itertools import permutations
from threebody import classify, flyby_estimate, planar_pair, miracle1, scalar_features


def invariants(state):
    m = state["masses"]
    x = [row[0] for row in state["positions"]]
    v = [row[1] for row in state["velocities"]]
    pairs = [(i, j, m[i] * m[j]) for i in range(3) for j in range(i)]
    L = sum(w * (x[i] - x[j]) * (v[i] - v[j]) for i, j, w in pairs) / sum(m)
    U = sum(w / abs(x[i] - x[j]) for i, j, w in pairs)
    K = sum(w * (v[i] - v[j]) ** 2 for i, j, w in pairs) / (2 * sum(m))
    return L, U, K


def incoming(radial="-.5", tangent=".5", R=16):
    return dict(
        masses=[F(1, 2)] * 3,
        positions=[(F(1, 2), 0), (-F(1, 2), 0), (R, 0)],
        velocities=[(0, F(1, 2)), (0, -F(1, 2)), (F(radial), F(tangent))],
    )


class TestFlyby(unittest.TestCase):
    def test_pair(self):
        a, b = planar_pair()
        self.assertEqual(a["masses"], [F(i, 276750) for i in [231777, 61997, 4788]])
        self.assertEqual(b["positions"], [(0, 0), (-F(23, 25), 0), (F(414, 25), 0)])
        self.assertAlmostEqual(miracle1(**a), miracle1(**b), places=12)
        for state in (a, b):
            features = scalar_features(**state)
            self.assertEqual(features["pair_rates"], (0, 0, 0))
            for name in ("flow", "stretch", "cubic_rate"):
                self.assertEqual(features[name], 0)

    def test_parameters(self):
        for a in ["1001/1000", "5/4", "3/2", "5/3", "1999/1000"]:
            for w in ["1/16", "1/400"]:
                x, y = planar_pair(a, w)
                self.assertEqual(x["masses"], y["masses"])
                self.assertEqual(x["velocities"], y["velocities"])
                self.assertEqual(invariants(x), invariants(y))
                L, U, K = invariants(x)
                self.assertEqual(U, 2 * K)
                self.assertEqual(L, U)
                self.assertEqual(classify(**x, mode="analytic").label, "BOUNDED")
                r = classify(**y, mode="analytic", refine=True)
                self.assertEqual((r.label, r.single), ("HYPERBOLIC_ESCAPE", 3))

    def test_invalid(self):
        for a, w in [(1, 0), (2, "1/18"), ("3/2", "1/15"), ("7/5", 0), (True, 0)]:
            with self.assertRaises(ValueError):
                planar_pair(a, w)

    def test_flyby(self):
        a = incoming()
        self.assertEqual(classify(**a, mode="analytic").label, "UNKNOWN")
        for perm in permutations(range(3)):
            b = {k: [row[i] for i in perm] for k, row in a.items()}
            for prec in [64, 384]:
                r = classify(**b, mode="analytic", refine=True, precision=prec)
                self.assertEqual(
                    (r.label, r.single), ("HYPERBOLIC_ESCAPE", perm.index(2) + 1)
                )
                self.assertTrue(r.details["incoming"])
                self.assertGreater(F(r.details["outer_floor"]), 9)
                self.assertLess(F(r.details["inner_cap"]), 2)
                lo, hi = map(F, r.details["speed_squared_bounds"])
                self.assertTrue(F(".3") < lo < F("5/16") < hi < F(".33"))

    def test_scaling(self):
        d = incoming()
        for length in (F("1e-10"), F("1e10")):
            d = incoming()
            d["positions"] = [[a * length + 311 for a in row] for row in d["positions"]]
            d["velocities"] = [[a * 2 - 10 for a in row] for row in d["velocities"]]
            r = classify(**d, G=4 * length, mode="analytic", refine=True)
            self.assertEqual(r.single, 3)
            self.assertGreater(F(r.details["outer_floor"]), 9 * length)

    def test_positive_energy(self):
        r = classify(**incoming(-1, ".04", 3000), mode="analytic", refine=True)
        self.assertTrue(r.details["incoming"])
        self.assertEqual(r.single, 3)

    def test_fails_safely(self):
        for d in [incoming(-1, 0, 3000), incoming("-.5", ".35"), incoming("-.1", ".1")]:
            self.assertNotEqual(
                classify(**d, mode="analytic", refine=True).label, "HYPERBOLIC_ESCAPE"
            )

    def test_spatial(self):
        d = dict(
            masses=[".3", ".7", ".125"],
            positions=[(".7", 0, 0), ("-.3", 0, 0), (16, 0, 0)],
            velocities=[(0, ".7", 0), (0, "-.3", 0), ("-.5", ".2", ".35")],
        )
        self.assertEqual(classify(**d, mode="analytic", refine=True).single, 3)

    def test_phase_formula(self):
        d = incoming()
        z = flyby_estimate(**d)
        self.assertTrue(z["phase_included"])
        self.assertEqual(z["point_mass"], 0.3125)
        self.assertEqual(z["quadrupole"], 1.5 / (8 * 16**3))
        self.assertEqual(z["phase"], -3 * 1.5 / (16 * 16**4))
        self.assertEqual(z["octupole"], 0)
        self.assertEqual(z["fourth_order"], 9 * 1.5 / (512 * 16**5))
        self.assertAlmostEqual(z["corrected"], 0.3124584900215268)

    def test_moments(self):
        # p=1, relative x=(1,0,0), u=(0,1.2,0), e=.44, pericenter on x.
        d = dict(
            masses=["1/4", "3/4", "1/3"],
            positions=[(".75", 0, 0), ("-.25", 0, 0), (20, 0, 0)],
            velocities=[(0, ".9", 0), (0, "-.3", 0), ("-.1", ".2", ".3")],
        )
        r = flyby_estimate(**d)
        self.assertFalse(r["phase_included"])
        e = 0.44
        A = 1 / (1 - e)
        self.assertAlmostEqual(r["inner_semimajor_axis"], A)
        self.assertAlmostEqual(
            r["quadrupole"], 0.25 * A**2 * (0.5 + 4.5 * e**2) / 20**3
        )
        self.assertAlmostEqual(
            r["octupole"], -0.125 * A**3 * 5 * e / 8 * (3 + 11 * e**2) / 20**4
        )
        swap = {k: [v[2], v[1], v[0]] for k, v in d.items()}
        self.assertEqual(flyby_estimate(**swap, single=1)["corrected"], r["corrected"])

    def test_predictor_rejects_radial(self):
        d = incoming()
        d["velocities"][:2] = [(0, 0)] * 2
        with self.assertRaises(ValueError):
            flyby_estimate(**d)
        with self.assertRaises(ValueError):
            flyby_estimate(**incoming(), single=0)

    def test_outgoing_arc_bounds_strict_and_tight(self):
        import math
        from fractions import Fraction as F
        from threebody._flyby import _outgoing_arc_bounds

        def exact(g):
            if g == 0:
                return math.pi / 4, math.pi / 2
            if g == 1:
                return 1 / 3, 1.0
            if g < 1:
                s = math.sqrt(1 - g * g)
                a = math.acos(g)
                return (a - g * s) / (2 * s**3), a / s
            s = math.sqrt(g * g - 1)
            l = math.acosh(g)
            return (g * s - l) / (2 * s**3), l / s

        for num, den in [(0, 1), (1, 5), (1, 2), (1, 1), (2, 1), (5, 1)]:
            g = F(num, den)
            i_ub, j_ub = _outgoing_arc_bounds(g)
            i_ex, j_ex = exact(float(g))
            self.assertGreaterEqual(float(i_ub), i_ex)
            self.assertGreaterEqual(float(j_ub), j_ex)
            if g > 0:
                self.assertLess(float(i_ub), math.pi / 4)

    def test_incoming_arc_bounds_strict_and_tight(self):
        import math
        from fractions import Fraction as F
        from threebody._flyby import _incoming_arc_bounds

        for num, den in [(1, 4), (1, 2), (1, 1), (2, 1)]:
            u0 = F(num, den)
            i_in, j_in = _incoming_arc_bounds(u0)
            uf = float(u0)
            i_ex = 0.5 * (math.atan(uf) + uf / (1.0 + uf * uf))
            j_ex = math.atan(uf)
            self.assertGreaterEqual(float(i_in), i_ex)
            self.assertGreaterEqual(float(j_in), j_ex)
            self.assertLessEqual(float(i_in), float(F(355, 113) / 4))
            self.assertLessEqual(float(j_in), float(F(355, 113) / 2))
