from fractions import Fraction as F
import unittest
from threebody import classify
from threebody._channel import M1, Z, channel
from threebody._rules import sqroot_upper


def launch(x=F(1, 10**26), a=M1, spatial=True):
    x = F(x)
    z = Z
    m = [a, F(4), F(12)]
    g = [-6 * (1 + z) / a, -6 * (1 - z) / 4, F(1)]
    O = (a + 4) / 8 + 6 * ((1 - z) ** -2 + (1 + z) ** -2)
    w = sqroot_upper(O, 350)
    y = x / 10 if spatial else F()
    q = [(r + x * u, y * u, F()) for r, u in zip([1, -1, z], g)]
    v = [(-w * b, w * r, y * u) for (r, b, _), u in zip(q, g)]
    return dict(masses=m, positions=q, velocities=v)


class ChannelTests(unittest.TestCase):
    def test_exact_curve(self):
        for x in (F(-1, 10**2000), F(1, 10**27), F(0)):
            m, g = M1, [-6 * (1 + Z) / M1, -6 * (1 - Z) / 4, F(1)]
            O = (m + 4) / 8 + 6 * ((1 - Z) ** -2 + (1 + Z) ** -2)
            q = [(O * (r + x * u), O * x * u / 10, 0) for r, u in zip([1, -1, Z], g)]
            v = [(-y / O, h / O, y / O) for h, y, _ in q]
            r = classify([m, 4, 12], q, v)
            if x:
                self.assertEqual(r.details["normalized_parameter_upper"], "1e-27")
                self.assertEqual(r.single, 1)
                v[0] = (v[0][0], v[0][1], -v[0][2])
                self.assertNotIn(
                    "normalized_parameter_upper", classify([m, 4, 12], q, v).details
                )
            else:
                self.assertEqual(r.label, "BOUNDED")

    def test_late_escape(self):
        for x in [F(1, 10**26), F(-1, 10**26), F(1, 10**42)]:
            d = launch(x)
            r = classify(**d)
            self.assertEqual((r.label, r.single), ("HYPERBOLIC_ESCAPE", 1))
            self.assertTrue(r.details["both_time_directions"])
            self.assertEqual(classify(**d, mode="analytic").label, "UNKNOWN")

    def test_perturbed_mass(self):
        d = launch(a=M1 + F(1, 10**31))
        self.assertTrue(classify(**d).details["both_time_directions"])

    def test_transforms(self):
        d = launch()

        def change(row, s):
            x, y, z = row
            return [3 + s * z, -4 + s * x, 6 + s * y]

        idx = [2, 0, 1]
        r = classify(
            [d["masses"][i] for i in idx],
            [change(d["positions"][i], 2) for i in idx],
            [change(d["velocities"][i], -3) for i in idx],
            G=18,
        )
        self.assertEqual(r.single, 2)
        self.assertTrue(r.details["both_time_directions"])

    def test_guards(self):
        for d in [launch(0), launch(F(1, 10**19)), launch(a=M1 + F(1, 10**20))]:
            self.assertIsNone(channel(**d))
        d = launch()
        d["velocities"][0] = tuple(t + F(3, 10**25) for t in d["velocities"][0])
        self.assertIsNone(channel(**d))


if __name__ == "__main__":
    unittest.main()
