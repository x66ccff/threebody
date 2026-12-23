from fractions import Fraction as F
import unittest
from threebody import classify
from threebody._wide import wide


def launch(t=1, s=F("4e-11"), K=F(21), offset=0):
    t = F(t)
    x, z = 2 * t * s / (1 + t * t), (1 - t * t) * s / (1 + t * t)
    return dict(
        masses=[4, 4 + offset, K],
        positions=[[K + 1, 0, 0], [-K - 1, 0, 0], [0, 0, 0]],
        velocities=[[0, 1, 0], [0, -1, 0], [x, 0, z]],
    )


class WideTests(unittest.TestCase):
    def test_whole_circle(self):
        for t in ("-1", "-1e-500", "1e-500", "1", "1e1000", "1/2"):
            d = launch(t)
            res = classify(**d)
            self.assertEqual(res.single, 1 if F(t) < 0 else 2)
            self.assertEqual(res.details["past_single"], 3 - res.single)
            self.assertIn("energy_norm_limit", res.details)
        self.assertEqual(classify(**launch(0)).label, "BOUNDED")

    def test_distinct_masses(self):
        for n, who in [(40800, 1), (43008, 2), (43677, 1), (43702, 2), (43712, 2)]:
            d = launch(1, F("1e-12"), F(n, 2048) + F("1e-11"), F("1e-13"))
            r = classify(**d)
            self.assertEqual(r.single, who)
            self.assertEqual(r.details["past_single"], 3 - who)
        d = launch(1, F("1e-11"), offset=F("1e-11"))
        self.assertEqual(classify(**d).single, 2)
        self.assertEqual(classify(**d, mode="analytic").label, "UNKNOWN")

    def test_frame(self):
        d = launch("1/2")

        def tx(a, k):
            x, y, z = a
            return (
                k * z + 3,
                k * (3 * x + 4 * y) / F(5) - 4,
                k * (4 * x - 3 * y) / F(5) + 9,
            )

        idx = [2, 1, 0]
        res = classify(
            [d["masses"][i] for i in idx],
            [tx(d["positions"][i], 2) for i in idx],
            [tx(d["velocities"][i], -3) for i in idx],
            G=18,
        )
        self.assertEqual((res.single, res.details["past_single"]), (3, 2))

    def test_outside_circle(self):
        for i, j, y in [(3, 58, 2), (3, 111, 1), (162, 115, 1), (162, 116, 2)]:
            d = launch(F(j, 256), F(i, 2048))
            r = classify(**d)
            self.assertEqual(r.single, y)
            self.assertEqual(
                r.details.get("region"), "amplitude" + str(i) + "_" + str(j)
            )
            self.assertNotIn("energy_norm_limit", r.details)

    def test_guards(self):
        for d in (
            launch("111/256", F("3/2048")),
            launch(1, K=F(20)),
            launch(1, offset=F("1e-7")),
        ):
            self.assertNotIn("energy_norm_limit", classify(**d).details)
        d = launch(0)
        d["velocities"][2] = [F("-1.60519718829108e-11"), F("1e-11"), 0]
        self.assertNotIn("energy_norm_limit", classify(**d).details)


if __name__ == "__main__":
    unittest.main()
