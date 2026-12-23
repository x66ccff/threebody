from fractions import Fraction as F
import unittest
from threebody import classify, miracle1
from threebody._split import split


def state(a, b=0, z=0, K=F(21)):
    O = K + 1
    return dict(
        masses=[4, 4, K],
        positions=[[O, 0, 0], [-O, 0, 0], [0, 0, 0]],
        velocities=[[0, 1, 0], [0, -1, 0], [F(a), F(b), F(z)]],
    )


class TestEulerSplit(unittest.TestCase):
    def test_fixed_score(self):
        e = F("1e-35")
        values = []
        for t, who in [
            (F(-1), 1),
            (F("-1e-500"), 1),
            (F(0), None),
            (F("1e-500"), 2),
            (F(1), 2),
        ]:
            d = state(e * 2 * t / (1 + t * t), z=e * (1 - t * t) / (1 + t * t))
            values.append(miracle1(**d))
            r = classify(**d)
            self.assertEqual(r.single, who)
            self.assertEqual(r.label, "HYPERBOLIC_ESCAPE" if who else "BOUNDED")
            if who:
                self.assertEqual(r.details["past_single"], 3 - who)
        self.assertEqual(len(set(values)), 1)

    def test_exits(self):
        for n, p in [(40800, 1), (43008, 2), (43677, 1), (43702, 2), (43712, 2)]:
            for offset in [F(0), F(1, 10**25)]:
                for sign in [-1, 1]:
                    r = classify(**state(sign * F("1e-38"), K=F(n, 2048) + offset))
                    self.assertEqual(r.single, p if sign > 0 else 3 - p)
                    self.assertEqual(r.details["past_single"], 3 - r.single)

    def test_shear(self):
        for a, b, who in [(1, -1, 1), (-1, 1, 2), (-2, 1, 1), (2, -1, 2)]:
            r = classify(**state(a * F("1e-37"), b * F("1e-37")))
            self.assertEqual(r.single, who)

    def test_transform(self):
        d = state("1e-36")

        def act(row, k):
            x, y, z = row
            return [k * z + 4, k * y - 8, k * x + 17]

        idx = [2, 1, 0]
        r = classify(
            [d["masses"][i] for i in idx],
            [act(d["positions"][i], 2) for i in idx],
            [act(d["velocities"][i], 3) for i in idx],
            G=18,
        )
        self.assertEqual((r.single, r.details["past_single"]), (2, 3))

    def test_displaced(self):
        d = state(0)
        d["positions"][2][0] = F("-1e-35")
        r = classify(**d)
        self.assertEqual((r.single, r.details["past_single"]), (1, 1))

    def test_guards(self):
        for d in [
            state("1e-28"),
            state("1e-36", K=F(22)),
            state("-1.60519718829108021675637193653e-36", b="1e-36"),
        ]:
            self.assertIsNone(
                split(
                    list(map(F, d["masses"])),
                    [tuple(map(F, q)) for q in d["positions"]],
                    [tuple(map(F, v)) for v in d["velocities"]],
                )
            )
        self.assertEqual(classify(**state("1e-37"), mode="analytic").label, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
