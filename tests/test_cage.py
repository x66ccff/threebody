from fractions import Fraction as F
from itertools import permutations
from threebody import classify, miracle1
import unittest


def axial(k=F(1001, 1000), p=F(447, 151), z=0, v=F(1, 1000000)):
    return dict(
        masses=[4, 4, 4 * k],
        positions=[[1, 0, 0], [-1, 0, 0], [0, 0, z]],
        velocities=[[-p, 1, 0], [p, -1, 0], [0, 0, v]],
    )


class EulerBound(unittest.TestCase):
    def test_analytic_stays_separate(self):
        d = axial()
        self.assertEqual(classify(**d, mode="analytic", refine=True).label, "UNKNOWN")
        for bit in [64, 384]:
            r = classify(**d, precision=bit)
            self.assertEqual((r.label, r.details["family"]), ("BOUNDED", "Euler-32"))
            self.assertEqual(tuple(map(F, r.distance_bounds)), (F(1, 11), F(86)))
        d["velocities"][2][0] = F(1, 10**30)
        self.assertEqual(classify(**d).label, "UNKNOWN")

    def test_amplitude_and_width(self):
        a = axial(F(1), F(216, 73), 0, F(64, 10**7))
        self.assertEqual(classify(**a).label, "BOUNDED")
        a["velocities"][2][2] = F(65, 10**7)
        self.assertEqual(classify(**a).label, "UNKNOWN")
        for k in [F(1) - F(13, 8192), F(1) + F(13, 8192)]:
            import math

            p = F(round(math.sqrt(float(1 + 8 * k - F(47, 192))) * 10**9), 10**9)
            self.assertEqual(classify(**axial(k, p)).label, "BOUNDED")
            k += (1 if k > 1 else -1) * F(1, 10**20)
            self.assertEqual(classify(**axial(k, p)).label, "UNKNOWN")

    def test_transformations(self):
        d = axial(F(999, 1000), F(488, 165), F(1, 10**7))
        for perm in permutations(range(3)):

            def change(A, a, b):
                return [[a * x + b for x in A[i][::-1]] for i in perm]

            r = classify(
                [d["masses"][i] for i in perm],
                change(d["positions"], 4, 50),
                change(d["velocities"], F(1, 2), -3),
            )
            self.assertEqual(r.label, "BOUNDED")
            self.assertEqual(tuple(map(F, r.distance_bounds)), (F(4, 11), F(344)))

    def test_old_window(self):
        d = axial(1, F(55678, 18817), 0, F(41, 150536))
        self.assertEqual(classify(**d).details["family"], "Euler-119-central")

    def test_exact_ties(self):
        p = F(216, 73)
        for s, trials in [
            (3, [(0, None), (694, 1), (695, 3), (697, 2)]),
            (35, [(0, None), (786, 2), (-786, 1)]),
        ]:
            a = axial(1, p, 0, F(s, 10**7))
            initial = miracle1(**a)
            for j, who in trials:
                t = F(j, 1024)
                w = F(s, 10**7)
                d = 1 + (1 + p * p) * t * t
                a["velocities"][2] = [2 * w * t / d, 2 * p * w * t / d, w * (2 - d) / d]
                self.assertAlmostEqual(initial, miracle1(**a), places=13)
                r = classify(**a)
                self.assertEqual(r.single, who)
                self.assertEqual(
                    r.label, "BOUNDED" if who is None else "HYPERBOLIC_ESCAPE"
                )
                self.assertEqual(classify(**a, mode="analytic").label, "UNKNOWN")

    def test_large_departure(self):
        a = axial()
        a["velocities"][2][2] = F(6)
        self.assertNotEqual(classify(**a).label, "BOUNDED")
