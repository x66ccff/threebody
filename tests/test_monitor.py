from fractions import Fraction as F
from itertools import islice
import unittest, math
from threebody import watch, gap_ceiling

circle = ([2, 2, ".5"], [(1, 0), (-1, 0), (0, 0)], [(0, 1), (0, -1), (0, 0)])
line = ([1] * 3, circle[1], [(0, 0)] * 3)


class TestMonitor(unittest.TestCase):
    def test_rotation(self):
        rows = list(islice(watch(*circle, step_budget=None), 160))
        self.assertEqual(len(rows), 160)
        previous = F(0)
        for r in rows:
            self.assertEqual(previous, r.time)
            self.assertFalse(r.alarm)
            lo, hi = r.distance_bounds
            self.assertTrue(0 < lo <= 1 <= 2 <= hi)
            self.assertGreater(r.until, r.time)
            previous = r.until

    def test_prefix_and_budget(self):
        self.assertEqual(len(list(watch(*circle, step_budget=0))), 1)
        for amount in [5, 70, 500]:
            rows = list(watch(*circle, step_budget=amount))
            self.assertLessEqual(rows[-1].steps_used, amount)
        d = ([1] * 3, [(0.125, 0), (0, 0), (0.25, 0)], line[2])
        a, b = list(islice(watch(*d, step_budget=0), 2))
        self.assertTrue(a.alarm)
        self.assertIsNone(a.distance_bounds)
        self.assertEqual((a.time, b.time, b.scale), (0, 0, 4 * a.scale))
        self.assertFalse(b.alarm)

    def test_collapse_before_singularity(self):
        # r''=-5/(4r^2), r(0)=1, r'(0)=0.
        T = math.pi / math.sqrt(10)
        rows = list(watch(*line, step_budget=800))
        self.assertTrue(any(r.alarm for r in rows))
        self.assertTrue(all(0 <= r.time <= r.until < T for r in rows))
        r = next(r for r in rows if r.alarm)
        self.assertTrue(0.85 < float(r.time) < 0.99)
        self.assertGreater(rows[-1].time, r.time)

    def test_spread(self):
        r = list(watch(*line[:2], [(4, 0), (-4, 0), (0, 0)], step_budget=320))
        self.assertTrue(any(x.alarm and x.time > 0 for x in r))
        p = [(x + 10**80, 0, 2) for x, y in circle[1]]
        v = [(0, y - F(1, 3), 0) for x, y in circle[2]]
        self.assertEqual(
            list(watch(circle[0], p, v, step_budget=19)),
            list(watch(*circle, step_budget=19)),
        )

    def test_bound(self):
        self.assertEqual(gap_ceiling([1] * 3, 2, 0), 2)
        self.assertTrue(11 < gap_ceiling([1] * 3, 2, 10) < 12)
        self.assertTrue(F("2.82") < gap_ceiling([1] * 3, 2, 10, energy=0) < 3)
        bound = gap_ceiling([1] * 3, 2, 10**8, energy=-1)
        self.assertTrue(182517 < bound < 182518)
        self.assertEqual(
            gap_ceiling([1] * 3, 2, 100, energy=-1),
            gap_ceiling([2] * 3, 2, 100, G="1/2", energy=-2),
        )

    def test_arch(self):
        # Exact Euler elliptic homographic orbit: r is the outer radius.
        # Endpoints are adjacent pericenters. Compare the actual peak.
        for a in [1, 5, 15, 100, 1000]:
            period = 2 * math.pi * math.sqrt(a**3 / (5 / 4))
            for energy in [None, -F(5, 4 * a)]:
                self.assertGreaterEqual(
                    gap_ceiling([1] * 3, 2, period + 1e-6, energy=energy), 4 * a - 2
                )

    def test_invalid(self):
        for masses in [[0, 1, 2], [1, 1], "111"]:
            with self.assertRaises(ValueError):
                gap_ceiling(masses, 2, 3)
        with self.assertRaises(ValueError):
            gap_ceiling([1] * 3, 0, 1)
        with self.assertRaises(ValueError):
            gap_ceiling([1] * 3, 2, -1)
        with self.assertRaises(ValueError):
            list(watch(*line, step_budget=True))
        with self.assertRaises(ValueError):
            list(watch([1] * 3, [(0, 0)] * 3, line[2]))
