import unittest
from fractions import Fraction as F
from itertools import permutations
from threebody import classify, miracle1, distance_data, first_distance_difference
from threebody._scale import positive_root, sign_sum, intersects, intersects_interval

q = [[1, -2, 1], [-2, 1, 1], [1, 1, -2]]
va = [[10, 1, -8], [-5, -14, 4], [-5, 13, 4]]
vb = [[-8, 1, 10], [-5, 4, -14], [13, -5, 4]]


def state(q, v):
    return dict(masses=[3888] * 3, positions=q, velocities=v)


class TestObservability(unittest.TestCase):
    def test_twins(self):
        a, b = state(q, va), state(q, vb)
        self.assertEqual(first_distance_difference(a, b), 5)
        self.assertEqual(miracle1(**a), miracle1(**b))
        self.assertEqual([distance_data(**x).skew for x in (a, b)], [-162, 162])
        for v, who in [(va, 3), (vb, 1)]:
            self.assertEqual(classify(**state(q, v), mode="analytic").label, "UNKNOWN")
            for p in permutations(range(3)):
                Q = [[4 * z + 3 for z in q[i][::-1]] for i in p]
                V = [[F(z, 2) - 1 for z in v[i][::-1]] for i in p]
                r = classify(**state(Q, V))
                self.assertEqual(r.single, p.index(who - 1) + 1)

    def test_orders(self):
        def compare(t, u):
            return first_distance_difference(
                state(t, u), state(t, [[-x for x in r] for r in u])
            )

        def rot(x):
            return [[b, -a, 0] for a, b, c in x]

        self.assertEqual(
            compare(
                [[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, -2, 0], [1, 0, 0]]
            ),
            3,
        )
        self.assertEqual(compare(q, rot(q)), 5)
        self.assertEqual(compare(q, q), 1)
        a = state(q, va)
        self.assertEqual(first_distance_difference(a, state(q, rot(q))), 2)
        self.assertEqual(first_distance_difference(a, state(q[::-1], [[0] * 3] * 3)), 2)
        self.assertEqual(
            first_distance_difference(a, state([[0, 0, 0], q[1], q[2]], vb)), 0
        )
        f = [[z - y, x - z, y - x] for x, y, z in q]
        self.assertIsNone(compare(q, f))
        self.assertIsNone(
            first_distance_difference(
                a, state([r[::-1] for r in q], [r[::-1] for r in va])
            )
        )
        with self.assertRaises(ValueError):
            first_distance_difference(a, dict(a, G=2))
        with self.assertRaises(ValueError):
            distance_data(**state([q[0], q[0], q[2]], va))

    def test_fourth(self):
        # Maps the orthogonal basis p,r to U,W with identical Gram matrices.
        def frame(s):
            p = (1, -1, 0)
            r = (1, 1, -2)
            U = [a + s * b + 1 for a, b in zip(p, r)]
            W = [-3 * s * a + 2 * s for a in p]
            return [[k * a - b for a, b in zip(U, W)] for k in (3, -3)] + [
                [2 * h for h in W]
            ]

        self.assertEqual(
            first_distance_difference(state(q, frame(1)), state(q, frame(-1))), 4
        )


class TestScale(unittest.TestCase):
    def test_sturm(self):
        # x (x-1)^2 (x-3)
        p = [0, -3, 7, -5, 1]
        self.assertEqual(sign_sum(p, [1]), 2)
        self.assertEqual(sign_sum(p, [-2, 1]), 0)
        self.assertEqual(sign_sum(p, [-1, 1]), 1)
        self.assertTrue(positive_root([1, -2, 1]))
        self.assertFalse(positive_root([0, 0, 2, 1]))
        self.assertTrue(positive_root([]))
        self.assertFalse(positive_root([0, 0, 1]))

    def test_joint(self):
        x = [(1, 0, 0), (-1, 0, 0), (0, 0, 0)] * 2
        y = [(2, 0, 0), (-2, 0, 0), (0, 0, 0), (3, 0, 0), (-3, 0, 0), (0, 0, 0)]
        self.assertTrue(intersects(x, y, 18, 0))
        self.assertFalse(intersects(x, y, 17, 0))
        self.assertTrue(intersects_interval(x, y, 16, 19, 0))
        self.assertFalse(intersects_interval(x, y, 16, 17, 0))
        self.assertTrue(intersects_interval(x, y, 18, 18, 0))
        self.assertFalse(intersects_interval(x, y, 19, 20, 0))
        with self.assertRaises(ValueError):
            intersects_interval(x, y, 2, 1, 0)
