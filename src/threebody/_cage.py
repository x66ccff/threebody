"""Conditional confinement in the spatial isosceles problem.

All inputs have effective masses G*m. Comparisons include the boundary.
Analytic hypotheses and interval computations require independent review.
"""

from fractions import Fraction as F
from itertools import combinations
from ._rules import dot, cross, norm2, sub
from ._barrier import Radical


def sum_below(a, b, t):
    """sqrt(a) + sqrt(b) <= t, with nonnegative radicands."""
    d = t * t - a - b
    return t >= 0 and d >= 0 and d * d >= 4 * a * b


def cage(m, q, v):
    for i, j in combinations(range(3), 2):
        if m[i] != m[j]:
            continue
        n = 3 - i - j
        k = m[n] / m[i]
        if abs(k - 1) > F(13, 8192) and min(
            abs(k - F(a, 100)) for a in (95, 98, 102, 105)
        ) > F(1, 1 << 30):
            continue
        x, u = [tuple(t / 2 for t in sub(A[i], A[j])) for A in (q, v)]
        z, w = [
            tuple(t - (l + r) / 2 for t, l, r in zip(A[n], A[i], A[j])) for A in (q, v)
        ]
        J2 = norm2(cross(x, u))
        if not J2 or any(dot(a, b) for a in (x, u) for b in (z, w)):
            continue
        g = m[i] / 4
        length = J2 / g
        speed2 = g / length
        r2 = norm2(x) / length**2
        z2 = norm2(z) / length**2
        p2 = dot(x, u) ** 2 / (norm2(x) * speed2)
        v2 = norm2(w) / speed2
        kin = (p2 + 1 / r2 + k * v2 / (2 + k)) / 2
        W2 = z2 / r2
        Y2 = r2 * v2 + z2 * p2 - 2 * dot(x, u) * dot(z, w) / (length**2 * speed2)
        weight = (
            F(69, 100)
            if F(991, 1000) ** 2 <= 1 / r2 <= F(1009, 1000) ** 2
            else F(95, 100)
        )
        if not sum_below(25 * W2, weight**2 * Y2, F(19, 100000)):
            continue
        H = Radical((1 / r2, 1 / (r2 + z2)), {0: kin, 1: F(-1), 2: -4 * k})

        def near(center, eps):
            return (H - center - eps).sign() <= 0 and (H - center + eps).sign() >= 0

        tag = None
        if abs(k - 1) <= F(1, 1 << 28) and near(F(-47, 384), F(1, 1 << 28)):
            tag = "Euler-119-central"
        elif min(abs(k - F(a, 100)) for a in (95, 98, 102, 105)) <= F(
            1, 1 << 30
        ) and near(F(-1, 8), F(1, 1 << 30)):
            tag = "Euler-119-side"
        elif (
            abs(k - 1) <= F(13, 8192)
            and near(F(-47, 384), F(1, 8192))
            and sum_below(25 * W2, weight**2 * Y2, F(443, 10**8))
        ):
            tag = "Euler-32"
        if tag:
            return dict(
                label="BOUNDED",
                family=tag,
                pair=[i + 1, j + 1],
                ratio=str(k),
                distance_lower=str(length / 11),
                distance_upper=str(86 * length),
                height_upper=str(length / 400),
                reason="invariant curve near an Euler orbit, conditional on research estimates",
            )
    return None
