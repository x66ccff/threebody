"""A sufficient escape test including initially tangential departures.

All comparisons use rational outward bounds. See arc.pdf for the proof draft.
"""

from fractions import Fraction as F
from itertools import combinations
from ._rules import dot, norm2, sub, massavg, roots, cross, bits, precision


def energy_hi(m, q, v):
    """Upper bound on center-of-mass energy in effective mass units."""
    return sum(
        m[i]
        * m[j]
        * (norm2(sub(v[i], v[j])) / (2 * sum(m)) - 1 / roots(norm2(sub(q[i], q[j])))[1])
        for i, j in combinations(range(3), 2)
    )


def short(x, up):
    """Short outward dyadic bound for positive rational numbers."""
    n, d = x.numerator, x.denominator
    shift = 52 + d.bit_length() - n.bit_length()
    unit = F(1, 1 << shift) if shift >= 0 else F(1 << (-shift))
    return str(unit * (-((-x) // unit) if up else x // unit))


def angular(m, q, v):
    E = energy_hi(m, q, v)
    M = sum(m)
    fallback = None
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        a, b, c = m[i], m[j], m[k]
        p = a + b
        eta, nu = a * b / p**2, c * p / M
        x, u = sub(q[i], q[j]), sub(v[i], v[j])
        y = sub(q[k], massavg(q[i], q[j], a, b))
        w = sub(v[k], massavg(v[i], v[j], a, b))
        yw = dot(y, w)
        V2 = norm2(w)
        if not V2:
            continue
        R, T = roots(norm2(y))
        r = roots(norm2(x))[1]
        floor = R if yw >= 0 else R * F(49, 50)
        if floor <= 4 * r or R * V2 <= 2 * M:
            continue
        if yw >= 0:
            angle = yw / (T * roots(V2)[1])
        else:
            # Dividing a negative numerator by a smaller positive
            # denominator gives a lower cosine bound.
            angle = yw / (R * roots(V2)[0])
            if angle < F(-1, 8):
                continue
        neg2 = min(0, angle) ** 2
        H2 = norm2(cross(x, u))
        # A cap larger than the osculating binary's energetic radius
        # often works. A failed trial only leaves the case undecided.
        trials = [r * F(n, 20) for n in (21, 25, 30, 35, 40, 42, 45, 50, 60, 80)]
        base = nu * (V2 - 2 * M / R) / 2 - E
        if base > 0:
            trials.extend(
                max(r, a * b / base) * t for t in (F(101, 100), F(105, 100), F(11, 10))
            )
        trials.append(floor / 4)
        for D in sorted(set(trials)):
            if D <= r or floor < 4 * D:
                continue
            gap = R - max(a, b) * D / p
            penalty = M * eta * D**2 * (23 - 20 * angle + 200 * neg2) / gap**3
            lower = V2 - 2 * M / R - penalty
            if lower <= 0 or (nu * lower / 2 - E) * D <= a * b:
                continue
            if (
                4 * M * gap**3 * H2
                > 9 * c * c * D**4 * (4 - 3 * angle + 16 * neg2) ** 2
            ):
                return dict(
                    label="HYPERBOLIC_ESCAPE",
                    single=k + 1,
                    reason="outgoing speed and direction bound",
                    inner_cap=short(D, True),
                    speed_squared_bounds=[
                        short(lower, False),
                        short(V2 - 2 * M / T + penalty, True),
                    ],
                )
            fallback = dict(
                label="NOT_BOUNDED", reason="outgoing speed bound or future singularity"
            )
    return fallback


def _cube_upper(x):
    # Bisection over integers with a scale chosen for relative accuracy.
    k = max(
        0, precision() + (x.denominator.bit_length() - x.numerator.bit_length()) // 3
    )
    z = (x.numerator << (3 * k)) // x.denominator
    lo, hi = 0, 1 << ((z.bit_length() + 2) // 3)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**3 <= z:
            lo = mid
        else:
            hi = mid
    return F(hi, 1 << k)


def distance_envelope(masses, positions, velocities, elapsed, G=1, *, precision=128):
    """Upper bound on every distance if future motion is globally sublinear.

    For strictly negative internal energy. Returns a Fraction. If an independently
    established lower bound d on ANY distance at time t>0 exceeds the result U,
    permanent boundedness is excluded. For a global orbit (d-U)/t then bounds
    the limiting diameter speed from below. The envelope alone gives no label.
    """
    from . import _parse, number

    if type(precision) is not int or not 64 <= precision <= 4096:
        raise ValueError("precision must be an integer from 64 to 4096")
    t = number(elapsed)
    if t < 0:
        raise ValueError("elapsed time must be nonnegative")
    m, q, v = _parse(masses, positions, velocities, G)
    edges = list(combinations(range(3), 2))
    if any(q[i] == q[j] for i, j in edges):
        raise ValueError("initial collision")
    token = bits.set(precision)
    try:
        E = energy_hi(m, q, v)
        if E >= 0:
            raise ValueError(
                "strictly negative internal energy required at this precision"
            )
        B = sum(m[i] * m[j] for i, j in edges) / (-E)
        D = max(roots(norm2(sub(q[i], q[j])))[1] for i, j in edges)
        z = max(B, D - B)
        y = roots(z**3)[1] + 3 * roots(sum(m) / 2)[1] * t
        return 2 * B + _cube_upper(y * y)
    finally:
        bits.reset(token)


def growth_index(masses, distances, elapsed, G=1):
    """Dimensionless statistic for two or three distinct pairs at one epoch.

    Return 2 * max(distances)**3 / (9 * G * sum(masses) * elapsed**2).
    For global negative-energy solutions, at doubling times it tends to infinity
    in linear escape and to 1 in parabolic escape. Otherwise liminf <= 1/9.
    One reading, or any finite run, is not a classification.
    """
    from . import number

    if isinstance(masses, (str, bytes, dict)) or isinstance(
        distances, (str, bytes, dict)
    ):
        raise ValueError("provide three masses and two or three pair distances")
    m = list(map(number, masses))
    r = list(map(number, distances))
    t, g = number(elapsed), number(G)
    if len(m) != 3 or len(r) not in (2, 3) or min(m + r + [t, g]) <= 0:
        raise ValueError(
            "positive masses, two or three positive distances, time and G required"
        )
    return 2 * max(r) ** 3 / (9 * g * sum(m) * t * t)
