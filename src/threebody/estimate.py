"""Finite-radius asymptotics for a distant perturber. Estimates never label an orbit."""

from decimal import Decimal, localcontext
from . import _parse
from ._rules import cross, dot, norm2, massavg, sub


def flyby_estimate(masses, positions, velocities, G=1, *, single=3):
    """Estimate the outer squared speed after a nearly parabolic distant pass.

    Specify the one-based index of the third body. Its distance and
    velocity are relative to the center of mass of the other two. They
    must initially form a nonradial, elliptic Kepler pair. Use a small
    initial outer Kepler energy and large closest approach compared with
    the inner semimajor axis. No finite domain of accuracy is guaranteed.

    All numerical fields are diagnostics in the supplied units. An
    estimate below zero suggests an outer turn, which need not imply
    bounded motion. A positive value does not establish escape. The
    phase term is included only for an exact circular, equal-mass pair
    with a coplanar third body. Use classify for sufficient conditions.
    """
    if type(single) is not int or single not in (1, 2, 3):
        raise ValueError("single must be 1, 2 or 3")
    m, q, v = _parse(masses, positions, velocities, G)
    k = single - 1
    i, j = (k + 1) % 3, (k + 2) % 3
    if any(q[l] == q[(l + 1) % 3] for l in range(3)):
        raise ValueError("Coincident positions")
    a, b = m[i], m[j]
    p = a + b
    x, u = sub(q[i], q[j]), sub(v[i], v[j])
    y = sub(q[k], massavg(q[i], q[j], a, b))
    w = sub(v[k], massavg(v[i], v[j], a, b))
    h = cross(x, u)
    if not norm2(h) or not norm2(y) or norm2(x) * norm2(u) ** 2 >= 4 * p * p:
        raise ValueError("Require a nonradial elliptic pair and nonzero outer radius")
    phase = (
        a == b
        and not dot(x, u)
        and norm2(x) * norm2(u) ** 2 == p * p
        and not dot(h, y)
        and not dot(h, w)
    )

    def dec(q):
        return Decimal(q.numerator) / Decimal(q.denominator)

    with localcontext() as ctx:
        ctx.prec = 52
        M = dec(sum(m))
        eta = dec(a * b / p**2)
        r, R = dec(norm2(x)).sqrt(), dec(norm2(y)).sqrt()
        H = dec(norm2(h)).sqrt()
        A = (2 * r + dec(norm2(x) * norm2(u) / p)) / dec(
            4 - norm2(x) * norm2(u) ** 2 / p**2
        )
        g = dec(norm2(h) / p) / A
        eN = (
            (dec(norm2(u) / p) - 1 / r) * dec(dot(x, y))
            - dec(dot(x, u) * dot(u, y) / p)
        ) / R
        proj = 1 - dec(dot(h, y) ** 2 / (norm2(y) * norm2(h)))
        t2 = A**2 * (g * proj + 5 * eN**2) / 2
        trace = A**2 * (1 + 3 * (1 - g) / 2)
        t3 = -5 * A**3 * eN * (3 * g * proj + 7 * eN**2) / 8
        t31 = -5 * A**3 * eN * (4 + 3 * (1 - g)) / 8
        c2 = M * eta * (3 * t2 - trace) / R**3
        c3 = M * eta * dec((b - a) / p) * (5 * t3 - 3 * t31) / R**4
        S = dec(norm2(y) * norm2(w) ** 2 - 4 * sum(m) ** 2) / (
            R * (R * dec(norm2(w)) + 2 * M)
        )
        J2 = dec(norm2(cross(y, w)))
        K = J2 / (M + max(Decimal(0), M * M + S * J2).sqrt())
        c4 = F = Decimal(0)
        if phase:
            cos = dec(dot(x, y)) / (r * R)
            sin = dec(dot(cross(y, x), h)) / (R * r * H)
            vr = dec(dot(y, w)) / R
            vt = dec(dot(cross(y, w), h)) / (R * H)
            c4 = 9 * M * A**4 / (512 * R**5)
            F = (
                3
                * M
                * A**2
                / (16 * R**4 * (dec(p) / A**3).sqrt())
                * (-6 * vr * sin * cos - 2 * vt * (cos**2 - sin**2))
            )
        return dict(
            single=single,
            inner_semimajor_axis=float(A),
            kepler_pericenter=float(K),
            point_mass=float(S),
            quadrupole=float(c2),
            octupole=float(c3),
            phase_included=phase,
            phase=float(F),
            fourth_order=float(c4),
            corrected=float(S - c2 - c3 - c4 - F),
        )
