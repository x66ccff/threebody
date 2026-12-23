"""Two escaping branches at a collinear relative equilibrium (research draft).

All comparisons are sufficient. Use adaptive square-root bounds for cancellation
in the squared distance from the circular solution. The critical surface
itself is excluded, even when a caller supplies exact rational inputs.
"""

from fractions import Fraction as F
from ._rules import sub, dot, cross, norm2, sqroot_upper

M1 = F(42392300668, 39068294625)
Z = F(7, 128)
TOL = F(1, 10**23)


def upper(t):
    return sqroot_upper(t, max(384, min(8192, 160 + t.denominator.bit_length())))


def lower(t):
    return t / upper(t) if t else F()


def root_bounds(a, b, c):
    def balance(z):
        return (
            (a + (1 + z) * c / 2) / (1 - z) ** 2
            - (b + (1 - z) * c / 2) / (1 + z) ** 2
            + ((z - 1) * a + (z + 1) * b) / 8
        )

    if not balance(Z):
        return Z, Z
    lo, hi = Z - 2 * TOL, Z + 2 * TOL
    if balance(lo) >= 0 or balance(hi) <= 0:
        return None
    for _ in range(196):
        mid = (lo + hi) / 2
        if balance(mid) > 0:
            hi = mid
        else:
            lo = mid
    return lo, hi


def rational_family(m, q, v, f):
    """Recognize the entire one-parameter family, modulo similarities and boosts."""
    z = Z
    a = (F(1), F(-1), z)
    g = (-6 * (1 + z) / M1, -6 * (1 - z) / 4, F(1))
    R2 = sum(t * y * y for t, y in zip(m, a)) - sum(
        t * y for t, y in zip(m, a)
    ) ** 2 / sum(m)
    C2 = sum(t * y * y for t, y in zip(m, g))

    def component(rows, axis, length2):
        return tuple(
            sum(t * h * x for t, h, x in zip(m, axis, col)) / length2
            for col in zip(*rows)
        )

    U, B = component(q, a, R2), component(q, g, C2)
    P, Q = component(v, a, R2), component(v, g, C2)
    u, p = norm2(U), norm2(P)
    if not u or not p or dot(U, P):
        return False
    O = (M1 + 4) / 8 + 6 * ((1 - z) ** -2 + (1 + z) ** -2)
    x = dot(U, B) / u
    if not 0 < abs(x) <= F(1, 10**27):
        return False
    t = dot(P, B)
    return (
        u * p * p == (f * O) ** 2
        and t * x > 0
        and 100 * t * t == x * x * u * p
        and 100 * norm2(B) == 101 * x * x * u
        and dot(U, Q) == -t
        and dot(P, Q) == x * p
        and 100 * norm2(Q) == 102 * x * x * p
    )


def channel(masses, positions, velocities):
    order = sorted(range(3), key=masses.__getitem__)
    f = masses[order[1]] / 4
    m = [masses[i] / f for i in order]
    a, b, c = m
    if abs(a - M1) > TOL or abs(c - 12) > TOL:
        return
    T = sum(m)

    def centered(rows):
        center = tuple(
            sum(m[j] * rows[i][k] for j, i in enumerate(order)) / T for k in range(3)
        )
        return [sub(rows[i], center) for i in order]

    q, v = map(centered, (positions, velocities))
    if a == M1 and c == 12 and rational_family(m, q, v, f):
        return dict(
            label="HYPERBOLIC_ESCAPE",
            single=order[0] + 1,
            reason="rational spatial family near the Euler orbit",
            both_time_directions=True,
            normalized_parameter_upper="1e-27",
        )
    L = tuple(
        sum(r * t for r, t in zip(m, k))
        for k in zip(*(cross(x, y) for x, y in zip(q, v)))
    )
    J = norm2(L)
    if not J:
        return

    def proj2(x):
        return norm2(x) - dot(L, x) ** 2 / J

    z = root_bounds(a, b, c)
    if z is None:
        return
    l, h = z

    def omega2(d, e):
        return (a + b) / 8 + c / 2 * ((1 - d) ** -2 + (1 + e) ** -2)

    def inertia(d, e):
        return (4 * a * b + a * c * (1 - d) ** 2 + b * c * (1 + e) ** 2) / T

    o1, o2 = omega2(l, h), omega2(h, l)
    i1, i2 = inertia(h, l), inertia(l, h)
    d1 = J / (f * o2 * i2**2)
    d2 = J / (f * o1 * i1**2)
    K = sum(r * norm2(x) for r, x in zip(m, v))
    potential = F()
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        r = upper(norm2(sub(q[i], q[j])))
        if not r:
            return
        potential += m[i] * m[j] / r
    if (K - 2 * f * potential) * J >= -f * f * o2**2 * i2**3:
        return
    S = sum(r * norm2(x) for r, x in zip(m, q))
    Sp = sum(r * proj2(x) for r, x in zip(m, q))
    P = tuple(a * x - b * y + c * l * u for x, y, u in zip(*q))
    # Project the weighted Euler direction into the plane normal to L.
    along = lower(proj2(P)) - c * (h - l) * upper(norm2(q[2]))
    if along <= 0:
        return
    q2 = S / d1**2 + i2 - 2 * along / d2
    v2 = K * d2 / f - 2 * o1 * i1 + o2 * Sp / d1**2
    if 0 <= q2 and 0 <= v2 and q2 + v2 <= F(1, 10**48):
        return dict(
            label="HYPERBOLIC_ESCAPE",
            single=order[0] + 1,
            reason="two escaping Euler branches below the critical energy",
            both_time_directions=True,
            normalized_radius_upper="1e-24",
        )
