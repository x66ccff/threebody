"""Decide a Newton-similarity tube over a closed effective mass interval.

All inputs are rational. The orthogonal transform acts on positions and
velocities together. No numerical minimization, equality tolerance or SVD.
"""

from fractions import Fraction as F
from math import gcd, lcm
from ._rules import dot, norm2
from ._barrier import add, prod, scale, trim


def _primitive(p):
    p = trim(list(p))
    if not p:
        return []
    d = lcm(*(v.denominator for v in p))
    a = [int(v * d) for v in p]
    g = gcd(*a)
    return [v // g for v in a]


def _neg_rem(a, b):
    """Negative polynomial remainder, up to a strictly positive factor."""
    a = list(a)
    k = abs(b[-1])
    while len(a) >= len(b):
        m = len(a) - len(b)
        t = a[-1] if b[-1] > 0 else -a[-1]
        g = gcd(k, t)
        a = scale(a, k // g)
        for j, z in enumerate(b):
            a[m + j] -= z * (t // g)
        a = _primitive(a)
    return [-v for v in a]


def positive_root(p):
    """Sturm variations at 0+ and infinity. Includes roots of even order."""
    p = _primitive(p)
    if not p:
        return True
    while p[0] == 0:
        p.pop(0)
    if p[0] * p[-1] < 0:
        return True
    return sign_sum(p, [1]) > 0


def sign_sum(p, g):
    """Sum sign(g) on distinct positive real roots of nonzero p."""
    p = _primitive(p)
    if not p:
        raise ValueError("nonzero root polynomial required")
    dp = [i * p[i] for i in range(1, len(p))]
    q = _primitive(prod(dp, g)) if dp and g else []
    if len(q) >= len(p):
        q = [-x for x in _neg_rem(q, p)]
    left, right = [], []
    while p:
        left.append(next(x for x in p if x) > 0)
        right.append(p[-1] > 0)
        if not q:
            break
        p, q = q, _neg_rem(p, q)

    def changes(signs):
        return sum(a != b for a, b in zip(signs, signs[1:]))

    return changes(left) - changes(right)


def _inner(a, b):
    z = []
    for x, y in zip(a, b):
        if x and y:
            z = add(z, prod(x, y))
    return z


def _cross(a, b):
    def mul(x, y):
        return prod(x, y) if x and y else []

    return [
        add(mul(a[i], b[j]), scale(mul(a[j], b[i]), -1))
        for i, j in ((1, 2), (2, 0), (0, 1))
    ]


def equations(X, Y, mu, limit2):
    """X and Y have three centered positions then three centered velocities."""
    energy = lambda Z: sum(map(norm2, Z))
    mu = F(mu)
    t = [
        mu**2 * energy(X[:3]) / 2,
        0,
        0,
        0,
        (F(energy(Y)) - limit2) / 2,
        0,
        F(energy(X[3:])) / 2,
    ]
    # s^4 times (mu/s^2 Q, sV)^T Y
    a, b, c = [
        [trim([0, 0, mu * dot(u[:3], v[:3]), 0, 0, dot(u[3:], v[3:])]) for v in zip(*Y)]
        for u in zip(*X)
    ]
    p, q, det = invariants(a, b, c)
    d = add(prod(t, t), scale(p, -1))
    f = add(prod(d, d), scale(q, -4))
    g = scale(prod(det, t), 8) if det else []
    yield add(f, scale(g, -1))
    if g:
        yield add(f, g)


def invariants(a, b, c):
    p = add(add(_inner(a, a), _inner(b, b)), _inner(c, c))
    u, v, w = _cross(a, b), _cross(b, c), _cross(c, a)
    q = add(add(_inner(u, u), _inner(v, v)), _inner(w, w))
    return p, q, _inner(u, c)


def intersects(X, Y, mu, limit2):
    if mu <= 0 or limit2 < 0 or not any(map(norm2, X[:3])):
        raise ValueError(
            "positive mass multiplier, nonnegative limit and nonzero shape required"
        )
    return any(positive_root(p) for p in equations(X, Y, mu, limit2))


def interior_polynomials(X, Y, lo, hi, limit2):
    """k=speed/length. The tangent condition has degree at most eight."""
    A = [sum(map(norm2, X[:3])), 0, sum(map(norm2, X[3:]))]
    B = sum(map(norm2, Y)) - limit2
    ab = scale(A, B)
    rows = [
        [trim([dot(u[:3], v[:3]), dot(u[3:], v[3:])]) for v in zip(*Y)] for u in zip(*X)
    ]
    p, q, det = invariants(*rows)
    d = add(ab, scale(p, -1))
    f = add(prod(d, d), scale(q, -4))
    P = add(prod(f, f), scale(prod(ab, prod(det, det)), -64))
    a3 = prod(A, prod(A, A))
    b3 = [0, 0, 0, 0, B**3]
    lower = add(b3, scale(a3, -(lo**2)))
    upper = add(scale(a3, hi**2), scale(b3, -1))
    return P, prod(lower, upper)


def intersects_interval(X, Y, lo, hi, limit2):
    """Existence in the centered Frobenius ball, including either mass edge.

    For fixed k the loss is A*l^2-2*S*l+B with S a nuclear norm.
    The two roots have geometric mean sqrt(B/A). If neither mass edge
    fits, any feasible ray contains that mean. At the first feasible k
    the quadratic has to be tangent. Read the proof in transfer-notes.md.
    """
    if not 0 < lo <= hi:
        raise ValueError("positive closed multiplier interval required")
    if intersects(X, Y, lo, limit2):
        return True
    if hi == lo or not any(map(norm2, X[3:])):
        return False
    if intersects(X, Y, hi, limit2):
        return True
    if sum(map(norm2, Y)) <= limit2:
        # Loss starts nonpositive. Feasibility implies a feasible lower edge.
        return False
    p, g = interior_polynomials(X, Y, lo, hi, limit2)
    if not p:
        # Every ray is feasible at its geometric mean. If such a mean is
        # admissible, continuity from k=0 already gives a lower-edge fit.
        return False
    n = sign_sum(p, [1])
    # n + sum sign(g) counts interior roots twice and edge roots once.
    return n > 0 and n + sign_sum(p, g) > 0
