"""Euler ellipses inside the spatial isosceles symmetry class.

Integer Sturm bounds for Bloch boundary conditions. No orbit integration.
Nonlinear consequences use the accompanying draft, pending review.
"""

from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from . import number
from ._rules import dot, norm2, cross, sub, roots, bits


def _sign(lam, elo, ehi, theta, n, scale):
    """Sign of trace - 2 cos(2 pi theta), or 0 if not resolved."""
    # Monotone LDL pivots for two finite Schur brackets. Represent
    # off-diagonal by a dyadic and pay its row error on the diagonal.
    i, j = theta.numerator, theta.denominator
    m, h = lam.numerator * j * j, lam.denominator
    off = int(scale * elo / 2)
    pad = -((-ehi * scale) // 1) - 2 * off
    tail = -((-ehi * scale) // 2)
    low = high = 1
    parity = 1
    for l in range(-n, n + 1):
        den = h * ((l * j + i) ** 2 - j * j)
        x = scale - (m * scale // den)
        a = x - 1 - pad - (tail if abs(l) == n else 0)
        b = x + pad
        if l != -n:
            a += (-off * off) // low
            b -= off * off // high
        if a <= 0 <= b:
            return 0
        low, high = a, b
        if high < 0:
            parity = -parity
    return parity


def _interval(k, lo, hi, depth, cap):
    b = 1 + 4 * k
    lam = 7 / b
    e0 = roots(1 + 2 * lo / b**2)[0]
    e1 = roots(1 + 2 * hi / b**2)[1]
    if not 0 < e0 <= e1 < 1:
        return None
    # n+1 and -n-1 are the first omitted indices.
    n = 3 + isqrt(int(lam / (1 - e1)))
    if n > cap:
        return None
    scale = 1 << 128

    def bracket(f):
        nonlocal n
        while True:
            sign = _sign(lam, e0, e1, f, n, scale)
            if sign or n >= cap:
                return sign
            n = min(cap, 2 * n)

    test = bracket(F(1, 2))
    if not test:
        return None
    if test < 0:
        return dict(regime="hyperbolic", cutoff=n)
    lower, upper = F(0), F(1, 2)
    for _ in range(depth):
        mid = (lower + upper) / 2
        s = bracket(mid)
        if not s:
            break
        if s > 0:
            upper = mid
        else:
            lower = mid
    if not lower:
        return dict(regime="unresolved", cutoff=n, turns=(lower, upper))
    return dict(regime="elliptic", cutoff=n, turns=(lower, upper))


def _size(k, lo, hi, ans):
    if not ans or ans["regime"] != "elliptic":
        return
    l, r = ans["turns"]
    # Lower bounds for the order 2 and 4 divisors.
    d = min(F(1), 8 * l, 8 * (F(1, 2) - r), 16 * max(l - F(1, 4), F(1, 4) - r))
    if d <= 0:
        return
    b = 1 + 4 * k
    u = (-hi) / b
    Amin = roots(b**2 + 2 * lo)[0]
    if Amin <= 0:
        return
    C = roots(1 + 7 / u)[1]
    T = C * roots(2 * C / d)[1]
    bound = max(10, 2 * b, 1 / u, 1 / Amin, 1 / d, T)
    N = 1
    while N < bound:
        N *= 2
    ans.update(scale=N, transverse_limit=F(1, N**138))


def euler_band(ratio, energy, *, depth=12, cutoff=4096):
    """Test transverse stability of one Euler ellipse, not arbitrary data.

    ratio = axial mass / mass of either equal primary, energy in the
    units of the research note, -1/2 <= energy < 0. The result refers
    to the isosceles invariant space at fixed energy and angular momentum.
    turns brackets arccos(trace/2)/(2*pi). Hyperbolic here describes a
    local multiplier and implies no global escape label. A transverse_limit
    when present is a conservative sufficient radius in normalized (w,y).
    See classify(..., mode="research", refine=True) for actual states.
    """
    k, E = number(ratio), number(energy)
    if k <= 0 or E < -F(1, 2) or E >= 0:
        raise ValueError("Need ratio > 0 and -1/2 <= energy < 0")
    if (
        type(depth) is not int
        or not 1 <= depth <= 64
        or type(cutoff) is not int
        or cutoff < 4
    ):
        raise ValueError("Use integer depth 1 to 64 and cutoff >=4")
    token = bits.set(192)
    try:
        ans = _interval(k, E, E, depth, cutoff)
        _size(k, E, E, ans)
        return ans or dict(regime="unresolved")
    finally:
        bits.reset(token)


def confinement(m, q, v):
    for i, j in combinations(range(3), 2):
        if m[i] != m[j]:
            continue
        n = 3 - i - j
        k = m[n] / m[i]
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
        U = dot(x, u) ** 2 / (norm2(x) * speed2)
        V = norm2(w) / speed2
        size = (
            z2 / r2 + r2 * V + z2 * U - 2 * dot(x, u) * dot(z, w) / (length**2 * speed2)
        )
        if not 0 < size <= F(1, 16**276):
            continue
        kin = (U + 1 / r2 + k * V / (2 + k)) / 2
        a, c = roots(1 / r2)
        b, d = roots(1 / (r2 + z2))
        if a * a * r2 == 1:
            c = a
        if b * b * (r2 + z2) == 1:
            d = b
        lo, hi = kin - c - 4 * k * d, kin - a - 4 * k * b
        if lo < -F(1, 2) or hi >= 0:
            continue
        band = _interval(k, lo, hi, 10, 4096)
        _size(k, lo, hi, band)
        if not band or "scale" not in band or size > band["transverse_limit"] ** 2:
            continue
        N = band["scale"]
        return dict(
            label="BOUNDED",
            family="Euler-Bloch",
            pair=[i + 1, j + 1],
            reason="local invariant curve in the isosceles subsystem, conditional on research estimates",
            scale=N,
            turns=[str(t) for t in band["turns"]],
            distance_lower=str(length / (2 * N)),
            distance_upper=str(5 * N * length),
        )
