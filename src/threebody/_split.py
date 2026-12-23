"""Local Euler escape directions for two equal end masses.

Research rule conditional on the two exit enclosures and comparison proof.
All inputs are exact fractions. The small unclassified strip around the
linear projection is essential outside the symmetry plane.
"""

from fractions import Fraction as F
from ._rules import sub, dot, norm2, cross
from ._channel import lower, upper

# Positive branch ejects the left (j) or right (i) endpoint.
BRANCH = {40800: 0, 43008: 1, 43677: 0, 43702: 1, 43712: 1}


def scale(a, r):
    return (r * a[0], r * a[1]) if r >= 0 else (r * a[1], r * a[0])


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def mul(a, b):
    # Both factors have nonnegative lower endpoints.
    return a[0] * b[0], a[1] * b[1]


def spectral(O):
    N = O + 7
    w = (lower(O), upper(O))
    A = O + 2 * N
    rad = N * (9 * N - 8 * O)
    L0 = (N - 2 * O + lower(rad)) / 2
    L1 = (N - 2 * O + upper(rad)) / 2
    l0, l1 = lower(L0), upper(L1)
    b = ((A - L1) / (2 * w[1] * l1), (A - L0) / (2 * w[0] * l0))
    # The coefficients include subtraction of the rotating-frame speed.
    ca = add((A / l1, A / l0), scale(mul(w, b), -1))
    cb = add(w, scale((b[0] / l1, b[1] / l0), -7))
    return ca, cb, b


def split(m, q, v):
    i, j, k = sorted(range(3), key=m.__getitem__)
    if m[i] != m[j]:
        return
    f = m[i] / 4
    K = m[k] / f
    row = next((n for n in BRANCH if abs(K - F(n, 2048)) <= F(1, 10**24)), None)
    if row is None:
        return
    O = K + 1
    mu = 8 * K / (8 + K)
    x, a = [tuple(t / 2 for t in sub(A[i], A[j])) for A in (q, v)]
    y, w = [tuple(z - (p + r) / 2 for z, p, r in zip(A[k], A[i], A[j])) for A in (q, v)]
    n = cross(x, a)
    r2, j2 = norm2(x), norm2(n)
    if not j2:
        return
    D = 8 * j2 + mu * dot(n, cross(y, w))
    if D <= 0:
        return
    h = D**2 / (64 * j2 * f * O)
    rho2 = 8 * ((r2 / h**2 - 1) ** 2 + h * dot(x, a) ** 2 / (f * r2))
    rho2 += mu * ((1 + 2 * O) * norm2(y) / h**2 + 2 * h * norm2(w) / f)
    if rho2 > F(1, 10**62):
        return
    chi2 = (
        mu
        * ((1 + 2 * O) * norm2(cross(y, n)) / h**2 + 2 * h * norm2(cross(w, n)) / f)
        / j2
    )
    if not chi2:
        # The existing analytical rules handle axial confinement.
        return
    t = cross(n, x)
    ca, cb, b = spectral(O)
    mag = (lower(j2), upper(j2))
    speed = scale((lower(h / f), upper(h / f)), h)
    fixed = add(scale(mul(mag, ca), dot(y, x)), scale(mul(speed, b), dot(w, t)))
    flip = add(scale(cb, dot(y, t)), scale(mul(speed, mag), dot(w, x)))
    cut2 = 10**24 * rho2 * chi2 * r2 * j2 * h**2 / mu

    def which(s):
        lo, hi = add(fixed, scale(flip, s))
        positive = lo > 0 and lo * lo > cut2
        negative = hi < 0 and hi * hi > cut2
        if not positive and not negative:
            return None
        return 1 + (i, j)[BRANCH[row] if positive else 1 - BRANCH[row]]

    who = which(1)
    if who is None:
        return
    reverse = which(-1)
    details = dict(
        label="HYPERBOLIC_ESCAPE",
        single=who,
        reason="Euler exit selected by the transverse velocity and position",
        mass_center=str(F(row, 2048)),
        normalized_radius_upper="1e-31",
    )
    if reverse is not None:
        details.update(both_time_directions=True, past_single=reverse)
    return details
