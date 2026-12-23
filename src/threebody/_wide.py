"""Energy coordinates near five Euler solutions.

Compute enclosures only. The outward rounding below is independent of
the user's floating point environment. A failed comparison is inconclusive.
"""

from fractions import Fraction as F
from math import isqrt
from ._rules import dot, cross, norm2, sub
from ._split import BRANCH


def roundout(x, up=False):
    if not x:
        return F(0)
    n, d = x.numerator, x.denominator
    e = d.bit_length() - abs(n).bit_length() + 224
    if e > 0:
        n <<= e
    else:
        d <<= -e
    v = -((-n) // d) if up else n // d
    return F(v, 1 << e) if e > 0 else F(v << -e)


def sqrtbound(x, up):
    if x <= 0:
        return F()
    e = (x.denominator.bit_length() - x.numerator.bit_length()) // 2 + 224
    y = x * (1 << (2 * e)) if e > 0 else x / (1 << (-2 * e))
    t = isqrt(y.numerator // y.denominator) + int(up)
    return F(t, 1 << e) if e > 0 else F(t << -e)


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, l, h=None):
        self.lo = roundout(l)
        self.hi = roundout(l if h is None else h, True)

    def __add__(self, y):
        if not isinstance(y, I):
            return I(self.lo + y, self.hi + y)
        return I(self.lo + y.lo, self.hi + y.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, y):
        return self + -y

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        if isinstance(y, I):
            p = (self.lo * y.lo, self.hi * y.lo, self.lo * y.hi, self.hi * y.hi)
        else:
            p = (self.lo * y, self.hi * y)
        return I(min(p), max(p))

    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0:
            raise ZeroDivisionError
        return I(1 / self.hi, 1 / self.lo)

    def __truediv__(self, y):
        return self * (y if isinstance(y, I) else I(y)).inv()

    def __rtruediv__(self, y):
        return self.inv() * y

    def root(self):
        if self.hi < 0:
            raise ZeroDivisionError
        return I(sqrtbound(self.lo, False), sqrtbound(self.hi, True))


def sq(t):
    return t * t


def root(m, M, k):
    if m == M:
        return I(0)

    def balance(z):
        return (
            (m + (1 + z) * k / 2) / (1 - z) ** 2
            - (M + (1 - z) * k / 2) / (1 + z) ** 2
            + ((z - 1) * m + (z + 1) * M) / 8
        )

    h = F(1, 10**10)
    l = -h
    if not balance(l) < 0 < balance(h):
        raise ZeroDivisionError
    for _ in range(176):
        z = (l + h) / 2
        if balance(z) > 0:
            h = z
        else:
            l = z
    return I(l, h)


def wide(mass, q, v):
    i, j, k = sorted(range(3), key=mass.__getitem__)
    f = (mass[i] + mass[j]) / 8
    m, M, K = (mass[a] / f for a in (i, j, k))
    if M - m > F(2, 10**10):
        return
    row = next((n for n in BRANCH if abs(K - F(n, 2048)) <= F(1, 10**10)), None)
    if row is None:
        return
    try:
        return _project(q, v, i, j, k, m, M, K, f, row)
    except ZeroDivisionError:
        return


def _project(q, v, i, j, k, m, M, K, f, row):
    d = root(m, M, K)
    left = 1 / (1 - d)
    right = 1 / (1 + d)
    O = (m + M) / 8 + K / 2 * (sq(left) + sq(right))
    N = (m + M) / 8 + (m + K) * sq(left) * left + (M + K) * sq(right) * right - O
    A = O + 2 * N
    B = N - O
    w = O.root()
    L = (N - 2 * O + (N * (9 * N - 8 * O)).root()) / 2
    l = L.root()
    b = (A - L) / (2 * w * l)
    D = 2 * l + 2 * B * sq(b) / l
    T = (m - M + d * K) / (m + M + K)
    R = (m * sq(1 - T) + M * sq(-1 - T) + K * sq(d - T)).root()
    C = (K + K * K / 4 * (sq(1 + d) / m + sq(1 - d) / M)).root()

    def components(rows):
        if m == M:
            return (
                tuple(R * (t / 2) for t in sub(rows[i], rows[j])),
                tuple(
                    (K / C) * (t - (a + b) / 2)
                    for t, a, b in zip(rows[k], rows[i], rows[j])
                ),
            )
        r, s = sub(rows[i], rows[k]), sub(rows[j], rows[k])
        return (
            tuple(((1 - T) * m * a - (1 + T) * M * c) / R for a, c in zip(r, s)),
            tuple(-K * ((1 + d) * a + (1 - d) * c) / (2 * C) for a, c in zip(r, s)),
        )

    x, y = components(q)
    a, g = components(v)
    n = cross(x, a)
    J = norm2(n).root()
    jz = J + dot(n, cross(y, g)) / J
    if jz.lo <= 0:
        return
    h = sq(jz) / (f * O * sq(sq(R)))
    r = norm2(x).root()
    dr = r / h - R
    cap = F(6, 10**11) if row == 43702 else F(5, 10**10)
    if dr.lo > cap or dr.hi < -cap:
        return
    speed = (h / f).root()

    def project(vec):
        return dot(vec, x) / r, dot(vec, cross(n, x)) / (J * r), dot(vec, n) / J

    X, Y, Z = (t / h for t in project(y))
    P, Q, W = (t * speed for t in project(g))
    P += w * Y
    Q -= w * X
    p = speed * dot(a, x) / r
    fixed = A * X / l + b * Q
    changing = P - B * b * Y / l
    transverse = sq(P) + B * sq(Y) + sq(Q) - A * sq(X) + 4 * l * sq(fixed) / D
    total = transverse + sq(p) + O * sq(dr) + N * sq(Z) + sq(W)
    if total.hi < 0 or transverse.hi < 0 or total.hi > cap**2:
        return
    # Along the symmetric subspace compare with an exactly axial reference.
    margin = 3000**2 * total.hi * transverse.hi if m == M else 10000**2 * total.hi**2

    def side(s):
        U = (fixed + s * changing) * (l / D).root()
        if U.lo > 0 and U.lo**2 > margin:
            return (i, j)[BRANCH[row]] + 1
        if U.hi < 0 and U.hi**2 > margin:
            return (i, j)[1 - BRANCH[row]] + 1

    single = side(1)
    if not single:
        return
    details = dict(
        label="HYPERBOLIC_ESCAPE",
        single=single,
        reason="Euler escape in energy coordinates",
        mass_center=str(F(row, 2048)),
        energy_norm_limit=str(cap),
    )
    past = side(-1)
    if past:
        details.update(both_time_directions=True, past_single=past)
    return details
