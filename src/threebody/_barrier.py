"""Sufficient radial escape conditions evaluated with exact radical signs."""

from fractions import Fraction as Q
from math import gcd, lcm
from ._rules import sub, dot, cross


class Radical:
    """Tower over Q with positive generators sqrt(d_i). No division.
    Sign works even for redundant generators by comparing squares."""

    def __init__(self, d, terms):
        self.d = d
        self.v = {i: x for i, x in terms.items() if x}

    def coerce(self, x):
        if isinstance(x, Radical):
            assert self.d == x.d
            return x
        return Radical(self.d, {0: Q(x)})

    def __neg__(self):
        return Radical(self.d, {i: -x for i, x in self.v.items()})

    def __add__(self, t):
        z = self.v.copy()
        for i, x in self.coerce(t).v.items():
            z[i] = z.get(i, 0) + x
        return Radical(self.d, z)

    __radd__ = __add__

    def __sub__(self, t):
        return self + (-t)

    def __rsub__(self, t):
        return t + (-self)

    def __mul__(self, t):
        z = {}
        for i, x in self.v.items():
            for j, y in self.coerce(t).v.items():
                u = x * y
                k = i & j
                while k:
                    b = k & (-k)
                    u *= self.d[b.bit_length() - 1]
                    k -= b
                z[i ^ j] = z.get(i ^ j, 0) + u
        return Radical(self.d, z)

    __rmul__ = __mul__

    def sign(self):
        if not self.v:
            return 0
        if not max(self.v):
            return sign(self.v[0])
        k = max(self.v).bit_length() - 1
        b = 1 << k
        x = Radical(self.d, {i: r for i, r in self.v.items() if i < b})
        y = Radical(self.d, {i - b: r for i, r in self.v.items() if i >= b})
        sx = x.sign()
        sy = y.sign()
        if not sx:
            return sy
        if sx == sy or not sy:
            return sx
        return sx * (x * x - self.d[k] * y * y).sign()


def sign(x):
    if isinstance(x, Radical):
        return x.sign()
    return int(x > 0) - int(x < 0)


def trim(a):
    while a and not sign(a[-1]):
        a.pop()
    return a


def prod(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


def add(a, b):
    c = list(a) + [0] * max(0, len(b) - len(a))
    for j, h in enumerate(b):
        c[j] += h
    return trim(c)


def scale(a, s):
    return [u * s for u in a]


def value(a, t):
    z = 0
    for u in reversed(a):
        z = z * t + u
    return z


def normalize(a):
    a = trim(a)
    if not a:
        return a
    z = [Q(v) for x in a for v in (x.v.values() if isinstance(x, Radical) else [x])]
    n = lcm(*(v.denominator for v in z))
    g = gcd(*(int(v * n) for v in z))
    return scale(a, Q(n, g))


def rem(a, b):
    a = normalize(a)
    lc = sign(b[-1]) * b[-1]
    s = sign(b[-1])
    while len(a) >= len(b):
        k = len(a) - len(b)
        h = s * a[-1]
        a = scale(a, lc)
        for j, x in enumerate(b):
            a[k + j] -= h * x
        a = normalize(a)
    return a


def query(p, g, right):
    # Sturm-Tarski sum of signs at the roots of p in (0,right).
    dp = [j * p[j] for j in range(1, len(p))]
    a = p
    b = rem(prod(dp, g), p)
    left = []
    upper = []
    while a:
        i = sign(a[0])
        j = sign(value(a, right))
        if i:
            left.append(i)
        if j:
            upper.append(j)
        if not b:
            break
        a, b = b, scale(rem(a, b), -1)

    def jumps(z):
        return sum(x != y for x, y in zip(z, z[1:]))

    return jumps(left) - jumps(upper)


def at_left(p, g, right):
    dp = [j * p[j] for j in range(1, len(p))]
    return (query(p, g, right) + query(p, prod(g, dp), right)) // 2


def assess(d, k):
    masses, X = d
    i, j = sorted([t for t in range(3) if t != k], key=lambda i: masses[i])
    a, b, m = [masses[t] for t in [i, j, k]]
    p = a + b
    M = p + m
    nu = m * p / M
    mu = a * b / p

    def vec(h):
        return sub(X[i + h], X[j + h]), [
            z - (a * u + b * v) / p for z, u, v in zip(X[k + h], X[i + h], X[j + h])
        ]

    x, y = vec(0)
    u, w = vec(3)
    L = dot(x, x)
    V = dot(y, y)
    D = dot(y, w)
    H = dot(cross(x, u), cross(x, u))
    if D <= 0 or L * b * b >= V * p * p:
        return "unknown"
    vr2 = D * D / V
    alpha = a / p
    beta = b / p
    bound = 1 / beta
    if vr2 * vr2 * V <= 4 * M * M:
        return "unknown"
    a2 = dot(sub(X[k], X[i]), sub(X[k], X[i]))
    b2 = dot(sub(X[k], X[j]), sub(X[k], X[j]))
    rad = (V, L, a2, b2)
    R = Radical(rad, {1: Q(1)})
    B = Radical(
        rad,
        {
            2: a * b / L,
            4: m * a / a2,
            8: m * b / b2,
            0: -(mu * dot(u, u) + nu * (dot(w, w) - vr2)) / 2,
        },
    )
    if sign(B) <= 0:
        return "unknown"
    den = prod([1, -beta], [1, alpha])
    lin = [1, alpha - beta]
    P = normalize(add(prod([-a * b, B * R], den), scale([0] + lin, -m * p)))
    if query(P, [1], bound) != 2:
        return "unknown"
    test = lambda g: at_left(P, g, bound)
    if test([-L, 0, V]) < 0:
        return "unknown"
    c = add(scale(den, R * vr2), scale(lin, -2 * M))
    if test(c) <= 0:
        return "unknown"
    if not H:
        return "nonreturn"
    sq = prod([1, -beta], [1, -beta])
    four = prod(sq, sq)
    j2 = add(scale(four, 2 * M * H), [0, 0, 0, 0, -m * m * R])
    if test(j2) > 0:
        return "escape"
    j1 = add(scale(prod(four, c), 16 * H), scale([0] * 4 + den, -9 * m * m * R))
    return "escape" if test(j1) > 0 else "nonreturn"
