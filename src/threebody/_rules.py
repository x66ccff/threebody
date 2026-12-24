"""Sufficient conditions for Newtonian triples. Coordinates are fractions."""

from fractions import Fraction as F
from itertools import combinations
from math import isqrt
import math, json
from pathlib import Path
from contextvars import ContextVar

bits = ContextVar("bits", default=384)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def sub(u, v):
    return tuple(a - b for a, b in zip(u, v))


def massavg(x, y, a, b):
    return tuple((a * t + b * s) / (a + b) for t, s in zip(x, y))


def norm2(x):
    return dot(x, x)


def sqroot_upper(q, bits=None):
    if bits is None:
        bits = precision()
    n = math.isqrt((q.numerator << (bits * 2)) // q.denominator)
    r = F(n, 1 << bits)
    return r if r * r == q else r + F(1, 1 << bits)


def similarity(X, V, m, sides, rates):
    # Returns an exact homographic branch, or None. No numerical derivative test.
    d = sides[0]
    x = sub(X[1], X[0])
    y = sub(X[2], X[0])
    u = sub(V[1], V[0])
    v = sub(V[2], V[0])
    N = tuple(x[i] * y[j] - x[j] * y[i] for i, j in [(1, 2), (2, 0), (0, 1)])
    if not norm2(N):
        t = dot(x, y) / d
        if v != tuple(t * r for r in u):
            return None
        r = [F(0), F(1), t]
        g = [
            sum(
                m[j] * (r[j] - r[i]) / abs(r[j] - r[i]) ** 3 for j in range(3) if i != j
            )
            for i in range(3)
        ]
        lam = g[0] - g[1]
        if lam <= 0 or g[0] - g[2] != lam * t:
            return None
        kind = "Euler"
    elif len(set(sides)) == len(set(rates)) == 1 and dot(N, u) == dot(N, v) == 0:
        lam = sum(m)
        kind = "Lagrange"
    else:
        return None
    ell2 = d * norm2(u) - dot(x, u) ** 2
    bound = ell2 > 0 and d * norm2(u) ** 2 < 4 * lam**2
    return dict(
        label="BOUNDED" if bound else "NOT_BOUNDED",
        constant_measure=True,
        family=kind,
        angular=ell2 > 0,
    )


def previous(masses, positions, velocities):
    m = list(map(F, masses))
    M = sum(m)
    X, V = ([tuple(map(F, row)) for row in rows] for rows in (positions, velocities))
    if (
        len(m) != 3
        or min(m) <= 0
        or len(X) != 3
        or len(V) != 3
        or any(len(x) != 3 for x in X + V)
    ):
        raise ValueError("three positive masses and three 3-D rows for each array")
    pairs = [(i, (i + 1) % 3, (i + 2) % 3) for i in range(3)]
    h = F(0)
    hu = F(0)
    sides = []
    rates = []
    for i, j, k in pairs:
        ds = norm2(sub(X[i], X[j]))
        if not ds:
            return dict(label="INITIAL_COLLISION")
        v = sub(V[i], V[j])
        ke = norm2(v) / (2 * M)
        dist_upper = sqroot_upper(ds)
        dist_lower = (
            dist_upper
            if dist_upper * dist_upper == ds
            else dist_upper - F(1, 1 << precision())
        )
        h += m[i] * m[j] * (1 / dist_upper - ke)
        hu = (
            hu + m[i] * m[j] * (1 / dist_lower - ke)
            if dist_lower > 0 and hu is not None
            else None
        )
        sides.append(ds)
        rates.append(dot(v, sub(X[i], X[j])) / ds)
    result = similarity(X, V, m, sides, rates)
    if result is not None:
        return result
    if hu is not None and hu <= 0:
        return dict(label="NOT_BOUNDED", reason="nonnegative internal energy")
    if h <= 0:
        return dict(label="UNKNOWN", reason="negative internal energy unresolved")
    D = 3 * max(m[i] * m[j] for i, j, k in pairs) / h
    R2 = max(
        max(
            16 * D**2,
            (D + 2 * m[k] * (m[i] + m[j]) / h) ** 2,
            D**2 * 8 * m[k] * (m[i] + m[j]) / (m[i] * m[j]),
        )
        for i, j, k in pairs
    )
    for i, j, k in pairs:
        a, b, c = m[i], m[j], m[k]
        mu = a * b / (a + b)
        x = sub(X[i], X[j])
        p = sub(V[i], V[j])
        q = sub(X[k], massavg(X[i], X[j], a, b))
        v = sub(V[k], massavg(V[i], V[j], a, b))
        j2 = mu**2 * (norm2(x) * norm2(p) - dot(x, p) ** 2)
        if dot(q, v) > 0:
            R = sqroot_upper(norm2(q))
            Lo = norm2(q) / R
            r = sqroot_upper(norm2(x))
            lowerV2 = dot(q, v) ** 2 / norm2(q)
            nu = c * (a + b) / M
            a_min, b_max = (a, b) if a <= b else (b, a)
            p_ab = a + b
            for delta in (
                F(1001, 1000) * r,
                F(5, 4) * r,
                F(3, 2) * r,
                2 * r,
                F(1001, 1000) * a * b / h,
                2 * a * b / h,
            ):
                gap = Lo - b_max * delta / p_ab
                if gap <= 0 or delta <= r:
                    continue
                e = lowerV2 - 2 * M * (
                    a_min / (p_ab * gap) + b_max / (p_ab * (Lo + a_min * delta / p_ab))
                )
                if e > 0 and (nu * e / 2 + h) * delta > a * b:
                    safe = j2 * gap**4 * e > (mu * c * delta**2) ** 2
                    return dict(
                        label="HYPERBOLIC_ESCAPE" if safe else "NOT_BOUNDED",
                        single=k + 1,
                        reason="outward radial barrier",
                        D=str(delta),
                        radial_squared_lower=str(e),
                    )
        axial = a == b and all(dot(u, w) == 0 for u in (q, v) for w in (x, p))
        if axial and 2 * h * j2 > mu * (a * b) ** 2:
            return dict(label="BOUNDED", pair=[i + 1, j + 1])
        if axial and j2 > 0 and dot(q, v) > 0 and norm2(q) * norm2(v) ** 2 >= 4 * M**2:
            return dict(
                label="HYPERBOLIC_ESCAPE", single=k + 1, reason="axial comparison"
            )
        if (
            norm2(x) <= D**2
            and norm2(q) >= R2
            and dot(q, v) >= 0
            and norm2(v) ** 2 * norm2(q) > (64 * M) ** 2
        ):
            safe = j2 * norm2(q) ** 2 * norm2(v) > 2048 * (mu * c * D**2) ** 2
            return dict(
                label="HYPERBOLIC_ESCAPE" if safe else "NOT_BOUNDED", single=k + 1
            )
    return dict(label="UNKNOWN", reason="no sufficient test fired")


def cross(u, v):
    return [u[i] * v[j] - u[j] * v[i] for i, j in [(1, 2), (2, 0), (0, 1)]]


def precision():
    return bits.get()


def energy_branch(m, X, V):
    # t >= sqrt(a) + sqrt(b) + sqrt(c) by sign-preserving squaring.
    t = F(0)
    squares = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = norm2(sub(X[i], X[j]))
        if not d:
            return dict(label="INITIAL_COLLISION")
        w = m[i] * m[j]
        t += w * norm2(sub(V[i], V[j])) / (2 * sum(m))
        squares.append(w * w / d)
    a, b, c = squares
    D = t * t + c - a - b
    N = D * D - 4 * t * t * c - 4 * a * b
    P = N * N - 64 * t * t * a * b * c
    if t * t >= c and D >= 0 and N >= 0 and P >= 0:
        return dict(
            label="NOT_BOUNDED",
            reason="Lagrange-Jacobi, excludes global bounded collision-free motion",
            internal_energy="positive" if P > 0 else "zero",
        )


def roots(x):
    if x == 0:
        return F(0), F(0)
    # dyadic enclosure with relative precision
    k = max(
        0, precision() + (x.denominator.bit_length() - x.numerator.bit_length()) // 2
    )
    a = isqrt((x.numerator << (2 * k)) // x.denominator)
    return F(a, 1 << k), F(a + 1, 1 << k)


def bounds(masses, positions, velocities, G=1):
    m = list(map(F, masses))
    M = sum(m)
    mu = F(G) * M
    m = [a / M for a in m]
    q, v = ([tuple(map(F, r)) for r in L] for L in (positions, velocities))
    pairs = list(combinations(range(3), 2))
    P = [m[i] * m[j] for i, j in pairs]
    A = sum(P)
    alpha = min(P)
    J = [F(0)] * 3
    t = lo = hi = F(0)
    for (i, j), p in zip(pairs, P):
        x = sub(q[i], q[j])
        y = sub(v[i], v[j])
        a, b = roots(norm2(x))
        if not a:
            return {}
        lo += p / b
        hi += p / a
        t += p * norm2(y) / (2 * mu)
        J = [u + p * z for u, z in zip(J, cross(x, y))]
    e = lo - t
    emax = hi - t
    if e <= 0:
        return {}
    jmax = roots(norm2(J) / mu)[1]
    B = A / e
    C = 5 * B
    for i, j in pairs:
        a, b = m[i], m[j]
        c = 1 - a - b
        H = (jmax + roots(2 * a * b * A * B / (a + b))[1]) / (c * (a + b))
        C = max(C, 6 * H**2)
    S = 2 * C + B
    k = 8 * A + 36 * A * S * S / C**3

    def floor(sumd2, u):
        return roots(1 / (1 + sumd2 + 2 * u / alpha + 3 * (u / alpha) ** 2))[0]

    out = {
        "bit_threshold_lower": str(floor(3 * S * S, 2 * emax + k / 2) / 2),
        "clock_K_upper": str(roots(3 * A / (2 * alpha))[1]),
    }
    for i, j in pairs:
        if m[i] != m[j]:
            continue
        n = 3 - i - j
        a = m[i]
        c = m[n]
        x = sub(q[i], q[j])
        y = sub(v[i], v[j])
        l2 = norm2(cross(x, y)) / (16 * mu)
        if not l2:
            continue
        if any(
            dot(u, sub(sub(L[n], L[i]), sub(L[j], L[n])))
            for u in (x, y)
            for L in (q, v)
        ):
            continue
        gap = e - a**3 / (16 * l2)
        if gap <= 0:
            continue
        D = a * a / 2 + 2 * a * c
        rmin = a * l2 / D
        smax = 2 * a * c / gap
        out.update(
            axial_pair=[i + 1, j + 1],
            min_distance_lower=str(rmin),
            max_distance_upper=str(2 * smax),
            w_floor=str(floor(6 * smax**2, D / rmin)),
        )
        break
    return out


cells = json.loads(
    (Path(__file__).resolve().parent / "data/cells.json").read_text(encoding="utf8")
)


def check(tag, K, r, p, E):
    # r, E are closed intervals, p is an upper bound on |p|
    cell = cells[tag]
    rc, hc, a, b = map(F, cell["center"])
    dK = K - (4 if tag == "A" else F("3.8"))
    for i, row in enumerate(cell["windows"]):
        h, R, e, k = map(F, row)
        if (
            abs(dK) > k
            or max(abs(y - hc) for y in E) + F("1e-20") > e
            or p > F("1.2") * h
        ):
            continue
        if max(abs(x - rc - a * (y - hc) - b * dK) for x in r for y in E) <= 120 * h:
            return tag + str(i + 1)


def positive(d):
    m = [F(t) * F(d.get("G", 1)) for t in d.get("masses", d.get("m"))]
    q, v = (
        [tuple(map(F, x)) for x in L]
        for L in [d.get("positions", d.get("q")), d.get("velocities", d.get("v"))]
    )
    if (
        len(m) != 3
        or min(m) <= 0
        or len(q) != 3
        or len(v) != 3
        or any(len(x) != 3 for x in q + v)
    ):
        raise ValueError("invalid dimensions or signs")
    for i, j in combinations(range(3), 2):
        if m[i] != m[j]:
            continue
        n = 3 - i - j
        g = m[i] / 4
        K = m[n] / g
        if min(abs(K - 4), abs(K - F("3.8"))) > F("2e-11"):
            continue
        tag = "A" if K > F("3.9") else "B"
        x, y = [tuple(t / 2 for t in sub(t0[i], t0[j])) for t0 in [q, v]]
        d0, z = [
            tuple(t - (u + w) / 2 for t, u, w in zip(L[n], L[i], L[j])) for L in [q, v]
        ]
        J2 = norm2(cross(x, y))
        if not J2 or any(dot(a, b) for a in (x, y) for b in (d0, z)):
            continue
        U = J2 / g
        u2 = U**2 / norm2(x)
        p2 = dot(x, y) ** 2 * J2 / (g * g * norm2(x))
        v2 = norm2(z) * J2 / g**2
        flight = []
        if not norm2(d0):
            if not v2:
                continue
            r = roots(1 / u2)
            p = roots(p2)[1]
            H = (u2 + p2) / 2 + K * v2 / (2 * (8 + K))
            E = tuple(H - (1 + K) * a for a in roots(u2)[::-1])
        else:
            continue
        result = check(tag, K, r, p, E)
        if result:
            return dict(
                label="BOUNDED",
                cell=result,
                pair=[i + 1, j + 1],
                mass_parameter=str(K),
                distance_unit=str(U),
                distance_lower=str(U / 10),
                distance_upper=str(23 * U),
                uniform_separation=True,
                reason="invariant circle, conditional on the research bounds",
                crossing=flight,
            )


def escape(d):
    # Supply the intersection midpoint of the translation intervals as a witness.
    m = [F(x) * F(d.get("G", 1)) for x in d.get("masses", d.get("m"))]
    base = Path(__file__).resolve().parent / "data"
    for k, who in ((48, 1), (-48, 2), (192, 3)):
        w = json.loads((base / f"tilt{k}.json").read_text(encoding="utf8"))
        rho = F("1e-8")
        if any(abs(t - F(b)) > rho for t, b in zip(m, w["masses"])):
            return None
        ok = True
        for long, key in [("positions", "q"), ("velocities", "v")]:
            for a, b in zip(zip(*d.get(long, d.get(key))), zip(*w[long])):
                z = [F(u) - F(t) for u, t in zip(a, b)]
                if max(z) - min(z) > 2 * rho:
                    ok = False
                    break
        if ok:
            return dict(
                label="HYPERBOLIC_ESCAPE",
                single=who,
                reason="signed Taylor enclosure, conditional on the research bounds",
                region=f"tilt{k}",
            )
