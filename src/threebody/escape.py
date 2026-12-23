"""One-sided escape search with outward-rounded fixed-point interval arithmetic.

The input type is the same as classify(). No floating-point decisions.
This is an optional integration path. Unknown gives no bound on future behavior.
"""

from math import isqrt
from fractions import Fraction
from . import _parse, Result


class Wide(Exception):
    pass


def divide(a, b):
    return (a[0] // b, -((-a[1]) // b))


def plus(a, b):
    return a[0] + b[0], a[1] + b[1]


def minus(a, b):
    return a[0] - b[1], a[1] - b[0]


def vmax(a):
    return max(-a[0], a[1])


def vmin(a):
    return max(0, a[0], -a[1])


def square(a):
    return vmin(a) ** 2, vmax(a) ** 2


def product(a, b):
    q = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(q), max(q)


def total(xs):
    lo = hi = 0
    for a, b in xs:
        lo += a
        hi += b
    return lo, hi


def sub(x, y):
    return tuple(map(minus, x, y))


def dist(x):
    a, b = total(map(square, x))
    return isqrt(a), isqrt(b) + 1


def mass(x, m):
    return divide((x[0] * m.numerator, x[1] * m.numerator), m.denominator)


def weighted(x, y, a, b):
    return tuple(plus(mass(t, a / (a + b)), mass(u, b / (a + b))) for t, u in zip(x, y))


def initial(S, m, q, v):
    E = 0
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        r = dist(sub(q[i], q[j]))[1]
        z = total(map(square, sub(v[i], v[j])))[1]
        E += m[i] * m[j] * (z / (2 * S * S * sum(m)) - Fraction(S, r))
    return E


def detect(S, m, q, v, E, *, require_regular=True):
    # All lengths, speeds and angular momenta below use units 1/S or 1/S^2.
    if E >= 0:
        return None
    M = sum(m)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        a, b, c = m[i], m[j], m[k]
        x = sub(q[i], q[j])
        u = sub(v[i], v[j])
        y = sub(q[k], weighted(q[i], q[j], a, b))
        w = sub(v[k], weighted(v[i], v[j], a, b))
        R, L = dist(y)
        p = total(map(product, y, w))[0]
        if p <= 0 or not R:
            continue
        if p * p * R <= 2 * M * S**3 * L**2:
            continue
        r = dist(x)[1]
        H2 = sum(
            vmin(minus(product(x[l], u[t]), product(x[t], u[l]))) ** 2
            for l, t in [(0, 1), (1, 2), (2, 0)]
        )
        # The last trial guarantees D > ab/(-E), to cover eventual escape.
        for D in (
            21 * r // 20 + 1,
            3 * r // 2 + 1,
            2 * r + 1,
            3 * r + 1,
            21 * max(r, a * b * S / (-E)) // 20 + 1,
        ):
            d = -((-D * max(a, b)) // (a + b))
            if d >= R:
                continue
            if require_regular and H2 * 2 * M * (R - d) ** 4 <= c * c * D**4 * L * S**3:
                continue

            def potential(z):
                return (
                    S
                    * (a / (R - b * z / (a + b)) + b / (R + a * z / (a + b)))
                    / (a + b)
                )

            C = Fraction(p * p, S * S * L * L) - 2 * M * max(
                potential(D), potential(-D)
            )
            if C > 0 and (c * (a + b) * C / (2 * M) - E) * D > a * b * S:
                return k + 1
    return None


def step(S, N, m, q, v):
    # On a tube with pair distances >= delta/2, every acceleration is
    # bounded in norm by 4 M/delta^2. A strict bootstrap gives existence.
    edges = ((0, 1), (1, 2), (2, 0))
    delta = min(dist(sub(q[i], q[j]))[0] for i, j in edges)
    if not delta:
        raise Wide
    A = (4 * sum(m) * S**3) // (delta**2) + 1
    dx = A // (2 * N * N) + 1
    dv = A // N + 1
    Q = [
        tuple(
            (x[0] + min(0, z[0] // N) - dx, x[1] + max(0, -(-z[1] // N)) + dx)
            for x, z in zip(qi, vi)
        )
        for qi, vi in zip(q, v)
    ]
    V = [tuple((z[0] - dv, z[1] + dv) for z in vi) for vi in v]
    acc = [[(0, 0)] * 3 for _ in m]
    jerk = [[(0, 0)] * 3 for _ in m]
    for i, j in edges:
        X = sub(Q[j], Q[i])
        lo, hi = dist(X)
        if 2 * lo <= delta:
            raise Wide
        U = sub(V[j], V[i])
        x = sub(q[j], q[i])
        r, t = dist(x)
        if not r:
            raise Wide
        # Enclose acceleration at the start and jerk over the whole step.
        z = total(map(product, X, U))
        f = (S**4 // t**3, -(-(S**4) // r**3))
        f3 = (S**4 // hi**3, -(-(S**4) // lo**3))
        f5 = (3 * S**6 // hi**5, -(-3 * S**6 // lo**5))
        for k in range(3):
            a = divide(product(x[k], f), S)
            g = minus(
                divide(product(U[k], f3), S),
                divide(product(product(X[k], z), f5), S**3),
            )
            for block, b in ((acc, a), (jerk, g)):
                block[i][k] = plus(block[i][k], mass(b, m[j]))
                block[j][k] = minus(block[j][k], mass(b, m[i]))
    P = []
    W = []
    for qi, vi, ai, gi in zip(q, v, acc, jerk):
        P.append(
            tuple(
                plus(
                    plus(x, divide(w, N)),
                    plus(divide(a, 2 * N * N), divide(g, 6 * N**3)),
                )
                for x, w, a, g in zip(qi, vi, ai, gi)
            )
        )
        W.append(
            tuple(
                plus(w, plus(divide(a, N), divide(g, 2 * N * N)))
                for w, a, g in zip(vi, ai, gi)
            )
        )
    return P, W


def search_escape(masses, positions, velocities, G=1, *, max_level=8):
    """Try negative-energy binary escape. Each level restarts from exact data.

    Level n uses time step 2^-n and horizon n. Increasing the level eventually
    detects every linear escape with all pair distances bounded below, in
    exact real dynamics with negative energy and rational initial conditions.
    The bound is on work, not on any unresolved orbit.
    """
    return _search(masses, positions, velocities, G, max_level, True)


def search_unbounded(masses, positions, velocities, G=1, *, max_level=8):
    """Exclude permanent boundedness, allowing a singular future.

    For negative energy, the outward-motion test eventually succeeds on every
    global orbit with positive limsup diameter/time. It does not assign a body
    number or assert regularity. A bounded budget can return UNKNOWN.
    """
    return _search(masses, positions, velocities, G, max_level, False)


def _search(masses, positions, velocities, G, max_level, require_regular):
    if type(max_level) is not int or max_level < 1:
        raise ValueError("max_level must be a positive integer")
    m, q0, v0 = _parse(masses, positions, velocities, G)
    if any(q0[i] == q0[i - 1] for i in range(3)):
        return Result("INITIAL_COLLISION", "initial collision", None, None, {})
    if not require_regular:
        from ._rules import energy_branch

        status = energy_branch(m, q0, v0)
        if status:
            return Result(status["label"], status["reason"], None, None, status)
    count = 0
    for n in range(1, max_level + 1):
        S = 1 << (64 + 4 * n)
        N = 1 << n

        def box(rows):
            return [tuple((z * S // 1, -((-z * S) // 1)) for z in row) for row in rows]

        q, v = box(q0), box(v0)
        E = initial(S, m, q, v)
        if E >= 0:
            continue
        for j in range(n * N + 1):
            who = detect(S, m, q, v, E, require_regular=require_regular)
            if who:
                if not require_regular:
                    return Result(
                        "NOT_BOUNDED",
                        "outgoing motion or future singularity",
                        None,
                        None,
                        dict(level=n, step=j, denominator=N, steps_used=count),
                    )
                return Result(
                    "HYPERBOLIC_ESCAPE",
                    "validated outward motion",
                    who,
                    None,
                    dict(level=n, step=j, denominator=N, steps_used=count),
                )
            if j == n * N:
                break
            try:
                q, v = step(S, N, m, q, v)
                count += 1
            except Wide:
                break
    return Result(
        "UNKNOWN", "escape search budget exhausted", None, None, dict(steps_used=count)
    )
