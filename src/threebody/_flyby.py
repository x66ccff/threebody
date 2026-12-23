"""A sufficient condition for binary flybys from incoming or outgoing data.

P and D are trial lower and upper distance bounds. The test uses the
curvature of the squared outer distance in Euclidean arc length. Guesses
only affect coverage. All acceptance tests use rational bounds.
"""

from fractions import Fraction as F
from ._rules import dot, norm2, cross, massavg, sub, roots
from ._outgoing import energy_hi, short

_PI = F(355, 113)  # strict upper bound


def _trial(p, c, beta, mu, nu, E, S, T, impact, h, P, D, incoming):
    """Check the three inequalities for a proposed pair of length scales."""
    M = p + c
    if P <= beta * D:
        return
    z = beta * D / P
    Q = M * (mu / p) * D * D * (3 - 2 * z) / (1 - z) ** 2
    k = 2 if incoming else 1
    best = k * Q * _PI / (2 * P**3)
    if S <= best:
        return
    # Bootstrap a positive point-mass energy floor when the excess is large.
    sigma = max(F(0), S - F(8, 5) * best)
    speed = 2 * M + P * sigma
    alpha = 1 - (M + Q / P**2) / speed
    if alpha <= 0:
        return
    # A first inward hit only traverses the approaching part of the curve.
    root = roots(alpha)[0]
    cost = Q * _PI / root
    if incoming and impact - P * P * T - 2 * M * P <= cost / P:
        return
    loss = k * cost / (2 * P**3)
    if S - loss <= sigma:
        return
    # Bound the integral of dt/R^3 using Cauchy-Schwarz in arc length.
    torque = F(3, 2) * c * D**2 / (1 - z) ** 3
    change = k * torque * roots(_PI / (2 * speed * alpha * P**3))[1]
    if h <= change:
        return
    # At a first hit of r=D the energy would exceed its initial value.
    tide = c * mu * D**2 / ((1 - z) * P**3)
    threshold = (
        mu * ((h - change) ** 2 / (2 * D**2) - p / D) + nu * (S - loss) / 2 - tide
    )
    if E >= threshold:
        return
    return dict(
        label="HYPERBOLIC_ESCAPE",
        reason="outer distance curvature along the flight",
        incoming=incoming,
        outer_floor=short(P, False),
        inner_cap=short(D, True),
        inner_angular_floor=short(h - change, False),
        speed_squared_bounds=[short(S - loss, False), short(T + loss, True)],
    )


def flyby(m, q, v):
    M = sum(m)
    E = energy_hi(m, q, v)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        a, b, c = m[i], m[j], m[k]
        p = a + b
        x, u = sub(q[i], q[j]), sub(v[i], v[j])
        y = sub(q[k], massavg(q[i], q[j], a, b))
        w = sub(v[k], massavg(v[i], v[j], a, b))
        R, Rhi = roots(norm2(y))
        r = roots(norm2(x))[1]
        speed = norm2(w)
        if R <= r or not R or speed * R <= 2 * M:
            continue
        h = roots(norm2(cross(x, u)))[0]
        if not h:
            continue
        S, T = speed - 2 * M / R, speed - 2 * M / Rhi
        incoming = dot(y, w) < 0
        impact = norm2(cross(y, w))
        if incoming:
            kepler = impact / (M + roots(M * M + T * impact)[1])
            if kepler <= r:
                continue
            floors = [
                min(R, F(short(kepler * f / 100, False)))
                for f in (96, 90, 82, 73, 60, 99)
            ]
        else:
            floors = [R]
        mu, nu = a * b / p, p * c / M
        beta = max(a, b) / p
        caps = [
            F(short(r * F(f, 100), True)) for f in (125, 145, 175, 210, 110, 270, 400)
        ]
        # A data-dependent cap for eccentric binaries.
        binding = p / r - norm2(u) / 2
        if binding > 0:
            caps.append(F(21, 20) * p / binding)
        for P in floors:
            for D in caps:
                if D <= r or D >= P:
                    continue
                result = _trial(p, c, beta, mu, nu, E, S, T, impact, h, P, D, incoming)
                if result:
                    return dict(result, single=k + 1)
