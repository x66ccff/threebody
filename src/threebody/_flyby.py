"""A sufficient condition for binary flybys from incoming or outgoing data.

P and D are trial lower and upper distance bounds. The test uses the
curvature of the squared outer distance in Euclidean arc length. Guesses
only affect coverage. All acceptance tests use rational bounds.
"""

from fractions import Fraction as F
from ._rules import dot, norm2, cross, massavg, sub, roots
from ._outgoing import energy_hi, short

_PI = F(355, 113)  # strict upper bound


def _outgoing_arc_bounds(gamma, steps=16):
    """Strict rational upper bounds (I_ub, J_ub) for outgoing arc integrals.

    For gamma = cos(theta_0) / sqrt(alpha) >= 0:
        I(gamma) = int_0^inf du / (1 + 2*gamma*u + u^2)^2 = int_0^1 g(u) du
        J(gamma) = int_0^inf du / (1 + 2*gamma*u + u^2)   = int_0^1 h(u) du
    where g(u) = (1 + u^2) / (1 + 2*gamma*u + u^2)^2 and h(u) = 2 / (1 + 2*gamma*u + u^2).
    Both g'(u) = -2*(2*gamma + u + u^3)/(1 + 2*gamma*u + u^2)^3 < 0 and
    h'(u) = -4*(gamma + u)/(1 + 2*gamma*u + u^2)^2 < 0 on (0, 1], so the
    left-endpoint Riemann sum is a strict rational upper bound, combined with
    the elementary closed-form tail bounds.
    """
    if gamma <= 0:
        return _PI / 4, _PI / 2
    # Elementary closed-form tail bounds
    if gamma <= 1:
        i_tail = min(_PI / 4, F(1, 3) / gamma)
        j_tail = min(_PI / 2, F(1, 1) / gamma)
    else:
        i_tail = min(F(1, 3), F(1, 2) / gamma)
        j_tail = F(1, 1)
    # Exact monotone left-endpoint Riemann sum on [0, 1]
    # Use a short dyadic lower bound on gamma to keep Fraction denominators tiny.
    g = F(short(gamma, False))
    i_sum = F(0)
    j_sum = F(0)
    for m in range(steps):
        u = F(m, steps)
        u2 = u * u
        den = 1 + 2 * g * u + u2
        i_sum += (1 + u2) / (den * den)
        j_sum += F(2) / den
    return min(i_tail, i_sum / steps), min(j_tail, j_sum / steps)


def _incoming_arc_bounds(u0, steps=16):
    """Strict rational upper bounds (I_in, J_in) on the finite approaching leg [0, u0].

    Since (1 + u^2)^(-2) and (1 + u^2)^(-1) are strictly decreasing on [0, u0],
    left-endpoint Riemann sums give strict rational upper bounds capped by pi/4 and pi/2.
    """
    if u0 <= 0:
        return F(0), F(0)
    u0_s = F(short(u0, True))
    h = u0_s / steps
    i_sum = F(0)
    j_sum = F(0)
    for m in range(steps):
        u = m * h
        den = 1 + u * u
        i_sum += F(1) / (den * den)
        j_sum += F(1) / den
    return min(_PI / 4, i_sum * h), min(_PI / 2, j_sum * h)


def _trial(p, c, beta, mu, nu, E, S, T, impact, h, P, D, incoming, cos0=F(0), in_bounds=None):
    """Check the three inequalities for a proposed pair of length scales."""
    M = p + c
    if P <= beta * D:
        return None
    # Exact mass-symmetric dipole-canceled tidal force bound (proved in ArcMonotone.lean
    # via collinear_tidal_force_exact and Szego's harmonic gradient inequality).
    alpha_m = 1 - beta
    z = beta * D / P
    z_a = alpha_m * D / P
    Q = M * (mu / p) * D * D * (3 + 2 * (z_a - z) - z * z_a) / (
        (1 - z) ** 2 * (1 + z_a) ** 2
    )
    k = 2 if incoming else 1
    best = k * Q * _PI / (2 * P**3)

    # Try the fast heuristic sigma first, then fallback bootstrap levels if needed.
    sigmas = []
    if S > best:
        sigmas.append(max(F(0), S - F(8, 5) * best))
    if not incoming or S > best:
        sigmas.append(F(0))
        if S > 0:
            sigmas.append(S * F(3, 10))
            sigmas.append(S * F(7, 10))
    if not sigmas:
        return None

    fallback = None
    seen = set()
    for sigma in sigmas:
        if sigma in seen or sigma < 0 or sigma >= S:
            continue
        seen.add(sigma)
        speed = 2 * M + P * sigma
        alpha = 1 - (M + Q / P**2) / speed
        if alpha <= 0:
            continue
        root, root_hi = roots(alpha)
        if incoming:
            if in_bounds is not None:
                i_in, j_in, sin0 = in_bounds
                if impact - P * P * T - 2 * M * P <= 4 * Q * i_in / (root * P):
                    continue
                loss = 2 * Q * (i_in + _PI / 4) / (root * P**3)
            else:
                cost = Q * _PI / root
                if impact - P * P * T - 2 * M * P <= cost / P:
                    continue
                loss = cost / P**3
        else:
            gamma = cos0 / root_hi if cos0 > 0 else F(0)
            I_ub, J_ub = _outgoing_arc_bounds(gamma)
            loss = 2 * Q * I_ub / (root * P**3)
        if S - loss <= sigma:
            continue
        # Bound the integral of dt/R^3 <= ds / (sqrt(speed) * R^(5/2)) via Cauchy-Schwarz.
        torque = F(3, 2) * c * D**2 / (1 - z) ** 3
        if incoming:
            if in_bounds is not None:
                _, j_in, sin0 = in_bounds
                ch_in = torque * roots(j_in * sin0 / (speed * alpha * P**3))[1]
                ch_out = torque * roots(_PI / (2 * speed * alpha * P**3))[1]
                change = ch_in + ch_out
            else:
                change = 2 * torque * roots(_PI / (2 * speed * alpha * P**3))[1]
        else:
            change = torque * roots(J_ub / (speed * root * (root + cos0) * P**3))[1]
        # Exact dipole-canceled collinear tidal potential bound (proved in ArcMonotone.lean).
        tide = c * mu * D**2 / ((1 - z) * (1 + (1 - beta) * D / P) * P**3)
        h_floor = h - change if h > change else F(0)
        threshold = (
            mu * (h_floor**2 / (2 * D**2) - p / D) + nu * (S - loss) / 2 - tide
        )
        if E >= threshold:
            continue
        if h > change:
            return dict(
                label="HYPERBOLIC_ESCAPE",
                reason="outer distance curvature along the flight",
                incoming=incoming,
                outer_floor=short(P, False),
                inner_cap=short(D, True),
                inner_angular_floor=short(h - change, False),
                speed_squared_bounds=[short(S - loss, False), short(T + loss, True)],
            )
        fallback = dict(
            label="NOT_BOUNDED",
            reason="outer distance curvature or future inner singularity",
            incoming=incoming,
            outer_floor=short(P, False),
            inner_cap=short(D, True),
            speed_squared_bounds=[short(S - loss, False), short(T + loss, True)],
        )
    return fallback


def flyby(m, q, v):
    M = sum(m)
    E = energy_hi(m, q, v)
    best_nb = None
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
        S, T = speed - 2 * M / R, speed - 2 * M / Rhi
        yw = dot(y, w)
        incoming = yw < 0
        cos0 = F(0) if incoming else yw / (Rhi * roots(speed)[1])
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
        # Data-dependent caps for eccentric binaries.
        binding = p / r - norm2(u) / 2
        if binding > 0:
            for num in (105, 120, 145):
                caps.append(F(num, 100) * p / binding)
        for P in floors:
            in_bounds = None
            if incoming:
                if P >= Rhi:
                    in_bounds = (F(0), F(0), F(0))
                else:
                    u0 = roots((Rhi * Rhi) / (P * P) - 1)[1]
                    sin0 = roots(1 - (P * P) / (Rhi * Rhi))[1]
                    i_in, j_in = _incoming_arc_bounds(u0)
                    in_bounds = (i_in, j_in, sin0)
            for D in caps:
                if D <= r or D >= P:
                    continue
                result = _trial(
                    p, c, beta, mu, nu, E, S, T, impact, h, P, D, incoming, cos0, in_bounds
                )
                if result:
                    if result["label"] == "HYPERBOLIC_ESCAPE":
                        return dict(result, single=k + 1)
                    best_nb = result
    return best_nb
