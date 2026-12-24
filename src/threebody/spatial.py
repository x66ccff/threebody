"""Closed-form 3D spatial branch geometry and two-epoch scalar reconstruction.

Implements the pure-formula 3D results with zero external dependencies:
  - Nine pairwise scalar invariants (E, R, V) and Lagrange's cross-scalar h.
  - Signed-area cubic determinant D (isotropic optimal branch selector).
  - Two-branch rank-3 Gram fiber endpoints h_- <= h_+ and Jacobian odds p_+/p_-.
  - Two-epoch closed scalar ODE backward separation and branch reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SpatialBranches:
    """Two rank-3 spatial branches consistent with nine pairwise scalars (E, R, V)."""

    h_minus: float
    h_plus: float
    t_minus: float
    t_plus: float
    p_minus: float
    p_plus: float
    determinant: float
    preferred: int  # +1 if D > 0, -1 if D < 0, 0 on the tie locus D == 0
    area2: float  # w_0^2 = ||x x y||^2


@dataclass(frozen=True)
class TwoEpochResult:
    """Branch selection and elapsed-time estimate from two consecutive scalar epochs."""

    branch: int  # -1 for h_minus, +1 for h_plus
    h: float
    dt: float
    residual_minus: float
    residual_plus: float
    d_proj: float  # first-order projective speed gap


def _sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _to3(vec):
    if len(vec) == 2:
        return (float(vec[0]), float(vec[1]), 0.0)
    if len(vec) == 3:
        return (float(vec[0]), float(vec[1]), float(vec[2]))
    raise ValueError("Expected 2D or 3D vectors.")


def signed_area_determinant(E, R, V):
    """Cubic signed-area determinant D = det([E, R, V]) over edges (12, 32, 13).

    Preserves exact integer/Fraction arithmetic when exact inputs are supplied.
    """
    e0, e1, e2 = E
    r0, r1, r2 = R
    v0, v1, v2 = V
    return (
        e0 * (r1 * v2 - v1 * r2)
        - r0 * (e1 * v2 - v1 * e2)
        + v0 * (e1 * r2 - r1 * e2)
    )


def scalar_invariants(positions, velocities):
    """Compute the 9 pairwise scalars (E, R, V), Lagrange cross-scalar h, and D.

    Edges are ordered as (12, 32, 13): x = q1 - q2, y = q3 - q2, x - y = q1 - q3,
    with u = v1 - v2, w = v3 - v2, and h = x.w - y.u.
    """
    if len(positions) != 3 or len(velocities) != 3:
        raise ValueError("Expected three positions and three velocities.")
    q = [_to3(p) for p in positions]
    v = [_to3(u) for u in velocities]
    x = _sub3(q[0], q[1])
    y = _sub3(q[2], q[1])
    z = _sub3(q[0], q[2])
    u = _sub3(v[0], v[1])
    w = _sub3(v[2], v[1])
    dz = _sub3(v[0], v[2])

    E = (_dot3(x, x), _dot3(y, y), _dot3(z, z))
    R = (_dot3(x, u), _dot3(y, w), _dot3(z, dz))
    V = (_dot3(u, u), _dot3(w, w), _dot3(dz, dz))
    h = _dot3(x, w) - _dot3(y, u)
    D = signed_area_determinant(E, R, V)
    return {"E": E, "R": R, "V": V, "h": h, "D": D}


def _depressed_quartic_params(E, R, V):
    """Reduce det G(2 * w0 * t) = 0 to g(t) = (A - t^2)*(B - t^2) - (c - d*t)^2."""
    e12, e32, e13 = (float(x) for x in E)
    r12, r32, r13 = (float(x) for x in R)
    v12, v32, v13 = (float(x) for x in V)

    xy = 0.5 * (e12 + e32 - e13)
    uw = 0.5 * (v12 + v32 - v13)
    s_sum = r12 + r32 - r13  # x.w + y.u

    w0_sq = e12 * e32 - xy * xy
    if w0_sq <= 0.0:
        raise ValueError("Collinear or degenerate triangle: ||x x y||^2 <= 0.")
    w0 = math.sqrt(w0_sq)

    # Orthonormal basis in the triangle plane via eigendecomposition of the 2x2
    # position Gram matrix P = [[e12, xy], [xy, e32]].
    # Work directly in coordinates (x_hat, y_hat) where x = (sqrt(e12), 0),
    # y = (xy / sqrt(e12), w0 / sqrt(e12)).
    # For any h = 2*w0*t, x.w = (s_sum + h)/2 and y.u = (s_sum - h)/2.
    # Let P_inv = (1/w0^2) * [[e32, -xy], [-xy, e12]].
    # The in-plane velocity matrix M_in(h) = [[r12, (s_sum+h)/2], [(s_sum-h)/2, r32]]
    # has normal-velocity residual Gram block N(h) = V_mat - M_in(h)^T P_inv M_in(h).
    # Diagonalize the symmetric 2x2 matrix P^{-1/2} S_sym P^{-1/2} where
    # S_sym = [[r12, s_sum/2], [s_sum/2, r32]] to put det N(2*w0*t) into depressed form.
    inv_w2 = 1.0 / w0_sq

    # Symmetric square root of P^{-1} via 2x2 spectral decomposition:
    # P = [[e12, xy], [xy, e32]]
    tr = e12 + e32
    diff = e12 - e32
    disc = math.hypot(diff, 2.0 * xy)
    lam1 = 0.5 * (tr + disc)
    lam2 = max(1e-30, 0.5 * (tr - disc))
    if disc > 1e-15 * tr:
        theta = 0.5 * math.atan2(2.0 * xy, diff)
    else:
        theta = 0.0
    ct, st = math.cos(theta), math.sin(theta)
    # Columns of Q are eigenvectors of P: q1 = (ct, st), q2 = (-st, ct)
    # P^{-1/2} = Q * diag(1/sqrt(lam1), 1/sqrt(lam2)) * Q^T
    s1, s2 = 1.0 / math.sqrt(lam1), 1.0 / math.sqrt(lam2)

    def mat2_mul(X, Y):
        return (
            (X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]),
            (X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]),
        )

    Q = ((ct, -st), (st, ct))
    Qt = ((ct, st), (-st, ct))
    Dinv = ((s1, 0.0), (0.0, s2))
    Pinv_half = mat2_mul(mat2_mul(Q, Dinv), Qt)

    # Transform S_sym and V_mat by P^{-1/2}:
    S_sym = ((r12, 0.5 * s_sum), (0.5 * s_sum, r32))
    V_mat = ((v12, uw), (uw, v32))
    # Note: P^{-1/2} * [[0, 1], [-1, 0]] * P^{-1/2} = det(P^{-1/2}) * [[0, 1], [-1, 0]] = (1/w0) * J2
    # So P^{-1/2} * M_in(2*w0*t) * P^{-1/2} = S_tilde + t * J2!
    S_til = mat2_mul(mat2_mul(Pinv_half, S_sym), Pinv_half)
    V_til = mat2_mul(mat2_mul(Pinv_half, V_mat), Pinv_half)

    # Orthogonal rotation R_phi diagonalizes S_til (leaving J2 invariant!):
    tr_s = S_til[0][0] + S_til[1][1]
    diff_s = S_til[0][0] - S_til[1][1]
    disc_s = math.hypot(diff_s, 2.0 * S_til[0][1])
    phi = 0.5 * math.atan2(2.0 * S_til[0][1], diff_s) if disc_s > 1e-15 * max(1.0, abs(tr_s)) else 0.0
    cp, sp = math.cos(phi), math.sin(phi)
    Rp = ((cp, -sp), (sp, cp))
    Rpt = ((cp, sp), (-sp, cp))

    S_diag = mat2_mul(mat2_mul(Rpt, S_til), Rp)
    V_rot = mat2_mul(mat2_mul(Rpt, V_til), Rp)
    a_s, b_s = S_diag[0][0], S_diag[1][1]
    A = V_rot[0][0] - a_s * a_s
    B = V_rot[1][1] - b_s * b_s
    c = V_rot[0][1]
    d = a_s - b_s
    # Verify: det(N_rot(t)) = (A - t^2)*(B - t^2) - (c - d*t)^2,
    # and N_rot(t) >= 0 iff t^2 <= min(A, B) and g(t) >= 0!
    return w0, w0_sq, A, B, c, d


def _solve_quartic_endpoints(A, B, c, d):
    """Find the two real endpoints t_- <= t_+ of {t : t^2 <= min(A,B), g(t) >= 0}."""
    cap = math.sqrt(max(0.0, min(A, B)))
    if cap == 0.0:
        return 0.0, 0.0

    def g(t):
        return (A - t * t) * (B - t * t) - (c - d * t) ** 2

    def gp(t):
        return 4.0 * t * t * t - 2.0 * (A + B + d * d) * t + 2.0 * c * d

    # Find the unique maximizer t_max of g(t) inside [-cap, cap]
    # Note g''(t) = 12*t^2 - 2*(A + B + d^2); since t^2 <= min(A, B) <= (A+B)/2,
    # we scan a fine grid to bracket the interior peak reliably and polish with Newton.
    n_grid = 64
    best_t = 0.0
    best_val = g(0.0)
    for idx in range(n_grid + 1):
        t = -cap + 2.0 * cap * idx / n_grid
        val = g(t)
        if val > best_val:
            best_val = val
            best_t = t

    # Polish peak via bisection on g'(t) near best_t if interior
    lo_p = max(-cap, best_t - 2.0 * cap / n_grid)
    hi_p = min(cap, best_t + 2.0 * cap / n_grid)
    if gp(lo_p) >= 0.0 >= gp(hi_p):
        for _ in range(50):
            mid = 0.5 * (lo_p + hi_p)
            if gp(mid) > 0.0:
                lo_p = mid
            else:
                hi_p = mid
        t_peak = 0.5 * (lo_p + hi_p)
    else:
        t_peak = best_t

    if g(t_peak) <= 1e-14 * max(1.0, A * B):
        return t_peak, t_peak

    def bisect_root(a, b, increasing):
        for _ in range(80):
            mid = 0.5 * (a + b)
            val = g(mid)
            if (val < 0.0) == increasing:
                a = mid
            else:
                b = mid
        return 0.5 * (a + b)

    t_minus = bisect_root(-cap, t_peak, True) if g(-cap) < 0.0 else -cap
    t_plus = bisect_root(t_peak, cap, False) if g(cap) < 0.0 else cap
    return t_minus, t_plus


def spatial_branches(E, R, V) -> SpatialBranches:
    """Compute the two spatial branches (h_-, h_+), Jacobian probabilities, and D."""
    w0, w0_sq, A, B, c, d = _depressed_quartic_params(E, R, V)
    t_minus, t_plus = _solve_quartic_endpoints(A, B, c, d)
    h_minus = 2.0 * w0 * t_minus
    h_plus = 2.0 * w0 * t_plus

    def gp(t):
        return 4.0 * t * t * t - 2.0 * (A + B + d * d) * t + 2.0 * c * d

    # Jacobian weight is proportional to 1 / |g'(t_s)|
    s_minus = abs(gp(t_minus))
    s_plus = abs(gp(t_plus))
    if s_minus + s_plus <= 1e-18:
        p_minus = p_plus = 0.5
    else:
        inv_m = 1.0 / max(s_minus, 1e-30)
        inv_p = 1.0 / max(s_plus, 1e-30)
        p_minus = inv_m / (inv_m + inv_p)
        p_plus = inv_p / (inv_m + inv_p)

    D = float(signed_area_determinant(E, R, V))
    pref = 1 if D > 0.0 else (-1 if D < 0.0 else 0)
    return SpatialBranches(
        h_minus=h_minus,
        h_plus=h_plus,
        t_minus=t_minus,
        t_plus=t_plus,
        p_minus=p_minus,
        p_plus=p_plus,
        determinant=D,
        preferred=pref,
        area2=w0_sq,
    )


def _cyclic_diff(v):
    return (v[1] - v[2], v[2] - v[0], v[0] - v[1])


def _ode_rhs(masses, E, R, V, h, G=1.0):
    """Exact closed scalar ODE right-hand side (Equation 6 of the paper).

    Edges are ordered (12, 32, 13) -> cyclic masses mu = (m3, m1, m2) with
    e0 = ||q1-q2||^2 (opposite m3), e1 = ||q3-q2||^2 (opposite m1), e2 = ||q1-q3||^2 (opposite m2).
    Note: cyclic orientation (12, 23, 31) flips sign on edge 32 -> 23; here
    we use the exact edge convention x = q1 - q2, y = q3 - q2, z = q1 - q3 = x - y,
    where:
      x'' = -(m1+m2)*x/r12^3 - m3*(z/r13^3 - y/r32^3)
      y'' = -(m2+m3)*y/r32^3 - m1*(x/r12^3 - z/r13^3)? Wait:
          q3'' - q2'' = -m1*(q3-q1)/r13^3 - m2*(q3-q2)/r32^3 + m1*(q2-q1)/r12^3 + m3*(q2-q3)/r32^3
                      = -(m2+m3)*y/r32^3 + m1*(z/r13^3 - x/r12^3).
    """
    m1, m2, m3 = (float(x) * float(G) for x in masses)
    e0, e1, e2 = E
    r0, r1, r2 = R
    v0, v1, v2 = V
    f0 = e0 ** (-1.5)
    f1 = e1 ** (-1.5)
    f2 = e2 ** (-1.5)

    # Exact dot products from (E, R, V, h):
    xy = 0.5 * (e0 + e1 - e2)
    xw = 0.5 * (r0 + r1 - r2 + h)
    yu = 0.5 * (r0 + r1 - r2 - h)
    uw = 0.5 * (v0 + v1 - v2)

    # Accelerations as linear combinations of (x, y):
    # x'' = c_xx * x + c_xy * y
    # y'' = c_yx * x + c_yy * y
    # Since z = x - y:
    # x'' = -(m1 + m2)*f0*x - m3*f2*(x - y) + m3*f1*y
    #     = -( (m1+m2)*f0 + m3*f2 )*x + m3*(f1 + f2)*y ... wait check signs!
    # q1'' = -m2*(q1-q2)*f0 - m3*(q1-q3)*f2 = -m2*f0*x - m3*f2*(x - y)
    # q2'' = -m1*(q2-q1)*f0 - m3*(q2-q3)*f1 = +m1*f0*x + m3*f1*y
    # q3'' = -m1*(q3-q1)*f2 - m2*(q3-q2)*f1 = +m1*f2*(x - y) - m2*f1*y
    # Therefore:
    # x'' = q1'' - q2'' = -(m1 + m2)*f0*x - m3*f2*(x - y) - m3*f1*y
    #                   = -((m1 + m2)*f0 + m3*f2)*x + m3*(f2 - f1)*y
    # y'' = q3'' - q2'' = m1*f2*(x - y) - m2*f1*y - m1*f0*x - m3*f1*y
    #                   = m1*(f2 - f0)*x - ((m2 + m3)*f1 + m1*f2)*y
    c_xx = -((m1 + m2) * f0 + m3 * f2)
    c_xy = m3 * (f2 - f1)
    c_yx = m1 * (f2 - f0)
    c_yy = -((m2 + m3) * f1 + m1 * f2)

    # z'' = x'' - y'' = (c_xx - c_yx)*x + (c_xy - c_yy)*y
    c_zx = c_xx - c_yx
    c_zy = c_xy - c_yy

    # dE/dt = 2*R
    dE = (2.0 * r0, 2.0 * r1, 2.0 * r2)
    # dR/dt = V + edge . edge''
    dR0 = v0 + c_xx * e0 + c_xy * xy
    dR1 = v1 + c_yx * xy + c_yy * e1
    # z . x = e0 - xy, z . y = xy - e1
    dR2 = v2 + c_zx * (e0 - xy) + c_zy * (xy - e1)
    dR = (dR0, dR1, dR2)
    # dV/dt = 2 * vel . edge''
    dV0 = 2.0 * (c_xx * r0 + c_xy * yu)
    dV1 = 2.0 * (c_yx * xw + c_yy * r1)
    # (u - w) . x = r0 - xw, (u - w) . y = yu - r1
    dV2 = 2.0 * (c_zx * (r0 - xw) + c_zy * (yu - r1))
    dV = (dV0, dV1, dV2)
    # dh/dt = d/dt(x.w - y.u) = u.w + x.y'' - w.u - y.x'' = x.y'' - y.x''
    dh = (c_yx * e0 + c_yy * xy) - (c_xx * xy + c_xy * e1)
    return dE, dR, dV, dh


def _rk4_step(masses, E, R, V, h, dt, G=1.0):
    def add_scaled(a, b, s):
        return (a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2])

    k1 = _ode_rhs(masses, E, R, V, h, G)
    k2 = _ode_rhs(
        masses,
        add_scaled(E, k1[0], 0.5 * dt),
        add_scaled(R, k1[1], 0.5 * dt),
        add_scaled(V, k1[2], 0.5 * dt),
        h + 0.5 * dt * k1[3],
        G,
    )
    k3 = _ode_rhs(
        masses,
        add_scaled(E, k2[0], 0.5 * dt),
        add_scaled(R, k2[1], 0.5 * dt),
        add_scaled(V, k2[2], 0.5 * dt),
        h + 0.5 * dt * k2[3],
        G,
    )
    k4 = _ode_rhs(
        masses,
        add_scaled(E, k3[0], dt),
        add_scaled(R, k3[1], dt),
        add_scaled(V, k3[2], dt),
        h + dt * k3[3],
        G,
    )
    E1 = tuple(E[i] + (dt / 6.0) * (k1[0][i] + 2 * k2[0][i] + 2 * k3[0][i] + k4[0][i]) for i in range(3))
    R1 = tuple(R[i] + (dt / 6.0) * (k1[1][i] + 2 * k2[1][i] + 2 * k3[1][i] + k4[1][i]) for i in range(3))
    V1 = tuple(V[i] + (dt / 6.0) * (k1[2][i] + 2 * k2[2][i] + 2 * k3[2][i] + k4[2][i]) for i in range(3))
    h1 = h + (dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
    return E1, R1, V1, h1


def reconstruct_two_epoch(masses, epoch0, epoch1, *, G=1.0, dt=None, steps=4) -> TwoEpochResult:
    """Resolve the 3D spatial branch from two consecutive scalar epochs (E, R, V).

    Each epoch is a dict or 3-tuple (E, R, V) on edges (12, 32, 13).
    If dt is None, estimates dt > 0 from the midpoint relation E1 - E0 = (R0 + R1) * dt
    and refines via backward RK4 integration of the exact closed scalar ODE.
    """
    def unpack(ep):
        if isinstance(ep, dict):
            return tuple(float(x) for x in ep["E"]), tuple(float(x) for x in ep["R"]), tuple(float(x) for x in ep["V"])
        return tuple(float(x) for x in ep[0]), tuple(float(x) for x in ep[1]), tuple(float(x) for x in ep[2])

    E0, R0, V0 = unpack(epoch0)
    E1, R1, V1 = unpack(epoch1)
    br = spatial_branches(E1, R1, V1)

    if dt is None:
        # Trapezoidal least-squares estimate: E1 - E0 ~= (R0 + R1) * dt
        num = sum((E1[i] - E0[i]) * (R0[i] + R1[i]) for i in range(3))
        den = sum((R0[i] + R1[i]) ** 2 for i in range(3))
        if den <= 1e-24 or num <= 0.0:
            raise ValueError("Cannot infer positive dt from identical or stationary epochs.")
        dt_est = num / den
    else:
        dt_est = float(dt)
        if dt_est <= 0.0:
            raise ValueError("dt must be positive.")

    def eval_branch(h_cand, dt_val):
        e, r, v, h_cur = E1, R1, V1, h_cand
        step_dt = -dt_val / steps
        for _ in range(steps):
            e, r, v, h_cur = _rk4_step(masses, e, r, v, h_cur, step_dt, G)
        return math.sqrt(sum((v[i] - V0[i]) ** 2 for i in range(3))), v

    res_m, vm = eval_branch(br.h_minus, dt_est)
    res_p, vp = eval_branch(br.h_plus, dt_est)
    d_proj = math.sqrt(sum((vp[i] - vm[i]) ** 2 for i in range(3)))

    if res_p < res_m:
        return TwoEpochResult(1, br.h_plus, dt_est, res_m, res_p, d_proj)
    return TwoEpochResult(-1, br.h_minus, dt_est, res_m, res_p, d_proj)


def reconstruct_3d_state(masses, E, R, V, h=None, *, G=1.0):
    """Reconstruct a canonical 3D center-of-mass state from scalar invariants (E, R, V, h).

    Places the triangle in the xy-plane with x = q1 - q2 along +x and y = q3 - q2
    in the upper half-plane, then factors the rank-1 normal-velocity Gram block.
    If h is None, selects the preferred spatial branch from spatial_branches(E, R, V).
    Returns a dict(masses=..., positions=..., velocities=..., G=...) compatible with classify(**state).
    """
    m1, m2, m3 = (float(m) for m in masses)
    M = m1 + m2 + m3
    if min(m1, m2, m3) <= 0.0 or float(G) <= 0.0:
        raise ValueError("masses and G must be positive.")

    e12, e32, e13 = (float(x) for x in E)
    r12, r32, r13 = (float(x) for x in R)
    v12, v32, v13 = (float(x) for x in V)

    if h is None:
        br = spatial_branches(E, R, V)
        h_val = br.h_plus if br.preferred >= 0 else br.h_minus
    else:
        h_val = float(h)

    xy = 0.5 * (e12 + e32 - e13)
    uw = 0.5 * (v12 + v32 - v13)
    s_sum = r12 + r32 - r13
    xw = 0.5 * (s_sum + h_val)
    yu = 0.5 * (s_sum - h_val)

    w0_sq = e12 * e32 - xy * xy
    if e12 <= 0.0 or w0_sq <= 0.0:
        raise ValueError("Collinear or degenerate triangle: ||x x y||^2 <= 0.")
    x_len = math.sqrt(e12)
    w0 = math.sqrt(w0_sq)

    x = (x_len, 0.0, 0.0)
    y = (xy / x_len, w0 / x_len, 0.0)

    u_x = r12 / x_len
    u_y = (e12 * yu - xy * r12) / (x_len * w0)
    w_x = xw / x_len
    w_y = (e12 * r32 - xy * xw) / (x_len * w0)

    n00 = max(0.0, v12 - u_x * u_x - u_y * u_y)
    n11 = max(0.0, v32 - w_x * w_x - w_y * w_y)
    n01 = uw - u_x * w_x - u_y * w_y

    u_z = math.sqrt(n00)
    w_z = math.copysign(math.sqrt(n11), n01) if n11 > 0.0 else 0.0
    if u_z == 0.0 and w_z < 0.0:
        w_z = -w_z

    u = (u_x, u_y, u_z)
    w = (w_x, w_y, w_z)

    q2 = tuple(-(m1 * x[i] + m3 * y[i]) / M for i in range(3))
    q1 = tuple(q2[i] + x[i] for i in range(3))
    q3 = tuple(q2[i] + y[i] for i in range(3))

    v2 = tuple(-(m1 * u[i] + m3 * w[i]) / M for i in range(3))
    v1 = tuple(v2[i] + u[i] for i in range(3))
    v3 = tuple(v2[i] + w[i] for i in range(3))

    return {
        "masses": (m1, m2, m3),
        "positions": [q1, q2, q3],
        "velocities": [v1, v2, v3],
        "G": float(G),
    }


@dataclass(frozen=True)
class UnpairedBranchModel:
    """Convex ridge-regularized log-density tilt fitted from two unlabeled cohorts."""

    weights: tuple[float, ...]
    ridge: float
    iterations: int
    grad_norm: float

    def predict_proba(self, p_minus, p_plus, feat_minus, feat_plus):
        """Return tilted branch probabilities (q_minus, q_plus)."""
        if p_minus <= 0.0:
            return (0.0, 1.0)
        if p_plus <= 0.0:
            return (1.0, 0.0)
        logit = math.log(p_plus / p_minus) + sum(
            w * (fp - fm) for w, fm, fp in zip(self.weights, feat_minus, feat_plus)
        )
        if logit >= 0.0:
            z = math.exp(-logit)
            q_plus = 1.0 / (1.0 + z)
        else:
            z = math.exp(logit)
            q_plus = z / (1.0 + z)
        return (1.0 - q_plus, q_plus)


def _solve_linear(A, b):
    """Solve dense SPD linear system A x = b via Gaussian elimination with pivoting."""
    n = len(b)
    M = [list(row) + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) <= 1e-18:
            raise ValueError("Singular Hessian in unpaired branch solver.")
        for r in range(col + 1, n):
            fac = M[r][col] / diag
            for c in range(col, n + 1):
                M[r][c] -= fac * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def fit_unpaired_branch_model(
    radial_cohort, transverse_cohort, *, ridge=1e-2, max_iter=30, tol=1e-10
) -> UnpairedBranchModel:
    """Fit anisotropic branch tilt phi(C, t) = w . psi(C, t) without branch labels.

    Minimizes the strictly convex unpaired objective (Equation 5 of the paper):
        L(w) = avg_radial log(p_- exp(w.psi_-) + p_+ exp(w.psi_+))
               - avg_transverse (w.psi) + (ridge / 2) ||w||^2.

    radial_cohort: sequence of (p_minus, p_plus, feat_minus, feat_plus).
    transverse_cohort: sequence of feat_realized vectors.
    """
    if ridge <= 0.0:
        raise ValueError("ridge must be positive.")
    rad = list(radial_cohort)
    trans = [tuple(map(float, row)) for row in transverse_cohort]
    if not rad or not trans:
        raise ValueError("Both radial_cohort and transverse_cohort must be non-empty.")

    d = len(trans[0])
    mean_trans = [sum(row[j] for row in trans) / len(trans) for j in range(d)]
    parsed_rad = []
    for item in rad:
        pm, pp, fm, fp = item
        fm = tuple(map(float, fm))
        fp = tuple(map(float, fp))
        if len(fm) != d or len(fp) != d:
            raise ValueError("Feature dimension mismatch between cohorts.")
        if pm <= 0.0 or pp <= 0.0:
            continue
        parsed_rad.append((math.log(pp / pm), fm, fp, tuple(fp[j] - fm[j] for j in range(d))))
    if not parsed_rad:
        raise ValueError("No valid radial cohort items with positive branch odds.")

    n_r = len(parsed_rad)
    w = [0.0] * d

    def obj_and_grad_hess(wv):
        loss = 0.5 * ridge * sum(x * x for x in wv) - sum(wv[j] * mean_trans[j] for j in range(d))
        grad = [ridge * wv[j] - mean_trans[j] for j in range(d)]
        H = [[ridge if i == j else 0.0 for j in range(d)] for i in range(d)]
        for log_odds, fm, fp, df in parsed_rad:
            dot_m = sum(wv[j] * fm[j] for j in range(d))
            dot_p = sum(wv[j] * fp[j] for j in range(d))
            # log(p_- e^{dot_m} + p_+ e^{dot_p}) up to constant log(p_-):
            # dot_m + log(1 + exp(log_odds + dot_p - dot_m))
            z = log_odds + dot_p - dot_m
            if z >= 0.0:
                ez = math.exp(-z)
                lse = dot_p + log_odds + math.log1p(ez)
                qp = 1.0 / (1.0 + ez)
            else:
                ez = math.exp(z)
                lse = dot_m + math.log1p(ez)
                qp = ez / (1.0 + ez)
            qm = 1.0 - qp
            loss += lse / n_r
            var = qp * qm / n_r
            for j in range(d):
                grad[j] += (qm * fm[j] + qp * fp[j]) / n_r
                dfj = df[j]
                if dfj:
                    vdfj = var * dfj
                    for k in range(d):
                        H[j][k] += vdfj * df[k]
        return loss, grad, H

    gnorm = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        loss, grad, H = obj_and_grad_hess(w)
        gnorm = math.sqrt(sum(g * g for g in grad))
        if gnorm <= tol:
            break
        step = _solve_linear(H, [-g for g in grad])
        # Backtracking Armijo line search
        alpha = 1.0
        slope = sum(grad[j] * step[j] for j in range(d))
        while alpha > 1e-6:
            w_try = [w[j] + alpha * step[j] for j in range(d)]
            loss_try, _, _ = obj_and_grad_hess(w_try)
            if loss_try <= loss + 1e-4 * alpha * slope:
                w = w_try
                break
            alpha *= 0.5
        else:
            w = [w[j] + alpha * step[j] for j in range(d)]

    return UnpairedBranchModel(tuple(w), float(ridge), it, gnorm)

