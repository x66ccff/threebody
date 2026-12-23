"""Floating-point diagnostics and search proposals. These never assign a class."""

from dataclasses import dataclass, asdict
from math import acos, atan2, cos, sin, pi, hypot, isfinite, fsum, sqrt
from . import _parse, number
from ._rules import sub


@dataclass(frozen=True)
class Direction:
    """Angle in radians, normalized derivative product, and trial velocities."""

    angle: float
    score: float
    velocities: tuple[tuple[float, ...], ...]

    def to_dict(self):
        return asdict(self)


def zero_ratio(masses):
    """K/|U| where a historical SR model predicts zero. No dynamical guarantee."""
    m = tuple(map(number, masses))
    if len(m) != 3 or min(m) <= 0:
        raise ValueError("Expected three positive masses")
    mu = float(min(m) / sum(m))
    return mu * (0.4798817763451121 - mu) / 0.10730364255460813


def _planar(masses, positions, velocities, G):
    m, q, v = _parse(masses, positions, velocities, G)
    if any(a[2] != b[2] for arr in (q, v) for a, b in zip(arr, arr[1:])):
        raise ValueError(
            "Direction search requires a common xy plane and equal vertical velocities."
        )
    M = sum(m)
    cm = tuple(sum(t * a[k] for t, a in zip(m, v)) / M for k in range(3))
    r = [tuple(map(float, sub(a, q[0])[:2])) for a in q]
    w = [tuple(map(float, sub(a, cm)[:2])) for a in v]
    return [float(t / number(G)) for t in m], r, w, tuple(map(float, cm))


def _components(m, r, w, G):
    # The sine coefficient is the same measurement after a quarter turn.
    rows = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        x, y = sub(r[i], r[j])
        a, b = sub(w[i], w[j])
        d = hypot(x, y)
        if not d:
            raise ValueError("Positions must be distinct at floating-point precision")
        rows.append((m[i] * m[j], d, a * a + b * b, x * a + y * b, y * a - x * b))
    S = fsum(p * t for p, d, t, u, v in rows)
    if not S:
        raise ValueError("Nonzero relative velocity is required")
    U = fsum(p / d for p, d, t, u, v in rows)
    L = fsum(p * d**4 for p, d, t, u, v in rows)
    tau = sqrt(fsum(p * d * d for p, d, t, u, v in rows) / S)
    flow = tuple(-tau * fsum(z[0] * z[k] / z[1] ** 3 for z in rows) / U for k in (3, 4))
    stretch = tuple(
        tau * fsum(z[0] * z[k] * z[1] ** 2 for z in rows) / L for k in (3, 4)
    )
    ratio = S / (2 * fsum(m) * float(number(G)) * U)
    if not all(isfinite(x) for x in (*flow, *stretch, ratio)) or ratio <= 0:
        raise ValueError("Rescale the problem for floating-point diagnostics")
    return flow, stretch, ratio


def direction_features(masses, positions, velocities, G=1):
    """Return dimensionless potential and fourth-moment rates, score, and K/|U|."""
    m, r, w, _ = _planar(masses, positions, velocities, G)
    (f, _), (s, _), ratio = _components(m, r, w, G)
    return dict(flow=f, stretch=s, score=f * s, ratio=ratio, zero_ratio=zero_ratio(m))


def propose_directions(
    masses, positions, velocities, G=1, *, target_zero=False, grid=None
):
    """Return two antipodal trial velocity fields. Inputs are never changed.

    By default preserve internal kinetic energy. With target_zero=True,
    rescale to the fitted zero surface first. grid=128 uses the exact angular
    grid of the benchmark. None maximizes the continuous product directly.
    """
    if type(target_zero) is not bool or not (
        grid is None or type(grid) is int and grid == 128
    ):
        raise ValueError("Expected target_zero=True/False and grid=None or 128")
    v = [tuple(row) for row in velocities]
    m, r, w, cm = _planar(masses, positions, v, G)
    (a, b), (c, d), ratio = _components(m, r, w, G)
    if min(hypot(a, b), hypot(c, d)) < 1e-14:
        raise ValueError("Direction is undefined or poorly conditioned for this state")
    t = (atan2(a * d + b * c, a * c - b * d) / 2) % pi
    if grid is not None:
        offset = 3.5 * 2 * pi / 1024
        t = offset + (round((t - offset) * 64 / pi) % 64) * pi / 64
    scale = sqrt(zero_ratio(m) / ratio) if target_zero else 1.0
    C, S = cos(t), sin(t)
    product = (a * C + b * S) * (c * C + d * S)

    def one(sign):
        V = tuple(
            (
                cm[0] + sign * scale * (x * C - y * S),
                cm[1] + sign * scale * (x * S + y * C),
                cm[2],
            )[: len(v[0])]
            for x, y in w
        )
        if not all(isfinite(x) for row in V for x in row):
            raise ValueError("Rescale the trial velocities")
        return Direction(t if sign == 1 else t + pi, product, V)

    return one(1), one(-1)


def _cross3(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rodrigues(vec, axis, c, s):
    # Rotate 3D vector around unit axis by angle with cos=c, sin=s.
    dot_av = fsum(a * b for a, b in zip(axis, vec))
    cr = _cross3(axis, vec)
    return tuple(
        vec[k] * c + cr[k] * s + axis[k] * dot_av * (1.0 - c) for k in range(3)
    )


def propose_directions_3d(masses, positions, velocities, G=1, *, target_zero=False):
    """Closed-form antipodal velocity rotations around the triangle normal in 3D.

    Preserves center-of-mass velocity, out-of-plane velocity components, and
    internal kinetic energy (unless target_zero=True). Reduces to
    propose_directions() on planar xy triples up to axis orientation.
    """
    if type(target_zero) is not bool:
        raise ValueError("Expected target_zero=True/False")
    m_raw, q_raw, v_raw = _parse(masses, positions, velocities, G)
    M = sum(m_raw)
    cm = tuple(float(sum(t * a[k] for t, a in zip(m_raw, v_raw)) / M) for k in range(3))
    q = [tuple(map(float, a)) for a in q_raw]
    w = [tuple(float(a[k]) - cm[k] for k in range(3)) for a in v_raw]
    m = [float(t / number(G)) for t in m_raw]

    # Unit normal to the three-body triangle plane
    n_vec = _cross3(sub(q[0], q[1]), sub(q[2], q[1]))
    n_norm = hypot(*n_vec)
    if n_norm < 1e-14:
        raise ValueError("Collinear positions: triangle normal is undefined")
    axis = tuple(x / n_norm for x in n_vec)

    rows = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        r_ij = sub(q[i], q[j])
        w_ij = sub(w[i], w[j])
        d = hypot(*r_ij)
        if not d:
            raise ValueError("Positions must be distinct at floating-point precision")
        nw_ij = _cross3(axis, w_ij)
        u0 = fsum(x * y for x, y in zip(r_ij, w_ij))
        u90 = fsum(x * y for x, y in zip(r_ij, nw_ij))
        rows.append((m[i] * m[j], d, fsum(y * y for y in w_ij), u0, u90))

    S_kin = fsum(p * t for p, d, t, u0, u90 in rows)
    if not S_kin:
        raise ValueError("Nonzero relative velocity is required")
    U = fsum(p / d for p, d, t, u0, u90 in rows)
    L = fsum(p * d**4 for p, d, t, u0, u90 in rows)
    tau = sqrt(fsum(p * d * d for p, d, t, u0, u90 in rows) / S_kin)
    a, b = tuple(-tau * fsum(z[0] * z[k] / z[1] ** 3 for z in rows) / U for k in (3, 4))
    c, d = tuple(tau * fsum(z[0] * z[k] * z[1] ** 2 for z in rows) / L for k in (3, 4))
    ratio = S_kin / (2 * fsum(m) * float(number(G)) * U)
    if not all(isfinite(x) for x in (a, b, c, d, ratio)) or ratio <= 0:
        raise ValueError("Rescale the problem for floating-point diagnostics")
    if min(hypot(a, b), hypot(c, d)) < 1e-14:
        raise ValueError("Direction is undefined or poorly conditioned for this state")

    t = (atan2(a * d + b * c, a * c - b * d) / 2) % pi
    scale = sqrt(zero_ratio(m) / ratio) if target_zero else 1.0
    C, S = cos(t), sin(t)
    product = (a * C + b * S) * (c * C + d * S)
    dim = len(velocities[0])

    def one(sign):
        V = []
        for wi in w:
            rot = _rodrigues(wi, axis, sign * C, sign * S)
            V.append(tuple(cm[k] + scale * rot[k] for k in range(dim)))
        if not all(isfinite(x) for row in V for x in row):
            raise ValueError("Rescale the trial velocities")
        return Direction(t if sign == 1 else t + pi, product, tuple(V))

    return one(1), one(-1)


def miracle1(masses, positions, velocities, G=1):
    """Historical screening score in the center-of-mass frame. Unit and order sensitive."""
    m, r, v, q = _scalar_data(masses, positions, velocities, G)
    speed = [hypot(*x) for x in v]
    if min(speed) == 0:
        raise ValueError("miracle1 requires nonzero speeds in the center-of-mass frame")
    angles = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        c = fsum(x * y for x, y in zip(v[i], v[j])) / (speed[i] * speed[j])
        angles.append(acos(max(-1.0, min(1.0, c))))
    a, b, c = angles
    if a + b < 1e-14:
        raise ValueError("Undefined velocity angle")
    kin = fsum(t * s * s for t, s in zip(m, speed)) / 2
    z = -10 * speed[0] * speed[1] * speed[2] / kin
    ratio = m[0] / m[1]
    prod = a * b * c
    f = (
        (a - ratio + prod + (1 + z) / ratio) / (a + b)
        - (a**3 + b**3 + c**3) ** (1 / 3)
        + z
    )
    return abs(f) ** (2 / 3) / (1 + q + q**3 * prod**2)


def _scalar_data(masses, positions, velocities, G):
    # Internal velocities in 2D or 3D. This extension agrees with the planar
    # historical formula, including its dependence on physical mass units.
    m, r, v = _parse(masses, positions, velocities, G)
    total = sum(m)
    cm = tuple(sum(t * a[k] for t, a in zip(m, v)) / total for k in range(3))
    w = [tuple(map(float, sub(a, cm))) for a in v]
    mass = [float(t / number(G)) for t in m]
    pairs = [(0, 1), (1, 2), (2, 0)]
    d = [hypot(*sub(r[i], r[j])) for i, j in pairs]
    if min(d) <= 0:
        raise ValueError("Coincident initial positions")
    U = float(number(G)) * fsum(mass[i] * mass[j] / h for (i, j), h in zip(pairs, d))
    K = fsum(t * hypot(*a) ** 2 for t, a in zip(mass, w)) / 2
    if min(K, U) <= 0 or not isfinite(K + U):
        raise ValueError("Degenerate scalar features")
    return mass, r, w, K / U


def scalar_features(masses, positions, velocities, G=1):
    """Instantaneous normalized rates in 2D or 3D. No angular scan."""
    m, r, w, ratio = _scalar_data(masses, positions, velocities, G)
    M = fsum(m)
    K = fsum(t * hypot(*a) ** 2 for t, a in zip(m, w)) / 2
    rows = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        x, u = sub(r[i], r[j]), sub(w[i], w[j])
        rows.append((m[i] * m[j], hypot(*x), fsum(a * b for a, b in zip(x, u))))
    I = fsum(p * d * d for p, d, l in rows) / M
    tau = sqrt(I / (2 * K))
    flow = (
        -tau * fsum(p * l / d**3 for p, d, l in rows) / fsum(p / d for p, d, l in rows)
    )
    stretch = (
        tau
        * fsum(p * l * d**2 for p, d, l in rows)
        / fsum(p * d**4 for p, d, l in rows)
    )
    radial = tuple(l / d for _, d, l in rows)
    return dict(
        flow=flow,
        stretch=stretch,
        score=flow * stretch,
        ratio=ratio,
        zero_ratio=zero_ratio(m),
        pair_rates=radial,
        cubic_rate=fsum((tau * l / d**2) ** 3 for _, d, l in rows),
    )
