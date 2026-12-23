"""Finite observation windows and a one-bit-at-a-time orbit monitor.

A finite output is information about a finite time interval. Neither an
alarm nor a quiet prefix makes a permanent stability decision.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from . import _parse, number
from ._rules import norm2, sub, roots, bits
from ._outgoing import _cube_upper
from . import escape

_EDGES = tuple(combinations(range(3), 2))


def gap_ceiling(masses, diameter, duration, G=1, *, energy=None, precision=128):
    """Bound all distances between two observations on an existing classical arc.

    diameter is a common UPPER bound on both endpoint diameters. Supply twice
    the longer of two different pair lengths if the third length is unknown.
    energy, if supplied, is the exact total internal energy in the center-of-mass
    frame (original masses and G). If omitted, both energy signs are covered.
    No assumption of global existence or of a minimum distance is required.
    """
    if type(precision) is not int or not 64 <= precision <= 4096:
        raise ValueError("precision must be an integer from 64 to 4096")
    if isinstance(masses, (str, bytes, dict)):
        raise ValueError("three masses required")
    m = list(map(number, masses))
    g, D, h = map(number, (G, diameter, duration))
    if len(m) != 3 or min(m + [D, g]) <= 0 or h < 0:
        raise ValueError(
            "positive masses, G and diameter and a nonnegative duration required"
        )
    if h == 0:
        return D
    ctx = bits.set(precision)
    try:
        M = sum(m)
        A = sum(m[i] * m[j] for i, j in _EDGES)
        mu = min(m[i] * m[j] / (m[i] + m[j]) for i, j in _EDGES)

        def inertia(L):
            # E >= -L.
            return roots((A * D * D / M + L * h * h / 2) / mu)[1]

        # pi > 3.14159265358979323846264338327950288419716939937510.
        pi_lo = F("3.14159265358979323846264338327950288419716939937510")
        peak = _cube_upper(2 * g * M * h * h / (pi_lo * pi_lo))

        def arch(B):
            # E <= -G*A/B.
            return max(3 * B, D + B) + peak

        if energy is not None:
            E = number(energy)
            if E >= 0:
                return inertia(0)
            return min(inertia(-E), arch(g * A / (-E)))
        # Either E >= -G*A/B or E <= -G*A/B for every positive B.
        # Any finite choice is sound. Bisect to reduce the larger upper bound.
        lo = F(0)
        hi = inertia(g * A / (D + peak)) + D + peak
        best = arch(hi)
        for _ in range(48):
            B = (lo + hi) / 2
            x, y = inertia(g * A / B), arch(B)
            best = min(best, max(x, y))
            if x > y:
                lo = B
            else:
                hi = B
        return best
    finally:
        bits.reset(ctx)


@dataclass(frozen=True)
class WatchReading:
    time: F
    scale: int
    alarm: bool
    until: F
    steps_used: int

    @property
    def distance_bounds(self):
        """Bounds for every pair on [time, until], absent on alarms."""
        if self.alarm:
            return None
        a = F(1, 2 * self.scale)
        return a, self.scale + a


def watch(masses, positions, velocities, G=1, *, step_budget=4096):
    """Yield interval-validated one-bit readings, starting at physical time 0.

    An alarm means at least one distance is <= 2/scale or >= scale/2.
    The next query uses four times the scale at the same instant. A quiet
    reading gives bounds over a nonzero interval via .distance_bounds.
    With step_budget=None the ideal infinite stream has only finitely many
    alarms exactly for global orbits permanently confined away from collision.
    Budget exhaustion ends the iterator and implies no physical conclusion.
    """
    if step_budget is not None and (type(step_budget) is not int or step_budget < 0):
        raise ValueError("step_budget must be nonnegative or None")
    m, q0, v0 = _parse(masses, positions, velocities, G)
    if any(q0[i] == q0[j] for i, j in _EDGES):
        raise ValueError("initial collision")
    mu = min(m[i] * m[j] / (m[i] + m[j]) for i, j in _EDGES)
    A = sum(m[i] * m[j] for i, j in _EDGES)
    K = sum(m[i] * m[j] * norm2(sub(v0[i], v0[j])) for i, j in _EDGES) / (2 * sum(m))
    q0 = [sub(q, q0[0]) for q in q0]
    v0 = [sub(v, v0[0]) for v in v0]
    C = 1 << isqrt((2 * (K + 2 * A) / mu) // 1).bit_length()
    scale = 4
    denom = 16 * C
    time = F(0)
    used = 0
    N = denom

    def start(N):
        S = 1 << (64 + 4 * N.bit_length())

        def box(rows):
            return [tuple((z * S // 1, -((-z * S) // 1)) for z in row) for row in rows]

        return S, box(q0), box(v0)

    S, q, v = start(N)
    reached = F(0)
    while True:
        try:
            while reached < time:
                if step_budget is not None and used >= step_budget:
                    return
                used += 1
                q, v = escape.step(S, N, m, q, v)
                reached += F(1, N)
            ranges = [escape.dist(escape.sub(q[i], q[j])) for i, j in _EDGES]
            if all(a * scale >= S and b <= S * scale for a, b in ranges):
                end = time + F(1, denom)
                yield WatchReading(time, scale, False, end, used)
                time = end
            elif any(b * scale <= 2 * S or 2 * a >= scale * S for a, b in ranges):
                yield WatchReading(time, scale, True, time, used)
                scale *= 4
                denom *= 8
                N = max(N, denom)
            else:
                raise escape.Wide
        except escape.Wide:
            # Maintain the physical query and alarm record across refinements.
            N *= 2
            S, q, v = start(N)
            reached = F(0)
