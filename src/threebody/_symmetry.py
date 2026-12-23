"""Invariant reflection plane and rectilinear exclusions. Exact inputs only."""

from ._rules import sub, dot, norm2, cross, sqroot_upper
from fractions import Fraction as F


def exclusion(m, q, v):
    # Called after initial collisions and nonnegative energy are excluded.
    # Masses include G. All tests concern relative positions and velocities.
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        if m[i] != m[j]:
            continue
        x, u = sub(q[i], q[j]), sub(v[i], v[j])
        if norm2(cross(x, u)):
            continue
        # In the center-of-mass frame reflection across x-perp exchanges i,j.
        if any(dot(x, sub(sub(a[k], a[i]), sub(a[j], a[k]))) for a in (q, v)):
            continue
        rate = dot(x, u) / norm2(x)
        details = dict(
            label="NOT_BOUNDED",
            reason="reflection forces a finite collision",
            pair=[i + 1, j + 1],
            relative_rate=str(rate),
        )
        if rate < 0:
            details["collision_time_upper"] = str(-1 / rate)
        else:
            # E=-h < 0, r=|x|, U <= (a^2+4ac)/r. With r<=D we have
            # (r/r0)'' <= -2a/(r0 D^2). Use outward rounding.
            h = F(0)
            for l, n in ((0, 1), (1, 2), (2, 0)):
                h += (
                    m[l]
                    * m[n]
                    * (
                        1 / sqroot_upper(norm2(sub(q[l], q[n])))
                        - norm2(sub(v[l], v[n])) / (2 * sum(m))
                    )
                )
            if h > 0:
                D = m[i] * (m[i] + 4 * m[k]) / h
                accel = 2 * m[i] / (sqroot_upper(norm2(x)) * D**2)
                limit = (rate + sqroot_upper(rate**2 + 2 * accel)) / accel
                details["collision_time_upper"] = str(limit)
        return details
    # Before a collision the outside bodies remain ordered. Their separation
    # has strictly negative acceleration bounded away from zero if bounded.
    x = sub(q[0], q[1])
    if all(not norm2(cross(x, sub(a[l], a[0]))) for a in (q, v) for l in (1, 2)):
        return dict(label="NOT_BOUNDED", reason="strictly concave rectilinear span")
    return None
