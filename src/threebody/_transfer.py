"""Transport precomputed escape boxes by the exact Newton symmetries.

All matrix entries and sign comparisons are rational. Reflections are allowed.
A missed box is inconclusive. Assumes the reference box's dynamical result.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
from ._rules import norm2, cross, dot, roots


def centered(rows):
    offsets = tuple(sum(c, F(0)) / 3 for c in zip(*rows))
    return tuple(tuple(v - h for v, h in zip(row, offsets)) for row in rows)


def fits(X, Y, limit2):
    """Exactly decide min_{O orthogonal} ||X O - Y||_F^2 <= limit2."""
    if limit2 < 0:
        return False
    threshold = (sum(map(norm2, X)) + sum(map(norm2, Y)) - limit2) / 2
    if threshold <= 0:
        return True
    cols = tuple(zip(*Y))
    a, b, c = [tuple(dot(u, v) for v in cols) for u in zip(*X)]
    p = norm2(a) + norm2(b) + norm2(c)
    delta = threshold**2 - p
    if delta <= 0:
        return True
    ab = cross(a, b)
    q = norm2(ab) + norm2(cross(b, c)) + norm2(cross(c, a))
    r = abs(dot(ab, c))
    return delta**2 <= 4 * q + 8 * r * threshold


@lru_cache(maxsize=1)
def regions():
    base = Path(__file__).parent / "data"
    boxes = []
    for tilt, who in ((48, 1), (-48, 2), (192, 3)):
        state = json.loads(
            (base / f"tilt{tilt}.json").read_text(encoding="utf8"),
            parse_float=F,
            parse_int=F,
        )
        boxes.append((f"tilt{tilt}", who, F("1e-8"), state))
    for name in (
        "triangles.json",
        "archive.json",
        "jets.json",
        "band.json",
        "amplitude.json",
    ):
        for item in json.loads((base / name).read_text(encoding="utf8")):
            boxes.append((item["tag"], item["who"], F(item["radius"]), item["state"]))
    refs = []
    for tag, who, rho, state in boxes:
        m = tuple(map(F, state["masses"]))
        q, v = (
            tuple(tuple(map(F, row)) for row in state[k])
            for k in ("positions", "velocities")
        )
        Y = centered(q) + centered(v)
        refs.append((tag, who, rho, m, q, v, Y, sum(map(norm2, Y[:3]))))
    return tuple(refs)


def direct(q, v, r, w, rho):
    for trial, ref in ((q, r), (v, w)):
        for a, b in zip(zip(*trial), zip(*ref)):
            offsets = [u - t for u, t in zip(a, b)]
            if max(offsets) - min(offsets) > 2 * rho:
                return False
    return True


def possible(X, Y, mu, rho, upper=None):
    """Necessary Gram inequalities for a fit at ANY speed, not a verdict."""
    eps = 2 * rho  # >= sqrt(2) rho
    a, b = roots(sum(map(norm2, X[:3])))
    c, d = roots(sum(map(norm2, Y[:3])))
    if not a or c <= eps:
        return True
    lo, hi = (c - eps) / b, (d + eps) / a
    sv = roots(mu / hi)[0], roots((mu if upper is None else upper) / lo)[1]
    scales = [(lo, hi)] * 3 + [sv] * 3
    lengths = [roots(norm2(y))[1] for y in Y]
    for i in range(6):
        for j in range(i + 1):
            u = dot(X[i], X[j])
            bounds = [u * scales[i][k] * scales[j][k] for k in (0, 1)]
            v = dot(Y[i], Y[j])
            err = eps * (lengths[i] + lengths[j] + eps)
            if max(bounds) < v - err or min(bounds) > v + err:
                return False
    return True


def match(m, q, v, *, exact=True):
    """Inputs parsed to fractions, G absorbed in m, collisions excluded."""
    total = sum(m)
    Q, V = centered(q), centered(v)
    size = sum(map(norm2, Q))
    if not size:
        return None
    deferred = []
    for tag, who, rho, refm, r, w, Y, size0 in regions():
        # Total-mass normalization gives a canonical ratio for the tube.
        mu = F(sum(refm)) / total
        for order in permutations(range(3)):
            pairs = [(m[i], refm[j]) for j, i in enumerate(order)]
            if all(abs(a - b) <= rho for a, b in pairs) and direct(
                [q[i] for i in order], [v[i] for i in order], r, w, rho
            ):
                how = "translation and boost"
            else:
                lo = max((b - rho) / a for a, b in pairs)
                hi = min((b + rho) / a for a, b in pairs)
                if lo > hi:
                    continue
                X = tuple(rows[i] for rows in (Q, V) for i in order)
                if not possible(X, Y, lo, rho, hi):
                    continue
                if exact:
                    deferred.append((tag, who, rho, order, X, Y, lo, hi))
                if not lo <= mu <= hi:
                    continue
                # Cheap witness first. The speed is rational, and length
                # is recomputed to make the similarity relation exact.
                length0 = roots(size0 / size)[1]
                speed = roots(mu / length0)[1]
                length = mu / speed**2
                trial = tuple(
                    tuple((length if i < 3 else speed) * x for x in row)
                    for i, row in enumerate(X)
                )
                if fits(trial, Y, 2 * rho**2):
                    how = "orthogonal fit and Newton scaling"
                elif exact:
                    from ._scale import intersects

                    if not intersects(X, Y, mu, 2 * rho**2):
                        continue
                    how = "positive root of the Newton scaling polynomial"
                else:
                    continue
            return dict(
                label="HYPERBOLIC_ESCAPE",
                single=order[who - 1] + 1,
                region=tag,
                mapping=how,
                order=[i + 1 for i in order],
                reason="escape under symmetry, conditional on interval bounds",
            )
    for tag, who, rho, order, X, Y, lo, hi in deferred:
        from ._scale import intersects_interval

        if intersects_interval(X, Y, lo, hi, 2 * rho**2):
            return dict(
                label="HYPERBOLIC_ESCAPE",
                single=order[who - 1] + 1,
                region=tag,
                mapping="joint length and speed fit",
                order=[i + 1 for i in order],
                reason="escape under symmetry, conditional on interval bounds",
            )
    return None
