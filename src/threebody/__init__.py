"""Fast, selective criteria for positive-mass Newtonian triples."""

from dataclasses import dataclass, asdict
from fractions import Fraction
from decimal import Decimal
from pathlib import Path
from typing import Optional
import json
from . import _rules as rules

__version__ = "0.1.0"


@dataclass(frozen=True)
class Result:
    label: str
    reason: str
    single: Optional[int]
    distance_bounds: Optional[tuple[str, str]]
    details: dict

    def to_dict(self):
        return asdict(self)


def example(tilt=0):
    """One of four exact research examples. Body numbers start at one."""
    if type(tilt) is not int or tilt not in (0, 48, -48, 192):
        raise ValueError("Choose 0, 48, -48 or 192.")
    return json.loads(
        (Path(__file__).parent / "data" / f"tilt{tilt}.json").read_text(
            encoding="utf8"
        ),
        parse_float=str,
    )


def number(x):
    if isinstance(x, bool):
        raise ValueError("Expected a finite number, decimal or fraction string.")
    if not isinstance(x, (int, str, Fraction, Decimal, float)) and hasattr(x, "item"):
        x = x.item()
    if isinstance(x, bool):
        raise ValueError("Boolean is not a physical input")
    return Fraction(x)


def classify(
    masses, positions, velocities, G=1, *, mode="research", precision=384, refine=False
):
    """Classify one state. Float inputs denote their precise binary values.

    analytic uses direct criteria. research also tests stored local regions.
    refine=True enables a slower algebraic outward-escape test for unresolved states.
    precision controls square-root enclosures only. No trajectory is integrated.
    """
    if type(precision) is not int or not 64 <= precision <= 4096:
        raise ValueError("precision must be an integer from 64 to 4096")
    if mode not in ("analytic", "research"):
        raise ValueError("mode must be analytic or research")
    if type(refine) is not bool:
        raise ValueError("refine must be True or False")
    m, q, v = _parse(masses, positions, velocities, G)
    token = rules.bits.set(precision)
    try:
        d = dict(masses=m, positions=q, velocities=v)
        r = rules.energy_branch(m, q, v)
        if r is None and mode == "research":
            r = rules.positive(d) or rules.escape(d)
        if r is None:
            r = rules.previous(m, q, v)
        bounds = None
        if "distance_lower" in r:
            bounds = (r["distance_lower"], r["distance_upper"])
        if r["label"] in ("UNKNOWN", "BOUNDED") and not bounds:
            b = rules.bounds(m, q, v)
            if "min_distance_lower" in b:
                bounds = (b["min_distance_lower"], b["max_distance_upper"])
                r.update(label="BOUNDED", reason="axial angular momentum and energy")
        if refine and r["label"] == "UNKNOWN":
            from ._barrier import assess

            for k in range(3):
                status = assess((m, q + v), k)
                if status == "escape":
                    r = dict(
                        label="HYPERBOLIC_ESCAPE",
                        single=k + 1,
                        reason="optimized outward radial barrier",
                    )
                    break
                if status == "nonreturn":
                    r = dict(
                        label="NOT_BOUNDED",
                        reason="outward motion or future singularity",
                    )
        who = r.get("single") if r["label"] == "HYPERBOLIC_ESCAPE" else None
        return Result(
            r["label"], r.get("reason", r.get("family", r["label"])), who, bounds, r
        )
    finally:
        rules.bits.reset(token)


def _parse(masses, positions, velocities, G):
    try:
        g = number(G)
        if any(
            isinstance(x, (str, bytes, dict)) for x in (masses, positions, velocities)
        ):
            raise ValueError

        def vec(x):
            if isinstance(x, (str, bytes, dict)):
                raise ValueError
            return tuple(map(number, x))

        m = [number(z) * g for z in masses]
        q, v = ([vec(row) for row in x] for x in (positions, velocities))
        if (
            g <= 0
            or len(m) != 3
            or min(m) <= 0
            or len(q) != 3
            or len(v) != 3
            or {len(x) for x in q + v} not in ({2}, {3})
        ):
            raise ValueError
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(
            "Expected positive G, three positive masses and matching 3 by 2 or 3 by 3 arrays of finite numbers."
        ) from exc
    if len(q[0]) == 2:
        q = [row + (Fraction(0),) for row in q]
        v = [row + (Fraction(0),) for row in v]
    return m, q, v


def classify_many(states, **options):
    """Yield one Result per state dictionary, preserving order."""
    for state in states:
        yield classify(**state, **options)


from .directions import (
    Direction,
    propose_directions,
    miracle1,
    zero_ratio,
    direction_features,
)

__all__ = [
    "classify",
    "classify_many",
    "example",
    "Result",
    "Direction",
    "propose_directions",
    "miracle1",
    "zero_ratio",
    "direction_features",
]
