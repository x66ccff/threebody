"""Exact comparison of labelled mutual-distance histories for Newtonian triples."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional
from ._rules import dot, norm2, sub
from . import _parse


@dataclass(frozen=True)
class DistanceData:
    """All entries are rational for rational data. Edge order is 23, 31, 12."""

    masses: tuple[Fraction, ...]  # G times masses, in labelled order
    distance2: tuple[Fraction, ...]
    dilation: tuple[Fraction, ...]  # half derivative of distance2
    speed2: tuple[Fraction, ...]
    skew: Fraction  # x dot y' - y dot x', with x=q1-q2, y=q3-q2

    @property
    def separation_order(self) -> Optional[int]:
        """Order at which a different skew would first change a squared length.

        This says nothing about the existence of a second physical state.
        None means equal-sided evolution up to a possible collision.
        """
        for i, row in enumerate((self.distance2, self.dilation, self.speed2)):
            if len(set(row)) != 1:
                return i + 3
        return None


def distance_data(masses, positions, velocities, G=1):
    """Build the reduced data of a collision-free state, without integration."""
    m, q, v = _parse(masses, positions, velocities, G)
    edges = ((1, 2), (2, 0), (0, 1))
    x, u = [tuple(sub(a[i], a[j]) for i, j in edges) for a in (q, v)]
    d = tuple(map(norm2, x))
    if min(d) == 0:
        raise ValueError("Initial collisions are outside the distance equations")
    return DistanceData(
        tuple(m),
        d,
        tuple(map(dot, x, u)),
        tuple(map(norm2, u)),
        dot(x[0], u[2]) - dot(x[2], u[0]),
    )


def first_distance_difference(left, right) -> Optional[int]:
    """First differing derivative order of labelled squared distances, or None.

    Inputs are state dictionaries with the same G times labelled masses.
    None implies identical distance histories on their entire maximal
    collision-free interval. It makes no prediction about boundedness.
    """
    a, b = (distance_data(**state) for state in (left, right))
    if a.masses != b.masses:
        raise ValueError("Effective labelled masses must agree")
    for i, key in enumerate(("distance2", "dilation", "speed2")):
        if getattr(a, key) != getattr(b, key):
            return i
    if a.skew == b.skew:
        return None
    return a.separation_order
