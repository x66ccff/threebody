"""Exact planar pairs with a shared velocity field, energy and angular momentum."""

from fractions import Fraction as F
from . import number


def planar_pair(a="3/2", ratio="1/18"):
    """Return two rational Newtonian initial states (G=1).

    Here a is the outer coordinate of the circular Euler configuration
    (1 < a < 2). The second state's inner separation divided by its third
    coordinate is ratio (0 < ratio <= 1/16). Velocities are identical.
    The derivation of the second state's escape awaits independent review.
    The function constructs inputs, and does not assign labels.
    """
    a, w = number(a), number(ratio)
    if not 1 < a < 2 or not 0 < w <= F(1, 16):
        raise ValueError("Require 1 < a < 2 and 0 < ratio <= 1/16")
    b = a - 1
    alpha = (1 - b**3) / (a**3 - b**3)
    beta = 1 - alpha
    g = alpha * a * w + beta * b * w / (1 + w)
    d = (1 - g) / (1 + g)
    h = d / w
    k = (h - a) / (1 + d)
    A = (1 + k) / (beta * b * b)
    B = k / (alpha * a * a)
    lam = A + B + 1 / a**2 - 1 / b**2

    def state(q):
        return dict(
            masses=[A / lam, B / lam, 1 / lam],
            positions=[(t, 0) for t in q],
            velocities=[(0, 0), (0, 1), (0, a)],
        )

    return state([0, 1, a]), state([0, -d, h])
