"""Rotate one velocity while preserving all velocity inner products."""

from fractions import Fraction as F
from threebody import classify, miracle1


def launch(t=0, speed="1e-35", middle=21):
    t, eps, k = map(F, (t, speed, middle))
    x = eps * 2 * t / (1 + t * t)
    z = eps * (1 - t * t) / (1 + t * t)
    r = 1 + k
    return dict(
        masses=[4, 4, k],
        positions=[(r, 0, 0), (-r, 0, 0), (0, 0, 0)],
        velocities=[(0, 1, 0), (0, -1, 0), (x, 0, z)],
    )


if __name__ == "__main__":
    for t in ("-1", "-1e-500", "0", "1e-500", "1"):
        d = launch(t)
        r = classify(**d)
        print(t, miracle1(**d), r.label, r.single, r.details.get("past_single"))
