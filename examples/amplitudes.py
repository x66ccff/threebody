"""A local circle of directions and counterexamples outside its range."""

from fractions import Fraction as F
from threebody import classify, miracle1


def launch(t, speed=F("4e-11"), delta=F(0)):
    t = F(t)
    x, z = 2 * t * speed / (1 + t * t), (1 - t * t) * speed / (1 + t * t)
    return dict(
        masses=[4, 4 + delta, 21],
        positions=[(22, 0, 0), (-22, 0, 0), (0, 0, 0)],
        velocities=[(0, 1, 0), (0, -1, 0), (x, 0, z)],
    )


if __name__ == "__main__":
    for t in ["-1", "-1e-500", "0", "1e-500", "1"]:
        d = launch(t)
        r = classify(**d)
        print(t, miracle1(**d), r.label, r.single, r.details.get("past_single"))
    print("Three distinct masses", classify(**launch(1, F("1e-11"), F("1e-11"))).single)
    for i, j in [(3, 58), (3, 111), (162, 115), (162, 116)]:
        d = launch(F(j, 256), F(i, 2048))
        r = classify(**d)
        print("Larger speed", i, j, miracle1(**d), r.single, r.details.get("region"))
