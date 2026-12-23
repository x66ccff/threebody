"""One exact circular solution and a two-sided family of spatial escapes."""

from fractions import Fraction as F
from threebody import classify


def triple(x=F(0)):
    x = F(x)
    z = F(7, 128)
    m = F(42392300668, 39068294625)
    O = (m + 4) / 8 + 6 * ((1 - z) ** -2 + (1 + z) ** -2)
    g = [-6 * (1 + z) / m, -6 * (1 - z) / 4, F(1)]
    q = [(r + x * u, x * u / 10, 0) for r, u in zip([1, -1, z], g)]
    v = [(-b, r, b) for (r, b, _) in q]
    return dict(
        masses=[m, 4, 12],
        positions=[tuple(O * t for t in row) for row in q],
        velocities=v,
    )


if __name__ == "__main__":
    for t in (0, "1e-27", "-1e-27", "1e-42", "1e-100", "1e-500"):
        d = triple(t)
        r = classify(**d)
        print(
            t,
            classify(**d, mode="analytic").label,
            r.label,
            r.single,
            r.details.get("both_time_directions"),
        )
        assert r.label == ("HYPERBOLIC_ESCAPE" if t else "BOUNDED")
