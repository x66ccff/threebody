"""One planar pair and a third body approaching a binary."""

from threebody import classify, miracle1, planar_pair, scalar_features
from fractions import Fraction as F

if __name__ == "__main__":
    circle, fly = planar_pair()
    for state in (circle, fly):
        result = classify(**state, mode="analytic", refine=True)
        print(
            result.label,
            result.single,
            "score",
            format(miracle1(**state), ".12g"),
            "initial rates",
            scalar_features(**state)["pair_rates"],
        )
    incoming = dict(
        masses=["1/2"] * 3,
        positions=[("1/2", 0), ("-1/2", 0), (16, 0)],
        velocities=[(0, "1/2"), (0, "-1/2"), ("-1/2", "1/2")],
    )
    r = classify(**incoming, mode="analytic", refine=True)
    print(r.label, r.single, r.reason)
    print("Outer distance floor", float(F(r.details["outer_floor"])))
    print(
        "Squared departure speed",
        tuple(float(F(x)) for x in r.details["speed_squared_bounds"]),
    )
