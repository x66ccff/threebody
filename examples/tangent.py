"""An initially tangential escape. No integration or stored reference case."""
from fractions import Fraction
from threebody import classify, distance_envelope, growth_index

state = dict(
    masses=["1/2"] * 3,
    positions=[("1/2", 0), ("-1/2", 0), (12, 0)],
    velocities=[(0, "1/2"), (0, "-1/2"), (0, ".68")],
)

if __name__ == "__main__":
    r = classify(**state, mode="analytic", refine=True)
    print(r.label, r.single, r.reason)
    print("Bounds on squared limiting speed", *map(Fraction, r.details["speed_squared_bounds"]))
    print("Distance ceiling at t=10 under sublinear growth", float(distance_envelope(**state, elapsed=10)))
    # Illustrative readings only. No dynamics are inferred from a finite table.
    print("Example index for two distances 1 and 3 at t=2", growth_index([1, 1, 1], [1, 3], 2))
