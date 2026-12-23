"""Exact rational companion to the equilateral pair. No floating geometry."""

from threebody import classify, miracle1, scalar_features

m = [1, 1, 1]
q = [("1/2", 0, 0), ("-1/2", 0, 0), (0, "3/4", 0)]
bounded = [(0, 0, "1/2"), (0, 0, "-1/2"), (0, -1, 0)]
collision = [("-1/2", 0, 0), ("1/2", 0, 0), (0, 0, 1)]
for v in (bounded, collision):
    result = classify(m, q, v, mode="analytic")
    print(result.label, result.reason)
    print("miracle1", miracle1(m, q, v))
    print("rates of sides 12,23,31", scalar_features(m, q, v)["pair_rates"])
    if "collision_time_upper" in result.details:
        print("collision by", result.details["collision_time_upper"])
