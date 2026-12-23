"""Finite interval coverage for a symmetric collapse."""

from threebody import watch, gap_ceiling

if __name__ == "__main__":
    print(
        "Ceiling with endpoint diameters <= 2 over 10 time units",
        float(gap_ceiling([1, 1, 1], 2, 10)),
    )
    states = watch([1, 1, 1], [(-1, 0), (1, 0), (0, 0)], [(0, 0)] * 3, step_budget=800)
    for row in states:
        if row.alarm:
            print("Alarm at", row.time, "for scale", row.scale)
        else:
            last = row
    print("Finite coverage ends at", last.until)
    print("Distance bounds on the final covered step", last.distance_bounds)
