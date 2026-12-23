"""Compare local stability with the separate question of orbital confinement."""

from threebody import classify, euler_band


def launch(speed="1e-300"):
    return dict(
        masses=[4, 4, 8],
        positions=[(1, 0, 0), (-1, 0, 0), (0, 0, 0)],
        velocities=[("4.05", 1, 0), ("-4.05", -1, 0), (0, 0, speed)],
    )


if __name__ == "__main__":
    for k in (1, 2, 4, 8, 13, 14):
        ans = euler_band(k, "-1/8")
        print(k, ans["regime"], ans.get("turns"), ans.get("scale"))
    for speed in ("1e-300", "1e-24"):
        result = classify(**launch(speed), refine=True)
        print(speed, result.label, result.details.get("family"), result.distance_bounds)
