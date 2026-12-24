import unittest, math, sys, subprocess, json
from fractions import Fraction as F
from threebody import (
    classify,
    classify_many,
    example,
    propose_directions,
    direction_features,
    miracle1,
    zero_ratio,
)


def planar():
    return dict(
        masses=[1, 2, 3],
        positions=[[1, 0], [0, 1], [-1, -1]],
        velocities=[[0, 1], [1, 0], [0, -1]],
    )


def boundary(speed):
    return dict(
        masses=[1] * 3,
        positions=[[0, -1], [0, 1], [10, 0]],
        velocities=[["-1/2", 0], ["1/2", 0], [speed, 0]],
    )


class TestAPI(unittest.TestCase):
    def test_barrier(self):
        low, mid, high = map(
            boundary, ["0.79", "0.7919851548475724", "0.7919851548475725"]
        )
        self.assertEqual(classify(**low, refine=True).label, "UNKNOWN")
        self.assertEqual(classify(**high).label, "UNKNOWN")
        for st in (mid, high):
            r = classify(**st, refine=True)
            self.assertEqual((r.label, r.single), ("HYPERBOLIC_ESCAPE", 3))
        for i in range(3):
            d = {k: v[i:] + v[:i] for k, v in high.items()}
            self.assertEqual(classify(**d, refine=True).single, 3 - i)

    def test_planar(self):
        d = planar()
        q = classify(**d)
        for k in ("positions", "velocities"):
            d[k] = [a + [0] for a in d[k]]
        self.assertEqual(q, classify(**d))

    def test_malformed(self):
        for bad in [float("inf"), "1/0", True, None]:
            with self.assertRaises(ValueError):
                classify(**planar(), G=bad)
        with self.assertRaises(ValueError):
            classify(**{**planar(), "velocities": [[0, 0, 0]] * 3})
        with self.assertRaises(ValueError):
            classify(**planar(), refine="False")

    def test_stream(self):
        self.assertEqual(
            [r.single for r in classify_many(example(t) for t in (0, 48, -48, 192))],
            [None, 1, 2, 3],
        )

    def test_analytic(self):
        self.assertEqual(
            classify(**boundary("0.792"), mode="analytic", refine=True).single, 3
        )

    def test_invariance(self):
        d = planar()
        f = direction_features(**d)
        p, q = propose_directions(**d)
        self.assertAlmostEqual(q.angle - p.angle, math.pi)
        for t in (p, q):
            a = {**d, "velocities": t.velocities}
            self.assertAlmostEqual(miracle1(**a), miracle1(**d))
            self.assertAlmostEqual(direction_features(**a)["ratio"], f["ratio"])
            self.assertAlmostEqual(direction_features(**a)["score"], p.score)
        other = {**d, "velocities": [[a + 7, b - 3] for a, b in d["velocities"]]}
        self.assertAlmostEqual(propose_directions(**other)[0].angle, p.angle)

    def test_max(self):
        d = planar()
        p = propose_directions(**d)[0]
        for k in range(60):
            s, c = math.sin(k * 0.1), math.cos(k * 0.1)
            other = {
                **d,
                "velocities": [
                    [x * c - y * s, x * s + y * c] for x, y in d["velocities"]
                ],
            }
            self.assertLessEqual(direction_features(**other)["score"], p.score + 1e-13)

    def test_rescale(self):
        d = planar()
        for p in propose_directions(**d, grid=128, target_zero=True):
            f = direction_features(**{**d, "velocities": p.velocities})
            self.assertAlmostEqual(f["ratio"], zero_ratio(d["masses"]))
            k = (p.angle * 1024 / (2 * math.pi) - 3.5) / 8
            self.assertAlmostEqual(k, round(k))

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            propose_directions(**example(48))
        with self.assertRaises(ValueError):
            propose_directions(**{**planar(), "velocities": [[0, 0]] * 3})
        with self.assertRaises(ValueError):
            zero_ratio([1, 2, -1])
        with self.assertRaises(ValueError):
            propose_directions(**{**planar(), "positions": [[1, 1]] * 3})

    def test_jsonl(self):
        data = "\n".join(map(json.dumps, [example(48), example(-48)]))
        z = subprocess.run(
            [sys.executable, "-m", "threebody", "--jsonl", "-"],
            input=data,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(
            [json.loads(line)["single"] for line in z.stdout.splitlines()], [1, 2]
        )

    def test_cli_error(self):
        z = subprocess.run(
            [sys.executable, "-m", "threebody", "--jsonl", "-"],
            input="{}\n",
            text=True,
            capture_output=True,
        )
        self.assertEqual(z.returncode, 2)
        self.assertIn("Line 1", z.stderr)
