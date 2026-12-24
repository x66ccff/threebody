"""Frozen 3D spatial reconstruction & unpaired cohort benchmark (pure stdlib).

Evaluates three pure-formula 3D capabilities on deterministic Newtonian triples:
  1. Single-epoch signed_area_determinant D (isotropic branch selection).
  2. Two-epoch reconstruct_two_epoch + reconstruct_3d_state (branch recovery,
     invariant reconstruction error, and per-case latency).
  3. Unpaired two-cohort fit_unpaired_branch_model (anisotropic prior reversal).
"""

from __future__ import annotations

import math
import random
import statistics
import time

from threebody import (
    fit_unpaired_branch_model,
    reconstruct_3d_state,
    reconstruct_two_epoch,
    scalar_invariants,
    spatial_branches,
)


def _rk4_newton(masses, q, v, dt, steps=40, G=1.0):
    def acc(pos):
        a = [[0.0, 0.0, 0.0] for _ in range(3)]
        for i in range(3):
            for j in range(i + 1, 3):
                dx = pos[j][0] - pos[i][0]
                dy = pos[j][1] - pos[i][1]
                dz = pos[j][2] - pos[i][2]
                r2 = dx * dx + dy * dy + dz * dz
                inv = G / (r2 * math.sqrt(r2))
                for k, d in enumerate((dx, dy, dz)):
                    a[i][k] += masses[j] * inv * d
                    a[j][k] -= masses[i] * inv * d
        return a

    h = dt / steps
    q = [list(row) for row in q]
    v = [list(row) for row in v]
    for _ in range(steps):
        a1 = acc(q)
        q2 = [[q[i][d] + 0.5 * h * v[i][d] for d in range(3)] for i in range(3)]
        v2 = [[v[i][d] + 0.5 * h * a1[i][d] for d in range(3)] for i in range(3)]
        a2 = acc(q2)
        q3 = [[q[i][d] + 0.5 * h * v2[i][d] for d in range(3)] for i in range(3)]
        v3 = [[v[i][d] + 0.5 * h * a2[i][d] for d in range(3)] for i in range(3)]
        a3 = acc(q3)
        q4 = [[q[i][d] + h * v3[i][d] for d in range(3)] for i in range(3)]
        v4 = [[v[i][d] + h * a3[i][d] for d in range(3)] for i in range(3)]
        a4 = acc(q4)
        for i in range(3):
            for d in range(3):
                q[i][d] += (h / 6.0) * (v[i][d] + 2 * v2[i][d] + 2 * v3[i][d] + v4[i][d])
                v[i][d] += (h / 6.0) * (a1[i][d] + 2 * a2[i][d] + 2 * a3[i][d] + a4[i][d])
    return q, v


def main():
    rng = random.Random(20261224)
    n_cases = 100
    dt = 0.025

    single_ok = 0
    two_epoch_ok = 0
    max_inv_err = 0.0
    latencies_us = []

    for _ in range(n_cases):
        masses = [rng.uniform(0.5, 2.0) for _ in range(3)]
        # Well-separated non-collinear 3D triangle
        while True:
            q0 = [[rng.uniform(-2.0, 2.0) for _ in range(3)] for _ in range(3)]
            d2s = [
                sum((q0[i][k] - q0[j][k]) ** 2 for k in range(3))
                for i in range(3)
                for j in range(i + 1, 3)
            ]
            x = [q0[0][k] - q0[1][k] for k in range(3)]
            y = [q0[2][k] - q0[1][k] for k in range(3)]
            area2 = sum(x[k] * x[k] for k in range(3)) * sum(y[k] * y[k] for k in range(3)) - (
                sum(x[k] * y[k] for k in range(3)) ** 2
            )
            if min(d2s) > 0.6 and area2 > 0.25:
                break
        v0 = [[rng.gauss(0.0, 0.8) for _ in range(3)] for _ in range(3)]
        q1, v1 = _rk4_newton(masses, q0, v0, dt, steps=40)

        ep0 = scalar_invariants(q0, v0)
        ep1 = scalar_invariants(q1, v1)
        br1 = spatial_branches(ep1["E"], ep1["R"], ep1["V"])
        true_branch = 1 if abs(ep1["h"] - br1.h_plus) < abs(ep1["h"] - br1.h_minus) else -1
        if br1.preferred == true_branch:
            single_ok += 1

        t0 = time.perf_counter()
        rec = reconstruct_two_epoch(masses, ep0, ep1)
        st = reconstruct_3d_state(masses, ep1["E"], ep1["R"], ep1["V"], h=rec.h)
        latencies_us.append((time.perf_counter() - t0) * 1e6)

        if rec.branch == true_branch:
            two_epoch_ok += 1
        inv_rec = scalar_invariants(st["positions"], st["velocities"])
        err = max(
            max(abs(a - b) for a, b in zip(ep1[k], inv_rec[k])) for k in ("E", "R", "V")
        )
        max_inv_err = max(max_inv_err, err)

    # Anisotropic unpaired two-cohort test (true prior reverses isotropic D)
    radial = []
    transverse = []
    for _ in range(250):
        # Nominal isotropic odds favor +1 (0.62 vs 0.38), true distribution favors -1 (0.80)
        tm = rng.uniform(-1.5, -0.5)
        tp = rng.uniform(0.5, 1.5)
        fm, fp = (tm, tm * tm), (tp, tp * tp)
        radial.append((0.38, 0.62, fm, fp))
        transverse.append(fm if rng.random() < 0.80 else fp)

    model = fit_unpaired_branch_model(radial, transverse, ridge=1e-3)
    qm, qp = model.predict_proba(0.38, 0.62, (-1.0, 1.0), (1.0, 1.0))

    print(f"3D Spatial Benchmark ({n_cases} isotropic Newtonian triples, dt={dt}):")
    print(f"  single-epoch D accuracy:       {single_ok}/{n_cases} ({100.0 * single_ok / n_cases:.1f}%)")
    print(f"  two-epoch branch accuracy:     {two_epoch_ok}/{n_cases} ({100.0 * two_epoch_ok / n_cases:.1f}%)")
    print(f"  3D reconstruction max inv err: {max_inv_err:.2e}")
    print(f"  median two-epoch+3D latency:   {statistics.median(latencies_us):.1f} us")
    print(f"  unpaired cohort prior reversal: q_-={qm:.3f}, q_+={qp:.3f} (grad_norm={model.grad_norm:.2e})")

    assert two_epoch_ok == n_cases, f"Expected 100% two-epoch accuracy, got {two_epoch_ok}/{n_cases}"
    assert max_inv_err < 1e-8, f"Reconstruction invariant error too large: {max_inv_err}"
    assert qm > 0.72, f"Unpaired cohort model failed prior reversal: q_-={qm}"
    print("SPATIAL BENCHMARK: PASSED")


if __name__ == "__main__":
    main()
