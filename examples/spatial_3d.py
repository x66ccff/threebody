"""3D spatial branch selection, two-epoch reconstruction, and unlabeled cohort tilt."""

import math
from threebody import (
    classify,
    fit_unpaired_branch_model,
    reconstruct_3d_state,
    reconstruct_two_epoch,
    scalar_invariants,
    signed_area_determinant,
    spatial_branches,
)


def main():
    # 1. Single-epoch 3D signed-area determinant and two-branch Gram endpoints
    E, R, V = (1, 1, 2), (2, 0, 2), (5, 4, 5)
    D = signed_area_determinant(E, R, V)
    br = spatial_branches(E, R, V)
    print(f"Determinant D = {D}, branches t = ({br.t_minus:.4f}, {br.t_plus:.4f})")
    print(f"Isotropic Jacobian odds: p_- = {br.p_minus:.4f}, p_+ = {br.p_plus:.4f}")

    # 2. Two-epoch branch reconstruction from two consecutive scalar snapshots
    masses = [1.3, 0.9, 1.1]
    q0 = [[1.4, -0.2, 0.1], [-0.6, 0.7, -0.3], [0.2, -1.2, 0.8]]
    v0 = [[0.4, 0.8, -0.5], [-0.6, 0.1, 0.3], [0.2, -0.9, 0.6]]
    # Advance by dt = 0.02 using a small midpoint step
    dt = 0.02
    a0 = [[0.0, 0.0, 0.0] for _ in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            d = [q0[j][k] - q0[i][k] for k in range(3)]
            inv = 1.0 / (sum(x * x for x in d) ** 1.5)
            for k in range(3):
                a0[i][k] += masses[j] * inv * d[k]
                a0[j][k] -= masses[i] * inv * d[k]
    q1 = [[q0[i][k] + v0[i][k] * dt + 0.5 * a0[i][k] * dt * dt for k in range(3)] for i in range(3)]
    v1 = [[v0[i][k] + a0[i][k] * dt for k in range(3)] for i in range(3)]

    ep0 = scalar_invariants(q0, v0)
    ep1 = scalar_invariants(q1, v1)
    rec = reconstruct_two_epoch(masses, ep0, ep1)
    print(f"Two-epoch branch = {rec.branch:+d}, h = {rec.h:.6f} (true {ep1['h']:.6f}), dt_est = {rec.dt:.4f}")

    # Reconstruct canonical 3D center-of-mass state from (E, R, V, h) and classify it
    state = reconstruct_3d_state(masses, ep1["E"], ep1["R"], ep1["V"], h=rec.h)
    res = classify(**state, refine=True)
    print(f"Reconstructed 3D state classification: {res.label} ({res.reason})")

    # 3. Unlabeled two-cohort anisotropic branch posterior recovery
    radial = [(0.35, 0.65, (-1.0, 1.0), (1.0, 1.0)) for _ in range(40)]
    transverse = [(-1.0, 1.0) if i < 34 else (1.0, 1.0) for i in range(40)]
    model = fit_unpaired_branch_model(radial, transverse, ridge=1e-3)
    qm, qp = model.predict_proba(0.35, 0.65, (-1.0, 1.0), (1.0, 1.0))
    print(f"Unpaired cohort tilted odds: q_- = {qm:.4f}, q_+ = {qp:.4f} (grad_norm={model.grad_norm:.2e})")


if __name__ == "__main__":
    main()
