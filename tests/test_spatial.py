import math
import unittest
from fractions import Fraction as F

from threebody import (
    SpatialBranches,
    TwoEpochResult,
    UnpairedBranchModel,
    classify,
    fit_unpaired_branch_model,
    propose_directions,
    propose_directions_3d,
    reconstruct_3d_state,
    reconstruct_two_epoch,
    scalar_features,
    scalar_invariants,
    signed_area_determinant,
    spatial_branches,
)


def _rk4_newton(masses, q, v, dt, steps=40, G=1.0):
    """Reference 3D Newtonian integrator (pure stdlib) for testing."""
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
    q = [list(map(float, row)) for row in q]
    v = [list(map(float, row)) for row in v]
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


class TestSpatial(unittest.TestCase):
    def test_paper_worked_example(self):
        # Perpendicular unit edges (x, y) with rows (E, R, V) = (1,2,5), (1,0,4), (2,2,5)
        E = (1, 1, 2)
        R = (2, 0, 2)
        V = (5, 4, 5)
        D = signed_area_determinant(E, R, V)
        self.assertEqual(D, 8)
        self.assertIsInstance(D, int)

        br = spatial_branches(E, R, V)
        self.assertIsInstance(br, SpatialBranches)
        self.assertAlmostEqual(br.t_minus, 0.0, places=11)
        self.assertAlmostEqual(br.t_plus, 1.0, places=11)
        self.assertAlmostEqual(br.p_plus, 4.0 / 7.0, places=11)
        self.assertAlmostEqual(br.p_minus, 3.0 / 7.0, places=11)
        self.assertEqual(br.preferred, 1)

    def test_exact_fraction_determinant(self):
        D = signed_area_determinant((F(1, 2), F(3, 2), F(2)), (F(1), F(0), F(1)), (F(5), F(4), F(5)))
        self.assertIsInstance(D, F)

    def test_rotation_invariance_and_endpoint_containment(self):
        q = [[1.2, -0.4, 0.3], [-0.5, 0.8, -0.2], [0.1, -1.1, 0.9]]
        v = [[0.3, 0.9, -0.6], [-0.7, 0.2, 0.4], [0.4, -0.5, 0.8]]
        inv = scalar_invariants(q, v)
        br = spatial_branches(inv["E"], inv["R"], inv["V"])
        # Realized 3D state must lie on one of the two rank-3 endpoints h_- or h_+
        self.assertLess(min(abs(inv["h"] - br.h_minus), abs(inv["h"] - br.h_plus)), 1e-10)

        # Rigid 3D rotation around z-axis by angle theta preserves E, R, V, h, D
        th = 0.73
        c, s = math.cos(th), math.sin(th)
        rot = lambda row: [c * row[0] - s * row[1], s * row[0] + c * row[1], row[2]]
        inv_r = scalar_invariants([rot(p) for p in q], [rot(u) for u in v])
        for key in ("E", "R", "V"):
            for a, b in zip(inv[key], inv_r[key]):
                self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(inv["h"], inv_r["h"], places=12)
        self.assertAlmostEqual(inv["D"], inv_r["D"], places=12)

    def test_two_epoch_reconstruction_both_branches(self):
        masses = [1.3, 0.9, 1.1]
        q0 = [[1.4, -0.2, 0.1], [-0.6, 0.7, -0.3], [0.2, -1.2, 0.8]]
        # Two distinct 3D velocities testing both h_minus and h_plus realizations
        cases = [
            [[0.4, 0.8, -0.5], [-0.6, 0.1, 0.3], [0.2, -0.9, 0.6]],
            [[-0.3, -0.7, 0.6], [0.5, -0.2, -0.4], [-0.2, 0.9, -0.5]],
        ]
        dt_true = 0.04
        for v0 in cases:
            q1, v1 = _rk4_newton(masses, q0, v0, dt_true, steps=80)
            ep0 = scalar_invariants(q0, v0)
            ep1 = scalar_invariants(q1, v1)
            br1 = spatial_branches(ep1["E"], ep1["R"], ep1["V"])
            true_branch = 1 if abs(ep1["h"] - br1.h_plus) < abs(ep1["h"] - br1.h_minus) else -1

            rec = reconstruct_two_epoch(masses, ep0, ep1)
            self.assertIsInstance(rec, TwoEpochResult)
            self.assertEqual(rec.branch, true_branch)
            self.assertAlmostEqual(rec.h, ep1["h"], places=10)
            self.assertAlmostEqual(rec.dt, dt_true, delta=2e-3)
            self.assertGreater(rec.d_proj, 1e-4)

    def test_unpaired_branch_model_prior_reversal(self):
        # Isotropic nominal odds favor t_plus (0.65 vs 0.35), while the true
        # anisotropic population strongly favors negative spin t_minus = -1.0 (85%).
        radial = []
        transverse = []
        for idx in range(200):
            tm = -1.0 - 0.1 * ((idx % 5) - 2)
            tp = 1.0 + 0.1 * ((idx % 5) - 2)
            fm = (tm, tm * tm)
            fp = (tp, tp * tp)
            radial.append((0.35, 0.65, fm, fp))
            # Independent unlabeled transverse cohort drawn 85% from minus, 15% from plus
            transverse.append(fm if (idx % 20) < 17 else fp)

        model = fit_unpaired_branch_model(radial, transverse, ridge=1e-3)
        self.assertIsInstance(model, UnpairedBranchModel)
        self.assertLess(model.grad_norm, 1e-8)
        qm, qp = model.predict_proba(0.35, 0.65, (-1.0, 1.0), (1.0, 1.0))
        # Must reverse the nominal 0.65 preference for plus and match ~0.85 for minus
        self.assertGreater(qm, 0.80)
        self.assertLess(qp, 0.20)
        self.assertAlmostEqual(qm + qp, 1.0, places=12)

    def test_propose_directions_3d_optimality_and_planar_match(self):
        # 1. Exact agreement with planar propose_directions on 2D states
        st2 = dict(
            masses=[1, 2, 3],
            positions=[[1, 0], [0, 1], [-1, -1]],
            velocities=[[0, 1], [1, 0], [0, -1]],
        )
        p2 = propose_directions(**st2)
        p3 = propose_directions_3d(**st2)
        self.assertAlmostEqual(p2[0].score, p3[0].score, places=12)

        # 2. Full 3D triple: score matches scalar_features, preserves K/|U|,
        #    and is invariant under rigid 3D rotation
        masses = [1.2, 0.8, 1.5]
        q = [[1.1, -0.3, 0.5], [-0.4, 0.9, -0.2], [0.2, -1.0, 0.7]]
        v = [[0.5, 0.7, -0.4], [-0.6, 0.2, 0.5], [0.1, -0.6, 0.3]]
        base_f = scalar_features(masses, q, v)
        d_pos, d_neg = propose_directions_3d(masses, q, v)
        f_pos = scalar_features(masses, q, d_pos.velocities)
        f_neg = scalar_features(masses, q, d_neg.velocities)
        self.assertAlmostEqual(d_pos.score, f_pos["score"], places=12)
        self.assertAlmostEqual(d_neg.score, f_neg["score"], places=12)
        self.assertAlmostEqual(f_pos["ratio"], base_f["ratio"], places=12)
        self.assertGreaterEqual(d_pos.score, base_f["score"] - 1e-12)

        # Rigid 3D rotation around x-axis preserves optimal score identically
        th = 0.91
        c, s = math.cos(th), math.sin(th)
        rx = lambda row: [row[0], c * row[1] - s * row[2], s * row[1] + c * row[2]]
        d_rot, _ = propose_directions_3d(masses, [rx(p) for p in q], [rx(u) for u in v])
        self.assertAlmostEqual(d_pos.score, d_rot.score, places=12)

    def test_reconstruct_3d_state_and_end_to_end_classify(self):
        # Escaping 3D hierarchical triple: tight inner binary (1, 2) + fast escaping body 3
        masses = [1.0, 1.2, 0.8]
        q0 = [[0.5, 0.0, 0.0], [-0.5, 0.1, 0.2], [6.0, 1.5, -1.2]]
        v0 = [[0.0, 0.55, 0.1], [0.0, -0.45, -0.08], [1.2, 0.35, -0.25]]
        q1, v1 = _rk4_newton(masses, q0, v0, 0.03, steps=60)

        ep0 = scalar_invariants(q0, v0)
        ep1 = scalar_invariants(q1, v1)
        rec = reconstruct_two_epoch(masses, ep0, ep1)
        state = reconstruct_3d_state(masses, ep1["E"], ep1["R"], ep1["V"], h=rec.h)

        # Verify scalar invariants and center-of-mass frame are reproduced to < 1e-10
        inv_rec = scalar_invariants(state["positions"], state["velocities"])
        for key in ("E", "R", "V"):
            for a, b in zip(ep1[key], inv_rec[key]):
                self.assertAlmostEqual(a, b, places=10)
        self.assertAlmostEqual(inv_rec["h"], ep1["h"], places=10)
        self.assertAlmostEqual(inv_rec["D"], ep1["D"], places=10)
        for d in range(3):
            cm_q = sum(masses[i] * state["positions"][i][d] for i in range(3))
            cm_v = sum(masses[i] * state["velocities"][i][d] for i in range(3))
            self.assertAlmostEqual(cm_q, 0.0, places=12)
            self.assertAlmostEqual(cm_v, 0.0, places=12)

        # End-to-end: certified classification from reconstructed 3D state matches true state
        true_res = classify(masses=masses, positions=q1, velocities=v1, refine=True)
        rec_res = classify(**state, refine=True)
        self.assertEqual(true_res.label, "HYPERBOLIC_ESCAPE")
        self.assertEqual(true_res.single, 3)
        self.assertEqual(rec_res.label, true_res.label)
        self.assertEqual(rec_res.single, true_res.single)


if __name__ == "__main__":
    unittest.main()
