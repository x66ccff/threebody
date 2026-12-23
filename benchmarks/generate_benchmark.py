"""Generate the frozen multi-regime benchmark dataset (benchmarks/frozen_v1.json.gz).

Offline script (uses numpy/scipy for high-precision DOP853 ground truth).
The resulting dataset is evaluated with pure Python stdlib in evaluate.py.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

SEED = 20261223
OUT_PATH = Path(__file__).parent / "frozen_v1.json.gz"


def _round_list(arr, ndigits=6):
    return [[round(float(x), ndigits) for x in row] for row in arr]


def _center_of_mass_frame(m, q, v):
    m = np.asarray(m, dtype=float)
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    M = m.sum()
    q = q - (m[:, None] * q).sum(axis=0) / M
    v = v - (m[:, None] * v).sum(axis=0) / M
    return m, q, v


def _accel(m, q):
    a = np.zeros_like(q)
    for i in range(3):
        for j in range(i + 1, 3):
            diff = q[j] - q[i]
            r2 = float(np.dot(diff, diff))
            inv_r3 = 1.0 / (r2 * math.sqrt(r2))
            a[i] += m[j] * inv_r3 * diff
            a[j] -= m[i] * inv_r3 * diff
    return a


def _energy(m, q, v):
    ke = 0.5 * sum(m[i] * float(np.dot(v[i], v[i])) for i in range(3))
    pe = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            r = math.sqrt(float(np.dot(q[j] - q[i], q[j] - q[i])))
            pe -= m[i] * m[j] / r
    return ke + pe


def _min_dist(q):
    return min(
        math.sqrt(float(np.dot(q[j] - q[i], q[j] - q[i])))
        for i in range(3)
        for j in range(i + 1, 3)
    )


def _check_asymptotic_escape(m, q, v):
    """Detect clean hyperbolic escape of body k (1-based) at final time."""
    M = float(m.sum())
    best = None
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        mij = m[i] + m[j]
        q_cm = (m[i] * q[i] + m[j] * q[j]) / mij
        v_cm = (m[i] * v[i] + m[j] * v[j]) / mij
        y = q[k] - q_cm
        w = v[k] - v_cm
        r_bin = math.sqrt(float(np.dot(q[i] - q[j], q[i] - q[j])))
        R = math.sqrt(float(np.dot(y, y)))
        yw = float(np.dot(y, w))
        V2 = float(np.dot(w, w))
        # Outer body well separated, moving outward, positive 2-body outer energy
        if R > max(12.0 * r_bin, 25.0) and yw > 0.0 and (0.5 * V2 - M / R) > 1e-4:
            # Check inner binary is bound (negative relative energy)
            v_rel2 = float(np.dot(v[i] - v[j], v[i] - v[j]))
            e_in = 0.5 * v_rel2 - mij / r_bin
            if e_in < -1e-4:
                best = ("HYPERBOLIC_ESCAPE", k + 1)
                break
            else:
                best = ("EXPLOSION", None)
    return best


def simulate_truth(masses, positions, velocities, t_max=150.0):
    m = np.asarray(masses, dtype=float)
    q0 = np.asarray(positions, dtype=float)
    v0 = np.asarray(velocities, dtype=float)
    dim = q0.shape[1]
    e0 = _energy(m, q0, v0)

    def rhs(_t, state):
        q = state[: 3 * dim].reshape(3, dim)
        v = state[3 * dim :].reshape(3, dim)
        a = _accel(m, q)
        return np.concatenate([v.ravel(), a.ravel()])

    def ev_close(_t, state):
        q = state[: 3 * dim].reshape(3, dim)
        return _min_dist(q) - 5e-4

    ev_close.terminal = True
    ev_close.direction = -1

    def ev_far(_t, state):
        q = state[: 3 * dim].reshape(3, dim)
        max_r = max(
            math.sqrt(float(np.dot(q[j] - q[i], q[j] - q[i])))
            for i in range(3)
            for j in range(i + 1, 3)
        )
        return 45.0 - max_r

    ev_far.terminal = True
    ev_far.direction = -1

    y0 = np.concatenate([q0.ravel(), v0.ravel()])
    sol = solve_ivp(
        rhs,
        (0.0, t_max),
        y0,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
        events=[ev_close, ev_far],
        max_step=2.0,
    )
    qf = sol.y[: 3 * dim, -1].reshape(3, dim)
    vf = sol.y[3 * dim :, -1].reshape(3, dim)
    ef = _energy(m, qf, vf)
    dE = abs(ef - e0) / max(1.0, abs(e0))

    if len(sol.t_events[0]) > 0:
        return {"truth": "CLOSE_ENCOUNTER", "single": None, "t_end": round(float(sol.t[-1]), 3), "dE": dE}
    esc = _check_asymptotic_escape(m, qf, vf)
    if esc is not None:
        return {"truth": esc[0], "single": esc[1], "t_end": round(float(sol.t[-1]), 3), "dE": dE}
    if dE > 1e-4:
        return {"truth": "UNRELIABLE", "single": None, "t_end": round(float(sol.t[-1]), 3), "dE": dE}
    return {"truth": "BOUNDED_FINITE_T", "single": None, "t_end": round(float(sol.t[-1]), 3), "dE": dE}


def _unit_vec(rng, dim):
    x = rng.normal(size=dim)
    n = float(np.linalg.norm(x))
    return x / (n if n > 1e-12 else 1.0)


def _sample_hierarchical(rng, mode):
    """Sample inner binary + outer body in 3D."""
    m1 = float(rng.uniform(0.6, 2.0))
    m2 = float(rng.uniform(0.6, 2.0))
    if mode == "light_third_body":
        m3 = float(10 ** rng.uniform(-3.0, -1.0))
    else:
        m3 = float(rng.uniform(0.4, 2.0))
    m = np.array([m1, m2, m3])
    M = float(m.sum())
    m12 = m1 + m2

    # Inner binary separation a_in in [0.8, 2.2]
    a_in = float(rng.uniform(0.8, 2.2))
    e_in = float(rng.uniform(0.0, 0.55))
    r_in = a_in * (1.0 - e_in)
    v_in_mag = math.sqrt(m12 * (1.0 + e_in) / r_in)

    u1 = _unit_vec(rng, 3)
    tmp = _unit_vec(rng, 3)
    u2 = tmp - np.dot(tmp, u1) * u1
    u2 /= np.linalg.norm(u2)

    q1 = -(m2 / m12) * r_in * u1
    q2 = (m1 / m12) * r_in * u1
    v1 = -(m2 / m12) * v_in_mag * u2
    v2 = (m1 / m12) * v_in_mag * u2

    # Outer body
    if mode == "hierarchical_escape":
        R = float(rng.uniform(4.5, 16.0))
        v_esc = math.sqrt(2.0 * M / R)
        speed = v_esc * float(rng.uniform(0.95, 1.85))
        dir_r = _unit_vec(rng, 3)
        t_tmp = _unit_vec(rng, 3)
        dir_t = t_tmp - np.dot(t_tmp, dir_r) * dir_r
        dir_t /= np.linalg.norm(dir_t)
        # Mix radial outward, tangential, and slightly inward angles
        cos_th = float(rng.uniform(-0.15, 1.0))
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        v3 = speed * (cos_th * dir_r + sin_th * dir_t)
        q3 = R * dir_r
    elif mode == "hierarchical_bounded":
        R = float(rng.uniform(6.0, 18.0))
        v_circ = math.sqrt(M / R)
        speed = v_circ * float(rng.uniform(0.75, 1.15))
        dir_r = _unit_vec(rng, 3)
        t_tmp = _unit_vec(rng, 3)
        dir_t = t_tmp - np.dot(t_tmp, dir_r) * dir_r
        dir_t /= np.linalg.norm(dir_t)
        cos_th = float(rng.uniform(-0.2, 0.2))
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        v3 = speed * (cos_th * dir_r + sin_th * dir_t)
        q3 = R * dir_r
    elif mode == "light_third_body":
        R = float(rng.uniform(4.0, 14.0))
        v_esc = math.sqrt(2.0 * M / R)
        speed = v_esc * float(rng.uniform(0.7, 1.6))
        dir_r = _unit_vec(rng, 3)
        t_tmp = _unit_vec(rng, 3)
        dir_t = t_tmp - np.dot(t_tmp, dir_r) * dir_r
        dir_t /= np.linalg.norm(dir_t)
        cos_th = float(rng.uniform(-0.2, 1.0))
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        v3 = speed * (cos_th * dir_r + sin_th * dir_t)
        q3 = R * dir_r
    elif mode == "flyby_scattering":
        R = float(rng.uniform(7.0, 16.0))
        v_esc = math.sqrt(2.0 * M / R)
        speed = v_esc * float(rng.uniform(1.05, 2.2))
        dir_r = _unit_vec(rng, 3)
        t_tmp = _unit_vec(rng, 3)
        dir_t = t_tmp - np.dot(t_tmp, dir_r) * dir_r
        dir_t /= np.linalg.norm(dir_t)
        # Incoming flyby with impact parameter
        cos_th = float(rng.uniform(-0.92, -0.35))
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        v3 = speed * (cos_th * dir_r + sin_th * dir_t)
        q3 = R * dir_r
    else:
        raise ValueError(mode)

    m, q, v = _center_of_mass_frame(m, np.vstack([q1, q2, q3]), np.vstack([v1, v2, v3]))
    return [round(float(x), 6) for x in m], _round_list(q), _round_list(v)


def _sample_near_threshold(rng, idx):
    """Parameter sweep right around the algebraic radial & tangential escape thresholds."""
    # Vary outer distance R in [5, 14], speed ratio in [0.92, 1.35], angle in [0, 75 deg]
    m1 = float(rng.choice([1.0, 1.0, 1.5, 2.0]))
    m2 = float(rng.choice([1.0, 1.0, 0.8, 1.5]))
    m3 = float(rng.choice([1.0, 0.5, 0.2, 1.5]))
    m = np.array([m1, m2, m3])
    M = float(m.sum())
    m12 = m1 + m2
    d = float(rng.uniform(1.5, 2.5))
    R = float(rng.uniform(5.5, 14.0))
    v_in = math.sqrt(m12 / d) * float(rng.uniform(0.7, 1.0))
    q1 = np.array([0.0, -(m2 / m12) * d])
    q2 = np.array([0.0, (m1 / m12) * d])
    v1 = np.array([-(m2 / m12) * v_in, 0.0])
    v2 = np.array([(m1 / m12) * v_in, 0.0])

    v_esc = math.sqrt(2.0 * M / R)
    # Concentrate right around the escape boundary
    speed = v_esc * float(rng.uniform(0.95, 1.32))
    theta = float(rng.uniform(0.0, math.radians(75.0)))
    q3 = np.array([R, 0.0])
    v3 = np.array([speed * math.cos(theta), speed * math.sin(theta)])
    m, q, v = _center_of_mass_frame(m, np.vstack([q1, q2, q3]), np.vstack([v1, v2, v3]))
    return [round(float(x), 6) for x in m], _round_list(q), _round_list(v)


def _sample_democratic_3d(rng):
    m = rng.uniform(0.5, 2.0, size=3)
    while True:
        q = rng.uniform(-3.0, 3.0, size=(3, 3))
        if _min_dist(q) > 1.2:
            break
    v = rng.normal(scale=0.65, size=(3, 3))
    m, q, v = _center_of_mass_frame(m, q, v)
    return [round(float(x), 6) for x in m], _round_list(q), _round_list(v)


def main():
    rng = np.random.default_rng(SEED)
    regimes = [
        ("hierarchical_escape", 50),
        ("hierarchical_bounded", 50),
        ("near_threshold_radial", 50),
        ("light_third_body", 50),
        ("flyby_scattering", 50),
        ("democratic_3d", 50),
    ]
    cases = []
    cid = 0
    for regime, target_n in regimes:
        count = 0
        attempts = 0
        while count < target_n and attempts < target_n * 5:
            attempts += 1
            if regime == "near_threshold_radial":
                m, q, v = _sample_near_threshold(rng, count)
            elif regime == "democratic_3d":
                m, q, v = _sample_democratic_3d(rng)
            else:
                m, q, v = _sample_hierarchical(rng, regime)
            sim = simulate_truth(m, q, v, t_max=150.0)
            if sim["truth"] == "UNRELIABLE":
                continue
            cases.append(
                {
                    "id": cid,
                    "regime": regime,
                    "masses": m,
                    "positions": q,
                    "velocities": v,
                    "truth": sim["truth"],
                    "single": sim["single"],
                    "t_end": sim["t_end"],
                }
            )
            cid += 1
            count += 1
        print(f"{regime:24s}: {count} cases (attempts={attempts})")

    payload = {
        "schema": "threebody-benchmark-v1",
        "seed": SEED,
        "t_max": 150.0,
        "count": len(cases),
        "cases": cases,
    }
    with gzip.open(OUT_PATH, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(cases)} cases)")


if __name__ == "__main__":
    main()
