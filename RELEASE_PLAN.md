# `threebody` Release & Formula-Only Improvement Plan

This document defines the release cadence, anti-bloat principles, and quantitative release gates for the `threebody` PyPI package.

## 1. Release Cadence (PyPI-Friendly)

Offline discovery experiments run independently from public package releases:

- **Offline discovery loop (continuous)**: GBDT feature ranking $\to$ symbolic regression (SR) $\to$ LLM exact-tie symmetry derivation $\to$ paired numerical integrations $\to$ interval arithmetic / Lean 4 verification. All exploratory runs stay on local/research branches.
- **Patch releases (`0.1.x`)**: At most **once every 2–4 weeks**, cut only when accumulated formula improvements cross the release threshold below (or for verified bugfixes).
- **Minor releases (`0.x.0`)**: Every **1–3 months**, cut for a new capability family (e.g., 3D branch selection & two-epoch reconstruction APIs, or a new family of unequal-mass / 3D analytical invariants).
- **No CI spam on PyPI**: Wheel/sdist builds and installation checks are verified locally and in GitHub Actions; TestPyPI is used if staging is ever needed.

## 2. Pure-Formula & Anti-Bloat Principles

1. **Formula-only runtime, zero dependencies**:
   - `threebody` remains pure Python standard library (`Python 3.10+`).
   - No trained ML weights, no black-box classifiers, and no large lookup tables in the distributed package. GBDT and simulations are strictly offline discovery tools; only compact, closed-form algebraic/symbolic formulas (verified via exact rationals, interval arithmetic, or Lean 4) enter `src/threebody/`.
2. **Mandatory Subsumption Pruning**:
   - Whenever a newly discovered closed-form criterion strictly subsumes an older narrow heuristic or local certified neighborhood (`data/*.json`), the superseded rule is deleted so the codebase stays lean as coverage grows.
3. **Hard Complexity & Footprint Budgets**:
   - Wheel size budget: **$\le 200\text{ KB}$** (`benchmarks/` and `RELEASE_PLAN.md` are excluded from PyPI distributions).
   - Runtime budget: `classify(..., refine=False)` median latency stays sub-millisecond; `refine=True` P95 latency must not regress beyond `1.05x` of the previous release baseline.

## 3. Quantitative Release Gates (`benchmarks/evaluate.py`)

All candidate releases are evaluated against the frozen multi-regime benchmark (`benchmarks/frozen_v1.json.gz`, 6 physical regimes) and the recorded baseline (`benchmarks/baseline.json`). A PyPI release requires **all four gates** to pass:

1. **Safety (Zero False Positives)**:
   - `classify()` must have **0 contradictions** against high-precision `DOP853` ground-truth trajectories across all regimes (never predicting `HYPERBOLIC_ESCAPE` on a bounded orbit or with the wrong escapee; never predicting `BOUNDED` on an escaping orbit).
   - Every new `classify()` rule must be backed by exact rational / interval bounds or a machine-checked Lean 4 proof in `proofs/`.
2. **Monotonic Non-Regression & Release-Worthy Gain**:
   - **Per-regime non-regression**: Coverage (non-`UNKNOWN` rate) in *every* individual physical regime must be $\ge$ the previous baseline.
   - **Release threshold** (at least one must hold to justify a new PyPI version):
     - Overall `classify(..., refine=True)` decided coverage increases by **$\ge +2.0\%$ absolute** (or `UNKNOWN` residual drops by **$\ge 15\%$ relative**); or
     - Direction/branch error rate drops by **$\ge 15\%$ relative**; or
     - Package rule/data footprint shrinks by **$\ge 20\%$** via subsumption pruning with non-decreasing coverage.
3. **100% Physical Invariance**:
   - Body relabeling (`24/24` on `example(0, 48, -48, 192)` plus benchmark permutations), exact rigid rotations, center-of-mass / Galilean boosts, and dimensionless scaling must all be **100% invariant**.
4. **Efficiency & CI Matrix**:
   - Within wheel-size and latency budgets, and 5/5 green on GitHub Actions (`Python 3.10, 3.11, 3.12, 3.13, 3.14`).

## 4. Near-Term Roadmap

- **`v0.1.2` (Patch — Frozen Benchmark + First `UNKNOWN` Residual Loop)**:
  - Establish `benchmarks/frozen_v1.json.gz`, `benchmarks/evaluate.py`, and `benchmarks/baseline.json` for `v0.1.1`.
  - Run a targeted discovery loop on the `UNKNOWN` residual pool of `classify(..., refine=True)` to derive tighter closed-form escape/non-return inequalities (verified by exact rationals/Lean 4) and pass the release gate.
- **`v0.2.0` (Minor — Paper 3D Closed-Form Modules)**:
  - Ship zero-dependency pure-formula APIs for the 3D signed-area determinant $D$, unlabeled two-cohort branch posterior recovery, and microsecond two-epoch 3D state reconstruction with noise confidence $\kappa$.
- **`v0.3.0` (Minor — Unequal-Mass & 3D Direction Proposals + Pruning)**:
  - Extend the exact-tie paired-simulation loop to unequal-mass hierarchical systems and 3D velocity-sphere direction proposals, while pruning superseded local rules in `data/`.
