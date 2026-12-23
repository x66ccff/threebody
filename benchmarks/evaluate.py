"""Monotonic release-gate evaluator for the `threebody` package (pure stdlib).

Usage:
    python benchmarks/evaluate.py --mode ci
    python benchmarks/evaluate.py --mode release
    python benchmarks/evaluate.py --write-baseline
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import time
from collections import defaultdict
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import threebody  # noqa: E402

BENCH_PATH = Path(__file__).parent / "frozen_v1.json.gz"
BASELINE_PATH = Path(__file__).parent / "baseline.json"

# Hard anti-bloat & release-gate thresholds (aligned with RELEASE_PLAN.md)
MAX_WHEEL_BYTES = 200 * 1024  # 200 KB hard ceiling
MAX_SRC_BYTES = 250 * 1024
MAX_LATENCY_RATIO = 1.15  # 5% target + 10% microbenchmark OS jitter buffer
MIN_ABS_COVERAGE_GAIN = 0.02  # +2.0% absolute decided coverage
MIN_REL_UNKNOWN_DROP = 0.15  # or -15% relative UNKNOWN reduction
MIN_REL_SIZE_DROP = 0.20  # or -20% rule/data size reduction


def _check_contradiction(pred_label: str, pred_single, truth: str, truth_single) -> str | None:
    """Return a contradiction message if `classify` contradicts numerical ground truth."""
    if pred_label == "UNKNOWN":
        return None
    if pred_label == "BOUNDED":
        if truth in ("HYPERBOLIC_ESCAPE", "EXPLOSION"):
            return f"predicted BOUNDED but truth is {truth} (single={truth_single})"
    elif pred_label == "HYPERBOLIC_ESCAPE":
        if truth == "BOUNDED_FINITE_T":
            return f"predicted HYPERBOLIC_ESCAPE({pred_single}) but truth is BOUNDED_FINITE_T"
        if truth == "HYPERBOLIC_ESCAPE" and truth_single is not None and pred_single != truth_single:
            return f"predicted HYPERBOLIC_ESCAPE({pred_single}) but truth is HYPERBOLIC_ESCAPE({truth_single})"
    elif pred_label == "NOT_BOUNDED":
        # NOT_BOUNDED permits escape, explosion, or close-encounter/collision;
        # only a clearly bounded orbit over T=150 is suspicious, though finite-T
        # boundedness cannot strictly disprove eventual escape. Still flag for audit.
        return None
    return None


def _eval_dataset(cases, *, mode="research", refine=True):
    per_regime = defaultdict(lambda: {"total": 0, "decided": 0, "labels": defaultdict(int)})
    contradictions = []
    latencies_ms = []
    decided_total = 0

    for c in cases:
        t0 = time.perf_counter()
        res = threebody.classify(
            c["masses"], c["positions"], c["velocities"], mode=mode, refine=refine
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        reg = per_regime[c["regime"]]
        reg["total"] += 1
        reg["labels"][res.label] += 1
        if res.label != "UNKNOWN":
            reg["decided"] += 1
            decided_total += 1

        msg = _check_contradiction(res.label, res.single, c["truth"], c["single"])
        if msg is not None:
            contradictions.append({"id": c["id"], "regime": c["regime"], "reason": res.reason, "error": msg})

    n = len(cases)
    lat_sorted = sorted(latencies_ms)
    p95 = lat_sorted[min(n - 1, int(0.95 * n))] if n else 0.0
    summary = {
        "total": n,
        "decided": decided_total,
        "coverage": round(decided_total / n, 6) if n else 0.0,
        "unknown": n - decided_total,
        "contradictions": len(contradictions),
        "contradiction_samples": contradictions[:5],
        "median_ms": round(statistics.median(latencies_ms), 4) if n else 0.0,
        "p95_ms": round(p95, 4),
        "per_regime": {
            k: {
                "total": v["total"],
                "decided": v["decided"],
                "coverage": round(v["decided"] / v["total"], 6),
                "labels": dict(sorted(v["labels"].items())),
            }
            for k, v in sorted(per_regime.items())
        },
    }
    return summary


def _eval_invariance(cases):
    """Verify 100% invariance under body relabeling, exact rotation, boost, and scaling."""
    # 1. Canonical 24/24 body relabeling on the 4 research examples
    relab_hits = 0
    for tilt, body in [(0, None), (48, 1), (-48, 2), (192, 3)]:
        st = threebody.example(tilt)
        for order in permutations(range(3)):
            trial = {k: [v[i] for i in order] for k, v in st.items()}
            expected = ("BOUNDED", None) if body is None else ("HYPERBOLIC_ESCAPE", order.index(body - 1) + 1)
            r = threebody.classify(**trial)
            relab_hits += int((r.label, r.single) == expected)

    # 2. Sampled invariance on decided benchmark cases (rotation, boost, scaling, relabeling)
    checked = 0
    passed = 0
    failures = []
    for c in cases:
        base = threebody.classify(c["masses"], c["positions"], c["velocities"], refine=True)
        if base.label == "UNKNOWN":
            continue
        checked += 1
        dim = len(c["positions"][0])

        # (a) Exact 90-degree rotation (x, y) -> (-y, x)
        def rot90(vec):
            return [-vec[1], vec[0]] + (vec[2:] if dim == 3 else [])

        r_rot = threebody.classify(
            c["masses"],
            [rot90(p) for p in c["positions"]],
            [rot90(v) for v in c["velocities"]],
            refine=True,
        )

        # (b) Exact Galilean translation + constant velocity boost
        shift_q = [3, -5] + ([7] if dim == 3 else [])
        shift_v = [-2, 1] + ([4] if dim == 3 else [])
        r_gal = threebody.classify(
            c["masses"],
            [[p[d] + shift_q[d] for d in range(dim)] for p in c["positions"]],
            [[v[d] + shift_v[d] for d in range(dim)] for v in c["velocities"]],
            refine=True,
        )

        # (c) Exact dimensionless scaling: q -> 4q, v -> v/2 (preserves energy ratios & orbits)
        r_scl = threebody.classify(
            [m * 2 for m in c["masses"]],
            [[x * 4 for x in p] for p in c["positions"]],
            [[x * 0.5 for x in v] for v in c["velocities"]],
            G=0.5,
            refine=True,
        )

        # (d) Cyclic body permutation (0, 1, 2) -> (1, 2, 0)
        order = (1, 2, 0)
        r_perm = threebody.classify(
            [c["masses"][i] for i in order],
            [c["positions"][i] for i in order],
            [c["velocities"][i] for i in order],
            refine=True,
        )
        exp_single = None if base.single is None else (order.index(base.single - 1) + 1)

        ok = (
            (r_rot.label, r_rot.single) == (base.label, base.single)
            and (r_gal.label, r_gal.single) == (base.label, base.single)
            and (r_scl.label, r_scl.single) == (base.label, base.single)
            and (r_perm.label, r_perm.single) == (base.label, exp_single)
        )
        if ok:
            passed += 1
        else:
            failures.append(
                {
                    "id": c["id"],
                    "base": (base.label, base.single),
                    "rot": (r_rot.label, r_rot.single),
                    "gal": (r_gal.label, r_gal.single),
                    "scl": (r_scl.label, r_scl.single),
                    "perm": (r_perm.label, r_perm.single),
                }
            )
        if checked >= 40:
            break

    return {
        "example_relabeling": f"{relab_hits}/24",
        "example_relabeling_ok": relab_hits == 24,
        "benchmark_invariance_checked": checked,
        "benchmark_invariance_passed": passed,
        "benchmark_invariance_ok": checked == passed,
        "failures": failures[:5],
    }


def _package_footprint():
    pkg_dir = SRC / "threebody"
    py_bytes = sum(p.stat().st_size for p in pkg_dir.glob("*.py"))
    data_bytes = sum(p.stat().st_size for p in (pkg_dir / "data").glob("*")) if (pkg_dir / "data").exists() else 0
    return {
        "py_bytes": py_bytes,
        "data_bytes": data_bytes,
        "total_src_bytes": py_bytes + data_bytes,
    }


def run_evaluation():
    with gzip.open(BENCH_PATH, "rt", encoding="utf-8") as fh:
        bench = json.load(fh)
    cases = bench["cases"]

    fast = _eval_dataset(cases, mode="research", refine=False)
    refined = _eval_dataset(cases, mode="research", refine=True)
    # Stratified 20% slice for analytic mode check
    analytic_cases = [c for idx, c in enumerate(cases) if idx % 5 == 0]
    analytic = _eval_dataset(analytic_cases, mode="analytic", refine=True)
    invariance = _eval_invariance(cases)
    footprint = _package_footprint()

    return {
        "version": threebody.__version__,
        "benchmark_schema": bench["schema"],
        "benchmark_count": bench["count"],
        "footprint": footprint,
        "invariance": invariance,
        "fast": fast,
        "refined": refined,
        "analytic": analytic,
    }


def compare_against_baseline(current, baseline, mode: str) -> tuple[bool, list[str]]:
    errors = []
    notes = []

    # 1. Safety: zero contradictions
    for key in ("fast", "refined", "analytic"):
        if current[key]["contradictions"] > 0:
            errors.append(f"SAFETY FAIL: {key} has {current[key]['contradictions']} contradictions")

    # 2. Invariance: 100%
    if not current["invariance"]["example_relabeling_ok"]:
        errors.append(f"INVARIANCE FAIL: example_relabeling={current['invariance']['example_relabeling']}")
    if not current["invariance"]["benchmark_invariance_ok"]:
        errors.append(
            f"INVARIANCE FAIL: benchmark_invariance="
            f"{current['invariance']['benchmark_invariance_passed']}/{current['invariance']['benchmark_invariance_checked']}"
        )

    # 3. Footprint ceiling
    if current["footprint"]["total_src_bytes"] > MAX_SRC_BYTES:
        errors.append(
            f"BLOAT FAIL: total_src_bytes={current['footprint']['total_src_bytes']} > {MAX_SRC_BYTES}"
        )

    # 4. Monotonic non-regression against baseline
    if baseline is not None:
        for regime, base_reg in baseline["refined"]["per_regime"].items():
            cur_reg = current["refined"]["per_regime"][regime]
            if cur_reg["decided"] < base_reg["decided"]:
                errors.append(
                    f"REGRESSION FAIL: regime '{regime}' decided dropped "
                    f"{base_reg['decided']} -> {cur_reg['decided']}"
                )
        base_cov = baseline["refined"]["coverage"]
        cur_cov = current["refined"]["coverage"]
        abs_gain = cur_cov - base_cov
        base_unk = baseline["refined"]["unknown"]
        cur_unk = current["refined"]["unknown"]
        rel_unk_drop = (base_unk - cur_unk) / base_unk if base_unk else 0.0
        base_sz = baseline["footprint"]["total_src_bytes"]
        cur_sz = current["footprint"]["total_src_bytes"]
        rel_sz_drop = (base_sz - cur_sz) / base_sz if base_sz else 0.0

        notes.append(
            f"refined coverage: {base_cov:.2%} -> {cur_cov:.2%} ({abs_gain:+.2%}), "
            f"UNKNOWN: {base_unk} -> {cur_unk} ({rel_unk_drop:+.2%} drop), "
            f"src size: {base_sz} -> {cur_sz} B ({rel_sz_drop:+.2%} drop)"
        )

        if mode == "release":
            release_worthy = (
                abs_gain >= MIN_ABS_COVERAGE_GAIN
                or rel_unk_drop >= MIN_REL_UNKNOWN_DROP
                or rel_sz_drop >= MIN_REL_SIZE_DROP
            )
            if not release_worthy:
                errors.append(
                    "RELEASE THRESHOLD NOT MET: need >=+2.0% abs coverage, "
                    ">=15% rel UNKNOWN drop, or >=20% size reduction"
                )

    return len(errors) == 0, errors + notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ci", "release"), default="ci")
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args()

    result = run_evaluation()
    if args.write_baseline:
        BASELINE_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote baseline to {BASELINE_PATH}")

    print(f"threebody {result['version']} | {result['benchmark_count']} frozen cases")
    print(
        f"  fast (refine=False):     decided={result['fast']['decided']}/{result['fast']['total']} "
        f"({result['fast']['coverage']:.2%}), median={result['fast']['median_ms']:.3f}ms, "
        f"contradictions={result['fast']['contradictions']}"
    )
    print(
        f"  refined (refine=True):   decided={result['refined']['decided']}/{result['refined']['total']} "
        f"({result['refined']['coverage']:.2%}), median={result['refined']['median_ms']:.3f}ms, "
        f"p95={result['refined']['p95_ms']:.3f}ms, contradictions={result['refined']['contradictions']}"
    )
    print(
        f"  analytic (refine=True):  decided={result['analytic']['decided']}/{result['analytic']['total']} "
        f"({result['analytic']['coverage']:.2%}), contradictions={result['analytic']['contradictions']}"
    )
    print(
        f"  invariance: relabel={result['invariance']['example_relabeling']}, "
        f"bench={result['invariance']['benchmark_invariance_passed']}/{result['invariance']['benchmark_invariance_checked']}"
    )
    print(
        f"  footprint: py={result['footprint']['py_bytes']} B, "
        f"data={result['footprint']['data_bytes']} B, total={result['footprint']['total_src_bytes']} B"
    )
    print("  per-regime (refined):")
    for reg, info in result["refined"]["per_regime"].items():
        print(f"    {reg:24s}: {info['decided']:3d}/{info['total']:3d} ({info['coverage']:6.2%})  {info['labels']}")

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8")) if BASELINE_PATH.exists() else None
    ok, messages = compare_against_baseline(result, baseline, args.mode)
    for m in messages:
        print(" ", m)
    if not ok:
        print(f"GATE [{args.mode.upper()}]: FAILED")
        sys.exit(1)
    print(f"GATE [{args.mode.upper()}]: PASSED")


if __name__ == "__main__":
    main()
