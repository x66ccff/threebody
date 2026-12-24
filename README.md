# threebody

[![PyPI version](https://img.shields.io/pypi/v/threebody?color=356AC3)](https://pypi.org/project/threebody/)
[![MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-356AC3.svg)](https://github.com/x66ccff/threebody/blob/main/LICENSE)
[![v0.2.0 body relabeling, 24/24 matches (100%)](https://img.shields.io/badge/v0.2.0%20%7C%20body%20relabeling-24%2F24%20%28100%25%29-356AC3)](#body-relabeling)

**Will three bodies stay together, or will one escape?** Give `threebody` their masses, positions and velocities. It checks what can be determined from that starting state and returns `UNKNOWN` when the available tests are inconclusive.

![Two systems start at the same positions. All three bodies stay together on the left. The red body escapes on the right.](assets/threebody.gif)

Both examples start with the same masses and positions. On the right, the red body starts at the same speed but in a direction tilted by **21.2°**. Watch it pull away as the other two orbit each other.

The labels come from the package’s research rules. The paths are separate numerical simulations, shown on a shared clock with the right view zooming out.

## Try it

Python 3.10+ · Standard library only

~~~sh
python -m pip install threebody
~~~

~~~python
from threebody import classify, example

print(classify(**example(0)).label)    # BOUNDED
print(classify(**example(192)).label)  # HYPERBOLIC_ESCAPE
~~~

## How it works

**`classify()` checks the starting conditions without simulating the orbit.** It checks energy, geometry and motion. The default research mode also checks whether the input falls in a region with a precomputed outcome.

![Three examples pass through the decision rules. A known region gives BOUNDED, the extra escape test identifies body 3, and an unresolved case returns UNKNOWN.](assets/decision-rules.gif)

In the last two examples, only the red body's starting speed changes. With `refine=True`, an extra algebraic test identifies an escape at `0.792`. At `0.7919`, the same test is inconclusive, so the solver returns `UNKNOWN`.

## Check your own initial state

~~~python
from threebody import classify

state = dict(
    masses=[1, 1, 1],
    positions=[[0, -1], [0, 1], [10, 0]],
    velocities=[["-1/2", 0], ["1/2", 0], ["0.792", 0]],
)

print(classify(**state).label)  # UNKNOWN
result = classify(**state, refine=True)
print(result.label, result.single)  # HYPERBOLIC_ESCAPE 3
print(result.reason)
~~~

Here the third mass is moving away from the other two. The fast pass leaves the case open. Refinement searches for an admissible radial barrier using polynomial and radical sign tests. Changing one digit near a threshold can change which rule applies. This is a threshold of the method, not necessarily a boundary between physical outcomes.

Pass three positive masses, three positions and three velocities in the same inertial frame. Use 2D or 3D throughout, with positive G (default 1) and consistent units. Integers, decimal strings, fraction strings, Fraction and Decimal preserve exact input values. A float denotes its binary value. Measurements with uncertainty require separate analysis.

| Result label | Interpretation |
|---|---|
| BOUNDED | The rule supports existence for all future time with all pair distances bounded above and bounded away from zero. |
| HYPERBOLIC_ESCAPE | The departing body's one-based index is in result.single. |
| NOT_BOUNDED | The stated boundedness property fails. This can include a future collision. |
| INITIAL_COLLISION | Two initial positions coincide. |
| UNKNOWN | No implemented rule settled this state. |

This definition of boundedness permits sensitivity to perturbations. It does not imply periodicity or Lyapunov stability. The program has no universal accuracy guarantee. It never assigns a stability label from a learned score.

- The default mode, **research**, includes precomputed local regions and three escape neighborhoods. Their conclusions depend on the underlying interval computations and dynamical arguments, pending independent review.
- Use **mode="analytic"** to omit those precomputed regions. This option still assumes the mathematical validity of the implemented rules.
- **refine=True** adds a slower escape test on unresolved inputs. It does not integrate a trajectory. **precision** controls square-root enclosures in bits (64–4096, default 384).
- The result includes a reason, details and optional rational distance bounds. Use result.to_dict() for JSON serialization.

## Batch use

~~~python
from threebody import classify_many, example

for result in classify_many(example(k) for k in (0, 48, -48, 192)):
    print(result.label, result.single)
~~~

The four examples are constructed research cases. Their outputs illustrate how labels work. They cannot be used to estimate population accuracy.

## Body relabeling

Renumbering the same three bodies should preserve the outcome and change the escapee's number accordingly. With the default settings since `threebody 0.1.1`, **24 of 24** orderings match the expected label and body number (up from 9 of 24 in [0.1.0](https://pypi.org/project/threebody/0.1.0/)).

Each of the four examples above has six possible orderings. A score of 100% means all 24 match. These are four physical systems, so this score measures sensitivity to numbering and cannot estimate accuracy on new orbits.

<details>
<summary>Reproduce the score</summary>

~~~python
from itertools import permutations
from threebody import classify, example

hits = 0
for tilt, body in [(0, None), (48, 1), (-48, 2), (192, 3)]:
    state = example(tilt)
    for order in permutations(range(3)):
        trial = {k: [v[i] for i in order] for k, v in state.items()}
        expected = ("BOUNDED", None) if body is None else (
            "HYPERBOLIC_ESCAPE", order.index(body - 1) + 1
        )
        result = classify(**trial)
        hits += (result.label, result.single) == expected
print(f"{hits}/24 ({hits / 24:.1%})")
~~~

</details>

## Choose an experiment

~~~python
from threebody import direction_features, propose_directions, miracle1

state = dict(
    masses=[1, 2, 3],
    positions=[[1, 0], [0, 1], [-1, -1]],
    velocities=[[0, 1], [1, 0], [0, -1]],
)
print(direction_features(**state))
for trial in propose_directions(**state):
    candidate = {**state, "velocities": trial.velocities}
    print(trial.angle, trial.score, miracle1(**candidate))
~~~

A historical symbolic score, **miracle1**, uses speed magnitudes and mutual velocity angles. It can rank different systems but cannot distinguish a common rotation of all internal velocities. It depends on the choice of units and body ordering. It is included for comparison with earlier research.

The direction search uses two signed quantities that the old score discards. One measures how quickly the positive gravitational potential magnitude changes. The other measures the change of a mass-weighted fourth moment of pair distances. Each is sinusoidal under a shared rotation. The product has two opposite maximizing directions, computed without an angular scan. The returned angles are counterclockwise in radians relative to the supplied velocities. The two proposals have equal score and differ by a half turn.

Use planar inputs or a common xy plane with equal vertical velocities. The search preserves center-of-mass velocity and internal kinetic energy by default. It can change angular momentum. For the original planar experiments both angular and dilatational momentum were zero. Set grid=128 to use the benchmark angular grid. Set target_zero=True only to rescale to a historical regression's zero surface, which changes kinetic energy. The helper zero_ratio(masses) gives that target ratio. A zero model prediction does not imply a safe orbit.

Direction proposals use floating point. Degenerate rates or undefined scores raise ValueError. The product is a heuristic for prioritizing simulations, with no implication that either trial escapes. On a deliberately selected set of 2,048 synthetic planar systems, the two grid proposals identified finite-time escape candidates in 293 systems. Random antipodal directions gave an expectation of 229.94. These are conditional search results with equal probe counts and different integration costs.

## Command line

~~~sh
threebody --example 48
threebody state.json --mode analytic --refine
threebody states.jsonl --jsonl
threebody planar.json --directions
~~~

The same commands work with python -m threebody. JSON keys follow the Python example. Use a dash as the file name to read from standard input. JSON Lines emits one object per state and stops at the first malformed line.

## 3D spatial branches and two-epoch reconstruction

~~~python
from threebody import (
    scalar_invariants,
    signed_area_determinant,
    spatial_branches,
    reconstruct_two_epoch,
    reconstruct_3d_state,
    fit_unpaired_branch_model,
    propose_directions_3d,
)

# Nine pairwise scalars (E, R, V) on edges (12, 32, 13) determine two rank-3 branches
br = spatial_branches((1, 1, 2), (2, 0, 2), (5, 4, 5))
print(br.t_minus, br.t_plus, br.p_plus, br.preferred)  # 0.0, 1.0, 0.5714..., +1
~~~

See [`examples/spatial_3d.py`](examples/spatial_3d.py) for two-epoch scalar ODE branch reconstruction (`reconstruct_two_epoch`), canonical 3D center-of-mass state recovery (`reconstruct_3d_state`), 3D triangle-normal velocity rotation proposals (`propose_directions_3d`), and unlabeled two-cohort anisotropic posterior estimation (`fit_unpaired_branch_model`), all implemented in pure Python standard library.

## Additional tools and formal proofs

The package also includes pairwise scalar invariants and fifth-order cross-scalar comparisons (`distance_data`, `first_distance_difference`, `scalar_features`), approaching-body and outgoing arc-length escape barriers (`refine=True`, `flyby_estimate`, `planar_pair`), linear vertical stability bands near collinear Euler orbits (`euler_band`), and interval distance monitors (`search_escape`, `search_unbounded`, `watch`, `gap_ceiling`, `distance_envelope`, `growth_index`). Machine-checked Lean 4 algebraic proofs accompany the repository under [`proofs/`](proofs/) (`Angular.lean`, `PriorShift.lean`, and `ArcMonotone.lean`). Release cadence and monotonic benchmark gates are documented in [`RELEASE_PLAN.md`](RELEASE_PLAN.md).

## Scope

For research on idealized point masses. No external solver, account, GPU, or network access is required. No orbit planning or safety assurances are provided. Independent scrutiny is especially important for long-time mathematical claims. The package implements a subset of the research workflow.

## License

Copyright 2026 Kai Ruan. Released under the [MIT + NO CLAUDE License (MITNC-1.0)](https://github.com/x66ccff/threebody/blob/main/LICENSE).

