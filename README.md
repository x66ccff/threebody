# threebody

Which conclusions about a Newtonian three-body orbit follow directly from its initial conditions? **threebody** checks sufficient conditions for bounded motion and escape. A separate search tool suggests two planar velocity directions to investigate. The core library uses only the Python standard library.

Python 3.10+ · MIT · Research software

~~~sh
python -m pip install threebody
~~~

## Check an initial state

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

## Scope

For research on idealized point masses. No external solver, account, GPU, or network access is required. No orbit planning or safety assurances are provided. Independent scrutiny is especially important for long-time mathematical claims. The package implements a subset of the research workflow.

Kai Ruan · MIT license

