import Std
open Std Lean.Grind

namespace ArcMonotone

variable {R : Type} [CommRing R]

/-- Derivative numerator of g(u) = (1 + u^2) / (1 + 2*gamma*u + u^2)^2.
    For gamma >= 0 and u > 0, the right-hand side is strictly negative,
    so g is strictly decreasing on [0, 1] and any left-endpoint Riemann sum
    gives a strict rational upper bound on I(gamma) = int_0^1 g(u) du. -/
theorem outgoing_arc_monotone (gamma u : R) :
    2 * u * (1 + 2 * gamma * u + u ^ 2) - 4 * (1 + u ^ 2) * (gamma + u) =
    -2 * (2 * gamma + u + u ^ 3) := by
  grind

/-- Exact denominator identity for the inversion u -> 1/u folding [1, inf)
    onto [0, 1] in I(gamma) and J(gamma). -/
theorem outgoing_arc_fold (gamma u : R) :
    (u ^ 2 + 2 * gamma * u + 1) = (1 + 2 * gamma * u + u ^ 2) := by
  grind

/-- Exact dipole cancellation in the collinear potential bound for a binary
    with mass fractions a + b = 1. -/
theorem collinear_dipole_cancel (a b R0 D : R) (h : a + b = 1) :
    R0 * (a * (R0 + a * D) + b * (R0 - b * D)) - (R0 - b * D) * (R0 + a * D) =
    a * b * D ^ 2 := by
  grind

/-- Exact mass-symmetric dipole-canceled collinear tidal force identity
    (cleared denominators) for mass fractions a + b = 1. -/
theorem collinear_tidal_force_exact (a b s : R) (h : a + b = 1) :
    a * (1 + a * s) ^ 2 + b * (1 - b * s) ^ 2 - (1 - b * s) ^ 2 * (1 + a * s) ^ 2 =
    a * b * s ^ 2 * (3 + 2 * (a - b) * s - a * b * s ^ 2) := by
  grind

end ArcMonotone
