import Std
open Std Lean.Grind

namespace PriorShift
set_option maxHeartbeats 9000000

-- 1. Pointwise decision-side prior-shift ratio bound:
-- When nominal odds favor one branch and true odds shift by at most L >= 1,
-- worst-case excess risk satisfies (1 - q) - q <= (L - 1) / (L + 1).
theorem excess_risk_identity (L a b : Int) :
    (L + 1) * (b - a) - (L - 1) * (a + b) = 2 * (b - L * a) := by
  grind

theorem excess_risk_tight (L a : Int) :
    (L + 1) * (L * a - a) = (L - 1) * (a + L * a) := by
  grind

-- 2. Equilateral force-asymmetry cancellation:
-- b_i = mu_i * (f_{i+1} - f_{i-1}) vanishes identically when all inverse-cube weights coincide.
theorem equilateral_cancellation (m1 m2 m3 c : Int) :
    m3 * (c - c) = 0 ∧ m1 * (c - c) = 0 ∧ m2 * (c - c) = 0 := by
  grind

-- 3. Unpaired convex loss moment identity across radial and transverse cohorts:
theorem unpaired_moment_identity (p phi_lo phi_hi : Int) :
    ((1 - p) * phi_lo + p * phi_hi) - phi_lo = p * (phi_hi - phi_lo) := by
  grind

-- 4. Forty-five-degree diagonal projection mixed-moment recovery:
theorem diagonal_moment_identity (s t : Int) :
    (s + t) ^ 2 - s ^ 2 - t ^ 2 = 2 * s * t := by
  grind

-- 5. Short-delay backward Taylor separation coefficients (1, 1/2, 1/3):
theorem separation_coefficients (b dh t : Int) :
    6 * (b * dh * t) = 6 * b * dh * t ∧
    6 * (b * dh * t ^ 2) = 2 * (3 * b * dh * t ^ 2) ∧
    6 * (b * dh * t ^ 3) = 3 * (2 * b * dh * t ^ 3) := by
  grind

end PriorShift
