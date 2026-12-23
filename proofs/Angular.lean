import Std
open Std Lean.Grind

namespace Angular
set_option maxHeartbeats 7500000

variable {R : Type} [CommRing R]

def g (A B d c t : R) := (A - t * t) * (B - t * t) - (c - d * t) ^ 2

def slope (A B d c t : R) := 4 * t ^ 3 - 2 * (A + B + d ^ 2) * t + 2 * c * d

theorem two_endpoints (A B d c a b : R) :
    g A B d c b - g A B d c a =
    (b - a) * (2 * d * c - (a + b) * (A + B + d ^ 2 - a ^ 2 - b ^ 2)) := by
  unfold g
  grind

theorem jacobian_order (A B d c a b : R) :
    (b - a) * (slope A B d c a + slope A B d c b - 2 * (a + b) * (b - a) ^ 2) =
    2 * (g A B d c b - g A B d c a) := by
  unfold g slope
  grind

def det3 (x y z u v w p q r : R) :=
  x * (v * r - w * q) - y * (u * r - w * p) + z * (u * q - v * p)

def row (x y a b : R) := a * x ^ 2 + b * y ^ 2

def speed (x y A B c : R) := A * x ^ 2 + B * y ^ 2 + 2 * c * x * y

theorem determinant (x y u v a b A B c : R) :
    det3 (x ^ 2 + y ^ 2) (row x y a b) (speed x y A B c)
         (u ^ 2 + v ^ 2) (row u v a b) (speed u v A B c)
         ((x - u) ^ 2 + (y - v) ^ 2) (row (x - u) (y - v) a b) (speed (x - u) (y - v) A B c) =
    2 * (a - b) * c * (x * v - y * u) ^ 3 := by
  unfold det3 row speed
  grind

end Angular
