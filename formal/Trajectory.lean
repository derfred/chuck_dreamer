/-!
# The quintic trajectory planner

Model of `src/chuck_dreamer/runtime/control_trajectory.py` for one joint, over
exact rationals. As in the code, time is normalised (`s = t/T`) and
`w = v*T`, `z = a*T*T`.
-/

namespace Trajectory

/-- `_coeffs` -/
structure Coeffs where
  (c0 c1 c2 c3 c4 c5 : Rat)
  deriving DecidableEq, Repr

def coeffs (q0 w0 z0 q1 w1 : Rat) : Coeffs :=
  let d := q1 - q0
  { c0 := q0
    c1 := w0
    c2 := 1/2 * z0
    c3 := 10*d - 6*w0 - 4*w1 - 3/2*z0
    c4 := -15*d + 8*w0 + 7*w1 + 3/2*z0
    c5 := 6*d - 3*w0 - 3*w1 - 1/2*z0 }

def Coeffs.pos (c : Coeffs) (s : Rat) : Rat :=
  c.c0 + c.c1*s + c.c2*s^2 + c.c3*s^3 + c.c4*s^4 + c.c5*s^5
def Coeffs.vel (c : Coeffs) (s : Rat) : Rat :=
  c.c1 + 2*c.c2*s + 3*c.c3*s^2 + 4*c.c4*s^3 + 5*c.c5*s^4
def Coeffs.acc (c : Coeffs) (s : Rat) : Rat :=
  2*c.c2 + 6*c.c3*s + 12*c.c4*s^2 + 20*c.c5*s^3

/-- **Each segment picks up exactly where the arm is**, so replanning never jumps... -/
theorem starts_at (q0 w0 z0 q1 w1 : Rat) : let c := coeffs q0 w0 z0 q1 w1
    c.pos 0 = q0 ∧ c.vel 0 = w0 ∧ c.acc 0 = z0 := by
  simp only [coeffs, Coeffs.pos, Coeffs.vel, Coeffs.acc]; grind

/-- **...and ends exactly on target**, at the requested speed. -/
theorem ends_at (q0 w0 z0 q1 w1 : Rat) : let c := coeffs q0 w0 z0 q1 w1
    c.pos 1 = q1 ∧ c.vel 1 = w1 ∧ c.acc 1 = 0 := by
  simp only [coeffs, Coeffs.pos, Coeffs.vel, Coeffs.acc]; grind

/-! ## Braking -/

/-- `brake`: stop half a coast further on. -/
def brake (q0 w0 z0 : Rat) : Coeffs := coeffs q0 w0 z0 (q0 + w0/2) 0

/-- **From steady speed, braking only slows down**: never faster than at the
start, never backwards. (`w0 ≥ 0`; the other direction is its mirror image.) -/
theorem brake_only_slows (q0 w0 s : Rat) (hw : 0 ≤ w0) (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    0 ≤ (brake q0 w0 0).vel s ∧ (brake q0 w0 0).vel s ≤ w0 := by
  have a : (brake q0 w0 0).vel s = w0 * ((1-s)*(1-s)*(1+2*s)) := by
    simp only [brake, coeffs, Coeffs.vel]; grind
  have b : w0 - (brake q0 w0 0).vel s = w0 * (s*s*(3-2*s)) := by
    simp only [brake, coeffs, Coeffs.vel]; grind
  have p1 : 0 ≤ (1-s)*(1-s)*(1+2*s) :=
    Rat.mul_nonneg (Rat.mul_nonneg (by grind) (by grind)) (by grind)
  have p2 : 0 ≤ s*s*(3-2*s) := Rat.mul_nonneg (Rat.mul_nonneg h0 h0) (by grind)
  have := Rat.mul_nonneg hw p1
  have := Rat.mul_nonneg hw p2
  grind

/-- Mid-acceleration it need not: this one speeds up before it stops. -/
theorem brake_may_speed_up : (brake 0 1 4).vel (1/4) > 1 := by decide +kernel

/-! ## The horizon -/

/-- `_select_horizon`. `scale` is `_violation_scale`; nothing is assumed of it. -/
def horizon (scale : Rat → Rat) : Nat → Rat → Rat
  | 0, T => T
  | n + 1, T => if scale T ≤ 1 then T else horizon scale n (T * min (scale T) 2)

/-- The segment is never shorter than the floor, so it outlasts the policy period. -/
theorem horizon_floor (scale : Rat → Rat) : ∀ n T, 0 ≤ T → T ≤ horizon scale n T := by
  intro n
  induction n with
  | zero => intro T _; exact Rat.le_refl
  | succ n ih =>
    intro T hT
    unfold horizon
    split
    · exact Rat.le_refl
    · have h := Rat.mul_le_mul_of_nonneg_left (show 1 ≤ min (scale T) 2 by grind) hT
      have := ih (T * min (scale T) 2) (by grind)
      grind

/-- But four passes stretch it at most 16-fold, whatever the limits ask for. -/
theorem horizon_cap (scale : Rat → Rat) (T : Rat) (hT : 0 ≤ T) : horizon scale 4 T ≤ 16 * T := by
  suffices ∀ n T, 0 ≤ T → horizon scale n T ≤ 2 ^ n * T by
    have := this 4 T hT; grind
  intro n
  induction n with
  | zero => intro T _; simp [horizon]
  | succ n ih =>
    intro T hT
    have hp : ∀ n : Nat, (0 : Rat) ≤ 2 ^ n := fun n => by
      induction n with
      | zero => decide
      | succ n ih => rw [Rat.pow_succ]; grind
    unfold horizon
    split
    · next h =>
      have h1 : ∀ n : Nat, (1 : Rat) ≤ 2 ^ n := fun n => by
        induction n with
        | zero => decide
        | succ n ih => rw [Rat.pow_succ]; grind
      have := Rat.mul_le_mul_of_nonneg_right (h1 (n + 1)) hT
      grind
    · have h1 := Rat.mul_le_mul_of_nonneg_left (show min (scale T) 2 ≤ 2 by grind) hT
      have h0 := Rat.mul_le_mul_of_nonneg_left (show 0 ≤ min (scale T) 2 by grind) hT
      have h2 := ih (T * min (scale T) 2) (by grind)
      have h3 := Rat.mul_le_mul_of_nonneg_left h1 (hp n)
      rw [Rat.pow_succ]
      grind

/-- **So the speed limit is not guaranteed.** With the shipped settings (1.5
rad/s, 10 Hz policy, hence a 0.2 s floor), a 3 rad rest-to-rest move is over the
limit half way, whatever `_violation_scale` returns. -/
theorem speed_limit_can_be_exceeded (scale : Rat → Rat) :
    let T := horizon scale 4 (1/5)
    3/2 * T < (coeffs 0 0 0 3 0).vel (1/2) := by
  have h := horizon_cap scale (1/5) (by decide +kernel)
  have v : (coeffs 0 0 0 3 0).vel (1/2) = 45/8 := by decide +kernel
  simp only [v]
  grind

end Trajectory
