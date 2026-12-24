/-!
# The workspace limiter

Model of `WorkspaceLimiter` in `src/chuck_dreamer/runtime/workspace.py`, over
exact rationals: floating-point rounding is not covered.

`scale` is proved against the *linearised* step the code computes from the
Jacobian. `limit_no_further_out` is about the whole pipeline and assumes nothing
about the arm: the kinematics appear only as an arbitrary function from joint
commands to how far the tip is outside. It speaks of the commanded pose, not of
the path taken to it or of what the servos do.
-/

namespace Workspace

/-- One wall as the limiter sees it on a tick. -/
structure Wall where
  /-- `b - A @ p`: distance from the tip to the wall. -/
  gap    : Rat
  /-- `A @ dp`: how far the full step would move towards it. -/
  move   : Rat
  isOpen : Bool := false

/-- Distance left to the inset line, never negative. -/
def Wall.room (inset : Rat) (w : Wall) : Rat := max (w.gap - inset) 0

/-- The scale one wall allows. -/
def Wall.scale (margin inset : Rat) (w : Wall) : Rat :=
  if w.move ≤ 0 ∨ w.isOpen then 1
  else min (w.room inset * min (w.room inset / margin) 1 / w.move) 1

/-- `_scale_for`: the tightest wall wins. -/
def scale (margin inset : Rat) (ws : List Wall) : Rat :=
  ws.foldr (fun w s => min (w.scale margin inset) s) 1

theorem div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]; exact Rat.mul_nonneg ha (Rat.le_of_lt (Rat.inv_pos.mpr hb))

theorem room_nonneg (inset : Rat) (w : Wall) : 0 ≤ w.room inset := by grind [Wall.room]

theorem wall_scale_range (margin inset : Rat) (w : Wall) (hm : 0 < margin) :
    0 ≤ w.scale margin inset ∧ w.scale margin inset ≤ 1 := by
  unfold Wall.scale
  split
  · grind
  · have hr := room_nonneg inset w
    have h1 : 0 ≤ min (w.room inset / margin) 1 := by have := div_nonneg hr hm; grind
    have h2 := div_nonneg (Rat.mul_nonneg hr h1) (show 0 < w.move by grind)
    grind

/-- One wall's scale spends at most the room left to that wall. -/
theorem wall_scale_safe (margin inset : Rat) (w : Wall)
    (hc : w.isOpen = false) (hv : 0 < w.move) :
    w.scale margin inset * w.move ≤ w.room inset := by
  have hr := room_nonneg inset w
  have h1 : w.room inset * min (w.room inset / margin) 1 ≤ w.room inset * 1 :=
    Rat.mul_le_mul_of_nonneg_left (by grind) hr
  have h2 : w.scale margin inset ≤ w.room inset * min (w.room inset / margin) 1 / w.move := by
    unfold Wall.scale; split <;> grind
  have h3 := Rat.mul_le_mul_of_nonneg_right h2 (Rat.le_of_lt hv)
  have h4 : w.room inset * min (w.room inset / margin) 1 / w.move * w.move
      = w.room inset * min (w.room inset / margin) 1 := by grind
  grind

theorem scale_range (margin inset : Rat) (ws : List Wall) (hm : 0 < margin) :
    0 ≤ scale margin inset ws ∧ scale margin inset ws ≤ 1 := by
  induction ws with
  | nil => simp [scale]; decide
  | cons w ws ih =>
    have := wall_scale_range margin inset w hm
    simp only [scale, List.foldr_cons] at *
    grind

theorem scale_le_wall (margin inset : Rat) (ws : List Wall) (w : Wall) (h : w ∈ ws) :
    scale margin inset ws ≤ w.scale margin inset := by
  induction ws with
  | nil => simp at h
  | cons v ws ih =>
    simp only [scale, List.foldr_cons, List.mem_cons] at *
    rcases h with rfl | h
    · grind
    · have := ih h; grind

/-- **The scaled step crosses no closed wall**: from inside the inset line it
stays inside. -/
theorem stays_inside (margin inset : Rat) (ws : List Wall) (hm : 0 < margin)
    (w : Wall) (hw : w ∈ ws) (hc : w.isOpen = false) (hin : inset ≤ w.gap) :
    inset ≤ w.gap - scale margin inset ws * w.move := by
  have hr := scale_range margin inset ws hm
  by_cases hv : 0 < w.move
  · have h1 := Rat.mul_le_mul_of_nonneg_right (scale_le_wall margin inset ws w hw) (Rat.le_of_lt hv)
    have h2 := wall_scale_safe margin inset w hc hv
    grind [Wall.room]
  · have := Rat.mul_nonneg hr.1 (show 0 ≤ -w.move by grind)
    grind

/-- At or past the inset line, no outward motion at all is allowed. -/
theorem no_outward_at_wall (margin inset : Rat) (ws : List Wall) (hm : 0 < margin)
    (w : Wall) (hw : w ∈ ws) (hc : w.isOpen = false) (hv : 0 < w.move) (hout : w.gap ≤ inset) :
    scale margin inset ws = 0 := by
  have h1 := scale_le_wall margin inset ws w hw
  have h2 := (scale_range margin inset ws hm).1
  have h3 : w.room inset = 0 := by grind [Wall.room]
  have h4 : w.scale margin inset = 0 := by
    unfold Wall.scale; rw [h3]; split
    · grind
    · simp [Rat.div_def]; decide
  grind

/-- **Retreating is never slowed**, so the arm can always back off. -/
theorem retreat_is_free (margin inset : Rat) (ws : List Wall) (h : ∀ w ∈ ws, w.move ≤ 0) :
    scale margin inset ws = 1 := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have h1 := h w List.mem_cons_self
    have h2 := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
    simp only [scale, List.foldr_cons] at *
    rw [h2]; simp [Wall.scale, h1]; decide

/-! ## The whole pipeline, for any kinematics -/

/-- `_verified`: halve until the pose is acceptable, else hold. -/
def verified (ok : Rat → Bool) : Nat → Rat → Rat
  | 0, _ => 0
  | n + 1, s => if s ≤ 0 ∨ ok s then s else verified ok n (s / 2)

theorem verified_ok (ok : Rat → Bool) (h0 : ok 0) :
    ∀ n s, 0 ≤ s → ok (verified ok n s) := by
  intro n
  induction n with
  | zero => intro _ _; exact h0
  | succ n ih =>
    intro s hs
    unfold verified
    split
    · next h =>
      rcases h with h | h
      · have : s = 0 := Rat.le_antisymm h hs
        rw [this]; exact h0
      · exact h
    · exact ih _ (by grind)

/-- `_pulled_in`: up to `n` corrections, keeping the best pose seen. `fix` is the
pseudo-inverse step, about which nothing is assumed. -/
def pulledIn {Q : Type} (excess : Q → Rat) (fix : Q → Q) (eps : Rat) : Nat → Q → Q → Q
  | 0, best, _ => best
  | n + 1, best, cur =>
    if excess cur ≤ eps then cur
    else
      let cur := fix cur
      pulledIn excess fix eps n (if excess cur < excess best then cur else best) cur

theorem pulledIn_no_worse {Q : Type} (excess : Q → Rat) (fix : Q → Q) (eps m : Rat) (he : eps ≤ m) :
    ∀ n best cur, excess best ≤ m → excess (pulledIn excess fix eps n best cur) ≤ m := by
  intro n
  induction n with
  | zero => intro _ _ h; exact h
  | succ n ih =>
    intro best cur h
    unfold pulledIn
    split
    · grind
    · apply ih; split <;> grind

/-- `limit`, from the unbreached branch on. `pose s` is `q_meas + s * step`. -/
def limit {Q : Type} (excess : Q → Rat) (fix : Q → Q) (pose : Rat → Q) (s : Rat) : Q :=
  let ok := fun s => decide (excess (pose s) ≤ max (excess (pose 0)) 0 + 1 / 10 ^ 12)
  let q := pose (verified ok 8 s)
  pulledIn excess fix (1 / 10 ^ 9) 3 q q

/-- **The limiter never commands the tip further out than it already is** (or
than the inset line, if it is inside), to within a nanometre. -/
theorem limit_no_further_out {Q : Type} (excess : Q → Rat) (fix : Q → Q) (pose : Rat → Q)
    (s : Rat) (hs : 0 ≤ s) :
    excess (limit excess fix pose s) ≤ max (excess (pose 0)) 0 + 1 / 10 ^ 9 := by
  have e12 : (1 : Rat) / 10 ^ 12 ≤ 1 / 10 ^ 9 := by decide +kernel
  have e0 : (0 : Rat) ≤ 1 / 10 ^ 12 := by decide +kernel
  apply pulledIn_no_worse
  · grind
  · have := verified_ok (fun s => decide (excess (pose s) ≤ max (excess (pose 0)) 0 + 1 / 10 ^ 12))
      (by simp; grind) 8 s hs
    simp only [decide_eq_true_eq] at this
    grind

end Workspace
