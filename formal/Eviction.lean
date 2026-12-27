/-!
# Replay buffer eviction and sampling

Model of `_evict` and the window arithmetic in `sample`,
`src/chuck_dreamer/training/replay_buffer.py`. Oldest episode first.
-/

namespace Eviction

structure Episode where
  steps     : Nat
  protect   : Bool := false
  deriving DecidableEq, Repr

def total (es : List Episode) : Nat := (es.map (·.steps)).sum

/-- Drop the oldest unprotected episode; `none` if there is none. -/
def dropOne : List Episode → Option (List Episode)
  | [] => none
  | e :: es => if e.protect then (dropOne es).map (e :: ·) else some es

theorem dropOne_length : ∀ (es : List Episode) {es'}, dropOne es = some es' → es'.length + 1 = es.length := by
  intro es
  induction es with
  | nil => simp [dropOne]
  | cons e es ih =>
    intro es' h
    simp only [dropOne] at h
    split at h
    · obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.mp h
      have := ih ht; simp; omega
    · simp_all

def evict (cap : Nat) (es : List Episode) : List Episode :=
  if cap < total es ∧ 1 < es.length then
    match _h : dropOne es with
    | some es' => evict cap es'
    | none => es
  else es
termination_by es.length
decreasing_by have := dropOne_length es _h; omega

theorem dropOne_none : ∀ es, dropOne es = none → ∀ e ∈ es, e.protect = true := by
  intro es
  induction es with
  | nil => simp
  | cons e es ih =>
    intro h
    simp only [dropOne] at h
    split at h <;> simp_all

theorem dropOne_protected : ∀ es es', dropOne es = some es' →
    es'.filter (·.protect) = es.filter (·.protect) := by
  intro es
  induction es with
  | nil => simp [dropOne]
  | cons e es ih =>
    intro es' h
    simp only [dropOne] at h
    split at h
    · obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.mp h
      simp [List.filter_cons, ih t ht]
    · simp_all

/-- **It gets under capacity**, or has one episode left, or only protected ones. -/
theorem evict_done (cap : Nat) (es : List Episode) : let r := evict cap es
    total r ≤ cap ∨ r.length ≤ 1 ∨ ∀ e ∈ r, e.protect = true := by
  fun_induction evict cap es with
  | case1 _ _ _ _ ih => exact ih
  | case2 es _ h => exact .inr (.inr (dropOne_none es h))
  | case3 => simp only; omega

/-- **Protected episodes are never evicted**, nor reordered. -/
theorem evict_keeps_protected (cap : Nat) (es : List Episode) :
    (evict cap es).filter (·.protect) = es.filter (·.protect) := by
  fun_induction evict cap es with
  | case1 es _ es' h ih => rw [ih, dropOne_protected es es' h]
  | case2 => rfl
  | case3 => rfl

/-- It never empties the buffer. -/
theorem evict_nonempty (cap : Nat) (es : List Episode) (h : es ≠ []) : evict cap es ≠ [] := by
  fun_induction evict cap es with
  | case1 es hc es' hd ih =>
    apply ih; have := dropOne_length es hd; intro h'; simp [h'] at this; omega
  | case2 => exact h
  | case3 => exact h

/-- But if older protected episodes fill it, a new unprotected one is dropped on
arrival. -/
theorem newcomer_can_be_dropped : evict 10 [⟨10, true⟩, ⟨5, false⟩] = [⟨10, true⟩] := by
  simp [evict, dropOne, total]

/-- **A sampled window never leaves its episode**: `start` is drawn below
`steps - len + 1`. -/
theorem window_in_episode (steps len start : Nat) (h : start < steps + 1 - len) :
    start + len ≤ steps := by omega

end Eviction
