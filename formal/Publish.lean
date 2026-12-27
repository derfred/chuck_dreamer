/-!
# Publishing a decision, in order

Model of `_evaluate` in `src/fessel/pi/supervisor/supervisor/bandwidth.py`. The
gate is a retained message, so the *last* one sent is what the uploader obeys.
-/

namespace Publish

structure State where
  /-- `_live_running` -/
  viewer    : Bool := false
  /-- `_published_allowed` -/
  published : Option Bool := none
  /-- The retained message the broker holds. -/
  retained  : Option Bool := none
  deriving DecidableEq, Repr

inductive Op
  | setViewer (b : Bool)
  | evaluate
  deriving DecidableEq, Repr

/-- Each op is one critical section; `evaluate` now sends before releasing. -/
def step (s : State) : Op → State
  | .setViewer b => { s with viewer := b }
  | .evaluate =>
    if s.published = some (!s.viewer) then s
    else { s with published := some (!s.viewer), retained := some (!s.viewer) }

def run (s : State) (ops : List Op) : State := ops.foldl step s

theorem retained_is_published (ops : List Op) :
    (run {} ops).retained = (run {} ops).published := by
  suffices ∀ s : State, s.retained = s.published → (run s ops).retained = (run s ops).published
    from this _ rfl
  induction ops with
  | nil => exact fun _ h => h
  | cons op ops ih =>
    refine fun s h => ih _ ?_
    cases op <;> simp only [step] <;> (try split) <;> simp_all

/-- **After any evaluate, the gate the uploader sees matches the viewer.** -/
theorem gate_is_current (ops : List Op) :
    (run {} (ops ++ [.evaluate])).retained = some (!(run {} (ops ++ [.evaluate])).viewer) := by
  have h := retained_is_published ops
  simp only [run, List.foldl_append, List.foldl_cons, List.foldl_nil] at *
  generalize ops.foldl step {} = s at *
  simp only [step]
  split <;> simp_all

/-! Before the fix the send came after the lock was released, so two threads
could send in the opposite order to the one they decided in. -/

namespace Old

inductive Op
  | setViewer (b : Bool)
  /-- Decide, under the lock. The message is still to be sent. -/
  | decide
  /-- Some thread sends its message. -/
  | send (allowed : Bool)

def step (s : State) : Op → State
  | .setViewer b => { s with viewer := b }
  | .decide => { s with published := some (!s.viewer) }
  | .send m => { s with retained := some m }

/-- The viewer leaves while the tick thread is still sending "suspend": uploads
stay suspended with nobody watching, and since `published` already says
"allowed", no later evaluate ever corrects it. -/
theorem stuck : let s := [Op.setViewer true, .decide, .setViewer false, .decide,
      .send true, .send false].foldl step {}
    s.viewer = false ∧ s.retained = some false ∧ Publish.step s .evaluate = s := by decide

end Old
end Publish
