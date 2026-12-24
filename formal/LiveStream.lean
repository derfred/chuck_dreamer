/-!
# The live-stream state machine

Model of `src/fessel/pi/video/video/state_machine.py`. One worker thread handles
events in queue order, so a history is a `List Event`. The theorems allow *any*
event at any time, including late callbacks from a branch already torn down.

Assumed, not proved: an `exited` seen while stopping belongs to the branch being
stopped. The callback carries no identity, so the machine cannot tell.
-/

namespace LiveStream

inductive Mode
  | off | starting | running | stopping
  deriving DecidableEq, Repr

structure State where
  mode : Mode := .off
  /-- `_pipeline is not None`: the machine holds a sender branch. -/
  pipe : Bool := false
  /-- `_queued_activate` -/
  queued : Bool := false
  /-- `_connect_deadline is not None` -/
  deadline : Bool := false
  /-- `_reconnect_at is not None` -/
  retry : Bool := false
  deriving DecidableEq, Repr

inductive Event
  | activate | deactivate | connected | connectFailed | disconnected | exited
  /-- The reconnect backoff ran out. (A connect timeout is a `connectFailed`.) -/
  | retryDue
  deriving DecidableEq, Repr

/-- `_spawn` -/
def spawn (s : State) : State :=
  { s with mode := .starting, pipe := true, deadline := true, retry := false }

def step (s : State) (e : Event) : State :=
  match s.mode, e with
  | .off, .activate => spawn s
  | .starting, .connected =>
    if s.pipe then { s with mode := .running, deadline := false } else s
  | .starting, .connectFailed =>
    { s with mode := .off, pipe := false, deadline := false, retry := false }
  | .running, .disconnected =>
    { s with mode := .starting, pipe := false, deadline := false, retry := true }
  | .starting, .deactivate | .running, .deactivate =>
    -- With no branch to wait for, `_begin_teardown` goes straight through to off.
    if s.pipe then { s with mode := .stopping, deadline := false, retry := false }
    else { s with mode := .off, deadline := false, retry := false }
  | .stopping, .activate => { s with queued := true }
  | .stopping, .deactivate => { s with queued := false }
  | .stopping, .exited =>
    let s := { s with mode := .off, pipe := false }
    if s.queued then spawn { s with queued := false } else s
  | _, .retryDue => if s.retry then spawn s else s
  | _, _ => s

def run (s : State) (es : List Event) : State := es.foldl step s

/-- What holds between events. -/
structure Ok (s : State) : Prop where
  off      : s.mode = .off → s.pipe = false
  running  : s.mode = .running → s.pipe = true
  stopping : s.mode = .stopping → s.pipe = true
  queued   : s.queued = true → s.mode = .stopping
  /-- Waiting to reconnect is a kind of starting, with no branch attached. -/
  retry    : s.retry = true → s.mode = .starting ∧ s.pipe = false
  /-- `starting` always has a timer running, so it cannot get stuck. -/
  starting : s.mode = .starting → s.deadline = true ∨ s.retry = true

theorem ok_step (s : State) (e : Event) (h : Ok s) : Ok (step s e) := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
  cases s with | mk m p q d r =>
  cases m <;> cases e <;> cases p <;> cases q <;> cases d <;> cases r <;>
    simp_all [step, spawn] <;> constructor <;> simp

theorem ok_run (es : List Event) : ∀ s, Ok s → Ok (run s es) := by
  induction es with
  | nil => exact fun _ h => h
  | cons e es ih => exact fun s h => ih _ (ok_step s e h)

theorem ok_init : Ok {} := by constructor <;> simp

/-- No branch is ever leaked: `off` means none is attached. -/
theorem off_is_off (es : List Event) (h : (run {} es).mode = .off) : (run {} es).pipe = false :=
  (ok_run es _ ok_init).off h

/-- A new branch is attached only when the machine holds none. -/
theorem one_branch_at_a_time (es : List Event) (e : Event)
    (h : step (run {} es) e ≠ run {} es) (hs : (step (run {} es) e).mode = .starting)
    (hp : (step (run {} es) e).pipe = true) :
    (run {} es).pipe = false ∨ ((run {} es).mode = .stopping ∧ e = .exited) := by
  have ok := ok_run es _ ok_init
  generalize run {} es = s at *
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ok
  cases s with | mk m p q d r =>
  cases m <;> cases e <;> cases p <;> cases q <;> cases d <;> cases r <;>
    simp_all [step, spawn]

/-- Off, or on the way there with nothing queued behind it. -/
def Down (s : State) : Prop :=
  s.queued = false ∧ s.retry = false ∧ (s.mode = .off ∨ s.mode = .stopping)

/-- **Off stays off.** After a deactivate, whatever the pipeline and the timers
do, the stream does not come back until someone activates it. -/
theorem stays_down (before after : List Event) (ha : ∀ e ∈ after, e ≠ .activate) :
    Down (run (step (run {} before) .deactivate) after) := by
  have h0 : Down (step (run {} before) .deactivate) := by
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ok_run before _ ok_init
    generalize run {} before = s at *
    cases s with | mk m p q d r =>
    cases m <;> cases p <;> cases q <;> cases d <;> cases r <;> simp_all [step, Down]
  generalize step (run {} before) .deactivate = s at h0
  induction after generalizing s with
  | nil => exact h0
  | cons e es ih =>
    refine ih (fun e' h' => ha e' (List.mem_cons_of_mem _ h')) _ ?_
    have he := ha e List.mem_cons_self
    obtain ⟨h1, h2, h3⟩ := h0
    cases s with | mk m p q d r =>
    cases m <;> cases e <;> simp_all [step, Down]

/-- Conversely, an activate during teardown is honoured once the branch is gone. -/
theorem queued_activate_runs (s : State) (h : s.mode = .stopping) :
    (run s [.activate, .exited]).mode = .starting := by
  cases s; simp_all [run, step, spawn]

/-! ## The code before the fix

`_begin_teardown` left the reconnect timer running, and a deactivate during
teardown did not cancel a queued activate. -/

namespace Old

def step (s : State) (e : Event) : State :=
  match s.mode, e with
  | .starting, .deactivate =>
    if s.pipe then { s with mode := .stopping, deadline := false }
    else { s with mode := .off, deadline := false }
  | .stopping, .deactivate => s
  | _, _ => LiveStream.step s e

def run (s : State) (es : List Event) : State := es.foldl step s

/-- The link drops, the operator deactivates, and the stream comes back. -/
theorem restarts_after_drop :
    (run {} [.activate, .connected, .disconnected, .deactivate, .retryDue]).mode = .starting := rfl

/-- Off, on, off again in quick succession leaves it on. -/
theorem ignores_last_deactivate :
    (run {} [.activate, .connected, .deactivate, .activate, .deactivate, .exited]).mode
      = .starting := rfl

end Old
end LiveStream
