/-!
# The explicit-recording state machine

Model of `src/fessel/pi/video/video/recording_state_machine.py`. `request_start`
answers on the caller's thread and queues a start; the worker handles queued
events later. `pending` is that accepted start still in the queue.
-/

namespace Recording

inductive Mode
  | idle | starting | recording | stopping
  deriving DecidableEq, Repr

structure State where
  mode      : Mode := .idle
  /-- `_pipeline is not None` -/
  pipe      : Bool := false
  /-- `_start_pending` -/
  pending   : Bool := false
  /-- `_start_deadline is not None` -/
  deadline  : Bool := false
  /-- Recordings begun, and those that ended with metadata written or not. -/
  begun     : Nat := 0
  finalised : Nat := 0
  abandoned : Nat := 0
  deriving DecidableEq, Repr

inductive Event
  /-- A call to `request_start` (any thread). -/
  | request
  /-- The worker reaching the queued start. -/
  | start
  | stop | segment | exited
  /-- An error, or the start timeout. -/
  | failed
  deriving DecidableEq, Repr

/-- What `request_start` returns. -/
def accepts (s : State) : Bool := s.mode = .idle && !s.pending

def step (s : State) (e : Event) : State :=
  match s.mode, e with
  | .idle, .request => { s with pending := true }
  | .idle, .start =>
    if s.pending then
      { s with mode := .starting, pipe := true, pending := false, deadline := true, begun := s.begun + 1 }
    else s
  | .starting, .segment => { s with mode := .recording, deadline := false }
  | .starting, .failed =>
    { s with mode := .idle, pipe := false, deadline := false, abandoned := s.abandoned + 1 }
  | .starting, .stop | .recording, .stop => { s with mode := .stopping, deadline := false }
  | .stopping, .exited => { s with mode := .idle, pipe := false, finalised := s.finalised + 1 }
  | _, _ => s

def run (s : State) (es : List Event) : State := es.foldl step s

structure Ok (s : State) : Prop where
  /-- An accepted start is still waiting only while the machine is idle... -/
  pending  : s.pending = true → s.mode = .idle
  pipe     : s.pipe = true ↔ s.mode ≠ .idle
  /-- `starting` always has a timeout, so it cannot get stuck. -/
  deadline : s.deadline = true ↔ s.mode = .starting
  count    : s.begun = s.finalised + s.abandoned + if s.mode = .idle then 0 else 1

theorem ok_run (es : List Event) : Ok (run {} es) := by
  suffices ∀ s, Ok s → Ok (run s es) from this _ (by constructor <;> simp)
  induction es with
  | nil => exact fun _ h => h
  | cons e es ih =>
    refine fun s h => ih _ ?_
    obtain ⟨h1, h2, h3, h4⟩ := h
    cases s with | mk m p pe d b f a =>
    cases m <;> cases e <;> cases pe <;> cases p <;> cases d <;> simp_all [step] <;>
      constructor <;> simp <;> omega

/-- **...so a start that was accepted does start.** -/
theorem accepted_start_runs (es : List Event) (h : (run {} es).pending = true) :
    (step (run {} es) .start).mode = .starting := by
  have := (ok_run es).pending h
  simp [step, this, h]

/-- Every recording ends exactly once: finalised, abandoned, or still open. -/
theorem all_accounted_for (es : List Event) (h : (run {} es).mode = .idle) :
    (run {} es).begun = (run {} es).finalised + (run {} es).abandoned := by
  have := (ok_run es).count
  simp_all

/-- Metadata is written only at the end of a clean stop. -/
theorem finalised_only_from_stopping (s : State) (e : Event)
    (h : (step s e).finalised ≠ s.finalised) : s.mode = .stopping ∧ e = .exited := by
  cases s with | mk m p pe d b f a =>
  cases m <;> cases e <;> cases pe <;> simp_all [step]

/-- Before the fix `request_start` looked only at the mode, which does not move
until the worker gets there: two quick starts were both accepted, and the second
was then dropped. Now the second is refused. -/
theorem second_start_refused : accepts (run {} [.request]) = false ∧
    (run {} [.request]).mode = .idle := ⟨rfl, rfl⟩

end Recording
