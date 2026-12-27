/-!
# Live-view lifecycle in the webui relay

Models of `src/fessel/webui/relay/controller.go` (when to switch the Pi's sender
off) and of ingest liveness in `relay.go`. Not modelled: the time `Deactivate`
takes. A viewer who joins during that call can still lose the stream.
-/

namespace Viewers

structure State where
  /-- The Pi was told to send, and not since told to stop. -/
  sending : Bool := false
  viewers : Nat := 0
  /-- Inside `ViewerJoining` or `HandleViewerOffer`. -/
  joining : Nat := 0
  /-- The idle timer is armed. -/
  timer   : Bool := false
  deriving DecidableEq, Repr

inductive Event
  | join | joined | joinFailed | left | timerFired
  deriving DecidableEq, Repr

/-- `ViewerCountChanged`, given the current count. -/
def count (s : State) : State := { s with timer := s.viewers = 0 }

def step (s : State) : Event → State
  | .join => { s with sending := true, joining := s.joining + 1, timer := false }
  | .joined =>
    if s.joining = 0 then s
    else count { s with joining := s.joining - 1, viewers := s.viewers + 1 }
  | .joinFailed => if s.joining = 0 then s else count { s with joining := s.joining - 1 }
  | .left => if s.viewers = 0 then s else count { s with viewers := s.viewers - 1 }
  | .timerFired => if s.timer then { s with sending := false, timer := false } else s

def run (s : State) (es : List Event) : State := es.foldl step s

structure Ok (s : State) : Prop where
  timer   : s.timer = true → s.viewers = 0
  attended : s.sending = true → s.viewers ≠ 0 ∨ s.joining ≠ 0 ∨ s.timer = true

theorem ok_run (es : List Event) : Ok (run {} es) := by
  suffices ∀ s, Ok s → Ok (run s es) from this _ (by constructor <;> simp)
  induction es with
  | nil => exact fun _ h => h
  | cons e es ih =>
    refine fun s h => ih _ ?_
    obtain ⟨h1, h2⟩ := h
    cases e <;> simp only [step, count] <;> (try split) <;> constructor <;> grind

/-- **The sender is never left on unattended**: someone is watching or joining,
or the timer that will switch it off is running. -/
theorem never_left_on (es : List Event) (h : (run {} es).sending = true) :
    (run {} es).viewers ≠ 0 ∨ (run {} es).joining ≠ 0 ∨ (run {} es).timer = true :=
  (ok_run es).attended h

/-- **The idle timer never cuts off someone watching.** -/
theorem never_cut_off (es : List Event) (h : (run {} es).viewers ≠ 0) :
    step (run {} es) .timerFired = run {} es := by
  have := (ok_run es).timer
  simp only [step]; split <;> simp_all

/-- Before the fix a failed join told the controller nothing, so the timer that
`join` had cancelled was never re-armed. -/
def oldJoinFailed (s : State) : State := { s with joining := s.joining - 1 }

theorem old_left_on : oldJoinFailed (run {} [.join]) = { sending := true } := rfl

/-- And counts were read and reported in separate steps, so an old zero could
arrive after a newer one and arm the timer on someone watching. -/
theorem old_cut_off : let s := run {} [.join, .joined]
    s.viewers = 1 ∧ (step { s with timer := true } .timerFired).sending = false := ⟨rfl, rfl⟩

/-! ## Ingest liveness -/

namespace Ingest

/-- Connections are numbered; `cur` is `ingestPC`. -/
structure State where
  cur  : Option Nat := none
  live : Bool := false
  deriving DecidableEq, Repr

inductive Event
  | attach (pc : Nat) | trackUp (pc : Nat) | trackEnd (pc : Nat) | closed (pc : Nat) | delete

def step (s : State) : Event → State
  | .attach pc => { s with cur := some pc }
  | .trackUp pc => if s.cur = some pc then { s with live := true } else s
  | .trackEnd pc => if s.cur = some pc then { s with live := false } else s
  | .closed pc => if s.cur = some pc then {} else s
  | .delete => if s.cur.isSome then {} else s

/-- **Live means there is a connection**, whatever order callbacks arrive in. -/
theorem live_has_ingest (es : List Event) :
    (es.foldl step {}).live = true → (es.foldl step {}).cur.isSome = true := by
  suffices ∀ s : State, (s.live = true → s.cur.isSome = true) →
      (es.foldl step s).live = true → (es.foldl step s).cur.isSome = true from this _ (by simp)
  induction es with
  | nil => exact fun _ h => h
  | cons e es ih =>
    refine fun s h => ih _ ?_
    cases e <;> simp only [step] <;> (try split) <;> simp_all

/-- `trackUp` used to skip the check. Arriving just after its connection closed,
it marked a dead ingest live, and nothing after that would clear it. -/
theorem old_stuck_live : let s : State := { [Event.attach 1, .closed 1].foldl step {} with live := true }
    [Event.trackEnd 1, .closed 1, .delete].foldl step s = s := rfl

end Ingest
end Viewers
