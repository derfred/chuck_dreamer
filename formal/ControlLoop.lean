import ControlMode
/-!
# The control loop

Model of `ControlLoop._tick` in `src/chuck_dreamer/runtime/control_loop.py`,
around the machine of `ControlMode.lean`. What a command *is* belongs to
`CommandGate.lean`; here a command either holds a fixed pose or moves.

Only the control thread ticks, but other threads request stops, release them
and publish actions meanwhile. A tick is therefore three events, `take`, `plan`
and `write`, with any others in between, and the theorems quantify over every
`List Event`. A tick phase that is not next in line does nothing, so such a list
is always a possible history.

The policy timeout calls `request_brake` at the end of the plan phase, which is
a `brake` event right after a `plan`, so the theorems cover it as they stand.

Not modelled: time between events, and hence how long anything takes.
-/

namespace ControlLoop
open ControlMode (Mode)

structure Action where
  id      : Nat
  /-- `t_created`, on the clock that `State.clock` models. -/
  created : Nat
  usable  : Bool := true
  deriving DecidableEq, Repr

/-- The running trajectory, and in how many ticks it runs out. -/
inductive Traj
  | hold | segment (left : Nat) | coast (left : Nat)
  deriving DecidableEq, Repr

/-- Where the control thread is in its tick. -/
inductive Phase
  | idle | taken (mode : Mode) (entered : Bool) (at_ : Nat) | planned
  deriving DecidableEq, Repr

/-- How the rest of a tick goes: planner, limiter, gate and backend, all arbitrary. -/
inductive Outcome
  | sent
  /-- The tip is outside the workspace, or the gate found no safe command. -/
  | refused
  /-- Something raised. -/
  | failed
  deriving DecidableEq, Repr

structure State where
  machine   : ControlMode.State Unit := {}
  slot      : Option Action := none
  clock     : Nat := 0
  phase     : Phase := .idle
  traj      : Traj := .hold
  looked    : Option Nat := none
  resumedAt : Nat := 0
  -- Bookkeeping for the theorems.
  /-- Clock at the last release, and that as of the last `take`. -/
  released  : Nat := 0
  noticed   : Nat := 0
  /-- Every action followed, with `noticed` at the time. -/
  followed  : List (Action × Nat) := []
  /-- Commands sent that did not just hold. -/
  moves     : Nat := 0
  deriving DecidableEq, Repr

inductive Event
  | estop | brake | release (id : Nat)
  | publish (a : Action)
  | tock
  | take
  /-- `left`: how many ticks the new segment lasts, if there is one. -/
  | plan (left : Nat)
  | write (o : Outcome)

def estop (s : State) : State := { s with machine := ControlMode.step s.machine (.latchEstop ⟨"", ()⟩) }

/-- `brake`: a hold has nothing to coast down from. -/
def Traj.brake (coastTicks : Nat) : Traj → Traj
  | .hold => .hold
  | _ => .coast coastTicks

/-- `trajectory.tick`, and what `_tick` does when it returns `None`. -/
def Traj.tick (coastTicks : Nat) : Traj → Traj
  | .hold => .hold
  | .segment (n + 1) => .segment n
  | .segment 0 => .coast (coastTicks - 1)
  | .coast (n + 1) => .coast n
  | .coast 0 => .hold

/-- `_check_stops` or `_consume`. -/
def plan (coastTicks : Nat) (s : State) (mode : Mode) (entered : Bool) (t : Nat) (left : Nat) : State :=
  match mode with
  | .estop => if entered then { s with traj := .hold } else s
  | .braking =>
    if entered then { s with traj := s.traj.brake coastTicks }
    else if s.traj = .hold then { s with traj := .hold, machine := ControlMode.step s.machine .braked }
    else s
  | .braked => s
  | .normal =>
    let s := if entered then { s with resumedAt := t } else s
    match s.slot with
    | none => s
    | some a =>
      if s.looked = some a.id then s
      else
        let s := { s with looked := some a.id }
        if a.created < s.resumedAt then s
        else if a.usable = false then estop s
        else { s with traj := .segment left, followed := (a, s.noticed) :: s.followed }

def step (coastTicks : Nat) (s : State) (e : Event) : State :=
  match e with
  | .estop      => estop s
  | .brake      => { s with machine := ControlMode.step s.machine .requestBrake }
  | .release id =>
    let m := ControlMode.step s.machine (.release id)
    { s with machine := m, released := if m.mode = s.machine.mode then s.released else s.clock }
  | .publish a  => { s with slot := some a }
  | .tock       => { s with clock := s.clock + 1 }
  | .take =>
    if s.phase = .idle then
      { s with phase   := .taken s.machine.mode s.machine.entered s.clock
               machine := ControlMode.step s.machine .take
               noticed := s.released }
    else s
  | .plan left =>
    match s.phase with
    | .taken mode entered t => { plan coastTicks s mode entered t left with phase := .planned }
    | _ => s
  | .write o =>
    if s.phase = .planned then
      let s := { s with phase := .idle, traj := s.traj.tick coastTicks }
      match o with
      | .sent    => if s.traj = .hold then s else { s with moves := s.moves + 1 }
      | .refused => estop s
      | .failed  => estop { s with traj := .hold }
    else s

def run (c : Nat) (s : State) (es : List Event) : State := es.foldl (step c) s

def Event.isRelease : Event → Bool
  | .release _ => true
  | _ => false

theorem run_induct {c : Nat} {P : State → Prop} {ok : Event → Prop}
    (h : ∀ s e, ok e → P s → P (step c s e)) :
    ∀ (es : List Event) (s : State), (∀ e ∈ es, ok e) → P s → P (run c s es)
  | [], _, _, hs => hs
  | e :: es, s, hes, hs =>
    run_induct h es (step c s e) (fun x hx => hes x (List.mem_cons_of_mem _ hx))
      (h s e (hes e List.mem_cons_self) hs)

/-! What the proofs need to know about the machine. -/

section Machine
variable (m : ControlMode.State Unit)

theorem latch_eq (l : ControlMode.Latch Unit) :
    (ControlMode.step m (.latchEstop l)).mode = .estop ∧
    (ControlMode.step m (.latchEstop l)).entered = (m.entered || m.mode != .estop) := by
  cases h : m.mode <;> simp [ControlMode.step, ControlMode.apply, ControlMode.goto, ControlMode.allowed, Except.map, h]

theorem take_eq : (ControlMode.step m .take).mode = m.mode ∧ (ControlMode.step m .take).entered = false := by
  simp [ControlMode.step, ControlMode.apply]

theorem braked_eq :
    (ControlMode.step m .braked).mode = (if m.mode = .braking then .braked else m.mode) ∧
    (ControlMode.step m .braked).entered = (m.entered || m.mode == .braking) := by
  cases h : m.mode <;> simp [ControlMode.step, ControlMode.apply, ControlMode.goto, ControlMode.allowed, h]

theorem brake_eq :
    (ControlMode.step m .requestBrake).mode = (if m.mode = .normal then .braking else m.mode) ∧
    (ControlMode.step m .requestBrake).entered = (m.entered || m.mode == .normal) := by
  cases h : m.mode <;> simp [ControlMode.step, ControlMode.apply, ControlMode.goto, ControlMode.allowed, h]

theorem release_eq (id : Nat) :
    ((ControlMode.step m (.release id)).mode = m.mode ∧ (ControlMode.step m (.release id)).entered = m.entered) ∨
    (m.mode ≠ .normal ∧ (ControlMode.step m (.release id)).mode = .normal ∧
      (ControlMode.step m (.release id)).entered = true) := by
  cases h : m.mode <;> by_cases hi : id = m.stopId <;>
    simp [ControlMode.step, ControlMode.apply, ControlMode.goto, ControlMode.allowed, h, hi]

end Machine

grind_pattern latch_eq => ControlMode.step m (.latchEstop l)
grind_pattern take_eq => ControlMode.step m .take
grind_pattern braked_eq => ControlMode.step m .braked
grind_pattern brake_eq => ControlMode.step m .requestBrake
grind_pattern release_eq => ControlMode.step m (.release id)

/-- The tick under way is the first to see the e-stop. -/
def Phase.entersEstop : Phase → Prop
  | .taken m e _ => m = .estop ∧ e = true
  | _ => False

/-- `resumedAt`, as the plan phase of the tick under way will have it. -/
def Phase.resume (resumedAt : Nat) : Phase → Nat
  | .taken m e t => if m = .normal ∧ e = true then t else resumedAt
  | _ => resumedAt

/-- What the control thread knows is current, unless `entered` says otherwise;
and where the loop has seen a stop through, the trajectory is a hold. -/
def Inv (s : State) : Prop :=
  (∀ m e t, s.phase = .taken m e t → s.machine.entered = false → m = s.machine.mode) ∧
  (s.machine.mode = .estop → s.machine.entered = false →
    s.traj = .hold ∨ s.phase.entersEstop) ∧
  (s.machine.mode = .braked → s.traj = .hold ∧ ∀ e t, s.phase ≠ .taken .normal e t)

theorem tick_hold (c : Nat) : Traj.tick c .hold = .hold := rfl
theorem brake_hold (c : Nat) : Traj.brake c .hold = .hold := rfl

/-- One case per event, phase and outcome, each left to `grind`. -/
macro "cases_step " s:ident e:ident : tactic => `(tactic| (
  rcases $s:ident with ⟨m, slot, clock, phase, traj, looked, resumedAt, released, noticed, followed, moves⟩
  have hen : m.entered = true ∨ m.entered = false := by cases m.entered <;> simp
  rcases $e:ident with _ | _ | id | a | _ | _ | left | o <;>
    rcases phase with _ | ⟨mode, en, t⟩ | _ <;> (try cases mode) <;> (try cases en) <;> (try cases o) <;>
    rcases hen with hen | hen <;>
    simp only [Inv, step, plan, estop, Event.isRelease, Phase.entersEstop, Phase.resume] at * <;>
    grind [tick_hold, brake_hold]))


theorem inv_step (c : Nat) (s : State) (e : Event) (h : Inv s) : Inv (step c s e) := by
  obtain ⟨h1, h2, h3⟩ := h
  cases_step s e

/-- Every state the loop can get into. -/
def Reachable (c : Nat) (s : State) : Prop := ∃ es, s = run c {} es

theorem inv_run (c : Nat) (s : State) (es : List Event) (h : Inv s) : Inv (run c s es) :=
  run_induct (P := Inv) (ok := fun _ => True) (fun s e _ => inv_step c s e) es s (fun _ _ => trivial) h

theorem reachable_inv {c : Nat} {s : State} (h : Reachable c s) : Inv s := by
  obtain ⟨es, rfl⟩ := h
  exact inv_run c {} es (by simp [Inv])

/-! ## An e-stop stops the arm -/

/-- An e-stopped machine, `n` moving commands ago, of which at most one since. -/
def Stopped (n : Nat) (s : State) : Prop :=
  Inv s ∧ s.machine.mode = .estop ∧
  (s.moves = n ∨ (s.moves = n + 1 ∧ (s.machine.entered = false ∨ s.phase = .idle)))

theorem stopped_step (c n : Nat) (s : State) (e : Event) (he : e.isRelease = false)
    (h : Stopped n s) : Stopped n (step c s e) := by
  obtain ⟨hi, hm, hn⟩ := h
  refine ⟨inv_step c s e hi, ?_⟩
  obtain ⟨h1, h2, h3⟩ := hi
  cases_step s e

/-- **At most one more moving command after an e-stop lands**, however the
threads interleave, until somebody releases it. -/
theorem estop_one_more_move {c : Nat} {s : State} (hs : Reachable c s) (es : List Event)
    (hes : ∀ e ∈ es, e.isRelease = false) :
    (run c (step c s .estop) es).moves ≤ s.moves + 1 := by
  have h0 : Stopped s.moves (step c s .estop) := by
    refine ⟨inv_step c s _ (reachable_inv hs), ?_, ?_⟩
    · exact ControlMode.latch_always_lands _ _
    · left; rfl
  have := run_induct (P := Stopped s.moves) (fun s e => stopped_step c _ s e) es _ hes h0
  rcases this.2.2 with h | h <;> omega

/-- **None at all once `request_estop` has returned `True`**: that means the
control thread has taken the stop. -/
theorem acknowledged_estop_holds {c : Nat} {s : State} (hs : Reachable c s)
    (hm : s.machine.mode = .estop) (ha : s.machine.entered = false) (es : List Event)
    (hes : ∀ e ∈ es, e.isRelease = false) : (run c s es).moves = s.moves := by
  refine (run_induct (ok := fun e => e.isRelease = false)
    (P := fun t => Inv t ∧ t.machine.mode = .estop ∧ t.machine.entered = false ∧ t.moves = s.moves)
    ?_ es s hes ⟨reachable_inv hs, hm, ha, rfl⟩).2.2.2
  intro t e he ⟨hi, hm, ha, hn⟩
  refine ⟨inv_step c t e hi, ?_⟩
  obtain ⟨h1, h2, h3⟩ := hi
  cases_step t e

/-! ## Braking -/

/-- **`BRAKED` means the loop has stopped commanding motion**, up to a release. -/
theorem braked_holds {c : Nat} {s : State} (hs : Reachable c s) (hm : s.machine.mode = .braked)
    (es : List Event) (hes : ∀ e ∈ es, e.isRelease = false) : (run c s es).moves = s.moves := by
  refine (run_induct (ok := fun e => e.isRelease = false)
    (P := fun t => Inv t ∧ (t.machine.mode = .braked ∨ t.machine.mode = .estop) ∧ t.traj = .hold ∧
      (∀ e x, t.phase ≠ .taken .normal e x) ∧ t.moves = s.moves)
    ?_ es s hes ?_).2.2.2.2
  · intro t e he ⟨hi, hm, ht, hp, hn⟩
    refine ⟨inv_step c t e hi, ?_⟩
    cases_step t e
  · have hi := reachable_inv hs
    exact ⟨hi, .inl hm, (hi.2.2 hm).1, (hi.2.2 hm).2, rfl⟩

/-- One whole tick. -/
def tick (c : Nat) (s : State) (left : Nat) (o : Outcome) : State :=
  step c (step c (step c s .take) (.plan left)) (.write o)

/-- Ticks of braking still to come. -/
def Traj.left : Traj → Nat
  | .hold => 0 | .segment n => n + 1 | .coast n => n + 1

theorem coasting_ends (c : Nat) (os : List (Nat × Outcome)) :
    ∀ s : State, s.phase = .idle → s.machine.mode ≠ .normal →
      (s.machine.mode = .braking → s.machine.entered = false ∧ s.traj.left < os.length ∧ ∀ n, s.traj ≠ .segment n) →
      let t := os.foldl (fun s o => tick c s o.1 o.2) s
      t.machine.mode = .braked ∨ t.machine.mode = .estop := by
  induction os with
  | nil =>
    intro s _ hn hb
    cases hm : s.machine.mode <;> simp_all
  | cons o os ih =>
    intro s hp hn hb
    apply ih (tick c s o.1 o.2)
    all_goals
      clear ih
      rcases s with ⟨m, slot, clock, phase, traj, looked, resumedAt, released, noticed, followed, moves⟩
      rcases o with ⟨l, o⟩
      simp only [List.length_cons] at hp hn hb
      subst hp
      cases o <;> cases hm : m.mode <;> cases he : m.entered <;> rcases traj with _ | n | _ | n <;>
        simp only [tick, step, plan, estop, Traj.tick, Traj.brake, hm, he] <;>
        grind [Traj.left]

/-- **Braking always ends**: within `c + 2` ticks of `request_brake` the loop is
in BRAKED or an e-stop, whatever happens in them. `c` is the coast-down in ticks. -/
theorem braking_ends (c : Nat) (s : State) (hp : s.phase = .idle) (hm : s.machine.mode = .braking)
    (he : s.machine.entered = true) (o : Nat × Outcome) (os : List (Nat × Outcome)) (hl : c + 1 ≤ os.length) :
    let t := (o :: os).foldl (fun s o => tick c s o.1 o.2) s
    t.machine.mode = .braked ∨ t.machine.mode = .estop := by
  apply coasting_ends c os (tick c s o.1 o.2)
  all_goals
    rcases s with ⟨m, slot, clock, phase, traj, looked, resumedAt, released, noticed, followed, moves⟩
    rcases o with ⟨l, o⟩
    simp only at hp hm he
    subst hp
    cases o <;> rcases traj with _ | n | n <;> rcases c with _ | c <;>
      simp only [tick, step, plan, estop, Traj.tick, Traj.brake, hm, he] <;>
      grind [Traj.left]

/-! ## Which actions are followed -/

/-- **Nothing is followed while stopped.** The premise on `phase` leaves out the
tick that was already past `take` when the stop landed. -/
theorem nothing_followed_while_stopped (c : Nat) (s : State) (hm : s.machine.mode ≠ .normal)
    (hp : ∀ e t, s.phase ≠ .taken .normal e t) (es : List Event)
    (hes : ∀ e ∈ es, e.isRelease = false) : (run c s es).followed = s.followed := by
  refine (run_induct (ok := fun e => e.isRelease = false)
    (P := fun t => t.machine.mode ≠ .normal ∧ (∀ e x, t.phase ≠ .taken .normal e x) ∧ t.followed = s.followed)
    ?_ es s hes ⟨hm, hp, rfl⟩).2.2
  intro t e he ⟨hm, hp, hf⟩
  cases_step t e

/-- **An action made before a release is never followed after it.** Each action
followed is no older than the last release the tick could know of; one that
lands with its stop inside a single tick is noticed on the next. -/
theorem followed_after_release {c : Nat} {s : State} (hs : Reachable c s) :
    ∀ p ∈ s.followed, p.2 ≤ p.1.created := by
  obtain ⟨es, rfl⟩ := hs
  refine (run_induct (c := c) (ok := fun _ => True)
    (P := fun t => (∀ p ∈ t.followed, p.2 ≤ p.1.created) ∧ t.released ≤ t.clock ∧
      (t.machine.mode = .normal → t.machine.entered = false → t.released ≤ t.phase.resume t.resumedAt) ∧
      (∀ e x, t.phase = .taken .normal e x → t.noticed ≤ t.phase.resume t.resumedAt))
    ?_ es {} (fun _ _ => trivial) (by simp [Phase.resume])).1
  intro t e _ ⟨h1, h2, h3, h4⟩
  cases_step t e

/-! ## Failures are visible -/

/-- **An exception, a breach or a refused command leaves the loop e-stopped**,
ready for the next tick, and sends no moving command. -/
theorem trouble_estops (c : Nat) (s : State) (o : Outcome) (hp : s.phase = .planned) (ho : o ≠ .sent) :
    (step c s (.write o)).machine.mode = .estop ∧ (step c s (.write o)).phase = .idle ∧
    (step c s (.write o)).moves = s.moves := by
  have hl := fun m : ControlMode.State Unit => ControlMode.latch_always_lands m ⟨"", ()⟩
  cases o <;> simp_all [step, estop]

/-- **So does an action that cannot be followed**, and it is not followed. -/
theorem unusable_action_estops (c : Nat) (s : State) (a : Action) (x left : Nat)
    (hp : s.phase = .taken .normal false x) (ha : s.slot = some a) (hn : s.looked ≠ some a.id)
    (hr : s.resumedAt ≤ a.created) (hu : a.usable = false) :
    (step c s (.plan left)).machine.mode = .estop ∧ (step c s (.plan left)).followed = s.followed := by
  have hl := fun m : ControlMode.State Unit => ControlMode.latch_always_lands m ⟨"", ()⟩
  have : ¬ a.created < s.resumedAt := by omega
  simp [step, plan, estop, hp, ha, hn, this, hu, hl]

end ControlLoop
