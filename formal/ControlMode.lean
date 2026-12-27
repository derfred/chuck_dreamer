/-!
# The control loop's mode machine, modelled and proved

Model of `src/chuck_dreamer/runtime/control_mode.py`.

Every public Python method holds the machine's lock from its first check to its
last write. Calls from any number of threads therefore take effect one after
the other, in some order, so "every interleaving of the threads" is "every
`List Op`" -- which is what the theorems quantify over.

Not modelled: `wait_for`/`notify_all`, the control loop around the machine, and
that Python's lock works. `Table.lean` prints this model's transition table and
`tests/runtime/test_runtime_control_mode_model.py` replays it on the Python.

    lake build                                   # check the proofs
    lake env lean --run Table.lean ..            # regenerate the replayed tables
-/

namespace ControlMode

/-! ## The model -/

inductive Mode
  | normal | braking | braked | estop
  deriving DecidableEq, Repr

/-- `_TRANSITIONS`. -/
def allowed : Mode → Mode → Bool
  | .normal,  .braking | .normal,  .estop => true
  | .braking, .braked  | .braking, .estop => true
  | .braked,  .normal  | .braked,  .estop => true
  | .estop,   .normal => true
  | _, _ => false

/-- `EstopLatch`. The payload is opaque to the machine, so it is any type `β`. -/
structure Latch (β : Type) where
  reason  : String
  payload : β
  deriving DecidableEq, Repr

structure State (β : Type) where
  mode    : Mode := .normal
  latch   : Option (Latch β) := none
  entered : Bool := false
  /-- Which stop is in effect; bumped when a stop is requested or escalated. -/
  stopId  : Nat := 0
  deriving DecidableEq, Repr

/-- The ways a call can raise `InvalidTransition`. -/
inductive Err
  | illegalEdge | whileBraking | staleStop
  deriving DecidableEq, Repr

/-- `_to`. -/
def goto (t : Mode) (s : State β) : Except Err (State β) :=
  if s.mode = t then .ok s
  else if allowed s.mode t then
    .ok { mode    := t
          latch   := if t = .estop then s.latch else none
          entered := true
          stopId  := if t = .braking ∨ t = .estop then s.stopId + 1 else s.stopId }
  else .error .illegalEdge

/-- One call of a public method. -/
inductive Op (β : Type)
  | latchEstop (l : Latch β)
  | updateLatch (f : β → β)
  | requestBrake
  | braked
  /-- Release stop `stopId`, and no other. -/
  | release (stopId : Nat)
  | take

def apply (op : Op β) (s : State β) : Except Err (State β) :=
  match op with
  | .latchEstop l =>
    if s.mode = .estop then .ok s
    else (goto .estop s).map ({ · with latch := some l })
  | .updateLatch f => .ok { s with latch := s.latch.map fun l => { l with payload := f l.payload } }
  | .requestBrake  => if s.mode ≠ .normal then .ok s else goto .braking s
  | .braked        => if s.mode ≠ .braking then .ok s else goto .braked s
  | .release id    =>
    if s.mode = .normal then .ok s
    else if id ≠ s.stopId then .error .staleStop
    else if s.mode = .braking then .error .whileBraking
    else goto .normal s
  | .take          => .ok { s with entered := false }

/-- A call that raises leaves the machine as it was. -/
def step (s : State β) (op : Op β) : State β :=
  match apply op s with
  | .ok s'   => s'
  | .error _ => s

def run (s : State β) (ops : List (Op β)) : State β := ops.foldl step s

def Op.isRelease : Op β → Bool
  | .release _ => true
  | _ => false

/-- If each step preserves `P`, every run does. -/
theorem run_induct {P : State β → Prop} {ok : Op β → Prop}
    (h : ∀ s op, ok op → P s → P (step s op)) :
    ∀ (ops : List (Op β)) (s : State β), (∀ op ∈ ops, ok op) → P s → P (run s ops)
  | [], _, _, hs => hs
  | op :: ops, s, hops, hs =>
    run_induct h ops (step s op) (fun o ho => hops o (List.mem_cons_of_mem _ ho))
      (h s op (hops op List.mem_cons_self) hs)

/-! ## An e-stop holds until it is released -/

/-- Without a `release`, no calls whatsoever move the machine out of ESTOP. -/
theorem estop_holds (s : State β) (ops : List (Op β)) (hs : s.mode = .estop)
    (hops : ∀ op ∈ ops, op.isRelease = false) : (run s ops).mode = .estop := by
  refine run_induct (P := fun s => s.mode = .estop) ?_ ops s hops hs
  intro s op hop hs
  cases op <;> simp_all [step, apply, Op.isRelease]

/-- Nor do they overwrite why it was latched. -/
theorem reason_kept (s : State β) (ops : List (Op β)) (hs : s.mode = .estop)
    (hops : ∀ op ∈ ops, op.isRelease = false) :
    (run s ops).latch.map (·.reason) = s.latch.map (·.reason) := by
  refine (run_induct (P := fun t => t.mode = .estop ∧ t.latch.map (·.reason) = s.latch.map (·.reason))
    ?_ ops s hops ⟨hs, rfl⟩).2
  intro t op hop ⟨ht, hr⟩
  cases op <;> simp_all [step, apply, Op.isRelease]
  rw [← hr]; cases t.latch <;> rfl

/-- `latch_estop` works from every mode. -/
theorem latch_always_lands (s : State β) (l : Latch β) :
    (step s (.latchEstop l)).mode = .estop := by
  cases h : s.mode <;> simp [step, apply, goto, allowed, Except.map, h]

/-- Any stop, graceful or not, needs a `release` to get back to NORMAL. -/
theorem stop_holds (s : State β) (ops : List (Op β)) (hs : s.mode ≠ .normal)
    (hops : ∀ op ∈ ops, op.isRelease = false) : (run s ops).mode ≠ .normal := by
  refine run_induct (P := fun s => s.mode ≠ .normal) ?_ ops s hops hs
  intro s op hop hs
  cases op <;> cases h : s.mode <;>
    simp_all [step, apply, goto, allowed, Except.map, Op.isRelease]

/-- The arm is never handed back to the policy mid-coast. -/
theorem no_release_while_braking (s : State β) (id : Nat) (hs : s.mode = .braking) :
    step s (.release id) = s := by
  grind [step, apply]

/-! ## A release cannot clear a stop its caller had not seen -/

/-- **The lost e-stop, excluded.** An e-stop lands on a machine in state `s`.
Whatever calls follow, if each `release` among them names a stop its caller
could have seen by then (an id up to `s.stopId`), the e-stop still holds. -/
theorem release_never_clears_unseen_estop (s : State β) (l : Latch β) (ops : List (Op β))
    (hs : s.mode ≠ .estop)
    (hops : ∀ op ∈ ops, ∀ id, op = .release id → id ≤ s.stopId) :
    (run (step s (.latchEstop l)) ops).mode = .estop := by
  refine (run_induct (P := fun t => t.mode = .estop ∧ t.stopId = s.stopId + 1)
    ?_ ops _ hops ?_).1
  · intro t op hop ⟨ht, hid⟩
    cases op with
    | release id =>
      have := hop id rfl
      have : id ≠ s.stopId + 1 := by omega
      simp [step, apply, ht, hid, this]
    | _ => simp_all [step, apply]
  · cases h : s.mode <;> simp_all [step, apply, goto, allowed, Except.map]

/-- Naming the current stop does release it. -/
theorem named_release_works (s : State β) (hs : s.mode = .braked ∨ s.mode = .estop) :
    (step s (.release s.stopId)).mode = .normal := by
  rcases hs with h | h <;> simp [step, apply, goto, allowed, h]

/-! ## Bookkeeping -/

/-- No public method ever attempts an edge missing from the table: `release` is
the only one that raises, and only for its two documented reasons. -/
theorem never_illegal_edge (s : State β) (op : Op β) : apply op s ≠ .error .illegalEdge := by
  cases op <;> cases h : s.mode <;> simp [apply, goto, allowed, Except.map, h]
  all_goals (split <;> simp)

theorem only_release_raises (s : State β) (op : Op β) (e : Err) (h : apply op s = .error e) :
    op.isRelease = true := by
  cases op <;> cases hm : s.mode <;> simp_all [apply, goto, allowed, Except.map, Op.isRelease]

/-- On a fresh machine a latch exists exactly while in ESTOP. -/
theorem latched_iff_estop (ops : List (Op β)) :
    (run {} ops).latch.isSome ↔ (run {} ops).mode = .estop := by
  refine run_induct (P := fun s => s.latch.isSome ↔ s.mode = .estop) (ok := fun _ => True)
    ?_ ops {} (fun _ _ => trivial) (by simp)
  intro s op _ hs
  cases op <;> cases h : s.mode <;> grind [step, apply, goto, allowed, Except.map]

/-- The control thread cannot miss an edge: whatever changes the mode leaves
`entered` set for the next `take`. -/
theorem change_is_flagged (s : State β) (op : Op β) (h : (step s op).mode ≠ s.mode) :
    (step s op).entered = true := by
  revert h
  cases op <;> cases hm : s.mode <;> grind [step, apply, goto, allowed, Except.map]

/-! ## The code before the fix

`release` took no stop id, and `request_brake`, `braked` and `release` checked the mode in one critical
section and moved in a second one, so another thread could act in between. -/

namespace Split

/-- The first section: the mode the call goes on to request, if any. -/
def check (op : Op β) (s : State β) : Option Mode :=
  match op, s.mode with
  | .requestBrake, .normal => some .braking
  | .braked, .braking => some .braked
  | .release _, .braked | .release _, .estop => some .normal
  | _, _ => none

/-- `braked()` could raise in the control thread, if an e-stop got in between. -/
theorem braked_raises (l : Latch β) (s : State β) (hs : s.mode = .braking) :
    check .braked s = some .braked ∧
    goto .braked (step s (.latchEstop l)) = .error .illegalEdge := by
  simp [check, step, apply, goto, allowed, Except.map, hs]

/-- So could `request_brake()`. -/
theorem brake_raises (l : Latch β) (s : State β) (hs : s.mode = .normal) :
    check .requestBrake s = some .braking ∧
    goto .braking (step s (.latchEstop l)) = .error .illegalEdge := by
  simp [check, step, apply, goto, allowed, Except.map, hs]

/-- `release()` could clear an e-stop it had not seen... -/
theorem release_loses_estop (l : Latch β) (s : State β) (id : Nat) (hs : s.mode = .braked) :
    check (.release id) s = some .normal ∧
    (goto .normal (step s (.latchEstop l))).map (·.mode) = .ok .normal := by
  simp [check, step, apply, goto, allowed, Except.map, hs]

/-- `release()` as it would be with only the lock gap closed. -/
def lockedRelease (s : State β) : Except Err (State β) :=
  if s.mode = .normal then .ok s
  else if s.mode = .braking then .error .whileBraking
  else goto .normal s

/-- Closing the gap alone would not have helped: wherever the second section
succeeds, a fully locked `release()` does exactly the same. The id is the fix. -/
theorem lock_alone_is_no_fix (s s' : State β) (h : goto .normal s = .ok s') :
    lockedRelease s = .ok s' := by
  cases hm : s.mode <;> simp_all [lockedRelease, goto, allowed]

end Split
end ControlMode
