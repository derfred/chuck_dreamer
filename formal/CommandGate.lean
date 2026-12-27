/-!
# The command gate

Model of `CommandGate` in `src/chuck_dreamer/runtime/command_gate.py`, over
exact rationals: floating-point rounding is not covered, nor are infinite joint
limits. `ι` is the set of joints.

A command is what the policy, planner and workspace limiter made of it, so it is
arbitrary here; `none` stands for one that is not a finite number per joint.
These are statements about commands. Where the arm goes is up to the servos.
-/

namespace CommandGate

/-- One joint on one tick. `reach` is `v_max * dt`. -/
structure Joint where
  lower : Rat
  upper : Rat
  reach : Rat
  last  : Rat
  meas  : Rat

def Joint.lo (j : Joint) : Rat := max (min j.last j.meas - j.reach) j.lower
def Joint.hi (j : Joint) : Rat := min (max j.last j.meas + j.reach) j.upper

/-- `clip`, for one joint. -/
def Joint.clip (j : Joint) (q : Rat) : Rat := min (max q j.lo) j.hi

/-- What holds of every tick: the last command came out of the gate, or `to_limits`. -/
structure Joint.Ok (j : Joint) : Prop where
  reach : 0 ≤ j.reach
  lower : j.lower ≤ j.last
  upper : j.last ≤ j.upper

theorem clip_in_limits (j : Joint) (h : j.Ok) (q : Rat) :
    j.lower ≤ j.clip q ∧ j.clip q ≤ j.upper := by
  have := h.reach; have := h.lower; have := h.upper
  grind [Joint.clip, Joint.lo, Joint.hi]

theorem clip_speed (j : Joint) (h : j.Ok) (q : Rat) :
    min j.last j.meas - j.reach ≤ j.clip q ∧ j.clip q ≤ max j.last j.meas + j.reach := by
  have := h.reach; have := h.lower; have := h.upper
  grind [Joint.clip, Joint.lo, Joint.hi]

/-- Clipping never moves a command away from the arm, so it cannot undo the
bound on commands from a stale measurement. -/
theorem clip_not_further (j : Joint) (h : j.Ok) (q d : Rat) (hd : 0 ≤ d)
    (hl : j.lower ≤ j.meas) (hu : j.meas ≤ j.upper)
    (h1 : j.meas - d ≤ q) (h2 : q ≤ j.meas + d) :
    j.meas - d ≤ j.clip q ∧ j.clip q ≤ j.meas + d := by
  have := h.reach; have := h.lower; have := h.upper
  grind [Joint.clip, Joint.lo, Joint.hi]

/-- Holding the measured pose is always possible within the joint limits. -/
theorem clip_meas (j : Joint) (h : j.Ok) (hl : j.lower ≤ j.meas) (hu : j.meas ≤ j.upper) :
    j.clip j.meas = j.meas := by
  have := h.reach
  grind [Joint.clip, Joint.lo, Joint.hi]

/-! ## The whole gate -/

variable {ι : Type}

/-- `admit`. `ok` is the workspace limiter's verdict, about which nothing is assumed. -/
def admit (js : ι → Joint) (ok : (ι → Rat) → Bool) : Option (ι → Rat) → Option (ι → Rat)
  | none => none
  | some q =>
    let out  := fun i => (js i).clip (q i)
    let hold := fun i => (js i).clip (js i).meas
    if ok out then some out else if ok hold then some hold else none

theorem admit_cases {js : ι → Joint} {ok q out} (h : admit js ok q = some out) :
    ok out ∧ ∃ p : ι → Rat, ∀ i, out i = (js i).clip (p i) := by
  cases q with
  | none => simp [admit] at h
  | some q =>
    simp only [admit] at h
    split at h
    · next hk => cases h; exact ⟨hk, q, fun _ => rfl⟩
    · split at h
      · next hk => cases h; exact ⟨hk, _, fun _ => rfl⟩
      · cases h

/-- **Every command sent is within the joint limits.** -/
theorem in_limits {js : ι → Joint} {ok q out} (hj : ∀ i, (js i).Ok)
    (h : admit js ok q = some out) (i : ι) : (js i).lower ≤ out i ∧ out i ≤ (js i).upper := by
  obtain ⟨_, p, hp⟩ := admit_cases h
  rw [hp]; exact clip_in_limits _ (hj i) _

/-- **Every command sent is at most `v_max * dt` past both the last one and the arm.** -/
theorem speed {js : ι → Joint} {ok q out} (hj : ∀ i, (js i).Ok)
    (h : admit js ok q = some out) (i : ι) :
    min (js i).last (js i).meas - (js i).reach ≤ out i ∧
    out i ≤ max (js i).last (js i).meas + (js i).reach := by
  obtain ⟨_, p, hp⟩ := admit_cases h
  rw [hp]; exact clip_speed _ (hj i) _

/-- **Every command sent is one the workspace limiter accepts.** -/
theorem acceptable {js : ι → Joint} {ok q out} (h : admit js ok q = some out) : ok out :=
  (admit_cases h).1

theorem malformed_refused (js : ι → Joint) (ok : (ι → Rat) → Bool) : admit js ok none = none := rfl

/-- **It only refuses a well-formed command if the arm itself is out of its
joint limits.** `limit_no_further_out` accepts the measured pose by definition,
which is `hk`. -/
theorem refuses_only_outside_limits (js : ι → Joint) (ok : (ι → Rat) → Bool) (q : ι → Rat)
    (hj : ∀ i, (js i).Ok) (hm : ∀ i, (js i).lower ≤ (js i).meas ∧ (js i).meas ≤ (js i).upper)
    (hk : ok fun i => (js i).meas) : (admit js ok (some q)).isSome := by
  have : (fun i => (js i).clip (js i).meas) = fun i => (js i).meas :=
    funext fun i => clip_meas _ (hj i) (hm i).1 (hm i).2
  simp only [admit, this, hk]
  split <;> simp

/-- A command that already satisfies everything goes through unchanged. -/
theorem transparent (js : ι → Joint) (ok : (ι → Rat) → Bool) (q : ι → Rat)
    (hq : ∀ i, (js i).lo ≤ q i ∧ q i ≤ (js i).hi) (hk : ok q) : admit js ok (some q) = some q := by
  have : (fun i => (js i).clip (q i)) = q := funext fun i => by
    have := hq i; grind [Joint.clip]
  simp [admit, this, hk]

/-! ## Over a whole run -/

/-- What one tick brings, for one joint. -/
structure Tick where
  meas  : Rat
  reach : Rat
  /-- What the gate was asked for, or `none` if nothing was sent. -/
  want  : Option Rat

def next (lower upper : Rat) (last : Rat) (t : Tick) : Rat :=
  match t.want with
  | none   => last
  | some q => Joint.clip ⟨lower, upper, t.reach, last, t.meas⟩ q

def run (lower upper : Rat) (last : Rat) (ts : List Tick) : Rat := ts.foldl (next lower upper) last

def travel (ts : List Tick) : Rat := (ts.map (·.reach)).foldr (· + ·) 0

/-- **Commands stay in the joint limits for ever**, which discharges `Joint.Ok`. -/
theorem run_in_limits (lower upper : Rat) (ts : List Tick) (hr : ∀ t ∈ ts, 0 ≤ t.reach) :
    ∀ last, lower ≤ last → last ≤ upper →
      lower ≤ run lower upper last ts ∧ run lower upper last ts ≤ upper := by
  induction ts with
  | nil => intro last h1 h2; exact ⟨h1, h2⟩
  | cons t ts ih =>
    intro last h1 h2
    have h : lower ≤ next lower upper last t ∧ next lower upper last t ≤ upper := by
      unfold next; split
      · exact ⟨h1, h2⟩
      · exact clip_in_limits _ ⟨hr t List.mem_cons_self, h1, h2⟩ _
    exact ih (fun u hu => hr u (List.mem_cons_of_mem _ hu)) _ h.1 h.2

/-- **The speed limit over any stretch of time**: if the arm was never measured
beyond `m`, the command is at most `v_max * elapsed` beyond `m` or where it
started, whatever was asked for. (Downwards is the mirror image.) -/
theorem run_speed (lower upper m : Rat) (ts : List Tick)
    (hr : ∀ t ∈ ts, 0 ≤ t.reach) (hm : ∀ t ∈ ts, t.meas ≤ m) :
    ∀ last, lower ≤ last → last ≤ upper → run lower upper last ts ≤ max last m + travel ts := by
  induction ts with
  | nil => intro last _ _; simp [run, travel]; grind
  | cons t ts ih =>
    intro last h1 h2
    have r0 := hr t List.mem_cons_self
    have m0 := hm t List.mem_cons_self
    have h : lower ≤ next lower upper last t ∧ next lower upper last t ≤ upper ∧
        next lower upper last t ≤ max last m + t.reach := by
      unfold next; split
      · grind
      · next q _ =>
        have a := clip_in_limits ⟨lower, upper, t.reach, last, t.meas⟩ ⟨r0, h1, h2⟩ q
        have b := clip_speed ⟨lower, upper, t.reach, last, t.meas⟩ ⟨r0, h1, h2⟩ q
        simp only at a b
        grind
    have := ih (fun u hu => hr u (List.mem_cons_of_mem _ hu))
      (fun u hu => hm u (List.mem_cons_of_mem _ hu)) _ h.1 h.2.1
    have ht : travel (t :: ts) = t.reach + travel ts := rfl
    have hc : run lower upper last (t :: ts) = run lower upper (next lower upper last t) ts := rfl
    rw [ht, hc]
    grind

end CommandGate
