import Lean.Data.Json
import ControlMode
import ControlLoop
import CommandGate
import LiveStream
import Recording
import Workspace
import Trajectory
import ByteRange
import Eviction
/-!
Writes the tables that tie the models to the code: what each model does, one
JSON row per case. Tests replay them on the real implementation.

    lake env lean --run Table.lean ..      # the repository root
-/
open Lean (Json ToJson toJson)

def obj (fields : List (String × Json)) : Json := Json.mkObj fields

instance : ToJson Rat := ⟨fun r => .str s!"{r.num}/{r.den}"⟩

/-- Every state reachable from `s`. The state spaces are small and finite. -/
partial def reach {S E : Type} [BEq S] (step : S → E → S) (events : List E) (seen todo : List S) : List S :=
  match todo with
  | [] => seen
  | s :: todo =>
    if seen.contains s then reach step events seen todo
    else reach step events (seen ++ [s]) (todo ++ events.map (step s))

namespace ControlMode

def Mode.str : Mode → String
  | .normal => "normal" | .braking => "braking" | .braked => "braked" | .estop => "estop"

def State.json (s : State String) : Json := obj
  [("mode", s.mode.str), ("latch", toJson (s.latch.map fun l => [l.reason, l.payload])),
   ("entered", s.entered), ("stop_id", s.stopId)]

def Err.str : Err → String
  | .illegalEdge => "cannot go" | .whileBraking => "while braking" | .staleStop => "stale stop"

/-- Two stops have happened, so there is an older id to be stale about. A latch
only exists in ESTOP; a machine constructed in ESTOP has none. -/
def states : List (State String) :=
  [false, true].flatMap fun entered =>
    [(Mode.normal, none), (.braking, none), (.braked, none), (.estop, none),
     (.estop, some ⟨"old", "p"⟩)].map fun (mode, latch) => { mode, latch, entered, stopId := 2 }

def ops : List (String × Op String) :=
  [("latch_estop", .latchEstop ⟨"new", "q"⟩), ("update_latch", .updateLatch (· ++ "+")),
   ("request_brake", .requestBrake), ("braked", .braked),
   ("release 2", .release 2), ("release 1", .release 1), ("take", .take)]

def table : List Json := states.flatMap fun s => ops.map fun (name, op) =>
  let raises := match apply op s with
    | .ok _ => Json.null
    | .error e => e.str
  obj [("op", name), ("before", s.json), ("raises", raises), ("after", (step s op).json)]

end ControlMode

namespace ControlLoop

def coastTicks : Nat := 3

def Traj.json : Traj → Json
  | .hold => toJson [toJson "hold", 0]
  | .segment n => toJson [toJson "segment", toJson n]
  | .coast n => toJson [toJson "coast", toJson n]

def State.json (s : State) : Json := obj
  [("mode", s.machine.mode.str), ("entered", s.machine.entered), ("stop_id", s.machine.stopId),
   ("traj", s.traj.json), ("followed", toJson (s.followed.reverse.map (·.1.id))), ("moves", s.moves)]

/-- A linear congruential generator, so the table is the same every time. -/
def roll (seed : Nat) : Nat := (seed * 1103515245 + 12345) % 2 ^ 31

structure Gen where
  seed  : Nat
  state : State := {}

def draw (n : Nat) : StateM Gen Nat := modifyGet fun g => (g.seed / 2 ^ 12 % n, { g with seed := roll g.seed })

def fire (e : Event) : StateM Gen Unit := modify fun g => { g with state := step coastTicks g.state e }

/-- Something another thread does, or the clock moving on. -/
def other : StateM Gen Json := do
  let s := (← get).state
  match ← draw 12 with
  | 0 => fire .estop; return toJson ["estop"]
  | 1 => fire .brake; return toJson ["brake"]
  | 2 | 3 | 4 => fire (.release s.machine.stopId); return toJson [toJson "release", toJson s.machine.stopId]
  | 5 => fire (.release (s.machine.stopId - 1)); return toJson [toJson "release", toJson (s.machine.stopId - 1)]
  | 6 | 7 | 8 =>
    let a := { id := ← draw 40, created := s.clock - (← draw 4), usable := (← draw 8) != 0 }
    fire (.publish a)
    return toJson [toJson "publish", toJson a.id, toJson a.created, toJson a.usable]
  | _ => fire .tock; return toJson ["tock"]

def others : StateM Gen (List Json) := do (List.replicate (← draw 3) ()).mapM fun _ => other

def oneTick : StateM Gen Json := do
  let before ← others
  fire .take
  let taken ← others
  let left ← draw 4
  fire (.plan left)
  let planned ← others
  let (o, name) := match ← draw 12 with
    | 0 => (Outcome.refused, "refused") | 1 => (.failed, "failed") | _ => (.sent, "sent")
  fire (.write o)
  return obj [("before", toJson before), ("taken", toJson taken), ("left", left), ("planned", toJson planned),
    ("outcome", name), ("after", (← get).state.json)]

/-- Pseudo-random histories: the states are too many to list. -/
def table : List Json := (List.range 100).map fun seed =>
  toJson ((List.replicate 15 ()).mapM (fun _ => oneTick) |>.run' { seed := roll (seed + 1) } |> Id.run)

end ControlLoop

namespace CommandGate

def table : List Json :=
  [(0 : Rat), 1/8].flatMap fun reach => [(-1 : Rat), 0, 1].flatMap fun last =>
    [(-5/4 : Rat), 0, 7/8, 5/4].flatMap fun meas => [(-3/2 : Rat), 0, 2].flatMap fun wall =>
      [none, some (-2 : Rat), some (1/16), some 1].map fun q =>
        let js := fun _ : Unit => (⟨-1, 1, reach, last, meas⟩ : Joint)
        let out := admit js (fun p => decide (p () ≤ wall)) (q.map fun q _ => q)
        obj [("reach", toJson reach), ("last", toJson last), ("meas", toJson meas), ("wall", toJson wall),
             ("want", toJson q), ("sent", toJson (out.map (· ())))]

end CommandGate

namespace LiveStream

def Mode.str : Mode → String
  | .off => "off" | .starting => "starting" | .running => "running" | .stopping => "stopping"

def State.json (s : State) : Json := obj
  [("mode", s.mode.str), ("pipe", s.pipe), ("queued", s.queued), ("deadline", s.deadline), ("retry", s.retry)]

def events : List (String × Event) :=
  [("activate", .activate), ("deactivate", .deactivate), ("connected", .connected),
   ("connect_failed", .connectFailed), ("disconnected", .disconnected), ("exited", .exited),
   ("retry_due", .retryDue)]

def table : List Json := (reach step (events.map (·.2)) [] [{}]).flatMap fun s =>
  events.map fun (name, e) => obj [("event", name), ("before", s.json), ("after", (step s e).json)]

end LiveStream

namespace Recording

def Mode.str : Mode → String
  | .idle => "idle" | .starting => "starting" | .recording => "recording" | .stopping => "stopping"

def State.json (s : State) : Json := obj
  [("mode", s.mode.str), ("pipe", s.pipe), ("pending", s.pending), ("deadline", s.deadline)]

def events : List (String × Event) :=
  [("request", .request), ("start", .start), ("stop", .stop), ("segment", .segment),
   ("exited", .exited), ("failed", .failed)]

/-- The counters only grow; the table resets them, so states stay finite. -/
def stepReset (s : State) (e : Event) : State := { step s e with begun := 0, finalised := 0, abandoned := 0 }

/-- The worker only ever sees a `start` that `request_start` queued. -/
def table : List Json := (reach stepReset (events.map (·.2)) [] [{}]).flatMap fun s =>
  (events.filter fun (_, e) => e != .start || s.pending).map fun (name, e) =>
    obj [("event", name), ("before", s.json), ("after", (step s e).json),
         ("accepts", accepts s), ("finalises", (step s e).finalised != s.finalised)]

end Recording

namespace Workspace

def Wall.json (w : Wall) : Json := obj [("gap", toJson w.gap), ("move", toJson w.move), ("open", w.isOpen)]

/-- Far, in the ramp, at the inset line, past it, outside; each way and open. -/
def walls : List Wall :=
  [1, 5/64, 1/32, 1/64, -1/64].flatMap fun gap => [-1/8, 0, 3/64, 1/2].flatMap fun move =>
    [⟨gap, move, false⟩, ⟨gap, move, true⟩]

def table : List Json := [(0 : Rat), 1/64].flatMap fun inset => walls.flatMap fun w =>
  [[w], [w, ⟨3/64, 1/16, false⟩], [⟨1/8, 1/4, false⟩, w]].map fun ws =>
    obj [("margin", toJson (1/16 : Rat)), ("inset", toJson inset),
         ("walls", toJson (ws.map Wall.json)), ("scale", toJson (scale (1/16) inset ws))]

end Workspace

namespace Trajectory

def cases : List (Rat × Rat × Rat × Rat × Rat) :=
  [0, 1/2].flatMap fun q0 => [0, -3/4].flatMap fun w0 => [0, 5/8].flatMap fun z0 =>
    [q0, 7/4].flatMap fun q1 => [0, 3/8].map fun w1 => (q0, w0, z0, q1, w1)

def table : List Json := cases.map fun (q0, w0, z0, q1, w1) =>
  let c := coeffs q0 w0 z0 q1 w1
  obj [("args", toJson [q0, w0, z0, q1, w1]), ("coeffs", toJson [c.c0, c.c1, c.c2, c.c3, c.c4, c.c5]),
       ("at_quarter", toJson [c.pos (1/4), c.vel (1/4), c.acc (1/4)])]

end Trajectory

namespace ByteRange

def specs : List (String × Spec) :=
  let ns : List Nat := [0, 1, 4, 5, 6]
  (ns.map fun n => (s!"bytes=-{n}", .suffix n)) ++ (ns.map fun n => (s!"bytes={n}-", .from n)) ++
    ns.flatMap fun a => ns.map fun b => (s!"bytes={a}-{b}", .span a b)

def table : List Json := [(0 : Int), 1, 5].flatMap fun total => specs.map fun (header, spec) =>
  obj [("header", header), ("total", total),
       ("range", toJson ((resolve spec total).map fun r => [r.first, r.last]))]

end ByteRange

namespace Eviction

def buffers : Nat → List (List Episode)
  | 0 => [[]]
  | n + 1 => buffers n ++ ((buffers n).filter (·.length = n)).flatMap fun es =>
      [⟨2, false⟩, ⟨3, true⟩, ⟨5, false⟩].map (es ++ [·])

def Episode.json (e : Episode) : Json := toJson (e.steps, e.protect)

def table : List Json := [3, 6].flatMap fun cap => (buffers 4).map fun es =>
  obj [("cap", (cap : Nat)), ("before", toJson (es.map Episode.json)), ("after", toJson ((evict cap es).map Episode.json))]

end Eviction

def main (args : List String) : IO Unit := do
  let [root] := args | throw (IO.userError "usage: lake env lean --run Table.lean <repository root>")
  let write (path : String) (rows : List Json) :=
    IO.FS.writeFile (System.FilePath.mk root / path) ("[\n" ++ ",\n".intercalate (rows.map (·.compress)) ++ "\n]\n")
  write "tests/runtime/control_mode_table.json" ControlMode.table
  write "tests/runtime/control_loop_table.json" ControlLoop.table
  write "tests/runtime/command_gate_table.json" CommandGate.table
  write "tests/runtime/workspace_table.json" Workspace.table
  write "tests/runtime/trajectory_table.json" Trajectory.table
  write "tests/training/eviction_table.json" Eviction.table
  write "src/fessel/pi/video/tests/live_stream_table.json" LiveStream.table
  write "src/fessel/pi/video/tests/recording_table.json" Recording.table
  write "src/fessel/webui/internal/storage/testdata/byte_range_table.json" ByteRange.table
