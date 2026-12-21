"""A simulated SO-101 follower that the runtime cannot tell from the real one.

The point of this module is *where* the simulation sits. ``MujocoBackend`` and
``FakeBackend`` replace the whole backend, so the code that actually drives the
real arm — :class:`~chuck_dreamer.runtime.feetech_backend.FeetechBackend`'s
budgeted block reads, its self-calibrating cost estimates, its count/degree/
radian conversions and its fault handling — never runs against them. Timing
bugs live exactly there.

:class:`SimSO101Backend` instead *is* a ``FeetechBackend``; it only swaps the
lerobot ``SO101Follower`` underneath it (via ``_make_follower``) for
:class:`SimSO101Follower`, which emulates lerobot's follower and Feetech bus
surface down to the register bytes:

* **The bus.** Every transaction costs real wall-clock time: USB-serial
  turnaround, bytes on the wire at the configured baud rate, jitter, optional
  latency spikes and unanswered reads (:class:`BusTiming`). The bus is
  half-duplex — a read waits for a write still on the wire. Registers are
  served as little-endian bytes with the STS sign-magnitude encodings, and
  decoded/normalised with the same formulas lerobot uses (including its
  ``int()`` truncation when turning a goal into counts).

* **The servos.** An *ideal* arm: no gravity, no load, no compliance, no
  tracking error. Each STS3215 follows the time-optimal trapezoidal profile
  its position mode generates from the goal register (bounded speed and
  acceleration, :class:`ServoDynamics`), integrated in closed form so the
  state is exact at any instant. What the runtime sees is still what a real
  servo reports: a 12-bit integer encoder, positions latched when the read
  instruction *arrives* (not when the call starts), goals applied when the
  write *lands*.

So ``q_age``, ``read_s``, cost estimates, budget starvation, slow-block
deferral, overruns and command-to-motion latency all behave as on hardware,
while the plant itself is perfectly predictable — which is what you want when
the thing under test is the timing and control logic, not the arm.

Select it with ``runtime.backend.target:
chuck_dreamer.runtime.sim_so101:SimSO101Backend`` (or ``--backend sim``).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, ClassVar, Mapping, Protocol

import numpy as np

from .feetech_backend import FeetechBackend
from .recording import EpisodeOutput, resolve_name
from .teleop import _LEADER_MOTORS, follower_qpos_to_action

logger = logging.getLogger(__name__)

# -- STS3215 constants (lerobot.motors.feetech.tables) ------------------------

_RESOLUTION = 4096
_MAX_RES    = _RESOLUTION - 1                       # lerobot normalises by 4095
_MAX_COUNT  = _RESOLUTION - 1

# name -> (addr, width) for the registers this simulator serves.
_REGISTERS: dict[str, tuple[int, int]] = {
  "Torque_Enable":       (40, 1),
  "Acceleration":        (41, 1),
  "Goal_Position":       (42, 2),
  "Goal_Velocity":       (46, 2),
  "Present_Position":    (56, 2),
  "Present_Velocity":    (58, 2),
  "Present_Load":        (60, 2),
  "Present_Voltage":     (62, 1),
  "Present_Temperature": (63, 1),
  "Moving":              (66, 1),
  "Present_Current":     (69, 2),
}

# Sign-magnitude sign bits (STS_SMS_SERIES_ENCODINGS_TABLE).
_SIGN_BITS: dict[str, int] = {
  "Present_Load":     10,
  "Goal_Position":    15,
  "Goal_Velocity":    15,
  "Present_Position": 15,
  "Present_Velocity": 15,
}

# Registers lerobot's sync_read/sync_write (un)normalise.
_NORMALIZED = frozenset({"Present_Position", "Goal_Position"})

_LOAD_FULL_SCALE = 1000                             # 0.1 % per count
_CURR_PER_CNT    = 0.0065                           # 6.5 mA per count

_STATUS_OK       = 0                               # no alarm bits in the status packet

_BYTE_TIME_BITS  = 10                               # 8N1: start + 8 data + stop


def _encode_sign_magnitude(value: int, sign_bit: int) -> int:
  magnitude = min(abs(int(value)), (1 << sign_bit) - 1)
  return ((1 if value < 0 else 0) << sign_bit) | magnitude


def _decode_sign_magnitude(encoded: int, sign_bit: int) -> int:
  magnitude = encoded & ((1 << sign_bit) - 1)
  return -magnitude if (encoded >> sign_bit) & 1 else magnitude


# -- configuration ------------------------------------------------------------


def _coerce(cls, value):
  """Build a frozen config dataclass from ``None`` / a mapping / an instance."""
  if value is None:
    return cls()
  if isinstance(value, cls):
    return value
  if isinstance(value, Mapping):
    known   = {f.name for f in fields(cls)}
    unknown = set(value) - known
    if unknown:
      raise ValueError(f"unknown {cls.__name__} field(s) {sorted(unknown)}; expected a subset of {sorted(known)}")
    return replace(cls(), **{k: (float(v) if isinstance(getattr(cls(), k), float) else v) for k, v in value.items()})
  raise TypeError(f"{cls.__name__} must be a mapping or {cls.__name__}, got {type(value)}")


@dataclass(frozen=True)
class BusTiming:
  """What a transaction on the simulated servo bus costs, in seconds.

  A sync-read of ``N`` servos and ``L`` bytes each costs::

      usb_latency_s                       (host -> adapter -> host turnaround)
    + (8 + N) bytes             on the wire   (instruction packet)
    + N * (6 + L) bytes         on the wire   (one status packet per servo)
    + N * return_delay_s                     (servo response delay)
    + Exp(jitter_s) [+ spike_s with probability spike_prob]

  and with probability ``error_prob`` goes unanswered for ``timeout_s``: a raw
  read then raises rustypot's ``RuntimeError``, a ``sync_read`` lerobot's
  ``ConnectionError``. A sync-write is
  fire-and-forget: the caller blocks for ``write_call_s``, and the goal lands
  ``usb_latency_s / 2`` plus its wire time later.

  The defaults approximate a CH343 adapter at lerobot's 1 Mbaud with
  ``Return_Delay_Time = 0``: ~2.5 ms for the position+diagnostics block of six
  servos. Measure your own adapter and set these to match it.
  """

  baudrate:       float = 1_000_000.0
  usb_latency_s:  float = 0.0015
  return_delay_s: float = 0.000002
  jitter_s:       float = 0.0002
  spike_prob:     float = 0.0
  spike_s:        float = 0.005
  error_prob:     float = 0.0
  timeout_s:      float = 0.010
  write_call_s:   float = 0.0001

  def __post_init__(self) -> None:
    if self.baudrate <= 0:
      raise ValueError("BusTiming.baudrate must be positive")
    for name in ("usb_latency_s", "return_delay_s", "jitter_s", "spike_s", "timeout_s", "write_call_s"):
      if getattr(self, name) < 0:
        raise ValueError(f"BusTiming.{name} must be non-negative")
    for name in ("spike_prob", "error_prob"):
      if not 0.0 <= getattr(self, name) <= 1.0:
        raise ValueError(f"BusTiming.{name} must be in [0, 1]")

  def wire_s(self, n_bytes: int) -> float:
    return n_bytes * _BYTE_TIME_BITS / self.baudrate


@dataclass(frozen=True)
class ServoDynamics:
  """The ideal STS3215: a time-optimal trapezoidal profile, nothing else.

  ``max_speed`` / ``acceleration`` are in encoder steps (4096 per turn) per
  second and per second squared. The defaults are the servo's no-load speed
  (~0.22 s / 60 deg, ~3000 steps/s ~ 4.6 rad/s) and the ``Acceleration = 254``
  lerobot configures (unit 100 steps/s^2, ~39 rad/s^2).

  There is no gravity or payload, so the only load the servos report is what
  it takes to accelerate the arm: ``load_at_max_accel`` is the normalised load
  (``[0, 1]``) while accelerating at the limit, and current scales from it up
  to ``stall_current_a``. Voltage and temperature are constants — set them to
  exercise the backend's health thresholds.
  """

  max_speed:         float = 3000.0
  acceleration:      float = 25400.0
  load_at_max_accel: float = 0.15
  stall_current_a:   float = 2.7
  voltage_v:         float = 12.0
  temperature_c:     float = 30.0

  def __post_init__(self) -> None:
    if self.max_speed <= 0 or self.acceleration <= 0:
      raise ValueError("ServoDynamics.max_speed and .acceleration must be positive")
    if not 0.0 <= self.load_at_max_accel <= 1.0:
      raise ValueError("ServoDynamics.load_at_max_accel must be in [0, 1]")


# -- clock --------------------------------------------------------------------


class SimClock(Protocol):
  """Time source for the simulation; ``time.monotonic`` based by default."""

  def now(self) -> float: ...

  def sleep_until(self, deadline: float) -> None: ...


class RealClock:
  """Wall-clock time, on the same ``time.monotonic`` base the runtime uses.

  ``sleep_until`` sleeps coarsely and spins the last fraction of a
  millisecond: transaction costs are a few milliseconds, and a plain
  ``time.sleep`` can overshoot by about that much.
  """

  _SPIN_S = 0.0003

  def now(self) -> float:
    return time.monotonic()

  def sleep_until(self, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > self._SPIN_S:
      time.sleep(remaining - self._SPIN_S)
    while time.monotonic() < deadline:
      pass


# -- the plant ----------------------------------------------------------------


class _Servo:
  """One ideal servo in position mode, advanced in closed form.

  The goal is tracked with the time-optimal bang-coast-bang profile under
  ``|v| <= V`` and ``|a| <= A``. Between events the motion is piecewise
  constant-acceleration, so :meth:`advance` walks those phases exactly instead
  of integrating: no step size, no drift, and cheap enough to evaluate inside
  every simulated transaction.
  """

  __slots__ = ("A", "V", "acc", "goal", "pos", "vel")

  _EPS = 1e-6                               # encoder steps (and steps/s)

  def __init__(self, pos: float, *, V: float, A: float) -> None:
    self.pos  = float(pos)
    self.vel  = 0.0
    self.acc  = 0.0
    self.goal = float(pos)
    self.V    = float(V)
    self.A    = float(A)

  def _phase(self) -> tuple[float, float]:
    """``(acceleration, max_duration)`` of the motion phase starting now."""
    d, v, A, V = self.goal - self.pos, self.vel, self.A, self.V
    if abs(d) <= self._EPS and abs(v) <= self._EPS:
      return 0.0, math.inf                                 # holding
    s = 1.0 if d > 0 else -1.0 if d < 0 else (-1.0 if v > 0 else 1.0)
    if v * s < -self._EPS or abs(v) > V + self._EPS:
      # Moving away from the goal (or too fast): brake to standstill first.
      return (-1.0 if v > 0 else 1.0) * A, abs(v) / A
    speed = abs(v)
    if speed * speed / (2 * A) >= abs(d) - self._EPS:
      # At (or past) the braking point: decelerate to rest; this lands on the
      # goal exactly, or overshoots it and the next phase comes back.
      return -s * A, speed / A
    if speed < V - self._EPS:
      # Accelerate until cruise speed or the switch point of a triangle.
      v_peak = math.sqrt(A * abs(d) + 0.5 * speed * speed)
      return s * A, (min(v_peak, V) - speed) / A
    # Cruise until the braking point.
    return 0.0, (abs(d) - V * V / (2 * A)) / V

  def advance(self, dt: float) -> None:
    # A goal change needs at most four phases (brake, accelerate, cruise,
    # decelerate); the margin absorbs float residue at phase boundaries.
    for _ in range(16):
      if abs(self.goal - self.pos) <= self._EPS and abs(self.vel) <= self._EPS:
        self.pos, self.vel, self.acc = self.goal, 0.0, 0.0
        return
      if dt <= 0:
        return
      a, span   = self._phase()
      h         = min(dt, max(span, 0.0))
      self.pos += self.vel * h + 0.5 * a * h * h
      self.vel += a * h
      self.acc  = a
      dt       -= h

  @property
  def at_rest(self) -> bool:
    return self.pos == self.goal and self.vel == 0.0

  def copy(self) -> _Servo:
    twin = _Servo(self.pos, V=self.V, A=self.A)
    twin.vel, twin.acc, twin.goal = self.vel, self.acc, self.goal
    return twin


# How long the simulated arm keeps the history its ground-truth trace is
# rebuilt from (see IdealArm / SimFeetechBus): about 150 MB an hour at 50 Hz.
DEFAULT_TRACE_WINDOW_S = 3600.0


class IdealArm:
  """Six ideal servos on a shared clock, with goals that land in the future.

  Positions are float encoder steps; ``set_goal`` takes the integer goal
  counts the bus delivered and the instant they arrive at the servos. The arm
  is advanced lazily to whatever time a transaction samples it at.
  """

  def __init__(
    self,
    start_steps: np.ndarray,
    dyn: ServoDynamics,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    t0: float,
    trace_window_s: float = DEFAULT_TRACE_WINDOW_S,
  ) -> None:
    self.dyn     = dyn
    self._lower  = np.asarray(lower, dtype=np.float64)
    self._upper  = np.asarray(upper, dtype=np.float64)
    start        = np.clip(np.asarray(start_steps, dtype=np.float64), self._lower, self._upper)
    self.servos  = [_Servo(p, V=dyn.max_speed, A=dyn.acceleration) for p in start]
    self._t      = float(t0)
    self._queue: list[tuple[float, np.ndarray]] = []
    self._lock   = threading.Lock()
    # Everything the motion depends on: the exact servo state at `replay_t0`
    # and every goal latched since, with the instant it landed. That is enough
    # to recompute the exact state at any later time (see replay()). Only the
    # last `trace_window_s` seconds are kept: older goals are folded into the
    # base state, which the closed-form servos advance exactly. A window of 0
    # keeps no history at all (and replay() is unavailable).
    self.t0             = float(t0)
    self.start          = start.copy()
    self.trace_window_s = float(trace_window_s)
    if self.trace_window_s < 0:
      raise ValueError(f"trace_window_s must be >= 0; got {trace_window_s}")
    self.replay_t0      = float(t0)
    self._base          = [s.copy() for s in self.servos]
    self.goal_log: deque[tuple[float, np.ndarray]] = deque()

  @property
  def t(self) -> float:
    return self._t

  def set_goal(self, goal_steps: np.ndarray, t_arrive: float) -> None:
    """Latch ``goal_steps`` into the servos at ``t_arrive`` (clamped to limits)."""
    goal = np.clip(np.asarray(goal_steps, dtype=np.float64), self._lower, self._upper)
    with self._lock:
      event = (max(float(t_arrive), self._t), goal)
      self._queue.append(event)
      self._queue.sort(key=lambda e: e[0])
      if self.trace_window_s > 0:
        self.goal_log.append(event)
        self._trim_locked(event[0] - self.trace_window_s)

  def _trim_locked(self, cutoff: float) -> None:
    """Fold goals that landed before ``cutoff`` into the replay base state."""
    if cutoff <= self.replay_t0:
      return
    while self.goal_log and self.goal_log[0][0] <= cutoff:
      t_goal, goal = self.goal_log.popleft()
      self._advance_base(t_goal)
      for servo, g in zip(self._base, goal):
        servo.goal = float(g)
    self._advance_base(cutoff)

  def _advance_base(self, t: float) -> None:
    if t > self.replay_t0:
      for servo in self._base:
        servo.advance(t - self.replay_t0)
      self.replay_t0 = t

  def advance(self, t: float) -> None:
    with self._lock:
      self._advance_locked(float(t))

  def _advance_locked(self, t: float) -> None:
    while self._queue and self._queue[0][0] <= t:
      t_goal, goal = self._queue.pop(0)
      self._step_locked(t_goal)
      for servo, g in zip(self.servos, goal):
        servo.goal = float(g)
    self._step_locked(t)

  def _step_locked(self, t: float) -> None:
    dt = t - self._t
    if dt <= 0:
      return
    for servo in self.servos:
      servo.advance(dt)
    self._t = t

  def replay(self, times: np.ndarray) -> dict[str, np.ndarray]:
    """The exact servo state at each of ``times`` (ascending), from the goal log.

    Re-runs the closed-form motion from the kept base state (at
    :attr:`replay_t0`) on a fresh set of servos, so it does not disturb the live arm and can be called during or
    after an episode. Returns ``(len(times), n)`` arrays of ``pos``/``vel``/
    ``acc``/``goal`` in encoder steps (and steps/s, steps/s^2).
    """
    times = np.asarray(times, dtype=np.float64)
    if np.any(np.diff(times) < 0):
      raise ValueError("replay times must be ascending")
    if self.trace_window_s == 0:
      raise RuntimeError("replay needs the goal history, which trace_window_s=0 does not keep")
    with self._lock:
      events = sorted(self.goal_log, key=lambda e: e[0])
      servos = [s.copy() for s in self._base]
      t_now  = self.replay_t0
    if times.size and times[0] < t_now - 1e-9:
      raise ValueError(f"replay from {times[0]:.6f} is before the kept window (starts {t_now:.6f})")
    out    = {k: np.empty((times.size, len(servos))) for k in ("pos", "vel", "acc", "goal")}
    k      = 0

    def step_to(t: float) -> None:
      nonlocal t_now
      if t > t_now:
        for servo in servos:
          servo.advance(t - t_now)
        t_now = t

    for i, t in enumerate(times):
      while k < len(events) and events[k][0] <= t:
        step_to(events[k][0])
        for servo, g in zip(servos, events[k][1]):
          servo.goal = float(g)
        k += 1
      step_to(float(t))
      for key in out:
        out[key][i] = [getattr(sv, key) for sv in servos]
    return out

  def sample(self, t: float) -> dict[str, np.ndarray]:
    """Advance to ``t`` and return the servo state, still in physical units."""
    with self._lock:
      self._advance_locked(float(t))
      return {
        "pos":  np.array([s.pos for s in self.servos]),
        "vel":  np.array([s.vel for s in self.servos]),
        "acc":  np.array([s.acc for s in self.servos]),
        "goal": np.array([s.goal for s in self.servos]),
      }


# -- lerobot bus / follower surface -------------------------------------------


def _normalize_value(cal: _Calibration, mode: str, val: float) -> float:
  """Raw counts -> lerobot units (``MotorsBus._normalize``, one value)."""
  lo, hi  = cal.range_min, cal.range_max
  bounded = min(hi, max(lo, val))
  if mode == "range_m100_100":
    norm = ((bounded - lo) / (hi - lo)) * 200 - 100
    return -norm if cal.drive_mode else norm
  if mode == "range_0_100":
    norm = ((bounded - lo) / (hi - lo)) * 100
    return 100 - norm if cal.drive_mode else norm
  return (val - (lo + hi) / 2) * 360 / _MAX_RES


def _unnormalize_value(cal: _Calibration, mode: str, val: float) -> float:
  """lerobot units -> counts (``MotorsBus._unnormalize`` before its ``int()``)."""
  lo, hi = cal.range_min, cal.range_max
  if mode == "range_m100_100":
    val = -val if cal.drive_mode else val
    return ((min(100.0, max(-100.0, val)) + 100) / 200) * (hi - lo) + lo
  if mode == "range_0_100":
    val = 100 - val if cal.drive_mode else val
    return (min(100.0, max(0.0, val)) / 100) * (hi - lo) + lo
  return val * _MAX_RES / 360 + (lo + hi) / 2


def _norm_modes(use_degrees: bool) -> dict[str, str]:
  body = "degrees" if use_degrees else "range_m100_100"
  return {m: ("range_0_100" if m == "gripper" else body) for m in _LEADER_MOTORS}


@dataclass(frozen=True)
class _Motor:
  id:        int
  model:     str
  norm_mode: str                              # "degrees" | "range_m100_100" | "range_0_100"


@dataclass(frozen=True)
class _Calibration:
  id:            int
  drive_mode:    int
  homing_offset: int
  range_min:     int
  range_max:     int


class _SimRawBus:
  """The slice of rustypot's ``Bus`` (lerobot's ``bus._connected_bus``) in use.

  ``sync_read_raw_with_error`` answers like rustypot's: per motor, in the
  order asked, the span's raw bytes and the status packet's error byte. A bus
  that does not answer raises ``RuntimeError`` after ``1 + retries`` attempts.
  """

  def __init__(self, bus: SimFeetechBus) -> None:
    self._bus = bus

  def sync_read_raw_with_error(
    self, ids: list[int], addr: int, length: int, retries: int = 0,
  ) -> list[tuple[list[int], int]]:
    data = self._bus._raw_read(addr, length, list(ids), retries)
    if data is None:
      raise RuntimeError(f"sync read @{addr}+{length} from {list(ids)}: no status packet (simulated)")
    return [(list(data[id_]), _STATUS_OK) for id_ in ids]


def _sts3215_definition() -> Any:
  """rustypot's STS3215 servo definition: the real register table, no port."""
  import rustypot

  found = rustypot.find_model("sts3215")
  if found is None:
    raise RuntimeError("rustypot has no STS3215 definition")
  return found[1]


class SimFeetechBus:
  """The slice of lerobot's ``SerialMotorsBus`` (Feetech) that the runtime touches.

  Transactions are serialised on an internal lock and paced on ``clock``;
  ``stats`` counts them so tests and benchmarks can see what the backend spent.
  """

  def __init__(
    self,
    arm: IdealArm,
    calibration: dict[str, _Calibration],
    *,
    use_degrees: bool,
    timing: BusTiming,
    clock: SimClock,
    rng: np.random.Generator,
    trace_window_s: float = DEFAULT_TRACE_WINDOW_S,
  ) -> None:
    modes             = _norm_modes(use_degrees)
    self.motors       = {m: _Motor(i + 1, "sts3215", modes[m]) for i, m in enumerate(_LEADER_MOTORS)}
    self.calibration  = calibration
    definition        = _sts3215_definition()
    self._definitions = {m.id: definition for m in self.motors.values()}
    self.timing       = timing
    self.arm          = arm
    self._clock       = clock
    self._rng         = rng
    self._lock        = threading.Lock()
    self._bus_free_at = -math.inf
    self.is_connected = False
    self.torque       = True
    # The Goal_Position register as last written (a partial write keeps the
    # other servos' goals, which may still be in flight).
    self._goal_reg    = np.array([s.goal for s in arm.servos])
    self.stats        = {"reads": 0, "writes": 0, "errors": 0, "read_s": 0.0}
    # Per-transaction trace, for after-the-fact analysis (see sim_trace.py),
    # over the last `trace_window_s` seconds (0: none):
    #   reads:  (t_start, t_sample, t_end, addr, present position counts)
    #   writes: (t_call, t_arrive, goal counts as written)
    #   errors: (t_start, t_end, addr)
    self.trace_window_s = float(trace_window_s)
    self.read_log: deque[tuple[float, float, float, int, np.ndarray]] = deque()
    self.write_log: deque[tuple[float, float, np.ndarray]]            = deque()
    self.error_log: deque[tuple[float, float, int]]                   = deque()

  def _log(self, log: deque, entry: tuple) -> None:
    """Keep ``entry`` (first field: its time) and drop what left the window."""
    if self.trace_window_s <= 0:
      return
    log.append(entry)
    cutoff = entry[0] - self.trace_window_s
    while log and log[0][0] < cutoff:
      log.popleft()

  # -- id / name -------------------------------------------------------------

  def _id_to_name(self, id_: int) -> str:
    return _LEADER_MOTORS[id_ - 1]

  def _name_to_reg(self, data_name: str) -> tuple[int, int]:
    if data_name not in _REGISTERS:
      raise KeyError(f"simulated bus does not serve register {data_name!r}")
    return _REGISTERS[data_name]

  # -- encoding / normalisation (lerobot semantics) ---------------------------

  def _encode_sign(self, data_name: str, ids_values: dict[int, int]) -> dict[int, int]:
    bit = _SIGN_BITS.get(data_name)
    if bit is not None:
      for id_ in ids_values:
        ids_values[id_] = _encode_sign_magnitude(ids_values[id_], bit)
    return ids_values

  def _decode_signs(self, data_name: str, ids_values: dict[int, int]) -> dict[int, int]:
    bit = _SIGN_BITS.get(data_name)
    if bit is not None:
      for id_ in ids_values:
        ids_values[id_] = _decode_sign_magnitude(ids_values[id_], bit)
    return ids_values

  def _normalize(self, ids_values: dict[int, int]) -> dict[int, float]:
    return {id_: self._normalize_one(id_, float(v)) for id_, v in ids_values.items()}

  def _normalize_one(self, id_: int, val: float) -> float:
    name = self._id_to_name(id_)
    return _normalize_value(self.calibration[name], self.motors[name].norm_mode, val)

  def _unnormalize(self, ids_values: dict[int, float]) -> dict[int, int]:
    # int(), not round(): lerobot truncates, and so must we — it is a real,
    # systematic sub-count bias in every goal the runtime sends.
    return {id_: int(self._unnormalize_exact(id_, float(v))) for id_, v in ids_values.items()}

  def _unnormalize_exact(self, id_: int, val: float) -> float:
    name = self._id_to_name(id_)
    return _unnormalize_value(self.calibration[name], self.motors[name].norm_mode, val)

  # -- register file ----------------------------------------------------------

  def _register_values(self, t: float) -> list[dict[str, int]]:
    """Raw (encoded) register contents of every servo at instant ``t``."""
    s, dyn = self.arm.sample(t), self.arm.dyn
    out    = []
    for i in range(len(_LEADER_MOTORS)):
      load = float(np.clip(s["acc"][i] / dyn.acceleration * dyn.load_at_max_accel, -1.0, 1.0))
      raw  = {
        "Torque_Enable":       int(self.torque),
        "Acceleration":        min(254, int(round(dyn.acceleration / 100))),
        "Goal_Position":       int(round(s["goal"][i])),
        "Goal_Velocity":       0,
        "Present_Position":    int(np.clip(round(s["pos"][i]), 0, _MAX_COUNT)),
        "Present_Velocity":    int(round(s["vel"][i])),
        "Present_Load":        int(round(load * _LOAD_FULL_SCALE)),
        "Present_Voltage":     int(round(dyn.voltage_v * 10)),
        "Present_Temperature": int(round(dyn.temperature_c)),
        "Moving":              int(s["vel"][i] != 0.0 or s["pos"][i] != s["goal"][i]),
        "Present_Current":     int(round(abs(load) * dyn.stall_current_a / _CURR_PER_CNT)),
      }
      out.append({k: (_encode_sign_magnitude(v, _SIGN_BITS[k]) if k in _SIGN_BITS else v) for k, v in raw.items()})
    return out

  def _span_bytes(self, regs: dict[str, int], addr: int, length: int) -> bytes:
    buf = bytearray(length)
    for name, (r_addr, width) in _REGISTERS.items():
      for b in range(width):
        off = r_addr + b - addr
        if 0 <= off < length:
          buf[off] = (regs[name] >> (8 * b)) & 0xFF
    return bytes(buf)

  # -- transactions -----------------------------------------------------------

  def _require_connected(self) -> None:
    if not self.is_connected:
      raise ConnectionError("simulated SO-101 bus is not connected")

  def _jitter(self) -> float:
    t = self.timing
    j = float(self._rng.exponential(t.jitter_s)) if t.jitter_s > 0 else 0.0
    if t.spike_prob > 0 and self._rng.random() < t.spike_prob:
      j += t.spike_s
    return j

  @property
  def _connected_bus(self) -> _SimRawBus:
    """The open raw bus, as lerobot's ``SerialMotorsBus._connected_bus``."""
    self._require_connected()
    return _SimRawBus(self)

  def _raw_read(self, addr: int, length: int, ids: list[int], retries: int = 0) -> dict[int, bytes] | None:
    """One sync-read transaction per attempt, paced in real time.

    Returns each motor's span bytes, or ``None`` if every attempt failed.
    """
    for _ in range(1 + int(retries)):
      data = self._read_once(addr, length, ids)
      if data is not None:
        return data
    return None

  def _read_once(self, addr: int, length: int, ids: list[int]) -> dict[int, bytes] | None:
    t, n = self.timing, len(ids)
    with self._lock:
      t_start = max(self._clock.now(), self._bus_free_at)
      self._clock.sleep_until(t_start)
      if t.error_prob > 0 and self._rng.random() < t.error_prob:
        t_end = t_start + t.timeout_s
        self._clock.sleep_until(t_end)
        self._bus_free_at = t_end
        self.stats["errors"] += 1
        self.stats["read_s"] += t_end - t_start
        self._log(self.error_log, (t_start, t_end, addr))
        return None
      # The servos latch their registers when the instruction reaches them.
      t_sample = t_start + t.usb_latency_s / 2 + t.wire_s(8 + n)
      t_end    = (t_sample + t.wire_s(n * (6 + length)) + n * t.return_delay_s
                  + t.usb_latency_s / 2 + self._jitter())
      self._clock.sleep_until(t_sample)
      regs = self._register_values(t_sample)
      data = {id_: self._span_bytes(regs[id_ - 1], addr, length) for id_ in ids}
      self._clock.sleep_until(t_end)
      self._bus_free_at     = t_end
      self.stats["reads"]  += 1
      self.stats["read_s"] += t_end - t_start
      present = np.array([regs[id_ - 1]["Present_Position"] for id_ in ids], dtype=np.float64)
      self._log(self.read_log, (t_start, t_sample, t_end, addr, present))
      return data

  def sync_read(self, data_name: str, motors=None, *, normalize: bool = True, num_retry: int = 0) -> dict[str, float]:
    names        = list(self.motors) if motors is None else ([motors] if isinstance(motors, str) else list(motors))
    ids          = [self.motors[m].id for m in names]
    addr, length = self._name_to_reg(data_name)
    self._require_connected()
    data         = self._raw_read(addr, length, ids, num_retry)
    if data is None:
      # lerobot 0.7 turns rustypot's transport error into a ConnectionError.
      raise ConnectionError(
        f"Failed to sync read '{data_name}' from motor IDs {ids} after {num_retry + 1} tries. (simulated)")
    raw          = {id_: int.from_bytes(data[id_], "little") for id_ in ids}
    vals: dict[int, Any] = self._decode_signs(data_name, raw)
    if normalize and data_name in _NORMALIZED:
      vals = self._normalize(vals)
    return {self._id_to_name(i): v for i, v in vals.items()}

  def sync_write(self, data_name: str, values: dict[str, float], *, normalize: bool = True, num_retry: int = 0) -> None:
    """Fire-and-forget write; only ``Goal_Position`` moves the arm."""
    del num_retry
    self._require_connected()
    addr, length = self._name_to_reg(data_name)
    del addr
    ids_values   = {self.motors[m].id: v for m, v in values.items()}
    counts       = self._unnormalize(ids_values) if normalize and data_name in _NORMALIZED else {i: int(v) for i, v in ids_values.items()}
    t            = self.timing
    with self._lock:
      t_call   = self._clock.now()
      t_start  = max(t_call, self._bus_free_at)
      t_arrive = t_start + t.usb_latency_s / 2 + t.wire_s(8 + len(counts) * (1 + length))
      if data_name == "Goal_Position" and self.torque:
        for id_, c in counts.items():
          self._goal_reg[id_ - 1] = c
        self.arm.set_goal(self._goal_reg.copy(), t_arrive)
        self._log(self.write_log, (t_call, t_arrive, self._goal_reg.copy()))
      self._bus_free_at     = t_arrive
      self.stats["writes"] += 1
      self._clock.sleep_until(self._clock.now() + t.write_call_s)

  # -- lifecycle --------------------------------------------------------------

  def connect(self) -> None:
    self.is_connected = True

  def disconnect(self, disable_torque: bool = True) -> None:
    if disable_torque:
      # No gravity: an unpowered ideal arm simply stays where it stopped.
      now = self._clock.now()
      self._goal_reg = self.arm.sample(now)["pos"]
      self.arm.set_goal(self._goal_reg.copy(), now)
      self.torque = False
    self.is_connected = False


class SimSO101Follower:
  """Stand-in for lerobot's ``SO101Follower`` over a :class:`SimFeetechBus`.

  Mirrors ``get_observation`` (a ``Present_Position`` sync-read with
  ``num_read_retries``) and ``send_action`` (optionally capped by
  ``max_relative_target`` — at the price of an extra read, exactly as on the
  real follower — then a ``Goal_Position`` sync-write).
  """

  def __init__(
    self,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    q_init: np.ndarray,
    use_degrees: bool = True,
    max_relative_target: float | dict[str, float] | None = None,
    num_read_retries: int = 2,
    timing: BusTiming | None = None,
    dynamics: ServoDynamics | None = None,
    clock: SimClock | None = None,
    seed: int | None = None,
    trace_window_s: float = DEFAULT_TRACE_WINDOW_S,
  ) -> None:
    self.max_relative_target = max_relative_target
    self.num_read_retries    = int(num_read_retries)
    self.clock: SimClock     = clock if clock is not None else RealClock()
    lower, upper             = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    jaw_lower, jaw_upper     = float(lower[-1]), float(upper[-1])
    self._jaw                = (jaw_lower, jaw_upper)
    calibration              = _ideal_calibration(jaw_lower, jaw_upper)
    dyn                      = dynamics if dynamics is not None else ServoDynamics()

    # Servo angle limits are the calibrated range, as write_calibration sets
    # Min/Max_Position_Limit on the real arm.
    lim_lo = np.array([calibration[m].range_min for m in _LEADER_MOTORS], dtype=np.float64)
    lim_hi = np.array([calibration[m].range_max for m in _LEADER_MOTORS], dtype=np.float64)
    start  = _qpos_to_steps(calibration, _norm_modes(use_degrees), np.asarray(q_init, dtype=np.float64), jaw_lower, jaw_upper)

    self.arm = IdealArm(start, dyn, lower=lim_lo, upper=lim_hi, t0=self.clock.now(), trace_window_s=trace_window_s)
    self.bus = SimFeetechBus(
      self.arm, calibration, use_degrees=use_degrees,
      timing=timing if timing is not None else BusTiming(), clock=self.clock,
      rng=np.random.default_rng(seed), trace_window_s=trace_window_s)

  @property
  def is_connected(self) -> bool:
    return self.bus.is_connected

  def connect(self, calibrate: bool = True) -> None:
    del calibrate                          # the simulated arm ships calibrated
    self.bus.connect()

  def disconnect(self) -> None:
    self.bus.disconnect()

  def get_observation(self) -> dict[str, float]:
    obs = self.bus.sync_read("Present_Position", num_retry=self.num_read_retries)
    return {f"{m}.pos": v for m, v in obs.items()}

  def send_action(self, action: dict[str, float]) -> dict[str, float]:
    goal = {k.removesuffix(".pos"): float(v) for k, v in action.items() if k.endswith(".pos")}
    if self.max_relative_target is not None:
      present = self.bus.sync_read("Present_Position", num_retry=self.num_read_retries)
      cap     = self.max_relative_target
      for m, g in goal.items():
        c       = float(cap[m] if isinstance(cap, Mapping) else cap)
        goal[m] = present[m] + max(-c, min(c, g - present[m]))
    self.bus.sync_write("Goal_Position", goal)
    return {f"{m}.pos": v for m, v in goal.items()}

  def true_positions(self, t: float | None = None) -> np.ndarray:
    """The arm's exact (unquantised) pose at ``t``, follower-ordered radians.

    Ground truth for tests and analysis — not available on a real arm, and
    never used by the backend.
    """
    s = self.arm.sample(self.clock.now() if t is None else t)
    return self.steps_to_qpos(s["pos"])

  def steps_to_qpos(self, steps: np.ndarray) -> np.ndarray:
    """Encoder steps -> follower radians, through lerobot's normalisation.

    Takes ``(n,)`` or ``(k, n)``; float steps are fine (the exact pose).
    """
    steps = np.asarray(steps, dtype=np.float64)
    flat  = steps.reshape(-1, len(_LEADER_MOTORS))
    q     = np.empty_like(flat)
    for j, m in enumerate(_LEADER_MOTORS):
      norm = np.array([self.bus._normalize_one(j + 1, float(v)) for v in flat[:, j]])
      if m == "gripper":
        lo, hi  = self._jaw
        q[:, j] = lo + (norm / 100.0) * (hi - lo)
      else:
        q[:, j] = np.radians(norm)
    return q.reshape(steps.shape)

  def rad_per_step(self) -> np.ndarray:
    """Per-joint scale from encoder steps to radians (the mapping is linear)."""
    lo = np.array([self.bus.calibration[m].range_min for m in _LEADER_MOTORS], dtype=np.float64)
    hi = np.array([self.bus.calibration[m].range_max for m in _LEADER_MOTORS], dtype=np.float64)
    return np.asarray((self.steps_to_qpos(hi) - self.steps_to_qpos(lo)) / (hi - lo), dtype=np.float64)


def _ideal_calibration(jaw_lower: float, jaw_upper: float) -> dict[str, _Calibration]:
  """A calibration under which the encoder and the follower radians agree.

  Body joints use the full turn (like lerobot's ``wrist_roll``), so 0 deg sits
  at the encoder midpoint and joint limits are the runtime's business, as on
  the real arm. The gripper's 0..100 range spans exactly the configured jaw
  bounds, so ``follower_qpos_to_action``'s linear jaw mapping is the physical
  one.
  """
  mid  = _MAX_RES / 2
  step = 2 * math.pi / _MAX_RES                         # radians per count

  def counts(rad: float) -> int:
   return int(np.clip(round(mid + rad / step), 0, _MAX_COUNT))

  cal = {}
  for i, m in enumerate(_LEADER_MOTORS):
   lo, hi = (counts(jaw_lower), counts(jaw_upper)) if m == "gripper" else (0, _MAX_COUNT)
   if hi <= lo:
    raise ValueError(f"jaw range [{jaw_lower}, {jaw_upper}] rad is narrower than one encoder step")
   cal[m] = _Calibration(id=i + 1, drive_mode=0, homing_offset=0, range_min=lo, range_max=hi)
  return cal


def _qpos_to_steps(
  calibration: dict[str, _Calibration], modes: dict[str, str], q: np.ndarray, jaw_lower: float, jaw_upper: float,
) -> np.ndarray:
  """Follower radians -> exact (float) encoder steps, through lerobot's mapping."""
  action = follower_qpos_to_action(q, jaw_lower=jaw_lower, jaw_upper=jaw_upper)
  return np.array([_unnormalize_value(calibration[m], modes[m], float(action[f"{m}.pos"])) for m in _LEADER_MOTORS])


# -- the backend --------------------------------------------------------------


class SimSO101Backend(FeetechBackend):
  """:class:`FeetechBackend` driving a simulated, ideal SO-101.

  Everything above the lerobot follower is the production backend; only
  :meth:`_make_follower` differs. ``timing`` and ``dynamics`` accept a
  :class:`BusTiming` / :class:`ServoDynamics` or a mapping of their fields
  (that is how they arrive from config). ``seed`` fixes the bus's jitter,
  spike and error draws. ``q_init`` is where the arm sits at power-on; it
  defaults to ``home_qpos``.

  **Ground-truth trace.** With ``trace`` on (the default) the backend writes
  the episode's exact motion -- joint states, every command and bus read, and
  their forward kinematics -- to its own recording next to the runtime's (see
  :mod:`~chuck_dreamer.runtime.sim_trace`). It does so through the harness's
  episode hooks, so the runtime itself knows nothing about it:

  * the file goes in the episode's directory, named like the episode's
    recording: ``trace_name`` or ``trace_prefix``/``trace_suffix`` with the
    same placeholders (plus ``{episode}``, the episode recording's name). The
    default suffix is ``episode-sim`` and the prefix defaults to the
    episode's, so the default pair is ``episode-<time>`` and
    ``episode-sim-<time>``, with the same timestamp;
  * ``trace_window_s`` bounds the history kept in memory to rebuild it from
    (the trace covers that last stretch); ``0`` keeps none and writes no trace;
  * ``trace_rate_hz`` resamples the joint states, ``trace_fk_rate_hz`` the
    forward kinematics (``0``: joint space only).

  Nothing is kept or written when the runtime's recording is disabled.
  """

  physical: ClassVar[bool] = False   # the arm is simulated

  def __init__(
    self,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    home_qpos: np.ndarray,
    port: str = "sim://so101",
    timing: BusTiming | Mapping[str, Any] | None = None,
    dynamics: ServoDynamics | Mapping[str, Any] | None = None,
    seed: int | None = None,
    q_init: np.ndarray | None = None,
    num_read_retries: int = 2,
    clock: SimClock | None = None,
    trace: bool = True,
    trace_name: str | None = None,
    trace_prefix: str | None = None,
    trace_suffix: str | None = None,
    trace_window_s: float = DEFAULT_TRACE_WINDOW_S,
    trace_rate_hz: float = 1000.0,
    trace_fk_rate_hz: float = 100.0,
    fk_cfg: Any = None,
    **feetech_kwargs: Any,
  ) -> None:
    feetech_kwargs.pop("calibrate", None)       # the simulated arm ships calibrated
    feetech_kwargs.pop("calibration_id", None)
    super().__init__(port=port, lower=lower, upper=upper, home_qpos=home_qpos, calibrate=False, **feetech_kwargs)
    self._timing           = _coerce(BusTiming, timing)
    self._dynamics         = _coerce(ServoDynamics, dynamics)
    self._seed             = seed
    self._q_init           = self.home_qpos if q_init is None else np.asarray(q_init, dtype=np.float64)
    self._num_read_retries = int(num_read_retries)
    self._clock            = clock
    self.trace             = bool(trace)
    if trace_name is not None and (trace_prefix is not None or trace_suffix is not None):
      raise ValueError("SimSO101Backend: set either trace_name or trace_prefix/trace_suffix, not both")
    self._trace_name       = trace_name
    self._trace_prefix     = trace_prefix
    self._trace_suffix     = trace_suffix
    self._trace_window_s   = float(trace_window_s)
    self._trace_rate_hz    = float(trace_rate_hz)
    self._trace_fk_rate_hz = float(trace_fk_rate_hz)
    for name, value in (("trace_window_s", self._trace_window_s), ("trace_fk_rate_hz", self._trace_fk_rate_hz)):
      if value < 0:
        raise ValueError(f"{name} must be >= 0; got {value}")
    if self._trace_rate_hz <= 0:
      raise ValueError(f"trace_rate_hz must be > 0; got {self._trace_rate_hz}")
    self._fk_cfg           = fk_cfg
    if self._q_init.shape != (self.n_joints,):
      raise ValueError(f"q_init must have shape ({self.n_joints},); got {self._q_init.shape}")
    self.sim: SimSO101Follower | None = None
    self._recording        = True                    # cleared by on_episode_start

  @property
  def tracing(self) -> bool:
    """Whether this episode keeps (and will write) a ground-truth trace."""
    return self.trace and self._recording and self._trace_window_s > 0

  @classmethod
  def from_config(cls, cfg, *, port: str | None = None, home_qpos=None, **params) -> SimSO101Backend:
    """Build from ``cfg.runtime`` like :meth:`FeetechBackend.from_config`.

    Unlike the real arm there is a sane default rest pose: ``home_qpos`` falls
    back to ``control_loop.joint_limits.home_qpos`` and then to the centre of
    the joint box (as for ``FakeBackend``). No port is needed.
    """
    from omegaconf import OmegaConf

    limits = cfg.runtime.control_loop.joint_limits
    if limits.get("lower") is None or limits.get("upper") is None:
      raise ValueError("SimSO101Backend needs explicit runtime.control_loop.joint_limits.lower/upper (radians)")

    def _arr(node) -> np.ndarray:
      return np.asarray(OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node, dtype=np.float64)

    def _plain(node):
      return OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node

    lower, upper = _arr(limits.lower), _arr(limits.upper)
    home         = home_qpos if home_qpos is not None else params.pop("home_qpos", None)
    if home is None:
      home = limits.get("home_qpos")
    home_arr = 0.5 * (lower + upper) if home is None else _arr(home)
    params   = {k: _plain(v) for k, v in params.items()}
    if port is not None:
      params["port"] = port
    params.setdefault("fk_cfg", cfg.runtime)
    return cls(lower=lower, upper=upper, home_qpos=home_arr, **params)

  def _make_follower(self) -> SimSO101Follower:
    self.sim = SimSO101Follower(
      lower=self._lower, upper=self._upper, q_init=self._q_init,
      use_degrees=self._use_degrees, max_relative_target=self._max_relative_target,
      num_read_retries=self._num_read_retries, timing=self._timing,
      dynamics=self._dynamics, clock=self._clock, seed=self._seed,
      trace_window_s=self._trace_window_s if self.tracing else 0.0)
    return self.sim

  def true_positions(self) -> np.ndarray:
    """Ground-truth pose right now (see :meth:`SimSO101Follower.true_positions`)."""
    if self.sim is None:
      raise RuntimeError("SimSO101Backend.true_positions before start()")
    return self.sim.true_positions()

  # -- ground-truth trace -----------------------------------------------------

  def collect_trace(self, *, rate_hz: float | None = None, fk_rate_hz: float | None = None):
    """The kept window of the episode as a :class:`~chuck_dreamer.runtime.sim_trace.SimTrace`.

    Forward kinematics comes from the runtime config's ``fk`` block (the same
    tracker the control loop logs the tip from), at ``fk_rate_hz`` (default
    ``trace_fk_rate_hz``; 0 for none). Without a usable model the trace is
    joint-space only.
    """
    from .sim_trace import collect_trace

    if self.sim is None:
      raise RuntimeError("SimSO101Backend.collect_trace before start()")
    fk_rate = self._trace_fk_rate_hz if fk_rate_hz is None else float(fk_rate_hz)
    tracker = None
    if fk_rate > 0:
      try:
        from omegaconf import OmegaConf

        from .workspace import build_ee_tracker
        tracker = build_ee_tracker(self._fk_cfg if self._fk_cfg is not None else OmegaConf.create({}))
      except Exception as exc:                              # noqa: BLE001
        logger.warning("sim trace without Cartesian positions: %s", exc)
    return collect_trace(self.sim, rate_hz=rate_hz or self._trace_rate_hz, tracker=tracker, fk_rate_hz=fk_rate)

  def write_trace(self, path, *, recording_id: str, t0: float, application_id: str = "chuck_dreamer",
                  metadata: Mapping[str, str] | None = None):
    """Write the ground-truth trace to ``path`` (an ``.rrd``); returns the path."""
    from .sim_trace import write_trace_rrd

    return write_trace_rrd(self.collect_trace(), path, recording_id=recording_id, t0=t0,
                           application_id=application_id, metadata=metadata)

  def trace_path(self, output: EpisodeOutput) -> Path:
    """Where this episode's trace goes: the episode's directory, named by
    the ``trace_*`` template (see the class docstring)."""
    prefix = self._trace_prefix
    if self._trace_name is None and prefix is None:
      prefix = output.prefix
    name = resolve_name(
      name=self._trace_name, prefix=prefix, suffix=self._trace_suffix,
      default_suffix="episode-sim", fields={**output.fields, "episode": output.name},
      when=output.when, what="SimSO101Backend trace_*")
    return output.unique_path(name, ".rrd")

  def on_episode_start(self, output: EpisodeOutput) -> None:
    self._recording = output.enabled
    if self.trace and output.enabled:
      self.trace_path(output)                     # a bad template fails before the run, not after

  def on_episode_end(self, output: EpisodeOutput) -> None:
    if not self.tracing or self.sim is None:
      return
    if output.format != "rerun":
      logger.warning("sim trace: no %s writer; skipped", output.format)
      return
    path = self.trace_path(output)
    t0   = output.t0 if output.t0 is not None else self.sim.arm.t0
    self.write_trace(path, recording_id=output.recording_id, t0=t0, metadata=output.metadata)
    logger.info("wrote simulated-arm ground truth to %s", path)


__all__ = [
  "BusTiming",
  "IdealArm",
  "RealClock",
  "ServoDynamics",
  "SimClock",
  "SimFeetechBus",
  "SimSO101Backend",
  "SimSO101Follower",
]
