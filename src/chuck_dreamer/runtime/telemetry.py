"""Telemetry: a flat record, a non-blocking queue, and logger sinks.

The record shape (spec §3.11) is intentionally flat — one row per control
tick, plus sparse "event" rows (overrun, e-stop, mode change).
The control loop (in Rust) and the policy loop put their rows onto one
:class:`TelemetryQueue`; a sink thread drains them as :class:`TelemetryRecord`s
and writes them.
"""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import chuck_rt
import numpy as np

from .threads import ManagedThread

logger = logging.getLogger(__name__)

# Severity per event name; unlisted events are INFO. Events at ERROR are also
# logged, so the operator sees a stop as it happens.
EVENT_LEVELS = {
  "estop":            logging.ERROR,
  "workspace_breach": logging.ERROR,
  "control_failed":   logging.ERROR,
  "bad_setpoint":     logging.ERROR,
  "read_degraded":    logging.WARNING,
  "control_overrun":  logging.WARNING,
}


@dataclass
class TelemetryRecord:
  """One telemetry row. Either a per-tick row or a sparse event row."""

  t_wall: float
  t_mono: float
  tick: int
  kind: str = "control" # Which loop produced this row.
  mode: str = ""
  clamped: bool = False
  stale: bool = False
  dt: float = 0.0
  q_meas: np.ndarray | None = None
  q_cmd: np.ndarray | None = None
  target: np.ndarray | None = None
  seq: int = -1
  event: str = ""
  detail: str = ""
  read_state_s: float = 0.0
  write_positions_s: float = 0.0
  action_age_s: float = -1.0 # End-to-end setpoint latency

  # Measurement health, from the tick's ControlState (see control_state.py).
  q_age: float = 0.0
  read_s: float = 0.0
  faults: int = 0

  # workspace limiter
  ws_scale: float = 1.0
  ws_breach_m: float = 0.0

  ee_pos: np.ndarray | None = None

  # Servo diagnostics from the tick's ControlState (None when not measured).
  load: np.ndarray | None = None       # (n,) normalised torque, [-1, 1]
  volt_min: float = float("nan")       # lowest servo supply voltage, V

  # The policy's joint-space goal (policy rows; None for Cartesian actions).
  action_q: np.ndarray | None = None

  # -- policy rows (kind="policy") --------------------------------------------
  # The policy loop's analogue of ``backend_s``: where its step time went.
  # ``policy_s`` is the whole step, and the three below are its stages, so
  # ``policy_s - (sensor_s + perception_s + act_s)`` is the loop's own
  # overhead (observation build, publish, logging).
  sensor_s: float = 0.0
  perception_s: float = 0.0
  act_s: float = 0.0
  policy_s: float = 0.0

  @property
  def backend_s(self) -> float:
    return self.read_state_s + self.write_positions_s

  @contextmanager
  def timed(self, field_name: str) -> Iterator[None]:
    """Time a block straight into the named duration field."""
    if not hasattr(self, field_name):
      raise AttributeError(f"TelemetryRecord has no duration field {field_name!r}")
    t0 = time.perf_counter()
    try:
      yield
    finally:
      setattr(self, field_name, time.perf_counter() - t0)

  def update(
    self,
    *,
    state=None,
    action=None,
    q_cmd=None,
    ref=None,
    dt: float | None = None,
    limits=None,
    mode=None,
    action_age_s: float | None = None,
    ee_pos=None,
  ) -> None:
    """Fold one tick's outcome into the record.

    Called more than once per tick (state first, command later), so a field
    is only written when it is passed -- an omitted ``dt`` must not reset the
    one an earlier call recorded.
    """
    if dt is not None:
      self.dt = float(dt)
    if ee_pos is not None:
      self.ee_pos = np.asarray(ee_pos, dtype=np.float64)
    if state is not None:
      self.q_meas    = state.q
      self.q_age     = float(state.q_age)
      self.read_s    = float(state.read_s)
      self.faults    = int(state.faults)
      if getattr(state, "load", None) is not None:
        self.load = np.asarray(state.load, dtype=np.float64)
      if getattr(state, "volt", None) is not None:
        self.volt_min = float(np.min(state.volt))
    if q_cmd is not None:
      self.q_cmd = np.asarray(q_cmd, dtype=np.float64)
    if ref is not None:
      self.target = np.asarray(ref[0], dtype=np.float64)
    if action is not None:
      self.seq = int(getattr(action, "seq", -1))
    if action_age_s is not None:
      self.action_age_s = float(action_age_s)
    if mode is not None:
      # Accept the enum or its value, so callers need not unwrap it.
      self.mode = str(getattr(mode, "value", mode))
    if limits:
      self.clamped     = bool(limits.get("clamped", False))
      self.stale       = bool(limits.get("stale", False))
      self.ws_scale    = float(limits.get("ws_scale", 1.0))
      self.ws_breach_m = float(limits.get("ws_breach_m", 0.0))

  def update_policy(self, *, action=None, dt: float = 0.0) -> None:
    """Fold one policy step's outcome into the record (policy thread).

    The stage timings (`sensor_s` / `perception_s` / `act_s` / `policy_s`) are
    already on the record: :meth:`timed` wrote them as the caller's blocks
    ran.
    """
    self.kind         = "policy"
    self.dt           = float(dt)
    if action is not None:
      self.seq = int(getattr(action, "seq", -1))
      if getattr(action, "is_joint_space", False):
        self.action_q = np.asarray(action.q, dtype=np.float64)


# Per-joint quantities: stored as arrays, expanded to `<name>_<i>` columns.
_ARRAY_FIELDS = ("q_meas", "q_cmd", "target", "load", "action_q")

# Fixed-width array fields, as ``(name, suffixes)``. Unlike _ARRAY_FIELDS these
# are not joint-width: the tip is three Cartesian components whatever the arm.
_XYZ_FIELDS = (("ee_pos", ("x", "y", "z")),)


def _scalar_fields() -> list[str]:
  """Every scalar field, in declaration order, derived from the dataclass."""
  wide = set(_ARRAY_FIELDS) | {name for name, _ in _XYZ_FIELDS}
  return [f.name for f in fields(TelemetryRecord) if f.name not in wide] + ["backend_s"]


def record_fieldnames(n_joints: int) -> list[str]:
  """CSV column order for a runtime with ``n_joints`` joints."""
  cols = _scalar_fields()
  for name in _ARRAY_FIELDS:
    cols.extend(f"{name}_{i}" for i in range(n_joints))
  for name, suffixes in _XYZ_FIELDS:
    cols.extend(f"{name}_{s}" for s in suffixes)
  return cols


def record_to_row(rec: TelemetryRecord, n_joints: int) -> dict[str, Any]:
  """Flatten a record into a ``{column: value}`` dict for ``csv.DictWriter``."""
  row: dict[str, Any] = {}
  for name in _scalar_fields():
    value = getattr(rec, name)
    # bool is a subclass of int, so this must precede any numeric handling;
    # CSV wants 0/1 rather than True/False.
    row[name] = int(value) if isinstance(value, bool) else value
  for name in _ARRAY_FIELDS:
    arr = getattr(rec, name)
    for i in range(n_joints):
      row[f"{name}_{i}"] = "" if arr is None else float(arr[i])
  for name, suffixes in _XYZ_FIELDS:
    arr = getattr(rec, name)
    for i, suffix in enumerate(suffixes):
      row[f"{name}_{suffix}"] = "" if arr is None else float(arr[i])
  return row


class TelemetryQueue:
  """Bounded queue with a non-blocking emit that drops + counts on overflow.

  The queue itself is in Rust (``native``): the control thread puts its rows
  there without needing the GIL, in one order with the records emitted here.
  Its e-stop and failure events are never dropped.
  """

  def __init__(self, maxsize: int = 10000) -> None:
    self.native = chuck_rt.Telemetry(maxsize)

  def emit(self, rec: TelemetryRecord) -> None:
    self.native.emit(rec)

  def emit_event(self, name: str, *, tick: int = -1, detail: str = "") -> None:
    """Emit a sparse event row stamped with the current wall/mono clocks.

    ERROR-level events (see ``EVENT_LEVELS``) are logged too; warnings are
    not, since they can recur every tick.
    """
    rec = TelemetryRecord(t_wall=time.time(), t_mono=time.monotonic(), tick=tick, event=name, detail=detail)
    _log_error_event(rec)
    self.emit(rec)

  def get(self, timeout: float) -> TelemetryRecord | None:
    item = self.native.get(timeout)
    return None if item is None else self._record(item)

  def drain(self) -> list[TelemetryRecord]:
    return [self._record(item) for item in self.native.drain()]

  @property
  def dropped(self) -> int:
    return self.native.dropped

  @staticmethod
  def _record(item: TelemetryRecord | dict[str, Any]) -> TelemetryRecord:
    """An item as a record; the control thread's own rows arrive as fields.

    Its ERROR events are logged here, on the sink's thread: logging from the
    control thread would make it wait for the GIL.
    """
    if isinstance(item, TelemetryRecord):
      return item
    rec = TelemetryRecord(**item)
    if rec.event:
      _log_error_event(rec)
    return rec


def _log_error_event(rec: TelemetryRecord) -> None:
  if EVENT_LEVELS.get(rec.event, logging.INFO) >= logging.ERROR:
    logger.error("%s at tick %d: %s", rec.event, rec.tick, rec.detail)


class CsvSink(ManagedThread):
  """Logger thread draining a :class:`TelemetryQueue` to a CSV file.

  ``metadata`` goes to a YAML file beside it (``x.csv`` -> ``x.metadata.yaml``).
  """

  def __init__(
    self,
    path: str | Path,
    queue_: TelemetryQueue,
    n_joints: int,
    *,
    flush_every_n: int = 50,
    metadata: Mapping[str, str] | None = None,
  ) -> None:
    super().__init__("runtime-csv")
    self._path          = Path(path)
    self._queue         = queue_
    self._n_joints      = n_joints
    self._flush_every_n = max(1, flush_every_n)
    self._metadata      = dict(metadata or {})

  @property
  def metadata_path(self) -> Path:
    """Where the run metadata goes, next to the CSV."""
    return self._path.with_suffix(".metadata.yaml")

  def _on_start(self) -> None:
    self._path.parent.mkdir(parents=True, exist_ok=True)
    if self._metadata:
      from omegaconf import OmegaConf

      self.metadata_path.write_text(OmegaConf.to_yaml(OmegaConf.create(self._metadata)))

  def _run(self) -> None:
    fieldnames = record_fieldnames(self._n_joints)
    with self._path.open("w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=fieldnames)
      writer.writeheader()
      f.flush()
      since_flush = 0

      def write(rec: TelemetryRecord) -> None:
        nonlocal since_flush
        writer.writerow(record_to_row(rec, self._n_joints))
        since_flush += 1

      while not self._stop.is_set():
        rec = self._queue.get(timeout=0.1)
        if rec is not None:
          write(rec)
        if since_flush >= self._flush_every_n:
          f.flush()
          since_flush = 0

      # Drain whatever is left so shutdown never loses tail records.
      for rec in self._queue.drain():
        write(rec)
      f.flush()


class DiscardSink(ManagedThread):
  """A :class:`~chuck_dreamer.runtime.recording.RecordingSink` that keeps
  nothing (recording disabled).

  The control loop always emits telemetry; this drains the queue so it does
  not fill up and report drops when ``runtime.logging.enabled`` is false.
  """

  def __init__(self, queue_: TelemetryQueue) -> None:
    super().__init__("runtime-discard")
    self._queue = queue_
    self._t0    = 0.0

  @property
  def path(self) -> Path | None:
    return None

  @property
  def t0(self) -> float:
    return self._t0

  @property
  def dropped(self) -> int:
    return 0

  def start(self, recording_id: str | None = None) -> None:   # type: ignore[override]
    del recording_id
    self._t0 = time.monotonic()
    super().start()

  def log_observation(self, obs: Any, *, step: int, t: float) -> None:
    del obs, step, t

  def _run(self) -> None:
    while not self._stop.is_set():
      self._queue.get(timeout=0.1)
    self._queue.drain()
