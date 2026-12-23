"""Shared machinery of the end-to-end suite.

Every test here runs the whole runtime -- composed config, both loops, the
production ``FeetechBackend`` code, the recorder -- against the simulated
SO-101 (``backend=sim``) on the wall clock. Nothing is faked: assertions read
the ``.rrd`` files a run leaves behind, and compare what the runtime *believes*
(its own recording) with what the arm *did* (the simulator's ground truth).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from chuck_dreamer.config import load_config
from chuck_dreamer.runtime.control_state import FaultFlags
from chuck_dreamer.runtime.harness import Runtime
from chuck_dreamer.runtime.workspace import EeTracker, build_ee_tracker

HOME       = np.array([0.0, -1.57, 1.57, 0.0, 0.0, 0.0])      # configs/rig/example.yaml
STEP_RAD   = 2 * np.pi / 4095                                 # one encoder count
BOX        = np.array([[0.15, -0.20, 0.02], [0.45, 0.20, 0.30]])   # configs/safety/example_box.yaml
BREACH_TOL = 0.003                                            # base workspace_breach_tol_m

# What the last recorded tick of a graceful shutdown says.
STOPPED    = ("braking", "braked")

GO_TO_POSE    = "chuck_dreamer.runtime.sources:GoToPose"
SINE_SWEEP    = "chuck_dreamer.runtime.sources:SineSweep"
MANUAL        = "chuck_dreamer.runtime.sources:ManualPolicy"
POSE_SEQUENCE = "chuck_dreamer.runtime.sources:PoseSequence"
FIGURE_EIGHT  = "chuck_dreamer.runtime.sources:FigureEight"


# -- configuration ------------------------------------------------------------


def sim_config(
  log_dir: Path,
  *,
  policy: str = GO_TO_POSE,
  policy_params: dict[str, Any] | None = None,
  runtime: dict[str, Any] | None = None,
  groups: Sequence[str] = (),
) -> DictConfig:
  """The composed config of a simulated run; ``runtime`` is an overlay of ``cfg.runtime``."""
  cfg = load_config(
    groups=["rig=example", "backend=sim", *groups],
    aliases={"runtime.policy.target": policy, "runtime.logging.dir": str(log_dir)},
    overrides=["runtime.backend.params.seed=0"],
  )
  cfg.runtime.policy.params = policy_params or {}
  if runtime:
    # Named component maps replace what is there (load_config has already
    # turned the empty base maps into lists).
    runtime = dict(runtime)
    for node in ("sensors", "perception"):
      if node in runtime:
        cfg.runtime[node] = runtime.pop(node)
    # Struct mode, so a mistyped test override is an error and not a silent
    # no-op. `params` are open: their keys belong to the target.
    OmegaConf.set_struct(cfg.runtime, True)
    for node in ("backend.params", "policy.params", "leader.params"):
      OmegaConf.set_struct(OmegaConf.select(cfg.runtime, node), False)
    cfg.runtime = OmegaConf.merge(cfg.runtime, runtime)
    OmegaConf.set_struct(cfg.runtime, False)
  return cfg


def pose(**offsets: float) -> list[float]:
  """Home plus per-joint offsets (radians), as a config-friendly list."""
  names = ("pan", "lift", "elbow", "wrist", "roll", "jaw")
  q     = HOME.copy()
  for name, value in offsets.items():
    q[names.index(name)] += value
  return [float(v) for v in q]


# -- running ------------------------------------------------------------------


@contextmanager
def running(cfg: DictConfig) -> Iterator[Runtime]:
  """A started runtime, shut down (and its recordings closed) on exit."""
  rt = Runtime(cfg)
  rt.start()
  try:
    yield rt
  finally:
    rt.shutdown()


def record(cfg: DictConfig, duration_s: float) -> Run:
  """Run for ``duration_s`` through ``Runtime.run`` and load what it recorded."""
  cfg.runtime.duration_s = duration_s
  rt = Runtime(cfg)
  rt.run()
  return Run.of(rt)


def wait_until(condition: Callable[[], Any], timeout: float = 5.0, what: str = "condition") -> Any:
  """Poll until ``condition()`` is truthy and return it; fail after ``timeout``."""
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if value := condition():
      return value
    time.sleep(0.005)
  raise AssertionError(f"timed out after {timeout}s waiting for {what}")


def runtime_threads() -> list[str]:
  return [t.name for t in threading.enumerate() if t.name.startswith("runtime-")]


def tracker() -> EeTracker:
  return build_ee_tracker(OmegaConf.create({}))


def outside_box(tips: np.ndarray, box: np.ndarray = BOX) -> np.ndarray:
  """How far each tip is outside ``box`` (metres; 0 inside)."""
  tips = np.atleast_2d(tips)
  return np.maximum(np.maximum(box[0] - tips, tips - box[1]), 0.0).max(axis=1)


def shove(rt: Runtime, q: Sequence[float]) -> None:
  """Move the simulated arm to ``q`` at once, as if somebody pushed it there."""
  from chuck_dreamer.runtime.sim_so101 import _norm_modes, _qpos_to_steps

  sim   = rt.backend.sim                                      # type: ignore[attr-defined]
  steps = _qpos_to_steps(sim.bus.calibration, _norm_modes(True), np.asarray(q, dtype=float), *sim._jaw)
  with sim.arm._lock:
    for servo, p in zip(sim.arm.servos, steps):
      servo.pos = servo.goal = float(p)
      servo.vel = 0.0


# -- reading recordings back --------------------------------------------------


class Recording:
  """One ``.rrd``, by entity. Times are seconds on the ``time`` timeline."""

  def __init__(self, path: Path) -> None:
    from rerun.chunk import RrdReader

    self.path   = path
    reader      = RrdReader(str(path))
    (store,)    = reader.recordings()
    self.id     = store.recording_id
    self.app_id = store.application_id
    self._rows: dict[str, list[tuple[float, Any]]] = {}
    self.metadata: dict[str, str] = {}
    self.images: list[tuple[int, int]] = []
    for chunk in reader.stream():
      entity = str(chunk.entity_path).lstrip("/")
      data   = chunk.to_record_batch()
      names  = data.schema.names
      if chunk.is_static:
        if entity.startswith("metadata/"):
          self.metadata[entity.removeprefix("metadata/")] = data.column("TextDocument:text")[0].as_py()[0]
        continue
      if "time" not in names:
        continue
      column = next((c for c in ("Scalars:scalars", "TextLog:text", "Image:format") if c in names), None)
      if column is None:
        continue
      times = [v.value / 1e9 for v in data.column("time")]
      self._rows.setdefault(entity, []).extend(zip(times, data.column(column).to_pylist()))
    for rows in self._rows.values():
      rows.sort(key=lambda r: r[0])

  @property
  def entities(self) -> set[str]:
    return set(self._rows)

  def series(self, entity: str) -> tuple[np.ndarray, np.ndarray]:
    """``(t, values)`` of a scalar entity; values are ``(N, d)``, or ``(N,)`` for d=1."""
    rows   = self._rows[entity]
    values = np.array([v for _, v in rows], dtype=np.float64)
    return np.array([t for t, _ in rows]), values[:, 0] if values.shape[1] == 1 else values

  def values(self, entity: str) -> np.ndarray:
    return self.series(entity)[1]

  def texts(self, entity: str) -> list[str]:
    return [v[0] for _, v in self._rows.get(entity, [])]

  def cells(self, entity: str) -> list[Any]:
    return [v[0] for _, v in self._rows.get(entity, [])]

  def events(self, name: str = "") -> list[str]:
    """Telemetry events in order, as ``"name: detail"``; optionally only ``name``."""
    return [e for e in self.texts("events") if not name or e.startswith(f"{name}:")]

  def faults(self) -> list[FaultFlags]:
    """The fault flags of every ``read_degraded`` event (``"A|B q_age=..."``)."""
    out = []
    for event in self.events("read_degraded"):
      flags = FaultFlags.NONE
      for name in event.split()[1].split("|"):
        flags |= FaultFlags[name]
      out.append(flags)
    return out

  @property
  def config(self) -> DictConfig:
    cfg = OmegaConf.create(self.metadata["config"])
    assert isinstance(cfg, DictConfig)
    return cfg


@dataclass
class Run:
  """A finished episode: the runtime's recording and the simulator's ground truth."""

  rt: Runtime
  rec: Recording
  truth: Recording

  @classmethod
  def of(cls, rt: Runtime) -> Run:
    path = rt.sink.path
    assert path is not None
    (truth,) = path.parent.glob(f"*episode-sim-{rt.output.when:%Y%m%d-%H%M%S}*.rrd")
    return cls(rt, Recording(path), Recording(truth))

  @property
  def q_final(self) -> np.ndarray:
    """Where the arm really ended up."""
    return np.asarray(self.truth.values("sim/state/q")[-1])

  def assert_ended_at_rest(self) -> None:
    np.testing.assert_allclose(self.truth.values("sim/state/qd")[-1], 0.0, atol=1e-6)
