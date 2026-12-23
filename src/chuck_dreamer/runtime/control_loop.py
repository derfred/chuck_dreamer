"""The control loop, as the rest of the runtime sees it.

The loop itself -- pacing, trajectory planning, mode machine, safety limiting,
telemetry rows -- runs on a Rust thread (``rust/core/src/control.rs``). This
module turns config into its parameters and its state back into Python objects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import chuck_rt
import numpy as np
from omegaconf import DictConfig

from .backend import RobotBackend
from .control_channel import ControlChannel
from .control_mode import ControlMode, InvalidTransition
from .control_state import FaultFlags, parse_read_budget
from .telemetry import TelemetryQueue
from .workspace import EeTracker, WorkspaceLimiter, build_ee_tracker, build_workspace_limiter

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BreachRecord:
  """The workspace breach that latched the current e-stop."""
  ee_pos:       tuple[float, float, float]  # latest measured tip outside the box, arm frame, m
  outside_by_m: float                       # its distance outside the box, metres
  tick:         int                         # tick the breach was first detected
  t_wall:       float                       # time.time() when it was first detected


@dataclass(frozen=True, slots=True)
class LoopStatus:
  """A snapshot of the loop's safety state, for observers.

  ``mode`` and ``breach`` are read together, so they cannot disagree.
  ``breach`` is the breach behind the current latch: it is set when a breach
  latches the e-stop and cleared on the edge back to NORMAL, so it is ``None``
  whenever the arm is not held by a breach. A release while the tip is still
  outside re-latches on the next tick and records a fresh breach.
  ``faults`` is the latest published measurement, read separately.
  """
  mode:   ControlMode
  faults: FaultFlags
  breach: BreachRecord | None
  ticks:  int


def build_control_config(rt: DictConfig, *, n_joints: int) -> DictConfig:
  if "control_loop" not in rt:
    raise ValueError("runtime config has no `control_loop` section")
  cl = rt.control_loop
  for key in ("rate_hz", "safety"):
    if key not in cl:
      raise ValueError(f"runtime.control_loop is missing `{key}`")
  if "policy_rate_hz" not in rt:
    raise ValueError("runtime config has no `policy_rate_hz`")
  del n_joints  # the loop takes its joint count from the backend
  return rt


class ControlLoop:
  """Fixed-rate control thread: channel -> trajectory -> backend, with telemetry.

  A backend that offers a ``native_driver()`` (the SO-101 over
  :class:`~chuck_dreamer.runtime.feetech_backend.FeetechBackend`) is driven
  from Rust. Any other :class:`RobotBackend` is called from the control thread
  under the GIL, so its ticks are only as punctual as the other Python threads
  allow.

  If the backend raises, or measures something that is not a number, the loop
  latches the e-stop, reports why (``control_failed``) and ends.
  """

  def __init__(
    self,
    cfg: DictConfig,
    backend: RobotBackend,
    channel: ControlChannel,
    telemetry: TelemetryQueue,
    workspace: WorkspaceLimiter | None = None,
  ) -> None:
    rate_hz = float(cfg.control_loop.rate_hz)
    if rate_hz <= 0:
      raise ValueError("rate_hz must be positive")
    read_cfg = cfg.control_loop.get("read", {}) or {}
    safety   = cfg.control_loop.safety
    n        = backend.n_joints

    self._backend      = backend
    self._channel      = channel
    self._telemetry    = telemetry
    self._budget_s     = parse_read_budget(read_cfg)
    self._workspace: WorkspaceLimiter | None
    self._ee: EeTracker | None
    if workspace is not None:
      self._workspace = workspace
      self._ee        = workspace.tracker
    else:
      self._ee        = self._build_ee_tracker(cfg)
      self._workspace = build_workspace_limiter(cfg, tracker=self._ee, home_qpos=backend.home_qpos)
    if self._workspace is not None:
      self._check_home_inside_workspace(backend)

    def per_joint(value: Any) -> np.ndarray:
      return np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)).copy()

    lower, upper = backend.joint_limits()
    coast        = safety.get("coast_to_stop_time")
    self._native = chuck_rt.ControlLoop(
      channel.native, telemetry.native,
      period_s=1.0 / rate_hz,
      budget_s=self._budget_s,
      # A stale measurement must not silently become an open-loop command: the
      # arm may move on it for this long, then holds.
      stale_hold_s=float(read_cfg.get("stale_hold_s", 0.100)),
      lower=lower, upper=upper,
      v_max=per_joint(safety.max_velocity), a_max=per_joint(safety.max_acceleration),
      p_nominal=1.0 / float(cfg.policy_rate_hz),
      t_brake=None if coast is None else float(coast),
      fk=None if self._ee is None else self._ee.native,
      workspace=None if self._workspace is None else self._workspace.native,
    )
    channel.n_joints = n

  @staticmethod
  def _build_ee_tracker(cfg: DictConfig) -> EeTracker | None:
    """The FK tip evaluator, or ``None`` if the rig cannot supply one."""
    try:
      return build_ee_tracker(cfg)
    except Exception as exc:                              # noqa: BLE001
      logger.warning("no FK tip telemetry: %s", exc)
      return None

  def _check_home_inside_workspace(self, backend: RobotBackend) -> None:
    """Refuse an envelope that does not contain the arm's rest pose."""
    assert self._workspace is not None
    ee  = self._workspace.ee_pos(backend.home_qpos)
    box = self._workspace.box
    if not self._workspace.region.contains(ee):
      raise ValueError(
        f"the workspace box does not contain the arm's home pose: home tip is at "
        f"{np.round(ee, 4).tolist()} m (arm frame), box is "
        f"{np.round(box.lower, 4).tolist()} .. {np.round(box.upper, 4).tolist()}. "
        f"The runtime would e-stop on its first tick with no way to release; widen "
        f"the box, move the arm's home pose inside it, or set "
        f"control_loop.safety.workspace_funnel_m to open a funnel from the box to home.")

  # -- lifecycle ---------------------------------------------------------------

  def start(self) -> None:
    """Start the control thread. The backend must be started already."""
    driver = getattr(self._backend, "native_driver", lambda: None)()
    if driver is None and getattr(self._backend, "physical", False):
      logger.warning(
        "%s drives a physical arm from Python: the control loop waits for the GIL on every tick, "
        "so its timing depends on the other threads", type(self._backend).__name__)
    self._native.start(self._backend if driver is None else driver)

  def stop(self, join_timeout: float = 5.0) -> None:
    if not self._native.stop(join_timeout):
      logger.error("the control thread is stuck in the backend; it did not end within %.1fs", join_timeout)

  @property
  def running(self) -> bool:
    """Whether the thread is alive (a stopped, failed or never-started loop is not)."""
    return self._native.running

  @property
  def ticks(self) -> int:
    return self._native.ticks

  @property
  def budget_s(self) -> float:
    """Seconds per tick the backend may spend measuring (``inf`` = unlimited)."""
    return self._budget_s

  # -- modes -------------------------------------------------------------------

  @property
  def mode(self) -> ControlMode:
    """What the loop is currently doing."""
    return ControlMode(self._native.mode)

  def status(self) -> LoopStatus:
    """Snapshot of mode, latest fault flags and the latching breach (any thread)."""
    state        = self._channel.state()
    mode, breach = self._native.snapshot()
    return LoopStatus(
      mode=ControlMode(mode),
      faults=state.faults if state is not None else FaultFlags.NONE,
      breach=None if breach is None else BreachRecord(*breach),
      ticks=self.ticks,
    )

  def request_estop(self, timeout: float | None = 1.0, *, reason: str = "requested") -> bool:
    """Latch an immediate freeze: no setpoint is followed until ``release()``.

    ``reason`` goes into the ``estop`` event. Returns whether the loop is in
    ``ESTOP`` within ``timeout``; another thread may have released it again.
    """
    if self._native.latch_estop(reason):
      # From here rather than the control thread, so that it is logged at once.
      self._telemetry.emit_event("estop", tick=self.ticks, detail=f"{reason}; holding, release() required")
    return self._await(ControlMode.ESTOP, timeout)

  def stop_for_shutdown(self, timeout: float | None = 1.0) -> bool:
    """Bring the arm to rest for teardown; block until it is. Returns whether that happened within ``timeout``."""
    if self.mode is ControlMode.ESTOP:
      return True
    self._native.request_brake()
    return self._await(ControlMode.BRAKED, timeout)

  def release(self, timeout: float | None = 1.0) -> bool:
    """Clear a latched stop and resume normal operation.

    Raises :class:`~chuck_dreamer.runtime.control_mode.InvalidTransition` if the
    arm is still coasting to a stop, and ``RuntimeError`` if the control thread
    has failed: there is nothing left to resume.
    """
    if self._native.failure is not None:
      raise RuntimeError(f"the control loop has failed and cannot resume: {self._native.failure}")
    try:
      self._native.release()
    except RuntimeError as e:
      raise InvalidTransition(str(e)) from None
    return self._await(ControlMode.NORMAL, timeout)

  def _await(self, mode: ControlMode, timeout: float | None) -> bool:
    """Wait for the loop to reach ``mode``, unless no thread is running."""
    if not self.running:
      return self.mode is mode
    return self._native.wait_for(mode.value, timeout)
