from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import DictConfig

from .backend import RobotBackend
from .control_channel import ControlChannel
from .control_mode import ControlMode, ControlModeMachine
from .control_state import ControlState, FaultFlags, parse_read_budget
from .control_trajectory import ControlTrajectory, ControlTrajectoryConfig
from .telemetry import TelemetryQueue, TelemetryRecord
from .threads import PacedLoop
from .workspace import (
  EeTracker, WorkspaceLimit, WorkspaceLimiter, build_ee_tracker, build_workspace_limiter,
)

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
  """A consistent-enough snapshot of the loop's safety state, for observers.

  ``breach`` is the breach behind the current latch: it is set when a breach
  latches the e-stop and cleared on the first tick back in NORMAL, so it is
  ``None`` whenever the arm is not held by a breach. A release while the tip is
  still outside re-latches on the next tick and records a fresh breach.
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


class ControlLoop(PacedLoop):
  """Fixed-rate control thread: channel -> trajectory -> backend, with telemetry."""

  def __init__(
    self,
    cfg: DictConfig,
    backend: RobotBackend,
    channel: ControlChannel,
    telemetry: TelemetryQueue,
    workspace: WorkspaceLimiter | None = None,
  ) -> None:
    super().__init__("runtime-control", float(cfg.control_loop.rate_hz))

    read_cfg = cfg.control_loop.get("read", {}) or {}

    self._cfg                             = cfg
    self._backend                         = backend
    self._channel                         = channel
    self._telemetry                       = telemetry
    self._ticks                           = 0
    self._modes                           = ControlModeMachine()
    self._status_lock                     = threading.Lock()
    self._last_breach: BreachRecord | None = None
    self._budget_s                        = parse_read_budget(read_cfg)
    # A stale measurement must not silently become an open-loop command; the
    # limiter refuses to extend motion past this bound (see _safety_limit).
    self._stale_hold_s                    = float(read_cfg.get("stale_hold_s", 0.100))
    self._traj_cfg                        = ControlTrajectoryConfig.build(cfg, n_joints=backend.n_joints)
    self._ee: EeTracker | None
    self._workspace: WorkspaceLimiter | None
    if workspace is not None:
      self._workspace = workspace
      self._ee        = workspace.tracker
    else:
      self._ee        = self._build_ee_tracker(cfg)
      self._workspace = build_workspace_limiter(cfg, tracker=self._ee, home_qpos=backend.home_qpos)
    if self._workspace is not None:
      self._check_home_inside_workspace(backend)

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

  @property
  def ticks(self) -> int:
    return self._ticks

  @property
  def mode(self) -> ControlMode:
    """What the loop is currently doing."""
    return self._modes.mode

  def status(self) -> LoopStatus:
    """Snapshot of mode, latest fault flags and the latching breach (any thread)."""
    state = self._channel.state()
    with self._status_lock:
      breach = self._last_breach
    return LoopStatus(
      mode=self._modes.mode,
      faults=FaultFlags(state.faults) if state is not None else FaultFlags.NONE,
      breach=breach,
      ticks=self._ticks,
    )

  def _set_breach(self, breach: BreachRecord | None) -> None:
    with self._status_lock:
      self._last_breach = breach

  def request_estop(self, timeout: float | None = 1.0, *, reason: str = "requested") -> bool:
    """Latch an immediate freeze; block until the loop has stopped commanding.

    ``reason`` goes into the ``estop`` event. Returns whether the loop
    acknowledged within ``timeout``; ``False`` means the control thread is
    not running or is wedged
    """
    self._latch_estop(reason)
    return self._await(ControlMode.ESTOP, timeout)

  def _latch_estop(self, reason: str) -> None:
    """Latch the e-stop; emit an ``estop`` event only if it was not already latched."""
    already = self._modes.mode is ControlMode.ESTOP
    self._modes.request_estop()
    if not already:
      self._telemetry.emit_event("estop", tick=self._ticks, detail=f"{reason}; holding, release() required")

  def stop_for_shutdown(self, timeout: float | None = 1.0) -> bool:
    """Bring the arm to rest for teardown; block until it is. Returns whether that happened within ``timeout``."""
    if self.mode is ControlMode.ESTOP:
      return True
    self._modes.request_brake()
    return self._await(ControlMode.BRAKED, timeout)

  def release(self, timeout: float | None = 1.0) -> bool:
    """Clear a latched stop and resume normal operation.

    Raises :class:`~chuck_dreamer.runtime.control_mode.InvalidTransition` if the
    arm is still coasting to a stop
    """
    self._modes.release()
    if not self.running:
      # No control thread to observe the return to NORMAL and clear it.
      self._set_breach(None)
    return self._await(ControlMode.NORMAL, timeout)

  def _await(self, mode: ControlMode, timeout: float | None) -> bool:
    """Wait for the loop to reach ``mode``, unless no thread is running."""
    if not self.running:
      return self._modes.mode is mode
    return self._modes.wait_for(mode, timeout)

  @property
  def budget_s(self) -> float:
    """Seconds per tick the backend may spend measuring (``inf`` = unlimited)."""
    return self._budget_s

  def _safety_limit(
    self,
    state: ControlState,
    q_ref: np.ndarray,
    qd_ref: np.ndarray,
    qdd_ref: np.ndarray,
  ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Constrain the trajectory's reference against the measured state.

    Returns ``(q_cmd, limits)``; ``q_cmd is None`` aborts the tick's write.

    The measurement's *age* is a first-class input here, which is the whole
    point of budgeting the read: when the backend could not refresh ``q``, the
    reference is clamped to a small envelope around the last known position
    instead of being trusted to keep extending a planned motion. Without this,
    a starved read degrades the loop to open-loop control silently — exactly
    the failure the staleness tracking exists to catch.
    """
    lower, upper = self._backend.joint_limits()
    q_cmd        = np.clip(q_ref, lower, upper)
    clamped      = bool(np.any(q_cmd != q_ref))

    limits: dict[str, Any] = {
      "clamped": clamped,
      "stale":   state.stale,
      "faults":  int(state.faults),
    }

    if state.stale:
      # Trust the measurement only as far as the arm can have moved since it
      # was taken: bound the command to the distance the velocity limit allows
      # over the measurement's age, capped at stale_hold_s so an indefinitely
      # starved loop converges to a hold rather than drifting.
      v_max                 = np.asarray(self._traj_cfg.v_max, dtype=np.float64)
      reach                 = v_max * min(state.q_age, self._stale_hold_s)
      q_cmd                 = np.clip(q_cmd, state.q - reach, state.q + reach)
      limits["stale_reach"] = float(np.max(reach)) if reach.size else 0.0

    if self._workspace is not None:
      # The Cartesian envelope goes last: it reasons about where the *tip* ends
      # up, so it must see the command that the joint-space limits above have
      # already settled on, not the raw reference.
      q_cmd, ws             = self._workspace.limit(state.q, q_cmd)
      limits["ws_scale"]    = ws.scale
      limits["ws_breach_m"] = ws.breach_m
      if ws.limited:
        limits["clamped"] = True
      if ws.breached:
        # Measured tip outside the box. No command can undo that, so latch the
        # e-stop (only an explicit release() clears it) and hold where we are.
        self._breach(ws)
        return None, limits

    return q_cmd, limits

  def _tip(self, q: np.ndarray) -> np.ndarray | None:
    """Measured tip position for telemetry, or ``None`` without an FK model.

    Evaluated on every tick from the *measured* pose, so the trace is
    continuous even when the arm is e-stopped or holding and the command path
    never reaches the safety limiter.
    """
    if self._ee is None:
      return None
    return self._ee(q)

  def _breach(self, ws: "WorkspaceLimit") -> None:
    """Latch an e-stop for a workspace breach, announcing it once.

    Called from the control thread each tick the tip is measured outside the
    box, so the event is emitted only on the transition: a latched e-stop that
    re-announced itself at the control rate would bury the rest of the log.
    """
    already = self._modes.mode is ControlMode.ESTOP
    # Keep the tip's latest measured position outside the box, so an operator
    # can watch it come back; tick/t_wall stay those of the first detection.
    x, y, z = (float(v) for v in np.asarray(ws.ee_pos, dtype=np.float64).reshape(3))
    ee = (x, y, z)
    with self._status_lock:
      first = self._last_breach
      self._last_breach = BreachRecord(
        ee_pos=ee, outside_by_m=float(ws.breach_m),
        tick=self._ticks if first is None else first.tick,
        t_wall=time.time() if first is None else first.t_wall)
    if already:
      return
    detail = f"ee={np.round(ws.ee_pos, 4).tolist()} outside_by={ws.breach_m:.4f}m"
    self._telemetry.emit_event("workspace_breach", tick=self._ticks, detail=detail)
    self._latch_estop("workspace breach")

  def _check_stops(self, mode: ControlMode, entered: bool, trajectory: ControlTrajectory, state: ControlState) -> ControlTrajectory | None:
    """The trajectory that *replaces* the running one, or ``None`` to keep it.

    ``entered`` marks the first tick in ``mode`` (see ``ControlModeMachine.take``)
    """
    if mode is ControlMode.ESTOP:
      if entered:
        return trajectory.stop(state.q)

    if mode is ControlMode.BRAKING:
      if entered:
        return trajectory.brake()
      if trajectory.stationary:
        self._modes.braked()

    return None

  def _run(self) -> None:
    state          = self._backend.read_state(math.inf)
    last_time      = state.now
    current_action = None
    trajectory     = ControlTrajectory.hold(state.q, self._traj_cfg)
    q_cmd_last     = None

    for _ in self.paced():
      metrics = TelemetryRecord(t_wall=time.time(), t_mono=time.monotonic(), tick=self._ticks)

      with metrics.timed("read_state_s"):
        state = self._backend.read_state(self._budget_s).at_tick(self._ticks)
      self._channel.publish_state(state)

      dt        = state.now - last_time
      last_time = state.now

      if state.faults:
        self._telemetry.emit_event("read_degraded", tick=self._ticks, detail=f"{FaultFlags(state.faults)!s} q_age={state.q_age:.4f}")

      mode, entered = self._modes.take()
      if entered and mode is ControlMode.NORMAL:
        # Back in NORMAL: whatever breach latched the stop no longer holds the
        # arm. Cleared here, on the control thread, so it cannot race with a
        # re-breach recorded later in this same tick.
        self._set_breach(None)
      if entered:
        self._telemetry.emit_event("mode_change", tick=self._ticks, detail=f"{mode.name} q_age={state.q_age:.4f}")
      if stop_trajectory := self._check_stops(mode, entered, trajectory, state):
        trajectory = stop_trajectory
      elif not mode.stopping:
        action = self._channel.get()
        if action is not None and action != current_action:
          metrics.update(action_age_s=action.age_at(state.now))
          trajectory     = trajectory.update(action, state, q_ref_actual=q_cmd_last)
          current_action = action

      metrics.update(state=state, dt=dt, mode=mode, ee_pos=self._tip(state.q))
      if trajectory is not None:
        ref = trajectory.tick(dt)
        if ref is None:
          # The segment ran out: coast to a stop and hold there
          trajectory = trajectory.brake()
          ref        = trajectory.tick(dt)

        if ref is not None:
          q_cmd, limits = self._safety_limit(state, *ref)
          if q_cmd is not None:
            q_cmd_last = q_cmd
            with metrics.timed("write_positions_s"):
              self._backend.write_positions(q_cmd)
          metrics.update(ref=ref, q_cmd=q_cmd, limits=limits)

      self._telemetry.emit(metrics)
      self._ticks += 1

  def _on_overrun(self, late_by_s: float) -> None:
    self._telemetry.emit_event("control_overrun", tick=self._ticks, detail=f"late_by={late_by_s:.4f}s")
