from __future__ import annotations

import logging
import math
import time
from concurrent.futures import Future
from copy import deepcopy
from queue import Empty, SimpleQueue
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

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


LIVE_CONFIG_KEYS = frozenset({
  "read.budget_s",
  "read.stale_hold_s",
  "safety.max_velocity",
  "safety.max_acceleration",
  "safety.coast_to_stop_time",
  "safety.workspace",
  "safety.workspace_margin_m",
  "safety.workspace_funnel_m",
})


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
    self._budget_s                        = parse_read_budget(read_cfg)
    # A stale measurement must not silently become an open-loop command; the
    # limiter refuses to extend motion past this bound (see _safety_limit).
    self._stale_hold_s                    = float(read_cfg.get("stale_hold_s", 0.100))
    self._traj_cfg                        = ControlTrajectoryConfig.build(cfg, n_joints=backend.n_joints)
    self._pending_cfg: SimpleQueue[tuple[dict[str, Any], Future[None]]] = SimpleQueue()
    self._workspace_injected = workspace is not None
    self._ee: EeTracker | None
    self._workspace: WorkspaceLimiter | None
    if workspace is not None:
      self._workspace = workspace
      self._ee        = workspace.tracker
    else:
      self._ee        = self._build_ee_tracker(cfg)
      self._workspace = build_workspace_limiter(cfg, tracker=self._ee, home_qpos=backend.home_qpos)
    if self._workspace is not None:
      self._check_home_inside_workspace(self._workspace)

  def request_config(self, updates: dict[str, Any], timeout: float = 2.0) -> tuple[bool, str]:
    """Apply a batch at a tick boundary, or immediately before the loop starts."""
    unknown = sorted(updates.keys() - LIVE_CONFIG_KEYS)
    if unknown:
      return False, f"not live-settable (boot-fixed or unknown): {unknown}"
    try:
      if self.running:
        ack: Future[None] = Future()
        self._pending_cfg.put((dict(updates), ack))
        try:
          ack.result(timeout)
        except TimeoutError:
          if ack.cancel():
            return False, "control loop did not apply the change in time"
          # The tick already took this request. Return its actual outcome.
          ack.result()
      else:
        self._apply_config_update(updates)
    except Exception as exc:
      return False, str(exc)
    return True, ""

  def _take_config_update(self, trajectory: ControlTrajectory) -> ControlTrajectory:
    """Bound the work per tick to one request, even with multiple clients."""
    try:
      updates, ack = self._pending_cfg.get_nowait()
    except Empty:
      return trajectory
    if not ack.set_running_or_notify_cancel():
      return trajectory
    try:
      self._apply_config_update(updates)
    except Exception as exc:
      ack.set_exception(exc)
      return trajectory
    if trajectory.cfg is not self._traj_cfg:
      trajectory = trajectory.with_cfg(self._traj_cfg)
    ack.set_result(None)
    return trajectory

  def _apply_config_update(self, updates: dict[str, Any]) -> None:
    """Validate a private candidate before replacing any active settings."""
    cfg = deepcopy(self._cfg)
    for key, value in updates.items():
      OmegaConf.update(cfg.control_loop, key, value, merge=False)

    read = cfg.control_loop.get("read", {}) or {}
    budget = parse_read_budget(read)
    stale_hold = float(read.get("stale_hold_s", 0.100))
    if math.isnan(budget) or not math.isfinite(stale_hold) or stale_hold <= 0:
      raise ValueError("invalid read budget or stale hold time")

    traj_cfg = self._traj_cfg
    if updates.keys() & {"safety.max_velocity", "safety.max_acceleration", "safety.coast_to_stop_time"}:
      traj_cfg = ControlTrajectoryConfig.build(cfg, n_joints=self._backend.n_joints)
      for limit in (traj_cfg.v_max, traj_cfg.a_max, traj_cfg.t_brake):
        if not np.all(np.isfinite(limit)) or not np.all(limit > 0):
          raise ValueError("motion limits and coast time must be finite and positive")

    workspace = self._workspace
    if any(key.startswith("safety.workspace") for key in updates):
      if self._workspace_injected:
        raise ValueError("cannot reconfigure an injected workspace limiter")
      for key in ("workspace", "workspace_margin_m", "workspace_funnel_m"):
        value = cfg.control_loop.safety.get(key)
        if value is not None and not np.isfinite(np.asarray(value, dtype=float)).all():
          raise ValueError(f"{key} must be finite")
      workspace = build_workspace_limiter(cfg, tracker=self._ee, home_qpos=self._backend.home_qpos)
      if workspace is not None:
        self._check_home_inside_workspace(workspace)
      elif self._workspace is not None:
        raise ValueError("cannot disable the workspace while running")

    self._cfg          = cfg
    self._budget_s     = budget
    self._stale_hold_s = stale_hold
    self._traj_cfg     = traj_cfg
    self._workspace    = workspace

  @staticmethod
  def _build_ee_tracker(cfg: DictConfig) -> EeTracker | None:
    """The FK tip evaluator, or ``None`` if the rig cannot supply one."""
    try:
      return build_ee_tracker(cfg)
    except Exception as exc:                              # noqa: BLE001
      logger.warning("no FK tip telemetry: %s", exc)
      return None

  def _check_home_inside_workspace(self, workspace: WorkspaceLimiter) -> None:
    """Refuse an envelope that does not contain the arm's rest pose."""
    ee  = workspace.ee_pos(self._backend.home_qpos)
    box = workspace.box
    if not workspace.region.contains(ee):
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
    if self._modes.mode is ControlMode.ESTOP:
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

      trajectory = self._take_config_update(trajectory)
      with metrics.timed("read_state_s"):
        state = self._backend.read_state(self._budget_s).at_tick(self._ticks)
      self._channel.publish_state(state)

      dt        = state.now - last_time
      last_time = state.now

      if state.faults:
        self._telemetry.emit_event("read_degraded", tick=self._ticks, detail=f"{FaultFlags(state.faults)!s} q_age={state.q_age:.4f}")

      mode, entered = self._modes.take()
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
