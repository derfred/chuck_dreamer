from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, cast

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

# Keys of ``runtime.control_loop`` that may be changed while the loop runs
# (via ControlLoop.request_config / the server's `set` RPC). Everything else --
# rate_hz, joint_limits -- is boot-fixed: it shapes construction, not per-tick
# behaviour.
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


def _nest(updates: dict[str, Any]) -> dict[str, Any]:
  """``{"read.budget_s": v}`` -> ``{"read": {"budget_s": v}}``."""
  out: dict[str, Any] = {}
  for key, value in updates.items():
    parts = str(key).split(".")
    node  = out
    for part in parts[:-1]:
      node = node.setdefault(part, {})
    node[parts[-1]] = value
  return out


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

    self._cfg                             = cfg
    self._backend                         = backend
    self._channel                         = channel
    self._telemetry                       = telemetry
    self._ticks                           = 0
    self._modes                           = ControlModeMachine()
    self._policy_rate_hz                   = float(cfg.policy_rate_hz)
    # The effective control_loop config: a private copy, so live `set` merges
    # never mutate the caller's cfg (recording metadata must keep the boot
    # values). Derived state (budget, trajectory config, workspace) is rebuilt
    # from it by _rebuild_derived.
    self._eff_cl: DictConfig              = cast(DictConfig, OmegaConf.merge(OmegaConf.create({}), cfg.control_loop))
    self._workspace_injected              = workspace
    # Live-config mailbox. RPC threads enqueue (updates, ack event, result);
    # the control thread applies them at the top of a tick, where rebuilding the
    # workspace limiter is safe (the FK tracker is only touched on this thread).
    self._cfg_lock                        = threading.Lock()
    self._pending_cfg: list[tuple[dict, threading.Event, list]] = []
    self._traj_cfg_dirty                  = False
    self._budget_s: float               = math.inf
    self._stale_hold_s: float             = 0.1
    self._traj_cfg: ControlTrajectoryConfig
    self._ee: EeTracker | None = (
      workspace.tracker if workspace is not None else self._build_ee_tracker(cfg))
    self._workspace: WorkspaceLimiter | None = workspace
    self._rebuild_derived()
    if self._workspace is not None:
      self._check_home_inside_workspace(backend)

  # -- live configuration -----------------------------------------------------

  def request_config(self, updates: dict[str, Any], timeout: float = 2.0) -> tuple[bool, str]:
    """Merge live config ``updates`` (keys relative to ``control_loop``).

    Whitelisted keys only (see :data:`LIVE_CONFIG_KEYS`); anything else — joint
    limits, rate, anything hardware-shaped — is boot-fixed and refused. When
    the loop is running the update is applied on the control thread (the next
    tick at the latest) and this call blocks until it lands or ``timeout``
    elapses, returning ``(ok, detail)``. When the loop is not running it is
    applied immediately on the caller's thread.
    """
    unknown = sorted(set(updates) - LIVE_CONFIG_KEYS)
    if unknown:
      return False, f"not live-settable (boot-fixed or unknown): {unknown}"
    if self._workspace_injected is not None and any(k.startswith("safety.workspace") for k in updates):
      return False, "the workspace limiter was injected at construction, not built from config; live workspace changes are not supported"
    with self._cfg_lock:
      if not self.running:
        try:
          self._apply_config_update(updates)
        except Exception as exc:                                # noqa: BLE001
          return False, str(exc)
        return True, ""
      ack: threading.Event = threading.Event()
      result: list[tuple[bool, str]] = []
      self._pending_cfg.append((dict(updates), ack, result))
    if not ack.wait(timeout):
      return False, "control loop did not apply the change in time"
    return result[0] if result else (False, "no result")

  def _drain_pending_config(self) -> None:
    """Apply queued live-config updates; control thread only."""
    while True:
      with self._cfg_lock:
        if not self._pending_cfg:
          return
        updates, ack, result = self._pending_cfg.pop(0)
      try:
        self._apply_config_update(updates)
        result.append((True, ""))
      except Exception as exc:                                  # noqa: BLE001
        result.append((False, str(exc)))
      ack.set()

  def _apply_config_update(self, updates: dict[str, Any]) -> None:
    """Validate and commit one live-config update; raises to reject it.

    The trial config is validated end to end (including the
    home-inside-workspace check) before anything is committed; on any error
    the previous derived state is restored, so a rejected update leaves the
    running loop exactly as it was.
    """
    old = (self._eff_cl, self._budget_s, self._stale_hold_s, self._traj_cfg, self._workspace)
    try:
      self._eff_cl = cast(DictConfig, OmegaConf.merge(self._eff_cl, OmegaConf.create(_nest(updates))))
      self._rebuild_derived()
      if self._workspace is not None:
        self._check_home_inside_workspace(self._backend)
    except Exception:
      (self._eff_cl, self._budget_s, self._stale_hold_s,
       self._traj_cfg, self._workspace) = old
      raise
    self._traj_cfg_dirty = True

  def _rebuild_derived(self) -> None:
    """Rebuild budget / stale-hold / trajectory config / workspace from ``self._eff_cl``."""
    cl   = self._eff_cl
    read = cl.get("read", {}) or {}
    budget     = parse_read_budget(read)
    stale_hold = float(read.get("stale_hold_s", 0.100))
    if stale_hold <= 0:
      raise ValueError("control_loop.read.stale_hold_s must be positive")
    eff_rt   = OmegaConf.create({"control_loop": cl, "policy_rate_hz": self._policy_rate_hz})
    traj_cfg = ControlTrajectoryConfig.build(eff_rt, n_joints=self._backend.n_joints)
    workspace: WorkspaceLimiter | None
    if self._workspace_injected is not None:
      workspace = self._workspace_injected
    else:
      workspace = build_workspace_limiter(eff_rt, tracker=self._ee, home_qpos=self._backend.home_qpos)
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

      # Live config first, so this tick already runs on the new settings. A
      # changed trajectory config re-stamps the in-flight segment: its planned
      # coefficients stay as planned, but everything derived from the config
      # from here on (stale reach, new segments, rest threshold) is new.
      self._drain_pending_config()
      if self._traj_cfg_dirty:
        trajectory      = trajectory.with_cfg(self._traj_cfg)
        self._traj_cfg_dirty = False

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
