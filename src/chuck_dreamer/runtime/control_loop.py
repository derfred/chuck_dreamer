from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import DictConfig

from ..policy import Action, ActionSpaceError
from .backend import RobotBackend
from .command_gate import CommandGate
from .control_channel import ControlChannel
from .control_mode import ControlMode, ControlModeMachine, InvalidTransition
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
  """A snapshot of the loop's safety state, for observers.

  ``mode`` and ``breach`` come from the mode machine under one lock, so they
  cannot tear. ``breach`` is the breach behind the current latch: it is set
  when a breach latches the e-stop and cleared on the edge back to NORMAL, so
  it is ``None`` whenever the arm is not held by a breach. A release while the
  tip is still outside re-latches on the next tick and records a fresh breach.
  ``stop_id`` names the stop in effect, from the same lock; pass it to
  ``ControlLoop.release`` to clear that stop and no newer one.
  ``faults`` is the latest published measurement, read separately.
  """
  mode:   ControlMode
  faults: FaultFlags
  breach: BreachRecord | None
  ticks:  int
  stop_id: int = 0


@dataclass(slots=True)
class _TickState:
  """What the control thread carries from one tick to the next."""
  trajectory: ControlTrajectory
  q_cmd:      np.ndarray            # last command, always within the joint limits
  last_time:  float
  action:     Action | None = None  # last action looked at, taken or not
  action_at:  float = -math.inf     # when it was first looked at
  resumed_at: float = -math.inf     # actions created before this are dropped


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


def parse_policy_timeout(rt: DictConfig) -> float:
  """``control_loop.policy_timeout_s``; ``inf`` when unset or null."""
  raw = rt.control_loop.get("policy_timeout_s")
  if raw is None:
    return math.inf
  timeout = float(raw)
  period  = 1.0 / float(rt.policy_rate_hz)
  if not timeout > period:
    raise ValueError(
      f"control_loop.policy_timeout_s must be longer than the policy period of {period:g} s, "
      f"or null for no timeout; got {timeout:g}")
  return timeout


class ControlLoop(PacedLoop):
  """Fixed-rate control thread: channel -> trajectory -> backend, with telemetry.

  An unusable action, an exception in a tick or a command the gate refuses
  latches the e-stop; the thread keeps ticking, so the arm stays observable and
  can be released. A policy that goes quiet for ``policy_timeout_s`` makes the
  loop brake. ``formal/ControlLoop.lean`` proves the stopping behaviour of
  a model of ``_tick``, and ``tests/runtime/test_runtime_control_loop_model.py``
  holds the two together.
  """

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
    self._policy_timeout_s                = parse_policy_timeout(cfg)
    self._gate                            = CommandGate(*backend.joint_limits(), self._traj_cfg.v_max)
    # Set if the control thread died; nothing can be released after that.
    self._dead                            = False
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
    mode, latch, stop_id = self._modes.snapshot()
    return LoopStatus(
      mode=mode,
      faults=FaultFlags(state.faults) if state is not None else FaultFlags.NONE,
      breach=latch.payload if latch is not None else None,
      ticks=self._ticks,
      stop_id=stop_id,
    )

  def request_estop(self, timeout: float | None = 1.0, *, reason: str = "requested") -> bool:
    """Latch an immediate freeze; block until the loop has stopped commanding.

    ``reason`` goes into the ``estop`` event. Returns whether the loop
    acknowledged within ``timeout``: from then on it only holds. ``False``
    means the control thread is not running or is wedged
    """
    self._latch_estop(reason)
    return self.running and self._modes.wait_taken(ControlMode.ESTOP, timeout)

  def _latch_estop(self, reason: str) -> None:
    """Latch the e-stop; emit an ``estop`` event only on a fresh latch."""
    if self._modes.latch_estop(reason):
      self._emit_estop_event(reason)

  def _emit_estop_event(self, reason: str) -> None:
    self._telemetry.emit_event("estop", tick=self._ticks, detail=f"{reason}; holding, release() required")

  def stop_for_shutdown(self, timeout: float | None = 1.0) -> bool:
    """Bring the arm to rest for teardown; block until it is. Returns whether that happened within ``timeout``."""
    if self.mode is ControlMode.ESTOP:
      return True
    self._modes.request_brake()
    return self._await(ControlMode.BRAKED, timeout)

  def release(self, stop_id: int, timeout: float | None = 1.0) -> bool:
    """Clear a latched stop and resume normal operation.

    ``stop_id`` comes from the ``status()`` the decision was based on, so a
    stop that landed since is not cleared with it.

    Actions created before the loop resumes are dropped. Once this has returned
    ``True``, newly created ones are followed.

    Raises :class:`~chuck_dreamer.runtime.control_mode.InvalidTransition` if the
    arm is still coasting to a stop, is held by a newer stop than ``stop_id``,
    or the control thread has died
    """
    if self._dead:
      raise InvalidTransition("cannot release: the control thread has died")
    self._modes.release(stop_id)
    if not self.running:
      return self._modes.mode is ControlMode.NORMAL
    return self._modes.wait_taken(ControlMode.NORMAL, timeout)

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
    box, so the events are emitted only on the transition: a latched e-stop
    that re-announced itself at the control rate would bury the rest of the
    log. The latch and its record live in the mode machine; while the stop
    holds, this only refreshes the record's latest measured position.
    """
    x, y, z = (float(v) for v in np.asarray(ws.ee_pos, dtype=np.float64).reshape(3))
    ee      = (x, y, z)
    outside = float(ws.breach_m)
    tick    = self._ticks
    t_wall  = time.time()

    def refresh(old: Any) -> BreachRecord:
      # Keep the first detection's tick and t_wall; update where the tip is now.
      first = old if isinstance(old, BreachRecord) else None
      return BreachRecord(
        ee_pos=ee, outside_by_m=outside,
        tick=tick if first is None else first.tick,
        t_wall=t_wall if first is None else first.t_wall)

    if self._modes.latch_estop("workspace breach", refresh(None)):
      detail = f"ee={np.round(ws.ee_pos, 4).tolist()} outside_by={ws.breach_m:.4f}m"
      self._telemetry.emit_event("workspace_breach", tick=self._ticks, detail=detail)
      self._emit_estop_event("workspace breach")
    else:
      self._modes.update_latch(refresh)

  def _check_stops(self, mode: ControlMode, entered: bool, s: _TickState, state: ControlState) -> None:
    """Replace the running trajectory if a stop calls for it.

    ``entered`` marks the first tick in ``mode`` (see ``ControlModeMachine.take``)
    """
    if mode is ControlMode.ESTOP and entered:
      # An unusable measurement must not become the pose that is held.
      s.trajectory = s.trajectory.stop(state.q if self._gate.well_formed(state.q) else s.q_cmd)

    elif mode is ControlMode.BRAKING:
      if entered:
        s.trajectory = s.trajectory.brake(s.q_cmd)
      elif s.trajectory.stationary:
        # Hold what was commanded, not the reference: that can be past a
        # workspace wall, and the arm would creep on towards it.
        s.trajectory = s.trajectory.stop(s.q_cmd)
        self._modes.braked()

  def _problem_with(self, action: Action) -> str | None:
    """Why ``action`` cannot be followed, or ``None`` if it can."""
    try:
      q = action.q
    except ActionSpaceError as exc:
      return str(exc)
    if self._gate.well_formed(q):
      return None
    return f"need {self._backend.n_joints} finite joint targets, got {q.tolist()}"

  def _check_policy(self, s: _TickState, now: float) -> None:
    """Brake if no new action has arrived for too long.

    Not before the first action: the arm is still at rest, and a policy may take
    long to warm up. After a release the policy gets the whole timeout again.
    """
    quiet = now - max(s.action_at, s.resumed_at)
    if s.action is not None and quiet > self._policy_timeout_s:
      self._telemetry.emit_event("policy_timeout", tick=self._ticks, detail=f"no new action for {quiet:.2f}s; braking, release() required")
      self._modes.request_brake()

  def _consume(self, s: _TickState, state: ControlState, now: float, metrics: TelemetryRecord) -> None:
    """Plan towards the newest action, if there is one not looked at yet."""
    action = self._channel.get()
    if action is None or action == s.action:
      return
    s.action    = action
    s.action_at = now
    if action.t_created < s.resumed_at:
      return                       # made before the arm was released
    if problem := self._problem_with(action):
      self._latch_estop(f"unusable action {action.seq}: {problem}")
      return
    metrics.update(action_age_s=action.age_at(state.now))
    s.trajectory = s.trajectory.update(action, state, q_ref_actual=s.q_cmd)

  def _command(self, s: _TickState, state: ControlState, dt: float, ref: tuple) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """The command for ``ref``, or ``None`` to send nothing, and what limited it."""
    dt    = min(dt, self._traj_cfg.dt_max)
    q_ref = ref[0]
    if self._gate.well_formed(q_ref) and self._gate.well_formed(state.q):
      # Up front as well, so the workspace limiter judges a command that can be sent.
      q_ref = self._gate.clip(q_ref, last=s.q_cmd, meas=state.q, dt=dt)
    q_cmd, limits = self._safety_limit(state, q_ref, *ref[1:])
    if q_cmd is None:
      return None, limits
    if limits is not None and np.any(q_ref != ref[0]):
      limits["clamped"] = True

    ws         = self._workspace
    acceptable = (lambda q: True) if ws is None else (lambda q: ws.no_further_out(state.q, q))
    out        = self._gate.admit(q_cmd, last=s.q_cmd, meas=state.q, dt=dt, acceptable=acceptable)
    if out is None:
      self._latch_estop(f"no safe command: wanted {np.round(q_cmd, 4).tolist()} with the arm at {np.round(state.q, 4).tolist()}")
    return out, limits

  def _tick(self, s: _TickState) -> None:
    metrics = TelemetryRecord(t_wall=time.time(), t_mono=time.monotonic(), tick=self._ticks)

    with metrics.timed("read_state_s"):
      state = self._backend.read_state(self._budget_s).at_tick(self._ticks)
    self._channel.publish_state(state)

    dt          = state.now - s.last_time
    s.last_time = state.now

    if state.faults:
      self._telemetry.emit_event("read_degraded", tick=self._ticks, detail=f"{FaultFlags(state.faults)!s} q_age={state.q_age:.4f}")

    # Before take(): an action made after release() returned must not be dropped.
    now           = time.monotonic()
    mode, entered = self._modes.take()
    if entered:
      self._telemetry.emit_event("mode_change", tick=self._ticks, detail=f"{mode.name} q_age={state.q_age:.4f}")
    if mode.stopping:
      self._check_stops(mode, entered, s, state)
    else:
      if entered:
        s.resumed_at = now
      self._consume(s, state, now, metrics)
      self._check_policy(s, now)

    metrics.update(state=state, dt=dt, mode=mode, ee_pos=self._tip(state.q))
    ref = s.trajectory.tick(dt)
    if ref is None:
      # The segment ran out: coast to a stop and hold there
      s.trajectory = s.trajectory.brake()
      ref          = s.trajectory.tick(dt)

    if ref is not None:
      q_cmd, limits = self._command(s, state, dt, ref)
      if q_cmd is not None:
        s.q_cmd = q_cmd
        with metrics.timed("write_positions_s"):
          self._backend.write_positions(q_cmd)
      metrics.update(ref=ref, q_cmd=q_cmd, limits=limits)

    self._telemetry.emit(metrics)

  def _on_tick_error(self, s: _TickState, exc: Exception) -> None:
    """Freeze the arm on an exception, whichever step of the tick it came from."""
    # The tick may have consumed the edge into ESTOP without planning the hold.
    s.trajectory = s.trajectory.stop(s.q_cmd)
    if self.mode is not ControlMode.ESTOP:
      logger.error("control tick %d failed", self._ticks, exc_info=exc)
    self._telemetry.emit_event("control_error", tick=self._ticks, detail=repr(exc))
    self._latch_estop(f"control tick failed: {exc!r}")

  def _run(self) -> None:
    self._dead = False
    try:
      state = self._backend.read_state(math.inf)
      if not self._gate.well_formed(state.q):
        raise ValueError(f"unusable first measurement: {state.q}")
      s = _TickState(
        trajectory = ControlTrajectory.hold(state.q, self._traj_cfg),
        q_cmd      = self._gate.to_limits(state.q),
        last_time  = state.now,
      )
      for _ in self.paced():
        try:
          self._tick(s)
        except Exception as exc:                            # noqa: BLE001
          self._on_tick_error(s, exc)
        self._ticks += 1
    except Exception as exc:                                # noqa: BLE001
      self._dead = True
      logger.exception("control thread died")
      self._latch_estop(f"control thread died: {exc!r}")

  def _on_overrun(self, late_by_s: float) -> None:
    self._telemetry.emit_event("control_overrun", tick=self._ticks, detail=f"late_by={late_by_s:.4f}s")
