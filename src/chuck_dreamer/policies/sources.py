from __future__ import annotations

from typing import Any, cast

import numpy as np
from omegaconf import OmegaConf

from ..policy import Action
from .modalities import RuntimeObservation


def _start_qpos(scene_or_q0: Any) -> np.ndarray:
  """Extract the starting joint vector from a joint array or a SceneConfig."""
  if hasattr(scene_or_q0, "joint_initial_qpos"):
    q0 = scene_or_q0.joint_initial_qpos
    if q0 is None:
      raise ValueError("scene has no joint_initial_qpos to anchor the policy")
    return np.asarray(q0, dtype=np.float64)
  return np.asarray(scene_or_q0, dtype=np.float64)


def _param(value: Any) -> Any:
  """Normalize one registry ``params`` value: unwrap OmegaConf, keep scalars.

  These policies are constructed straight from ``policies.policy.params``, so a
  per-joint YAML list arrives as a ``ListConfig`` rather than a sequence numpy
  understands. Scalars pass through untouched so the broadcast-to-joint-count
  path in :class:`SineSweep` still works.
  """
  if OmegaConf.is_config(value):
    return np.asarray(OmegaConf.to_container(value, resolve=True), dtype=np.float64)
  return value


class GoToPose:
  """Linearly interpolate from the reset pose to ``q_goal`` over ``duration_s``.

  Holds ``q_goal`` once ``t >= duration_s``. ``q_goal`` may be a per-joint
  list/array, or ``None`` to mean "wherever :meth:`reset` anchors us" — the
  runner resets with the arm's home pose, so ``q_goal: null`` is how config says
  "go to home".
  """

  def __init__(self, q_goal: Any = None, duration_s: float = 3.0) -> None:
    q_goal = _param(q_goal)
    self._q_goal: np.ndarray | None = (
      None if q_goal is None else np.asarray(q_goal, dtype=np.float64))
    if duration_s <= 0:
      raise ValueError("duration_s must be positive")
    self._duration = float(duration_s)
    self._q0 = np.zeros(0) if self._q_goal is None else np.zeros_like(self._q_goal)

  def reset(self, scene_or_q0: Any) -> None:
    q0 = _start_qpos(scene_or_q0)
    if self._q_goal is None:
      # "Go to where we started": a hold, so the shape check below is moot.
      self._q_goal = q0.copy()
    elif q0.shape != self._q_goal.shape:
      raise ValueError(
        f"start pose shape {q0.shape} != q_goal shape {self._q_goal.shape}")
    self._q0 = q0.copy()

  def target_at(self, t: float) -> np.ndarray:
    """Joint target at ``t`` seconds since :meth:`reset` (pure)."""
    if self._q_goal is None:
      raise RuntimeError("GoToPose.target_at called before reset")
    frac = 1.0 if t >= self._duration else max(0.0, t) / self._duration
    return cast(np.ndarray, self._q0 + frac * (self._q_goal - self._q0))

  def act(self, obs: RuntimeObservation) -> Action:
    return Action(obs, q=self.target_at(obs.t))


class ManualPolicy:
  """Pass-through teleop: command the leader joints carried on the observation.

  The leader-reader (:mod:`chuck_dreamer.policies.teleop`) feeds
  ``obs.leader_qpos``, or the daemon does — :class:`ManualPolicy` does *not* own
  the reader. :meth:`act` returns that reading
  as the joint-space action. When the leader reading is absent (no leader
  configured, or before its first poll) it returns a safe no-op — the last pose
  it commanded, falling back to the measured pose at boot — so the arm simply
  holds. The daemon limits the motion as for any other policy.
  """

  #: What the daemon's runner must have before it asks this policy.
  requires = ("leader_qpos",)

  def __init__(self) -> None:
    self._last_cmd: np.ndarray | None = None

  def reset(self, scene_or_q0: Any) -> None:
    self._last_cmd = _start_qpos(scene_or_q0).copy()

  def act(self, obs: RuntimeObservation) -> Action:
    leader = obs.leader_qpos
    if leader is not None:
      cmd            = np.asarray(leader, dtype=np.float64)
      self._last_cmd = cmd
      return Action(obs, q=cmd)
    if self._last_cmd is not None:
      return Action(obs, q=self._last_cmd)
    return Action(obs, q=np.asarray(obs.q_meas, dtype=np.float64))


class SineSweep:
  """Per-joint sinusoid ``center + amplitude * sin(2*pi*freq*t + phase)``.

  ``amplitude`` / ``freq_hz`` / ``phase`` accept either a scalar (broadcast
  to all joints) or a per-joint sequence. ``center`` defaults to the reset
  pose so the sweep oscillates around wherever the arm started.
  """

  def __init__(
    self,
    amplitude: float | np.ndarray = 0.3,
    freq_hz: float | np.ndarray = 0.25,
    phase: float | np.ndarray = 0.0,
    center: np.ndarray | None = None,
  ) -> None:
    self._amp = np.asarray(_param(amplitude), dtype=np.float64)
    self._freq = np.asarray(_param(freq_hz), dtype=np.float64)
    self._phase = np.asarray(_param(phase), dtype=np.float64)
    center = _param(center)
    self._center_cfg = None if center is None else np.asarray(center, dtype=np.float64)
    self._center: np.ndarray | None = self._center_cfg

  def reset(self, scene_or_q0: Any) -> None:
    q0 = _start_qpos(scene_or_q0)
    n = q0.shape[0]
    self._center = q0.copy() if self._center_cfg is None else self._center_cfg
    # Broadcast all params to the joint count now that we know it.
    self._amp = np.broadcast_to(self._amp, (n,)).astype(np.float64)
    self._freq = np.broadcast_to(self._freq, (n,)).astype(np.float64)
    self._phase = np.broadcast_to(self._phase, (n,)).astype(np.float64)
    self._center = np.broadcast_to(self._center, (n,)).astype(np.float64)

  def target_at(self, t: float) -> np.ndarray:
    """Joint target at ``t`` seconds since :meth:`reset` (pure)."""
    if self._center is None:
      raise RuntimeError("SineSweep.target_at called before reset")
    return cast(np.ndarray, self._center + self._amp * np.sin(
      2.0 * np.pi * self._freq * t + self._phase))

  def act(self, obs: RuntimeObservation) -> Action:
    return Action(obs, q=self.target_at(obs.t))


class PoseSequence:
  """Visit a list of joint poses with holds, returning to the start in between.

  The lab test pattern (docs/lab/hardware-playbook.md): every run starts and
  ends at the reset (home) pose, so the arm never lunges at startup and is
  back at rest when the runtime exits. The timeline built at :meth:`reset` is::

      start -> pose_1 -> hold -> start -> hold -> pose_2 -> hold -> start -> ...

  ``poses`` are per-joint vectors (radians, follower order). With
  ``relative=True`` (the default) they are *offsets* from the reset pose, so a
  single-joint step test reads ``[[0, 0.4, 0, 0, 0, 0]]`` whatever the arm's
  home is; with ``relative=False`` they are absolute joint targets.

  ``profile`` shapes each move: ``"minjerk"`` (smooth start and stop, zero
  velocity and acceleration at both ends) or ``"linear"`` (constant velocity,
  velocity steps at the ends -- what a naive scripted policy produces, useful
  to see how the trajectory layer copes with it). ``return_home=False`` goes
  pose to pose without visiting the start in between, still ending at the
  start. ``repeats`` plays the whole sequence that many times.
  """

  def __init__(
    self,
    poses: Any,
    move_s: float = 3.0,
    hold_s: float = 3.0,
    relative: bool = True,
    return_home: bool = True,
    profile: str = "minjerk",
    repeats: int = 1,
  ) -> None:
    raw = np.asarray(_param(poses), dtype=np.float64)
    if raw.ndim == 1:
      raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[0] == 0:
      raise ValueError(f"poses must be a non-empty list of joint vectors; got shape {raw.shape}")
    if move_s <= 0 or hold_s < 0:
      raise ValueError("move_s must be positive and hold_s non-negative")
    if profile not in ("minjerk", "linear"):
      raise ValueError(f"profile must be 'minjerk' or 'linear'; got {profile!r}")
    if int(repeats) < 1:
      raise ValueError("repeats must be >= 1")
    self._poses       = raw
    self._move        = float(move_s)
    self._hold        = float(hold_s)
    self._relative    = bool(relative)
    self._return_home = bool(return_home)
    self._profile     = profile
    self._repeats     = int(repeats)
    # (t_start, q_from, q_to) per move; holds are the gaps between moves.
    self._moves: list[tuple[float, np.ndarray, np.ndarray]] = []
    self._q_start: np.ndarray | None = None

  def reset(self, scene_or_q0: Any) -> None:
    q0 = _start_qpos(scene_or_q0)
    if self._poses.shape[1] != q0.shape[0]:
      raise ValueError(f"poses have {self._poses.shape[1]} joints; the arm has {q0.shape[0]}")
    targets = [q0 + p if self._relative else p.copy() for p in self._poses]
    waypoints: list[np.ndarray] = []
    for _ in range(self._repeats):
      for q in targets:
        waypoints.append(q)
        if self._return_home:
          waypoints.append(q0.copy())
    if not self._return_home:
      waypoints.append(q0.copy())
    self._q_start = q0.copy()
    self._moves   = []
    t, prev = 0.0, q0.copy()
    for q in waypoints:
      self._moves.append((t, prev, q))
      t   += self._move + self._hold
      prev = q

  @property
  def duration_s(self) -> float:
    """Seconds until the sequence is back at the start and has held there."""
    return len(self._moves) * (self._move + self._hold)

  def _shape(self, s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    if self._profile == "linear":
      return s
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)

  def target_at(self, t: float) -> np.ndarray:
    """Joint target at ``t`` seconds since :meth:`reset` (pure)."""
    if self._q_start is None:
      raise RuntimeError("PoseSequence.target_at called before reset")
    q = self._q_start
    for t0, q_from, q_to in self._moves:
      if t < t0:
        break
      q = q_from + self._shape((t - t0) / self._move) * (q_to - q_from)
    return cast(np.ndarray, np.asarray(q, dtype=np.float64))

  def act(self, obs: RuntimeObservation) -> Action:
    return Action(obs, q=self.target_at(obs.t))


class _Tip:
  """Where the tip is for a joint vector, by Pinocchio, in the arm frame.

  ``model`` is a URDF, by default the repository's; ``dq_dir`` has the
  ``fk_dq.json`` with the zero offsets of this arm, if there is one.
  """

  def __init__(self, model: str | None, dq_dir: str | None) -> None:
    from ..common import FK_MODEL_PATH
    from ..common.fk import FK, load_fk_dq

    self._fk = FK(model or FK_MODEL_PATH)
    self._dq = None if dq_dir is None else np.asarray(load_fk_dq(dq_dir), dtype=np.float64).reshape(5)

  def __call__(self, q: np.ndarray) -> np.ndarray:
    return np.asarray(self._fk(q[:5], self._dq), dtype=np.float64).reshape(3)

  def jacobian(self, q: np.ndarray) -> np.ndarray:
    """``(3, 5)``: the jaw does not move the tip."""
    return np.asarray(self._fk.jacobian(q[:5], self._dq), dtype=np.float64)


class FigureEight:
  """Trace a figure-eight with the tip, solved to joints by position-only IK.

  The curve is a lemniscate of Gerono in a plane through ``center`` (arm
  frame, metres; default: wherever the tip is at :meth:`reset`), so the loop
  starts where the arm already is::

      a(t) = 2*pi*t/period_s
      u    = width_m/2  * sin(a)               # across the plane
      v    = height_m/2 * sin(2a)              # up the plane (two lobes)

  ``plane`` picks the axes ``(u, v)``: ``"yz"`` (default) is the vertical
  plane facing the arm, ``"xy"`` the horizontal one, ``"xz"`` the vertical
  plane through the base. The amplitude ramps in smoothly over ``ramp_s`` so
  the first setpoint does not demand a step in tip velocity.

  The tip has three positional degrees of freedom and the positioning chain
  five, so the IK is damped least squares with a null-space pull back toward
  the start pose -- it keeps the wrist where it began instead of wandering
  along the redundancy. The jaw holds its start value. Each solve is
  warm-started from the previous one.

  With ``cartesian`` the policy solves nothing and sends the tip's position
  instead, for the daemon to find the joints with its own model of the arm.
  """

  _AXES = {"yz": (1, 2), "xy": (0, 1), "xz": (0, 2)}

  def __init__(
    self,
    width_m: float = 0.12,
    height_m: float = 0.06,
    period_s: float = 4.0,
    plane: str = "yz",
    center: Any = None,
    ramp_s: float = 1.0,
    fk_model: str | None = None,
    dq_dir: str | None = None,
    cartesian: bool = False,
  ) -> None:
    self.action_space = "cartesian/arm" if cartesian else "joints"
    if plane not in self._AXES:
      raise ValueError(f"plane must be one of {sorted(self._AXES)}; got {plane!r}")
    if period_s <= 0 or width_m < 0 or height_m < 0 or ramp_s < 0:
      raise ValueError("period_s must be positive; width_m, height_m, ramp_s non-negative")
    self._w, self._h, self._period, self._ramp = float(width_m), float(height_m), float(period_s), float(ramp_s)
    self._axes                                 = self._AXES[plane]
    center                                     = _param(center)
    self._center_cfg = None if center is None else np.asarray(center, dtype=np.float64).reshape(3)
    self._center: np.ndarray | None = None
    self._fk_model, self._dq_dir = fk_model, dq_dir
    self._tracker: Any = None
    self._q0 = np.zeros(0)
    self._q  = np.zeros(0)

  def reset(self, scene_or_q0: Any) -> None:
    self._center = self._center_cfg
    if self.action_space != "joints":
      return                         # around where the first observation has the tip

    if self._tracker is None:
      self._tracker = _Tip(self._fk_model, self._dq_dir)
    self._q0     = _start_qpos(scene_or_q0).copy()
    self._q      = self._q0.copy()
    self._center = self._tracker(self._q0) if self._center_cfg is None else self._center_cfg

  def tip_at(self, t: float) -> np.ndarray:
    """Cartesian tip target (arm frame, m) at ``t`` seconds since :meth:`reset`."""
    if self._center is None:
      raise RuntimeError("FigureEight.tip_at called before reset")
    t    = max(0.0, float(t))
    s    = 1.0 if self._ramp == 0 or t >= self._ramp else (t / self._ramp) ** 2 * (3 - 2 * t / self._ramp)
    a    = 2.0 * np.pi * t / self._period
    p    = self._center.copy()
    u, v = self._axes
    p[u] += s * 0.5 * self._w * np.sin(a)
    p[v] += s * 0.5 * self._h * np.sin(2.0 * a)
    return p

  def solve(self, p: np.ndarray, *, iters: int = 30, tol_m: float = 1e-6, damping: float = 1e-3) -> np.ndarray:
    """Joint vector putting the tip at ``p``, warm-started from the last solve."""
    q    = self._q.copy()
    n    = 5
    pull = 0.1
    for _ in range(iters):
      err = p - self._tracker(q)
      if np.linalg.norm(err) < tol_m:
        break
      J    = self._tracker.jacobian(q)                                   # (3, 5)
      JJt  = J @ J.T + damping ** 2 * np.eye(3)
      Jpin = J.T @ np.linalg.solve(JJt, np.eye(3))                       # (5, 3)
      null = (np.eye(n) - Jpin @ J) @ (pull * (self._q0[:n] - q[:n]))
      q[:n] += Jpin @ err + null
    self._q = q
    return q

  def target_at(self, t: float) -> np.ndarray:
    """Joint target at ``t`` seconds since :meth:`reset`."""
    return self.solve(self.tip_at(t)).copy()

  def act(self, obs: RuntimeObservation) -> Action:
    if self.action_space == "joints":
      return Action(obs, q=self.target_at(obs.t))
    if self._center is None:
      self._center = np.asarray(obs.modalities["tip/arm"], dtype=np.float64)
    return Action(obs, arm_pos=self.tip_at(obs.t))
