"""Cartesian workspace envelope: a box the end-effector may not leave.

The control loop's other safety layer (``ControlLoop._safety_limit``) is
joint-space: it clamps each joint into its own range. That says nothing about
where the *tip* ends up, and a joint-legal pose can still put the gripper
through the mat, off the table edge, or into the camera rig. This module adds
the Cartesian half:

* a **box**, ``lower``/``upper`` in metres, in the arm-base frame — the frame
  FK natively lands in;
* a **slowdown margin** (``workspace_margin_m``): inside the box but within
  that distance of a wall, the
  commanded Cartesian step is scaled down, reaching exactly zero *at* the
  wall, so the arm decelerates into the boundary instead of being clipped at
  it. The scale is a single scalar applied to the whole joint step, so the
  motion's direction is preserved -- clamping per-axis would bend the path
  sideways along the wall, which is a different (and surprising) motion than
  the policy asked for;
* a **breach check**: if the *measured* tip is outside the box the envelope is
  already violated -- nothing the limiter does to the next command can undo
  that -- so it is reported as a breach and the loop latches an e-stop that
  only an explicit ``release()`` clears;
* an optional **home funnel** (``workspace_funnel_m``): the box is widened to
  the convex hull of itself and a small cube around the tip at the arm's home
  (rest) pose. A box set *in front of* a folded rest pose does not contain it,
  and with the box alone the arm could neither leave home (it would breach on
  the first tick) nor return to it (the limiter stops it at the wall). The
  funnel is the corridor between the two, tapering from the box down to the
  rest pose, so a run can start and end at home while the rest of the motion
  is still confined to the box.

Only the outward component of a step is limited. A command that moves *away*
from a near wall is never slowed, so the arm can always retreat from (and be
released out of) a boundary it is pressed against.

The tip position comes from the same Pinocchio FK the offline pipeline uses
(:mod:`chuck_dreamer.common.fk`), so "where the arm is" means the same thing
online and in the recorded trajectories. FK covers the five positioning
joints; the jaw does not move the tip and is passed through untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from omegaconf import DictConfig, OmegaConf

__all__ = [
  "EeTracker", "WorkspaceBox", "WorkspaceFunnel", "WorkspaceLimiter", "WorkspaceLimit",
  "WorkspaceRegion", "build_ee_tracker", "build_workspace_limiter",
]

# FK positions the tip from the first five joints; the jaw (joint 6) does not.
N_POSITIONING_JOINTS = 5


@dataclass(frozen=True)
class WorkspaceBox:
  """An axis-aligned box in the arm-base frame, metres.

  Held as the per-axis minimum and maximum. Config states the box as the two
  opposite corners that span it, which :meth:`from_corners` sorts into this
  form -- a corner pair is the natural way to write a box down, but every
  reader here wants "which way is out on this axis".
  """

  lower: np.ndarray   # (3,) metres, arm frame; per-axis minimum
  upper: np.ndarray   # (3,) metres, arm frame; per-axis maximum

  def __post_init__(self) -> None:
    object.__setattr__(self, "lower", np.asarray(self.lower, dtype=np.float64).reshape(3))
    object.__setattr__(self, "upper", np.asarray(self.upper, dtype=np.float64).reshape(3))
    if np.any(self.upper <= self.lower):
      raise ValueError(f"workspace box is empty on some axis: lower={self.lower.tolist()} upper={self.upper.tolist()}")

  @classmethod
  def from_corners(cls, a, b) -> "WorkspaceBox":
    """The box spanned by two opposite corners, given in either order."""
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    return cls(lower=np.minimum(a, b), upper=np.maximum(a, b))

  def contains(self, p: np.ndarray, *, tol: float = 0.0) -> bool:
    """Whether ``p`` (arm frame, metres) is inside, allowing ``tol`` slop."""
    p = np.asarray(p, dtype=np.float64)
    return bool(np.all(p >= self.lower - tol) and np.all(p <= self.upper + tol))

  def outside_by(self, p: np.ndarray) -> float:
    """How far outside the box ``p`` is (metres); ``0.0`` when inside."""
    p = np.asarray(p, dtype=np.float64)
    return float(np.max(np.maximum(np.maximum(self.lower - p, p - self.upper), 0.0)))

  @property
  def halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
    """The box as ``A @ p <= b``: one unit outward normal per wall."""
    eye = np.eye(3)
    return np.vstack([-eye, eye]), np.concatenate([-self.lower, self.upper])


class WorkspaceRegion(Protocol):
  """What the limiter needs of an envelope: a convex region in the arm frame.

  ``halfspaces`` is the region as ``A @ p <= b`` with *unit* outward normals,
  so ``b - A @ p`` is the distance to each wall -- the quantity the slowdown
  ramp is measured in.
  """

  @property
  def halfspaces(self) -> tuple[np.ndarray, np.ndarray]: ...
  def contains(self, p: np.ndarray, *, tol: float = 0.0) -> bool: ...
  def outside_by(self, p: np.ndarray) -> float: ...


@dataclass(frozen=True)
class WorkspaceFunnel:
  """The box widened by a funnel down to the tip's home (rest) position.

  The region is the convex hull of the box's eight corners and of a cube of
  half-width ``radius_m`` around ``home`` (the tip at the home pose). With home
  outside the box that hull is the box plus a tapered corridor reaching back
  to the rest pose; with home inside it is the box, grown by at most
  ``radius_m`` around home.

  The cube (rather than the bare point) is what lets the arm actually *sit*
  at home: the measured rest pose never reproduces the configured one
  exactly, and a region that ends in a point would put every real start a
  hair outside it -- an immediate breach. It also gives the corridor some
  width for the arc a joint-space move to or from home traces, which is not
  the straight line between the two.

  The hull is convex, so it carries the same guarantees as the box: the
  limiter's straight-line taper keeps a step inside it, and a region that
  contains both endpoints of a move contains the straight path between them.
  """

  box:      WorkspaceBox
  home:     np.ndarray   # (3,) tip at the home pose, arm frame, metres
  radius_m: float

  def __post_init__(self) -> None:
    from scipy.spatial import ConvexHull  # lazy: only funnel users pay for it

    if not self.radius_m > 0.0:
      raise ValueError(f"workspace funnel radius must be positive; got {self.radius_m}")
    home = np.asarray(self.home, dtype=np.float64).reshape(3)
    object.__setattr__(self, "home", home)

    signs   = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    lo, hi  = self.box.lower, self.box.upper
    corners = lo + (signs > 0) * (hi - lo)
    points  = np.vstack([corners, home + self.radius_m * signs])

    # Qhull triangulates each face, so a flat wall arrives as several facets
    # with the same plane; collapse them so the per-tick check stays small.
    eq     = ConvexHull(points).equations          # n . p + c <= 0, |n| = 1
    eq     = np.unique(np.round(eq, 12), axis=0)
    object.__setattr__(self, "_A", eq[:, :3].copy())
    object.__setattr__(self, "_b", -eq[:, 3].copy())

  @property
  def halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
    return self._A, self._b  # type: ignore[attr-defined]

  def contains(self, p: np.ndarray, *, tol: float = 0.0) -> bool:
    """Whether ``p`` (arm frame, metres) is inside, allowing ``tol`` slop."""
    A, b = self.halfspaces
    return bool(np.all(A @ np.asarray(p, dtype=np.float64) <= b + tol))

  def outside_by(self, p: np.ndarray) -> float:
    """How far outside the region ``p`` is (metres); ``0.0`` when inside.

    The largest wall violation: exact when one wall is crossed, a lower bound
    on the true distance past an edge or corner -- the same convention as
    :meth:`WorkspaceBox.outside_by`.
    """
    A, b = self.halfspaces
    return float(max(np.max(A @ np.asarray(p, dtype=np.float64) - b), 0.0))


class EeTracker:
  """Evaluates the tip position for a joint vector, via Pinocchio FK.

  Not thread-safe -- :class:`~chuck_dreamer.common.fk.FK` holds mutable Pinocchio ``Data``
  """

  def __init__(self, fk: Any, *, dq: np.ndarray | None = None) -> None:
    self._fk = fk
    self._dq = None if dq is None else np.asarray(dq, dtype=np.float64).reshape(N_POSITIONING_JOINTS)

  def __call__(self, q: np.ndarray) -> np.ndarray:
    """Tip position (arm frame, metres) for a full joint vector."""
    return np.asarray(self._fk(self.positioning(q), self._dq), dtype=np.float64).reshape(3)

  def jacobian(self, q: np.ndarray) -> np.ndarray:
    """Positional Jacobian at ``q``, for the five positioning joints."""
    return np.asarray(self._fk.jacobian(self.positioning(q), self._dq), dtype=np.float64)

  def chain(self, q: np.ndarray) -> np.ndarray:
    """``(6, 3)`` positions of the five joint frames and the tip, arm frame, metres."""
    return np.asarray(self._fk.fk_chain(self.positioning(q), self._dq), dtype=np.float64)

  def positioning(self, q: np.ndarray) -> np.ndarray:
    """The five FK joints of ``q``, zero-padded if the arm reports fewer."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.size >= N_POSITIONING_JOINTS:
      return q[:N_POSITIONING_JOINTS]
    padded          = np.zeros(N_POSITIONING_JOINTS, dtype=np.float64)
    padded[:q.size] = q
    return padded


@dataclass(frozen=True)
class WorkspaceLimit:
  """What the limiter did to one tick's command, for telemetry."""

  scale: float          # 1.0 = untouched, 0.0 = fully held
  breach_m: float       # how far the *measured* tip is outside the box
  ee_pos: np.ndarray    # (3,) measured tip, arm frame, metres

  @property
  def limited(self) -> bool:
    return self.scale < 1.0

  @property
  def breached(self) -> bool:
    return self.breach_m > 0.0


class WorkspaceLimiter:
  """Scales joint commands so the tip decelerates to a stop at the envelope wall.

  The envelope is a :class:`WorkspaceBox` or, with a home funnel, a
  :class:`WorkspaceFunnel`; the limiter only sees its walls.

  One instance per control loop; ``limit`` is called on the control thread
  every tick and must stay cheap (it is two Pinocchio calls plus arithmetic).
  Not thread-safe -- :class:`~chuck_dreamer.common.fk.FK` holds mutable
  Pinocchio ``Data``, and only the control thread touches this.
  """

  def __init__(
    self,
    fk: Any,
    region: WorkspaceRegion,
    *,
    margin_m: float = 0.05,
    dq: np.ndarray | None = None,
    verify_iters: int = 8,
  ) -> None:
    if margin_m <= 0.0:
      raise ValueError(f"workspace margin_m must be positive; got {margin_m}")
    # Accept either a raw FK or an already-built tracker, so the control loop
    # can hand over the one it logs from and the tick's FK is shared.
    self._tracker  = fk if isinstance(fk, EeTracker) else EeTracker(fk, dq=dq)
    self._region   = region
    self._margin   = float(margin_m)
    self._verify_iters = int(verify_iters)

  @property
  def region(self) -> WorkspaceRegion:
    """The envelope actually enforced: the box, or the box plus its funnel."""
    return self._region

  @property
  def box(self) -> WorkspaceBox:
    """The configured box (without any funnel)."""
    region = self._region
    return region.box if isinstance(region, WorkspaceFunnel) else region  # type: ignore[return-value]

  @property
  def margin_m(self) -> float:
    """Width of the slowdown ramp inside each wall, metres."""
    return self._margin

  @property
  def tracker(self) -> EeTracker:
    """The FK evaluator behind the envelope (shared with the control loop)."""
    return self._tracker

  def ee_pos(self, q: np.ndarray) -> np.ndarray:
    """Tip position (arm frame, metres) for a full joint vector."""
    return self._tracker(q)

  def _positioning(self, q: np.ndarray) -> np.ndarray:
    """The five FK joints of ``q``, zero-padded if the arm reports fewer."""
    return self._tracker.positioning(q)

  def limit(self, q_meas: np.ndarray, q_cmd: np.ndarray) -> tuple[np.ndarray, WorkspaceLimit]:
    """Constrain ``q_cmd`` against the box, given where the arm actually is.

    Returns the (possibly scaled-back) command and a :class:`WorkspaceLimit`
    describing the tick. The measured pose is the anchor: the step is
    ``q_cmd - q_meas``, its Cartesian effect is read off the Jacobian *at the
    measurement*, and the scale that keeps that effect inside the box is
    applied to the whole step. Scaling the step (rather than editing the
    endpoint) is what makes the constraint velocity-shaped -- the closer the
    tip is to a wall, the smaller the step it is allowed to take, so the
    commanded speed tapers to zero exactly at the boundary.

    A breach is reported, never "fixed": the returned command holds position,
    because the only correct response to being outside the envelope is to stop
    and let a human decide.
    """
    q_meas = np.asarray(q_meas, dtype=np.float64)
    q_cmd  = np.asarray(q_cmd,  dtype=np.float64)

    p        = self.ee_pos(q_meas)
    breach_m = self._region.outside_by(p)
    if breach_m > 0.0:
      return q_meas.copy(), WorkspaceLimit(scale=0.0, breach_m=breach_m, ee_pos=p)

    step = q_cmd - q_meas
    if not np.any(step):
      return q_cmd, WorkspaceLimit(scale=1.0, breach_m=0.0, ee_pos=p)

    # Cartesian displacement this step would produce, to first order.
    dp    = self._tracker.jacobian(q_meas) @ self._positioning(step)
    scale = self._verified(q_meas, step, self._scale_for(p, dp))
    return q_meas + scale * step, WorkspaceLimit(scale=scale, breach_m=0.0, ee_pos=p)

  def _verified(self, q_meas: np.ndarray, step: np.ndarray, scale: float) -> float:
    """``scale``, backed off until the scaled command's *actual* FK is inside.

    :meth:`_scale_for` works off the Jacobian, which is exact only in the
    limit: over a large joint step the tip's true path curves away from the
    linear prediction and can end up outside a box the first-order estimate
    said it would stay inside. At the rates this loop runs, one tick's step is
    small enough that the error is microscopic -- but "small enough" is a
    property of the configured velocity limit, not of the envelope, and a
    safety bound should not quietly depend on a limit set elsewhere.

    So the scaled endpoint is checked against real FK and halved until it
    holds. The loop terminates: ``scale = 0`` is the measured pose, which is
    inside by the breach check above, so the worst case is a hold.
    """
    for _ in range(self._verify_iters):
      if scale <= 0.0 or self._region.contains(self.ee_pos(q_meas + scale * step)):
        return scale
      scale *= 0.5
    return 0.0

  def _scale_for(self, p: np.ndarray, dp: np.ndarray) -> float:
    """Largest ``s`` in [0, 1] with ``p + s*dp`` inside the ramped envelope.

    Per wall: the outward part of the step may cover at most the remaining
    distance to that wall, damped by ``d / margin`` once inside the margin.
    The damping is what makes the limit a *velocity* constraint rather than a
    position clip -- at ``d = margin`` the step passes untouched, and it tapers
    linearly to zero as ``d -> 0``, so the tip converges on the wall without
    ever crossing it. The binding wall wins, and the single scalar is applied
    to every joint so the path keeps its direction. For the box the walls are
    the six axis planes; a funnel adds its slanted ones.
    """
    A, b = self._region.halfspaces
    # Distance to each wall (clamped: a point already past a wall has no
    # travel left toward it) and the step's outward component against it.
    d     = np.maximum(b - A @ p, 0.0)
    move  = A @ dp
    out   = move > 0.0
    if not np.any(out):
      return 1.0
    # Allowed outward travel: the full step until the margin, then damped.
    budget = d[out] * np.minimum(d[out] / self._margin, 1.0)
    scale  = float(np.min(np.minimum(budget / move[out], 1.0)))
    return max(0.0, min(1.0, scale))


# -- construction from config -------------------------------------------------


def _corners(value) -> tuple[np.ndarray, np.ndarray]:
  """The two ``[x, y, z]`` corners of a ``workspace`` config value."""
  raw = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
  arr = np.asarray(raw, dtype=np.float64)
  if arr.shape != (2, 3):
    raise ValueError(
      f"runtime.control_loop.safety.workspace must be the two opposite corners of the "
      f"box, [[x, y, z], [x, y, z]] in metres; got shape {arr.shape}")
  return arr[0], arr[1]


def build_ee_tracker(cfg: DictConfig) -> EeTracker:
  """Build the FK tip evaluator from the ``fk`` config block.

  Unconditional: unlike the envelope there is nothing to opt into, since the
  URDF and the per-arm zero offsets are rig facts the runtime always has. The
  control loop logs the tip from this on every tick.
  """
  from chuck_dreamer.common import FK_MODEL_PATH
  from chuck_dreamer.common.fk import FK, load_fk_dq

  fk_cfg = OmegaConf.select(cfg, "fk") or {}
  dq_dir = fk_cfg.get("dq_dir")
  return EeTracker(
    FK(fk_cfg.get("model") or FK_MODEL_PATH),
    dq=None if dq_dir is None else load_fk_dq(str(dq_dir)),
  )


def build_workspace_limiter(
  cfg: DictConfig, *, tracker: EeTracker | None = None, home_qpos: np.ndarray | None = None,
) -> WorkspaceLimiter | None:
  """Build the limiter from ``runtime.control_loop.safety.workspace``, or ``None``.

  ``tracker`` lets the caller hand over the FK evaluator it already built, so
  the envelope and the tip telemetry share one Pinocchio ``Data``.

  No box means no Cartesian envelope, which is the default: the box is rig
  geometry and there is no safe value to guess. Stating one turns the envelope
  on -- there is no separate enable flag, because a box that is configured but
  switched off is a trap, reading as protection that is not there.

  The corners are arm-frame. A table-frame box would have to be rotated through
  ``table_to_arm`` first, and how that transform reaches the runtime is not
  settled; convert the bounds yourself for now.

  ``control_loop.safety.workspace_funnel_m`` (metres, default off) widens the
  box with a :class:`WorkspaceFunnel` down to the tip at ``home_qpos``, so an
  arm that rests outside the box can still leave and return to its rest pose.
  The value is the half-width of the cube kept around the home tip.
  """
  ws = OmegaConf.select(cfg, "control_loop.safety.workspace")
  if ws is None:
    return None

  box     = WorkspaceBox.from_corners(*_corners(ws))
  tracker = tracker if tracker is not None else build_ee_tracker(cfg)

  region: WorkspaceRegion = box
  funnel = OmegaConf.select(cfg, "control_loop.safety.workspace_funnel_m")
  if funnel is not None:
    if home_qpos is None:
      raise ValueError(
        "runtime.control_loop.safety.workspace_funnel_m needs the arm's home pose "
        "to anchor the funnel, and none was given")
    region = WorkspaceFunnel(box, home=tracker(np.asarray(home_qpos)), radius_m=float(funnel))

  return WorkspaceLimiter(
    tracker, region,
    margin_m=float(OmegaConf.select(cfg, "control_loop.safety.workspace_margin_m") or 0.05),
  )
