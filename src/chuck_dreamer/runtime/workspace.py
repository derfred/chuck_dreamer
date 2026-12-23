"""Cartesian workspace envelope: a box the end-effector may not leave.

The control loop's other safety layer (``rust/core/src/safety.rs``) is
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
* an **inset** (``workspace_inset_m``): the taper stops that far inside each
  wall, so encoder noise and servo lag at rest do not read as outside;
* a **breach check**: a *measured* tip more than ``workspace_breach_tol_m``
  outside latches an e-stop that only ``release()`` clears. Within the
  tolerance the tip counts as on the wall: it may slide or retreat, not go
  further out;
* an optional **home funnel** (``workspace_funnel_m``): a corridor through one
  box face to a cube around the tip at the rest pose, for a rest pose outside
  the box. It lies entirely outside the box.

Only the outward component of a step is limited. A command that moves *away*
from a near wall is never slowed, so the arm can always retreat from (and be
released out of) a boundary it is pressed against.

This module describes the envelope and builds it from config; the arithmetic
runs in ``chuck_rt`` (``rust/core/src/workspace.rs``), on the control thread.

The tip position comes from the same URDF and zero offsets as the offline
pipeline's Pinocchio FK (:mod:`chuck_dreamer.common.fk`); a test holds the two
to each other, so "where the arm is" means the same thing online and in the
recorded trajectories. FK covers the five positioning joints; the jaw does not
move the tip and is passed through untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

import chuck_rt
import numpy as np
from omegaconf import DictConfig, OmegaConf

__all__ = [
  "ConvexPiece", "EeTracker", "WorkspaceBox", "WorkspaceFunnel", "WorkspaceLimiter", "WorkspaceLimit",
  "WorkspaceRegion", "build_ee_tracker", "build_workspace_limiter",
]

logger = logging.getLogger(__name__)

# FK positions the tip from the first five joints; the jaw (joint 6) does not.
N_POSITIONING_JOINTS = 5

# Box faces by name: axis index and outward sign.
FACES = {"x-": (0, -1), "x+": (0, +1), "y-": (1, -1), "y+": (1, +1), "z-": (2, -1), "z+": (2, +1)}


@dataclass(frozen=True)
class ConvexPiece:
  """One convex part of an envelope: ``A @ p <= b``, one *unit* outward normal per wall.

  ``b - A @ p`` is then the distance to each wall, the quantity the slowdown
  ramp is measured in. ``open`` marks walls that are an interface to another
  piece of the same envelope rather than a hazard: they bound membership but
  are not ramped, so the tip can pass from one piece into the next at speed.
  """

  A:    np.ndarray                 # (n, 3)
  b:    np.ndarray                 # (n,)
  open: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))  # (n,) bool; empty: all closed

  def __post_init__(self) -> None:
    A = np.asarray(self.A, dtype=np.float64).reshape(-1, 3)
    object.__setattr__(self, "A", A)
    object.__setattr__(self, "b", np.asarray(self.b, dtype=np.float64).reshape(len(A)))
    op = np.asarray(self.open, dtype=bool).reshape(-1)
    op = np.zeros(len(A), dtype=bool) if op.size == 0 else op.reshape(len(A))
    object.__setattr__(self, "open", op)

  def outside_by(self, p: np.ndarray) -> float:
    """Largest wall violation (metres); ``0.0`` when inside."""
    return float(max(np.max(self.A @ np.asarray(p, dtype=np.float64) - self.b), 0.0))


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
    """The box as ``A @ p <= b``: one unit outward normal per wall, ordered x-, y-, z-, x+, y+, z+."""
    eye = np.eye(3)
    return np.vstack([-eye, eye]), np.concatenate([-self.lower, self.upper])

  def wall_index(self, face: str) -> int:
    """Row of ``face`` (``"x-"`` ... ``"z+"``) in :attr:`halfspaces`."""
    axis, sign = FACES[face]
    return axis if sign < 0 else 3 + axis

  def face_corners(self, face: str) -> np.ndarray:
    """``(4, 3)`` corners of one face."""
    axis, sign = FACES[face]
    others     = [a for a in range(3) if a != axis]
    plane      = self.lower[axis] if sign < 0 else self.upper[axis]
    out        = []
    for u in (self.lower[others[0]], self.upper[others[0]]):
      for v in (self.lower[others[1]], self.upper[others[1]]):
        c = np.empty(3)
        c[axis], c[others[0]], c[others[1]] = plane, u, v
        out.append(c)
    return np.asarray(out)

  @property
  def pieces(self) -> tuple[ConvexPiece, ...]:
    A, b = self.halfspaces
    return (ConvexPiece(A, b),)


class WorkspaceRegion(Protocol):
  """What the limiter needs of an envelope: a union of convex pieces, arm frame.

  ``contains`` / ``outside_by`` are over the union: a point is inside if any
  piece holds it, and its distance outside is the smallest over the pieces.
  """

  @property
  def pieces(self) -> tuple[ConvexPiece, ...]: ...
  def contains(self, p: np.ndarray, *, tol: float = 0.0) -> bool: ...
  def outside_by(self, p: np.ndarray) -> float: ...


def outside_faces(box: WorkspaceBox, p: np.ndarray) -> dict[str, float]:
  """The faces of ``box`` that ``p`` lies beyond, with how far beyond (metres)."""
  p   = np.asarray(p, dtype=np.float64)
  out = {}
  for face, (axis, sign) in FACES.items():
    gap = (box.lower[axis] - p[axis]) if sign < 0 else (p[axis] - box.upper[axis])
    if gap > 0:
      out[face] = float(gap)
  return out


def choose_funnel_face(box: WorkspaceBox, home: np.ndarray, face: str | None = None) -> str | None:
  """The box face the funnel corridor enters through, or ``None`` if home is inside.

  An explicit ``face`` must be one home lies beyond. Otherwise the face home
  is farthest beyond, skipping the floor (``z-``, the table) if there is another.
  """
  beyond = outside_faces(box, home)
  if not beyond:
    return None
  if face is not None:
    if face not in FACES:
      raise ValueError(f"workspace_funnel_face must be one of {sorted(FACES)}; got {face!r}")
    if face not in beyond:
      raise ValueError(
        f"workspace_funnel_face {face!r}: the home tip {np.round(home, 4).tolist()} is not beyond "
        f"that face of the box; it is beyond {sorted(beyond)}")
    return face
  candidates = {f: g for f, g in beyond.items() if f != "z-"} or beyond
  return max(candidates, key=candidates.__getitem__)


def _hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Convex hull of ``points`` as ``A @ p <= b`` with unit normals, coplanar facets merged."""
  from scipy.spatial import ConvexHull  # lazy: only funnel users pay for it

  # Qhull triangulates each face, so a flat wall arrives as several facets
  # with the same plane; collapse them so the per-tick check stays small.
  eq = ConvexHull(points).equations          # n . p + c <= 0, |n| = 1
  eq = np.unique(np.round(eq, 12), axis=0)
  return eq[:, :3].copy(), -eq[:, 3].copy()


@dataclass(frozen=True)
class WorkspaceFunnel:
  """The box plus a corridor down to the tip's home (rest) position.

  The corridor is the convex hull of one box face (see
  :func:`choose_funnel_face`) and a cube of half-width ``radius_m`` around
  ``home``, cut at the face's plane, so it adds only space outside the box.
  The face is an *open* wall of both pieces: the tip crosses it at speed. The
  cube absorbs the gap between the measured and configured rest pose and the
  arc of a joint-space move. With home inside the box the envelope is the box.
  """

  box:      WorkspaceBox
  home:     np.ndarray   # (3,) tip at the home pose, arm frame, metres
  radius_m: float
  face:     str | None = None
  _pieces:  tuple[ConvexPiece, ...] = field(init=False, repr=False, compare=False, default=())

  def __post_init__(self) -> None:
    if not self.radius_m > 0.0:
      raise ValueError(f"workspace funnel radius must be positive; got {self.radius_m}")
    home = np.asarray(self.home, dtype=np.float64).reshape(3)
    object.__setattr__(self, "home", home)
    face = choose_funnel_face(self.box, home, self.face)
    object.__setattr__(self, "face", face)

    A_box, b_box = self.box.halfspaces
    if face is None:
      object.__setattr__(self, "_pieces", (ConvexPiece(A_box, b_box),))
      return

    # The box, with the entry face open.
    box_open = np.zeros(len(b_box), dtype=bool)
    box_open[self.box.wall_index(face)] = True

    # The corridor: hull(face corners, home cube), cut at the face plane. The
    # cut is the corridor's open wall, the face seen from the other side.
    signs   = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    A_c, b_c = _hull(np.vstack([self.box.face_corners(face), home + self.radius_m * signs]))
    w        = self.box.wall_index(face)
    n_cut, c_cut = -A_box[w], -b_box[w]          # the face plane, outward from the corridor
    keep     = ~((np.abs(A_c - n_cut).max(axis=1) < 1e-9) & (np.abs(b_c - c_cut) < 1e-9))
    A_c      = np.vstack([A_c[keep], n_cut])
    b_c      = np.append(b_c[keep], c_cut)
    c_open   = np.zeros(len(b_c), dtype=bool)
    c_open[-1] = True

    object.__setattr__(self, "_pieces", (
      ConvexPiece(A_box, b_box, box_open),
      ConvexPiece(A_c, b_c, c_open),
    ))

  @property
  def pieces(self) -> tuple[ConvexPiece, ...]:
    return self._pieces

  def contains(self, p: np.ndarray, *, tol: float = 0.0) -> bool:
    """Whether ``p`` (arm frame, metres) is inside, allowing ``tol`` slop."""
    return self.outside_by(p) <= tol

  def outside_by(self, p: np.ndarray) -> float:
    """How far outside the envelope ``p`` is (metres); ``0.0`` when inside.

    The smallest over the pieces of each piece's largest wall violation:
    exact when one wall is crossed, a lower bound on the true distance past an
    edge or corner -- the same convention as :meth:`WorkspaceBox.outside_by`.
    """
    return min(piece.outside_by(p) for piece in self.pieces)


class EeTracker:
  """The tip position for a joint vector, via the arm model in ``chuck_rt``.

  Immutable, so any number of threads may share one.
  """

  def __init__(self, fk: chuck_rt.ArmFk) -> None:
    self.native = fk

  def __call__(self, q: np.ndarray) -> np.ndarray:
    """Tip position (arm frame, metres) for a full joint vector."""
    return self.native(self.positioning(q))

  def jacobian(self, q: np.ndarray) -> np.ndarray:
    """Positional Jacobian at ``q``, for the five positioning joints."""
    return self.native.jacobian(self.positioning(q))

  def chain(self, q: np.ndarray) -> np.ndarray:
    """``(6, 3)`` positions of the five joint frames and the tip, arm frame, metres."""
    return self.native.chain(self.positioning(q))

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
  breach_m: float       # how far the *measured* tip is outside the envelope
  ee_pos: np.ndarray    # (3,) measured tip, arm frame, metres
  breached: bool        # whether breach_m is beyond the tolerance

  @property
  def limited(self) -> bool:
    return self.scale < 1.0


class WorkspaceLimiter:
  """Scales joint commands so the tip decelerates to a stop short of the envelope wall.

  The envelope is a :class:`WorkspaceBox` or, with a home funnel, a
  :class:`WorkspaceFunnel`; the limiter only sees its convex pieces.

  ``margin_m``: width of the slowdown ramp inside each wall.
  ``inset_m``: the taper stops that far inside each closed wall.
  ``breach_tol_m``: how far outside the measured tip may be before it is a breach.

  The arithmetic is ``rust/core/src/workspace.rs``. The control loop runs
  ``native`` on its own thread; :meth:`limit` is the same step for everyone else.
  """

  def __init__(
    self,
    tracker: EeTracker,
    region: WorkspaceRegion,
    *,
    margin_m: float = 0.05,
    inset_m: float = 0.0,
    breach_tol_m: float = 0.0,
  ) -> None:
    self.tracker      = tracker        # the FK behind the envelope
    self.region       = region         # the envelope enforced: the box, or the box plus its funnel
    self.margin_m     = float(margin_m)
    self.inset_m      = float(inset_m)
    self.breach_tol_m = float(breach_tol_m)
    self.native       = chuck_rt.WorkspaceLimiter(
      tracker.native, [(p.A, p.b, p.open.tolist()) for p in region.pieces],
      margin_m=self.margin_m, inset_m=self.inset_m, breach_tol_m=self.breach_tol_m)

  @property
  def box(self) -> WorkspaceBox:
    """The configured box (without any funnel)."""
    region = self.region
    return region.box if isinstance(region, WorkspaceFunnel) else region  # type: ignore[return-value]

  def ee_pos(self, q: np.ndarray) -> np.ndarray:
    """Tip position (arm frame, metres) for a full joint vector."""
    return self.tracker(q)

  def limit(self, q_meas: np.ndarray, q_cmd: np.ndarray) -> tuple[np.ndarray, WorkspaceLimit]:
    """Constrain ``q_cmd`` against the envelope, given where the arm actually is.

    Returns the (possibly scaled-back) command and a :class:`WorkspaceLimit`
    describing the tick. The whole step ``q_cmd - q_meas`` is scaled, so the
    path keeps its direction and the commanded speed tapers to zero just
    inside the boundary.

    A breach is reported, never "fixed": the returned command holds position,
    because the only correct response to being outside the envelope is to stop
    and let a human decide.
    """
    q, scale, breach_m, breached, ee = self.native.limit(q_meas, q_cmd)
    return q, WorkspaceLimit(scale=scale, breach_m=breach_m, ee_pos=ee, breached=breached)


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
  from chuck_dreamer.common.fk import load_fk_dq

  fk_cfg = OmegaConf.select(cfg, "fk") or {}
  dq_dir = fk_cfg.get("dq_dir")
  return EeTracker(chuck_rt.ArmFk(
    fk_cfg.get("model") or FK_MODEL_PATH,
    None if dq_dir is None else load_fk_dq(str(dq_dir)),
  ))


def build_workspace_limiter(
  cfg: DictConfig, *, tracker: EeTracker | None = None, home_qpos: np.ndarray | None = None,
) -> WorkspaceLimiter | None:
  """Build the limiter from ``runtime.control_loop.safety.workspace``, or ``None``.

  ``tracker`` lets the caller hand over the FK evaluator it already built, so
  the envelope and the tip telemetry share one arm model.

  No box means no Cartesian envelope, which is the default: the box is rig
  geometry and there is no safe value to guess. Stating one turns the envelope
  on -- there is no separate enable flag, because a box that is configured but
  switched off is a trap, reading as protection that is not there.

  The corners are arm-frame. A table-frame box would have to be rotated through
  ``table_to_arm`` first, and how that transform reaches the runtime is not
  settled; convert the bounds yourself for now.

  ``workspace_funnel_m`` / ``workspace_funnel_face`` add a
  :class:`WorkspaceFunnel` to the tip at ``home_qpos``.
  """
  ws = OmegaConf.select(cfg, "control_loop.safety.workspace")
  if ws is None:
    return None

  def opt(key: str, default):
    v = OmegaConf.select(cfg, f"control_loop.safety.{key}")
    return default if v is None else v

  box     = WorkspaceBox.from_corners(*_corners(ws))
  tracker = tracker if tracker is not None else build_ee_tracker(cfg)

  region: WorkspaceRegion = box
  funnel = OmegaConf.select(cfg, "control_loop.safety.workspace_funnel_m")
  if funnel is not None:
    if home_qpos is None:
      raise ValueError(
        "runtime.control_loop.safety.workspace_funnel_m needs the arm's home pose "
        "to anchor the funnel, and none was given")
    face   = OmegaConf.select(cfg, "control_loop.safety.workspace_funnel_face")
    region = WorkspaceFunnel(box, home=tracker(np.asarray(home_qpos)), radius_m=float(funnel),
                             face=None if face is None else str(face))
    if region.face is None:
      logger.info("workspace funnel: the home tip is inside the box; no corridor needed")
    else:
      logger.info("workspace funnel: corridor from the home tip %s into the box through its %s face",
                  np.round(region.home, 4).tolist(), region.face)

  return WorkspaceLimiter(
    tracker, region,
    margin_m=float(opt("workspace_margin_m", 0.05)),
    inset_m=float(opt("workspace_inset_m", 0.0)),
    breach_tol_m=float(opt("workspace_breach_tol_m", 0.0)),
  )
