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
* an **inset** (``workspace_inset_m``): the taper aims that far *inside* each
  wall rather than at it. A tip that converges onto the wall itself sits on a
  knife edge: one encoder count (~0.5 mm at the tip) or a little servo lag
  reads as outside;
* a **breach check**: if the *measured* tip is outside the envelope by more
  than ``workspace_breach_tol_m`` it is already violated -- nothing the
  limiter does to the next command can undo that -- so it is reported as a
  breach and the loop latches an e-stop that only an explicit ``release()``
  clears. Within the tolerance the tip is treated as *on* the wall: it may
  slide along it or retreat, never move further out;
* an optional **home funnel** (``workspace_funnel_m``): a corridor from the
  box to a small cube around the tip at the arm's home (rest) pose. A box set
  *in front of* a folded rest pose does not contain it, and with the box alone
  the arm could neither leave home (it would breach on the first tick) nor
  return to it (the limiter stops it at the wall). The corridor enters the box
  through *one* face and lies entirely outside it, so it never opens space
  under, over or beside the box itself.

Only the outward component of a step is limited. A command that moves *away*
from a near wall is never slowed, so the arm can always retreat from (and be
released out of) a boundary it is pressed against.

The tip position comes from the same Pinocchio FK the offline pipeline uses
(:mod:`chuck_dreamer.common.fk`), so "where the arm is" means the same thing
online and in the recorded trajectories. FK covers the five positioning
joints; the jaw does not move the tip and is passed through untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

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

  def excess(self, p: np.ndarray, inset: float) -> float:
    """Signed violation of the piece shrunk by ``inset`` on its closed walls.

    Negative inside (the depth to the nearest inset wall), positive outside.
    Open walls are not inset: an interface has no clearance to keep.
    """
    return float(np.max(self.A @ np.asarray(p, dtype=np.float64) - self.b + inset * ~self.open))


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

  ``face`` names it explicitly; it must be a face home lies beyond. Otherwise:
  of the faces home lies beyond, the floor (``z-``) is passed over whenever
  there is another -- the floor is the table, and a corridor through it opens
  exactly the space the box exists to close -- and the rest are ranked by how
  far beyond them home is, farthest first: that is the direction the arm
  mostly has to travel to get home.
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

  The corridor is the convex hull of one box face and a cube of half-width
  ``radius_m`` around ``home`` (the tip at the home pose), cut off at that
  face's plane: it lies entirely on the outside of the face, so it adds the
  space between the box and home and nothing else. The envelope is the union
  of the two convex pieces, joined at the face. That face is an *open* wall
  of both pieces: the tip passes through it without slowing down.

  An earlier version used the convex hull of the box and the cube. With home
  below the floor and behind the box -- a folded rest pose on a table -- that
  hull's floor is a plane slanting from under home up to the box's far edge,
  and the space under most of the box became legal.

  The cube (rather than the bare point) is what lets the arm actually *sit*
  at home: the measured rest pose never reproduces the configured one
  exactly, and a region that ends in a point would put every real start a
  hair outside it -- an immediate breach. It also gives the corridor some
  width for the arc a joint-space move to or from home traces, which is not
  the straight line between the two.

  ``face`` picks the face the corridor enters through (see
  :func:`choose_funnel_face`). With home inside the box there is no corridor
  and the envelope is the box.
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
  breach_m: float       # how far the *measured* tip is outside the envelope
  ee_pos: np.ndarray    # (3,) measured tip, arm frame, metres
  tol_m: float = 0.0    # how far outside still counts as on the wall

  @property
  def limited(self) -> bool:
    return self.scale < 1.0

  @property
  def breached(self) -> bool:
    return self.breach_m > self.tol_m


class WorkspaceLimiter:
  """Scales joint commands so the tip decelerates to a stop short of the envelope wall.

  The envelope is a :class:`WorkspaceBox` or, with a home funnel, a
  :class:`WorkspaceFunnel`; the limiter only sees its convex pieces.

  ``inset_m`` is where the taper aims: that far inside each (closed) wall.
  ``breach_tol_m`` is how far outside the measured tip may be before it is a
  breach; up to there it counts as on the wall. Both default to 0 (aim at the
  wall, latch on any excursion); the runtime config sets them.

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
    inset_m: float = 0.0,
    breach_tol_m: float = 0.0,
    dq: np.ndarray | None = None,
    verify_iters: int = 8,
  ) -> None:
    if margin_m <= 0.0:
      raise ValueError(f"workspace margin_m must be positive; got {margin_m}")
    if inset_m < 0.0:
      raise ValueError(f"workspace inset_m must be >= 0; got {inset_m}")
    if breach_tol_m < 0.0:
      raise ValueError(f"workspace breach_tol_m must be >= 0; got {breach_tol_m}")
    # Accept either a raw FK or an already-built tracker, so the control loop
    # can hand over the one it logs from and the tick's FK is shared.
    self._tracker  = fk if isinstance(fk, EeTracker) else EeTracker(fk, dq=dq)
    self._region   = region
    self._margin   = float(margin_m)
    self._inset    = float(inset_m)
    self._tol      = float(breach_tol_m)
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
  def inset_m(self) -> float:
    """How far inside each wall the taper brings the tip to rest, metres."""
    return self._inset

  @property
  def breach_tol_m(self) -> float:
    """How far outside the envelope the measured tip may be before it is a breach, metres."""
    return self._tol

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
    """Constrain ``q_cmd`` against the envelope, given where the arm actually is.

    Returns the (possibly scaled-back) command and a :class:`WorkspaceLimit`
    describing the tick. The measured pose is the anchor: the step is
    ``q_cmd - q_meas``, its Cartesian effect is read off the Jacobian *at the
    measurement*, and the scale that keeps that effect inside the envelope is
    applied to the whole step. Scaling the step (rather than editing the
    endpoint) is what makes the constraint velocity-shaped -- the closer the
    tip is to a wall, the smaller the step it is allowed to take, so the
    commanded speed tapers to zero just inside the boundary.

    A breach is reported, never "fixed": the returned command holds position,
    because the only correct response to being outside the envelope is to stop
    and let a human decide.
    """
    q_meas = np.asarray(q_meas, dtype=np.float64)
    q_cmd  = np.asarray(q_cmd,  dtype=np.float64)

    p        = self.ee_pos(q_meas)
    breach_m = self._region.outside_by(p)
    if breach_m > self._tol:
      return q_meas.copy(), WorkspaceLimit(scale=0.0, breach_m=breach_m, ee_pos=p, tol_m=self._tol)

    step = q_cmd - q_meas
    if not np.any(step):
      return q_cmd, WorkspaceLimit(scale=1.0, breach_m=breach_m, ee_pos=p, tol_m=self._tol)

    # Cartesian displacement this step would produce, to first order. The tip
    # may be in more than one piece (where they join); any piece it is in may
    # carry the step, so the most permissive one wins.
    dp     = self._tracker.jacobian(q_meas) @ self._positioning(step)
    pieces = [pc for pc in self._region.pieces if pc.outside_by(p) <= self._tol]
    scale  = max(self._scale_for(pc, p, dp) for pc in pieces)
    scale  = self._verified(q_meas, step, scale, self._excess(p))
    q_out  = self._pulled_in(q_meas + scale * step)
    return q_out, WorkspaceLimit(scale=scale, breach_m=breach_m, ee_pos=p, tol_m=self._tol)

  def _excess(self, p: np.ndarray) -> float:
    """How far ``p`` is outside the inset envelope (negative: inside), metres."""
    return min(pc.excess(p, self._inset) for pc in self._region.pieces)

  def _pulled_in(self, q: np.ndarray, iters: int = 3) -> np.ndarray:
    """``q``, moved back onto the inset envelope if its tip lies past it.

    Only a command whose tip is in the band between the inset line and the
    wall (or within the breach tolerance beyond it) is touched, and only
    *inward*, by at most ``inset + tolerance``. Without this, holding there
    means commanding the measured pose, and a measurement that sits outside
    the command -- gravity sag, servo lag, an encoder count -- ratchets the
    arm outward by that much every tick until it breaches. Commanding the
    inset line instead is a fixed point: the arm settles that far inside the
    wall plus its sag, and stays.

    A least-squares joint correction along the most-violated wall's normal,
    checked against real FK; ``q`` unchanged if that does not improve it (a
    singular pose, say).
    """
    best   = q
    e_best = self._excess(self.ee_pos(q))
    cur    = q
    for _ in range(iters):
      p = self.ee_pos(cur)
      e = self._excess(p)
      if e <= 1e-9:
        return cur
      piece = min(self._region.pieces, key=lambda pc: pc.excess(p, self._inset))
      viol  = piece.A @ p - piece.b + self._inset * ~piece.open
      n     = piece.A[int(np.argmax(viol))]
      J     = self._tracker.jacobian(cur)
      dq    = np.linalg.pinv(J) @ (-(e + 1e-6) * n)
      cur   = np.asarray(cur, dtype=np.float64).copy()
      k     = min(cur.size, N_POSITIONING_JOINTS)
      cur[:k] += dq[:k]
      e_cur = self._excess(self.ee_pos(cur))
      if e_cur < e_best:
        best, e_best = cur, e_cur
    return best

  def _verified(self, q_meas: np.ndarray, step: np.ndarray, scale: float, excess_now: float) -> float:
    """``scale``, backed off until the scaled command's *actual* FK is acceptable.

    :meth:`_scale_for` works off the Jacobian, which is exact only in the
    limit: over a large joint step the tip's true path curves away from the
    linear prediction and can end up outside an envelope the first-order
    estimate said it would stay inside. And an open wall between two pieces
    is not ramped at all, so a step across it is only checked here.

    Acceptable means: inside the inset envelope, or -- for a tip already in
    the band between the inset and the wall, or within the breach tolerance
    beyond it -- no further out than it is now, so it can slide along the
    wall or retreat but never creep outward. The scaled endpoint is checked
    against real FK and halved until it holds. The loop terminates: ``scale =
    0`` is the measured pose, which meets the condition by definition, so the
    worst case is a hold.
    """
    bound = max(excess_now, 0.0) + 1e-12
    for _ in range(self._verify_iters):
      if scale <= 0.0 or self._excess(self.ee_pos(q_meas + scale * step)) <= bound:
        return scale
      scale *= 0.5
    return 0.0

  def _scale_for(self, piece: ConvexPiece, p: np.ndarray, dp: np.ndarray) -> float:
    """Largest ``s`` in [0, 1] with ``p + s*dp`` inside ``piece``'s ramped envelope.

    Per closed wall: the outward part of the step may cover at most the
    remaining distance to the inset line, damped by ``d / margin`` once inside
    the margin. The damping is what makes the limit a *velocity* constraint
    rather than a position clip -- at ``d = margin`` the step passes
    untouched, and it tapers linearly to zero as ``d -> 0``, so the tip
    converges on the inset line without crossing it. The binding wall wins,
    and the single scalar is applied to every joint so the path keeps its
    direction. Open walls (interfaces to another piece) are not ramped.
    """
    A, b = piece.A, piece.b
    # Distance to each inset wall (clamped: a point already past it has no
    # travel left toward it) and the step's outward component against it.
    d     = np.maximum(b - A @ p - self._inset, 0.0)
    move  = A @ dp
    out   = (move > 0.0) & ~piece.open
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

  ``control_loop.safety.workspace_funnel_m`` (metres, default off) adds a
  :class:`WorkspaceFunnel` corridor down to the tip at ``home_qpos``, so an
  arm that rests outside the box can still leave and return to its rest pose.
  The value is the half-width of the cube kept around the home tip;
  ``workspace_funnel_face`` (default: chosen, never the floor if avoidable)
  names the box face the corridor enters through. ``workspace_inset_m`` and
  ``workspace_breach_tol_m`` set where the taper stops and how far outside is
  a breach.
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
