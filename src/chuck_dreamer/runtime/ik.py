"""Position-only inverse kinematics for the runtime, on the Pinocchio FK.

The control loop commands joints, but a policy may name its target as a tip
position (``Action(obs, arm_pos=...)``). :class:`PositionIK` turns such a point
into a joint vector, using the same :class:`~.workspace.EeTracker` the
workspace limiter and the tip telemetry use -- so "the tip is at ``p``" means
the same thing to the solver, the envelope and the recordings.

The tip has three positional degrees of freedom and the five positioning
joints of the SO-101 are two more than that. The solver is damped least
squares with:

* **joint limits** -- each iterate is clamped into ``[lower, upper]``, and a
  joint already at a bound and being pushed further out is dropped from that
  iteration's solve (a small active set), so the remaining joints make up the
  motion instead of the step being silently eaten by the clamp;
* **a step cap** (``max_step_rad``), so a far target from a poor seed cannot
  produce one huge linearised jump;
* **an optional null-space pull** toward a rest pose, which spends the two
  redundant degrees of freedom on staying near it instead of letting the
  wrist wander;
* **an honest result** -- :class:`IkResult` reports the remaining error and
  whether it converged. An unreachable target returns the closest pose it
  found, never raises: the caller decides whether close is good enough;
* **early exits** -- it stops once progress stalls (an unreachable target
  plateaus within a few iterations) or an optional wall-time budget runs out.

Only the positioning joints are solved; the jaw and anything past it are
carried over from the seed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from .workspace import N_POSITIONING_JOINTS, EeTracker

__all__ = ["IkResult", "PositionIK", "build_position_ik"]


@dataclass(frozen=True)
class IkResult:
  """One solve's outcome."""

  q: np.ndarray       # full joint vector; non-positioning joints copied from the seed
  err_m: float        # |target - FK(q)|, metres
  converged: bool     # err_m <= tol_m
  iters: int          # iterations taken


class PositionIK:
  """Damped least-squares position IK with joint limits and a null-space pull.

  Not thread-safe: it evaluates FK through ``tracker``, whose Pinocchio
  ``Data`` is mutable. Give each thread its own, or call it only from the
  thread that owns the tracker.
  """

  # Stop once the error has improved by less than 0.1% for this many iterations
  # in a row: the target is unreachable or pinned behind a joint limit.
  _STALL_RATIO = 1e-3
  _STALL_ITERS = 4
  _eye3        = np.eye(3)

  def __init__(
    self,
    tracker: EeTracker,
    lower: Any,
    upper: Any,
    *,
    damping: float = 0.01,
    max_step_rad: float = 0.2,
    iters: int = 50,
    tol_m: float = 1e-4,
    null_gain: float = 0.1,
  ) -> None:
    n     = N_POSITIONING_JOINTS
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    if lower.size < n or upper.size < n:
      raise ValueError(f"joint limits must cover the {n} positioning joints; got {lower.size}/{upper.size}")
    if np.any(upper[:n] < lower[:n]):
      raise ValueError(f"empty joint range: lower={lower[:n].tolist()} upper={upper[:n].tolist()}")
    if damping < 0 or max_step_rad <= 0 or iters < 1 or tol_m <= 0 or not 0.0 <= null_gain <= 1.0:
      raise ValueError("need damping >= 0, max_step_rad > 0, iters >= 1, tol_m > 0, 0 <= null_gain <= 1")
    self._tracker  = tracker
    self._lower    = lower[:n].copy()
    self._upper    = upper[:n].copy()
    self._lam2     = float(damping) ** 2
    self._max_step = float(max_step_rad)
    self._iters    = int(iters)
    self._tol      = float(tol_m)
    self._gain     = float(null_gain)

  @property
  def tracker(self) -> EeTracker:
    return self._tracker

  @property
  def tol_m(self) -> float:
    return self._tol

  def solve(self, target: Any, q_seed: Any, *, q_rest: Any = None, budget_s: float | None = None) -> IkResult:
    """Joints putting the tip at ``target`` (arm frame, m), starting from ``q_seed``.

    ``q_rest``, if given, is the pose the redundant motion is pulled toward;
    ``None`` leaves the redundancy to the minimum-norm step alone.

    ``budget_s`` caps the wall time spent iterating (``None``: only ``iters``
    does). A caller on a deadline -- the control loop -- gets the best pose
    found so far rather than a missed tick; warm-starting the next solve from
    it picks up where this one stopped.
    """
    deadline = None if budget_s is None else time.perf_counter() + float(budget_s)
    n      = N_POSITIONING_JOINTS
    p      = np.asarray(target, dtype=np.float64).reshape(3)
    q      = np.asarray(q_seed, dtype=np.float64).reshape(-1).copy()
    if q.size < n:
      raise ValueError(f"q_seed must hold at least the {n} positioning joints; got {q.size}")
    rest   = None if q_rest is None or self._gain == 0.0 else np.asarray(q_rest, dtype=np.float64).reshape(-1)[:n]
    x      = np.clip(q[:n], self._lower, self._upper)
    best_x, best_e = x.copy(), np.inf
    stalled        = 0
    it             = 0
    while True:
      q[:n] = x
      err   = p - self._tracker(q)
      e     = float(np.linalg.norm(err))
      # Stall: no meaningful progress for a few iterations means the target is
      # out of reach (or behind a limit) -- stop instead of burning the budget.
      stalled = stalled + 1 if e > best_e * (1.0 - self._STALL_RATIO) else 0
      if e < best_e:
        best_x, best_e = x.copy(), e
      if e <= self._tol or it >= self._iters or stalled >= self._STALL_ITERS:
        break
      if deadline is not None and time.perf_counter() >= deadline:
        break
      it += 1
      x   = np.clip(x + self._step(x, err, self._tracker.jacobian(q), rest), self._lower, self._upper)
    q[:n] = best_x
    return IkResult(q=q, err_m=best_e, converged=best_e <= self._tol, iters=it)

  def _step(self, x: np.ndarray, err: np.ndarray, J: np.ndarray, rest: np.ndarray | None) -> np.ndarray:
    """One damped least-squares step, solved over the joints not pinned at a limit."""
    n    = x.size
    free = np.ones(n, dtype=bool)
    dx   = np.zeros(n)
    for _ in range(n):
      dx[:] = 0.0
      if not free.any():
        break
      Jf    = J[:, free]
      A     = Jf @ Jf.T
      dxf   = Jf.T @ np.linalg.solve(A + self._lam2 * self._eye3, err)
      if rest is not None:
        # Project with the *undamped* pseudo-inverse: the damped one is not an
        # exact null-space projector, so the pull would leak into the tip and
        # leave a steady-state error of its own. Near a singularity A is
        # ill-conditioned and there is no clean null space to use; skip it.
        try:
          pull  = self._gain * (rest - x)[free]
          dxf  += pull - Jf.T @ np.linalg.solve(A, Jf @ pull)
        except np.linalg.LinAlgError:
          pass
      dx[free] = dxf
      norm     = float(np.linalg.norm(dx))
      if norm > self._max_step:
        dx *= self._max_step / norm
      blocked = free & (((x <= self._lower) & (dx < 0)) | ((x >= self._upper) & (dx > 0)))
      if not blocked.any():
        break
      free &= ~blocked
    return dx


def build_position_ik(cfg: DictConfig, tracker: EeTracker, lower: Any, upper: Any) -> PositionIK:
  """Build the solver from the optional ``control_loop.ik`` block.

  Every key is optional; an absent block gives the defaults. The joint limits
  are the backend's -- the same range the loop clips commands into, so a
  solution is never one the joint clamp would then bend.
  """
  ik_cfg  = OmegaConf.select(cfg, "control_loop.ik") or {}
  keys    = ("damping", "max_step_rad", "iters", "tol_m", "null_gain")
  unknown = set(ik_cfg) - set(keys) - {"budget_s"}   # budget_s is the loop's, per solve
  if unknown:
    raise ValueError(f"control_loop.ik: unknown keys {sorted(unknown)}; expected {sorted(keys + ('budget_s',))}")
  return PositionIK(tracker, lower, upper, **{k: ik_cfg[k] for k in keys if ik_cfg.get(k) is not None})
