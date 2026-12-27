"""The last check before a joint command reaches the backend.

Whatever the policy, the planner and the workspace limiter came up with, a
command that leaves here

* has the right shape and is finite,
* is within the joint limits,
* is, per joint, at most ``v_max * dt`` beyond both the last command and the
  measured position, and
* is one the workspace limiter accepts.

The step is measured from *both* because pulling the command back to where the
arm is must always be allowed: the e-stop hold and the workspace limiter do it,
and it can be a large step from a command the arm was lagging behind.

``formal/CommandGate.lean`` proves this of a model of ``admit``, and
``tests/runtime/test_runtime_command_gate.py`` holds the two together.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


class CommandGate:
  """``last`` must be within the joint limits: a previous result, or ``to_limits``."""

  def __init__(self, lower: np.ndarray, upper: np.ndarray, v_max: np.ndarray) -> None:
    self._lower = np.asarray(lower, dtype=np.float64)
    self._upper = np.asarray(upper, dtype=np.float64)
    self._v_max = np.asarray(v_max, dtype=np.float64)
    if not self._lower.shape == self._upper.shape == self._v_max.shape:
      raise ValueError(f"joint limits and v_max differ in shape: {self._lower.shape}, {self._upper.shape}, {self._v_max.shape}")
    if not np.all(self._lower <= self._upper):               # also catches NaN
      raise ValueError(f"joint limits are not ordered: {self._lower.tolist()} .. {self._upper.tolist()}")
    if not np.all(np.isfinite(self._v_max) & (self._v_max >= 0.0)):
      raise ValueError(f"max_velocity must be finite and >= 0; got {self._v_max.tolist()}")

  def well_formed(self, q: np.ndarray) -> bool:
    """Whether ``q`` is one finite number per joint."""
    return np.shape(q) == self._lower.shape and bool(np.all(np.isfinite(q)))

  def to_limits(self, q: np.ndarray) -> np.ndarray:
    """``q`` clipped to the joint limits alone."""
    return np.clip(q, self._lower, self._upper)

  def clip(self, q: np.ndarray, *, last: np.ndarray, meas: np.ndarray, dt: float) -> np.ndarray:
    """``q`` clipped to the joint limits and to one tick of motion."""
    reach = self._v_max * max(dt, 0.0)
    lo    = np.maximum(np.minimum(last, meas) - reach, self._lower)
    hi    = np.minimum(np.maximum(last, meas) + reach, self._upper)
    return np.clip(q, lo, hi)          # lo <= last <= hi, so never empty

  def admit(
    self, q: np.ndarray, *, last: np.ndarray, meas: np.ndarray, dt: float,
    acceptable: Callable[[np.ndarray], bool],
  ) -> np.ndarray | None:
    """The command to send for ``q``, or ``None`` if there is no safe one.

    Falls back to holding the measured position if clipping ``q`` made it
    unacceptable to the workspace limiter.
    """
    if not (self.well_formed(q) and self.well_formed(meas)):
      return None
    for candidate in (q, meas):
      out = self.clip(candidate, last=last, meas=meas, dt=dt)
      if acceptable(out):
        return out
    return None
