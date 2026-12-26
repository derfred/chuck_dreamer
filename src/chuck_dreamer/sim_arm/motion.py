"""How a servo moves to its goal: as an STS3215 without gravity or load."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ServoDynamics:
  """``max_speed`` and ``acceleration`` are in encoder steps (4096 per turn) per
  second and per second squared. The defaults are the servo's no-load speed
  (~0.22 s / 60 deg, ~4.6 rad/s) and the ``acceleration = 254`` it is set to
  (unit 100 steps/s^2, ~39 rad/s^2).

  Without gravity or payload, the only load to report is what it takes to
  accelerate the arm: ``load_at_max_accel``, from 0 to 1, at the limit. The
  current scales with the load up to ``stall_current_a``.
  """

  max_speed:         float = 3000.0
  acceleration:      float = 25400.0
  load_at_max_accel: float = 0.15
  stall_current_a:   float = 2.7


class Servo:
  """One ideal servo in position mode, advanced in closed form.

  The goal is tracked with the time-optimal bang-coast-bang profile under
  ``|v| <= V`` and ``|a| <= A``. Between events the motion is piecewise
  constant-acceleration, so :meth:`advance` walks those phases exactly instead
  of integrating: no step size, no drift, and cheap enough to evaluate inside
  every simulated transaction.
  """

  __slots__ = ("A", "V", "acc", "goal", "pos", "vel")

  _EPS = 1e-6                               # encoder steps (and steps/s)

  def __init__(self, pos: float, *, V: float, A: float) -> None:
    self.pos  = float(pos)
    self.vel  = 0.0
    self.acc  = 0.0
    self.goal = float(pos)
    self.V    = float(V)
    self.A    = float(A)

  def _phase(self) -> tuple[float, float]:
    """``(acceleration, max_duration)`` of the motion phase starting now."""
    d, v, A, V = self.goal - self.pos, self.vel, self.A, self.V
    if abs(d) <= self._EPS and abs(v) <= self._EPS:
      return 0.0, math.inf                                 # holding
    s = 1.0 if d > 0 else -1.0 if d < 0 else (-1.0 if v > 0 else 1.0)
    if v * s < -self._EPS or abs(v) > V + self._EPS:
      # Moving away from the goal (or too fast): brake to standstill first.
      return (-1.0 if v > 0 else 1.0) * A, abs(v) / A
    speed = abs(v)
    if speed * speed / (2 * A) >= abs(d) - self._EPS:
      # At (or past) the braking point: decelerate to rest; this lands on the
      # goal exactly, or overshoots it and the next phase comes back.
      return -s * A, speed / A
    if speed < V - self._EPS:
      # Accelerate until cruise speed or the switch point of a triangle.
      v_peak = math.sqrt(A * abs(d) + 0.5 * speed * speed)
      return s * A, (min(v_peak, V) - speed) / A
    # Cruise until the braking point.
    return 0.0, (abs(d) - V * V / (2 * A)) / V

  def advance(self, dt: float) -> None:
    # A goal change needs at most four phases (brake, accelerate, cruise,
    # decelerate); the margin absorbs float residue at phase boundaries.
    for _ in range(16):
      if abs(self.goal - self.pos) <= self._EPS and abs(self.vel) <= self._EPS:
        self.pos, self.vel, self.acc = self.goal, 0.0, 0.0
        return
      if dt <= 0:
        return
      a, span   = self._phase()
      h         = min(dt, max(span, 0.0))
      self.pos += self.vel * h + 0.5 * a * h * h
      self.vel += a * h
      self.acc  = a
      dt       -= h

  @property
  def at_rest(self) -> bool:
    return self.pos == self.goal and self.vel == 0.0
