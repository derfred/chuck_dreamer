"""The simulated servos move as an STS3215 does (:mod:`chuck_dreamer.sim_arm.motion`)."""

from __future__ import annotations

import math

import pytest

from chuck_dreamer.sim_arm.motion import Servo, ServoDynamics

_V, _A = ServoDynamics().max_speed, ServoDynamics().acceleration


def _run_to_goal(servo: Servo, dt: float = 1e-4, limit: float = 5.0) -> tuple[float, float, float]:
  """Advance until at rest; return (time taken, peak |vel|, peak overshoot)."""
  t, peak_v, start, goal, overshoot = 0.0, 0.0, servo.pos, servo.goal, 0.0
  direction = math.copysign(1.0, goal - start)
  while not servo.at_rest and t < limit:
    servo.advance(dt)
    t        += dt
    peak_v    = max(peak_v, abs(servo.vel))
    overshoot = max(overshoot, (servo.pos - goal) * direction)
  return t, peak_v, overshoot


def test_long_move_follows_a_trapezoid():
  s = Servo(0.0, V=_V, A=_A)
  s.goal = 2000.0
  t, peak_v, overshoot = _run_to_goal(s)
  expected = 2000.0 / _V + _V / _A           # cruise + one accel/decel ramp
  assert t == pytest.approx(expected, abs=2e-4)
  assert peak_v == pytest.approx(_V)
  assert overshoot <= 1e-9
  assert s.pos == 2000.0 and s.vel == 0.0


def test_short_move_follows_a_triangle():
  s = Servo(0.0, V=_V, A=_A)
  s.goal = -100.0                            # too short to reach cruise speed
  t, peak_v, overshoot = _run_to_goal(s)
  assert t == pytest.approx(2 * math.sqrt(100.0 / _A), abs=2e-4)
  assert peak_v == pytest.approx(math.sqrt(_A * 100.0), rel=1e-3)
  assert peak_v < _V
  assert overshoot <= 1e-9


def test_reversed_goal_brakes_then_returns_without_exceeding_limits():
  s = Servo(0.0, V=_V, A=_A)
  s.goal = 2000.0
  s.advance(0.2)                             # cruising away
  s.goal = 0.0
  prev_v, dt = s.vel, 1e-4
  while not s.at_rest:
    s.advance(dt)
    assert abs(s.vel) <= _V + 1e-6
    assert abs(s.vel - prev_v) <= _A * dt + 1e-6
    prev_v = s.vel
  assert s.pos == 0.0


def test_advance_is_step_size_independent():
  coarse, fine = Servo(0.0, V=_V, A=_A), Servo(0.0, V=_V, A=_A)
  coarse.goal = fine.goal = 700.0
  coarse.advance(0.1)
  for _ in range(1000):
    fine.advance(0.0001)
  assert coarse.pos == pytest.approx(fine.pos, abs=1e-6)
  assert coarse.vel == pytest.approx(fine.vel, abs=1e-6)


def test_a_read_of_six_servos_takes_about_as_long_as_on_a_real_bus():
  from chuck_dreamer.sim_arm.port import BusTiming

  timing = BusTiming()
  bytes_ = 8 + 6 + 6 * (6 + 8)             # one instruction, and six answers of eight registers
  assert timing.usb_latency_s + timing.wire_s(bytes_) == pytest.approx(0.0025, abs=2e-4)
