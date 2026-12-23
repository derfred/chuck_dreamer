"""Tests for the simulated SO-101 (:mod:`chuck_dreamer.runtime.sim_so101`).

Two layers:

* The plant and the bus on a :class:`_VirtualClock`, so profile shapes and
  transaction costs are asserted exactly, without sleeping.
* :class:`SimSO101Backend` on the real clock — the production
  ``FeetechBackend`` code driving the simulation — for what the runtime
  actually sees: decoded state, quantisation, faults and the budget schedule.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from chuck_dreamer.runtime.backend import RobotBackend
from chuck_dreamer.runtime.control_state import FaultFlags
from chuck_dreamer.runtime.feetech_backend import FeetechBackend
from chuck_dreamer.runtime.sim_so101 import (
  BusTiming,
  ServoDynamics,
  SimSO101Backend,
  SimSO101Follower,
  _Servo,
)

_LOWER = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
_UPPER = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])
_HOME  = np.array([0.0, -1.57, 1.57, 0.0, 0.0, 0.0])

_RAD_PER_STEP = 2 * math.pi / 4095           # lerobot's DEGREES normalisation
_V, _A        = ServoDynamics().max_speed, ServoDynamics().acceleration


class _VirtualClock:
  """A clock that only moves when the simulation sleeps on it."""

  def __init__(self, t: float = 100.0) -> None:
    self.t = t

  def now(self) -> float:
    return self.t

  def sleep_until(self, deadline: float) -> None:
    self.t = max(self.t, deadline)


def _follower(clock=None, **kw) -> SimSO101Follower:
  kw.setdefault("timing", BusTiming(jitter_s=0.0))
  f = SimSO101Follower(lower=_LOWER, upper=_UPPER, q_init=_HOME, clock=clock or _VirtualClock(), seed=0, **kw)
  f.connect()
  return f


def _backend(**kw) -> SimSO101Backend:
  kw.setdefault("home_qpos", _HOME)
  kw.setdefault("seed", 0)
  return SimSO101Backend(lower=_LOWER, upper=_UPPER, **kw)


# -- the ideal servo ----------------------------------------------------------


def _run_to_goal(servo: _Servo, dt: float = 1e-4, limit: float = 5.0) -> tuple[float, float, float]:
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
  s = _Servo(0.0, V=_V, A=_A)
  s.goal = 2000.0
  t, peak_v, overshoot = _run_to_goal(s)
  expected = 2000.0 / _V + _V / _A           # cruise + one accel/decel ramp
  assert t == pytest.approx(expected, abs=2e-4)
  assert peak_v == pytest.approx(_V)
  assert overshoot <= 1e-9
  assert s.pos == 2000.0 and s.vel == 0.0


def test_short_move_follows_a_triangle():
  s = _Servo(0.0, V=_V, A=_A)
  s.goal = -100.0                            # too short to reach cruise speed
  t, peak_v, overshoot = _run_to_goal(s)
  assert t == pytest.approx(2 * math.sqrt(100.0 / _A), abs=2e-4)
  assert peak_v == pytest.approx(math.sqrt(_A * 100.0), rel=1e-3)
  assert peak_v < _V
  assert overshoot <= 1e-9


def test_reversed_goal_brakes_then_returns_without_exceeding_limits():
  s = _Servo(0.0, V=_V, A=_A)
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
  coarse, fine = _Servo(0.0, V=_V, A=_A), _Servo(0.0, V=_V, A=_A)
  coarse.goal = fine.goal = 700.0
  coarse.advance(0.1)
  for _ in range(1000):
    fine.advance(0.0001)
  assert coarse.pos == pytest.approx(fine.pos, abs=1e-6)
  assert coarse.vel == pytest.approx(fine.vel, abs=1e-6)


# -- the bus (virtual clock) --------------------------------------------------


def test_sync_read_costs_latency_plus_wire_time():
  clock, timing = _VirtualClock(), BusTiming(jitter_s=0.0, usb_latency_s=0.001, baudrate=1e6)
  f             = _follower(clock, timing=timing)
  ids           = [m.id for m in f.bus.motors.values()]
  t0            = clock.t
  f.bus._connected_bus.sync_read_raw_with_error(ids, 56, 8)
  n             = len(ids)
  expected      = 0.001 + (8 + n + n * (6 + 8)) * 10 / 1e6 + n * timing.return_delay_s
  assert clock.t - t0 == pytest.approx(expected)


def test_write_lands_after_its_wire_time_and_reads_wait_for_the_bus():
  clock = _VirtualClock()
  f     = _follower(clock, timing=BusTiming(jitter_s=0.0, usb_latency_s=0.002, write_call_s=0.0001))
  t0    = clock.t
  goal  = f.send_action({f"{m}.pos": 10.0 for m in f.bus.motors})
  assert clock.t - t0 == pytest.approx(0.0001)        # the call itself is cheap
  arrive = t0 + 0.001 + (8 + 6 * 3) * 10 / 1e6
  assert f.arm.sample(arrive - 1e-6)["goal"][0] != f.arm.sample(arrive + 1e-6)["goal"][0]
  # Half-duplex: a read issued now cannot start before the write is off the wire.
  f.bus._connected_bus.sync_read_raw_with_error([1], 56, 2)
  assert clock.t >= arrive
  assert goal["shoulder_pan.pos"] == 10.0


def test_registers_are_sign_magnitude_like_the_sts3215():
  clock = _VirtualClock()
  f     = _follower(clock)
  f.send_action({**f.get_observation(), "shoulder_pan.pos": -90.0})
  clock.t += 0.1                                       # mid-move, decelerating or cruising
  ((data, status),) = f.bus._connected_bus.sync_read_raw_with_error([1], 58, 2)
  raw = int.from_bytes(bytes(data), "little")
  assert status == 0
  assert raw & (1 << 15)                               # negative velocity: sign bit set
  assert f.bus._decode_signs("Present_Velocity", {1: raw})[1] < 0


def test_goal_is_truncated_to_counts_like_lerobot():
  clock = _VirtualClock()
  f     = _follower(clock)
  f.send_action({f"{m}.pos": 10.05 for m in f.bus.motors})
  clock.t += 1.0
  counts = f.bus.sync_read("Present_Position", normalize=False)
  mid    = 4095 / 2
  assert counts["shoulder_pan"] == int(10.05 * 4095 / 360 + mid)   # int(), not round()


def test_corrupt_packets_are_retried_by_get_observation_and_cost_the_timeout():
  clock = _VirtualClock()
  f     = _follower(clock, timing=BusTiming(jitter_s=0.0, error_prob=1.0, timeout_s=0.01))
  t0    = clock.t
  with pytest.raises(ConnectionError):
    f.get_observation()
  assert f.bus.stats["errors"] == 1 + f.num_read_retries
  assert clock.t - t0 == pytest.approx(0.01 * (1 + f.num_read_retries))


def test_max_relative_target_costs_an_extra_read():
  f = _follower(max_relative_target=5.0)
  before = f.bus.stats["reads"]
  sent   = f.send_action({f"{m}.pos": 50.0 for m in f.bus.motors})
  assert f.bus.stats["reads"] == before + 1
  assert sent["shoulder_pan.pos"] == pytest.approx(5.0, abs=0.1)


def test_disconnect_with_torque_off_freezes_the_arm():
  clock = _VirtualClock()
  f     = _follower(clock)
  f.send_action({f"{m}.pos": 30.0 for m in f.bus.motors})
  clock.t += 0.05
  f.disconnect()
  q = f.true_positions()
  clock.t += 1.0
  np.testing.assert_allclose(f.true_positions(), q, atol=0.05)  # only the brake ramp remains


# -- the backend (real clock) -------------------------------------------------


def test_sim_backend_is_the_feetech_backend():
  b = _backend()
  assert isinstance(b, FeetechBackend)
  assert isinstance(b, RobotBackend)


def test_starts_at_home_within_one_encoder_step():
  b = _backend(slow_decimation=1)             # read current on every tick
  b.start()
  try:
    s = b.read_state()
    np.testing.assert_allclose(s.q[:5], _HOME[:5], atol=_RAD_PER_STEP)
    assert s.faults == FaultFlags.NONE
    assert s.qd is not None and s.load is not None and s.curr is not None
    np.testing.assert_allclose(s.volt, 12.0)
    np.testing.assert_allclose(s.temp, 30.0)
  finally:
    b.stop()


def test_reads_cost_real_time_and_calibrate_the_backends_estimate():
  b = _backend(timing={"usb_latency_s": 0.002, "jitter_s": 0.0})
  b.start()
  try:
    costs = [b.read_state(0.05).read_s for _ in range(10)]
    wire = (8 + 6 + 6 * (6 + 8)) * 10 / 1e6
    assert min(costs) >= 0.002 + wire - 1e-4
    # The estimate is a high-water mark: one slow read (a scheduler hiccup on
    # a loaded runner) raises it instantly, then it decays back over
    # subsequent reads. Keep reading until it has settled to the wire cost.
    for _ in range(300):
      if b.native_driver().status()[0] <= 0.002 + wire + 1.5e-3:
        break
      b.read_state(0.05)
    assert b.native_driver().status()[0] == pytest.approx(0.002 + wire, abs=1.5e-3)
  finally:
    b.stop()


def test_tight_budget_starves_the_read_and_ages_q():
  b = _backend()
  b.start()
  try:
    b.read_state()
    time.sleep(0.02)
    s = b.read_state(0.0005)
  finally:
    b.stop()
  assert s.faults & FaultFlags.READ_STARVED
  assert s.q_age >= 0.02


def test_bus_errors_become_flags_not_exceptions():
  b = _backend()
  b.start()
  try:
    assert b.sim is not None
    b.sim.bus.timing = replace(b.sim.bus.timing, error_prob=1.0, timeout_s=0.001)
    s = b.read_state()
  finally:
    b.stop()
  assert s.faults & FaultFlags.BUS_ERROR


def test_commanded_motion_is_tracked_with_velocity_and_load():
  b = _backend()
  b.start()
  try:
    q_goal       = _HOME + np.array([0.5, 0.3, -0.3, 0.2, -0.4, 0.5])
    b.write_positions(q_goal)
    time.sleep(0.03)
    moving       = b.read_state()
    time.sleep(0.4)
    settled      = b.read_state()
    truth        = b.true_positions()
  finally:
    b.stop()
  assert moving.qd is not None and np.all(np.sign(moving.qd[:5]) == np.sign(q_goal - _HOME)[:5])
  assert np.all(np.abs(moving.qd) <= _V * 2 * math.pi / 4096 + 1e-6)
  np.testing.assert_allclose(settled.q, q_goal, atol=2 * _RAD_PER_STEP)
  np.testing.assert_allclose(settled.q, truth, atol=_RAD_PER_STEP)
  assert settled.qd is not None and np.all(settled.qd == 0.0)
  assert settled.load is not None and np.all(settled.load == 0.0)   # no gravity


def test_from_config_defaults_home_and_parses_nested_params():
  from chuck_dreamer.config import load_config

  cfg = load_config()
  b   = SimSO101Backend.from_config(cfg, seed=3, timing={"usb_latency_s": 0.003}, dynamics={"max_speed": 1500})
  lim = cfg.runtime.control_loop.joint_limits
  np.testing.assert_allclose(b.home_qpos, 0.5 * (np.asarray(lim.lower, float) + np.asarray(lim.upper, float)))
  assert b._timing.usb_latency_s == 0.003
  assert b._dynamics.max_speed == 1500.0
  with pytest.raises(ValueError, match="unknown BusTiming"):
    SimSO101Backend.from_config(cfg, timing={"latency": 1})


def test_runtime_runs_against_the_simulated_arm(tmp_path, fake_rerun):
  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.harness import Runtime

  from .conftest import control_tick_rows

  cfg = load_config(overrides=[
    "runtime.backend.target=chuck_dreamer.runtime.sim_so101:SimSO101Backend",
    # trace off: the fake rerun cannot write the ground-truth file (see test_runtime_sim_trace.py)
    "runtime.backend.params={seed: 0, trace: false, home_qpos: [0.0, -1.57, 1.57, 0.0, 0.0, 0.0]}",
    "runtime.duration_s=0.4",
    "runtime.sensors=[]",
    f"runtime.logging.dir={tmp_path}",
    "runtime.viewer.enabled=false",
  ])
  rt = Runtime(cfg)
  assert isinstance(rt.backend, SimSO101Backend)
  rt.run()
  assert rt.control_loop.ticks > 5
  assert control_tick_rows(fake_rerun.rec)


# -- the bounded trace window -------------------------------------------------


def _drive(f: SimSO101Follower, seconds: float, *, hz: float = 50.0) -> None:
  """Read and command a slow sweep at ``hz`` for ``seconds`` of virtual time."""
  t_end = f.clock.now() + seconds
  while f.clock.now() < t_end:
    t = f.clock.now()
    f.get_observation()
    q = _HOME + 0.4 * math.sin(2 * math.pi * 0.3 * t) * np.array([1, 0.5, -0.5, 1, 1, 0.3])
    f.send_action({f"{m}.pos": math.degrees(v) for m, v in zip(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"), q)})
    f.clock.sleep_until(t + 1.0 / hz)


def test_the_window_drops_old_history_but_replays_exactly():
  f = _follower(trace_window_s=2.0)
  _drive(f, 6.0)
  now = f.clock.now()

  # Only the last two seconds are kept, in the arm and on the bus.
  assert f.arm.replay_t0 == pytest.approx(now - 2.0, abs=0.05)
  assert all(e[0] >= now - 2.0 - 0.05 for e in f.arm.goal_log)
  assert f.bus.read_log[0][0] >= now - 2.0 - 0.05
  assert f.bus.write_log[0][0] >= now - 2.0 - 0.05
  assert len(f.bus.write_log) <= 2.0 * 50 + 2

  # The folded-in base state is exact: replaying the window matches the live arm.
  times = np.linspace(f.arm.replay_t0, now, 7)
  live  = np.array([f.arm.sample(t)["pos"] for t in times[-1:]])
  again = f.arm.replay(times)["pos"]
  np.testing.assert_allclose(again[-1:], live, atol=1e-9)
  with pytest.raises(ValueError, match="before the kept window"):
    f.arm.replay(np.array([now - 3.0, now]))


def test_a_zero_window_keeps_nothing():
  f = _follower(trace_window_s=0.0)
  _drive(f, 1.0)
  assert not f.arm.goal_log and not f.bus.read_log and not f.bus.write_log
  with pytest.raises(RuntimeError, match="trace_window_s=0"):
    f.arm.replay(np.array([f.clock.now()]))


def test_trace_options_are_validated():
  with pytest.raises(ValueError, match="trace_window_s"):
    _backend(trace_window_s=-1)
  with pytest.raises(ValueError, match="trace_fk_rate_hz"):
    _backend(trace_fk_rate_hz=-1)
  with pytest.raises(ValueError, match="trace_rate_hz"):
    _backend(trace_rate_hz=0)
