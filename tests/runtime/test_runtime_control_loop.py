"""Tests for the budgeted read path through :class:`ControlLoop`.

These run against fake backends -- no bus, no hardware -- and pin the two
properties the budget mechanism exists to provide: the loop hands the backend
the configured per-tick allowance (unlimited by default), and a measurement the
backend could not refresh constrains the command instead of silently becoming
open-loop.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.common import FK_MODEL_PATH
from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_loop import ControlLoop
from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.control_state import ControlState, FaultFlags
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.telemetry import TelemetryQueue

_N = 6
_LOWER = np.full(_N, -2.0)
_UPPER = np.full(_N, 2.0)


def _cfg(rate_hz=200.0, **read):
  return OmegaConf.create({
    "policy_rate_hz": 10,
    "control_loop": {
      "rate_hz": rate_hz,
      "safety": {"max_velocity": 1.5, "max_acceleration": 3.0,
                 "coast_to_stop_time": 0.1},
      "read": {"budget_s": "max", "stale_hold_s": 0.1, **read},
    },
  })


class _RecordingBackend(FakeBackend):
  """FakeBackend that records the budget each read was given."""

  def __init__(self, *a, **kw):
    super().__init__(*a, **kw)
    self.budgets: list[float] = []

  def read_state(self, budget_s=math.inf):
    self.budgets.append(budget_s)
    return super().read_state(budget_s)


class _Obs:
  def __init__(self, t=0.0):
    self.t = t


def _loop(backend, cfg=None):
  return ControlLoop(cfg or _cfg(), backend, ControlChannel(), TelemetryQueue())


# -- budget plumbing ---------------------------------------------------------


def test_loop_defaults_to_an_unlimited_budget():
  # The shipped default reads everything every tick; rationing is opt-in until
  # hardware proves it necessary.
  b = _RecordingBackend(_N, lower=_LOWER, upper=_UPPER)
  b.start()
  loop = _loop(b)
  loop.start()
  time.sleep(0.15)
  loop.stop()

  assert loop.ticks > 5
  assert loop.budget_s == math.inf
  assert all(x == math.inf for x in b.budgets)


def test_loop_hands_the_backend_the_configured_budget_every_tick():
  b = _RecordingBackend(_N, lower=_LOWER, upper=_UPPER)
  b.start()
  loop = _loop(b, _cfg(budget_s=0.002))
  loop.start()
  time.sleep(0.15)
  loop.stop()

  assert loop.ticks > 5
  assert b.budgets[0] == math.inf          # the priming read has no deadline
  # Constant, not adaptive: every subsequent tick gets exactly what was
  # configured, so a log is enough to know what the backend was allowed to do.
  assert set(b.budgets[1:]) == {0.002}


def test_loop_runs_at_approximately_the_configured_rate():
  b = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  b.start()
  loop = _loop(b, _cfg(rate_hz=100.0))
  loop.start()
  time.sleep(0.3)
  loop.stop()
  assert 20 <= loop.ticks <= 40            # ~30 ticks, generous for CI jitter


# -- staleness reaches the safety limiter ------------------------------------


def _state(q, *, q_age=0.0, faults=FaultFlags.NONE):
  return ControlState(now=time.monotonic(), q=np.asarray(q, float),
                      q_age=q_age, faults=faults)


def _limiter_loop():
  return _loop(FakeBackend(_N, lower=_LOWER, upper=_UPPER))


def test_safety_limit_clamps_to_the_joint_envelope():
  loop = _limiter_loop()
  q_cmd, limits = loop._safety_limit(
    _state(np.zeros(_N)), np.full(_N, 9.0), np.zeros(_N), np.zeros(_N))
  np.testing.assert_array_equal(q_cmd, _UPPER)
  assert limits["clamped"] is True


def test_safety_limit_passes_a_fresh_in_range_reference_through():
  loop = _limiter_loop()
  ref = np.full(_N, 0.5)
  q_cmd, limits = loop._safety_limit(
    _state(np.zeros(_N)), ref, np.zeros(_N), np.zeros(_N))
  np.testing.assert_array_equal(q_cmd, ref)
  assert limits["clamped"] is False
  assert limits["stale"] is False


def test_safety_limit_bounds_the_command_when_the_measurement_is_stale():
  # This is the payoff of tracking q_age: a starved read must not let the
  # trajectory keep extending a motion against an old position.
  loop = _limiter_loop()
  st = _state(np.zeros(_N), q_age=0.010, faults=FaultFlags.READ_STARVED)
  q_cmd, limits = loop._safety_limit(
    st, np.full(_N, 1.0), np.zeros(_N), np.zeros(_N))

  reach = 1.5 * 0.010                  # v_max * age
  np.testing.assert_allclose(q_cmd, np.full(_N, reach))
  assert limits["stale"] is True
  assert limits["stale_reach"] == pytest.approx(reach)


def test_safety_limit_stale_envelope_is_capped_by_stale_hold():
  # Past the hold bound the envelope stops growing, so an indefinitely starved
  # loop converges to holding position rather than drifting.
  loop = _limiter_loop()
  st = _state(np.zeros(_N), q_age=10.0, faults=FaultFlags.STALE_Q)
  q_cmd, _ = loop._safety_limit(st, np.full(_N, 2.0), np.zeros(_N), np.zeros(_N))
  np.testing.assert_allclose(q_cmd, np.full(_N, 1.5 * 0.1))


def test_safety_limit_ignores_health_faults_that_are_not_about_staleness():
  # An over-temperature servo must not silently shrink the motion envelope --
  # that is a separate concern from whether the position is trustworthy.
  loop = _limiter_loop()
  st = _state(np.zeros(_N), faults=FaultFlags.OVER_TEMP)
  ref = np.full(_N, 1.0)
  q_cmd, limits = loop._safety_limit(st, ref, np.zeros(_N), np.zeros(_N))
  np.testing.assert_array_equal(q_cmd, ref)
  assert limits["stale"] is False
  assert limits["faults"] == int(FaultFlags.OVER_TEMP)


# -- per-tick step limit ------------------------------------------------------


def _step_cfg(factor=1.25, rate_hz=200.0, **safety):
  cfg = _cfg(rate_hz=rate_hz)
  cfg.control_loop.safety.step_limit_factor = factor
  for k, v in safety.items():
    cfg.control_loop.safety[k] = v
  return cfg


def _step_loop(factor=1.25, **kw):
  return _loop(FakeBackend(_N, lower=_LOWER, upper=_UPPER), _step_cfg(factor, **kw))


def test_step_limit_bounds_each_joint_to_factor_times_v_max_per_tick():
  loop  = _step_loop()
  reach = 1.25 * 1.5 * 0.005                         # factor * v_max * period
  q_cmd, limits = loop._safety_limit(
    _state(np.zeros(_N)), np.array([0.5, -0.5, 0.001, 0.5, 0.0, 0.0]),
    np.zeros(_N), np.zeros(_N), q_prev=np.zeros(_N), dt=0.005)

  np.testing.assert_allclose(q_cmd, [reach, -reach, 0.001, reach, 0.0, 0.0])
  assert limits["step_limited"] is True
  assert limits["clamped"] is True
  assert limits["step_ratio"] == pytest.approx(0.5 / reach)


def test_step_limit_passes_steps_within_the_bound_untouched():
  loop = _step_loop()
  ref  = np.full(_N, 0.009)                          # under 0.009375
  q_cmd, limits = loop._safety_limit(
    _state(np.zeros(_N)), ref, np.zeros(_N), np.zeros(_N), q_prev=np.zeros(_N), dt=0.005)

  np.testing.assert_array_equal(q_cmd, ref)
  assert limits["step_limited"] is False
  assert limits["clamped"] is False


def test_step_limit_scales_with_the_tick_but_not_past_dt_max_nor_below_the_period():
  loop = _step_loop()
  far  = np.full(_N, 1.0)

  def step(dt):
    q_cmd, _ = loop._safety_limit(
      _state(np.zeros(_N)), far, np.zeros(_N), np.zeros(_N), q_prev=np.zeros(_N), dt=dt)
    return q_cmd[0]

  assert step(0.010) == pytest.approx(1.25 * 1.5 * 0.010)   # a late tick may go further
  assert step(1.000) == pytest.approx(1.25 * 1.5 * 0.050)   # ... up to dt_max (GC pause)
  assert step(0.001) == pytest.approx(1.25 * 1.5 * 0.005)   # an early tick gets the period


def test_step_limit_is_off_when_null_or_without_a_previous_command():
  far = np.full(_N, 1.0)
  q_cmd, limits = _step_loop(factor=None)._safety_limit(
    _state(np.zeros(_N)), far, np.zeros(_N), np.zeros(_N), q_prev=np.zeros(_N), dt=0.005)
  np.testing.assert_array_equal(q_cmd, far)
  assert "step_limited" not in limits

  q_cmd, _ = _step_loop()._safety_limit(_state(np.zeros(_N)), far, np.zeros(_N), np.zeros(_N))
  np.testing.assert_array_equal(q_cmd, far)


def test_step_limit_factor_below_one_is_rejected():
  with pytest.raises(ValueError, match="step_limit_factor"):
    _step_loop(factor=0.9)


def test_step_limit_announces_a_limited_stretch_once():
  telemetry = TelemetryQueue()
  loop = ControlLoop(_step_cfg(), FakeBackend(_N, lower=_LOWER, upper=_UPPER), ControlChannel(), telemetry)
  z = np.zeros(_N)
  q = z
  for _ in range(5):                                  # one stretch of limited ticks
    q, _ = loop._safety_limit(_state(z), np.full(_N, 1.0), z, z, q_prev=q, dt=0.005)
  loop._safety_limit(_state(z), q, z, z, q_prev=q, dt=0.005)          # a free tick
  loop._safety_limit(_state(z), q + 1.0, z, z, q_prev=q, dt=0.005)    # a new stretch

  events = [r for r in telemetry.drain() if r.event == "step_limited"]
  assert len(events) == 2
  assert "joint=0" in events[0].detail


def _max_written_step(records):
  q_cmd = np.array([r.q_cmd for r in records if not r.event and r.q_cmd is not None])
  return float(np.max(np.abs(np.diff(q_cmd, axis=0)))) if len(q_cmd) > 1 else 0.0


@pytest.mark.parametrize("factor", [None, 1.25])
def test_a_long_move_cannot_outrun_the_velocity_limit(factor):
  """The planner stretches a segment to at most 16x its nominal horizon (3.2 s
  at 10 Hz); a move that needs longer runs over max_velocity. Seen on the real
  arm: a 1.64 rad Pitch move at v_max 0.3 rad/s peaked at 0.71 rad/s. The step
  limit keeps the *written* command within bounds regardless.
  """
  telemetry = TelemetryQueue()
  backend   = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel   = ControlChannel()
  cfg       = _step_cfg(factor, rate_hz=50.0, max_velocity=0.3, max_acceleration=3.0)
  loop      = ControlLoop(cfg, backend, channel, telemetry)
  loop.start()
  try:
    assert _wait_for(lambda: loop.ticks > 0)
    channel.publish(Action(_Obs(t=0.0), q=np.full(_N, 1.9)))
    time.sleep(1.5)
  finally:
    loop.stop()

  bound = 1.25 * 0.3 * 0.05                     # factor * v_max * dt_max: generous for CI jitter
  step  = _max_written_step(telemetry.drain())
  if factor is None:
    assert step > bound                         # the hole the limit closes
  else:
    assert step <= bound + 1e-9


def test_loop_rejects_a_nonpositive_rate():
  b = FakeBackend(_N)
  with pytest.raises(ValueError, match="rate_hz"):
    _loop(b, _cfg(rate_hz=0.0))


# -- mode wrappers -----------------------------------------------------------
#
# The transition table itself is covered in test_runtime_control_mode.py; these
# pin what the *loop* adds -- that a request is actually carried out by the
# running control thread, and resolves only once it has been.


def _wait_for(predicate, timeout=2.0):
  """Poll ``predicate`` until it holds; return whether it did before ``timeout``."""
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if predicate():
      return True
    time.sleep(0.005)
  return False


def _running(backend=None):
  loop = _loop(backend or FakeBackend(_N, lower=_LOWER, upper=_UPPER))
  loop.start()
  deadline = time.monotonic() + 1.0
  while loop.ticks == 0 and time.monotonic() < deadline:
    time.sleep(0.005)
  return loop


def test_loop_starts_in_normal():
  loop = _running()
  try:
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()


def test_stopping_resolves_once_the_arm_has_stopped():
  loop = _running()
  try:
    assert loop.stop_for_shutdown(timeout=2.0)
    assert loop.mode is ControlMode.BRAKED
  finally:
    loop.stop()


def test_stopping_a_moving_arm_completes_within_the_coast_down():
  """A *moving* arm must reach BRAKED in about `coast_to_stop_time`.

  Regression: BRAKING used to replan `trajectory.brake()` on every tick, so the
  coast-down segment restarted from s=0 against an ever-smaller velocity. The
  reference decayed geometrically instead of running to rest, and BRAKED landed
  an order of magnitude late (~1.2 s for a 0.1 s coast) -- which made the
  harness's 1 s shutdown brake time out on every real run. The idle-arm test
  above cannot catch this: a stationary arm is already at rest on entry.
  """
  backend = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  loop = ControlLoop(_cfg(), backend, channel, TelemetryQueue())
  loop.start()
  try:
    deadline = time.monotonic() + 1.0
    while loop.ticks == 0 and time.monotonic() < deadline:
      time.sleep(0.005)
    # Get the arm genuinely moving before asking it to stop.
    channel.publish(Action(_Obs(t=0.0), q=np.full(_N, 1.5)))
    time.sleep(0.1)

    t0 = time.monotonic()
    assert loop.stop_for_shutdown(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert loop.mode is ControlMode.BRAKED
    # coast_to_stop_time is 0.1 s; allow generous slack for scheduling jitter
    # while still failing the ~1.2 s geometric-decay behaviour.
    assert elapsed < 0.6, f"coast-down took {elapsed:.3f}s"
  finally:
    loop.stop()


def test_braked_arm_ignores_new_setpoints():
  """A policy loop still draining must not re-accelerate an arm being stopped."""
  backend = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  loop = ControlLoop(_cfg(), backend, channel, TelemetryQueue())
  loop.start()
  try:
    deadline = time.monotonic() + 1.0
    while loop.ticks == 0 and time.monotonic() < deadline:
      time.sleep(0.005)
    assert loop.stop_for_shutdown(timeout=2.0)
    held = backend.last_positions()

    # a late setpoint, far from the hold
    channel.publish(Action(_Obs(t=1.0), q=np.full(_N, 1.5)))
    time.sleep(0.05)
    np.testing.assert_allclose(backend.last_positions(), held, atol=1e-9)
  finally:
    loop.stop()


def test_estop_then_release_returns_to_normal():
  loop = _running()
  try:
    assert loop.request_estop(timeout=2.0)
    assert loop.mode is ControlMode.ESTOP
    assert loop.release(timeout=2.0)
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()


def test_release_after_a_coast_down_resumes_normal():
  loop = _running()
  try:
    assert loop.stop_for_shutdown(timeout=2.0)
    assert loop.release(timeout=2.0)
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()


# -- the stop actually stops -------------------------------------------------


class _CoastingBackend(FakeBackend):
  """A backend whose arm keeps drifting after the command stops changing.

  ``FakeBackend`` is a perfect echo: it lands exactly on each command, so the
  measured position and the commanded one never disagree, and "hold where the
  arm is" is trivially a fixed point. A real servo does disagree -- momentum,
  integral windup and gravity carry it past the setpoint -- and that residual
  motion is what an ESTOP hold re-planned from ``state.q`` feeds back on.

  Modelled as a decaying velocity: each write moves the arm ``alpha`` of the
  way to the command *and* leaves ``carry`` of that step to be re-applied on
  the next write, whether or not the command moved. The carry is what a plain
  first-order lag lacks, and is exactly the term that makes a measurement-
  chasing hold diverge instead of settle.
  """

  def __init__(self, *a, alpha=0.5, carry=0.9, **kw):
    super().__init__(*a, **kw)
    self._alpha = float(alpha)
    self._carry = float(carry)
    self._vel   = np.zeros(self._n)

  def write_positions(self, q):
    q         = np.asarray(q, dtype=np.float64)
    here      = self.last_positions()
    self._vel = self._carry * self._vel + self._alpha * (q - here)
    super().write_positions(here + self._vel)


def test_estop_does_not_creep_a_coasting_arm_forward():
  """The ESTOP hold is planned once and does not chase the measurement.

  Regression: the hold was re-planned every tick from ``state.q``, so its
  target was "wherever the arm is now" -- which, against an arm still carrying
  velocity, is never where it was. Each tick commanded it a little further
  along and the next tick adopted that as the new hold, so an e-stopped arm
  ratcheted forward indefinitely instead of stopping. The measured tip walked
  visibly across the workspace while the loop reported ESTOP throughout.

  The property is *convergence*, not an instant halt: a coasting arm cannot
  stop dead, so this pins that the residual motion decays toward the latched
  position rather than accumulating away from it.
  """
  backend = _CoastingBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  loop = ControlLoop(_cfg(), backend, channel, TelemetryQueue())
  loop.start()
  try:
    assert _wait_for(lambda: loop.ticks > 0)
    # Get the arm genuinely moving first: with no velocity to carry there is no
    # following error, and the ratchet has nothing to feed on.
    channel.publish(Action(_Obs(t=0.0), q=np.full(_N, 1.5)))
    assert _wait_for(lambda: backend.last_positions()[0] > 0.1), "arm never got moving"
    moving = backend.last_positions()

    assert loop.request_estop(timeout=2.0)
    time.sleep(0.05)                     # let the coast-out settle onto the hold
    settled = backend.last_positions()

    ticks_before = loop.ticks
    time.sleep(0.30)
    assert loop.ticks > ticks_before + 20, "loop did not keep ticking"
    drift = backend.last_positions() - settled

    # Converging, not ratcheting: under the bug the arm was still travelling in
    # the direction of motion long after the stop (~1e-2 rad and climbing).
    assert np.all(drift <= 1e-3), f"arm still creeping forward after the e-stop: {drift}"
    # And the whole post-stop excursion stays small, rather than the unbounded
    # walk the re-planned hold produced.
    assert np.all(np.abs(backend.last_positions() - moving) < 0.01)
  finally:
    loop.stop()


def test_estop_holds_even_if_the_arm_is_pushed_while_stopped():
  """A latched hold does not follow an arm that is moved underneath it.

  The counterpart to the creep test: the hold is seeded from the measurement
  *once*, so a later disturbance is something the servo pulls back against
  rather than a new setpoint the loop adopts.
  """
  backend = _CoastingBackend(_N, lower=_LOWER, upper=_UPPER)
  loop = ControlLoop(_cfg(), backend, ControlChannel(), TelemetryQueue())
  loop.start()
  try:
    deadline = time.monotonic() + 1.0
    while loop.ticks == 0 and time.monotonic() < deadline:
      time.sleep(0.005)
    assert loop.request_estop(timeout=2.0)
    time.sleep(0.02)
    held = backend.last_positions()

    # Shove the arm away from the hold, then let the loop run on.
    FakeBackend.write_positions(backend, held + 0.3)
    time.sleep(0.15)

    # It converges back toward the latched position, and never past it.
    assert np.all(np.abs(backend.last_positions() - held) < 0.3)
  finally:
    loop.stop()


def test_estop_ignores_new_setpoints():
  """The e-stop counterpart of the BRAKED case: a late action is not consumed."""
  backend = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  loop = ControlLoop(_cfg(), backend, channel, TelemetryQueue())
  loop.start()
  try:
    deadline = time.monotonic() + 1.0
    while loop.ticks == 0 and time.monotonic() < deadline:
      time.sleep(0.005)
    assert loop.request_estop(timeout=2.0)
    settle = loop.ticks + 3
    assert _wait_for(lambda: loop.ticks >= settle)
    held = backend.last_positions()

    channel.publish(Action(_Obs(t=1.0), q=np.full(_N, 1.5)))
    time.sleep(0.05)
    np.testing.assert_allclose(backend.last_positions(), held, atol=1e-9)
  finally:
    loop.stop()


# -- stopping for teardown ---------------------------------------------------


def test_stop_for_shutdown_returns_at_once_when_already_estopped():
  loop = _running()
  try:
    assert loop.request_estop(timeout=2.0)

    t0 = time.monotonic()
    assert loop.stop_for_shutdown(timeout=1.0)
    assert time.monotonic() - t0 < 0.1
    assert loop.mode is ControlMode.ESTOP     # and it stays e-stopped
  finally:
    loop.stop()


def test_stop_for_shutdown_waits_out_a_brake_already_in_flight():
  backend = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  loop    = ControlLoop(_cfg(), backend, channel, TelemetryQueue())
  loop.start()
  try:
    assert _wait_for(lambda: loop.ticks > 0)
    channel.publish(Action(_Obs(t=0.0), q=np.full(_N, 1.5)))
    assert _wait_for(lambda: backend.last_positions()[0] > 0.05), "arm never got moving"

    # Enter BRAKING without waiting, so the coast-down is genuinely in flight.
    loop._modes.request_brake()
    assert loop.mode is ControlMode.BRAKING

    assert loop.stop_for_shutdown(timeout=2.0)
    assert loop.mode is ControlMode.BRAKED    # seen through to rest
  finally:
    loop.stop()


def test_stop_for_shutdown_brakes_a_running_loop():
  loop = _running()
  try:
    assert loop.stop_for_shutdown(timeout=2.0)
    assert loop.mode is ControlMode.BRAKED
  finally:
    loop.stop()


def test_mode_request_on_a_stopped_loop_does_not_block():
  loop = _loop(FakeBackend(_N, lower=_LOWER, upper=_UPPER))
  t0   = time.monotonic()
  assert not loop.stop_for_shutdown(timeout=5.0)   # never started
  assert time.monotonic() - t0 < 1.0


def test_action_age_is_recorded_on_the_tick_that_consumes_the_setpoint():
  """Latency is measured where the setpoint lands, not where it was made.

  The age must be positive (the action was created before the tick read it)
  and must appear on exactly the tick that first picks the action up — the
  ticks that follow are still slewing toward that same setpoint, so re-
  reporting a growing age there would describe travel, not delay.
  """
  b       = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  telem   = TelemetryQueue()
  loop    = ControlLoop(_cfg(rate_hz=200.0), b, channel, telem)

  loop.start()
  time.sleep(0.05)                       # ticks with no action published yet
  channel.publish(Action(_Obs(0.0), q=np.full(_N, 0.2)))
  time.sleep(0.1)                        # the loop consumes it, then keeps slewing
  loop.stop()

  rows = [r for r in telem.drain() if r.kind == "control" and not r.event]
  aged = [r for r in rows if r.action_age_s >= 0.0]
  assert len(aged) == 1, f"expected one consuming tick, got {len(aged)}"
  assert 0.0 < aged[0].action_age_s < 0.5
  # Every other tick reports "no new action", not a stale or growing age.
  assert all(r.action_age_s == -1.0 for r in rows if r is not aged[0])


# -- FK tip telemetry ---------------------------------------------------------


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_the_tip_is_logged_without_a_workspace_envelope():
  """FK tip telemetry does not depend on the (opt-in) Cartesian envelope.

  The ``ee`` observation modality only works on a MuJoCo backend, so on a real
  arm this record field is the *only* source of end-effector position.
  """
  b     = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  telem = TelemetryQueue()
  loop  = ControlLoop(_cfg(), b, ControlChannel(), telem)
  assert loop._workspace is None, "this test wants the no-envelope path"

  loop.start()
  time.sleep(0.05)
  loop.stop()

  rows = [r for r in telem.drain() if r.kind == "control" and not r.event]
  assert rows
  assert all(r.ee_pos is not None for r in rows), "a tick logged no tip"
  assert all(r.ee_pos.shape == (3,) for r in rows)
  # The arm holds at home, so the tip must agree with FK on the home pose.
  expected = loop._ee(b.home_qpos)
  np.testing.assert_allclose(rows[-1].ee_pos, expected, atol=1e-9)


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_the_tip_is_logged_on_ticks_that_never_reach_the_safety_limiter():
  """An e-stopped arm still reports where it is.

  The tip is computed from the *measured* pose next to the other per-tick
  state, not from the command path -- which a stopping mode short-circuits.
  """
  b     = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  telem = TelemetryQueue()
  loop  = ControlLoop(_cfg(), b, ControlChannel(), telem)

  loop.start()
  loop.request_estop()
  time.sleep(0.05)
  loop.stop()

  rows = [r for r in telem.drain() if r.kind == "control" and not r.event]
  stopped = [r for r in rows if r.mode == ControlMode.ESTOP.value]
  assert stopped, "expected e-stopped ticks"
  assert all(r.ee_pos is not None for r in stopped)


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_the_envelope_and_the_tip_telemetry_share_one_fk():
  """One Pinocchio ``Data`` per loop: the tick must not evaluate FK twice."""
  cfg = _cfg()
  cfg.control_loop.safety.workspace = [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]
  loop = ControlLoop(cfg, FakeBackend(_N, lower=_LOWER, upper=_UPPER),
                     ControlChannel(), TelemetryQueue())

  assert loop._workspace is not None
  assert loop._ee is loop._workspace.tracker
