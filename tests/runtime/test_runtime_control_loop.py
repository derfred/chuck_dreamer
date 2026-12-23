"""Tests for the budgeted read path through :class:`ControlLoop`.

These run against fake backends -- no bus, no hardware -- and pin the two
properties the budget mechanism exists to provide: the loop hands the backend
the configured per-tick allowance (unlimited by default), and a measurement the
backend could not refresh constrains the command instead of silently becoming
open-loop.
"""

from __future__ import annotations

import logging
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


def test_a_stale_measurement_bounds_how_far_the_command_may_run():
  """A starved read must not let the trajectory run on against an old position."""

  class _Starved(FakeBackend):
    def read_state(self, budget_s=math.inf):
      return ControlState(now=time.monotonic(), q=np.zeros(_N), q_age=10.0, faults=FaultFlags.STALE_Q)

  b       = _Starved(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  telem   = TelemetryQueue()
  loop    = ControlLoop(_cfg(), b, channel, telem)
  loop.start()
  channel.publish(Action(_Obs(), q=np.full(_N, 1.5)))
  time.sleep(0.8)
  loop.stop()

  # max_velocity * stale_hold_s, however old the measurement is.
  np.testing.assert_allclose(b.last_positions(), np.full(_N, 1.5 * 0.1))
  assert all(r.stale for r in telem.drain() if r.kind == "control" and not r.event)


# -- the backend or a policy misbehaves --------------------------------------


@pytest.mark.parametrize("method", ["read_state", "write_positions"])
def test_a_raising_backend_ends_in_a_latched_estop_that_says_why(method, caplog):
  """The thread used to die with the mode still reading NORMAL."""
  b    = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  loop = _running(b)

  def broken(*_):
    raise OSError("cable pulled")

  setattr(b, method, broken)
  assert _wait_for(lambda: not loop.running)
  assert loop.mode is ControlMode.ESTOP
  with pytest.raises(RuntimeError, match="cable pulled"):
    loop.release()
  assert any(r.exc_info and "cable pulled" in str(r.exc_info[1]) for r in caplog.records)
  events = {r.event: r.detail for r in loop._telemetry.drain() if r.event}
  assert "cable pulled" in events["control_failed"]
  loop.stop()


def test_a_nan_measurement_is_a_failure_not_a_position():
  b    = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  loop = _running(b)
  b.read_state = lambda budget_s: ControlState(now=time.monotonic(), q=np.full(_N, np.nan))
  assert _wait_for(lambda: not loop.running)
  assert loop.mode is ControlMode.ESTOP
  assert np.all(np.isfinite(b.last_positions()))
  loop.stop()


@pytest.mark.parametrize("q", [np.full(_N, np.nan), np.zeros(_N - 1)])
def test_a_bad_action_is_refused_where_the_policy_publishes_it(q):
  b       = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  channel = ControlChannel()
  ControlLoop(_cfg(), b, channel, TelemetryQueue())
  with pytest.raises(ValueError):
    channel.publish(Action(_Obs(), q=q))


def test_the_loop_cannot_be_started_twice():
  loop = _running()
  try:
    with pytest.raises(RuntimeError):
      loop.start()
  finally:
    loop.stop()


def test_loop_rejects_a_nonpositive_rate():
  b = FakeBackend(_N)
  with pytest.raises(ValueError, match="rate_hz"):
    _loop(b, _cfg(rate_hz=0.0))


# -- mode wrappers -----------------------------------------------------------
#
# The transition table itself is covered in rust/core/src/mode.rs; these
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


def test_an_estop_is_logged_once_with_its_reason(caplog):
  telem = TelemetryQueue()
  b     = FakeBackend(_N, lower=_LOWER, upper=_UPPER)
  b.start()
  loop  = ControlLoop(_cfg(), b, ControlChannel(), telem)
  loop.start()
  try:
    with caplog.at_level(logging.ERROR, logger="chuck_dreamer.runtime.telemetry"):
      assert loop.request_estop(timeout=2.0, reason="operator pressed stop")
      assert loop.request_estop(timeout=2.0, reason="pressed again")   # already latched
  finally:
    loop.stop()

  logged = [r for r in caplog.records if r.message.startswith("estop")]
  assert len(logged) == 1
  assert logged[0].levelno == logging.ERROR
  assert "operator pressed stop" in logged[0].message
  events = [r.detail for r in telem.drain() if r.event == "estop"]
  assert len(events) == 1 and events[0].startswith("operator pressed stop")


def test_an_estop_without_a_reason_still_says_it_was_requested(caplog):
  loop = _running()
  try:
    with caplog.at_level(logging.ERROR, logger="chuck_dreamer.runtime.telemetry"):
      assert loop.request_estop(timeout=2.0)
  finally:
    loop.stop()
  assert any(r.message.startswith("estop") and "requested" in r.message for r in caplog.records)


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
    loop._native.request_brake()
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
