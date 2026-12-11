"""Tests for the runtime's position IK (``runtime/ik.py``) and its use in the loop.

The solver half runs against the real SO-101 URDF: the properties that matter
-- convergence from a warm start, joint limits, the null-space pull, honest
failure on an unreachable target -- are about the actual five-link chain, and
the Pinocchio model is cheap. The loop half checks that a Cartesian
``Action(obs, arm_pos=...)`` is resolved on the control thread, and that the
targets the loop cannot follow are dropped with an event rather than crashing
it (before this, ``action.q`` on a Cartesian action raised in the loop).
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.common import FK_MODEL_PATH
from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.control_loop import ControlLoop
from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.ik import PositionIK, build_position_ik
from chuck_dreamer.runtime.telemetry import TelemetryQueue
from chuck_dreamer.runtime.workspace import build_ee_tracker

pytestmark = pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")

# The shipped SO-101 joint limits (configs/default.yaml, control_loop.joint_limits).
_LOWER = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
_UPPER = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])
_READY = np.array([0.0, -1.57, 1.57, 0.0, 0.0, 0.3])       # elbow up, tip in front


@pytest.fixture(scope="module")
def tracker():
  return build_ee_tracker(OmegaConf.create({}))


@pytest.fixture
def ik(tracker):
  return PositionIK(tracker, _LOWER, _UPPER)


# -- the solver --------------------------------------------------------------


def test_it_reaches_reachable_targets_from_a_nearby_seed(tracker, ik):
  rng = np.random.default_rng(0)
  for _ in range(100):
    q_true = rng.uniform(_LOWER, _UPPER)
    seed   = np.clip(q_true + rng.normal(0.0, 0.1, 6), _LOWER, _UPPER)
    res    = ik.solve(tracker(q_true), seed)

    assert res.converged, res
    assert np.linalg.norm(tracker(res.q) - tracker(q_true)) <= ik.tol_m
    assert np.all(res.q >= _LOWER) and np.all(res.q <= _UPPER)


def test_a_warm_start_tracks_a_moving_target_in_one_or_two_iterations(tracker, ik):
  q, p0 = _READY.copy(), tracker(_READY)
  for k in range(200):
    a   = 2 * np.pi * k / 200
    res = ik.solve(p0 + [0.0, 0.06 * np.sin(a), 0.03 * np.sin(2 * a)], q, q_rest=_READY)
    assert res.converged and res.iters <= 2
    q = res.q


def test_solutions_never_leave_the_joint_limits(tracker):
  # Narrow the shoulder lift so the straightforward solution is out of range;
  # the solver must stay inside and report what it could not reach.
  lower, upper = _LOWER.copy(), _UPPER.copy()
  lower[1], upper[1] = -1.6, -1.5
  ik  = PositionIK(tracker, lower, upper)
  q_t = _READY.copy()
  q_t[1] = -0.6                                       # the lift the target really needs
  res = ik.solve(tracker(q_t), _READY)

  assert lower[1] <= res.q[1] <= upper[1]
  assert np.all(res.q >= lower) and np.all(res.q <= upper)


def test_a_joint_pinned_at_its_limit_does_not_stall_the_others(tracker, ik):
  # Pan starts at its upper bound and the step wants to push it further: the
  # active set drops it from the solve so the other joints make up the motion
  # instead of the clamp eating the step every iteration.
  seed    = _READY.copy()
  seed[0] = _UPPER[0]
  target  = tracker(seed) + [0.0, 0.03, 0.02]          # +y would rotate pan past its limit
  res     = ik.solve(target, seed)

  assert res.q[0] <= _UPPER[0]
  assert res.err_m < 0.03                              # well short of the 3.6 cm it started from


def test_an_unreachable_target_returns_the_closest_pose_and_stops_early(tracker, ik):
  res = ik.solve([1.0, 0.0, 0.0], _READY)               # a metre out; the arm reaches ~0.45 m

  assert not res.converged
  assert res.err_m == pytest.approx(np.linalg.norm(tracker(res.q) - [1.0, 0.0, 0.0]))
  assert res.err_m < 0.65                              # it stretched toward the target
  assert res.iters < 50                                # the stall check ended it, not the cap


def test_the_null_space_pull_holds_the_wrist_without_costing_accuracy(tracker, ik):
  q, p0 = _READY.copy(), tracker(_READY)
  for k in range(400):                                 # two laps of a 12 x 6 cm figure-eight
    a   = 2 * np.pi * k / 200
    res = ik.solve(p0 + [0.0, 0.06 * np.sin(a), 0.03 * np.sin(2 * a)], q, q_rest=_READY)
    assert res.converged
    q = res.q

  np.testing.assert_allclose(q[:5], _READY[:5], atol=0.01)   # back at the start, same posture


def test_the_jaw_and_anything_past_the_chain_come_from_the_seed(tracker, ik):
  res = ik.solve(tracker(_READY) + [0.02, 0.0, 0.0], _READY)
  assert res.q[5] == _READY[5]


def test_a_spent_budget_returns_the_best_pose_so_far(tracker, ik):
  # With no time at all that is the seed itself, honestly reported as short.
  res = ik.solve(tracker(_READY) + [0.0, 0.1, 0.0], _READY, budget_s=0.0)
  assert res.iters == 0 and not res.converged
  assert res.err_m == pytest.approx(0.1)
  np.testing.assert_allclose(res.q, _READY)


def test_config_overrides_defaults_and_rejects_unknown_keys(tracker):
  cfg = OmegaConf.create({"control_loop": {"ik": {"tol_m": 0.001, "budget_s": 0.002}}})
  assert build_position_ik(cfg, tracker, _LOWER, _UPPER).tol_m == pytest.approx(0.001)

  with pytest.raises(ValueError, match="unknown keys"):
    build_position_ik(OmegaConf.create({"control_loop": {"ik": {"tolerance": 0.001}}}), tracker, _LOWER, _UPPER)


# -- in the control loop -----------------------------------------------------


class _Obs:
  def __init__(self, t=0.0):
    self.t = t


def _cfg():
  return OmegaConf.create({
    "policy_rate_hz": 10,
    "control_loop": {
      "rate_hz": 200.0,
      "safety": {"max_velocity": 1.5, "max_acceleration": 3.0, "coast_to_stop_time": 0.1},
      "read": {"budget_s": "max", "stale_hold_s": 0.1},
    },
  })


def _running_loop():
  backend = FakeBackend(6, lower=_LOWER, upper=_UPPER, q_init=_READY)
  backend.start()
  telem   = TelemetryQueue()
  loop    = ControlLoop(_cfg(), backend, ControlChannel(), telem)
  loop.start()
  return backend, loop, telem


def _wait_for(predicate, timeout=3.0):
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if predicate():
      return True
    time.sleep(0.005)
  return False


def _events(telem, name):
  return [r for r in telem.drain() if r.event == name]


def test_the_loop_drives_the_tip_to_an_arm_frame_target(tracker):
  backend, loop, telem = _running_loop()
  try:
    target = tracker(_READY) + [0.03, -0.04, 0.02]
    loop._channel.publish(Action(_Obs(0.0), arm_pos=target))

    assert _wait_for(lambda: np.linalg.norm(tracker(backend.last_positions()) - target) < 5e-4)
    assert loop.mode is ControlMode.NORMAL
    assert backend.last_positions()[5] == pytest.approx(_READY[5])    # jaw held
    rows = [r for r in telem.drain() if r.ik_err_m >= 0.0]
    assert rows and rows[0].ik_err_m <= 1e-4 and rows[0].ik_s > 0.0
  finally:
    loop.stop()
    backend.stop()


def test_targets_the_loop_cannot_interpret_are_dropped_with_an_event():
  backend, loop, telem = _running_loop()
  try:
    loop._channel.publish(Action(_Obs(0.0), world_pos=[0.1, 0.3, 0.0]))
    assert _wait_for(lambda: loop.ticks > 10)
    loop._channel.publish(Action(_Obs(0.1), arm_pos=[0.25, 0.0, 0.1], quat=[1.0, 0.0, 0.0, 0.0]))
    assert _wait_for(lambda: loop.ticks > 20)

    rejected = _events(telem, "action_rejected")
    assert [("table" in r.detail, "orientation" in r.detail) for r in rejected] == [(True, False), (False, True)]
    ticks = loop.ticks
    assert _wait_for(lambda: loop.ticks > ticks + 5)              # still running
    assert loop.mode is ControlMode.NORMAL
    np.testing.assert_allclose(backend.last_positions(), _READY)   # still holding
  finally:
    loop.stop()
    backend.stop()


def test_an_unreachable_target_is_approached_and_reported_once(tracker):
  backend, loop, telem = _running_loop()
  try:
    for k in range(3):                                 # the same far point, re-published
      loop._channel.publish(Action(_Obs(0.1 * k), arm_pos=[1.0, 0.0, 0.1]))
      time.sleep(0.05)
    start = np.linalg.norm(tracker(_READY) - [1.0, 0.0, 0.1])
    assert _wait_for(lambda: np.linalg.norm(tracker(backend.last_positions()) - [1.0, 0.0, 0.1]) < start - 0.1)

    assert len(_events(telem, "ik_unconverged")) == 1
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()
    backend.stop()
