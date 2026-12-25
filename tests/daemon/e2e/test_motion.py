"""Policies that work, and what the arm makes of their targets."""

from __future__ import annotations

import numpy as np
import pytest


def test_a_policy_takes_the_arm_through_its_goals(rig):
  goals  = [rig.pose(pan=0.3, elbow=-0.4, jaw=0.5), rig.pose(roll=-0.5), rig.home]
  policy = rig.policy("reach", goals=goals)
  assert policy.wait() == 0
  assert policy.notes("session")[0]["profile"] == "careful"
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, rig.home, atol=2e-3)

  trace = rig.watch.trace()
  for goal in goals:
    assert np.abs(trace.q - goal).max(axis=1).min() < 2e-3, f"never got to {goal}"
  assert "estop" not in trace.modes and not trace.faults
  assert all(step["accepted"] for step in policy.steps)
  status = rig.operator.status()
  assert (status["session"], status["mode"]) == (None, "braked")


def test_a_policy_sees_what_the_arm_does(rig):
  policy = rig.policy("reach", goals=[rig.pose(pan=0.5)])
  assert policy.wait() == 0
  trace = rig.watch.trace()
  steps = policy.steps
  seen  = np.array([step["q"] for step in steps])
  # Every pose it was given is one the arm was in, and in that order. The watch
  # may have missed that very tick, but not the ones around it.
  away  = np.abs(trace.q[None] - seen[:, None]).max(axis=2)
  assert np.median(away.min(axis=1)) < 1e-9 and away.min(axis=1).max() < 0.03
  assert (np.diff(seen[:, 0]) >= 0).all()
  assert (np.diff([step["t"] for step in steps]) > 0).all()


@pytest.mark.parametrize("rate_hz", [5, 50])
def test_a_policy_runs_at_its_own_rate(rig, rate_hz):
  policy = rig.policy("reach", rate_hz=rate_hz, goals=[rig.pose(pan=0.5)])
  assert policy.wait() == 0
  period = np.median(np.diff([step["t"] for step in policy.steps]))
  assert period == pytest.approx(1 / rate_hz, rel=0.2)
  assert not rig.watch.trace().faults


def test_a_policy_may_take_its_time_to_think(rig):
  """Slower than its period, but not than the limits of the profile."""
  policy = rig.policy("reach", rate_hz=20, think_s=0.15, goals=[rig.pose(pan=0.4)])
  assert policy.wait() == 0
  assert all(step["accepted"] for step in policy.steps)
  assert not rig.watch.trace().faults


@pytest.mark.parametrize("profile, roll", [("careful", 1.5), ("unboxed", 2.5)])
def test_the_arm_uses_the_speed_its_profile_allows_but_no_more(rig, profile, roll):
  """Far enough to get up to speed, at a policy rate the planner can cope with."""
  limits = rig.profiles[profile]
  policy = rig.policy("reach", rate_hz=5, profile=profile, goals=[rig.pose(roll=roll)])
  assert policy.wait() == 0
  trace = rig.watch.trace()
  top   = trace.top_speeds().max()
  assert 0.9 * limits["max_velocity"] < top <= 1.1 * limits["max_velocity"]
  assert trace.top_accelerations().max() <= 1.25 * limits["max_acceleration"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
  "The planner exceeds the limits when it replans during a long move: it starts from the acceleration it has, "
  "and a longer horizon does not make up for that. The in-process runtime does the same, see #27."))
@pytest.mark.parametrize("rate_hz", [20, 50])
def test_a_faster_policy_does_not_make_the_arm_faster(rig, rate_hz):
  policy = rig.policy("reach", rate_hz=rate_hz, goals=[rig.pose(roll=2.5)])
  if policy.wait() != 0:
    raise RuntimeError("the policy failed")     # not the failure expected
  assert rig.watch.trace().top_speeds().max() <= 1.1 * rig.profiles["careful"]["max_velocity"]


def test_the_arm_follows_a_moving_target(rig):
  policy = rig.policy("sway", rate_hz=50, joint=0, amplitude=0.3, hz=0.25, for_s=4.0)
  assert policy.wait() == 0
  q      = np.array([step["q"][0] for step in policy.steps])
  target = np.array([step["target"][0] for step in policy.steps])
  assert np.ptp(q) > 0.25
  assert np.abs(q - target).max() < 0.08
  others = np.delete(rig.watch.trace().q - rig.home, 0, axis=1)
  assert np.abs(others).max() < 1e-6


def test_policies_come_and_go(rig):
  """Each finds the arm where the last one left it."""
  at = rig.home
  for i, goal in enumerate([rig.pose(pan=0.2), rig.pose(pan=0.2, elbow=-0.3), rig.home]):
    policy = rig.policy("reach", goals=[goal])
    assert policy.wait() == 0
    (session,) = policy.notes("session")
    assert session["id"] == i + 1
    np.testing.assert_allclose(session["start_q"], at, atol=2e-3)
    at = rig.watch.wait_for_rest().q
    np.testing.assert_allclose(at, goal, atol=2e-3)
