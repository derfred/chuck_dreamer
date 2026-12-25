"""Policies that stall, crash and vanish while the arm is moving."""

from __future__ import annotations

import time

import numpy as np
import pytest

from ..chuckd import wait_until

# How long the arm may take from the last action to a standstill beyond the
# profile's policy timeout: braking, and a slow computer.
TO_REST_S = 0.5


def far(rig):
  return rig.pose(roll=2.5)


def ended_as(rig) -> str:
  status = wait_until(lambda: (s := rig.operator.status())["session"] is None and s, "the session to end")
  return status["last_session"]["reason"]


def assert_the_next_policy_works(rig):
  policy = rig.policy("reach", goals=[rig.watch.now.q + [0, 0, 0, 0, 0.2, 0]])
  assert policy.wait() == 0


def test_a_killed_policy_leaves_the_arm_at_rest(rig):
  policy = rig.policy("lean", goal=far(rig))
  rig.watch.wait_for_motion(0.2)
  policy.kill()
  killed = time.monotonic()
  assert "lost" in ended_as(rig)
  rest = rig.watch.wait_for_rest()
  # At once, rather than when the policy would have timed out.
  moving = rig.watch.trace(killed + 0.3)
  assert np.ptp(moving.q, axis=0).max() < 1e-6
  assert rest.q[4] < far(rig)[4] - 0.5
  assert rest.mode == "braked"
  assert_the_next_policy_works(rig)


def test_a_policy_that_crashes_leaves_the_arm_at_rest(rig):
  policy = rig.policy("crash", goal=far(rig), after_s=0.8)
  assert policy.wait() == 1
  assert ended_as(rig)
  rig.watch.wait_for_rest()
  assert not policy.notes("done") and not policy.notes("ended")
  assert_the_next_policy_works(rig)


def test_ctrl_c_ends_a_policy_and_not_the_daemon(rig):
  policy = rig.policy("lean", goal=far(rig))
  rig.watch.wait_for_motion(0.2)
  policy.interrupt()
  assert policy.wait() != 0
  assert ended_as(rig)
  rig.watch.wait_for_rest()
  assert_the_next_policy_works(rig)


def test_a_stalled_policy_stops_the_arm_and_may_go_on(rig):
  policy  = rig.policy("lean", goal=far(rig))
  timeout = rig.profiles["careful"]["policy_timeout_s"]
  rig.watch.wait_for_motion(0.2)
  policy.stall()
  stalled = time.monotonic()
  time.sleep(timeout + TO_REST_S)
  held = rig.watch.now
  assert held.faults == ("POLICY_TIMEOUT",) and held.session is not None
  rig.watch.assert_stays()
  assert rig.watch.trace(stalled).q[-1, 4] < far(rig)[4] - 0.5

  policy.go_on()
  policy.wait_for_steps(3)
  rig.watch.wait_for_motion(0.1)
  assert not rig.watch.now.faults
  assert policy.running


def test_a_policy_silent_for_too_long_loses_the_arm(make_rig):
  rig   = make_rig(server={"idle_timeout_s": 1.0})
  first = rig.policy("lean", goal=far(rig))
  rig.watch.wait_for_motion(0.1)
  first.stall()
  assert "silent" in ended_as(rig)
  second = rig.policy("lean", goal=rig.home)
  second.wait_for_steps(3)
  first.go_on()
  assert first.wait() == 3
  assert first.ended["code"] == "session_ended" and "silent" in first.ended["message"]
  second.wait_for_steps(3)
  assert second.running


def test_a_policy_too_slow_for_its_observations_moves_nothing(rig):
  policy = rig.policy("lean", think_s=0.7, goal=far(rig))
  policy.wait_for_steps(3)
  assert {(step["accepted"], step["reason"]) for step in policy.steps} == {(False, "stale_observation")}
  np.testing.assert_array_equal(rig.watch.trace().q, np.tile(rig.home, (len(rig.watch.trace().q), 1)))


@pytest.mark.parametrize("goal, code", [([0.0] * 5, "invalid_action"), ([float("nan")] * 6, "invalid_action")],
                         ids=["five joints", "nan"])
def test_a_policy_with_nonsense_for_actions_moves_nothing(rig, goal, code):
  policy = rig.policy("lean", goal=goal)
  assert policy.wait() == 3
  assert policy.ended["code"] == code
  assert ended_as(rig)
  rig.watch.assert_stays()
  np.testing.assert_array_equal(rig.watch.now.q, rig.home)
  assert_the_next_policy_works(rig)
