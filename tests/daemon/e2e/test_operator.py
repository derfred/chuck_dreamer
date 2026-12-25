"""Somebody else steps in while a policy is driving."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError


def driving(rig):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  return policy


def test_a_pause_holds_the_arm_until_it_is_resumed(rig):
  policy = driving(rig)
  rig.operator.pause()
  held  = rig.watch.wait_for_rest()
  steps = policy.steps
  rig.watch.assert_stays(1.0)
  assert held.mode == "braked" and held.session is not None
  assert len(policy.steps) <= len(steps) + 1, "it acts on nothing while paused"

  rig.operator.resume()
  policy.wait_for_steps(3)
  rig.watch.wait_for_motion(0.2)
  # The policy's clock has not noticed.
  gaps = np.diff([step["t"] for step in policy.steps])
  assert gaps.max() < 0.5
  assert policy.running


def test_an_estop_freezes_the_arm_and_ends_the_policy(rig):
  policy = driving(rig)
  latch  = rig.operator.estop("hand in the way")["estop"]
  pressed = time.monotonic()
  assert policy.wait() == 3
  assert policy.ended["code"] == "session_ended" and "hand in the way" in policy.ended["message"]
  time.sleep(0.3)
  after = rig.watch.trace(pressed + 0.05)
  assert np.ptp(after.q, axis=0).max() < 1e-6, "it froze within some ticks"
  assert after.modes == {"estop"}

  refused = rig.policy("reach", goals=[rig.home])
  assert refused.wait() == 3
  assert refused.ended["code"] == "estopped"

  rig.operator.release(latch["id"])
  rig.watch.assert_stays()
  assert rig.policy("reach", goals=[rig.home]).wait() == 0


def test_the_arm_has_one_policy_at_a_time(rig):
  first  = driving(rig)
  second = rig.policy("reach", goals=[rig.home])
  assert second.wait() == 3
  assert second.ended["code"] == "busy" and "lean" in second.ended["message"]
  first.wait_for_steps(3)
  assert first.running


def test_an_operator_can_take_the_arm_away(rig):
  policy = driving(rig)
  with pytest.raises(DaemonError) as e:
    rig.operator.end_session()
  assert e.value.code == "not_holder"
  rig.operator.end_session(force=True)
  assert policy.wait() == 3
  assert "operator" in policy.ended["message"]
  rig.watch.wait_for_rest()
  assert rig.operator.status()["estop"] is None
  assert rig.policy("reach", goals=[rig.home]).wait() == 0


def test_onlookers_do_not_disturb_the_policy(rig):
  stop   = threading.Event()
  counts = [0] * 6
  errors = []

  def look(i: int) -> None:
    try:
      with rig.chuckd.connect() as daemon:
        while not stop.wait(0.002):
          daemon.observe()
          daemon.status()
          counts[i] += 1
    except Exception as e:
      errors.append(e)

  onlookers = [threading.Thread(target=look, args=(i,)) for i in range(len(counts))]
  for thread in onlookers:
    thread.start()
  try:
    policy = rig.policy("reach", goals=[rig.pose(pan=0.5), rig.home])
    assert policy.wait() == 0
  finally:
    stop.set()
    for thread in onlookers:
      thread.join()
  assert not errors and min(counts) > 50
  assert all(step["accepted"] for step in policy.steps)
  assert not rig.watch.trace().faults
