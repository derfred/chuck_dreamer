"""The daemon ends and comes back."""

from __future__ import annotations

import signal

import pytest


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_a_daemon_ended_under_a_policy_leaves_in_order(rig, number):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  rig.chuckd.send_signal(number)
  assert rig.chuckd.wait() == 0
  assert not rig.chuckd.sock.exists()
  assert policy.wait() == 3
  # Told so, or cut off, whichever came first.
  assert policy.ended["code"] in ("session_ended", "disconnected")

  rig.reboot()
  assert rig.operator.status()["last_session"] is None
  assert rig.policy("reach", goals=[rig.pose(pan=0.2)]).wait() == 0


def test_a_killed_daemon_can_be_started_again(rig):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  rig.chuckd.kill()
  assert policy.wait() == 3
  assert policy.ended["code"] == "disconnected"

  assert rig.chuckd.sock.exists(), "the dead daemon's socket is still in the way"
  rig.reboot()
  assert rig.policy("reach", goals=[rig.pose(pan=0.2)]).wait() == 0


def test_a_policy_without_a_daemon_says_so(rig):
  assert rig.chuckd.stop() == 0
  policy = rig.policy("reach", goals=[rig.home])
  assert policy.wait() == 3
  assert policy.ended["code"] == "disconnected"
