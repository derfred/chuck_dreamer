"""Teleoperation: the arm goes where a person moves the leader arm."""

from __future__ import annotations

import subprocess
import time

import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError

from ..chuckd import Chuckd, wait_until
from ..sim_arm import SimArm
from .test_recordings import Recording

LIMP          = [0] * 6
STALE_AFTER_S = 0.3
JAW           = (-1.0, 1.0)      # what the simulated leader calls shut and open


class Leader:
  """An arm that somebody moves about."""

  def __init__(self, directory, rig_home, jaw) -> None:
    directory.mkdir()
    self.jaw = jaw                   # of the arm that follows
    self.sim = SimArm(directory, self._own(rig_home), JAW)

  def _own(self, q) -> np.ndarray:
    """The pose that has the follower at ``q``: grippers go by how far they are open."""
    q    = np.array(q, dtype=float)
    q[5] = JAW[0] + (q[5] - self.jaw[0]) / (self.jaw[1] - self.jaw[0]) * (JAW[1] - JAW[0])
    return q

  def move(self, q) -> None:
    self.sim.push(self._own(q))

  def config(self) -> dict:
    return {**self.sim.config()["feetech"], "stale_after_s": STALE_AFTER_S}


@pytest.fixture
def leader(tmp_path):
  arm = Leader(tmp_path / "leader", [0.0, -0.5, 0.8, 0.8, 0.0, 0.3], (-0.174, 1.75))
  yield arm
  arm.sim.close()


@pytest.fixture
def follower(make_rig, leader):
  return make_rig(leader=leader.config())


def wait_until_at(rig, q) -> None:
  # The leader's encoders, too, have only so many steps.
  wait_until(lambda: np.abs(rig.watch.now.q - q).max() < rig.within + 3e-3, f"the arm to be at {q}", 15)


def test_the_arm_follows_the_leader(follower, leader):
  driving = follower.drive("--policy", "manual", "--rate", "25", options=["policies.logging.prefix=teleop"])
  # Further apart than the arm can go at once: its own limits hold, not the hand's.
  poses = [follower.pose(pan=0.6, wrist=-0.4), follower.pose(pan=-0.3, elbow=-0.4, jaw=0.9), follower.pose()]
  for pose in poses:
    leader.move(pose)
    wait_until_at(follower, pose)
  assert leader.sim.state()["torque"] == LIMP
  driving.interrupt()
  driving.ends()
  file, = (follower.chuckd.file.parent / "recordings").glob("teleop-*.rrd")
  seen  = Recording(file).values("obs/leader")
  for pose in poses:
    assert np.abs(seen - pose).max(axis=1).min() < 5e-3


@pytest.mark.parametrize("cut", ["plug", "power"])
def test_a_lost_leader_stops_the_arm_until_it_is_back(follower, leader, cut):
  leader.move(follower.pose(pan=0.5))
  driving = follower.drive("--policy", "manual", "--no-log")
  wait_until_at(follower, follower.pose(pan=0.5))
  getattr(leader.sim, cut)(False)
  wait_until(lambda: follower.operator.status()["leader"]["trouble"], "the daemon to notice")
  leader.move(follower.pose(pan=-0.5))
  time.sleep(STALE_AFTER_S + 1.5)                # long enough to be opened again
  follower.watch.assert_stays()
  assert "leader" in follower.operator.observe().missing
  getattr(leader.sim, cut)(True)
  wait_until_at(follower, follower.pose(pan=-0.5))
  assert follower.operator.status()["leader"]["trouble"] is None
  assert leader.sim.state()["torque"] == LIMP
  driving.interrupt()
  assert "waiting for leader_qpos" in driving.ends()


def test_only_who_needs_the_leader_is_refused_without_it(follower, leader):
  leader.sim.power(False)
  wait_until(lambda: "leader" in follower.operator.observe().missing, "the leader to fall silent")
  with pytest.raises(DaemonError, match="leader does not answer"):
    follower.operator.session("teleop", rate_hz=10, modalities=["joints", "leader"])
  follower.drive("--policy", "sine_sweep", "--duration", "1", "--no-log").ends()


def test_a_policy_can_bring_a_leader_of_its_own(rig, tmp_path):
  """Such as a scripted one, or one on the computer of the policy."""
  goal   = rig.pose(pan=0.4, roll=0.5)
  config = tmp_path / "script.yaml"
  config.write_text(f"""
policies:
  duration_s: 4.0
  leader:
    enabled: true
    target: "chuck_dreamer.policies.teleop:ScriptedLeaderReader"
    params: {{waypoints: [{rig.home.tolist()}, {goal.tolist()}], durations: 1.5}}
""")
  rig.drive("--policy", "manual", "--no-log", config=config).ends()
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, goal, atol=2 * rig.within)


def test_without_a_leader_there_is_no_teleoperation(rig):
  assert "a leader is needed" in rig.drive("--policy", "manual", "--no-log").ends(1)
  rig.assert_never_moved(rig.home)


def test_a_leader_that_is_not_the_calibrated_one_is_refused(binary, leader, tmp_path):
  leader.sim.set_register("homing_offset", 2, 1234)
  chuckd = Chuckd(binary, tmp_path, {"leader": leader.config()})
  run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  assert run.returncode == 1 and "leader" in run.stderr and "servo 3" in run.stderr
