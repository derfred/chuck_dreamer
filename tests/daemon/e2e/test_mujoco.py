"""The robot that ``main.py simulate`` simulates, which the daemon and policies
take for a real one: an arm with weight, on a serial port, and a camera."""

from __future__ import annotations

import time
import tomllib

import numpy as np
import pytest

from ..chuckd import ROOT, wait_until
from ..sim_arm import SimRobot
from .harness import Rig

CONFIG = tomllib.loads((ROOT / "configs/daemon/mujoco.toml").read_text())
ARM    = CONFIG["arm"]
# In front of the arm and above the objects.
READY  = [0.0, -0.6, 0.6, 1.2, 0.0, 0.3]
SAG    = 0.06               # rad; its servos are only so stiff


@pytest.fixture
def robot(start, tmp_path):
  """``robot(start_pose, *options)``: a rig with the example config."""
  made = []

  def make(at=READY, *options) -> Rig:
    sim = SimRobot(tmp_path / "sim", at, (ARM["lower"][5], ARM["upper"][5]), "--size", "160x120", *options)
    made.append(sim)
    arm = {**ARM, "urdf": str(ROOT / "assets/urdf/SO101/so101_new_calib.urdf"), "table": str(sim.directory / "table.json"),
           "feetech": {**ARM["feetech"], "port": str(sim.port), "calibration": str(sim.calibration)}}
    camera = {**CONFIG["cameras"]["front"], "device": str(sim.camera), "width": 160, "height": 120}
    rig = Rig(start(arm=arm, cameras={"front": camera}, safety=CONFIG["safety"]), sim)
    rig.within = SAG
    # Gravity and contact push it about, past what it was told to do.
    rig.pushed = True
    made.append(rig)
    return rig
  yield make
  for m in reversed(made):
    m.close()


def test_the_arm_goes_where_a_policy_sends_it(robot):
  rig   = robot()
  goals = [np.array(READY) + d for d in ([0.5, 0.2, 0, 0, 0.6, 0.5], [-0.5, 0, 0.2, -0.3, 0, 0])]
  assert rig.policy("reach", goals=goals).wait() == 0
  rig.assert_no_faults()


def test_the_daemon_knows_where_the_tip_is_in_the_world(robot):
  """Pan, lift, elbow and wrist have the zeros and directions of the real arm."""
  rig = robot()
  for offsets in ([0.6, 0, 0, 0, 0, 0], [-0.4, 0.3, -0.2, -0.4, 0.8, 0.4]):
    assert rig.policy("reach", goals=[np.array(READY) + offsets]).wait() == 0
    time.sleep(0.5)
    tip = rig.operator.observe()["tip/table"]
    np.testing.assert_allclose(tip, rig.sim.world()["tip"], atol=4e-3)


def test_the_camera_sees_the_arm_move(robot):
  rig    = robot()
  before = rig.operator.observe(["camera/front"])
  assert before["camera/front"].shape == (120, 160, 3) and before["camera/front"].std() > 10
  assert rig.policy("reach", goals=[np.array(READY) + [0.7, 0, 0, 0, 0, 0]]).wait() == 0
  after  = rig.operator.observe(["camera/front"])
  changed = np.abs(after["camera/front"].astype(int) - before["camera/front"]).max(axis=2) > 40
  assert 0.005 < changed.mean() < 0.6            # the arm, not the whole image
  assert after.age_s["camera/front"] < 0.3


def test_the_arm_pushes_an_object_across_the_table(robot):
  rig    = robot()
  target = np.array(rig.sim.world()["target"])
  origin = target - rig.sim.world()["tip"] + rig.operator.observe()["tip/arm"]      # in arm coordinates
  side   = np.array([0.0, 0.09, 0.0])
  height = np.array([0.0, 0.0, 0.03 - origin[2]])
  above  = np.array([0.0, 0.0, 0.14 - origin[2]])
  policy = rig.policy("visit", action_space="cartesian/arm", modalities=["joints", "tip/arm"], jaw=0.0, tolerance=0.02,
                      points=[origin + side + above, origin + side + height, origin - 0.4 * side + height], for_s=20)
  policy.wait(30)
  moved = np.array(rig.sim.world()["target"]) - target
  assert moved[1] < -0.015, f"the object moved by {moved}"


def test_a_limp_arm_falls_and_holds_where_it_is_caught(robot):
  rig  = robot([0.0, -0.3, 0.3, 0.6, 0.0, 0.3])
  high = rig.sim.world()["tip"][2]
  time.sleep(0.5)
  assert abs(rig.sim.world()["tip"][2] - high) < 0.03
  rig.operator.limp()
  wait_until(lambda: rig.sim.world()["tip"][2] < high - 0.05, "the arm to fall")
  rig.operator.hold()
  time.sleep(0.5)
  there = np.array(rig.sim.world()["tip"])
  time.sleep(0.5)
  assert np.linalg.norm(rig.sim.world()["tip"] - there) < 5e-3


def test_the_projects_policies_run_on_it_from_the_rest_pose(robot):
  """With the example config as it is: folded, outside the box, by the corridor."""
  rig = robot(ARM["home"])
  rig.drive("--policy", "go_to_pose", "--duration", "5", "--no-log", "--camera", "front", options=[
    f"policies.policy.params.q_goal={READY}", "policies.policy.params.duration_s=3"]).ends()
  np.testing.assert_allclose(rig.watch.now.q, READY, atol=SAG)
