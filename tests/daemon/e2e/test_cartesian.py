"""Policies that say where the tip goes rather than the joints."""

from __future__ import annotations

import json

import numpy as np
import pinocchio as pin
import pytest

from chuck_dreamer.common.fk import FK
from chuck_dreamer.daemon import DaemonError

from ..chuckd import ROOT

# In front of the arm, inside the box of `careful`.
POINTS = np.array([[0.25, 0.08, 0.12], [0.20, -0.08, 0.05], [0.30, 0.0, 0.15]])
JAW    = 0.8

# The table's coordinates: turned by 100 degrees and moved.
_a = np.deg2rad(100)
R  = np.array([[np.cos(_a), -np.sin(_a), 0], [np.sin(_a), np.cos(_a), 0], [0, 0, 1]])
T  = np.array([0.1, -0.25, 0.013])


def pose(q) -> pin.SE3:
  """Of the tip, by Pinocchio."""
  fk = FK(ROOT / "assets/urdf/SO101/so101_new_calib.urdf")
  fk(np.asarray(q)[:5])
  return fk.data.oMf[fk.ee_frame_id].copy()


def quaternion(rotation) -> np.ndarray:
  x, y, z, w = pin.Quaternion(rotation).coeffs()
  return np.array([w, x, y, z])


def passes(trace, points) -> None:
  """The tip has been at each of the points."""
  tips = trace.tips()
  for p in points:
    assert np.linalg.norm(tips - p, axis=1).min() < 3e-3


@pytest.fixture
def table_rig(make_rig, tmp_path):
  """A rig that knows where the table is."""
  file = tmp_path / "table_to_arm.json"
  file.write_text(json.dumps({"R": R.tolist(), "t": T.tolist(), "n_touches": 7}))
  return make_rig(arm={"table": str(file)})


def test_a_policy_takes_the_tip_through_points_in_arm_coordinates(rig):
  policy = rig.policy("visit", action_space="cartesian/arm", modalities=["joints", "tip/arm"], points=POINTS, jaw=JAW)
  assert policy.wait() == 0
  passes(rig.watch.trace(), POINTS)
  assert rig.watch.now.q[5] == pytest.approx(JAW, abs=0.02)
  assert max(step["ik_error_m"] for step in policy.steps) < 1e-4
  assert rig.watch.trace().modes <= {"normal", "braking", "braked"}


def test_a_policy_takes_the_tip_through_points_in_table_coordinates(table_rig):
  policy = table_rig.policy("visit", action_space="cartesian/table", modalities=["joints", "tip/table"],
                            tip="tip/table", points=POINTS @ R.T + T, jaw=JAW)
  assert policy.wait() == 0
  passes(table_rig.watch.trace(), POINTS)


def test_the_pose_of_the_tip_is_told_in_both_frames(table_rig):
  obs = table_rig.operator.observe()
  tip = pose(obs["joints"])
  np.testing.assert_allclose(obs["tip/arm"], tip.translation, atol=1e-9)
  np.testing.assert_allclose(obs["tip/table"], R @ tip.translation + T, atol=1e-9)
  for name, rotation in (("tip_quat/arm", tip.rotation), ("tip_quat/table", R @ tip.rotation)):
    assert abs(obs[name] @ quaternion(rotation)) == pytest.approx(1, abs=1e-9)
  frames = {name: about["frame"] for name, about in table_rig.operator.info["modalities"].items()}
  assert frames == {"joints": None, "tip/arm": "arm", "tip_quat/arm": "arm", "tip/table": "table", "tip_quat/table": "table"}


@pytest.mark.parametrize("space", ["arm", "table"])
def test_the_gripper_turns_as_asked(table_rig, space):
  """The orientation is that of a pose the arm can take, so it can have both."""
  goal     = pose(table_rig.pose(pan=0.3, wrist=0.4, roll=0.9, elbow=-0.3))
  rotation = goal.rotation if space == "arm" else R @ goal.rotation
  point    = goal.translation if space == "arm" else R @ goal.translation + T
  policy   = table_rig.policy("visit", action_space=f"cartesian/{space}", modalities=["joints", f"tip/{space}"],
                              tip=f"tip/{space}", points=[point], quat=quaternion(rotation), jaw=JAW, tolerance=-1, for_s=3)
  assert policy.wait() == 0
  there = pose(table_rig.watch.wait_for_rest().q)
  assert np.linalg.norm(there.translation - goal.translation) < 3e-3
  assert np.linalg.norm(pin.log3(there.rotation.T @ goal.rotation)) < 0.02
  assert policy.steps[-1]["ik_error_rad"] < 0.01


def test_a_point_out_of_reach_is_approached_and_the_policy_told(rig):
  policy = rig.policy("visit", profile="unboxed", action_space="cartesian/arm", modalities=["joints", "tip/arm"],
                      points=[[0.8, 0.0, 0.15]], jaw=JAW, for_s=3.0)
  assert policy.wait() == 0
  tip = pose(rig.watch.wait_for_rest().q).translation
  assert tip[0] > 0.38
  assert policy.steps[-1]["accepted"]
  assert policy.steps[-1]["ik_error_m"] == pytest.approx(np.linalg.norm(tip - [0.8, 0.0, 0.15]), abs=5e-3)


def test_the_box_holds_for_points_too(rig):
  policy = rig.policy("visit", action_space="cartesian/arm", modalities=["joints", "tip/arm"],
                      points=[[0.25, 0.0, -0.05]], jaw=JAW, for_s=3.0)
  assert policy.wait() == 0
  trace = rig.watch.trace()
  assert rig.outside(trace.tips()).max() <= 0.003
  assert trace.tips()[-1][2] < 0.03 and "estop" not in trace.modes


def test_the_tip_follows_a_moving_point(rig):
  policy = rig.policy("circle", rate_hz=50, action_space="cartesian/arm", center=[0.25, 0.0, 0.10], radius=0.04,
                      period_s=5.0, for_s=6.0)
  assert policy.wait() == 0
  tips   = np.array([pose(step["q"]).translation for step in policy.steps])
  wanted = np.array([step["target"] for step in policy.steps])
  late   = np.array([step["t"] for step in policy.steps]) > 1.0
  assert np.linalg.norm(tips - wanted, axis=1)[late].max() < 0.02
  assert np.ptp(tips[late], axis=0)[1:].min() > 0.07


def test_what_makes_no_sense_as_a_tip_is_refused(rig):
  with pytest.raises(DaemonError, match="arm.table") as e:
    rig.operator.session("test", rate_hz=10, action_space="cartesian/table")
  assert e.value.code == "action_space_unavailable"
  with rig.operator.session("test", rate_hz=10, action_space="cartesian/arm") as arm:
    for wrong in (dict(q=rig.home), dict(pos=POINTS[0]), dict(pos=[0.2, np.nan, 0.1], jaw=0.1),
                  dict(pos=POINTS[0], jaw=0.1, quat=[1, 1, 0, 0])):
      with pytest.raises(DaemonError) as e:
        arm.act(arm.observe(), **wrong)
      assert e.value.code == "invalid_action"
  rig.assert_never_moved(rig.home)
