"""The limits a policy cannot get past, whatever it asks for."""

from __future__ import annotations

import itertools
import subprocess

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from chuck_dreamer.common.fk import FK

from ..chuckd import ROOT, Chuckd

BREACH_TOLERANCE = 0.003    # m, the daemon's default

# Offsets from home whose tip is beyond one wall of the box of `careful`.
ESCAPES = {
  "left":  dict(pan=-0.9, lift=0.5, elbow=-0.8, wrist=-0.6),
  "right": dict(pan=0.9, lift=0.5, elbow=-0.8, wrist=-0.6),
  "down":  dict(lift=0.4),
  "up":    dict(elbow=-0.6, wrist=-1.2),
  "back":  dict(pan=1.2),
}


@pytest.mark.parametrize("sign", [1, -1])
def test_targets_beyond_the_joint_limits_end_at_the_limits(make_rig, sign):
  quick = {"max_velocity": 6.0, "max_acceleration": 40.0}
  rig   = make_rig(safety={"profiles": {"unboxed": quick}})
  rig.policy("lean", profile="unboxed", goal=[sign * 9.0] * 6, for_s=2.5)
  rig.watch.wait_for_motion()
  assert rig.policies[0].wait() == 0
  limit = rig.upper if sign > 0 else rig.lower
  if rig.sim is not None:
    limit = np.clip(limit, -np.pi, np.pi)        # as far as the encoders go
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, limit, atol=0.01)


@pytest.mark.parametrize("offsets", ESCAPES.values(), ids=ESCAPES.keys())
def test_the_tip_stops_at_the_wall_and_comes_back(rig, offsets):
  policy = rig.policy("lean", goal=rig.pose(**offsets), for_s=3.0)
  assert policy.wait() == 0
  trace = rig.watch.trace()
  tips  = trace.tips()
  assert rig.outside(tips).max() <= BREACH_TOLERANCE
  assert "estop" not in trace.modes
  # It went up to the wall, rather than giving up far from it.
  box = rig.profiles["careful"]["workspace"]
  assert np.minimum(tips[-1] - box["lower"], box["upper"] - tips[-1]).min() < 0.03
  assert np.linalg.norm(tips[-1] - tips[0]) > 0.02

  assert rig.policy("reach", goals=[rig.home]).wait() == 0


def test_the_same_goal_is_reached_without_a_box(rig):
  """It is the box that stops the arm above. And once out there, no session
  with the box starts, until one without it has brought the arm back."""
  goal = rig.pose(**ESCAPES["left"])
  assert rig.policy("reach", profile="unboxed", goals=[goal]).wait() == 0
  assert rig.outside(rig.watch.trace().tips()).max() > 0.02

  refused = rig.policy("reach", goals=[rig.home])
  assert refused.wait() == 3
  assert refused.ended["code"] == "outside_workspace"
  rig.watch.assert_stays()
  assert rig.operator.status()["estop"] is None

  assert rig.policy("reach", profile="unboxed", goals=[rig.home]).wait() == 0
  assert rig.policy("reach", goals=[rig.pose(pan=0.1)]).wait() == 0


def test_an_arm_found_outside_its_box_does_not_move(make_rig):
  out = make_rig().pose(**ESCAPES["left"])
  rig = make_rig(at=out)
  latch = rig.operator.status()["estop"]
  assert latch["reason"] == "workspace breach"
  assert latch["breach"]["outside_by_m"] == pytest.approx(rig.outside(rig.watch.trace().tips()).max(), abs=1e-6)
  policy = rig.policy("reach", profile="unboxed", goals=[rig.home])
  assert policy.wait() == 3
  assert policy.ended["code"] == "estopped"
  # Still outside, so releasing it only makes for another.
  assert rig.operator.release(latch["id"])["estop"]["id"] > latch["id"]
  rig.watch.assert_stays()
  rig.assert_never_moved(out)
  # Released for a tick, perhaps, but never free to move.
  assert rig.watch.trace().modes <= {"estop", "braked"}


# -- a rest pose outside the box --------------------------------------------------------

FOLDED = [0.0, -2.8, 0.5, 1.5, 0.0, 0.3]    # the tip is 0.1 m behind the box
FUNNEL = 0.04


def folded(**workspace):
  return {"arm": {"home": FOLDED}, "safety": {"profiles": {"careful": {"workspace": workspace}}}}


def outside_funnel(rig, tips):
  """How far each tip is outside both the box and the corridor to the rest pose, m."""
  box     = rig.profiles["careful"]["workspace"]
  home    = FK(ROOT / "assets/urdf/SO101/so101_new_calib.urdf")(FOLDED[:5])
  face    = [(box["lower"][0], y, z) for y in (box["lower"][1], box["upper"][1])
             for z in (box["lower"][2], box["upper"][2])]
  cube    = home + FUNNEL * np.array(list(itertools.product((-1, 1), repeat=3)))
  walls   = ConvexHull(np.vstack([face, cube])).equations
  funnel  = (tips @ walls[:, :3].T + walls[:, 3]).max(axis=1)
  return np.minimum(rig.outside(tips), np.maximum(funnel, 0.0))


def test_an_arm_that_rests_outside_its_box_gets_in_and_back(make_rig):
  rig    = make_rig(at=FOLDED, **folded(funnel_m=FUNNEL))
  inside = [0.0, -1.57, 1.57, 0.0, 0.0, 0.3]
  assert rig.policy("reach", goals=[inside, FOLDED]).wait() == 0
  tips = rig.watch.trace().tips()
  assert rig.outside(tips).max() > 0.08 and (rig.outside(tips) == 0).any()
  assert outside_funnel(rig, tips).max() <= BREACH_TOLERANCE


@pytest.mark.parametrize("offsets", [dict(elbow=-0.6, wrist=-1.5), dict(lift=-0.4), dict(wrist=-3.0)],
                         ids=["up", "back", "over"])
def test_the_corridor_to_the_rest_pose_has_walls(make_rig, offsets):
  rig = make_rig(at=FOLDED, **folded(funnel_m=FUNNEL))
  assert rig.policy("lean", goal=rig.pose(**offsets), for_s=2.5).wait() == 0
  trace = rig.watch.trace()
  assert outside_funnel(rig, trace.tips()).max() <= BREACH_TOLERANCE
  assert "estop" not in trace.modes
  assert np.abs(trace.q[-1] - rig.home).max() > 0.02
  assert rig.policy("reach", goals=[rig.home]).wait() == 0


def test_a_rest_pose_outside_the_box_is_refused_without_a_funnel(binary, tmp_path):
  chuckd = Chuckd(binary, tmp_path, folded())
  run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  assert run.returncode == 1
  assert "careful" in run.stderr and "funnel_m" in run.stderr, run.stderr
