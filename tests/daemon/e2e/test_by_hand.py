"""A limp arm that is moved by hand, and the tools for a person at the bench."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib

import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError

from ..chuckd import ROOT, wait_until
from .test_safety import ESCAPES

LIMP, HOLDING = [0] * 6, [1] * 6


@pytest.fixture
def driver() -> str:
  return "servos"                    # nobody can push the fake arm


def tool(rig, *args, input: str | None = None):
  return subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=20, cwd=ROOT, input=input,
                        env={"CHUCKD_SOCKET": str(rig.chuckd.sock), "PATH": ""})


def push(rig, q) -> None:
  rig.pushed = True
  rig.sim.push(q)


def test_a_limp_arm_is_moved_by_hand_and_holds_where_it_is_left(rig):
  assert rig.operator.limp()["mode"] == "limp"
  assert rig.sim.state()["torque"] == LIMP
  there = rig.pose(pan=0.4, elbow=-0.2)
  push(rig, there)
  rig.watch.assert_stays()
  with pytest.raises(DaemonError) as e:
    rig.operator.session("test", rate_hz=10)
  assert e.value.code == "limp"

  assert rig.operator.hold()["mode"] == "braked"
  assert rig.sim.state()["torque"] == HOLDING
  rig.watch.assert_stays()
  np.testing.assert_allclose(rig.watch.now.q, there, atol=rig.within)
  assert rig.policy("reach", goals=[rig.home]).wait() == 0


def test_an_arm_outside_its_box_is_brought_back_by_hand(make_rig):
  rig  = make_rig(at=make_rig().pose(**ESCAPES["left"]))
  stop = rig.operator.status()["estop"]["id"]
  with pytest.raises(DaemonError) as e:
    rig.operator.limp()
  assert e.value.code == "estopped" and str(stop) in str(e.value)
  assert rig.sim.state()["torque"] == HOLDING

  assert rig.operator.limp(stop)["estop"] is None
  # Held while it is still outside, it is stopped again.
  stop = rig.operator.hold()["estop"]["id"]
  rig.operator.limp(stop)
  push(rig, rig.home)
  assert rig.operator.hold()["mode"] == "braked"
  assert rig.policy("reach", goals=[rig.pose(pan=0.1)]).wait() == 0


def test_an_arm_does_not_go_limp_under_a_policy(rig):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  before = rig.sim.state()["let_go"]
  with pytest.raises(DaemonError) as e:
    rig.operator.limp()
  assert e.value.code == "busy"
  policy.wait_for_steps(3)
  assert rig.sim.state()["let_go"] == before


def test_an_estop_has_a_limp_arm_hold(rig):
  rig.operator.limp()
  there = rig.pose(pan=-0.3)
  push(rig, there)
  assert rig.operator.estop("careful")["mode"] == "estop"
  rig.watch.assert_stays()
  assert rig.sim.state()["torque"] == HOLDING
  np.testing.assert_allclose(rig.watch.now.q, there, atol=rig.within)


# -- tools ---------------------------------------------------------------------------

def shell(rig, *args):
  return tool(rig, "-m", "chuck_dreamer.daemon", *args)


def test_the_arm_can_be_stopped_from_a_shell(rig):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  assert "lean" in shell(rig, "status").stdout
  assert "paused" in shell(rig, "pause").stdout
  rig.watch.wait_for_rest()
  assert "normal" in shell(rig, "resume").stdout
  rig.watch.wait_for_motion(0.1)
  assert "hand in the way" in shell(rig, "stop", "hand", "in", "the", "way").stdout
  assert policy.wait() == 3 and "hand in the way" in policy.ended["message"]

  refused = shell(rig, "release", "7")
  assert refused.returncode == 1 and "number 1" in refused.stderr
  assert json.loads(shell(rig, "--json", "release", "1").stdout)["estop"] is None
  assert "limp" in shell(rig, "limp").stdout
  assert "braked" in shell(rig, "hold").stdout
  assert "careful" in json.loads(shell(rig, "--json", "info").stdout)["safety_profiles"]
  offers = shell(rig, "info").stdout
  assert "careful *" in offers and "slow, inside the box" in offers and "tip/arm" in offers and "shoulder_pan" in offers

  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  assert "operator" in shell(rig, "end").stdout
  assert policy.wait() == 3


def test_the_shell_says_when_there_is_no_daemon(rig):
  rig.chuckd.stop()
  gone = shell(rig, "status")
  assert gone.returncode == 2 and str(rig.chuckd.sock) in gone.stderr


def test_the_box_is_found_by_touching_its_walls(rig, tmp_path):
  points = tmp_path / "points.json"
  probe  = subprocess.Popen(
    [sys.executable, "scripts/lab/probe_box.py", "record", "--out", str(points), "--clearance", "0.01"], cwd=ROOT,
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={"CHUCKD_SOCKET": str(rig.chuckd.sock), "PATH": ""})
  probe.stdin.write("\n")
  probe.stdin.flush()
  touches = {"x+": dict(lift=0.4, wrist=-0.6), "x-": dict(lift=-0.6, elbow=0.4), "y+": dict(pan=-0.8), "y-": dict(pan=0.8),
             "z+": dict(elbow=-0.6, wrist=-1.0), "z-": dict(lift=0.3)}
  tips = {}
  for n, (tag, offsets) in enumerate(touches.items()):
    if n == 0:
      wait_until(lambda: rig.operator.status()["mode"] == "limp", "the arm to go limp")
    push(rig, rig.pose(**offsets))
    rig.watch.now
    rig.watch.now
    probe.stdin.write(tag + "\n")
    probe.stdin.flush()
    wait_until(lambda: points.exists() and points.read_text().count('"tag"') > n, f"{tag} to be kept")
    tips[tag] = rig.operator.observe()["tip/arm"]
  said, _ = probe.communicate("q\n", timeout=10)
  assert probe.returncode == 0

  box = tomllib.loads(said[said.index("[safety"):said.index("the arm holds")])["safety"]["profiles"]["careful"]["workspace"]
  np.testing.assert_allclose(box["lower"], [tips["x-"][0] + 0.01, tips["y-"][1] + 0.01, tips["z-"][2] + 0.01], atol=2e-3)
  np.testing.assert_allclose(box["upper"], [tips["x+"][0] - 0.01, tips["y+"][1] - 0.01, tips["z+"][2] - 0.01], atol=2e-3)
  assert rig.sim.state()["torque"] == HOLDING
  # The poses to try the box with are the touches, for examples/poses.py.
  poses = json.loads(points.with_name("points_walls.json").read_text())
  np.testing.assert_allclose(poses, [
    rig.pose(**touches[tag]) for tag in ("x-", "x+", "y-", "y+", "z-", "z+")], atol=2 * rig.within)
