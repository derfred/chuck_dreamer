"""The arm goes home, or to its ready pose, by itself: slowly, from any state."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError

from ..chuckd import ROOT, wait_until
from .test_http import Web, free_port
from .test_safety import ESCAPES

READY = [0.3, -0.7, 0.9, 0.7, 0.2, 0.5]
SLOW  = 0.4                          # rad/s, half of what `careful` allows


@pytest.fixture
def make_rig(make_rig):
  return lambda **more: make_rig(**{"safety": {"return_velocity": SLOW}, **more})


def arrives(rig, q, since: float) -> None:
  wait_until(lambda: rig.operator.status()["mode"] != "returning", "the arm to get there", 30)
  assert rig.operator.status()["mode"] == "braked"
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, q, rtol=0, atol=2 * rig.within)
  assert rig.watch.trace(since).top_speeds().max() < 1.15 * SLOW


def running(rig):
  rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.3)


def paused(rig):
  running(rig)
  rig.operator.pause()


def stopped(rig):
  running(rig)
  return rig.operator.estop("test")["estop"]["id"]


def limp(rig):
  rig.operator.limp()


@pytest.mark.parametrize("state", [None, running, paused, stopped, limp])
def test_the_arm_goes_to_its_ready_pose_from_any_state(make_rig, state):
  rig  = make_rig(arm={"ready": READY})
  stop = state and state(rig)
  said = rig.operator.return_to("ready", stop)
  # It may still be braking from what it did before.
  assert (said["mode"], said["returning"], said["session"], said["estop"]) == ("returning", "ready", None, None)
  since = rig.watch.now.at + (0.5 if state is running else 0.0)
  arrives(rig, READY, since)
  assert all(p.wait() == 3 and "ready pose" in p.ended["message"] for p in rig.policies if state is not stopped)
  rig.operator.return_to("home")
  arrives(rig, rig.home, since)
  assert rig.policy("reach", goals=[rig.pose(pan=0.1)]).wait() == 0


@pytest.mark.parametrize("wall", ESCAPES)
def test_an_arm_outside_its_box_comes_back_by_itself(make_rig, wall):
  rig  = make_rig(at=make_rig().pose(**ESCAPES[wall]))
  stop = wait_until(lambda: rig.operator.status()["estop"], "the e-stop")["id"]
  assert rig.outside(rig.watch.trace().tips()[-1]) > 0.003
  rig.operator.return_to("ready", stop)
  # Neither pose is given but home, so that is both.
  arrives(rig, rig.home, rig.watch.now.at)
  assert rig.operator.status()["estop"] is None
  assert rig.policy("reach", goals=[rig.pose(pan=0.1)]).wait() == 0


def test_it_is_stopped_on_the_way(make_rig):
  rig = make_rig(arm={"ready": READY})
  rig.operator.return_to("ready")
  rig.watch.wait_for_motion(0.05)
  for request in (rig.operator.limp, rig.operator.reload, lambda: rig.operator.session("test", rate_hz=10)):
    with pytest.raises(DaemonError) as e:
      request()
    assert e.value.code == "busy"
  assert rig.operator.hold()["mode"] == "braked"
  rig.watch.wait_for_rest()
  rig.watch.assert_stays()

  rig.operator.return_to("ready")
  rig.watch.wait_for_motion(0.03)
  stop = rig.operator.estop("hand in the way")["estop"]["id"]
  rig.watch.wait_for_rest()
  rig.watch.assert_stays()
  # Not past an e-stop that whoever asks has not seen.
  for named, code in ((None, "estopped"), (stop + 1, "wrong_estop")):
    with pytest.raises(DaemonError) as e:
      rig.operator.return_to("home", named)
    assert e.value.code == code
  rig.watch.assert_stays()
  assert np.abs(rig.watch.now.q - READY).max() > 0.1


def test_held_outside_the_box_it_is_stopped_again(make_rig):
  rig  = make_rig(at=make_rig().pose(**ESCAPES["left"]))
  stop = rig.operator.status()["estop"]["id"]
  rig.operator.return_to("ready", stop)
  rig.watch.wait_for_motion(0.02)
  assert rig.operator.hold()["estop"]["id"] == stop + 1
  rig.watch.wait_for_rest()
  rig.watch.assert_stays()


def test_fessels_pause_and_a_shell_have_a_part_in_it(make_rig):
  web = Web(free_port())
  rig = make_rig(arm={"ready": READY}, http={"listen": f"127.0.0.1:{web.port}"})

  def shell(*args):
    return subprocess.run([sys.executable, "-m", "chuck_dreamer.daemon", *args], capture_output=True, text=True, timeout=20,
                          cwd=ROOT, env={"CHUCKD_SOCKET": str(rig.chuckd.sock), "PATH": ""})
  assert "returning to its ready pose" in shell("ready").stdout
  assert web.state == "active"
  rig.operator.pause()
  rig.watch.wait_for_rest()
  assert web.state == "paused"
  since = rig.watch.now.at
  shell("home")
  arrives(rig, rig.home, since)


@pytest.mark.parametrize("arm, said", [
  ({"ready": [1.5, *READY[1:]]}, "outside the box"), ({"ready": [9.0, *READY[1:]]}, "arm.ready: shoulder_pan")])
def test_a_ready_pose_that_cannot_be_worked_from_is_refused(binary, tmp_path, arm, said):
  from ..chuckd import Chuckd
  chuckd = Chuckd(binary, tmp_path, {"arm": arm})
  run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  assert run.returncode == 1 and said in run.stderr
