"""What only an arm with servos can do: hold, let go, overheat and fall silent."""

from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import pytest

from ..chuckd import Chuckd, wait_until
from ..sim_arm import SimArm

HOLDING = [1] * 6
LIMP    = [0] * 6

LOST_AFTER_S = 1.0         # the daemon's default


@pytest.fixture
def driver() -> str:
  return "servos"


def driving(rig):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  return policy


def assert_set_up(sim):
  assert sim.state()["torque"] == HOLDING
  assert sim.register("p_coefficient") == [16] * 6
  assert sim.register("return_delay_time") == [0] * 6
  assert not any(phase & 0x10 for phase in sim.register("phase")), "still counting turns"
  assert sim.register("max_torque_limit") == [1000] * 5 + [500], "the jaw at half its force"


def assert_lost(rig, policy):
  """The daemon has given the arm up for good, and says so."""
  assert policy.wait() == 3
  status = wait_until(lambda: (s := rig.operator.status())["estop"] and s, "the e-stop")
  assert "no position from the arm" in json.dumps(status)
  again = rig.policy("reach", goals=[rig.home])
  assert again.wait() == 3


# -- taking over and letting go --------------------------------------------------

def test_an_arm_fresh_from_the_factory_is_set_up_without_a_jump(make_rig):
  """Its goal registers point far away, and servos go there on getting torque."""
  def prepare(sim):
    for joint in range(6):
      sim.set_register("goal_position", joint, 3000)
  rig = make_rig(prepare=prepare)
  assert_set_up(rig.sim)
  rig.watch.assert_stays()
  rig.assert_never_moved(rig.home)
  real = np.array(rig.sim.trace()["q"])
  assert np.abs(real - rig.home).max() < rig.within
  rig.assert_no_faults()


def test_a_killed_daemon_leaves_the_arm_holding_and_the_next_takes_over(rig):
  driving(rig)
  rig.chuckd.kill()
  time.sleep(0.5)
  left = rig.sim.state()
  assert left["torque"] == HOLDING
  rig.reboot()
  rig.watch.assert_stays()
  now = rig.sim.state()
  assert now["torque"] == HOLDING and now["let_go"] == left["let_go"], "it let go of the arm for a moment"
  np.testing.assert_allclose(now["q"], left["q"], atol=rig.within)
  assert rig.policy("reach", goals=[rig.home]).wait() == 0


@pytest.mark.parametrize("limp", [True, False])
def test_the_arm_goes_limp_on_an_orderly_exit_if_so_configured(make_rig, limp):
  rig = make_rig(arm={"feetech": {"limp_on_exit": limp}})
  driving(rig)
  assert rig.chuckd.stop() == 0
  assert rig.sim.state()["torque"] == (LIMP if limp else HOLDING)


# -- arms to be refused ------------------------------------------------------------

def refusal(binary, sim, tmp_path, **servos) -> str:
  config = sim.config()
  config["feetech"].update(servos)
  chuckd = Chuckd(binary, tmp_path, {"arm": config})
  run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  assert run.returncode not in (0, 101), run.stderr       # 101: a panic
  assert not chuckd.sock.exists()
  return run.stderr


@pytest.fixture
def sim(tmp_path):
  arm = SimArm(tmp_path, [0.0, -0.5, 0.8, 0.8, 0.0, 0.3], (-0.174, 1.75))
  yield arm
  arm.close()


@pytest.mark.parametrize("name", ["homing_offset", "min_position_limit", "max_position_limit"])
def test_an_arm_that_is_not_the_calibrated_one_is_refused(binary, sim, tmp_path, name):
  """Every angle would be wrong. It is not even given torque."""
  sim.set_register(name, 2, 1234)
  said = refusal(binary, sim, tmp_path)
  assert "servo 3" in said and name in said and "1234" in said
  assert sim.state()["torque"] == LIMP


def test_an_arm_that_does_not_answer_is_refused(binary, sim, tmp_path):
  sim.power(False)
  assert str(sim.port) in refusal(binary, sim, tmp_path)
  sim.plug(False)
  assert "cannot open" in refusal(binary, sim, tmp_path)


# -- trouble on the way --------------------------------------------------------------

@pytest.mark.parametrize("noise", [{"lost": 0.05, "garbled": 0.05}, {"late": 0.1}], ids=["bad", "slow"])
def test_an_arm_is_set_up_over_a_bad_line(make_rig, noise):
  """An answer does not say what it answers. One that comes late must not be
  taken for the next one, or the servos seem to have settings they do not have."""
  rig = make_rig(prepare=lambda sim: sim.noise(**noise))
  rig.sim.noise()
  assert_set_up(rig.sim)
  rig.assert_never_moved(rig.home)


def test_lost_and_garbled_answers_are_survived(rig):
  rig.sim.noise(lost=0.04, garbled=0.04)
  start = rig.watch.now.at
  assert rig.policy("reach", goals=[rig.pose(pan=0.4), rig.home]).wait() == 0
  trace = rig.watch.trace(start)
  assert "BUS_ERROR" in trace.faults and "estop" not in trace.modes


def test_silence_stops_the_arm_and_it_goes_on_afterwards(rig):
  """Shorter than what makes the daemon give up."""
  policy = driving(rig)
  rig.sim.noise(lost=1.0)
  time.sleep(0.5)
  # Nobody can see the arm, not even the watch. The simulation can.
  begun = time.monotonic()
  time.sleep(0.2)
  q = np.array(rig.sim.trace(begun)["q"])
  assert np.ptp(q, axis=0).max() < rig.within, "it moved on blindly"
  assert "STALE_Q" in rig.operator.observe().faults
  rig.sim.noise()
  policy.wait_for_steps(3)
  rig.watch.wait_for_motion(0.1)
  assert policy.running and rig.operator.status()["estop"] is None


@pytest.mark.parametrize("accident", ["power cut", "cable unplugged"])
def test_an_arm_gone_for_good_ends_the_session(rig, accident):
  policy = driving(rig)
  rig.sim.power(False) if accident == "power cut" else rig.sim.plug(False)
  assert_lost(rig, policy)
  # And stays given up when it is back: it is limp, and has lost its settings.
  rig.sim.power(True) if accident == "power cut" else rig.sim.plug(True)
  time.sleep(LOST_AFTER_S)
  assert rig.policy("reach", goals=[rig.home]).wait() == 3
  if accident == "power cut":
    assert rig.sim.state()["torque"] == LIMP
  # A restart brings it back.
  rig.chuckd.stop()
  rig.reboot()
  assert rig.sim.state()["torque"] == HOLDING
  assert rig.policy("reach", goals=[rig.home]).wait() == 0


@pytest.mark.parametrize("health, fault", [({"temperature": 70}, "OVER_TEMP"), ({"voltage": 8.0}, "UNDER_VOLT")])
def test_the_health_of_the_servos_is_reported(rig, health, fault):
  rig.sim.health(**health)
  wait_until(lambda: fault in rig.watch.now.faults, fault)
  rig.sim.health()
  wait_until(lambda: not rig.watch.now.faults, "the servos to recover")


def test_an_arm_pushed_out_of_its_box_stops_the_policy(rig):
  policy = driving(rig)
  rig.pushed = True
  rig.sim.push(rig.pose(pan=0.9, lift=0.5, elbow=-0.8, wrist=-0.6))
  assert policy.wait() == 3
  latch = rig.operator.status()["estop"]
  assert latch["reason"] == "workspace breach" and latch["breach"]["outside_by_m"] > 0.003
