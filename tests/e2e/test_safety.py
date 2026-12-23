"""The safety envelope, judged by where the simulated arm really went."""

from __future__ import annotations

import time

import numpy as np
import pytest

from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.harness import Runtime

from .harness import (
  BOX, BREACH_TOL, HOME, POSE_SEQUENCE, STEP_RAD, Run,
  outside_box, pose, record, running, shove, sim_config, tracker, wait_until,
)

BOXED = ["safety=example_box"]
ATOL  = 3 * STEP_RAD

# Joint goals whose tip lies beyond one wall of the example box.
ESCAPES = {
  "left":  pose(pan=-1.0, lift=0.8, elbow=-0.8),
  "right": pose(pan=1.0, lift=0.8, elbow=-0.8),
  "down":  pose(elbow=0.6),
  "up":    pose(elbow=-0.8),
  "back":  pose(lift=-1.2),
}


# -- joint limits -------------------------------------------------------------


@pytest.mark.parametrize("sign", [1, -1])
def test_goals_beyond_the_joint_limits_stop_at_the_limits(tmp_path, sign):
  cfg   = sim_config(tmp_path, policy_params={"q_goal": [sign * 9.0] * 6, "duration_s": 0.5}, runtime={
    "control_loop": {"safety": {"max_velocity": 6.0, "max_acceleration": 40.0}}})
  run   = record(cfg, 2.2)
  limit = cfg.runtime.control_loop.joint_limits
  # The simulated encoder spans one turn centred on zero, so the arm cannot
  # follow shoulder_lift's configured -3.32 rad past -pi.
  ends  = np.clip([limit.lower, limit.upper], -np.pi, np.pi)
  q     = run.truth.values("sim/state/q")
  assert np.all(q >= np.array(limit.lower) - ATOL) and np.all(q <= np.array(limit.upper) + ATOL)
  np.testing.assert_allclose(run.q_final, ends[1] if sign > 0 else ends[0], atol=ATOL)
  assert run.rec.values("control/clamped").max() == 1


# -- the workspace box --------------------------------------------------------


@pytest.mark.parametrize("goal", ESCAPES.values(), ids=ESCAPES.keys())
def test_the_tip_stops_at_the_wall(tmp_path, goal):
  assert outside_box(tracker()(np.array(goal)))[0] > 0.02           # the goal really is outside
  run = record(sim_config(tmp_path, groups=BOXED, policy_params={"q_goal": goal, "duration_s": 1.0}), 2.5)
  tip = run.truth.values("sim/state/ee_pos")

  assert outside_box(tip).max() <= BREACH_TOL
  # Slowed down at the wall rather than stopped far from it or e-stopped.
  assert np.abs(np.stack([tip[-1] - BOX[0], BOX[1] - tip[-1]])).min() < 0.03
  assert run.rec.values("control/ws_scale").min() < 1.0
  assert not run.rec.events("estop") and set(run.rec.texts("control/mode")) <= {"normal", "braking", "braked"}


def test_without_a_box_the_same_goal_leaves_it(tmp_path):
  """The control experiment: it is the envelope that stops the arm above."""
  run = record(sim_config(tmp_path, policy_params={"q_goal": ESCAPES["left"], "duration_s": 0.8}), 1.8)
  assert outside_box(run.truth.values("sim/state/ee_pos")).max() > 0.02
  np.testing.assert_allclose(run.q_final, ESCAPES["left"], atol=ATOL)


def test_the_arm_can_come_back_from_the_wall(tmp_path):
  params = {"poses": [ESCAPES["left"]], "relative": False, "move_s": 1.0, "hold_s": 0.5}
  run    = record(sim_config(tmp_path, groups=BOXED, policy=POSE_SEQUENCE, policy_params=params), 3.4)
  tip    = run.truth.values("sim/state/ee_pos")
  assert tip[:, 1].max() > 0.17                                     # it did lean on the wall
  np.testing.assert_allclose(run.q_final, HOME, atol=ATOL)
  assert not run.rec.events("estop")


# A box the home tip (x = 0.25) sits behind.
FAR_BOX = [[0.265, -0.20, 0.02], [0.45, 0.20, 0.30]]


def test_a_home_outside_the_box_is_refused(tmp_path):
  cfg = sim_config(tmp_path, runtime={"control_loop": {"safety": {"workspace": FAR_BOX}}})
  with pytest.raises(ValueError, match="does not contain the arm's home pose"):
    Runtime(cfg)
  assert not list(tmp_path.iterdir())


def test_a_funnel_lets_the_arm_out_of_a_home_outside_the_box_and_back(tmp_path):
  reach = pose(lift=0.6, elbow=-0.6)
  assert outside_box(tracker()(np.array(reach)), np.array(FAR_BOX))[0] == 0.0
  cfg   = sim_config(tmp_path, policy=POSE_SEQUENCE,
                     policy_params={"poses": [reach], "relative": False, "move_s": 1.2, "hold_s": 0.8},
                     runtime={"control_loop": {"safety": {"workspace": FAR_BOX, "workspace_funnel_m": 0.03}}})
  run   = record(cfg, 4.4)
  tip   = run.truth.values("sim/state/ee_pos")
  assert outside_box(tip, np.array(FAR_BOX)).min() == 0.0           # got into the box
  np.testing.assert_allclose(run.q_final, HOME, atol=0.02)          # and home again
  assert not run.rec.events("estop")


# -- breaches -----------------------------------------------------------------


def test_powering_on_outside_the_box_latches_and_never_commands(tmp_path):
  cfg = sim_config(tmp_path, groups=BOXED, runtime={"backend": {"params": {"q_init": ESCAPES["left"]}}})
  with running(cfg) as rt:
    breach = wait_until(lambda: rt.control_loop.status().breach, what="the breach")
    time.sleep(0.3)
    assert rt.control_loop.mode is ControlMode.ESTOP
    assert breach.outside_by_m > 0.02
    np.testing.assert_allclose(breach.ee_pos, tracker()(np.array(ESCAPES["left"])), atol=2e-3)
    # A release while still outside latches again, with a fresh record.
    rt.control_loop.release(timeout=0.0)
    again = wait_until(lambda: (b := rt.control_loop.status().breach) and b.tick > breach.tick and b, what="the re-latch")
    assert again.outside_by_m > 0.02
    assert rt.backend.sim.bus.stats["writes"] == 0
  run = Run.of(rt)
  np.testing.assert_allclose(run.q_final, ESCAPES["left"], atol=ATOL)
  assert len(run.rec.events("workspace_breach")) == len(run.rec.events("estop")) == 2
  assert "sim/command/q" not in run.truth.entities


def test_an_arm_pushed_out_of_the_box_freezes_until_it_is_back_and_released(tmp_path):
  goal = pose(pan=0.3)                                              # inside the box
  with running(sim_config(tmp_path, groups=BOXED, policy_params={"q_goal": goal, "duration_s": 0.3})) as rt:
    wait_until(lambda: abs(rt.backend.true_positions()[0] - 0.3) < ATOL, what="the goal")
    shove(rt, ESCAPES["right"])
    wait_until(lambda: rt.control_loop.mode is ControlMode.ESTOP, what="the e-stop")
    assert rt.control_loop.status().breach is not None
    time.sleep(0.3)
    np.testing.assert_allclose(rt.backend.true_positions(), ESCAPES["right"], atol=ATOL)   # frozen where it was pushed

    # Pushed back in: still latched. Only the release lets the policy move it.
    shove(rt, HOME)
    time.sleep(0.2)
    assert rt.control_loop.mode is ControlMode.ESTOP
    assert abs(rt.backend.true_positions()[0] - 0.3) > 0.1
    assert rt.control_loop.release(timeout=2.0)
    wait_until(lambda: abs(rt.backend.true_positions()[0] - 0.3) < ATOL, what="the goal again")
    assert rt.control_loop.status().breach is None
  assert len(Run.of(rt).rec.events("estop")) == 1


# -- operator stops -----------------------------------------------------------


def _long_move(tmp_path):
  return sim_config(tmp_path, policy_params={"q_goal": pose(pan=1.6), "duration_s": 1.6})


def test_an_estop_mid_motion_freezes_the_arm_and_release_resumes(tmp_path):
  with running(_long_move(tmp_path)) as rt:
    wait_until(lambda: rt.backend.true_positions()[0] > 0.4, what="motion")
    assert rt.control_loop.request_estop(timeout=1.0, reason="operator")
    time.sleep(0.15)
    frozen = rt.backend.true_positions()
    time.sleep(0.4)
    np.testing.assert_allclose(rt.backend.true_positions(), frozen, atol=1e-9)
    assert frozen[0] < 1.0
    assert rt.control_loop.status().breach is None

    assert rt.control_loop.release(timeout=1.0)
    wait_until(lambda: abs(rt.backend.true_positions()[0] - 1.6) < ATOL, what="the goal")
  run = Run.of(rt)
  assert len(run.rec.events("estop")) == 1 and "operator" in run.rec.events("estop")[0]
  modes = run.rec.texts("control/mode")
  assert {"normal", "estop"} <= set(modes)
  # The policy caught up on wall time during the stop; the arm must not jump to it.
  t, q  = run.rec.series("control/q_cmd")
  assert np.abs((q[5:] - q[:-5]) / (t[5:] - t[:-5])[:, None]).max() < 1.5 * 1.15


def test_shutdown_mid_motion_brakes_to_a_standstill(tmp_path):
  with running(_long_move(tmp_path)) as rt:
    wait_until(lambda: rt.backend.true_positions()[0] > 0.5, what="motion")
  run = Run.of(rt)
  assert rt.control_loop.mode is ControlMode.BRAKED
  assert 0.5 < run.q_final[0] < 1.0                                 # stopped short of the goal
  run.assert_ended_at_rest()
  # A coast-down, not a cut: the last commands get closer and closer together.
  q_cmd = run.rec.values("control/q_cmd")[:, 0]
  modes = run.rec.texts("control/mode")
  steps = np.abs(np.diff(q_cmd[modes.index("braking") - 1:]))
  assert steps[-1] < 1e-3 < steps[0]


def test_shutdown_of_an_estopped_arm_leaves_it_where_it_froze(tmp_path):
  with running(_long_move(tmp_path)) as rt:
    wait_until(lambda: rt.backend.true_positions()[0] > 0.3, what="motion")
    rt.control_loop.request_estop()
    time.sleep(0.2)
    frozen = rt.backend.true_positions()
    t0     = time.monotonic()
  assert rt.control_loop.mode is ControlMode.ESTOP
  assert time.monotonic() - t0 < 5.0
  np.testing.assert_allclose(Run.of(rt).q_final, frozen, atol=1e-6)
