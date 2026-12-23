"""Every bundled policy moves the simulated arm where it says it will."""

from __future__ import annotations

import time

import numpy as np
import pytest

from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.modalities import ModalityError
from chuck_dreamer.runtime.harness import Runtime

from .harness import (
  FIGURE_EIGHT, GO_TO_POSE, HOME, MANUAL, POSE_SEQUENCE, SINE_SWEEP, STEP_RAD,
  pose, record, running, runtime_threads, sim_config, tracker, wait_until,
)

# Settling accuracy: encoder quantisation, plus lerobot's int() truncation.
ATOL = 3 * STEP_RAD


def test_go_to_pose_reaches_the_goal_and_holds_it(tmp_path):
  goal = pose(pan=0.5, lift=0.2, elbow=-0.3, wrist=0.3, roll=-0.4, jaw=0.6)
  run  = record(sim_config(tmp_path, policy_params={"q_goal": goal, "duration_s": 1.0}), 2.0)

  np.testing.assert_allclose(run.truth.values("sim/state/q")[0], HOME, atol=ATOL)
  np.testing.assert_allclose(run.q_final, goal, atol=ATOL)
  np.testing.assert_allclose(run.rec.values("control/q_meas")[-1], goal, atol=ATOL)
  run.assert_ended_at_rest()
  assert not run.rec.events("estop")


def test_go_to_pose_without_a_goal_holds_home(tmp_path):
  run = record(sim_config(tmp_path), 0.6)
  np.testing.assert_allclose(run.truth.values("sim/state/q"), np.tile(HOME, (len(run.truth.values("sim/state/q")), 1)), atol=ATOL)


def test_the_arm_starts_from_where_it_was_left(tmp_path):
  """Power-on away from home: the arm is walked to the goal, not snapped to it."""
  start = pose(pan=-0.4, wrist=0.3)
  cfg   = sim_config(tmp_path, runtime={"backend": {"params": {"q_init": start}}})
  run   = record(cfg, 1.5)
  q     = run.truth.values("sim/state/q")
  np.testing.assert_allclose(q[0], start, atol=ATOL)
  np.testing.assert_allclose(run.q_final, HOME, atol=ATOL)
  # The first command continues from the measured pose instead of jumping to home.
  assert np.abs(run.rec.values("control/q_cmd")[0] - start).max() < 0.05


def test_sine_sweep_oscillates_with_the_configured_amplitude(tmp_path):
  amplitude = [0.3, 0.0, 0.0, 0.2, 0.0, 0.0]
  run = record(sim_config(tmp_path, policy=SINE_SWEEP, policy_params={"amplitude": amplitude, "freq_hz": 0.5}), 2.6)
  q   = run.truth.values("sim/state/q") - HOME
  for joint, amp in enumerate(amplitude):
    assert q[:, joint].max() == pytest.approx(amp, abs=0.06)
    if amp:
      assert q[:, joint].min() == pytest.approx(-amp, abs=0.06)


@pytest.mark.parametrize("profile", ["minjerk", "linear"])
def test_pose_sequence_visits_each_pose_and_returns_home(tmp_path, profile):
  offsets = [[0.3, 0, 0, 0, 0, 0], [0, 0, 0, -0.3, 0, 0]]
  params  = {"poses": offsets, "move_s": 0.6, "hold_s": 0.35, "profile": profile}
  run     = record(sim_config(tmp_path, policy=POSE_SEQUENCE, policy_params=params), 4.2)
  q       = run.truth.values("sim/state/q")
  reached = [int(np.argmin(np.abs(q - (HOME + o)).max(axis=1))) for o in offsets]
  assert reached == sorted(reached)
  for i, offset in zip(reached, offsets):
    np.testing.assert_allclose(q[i], HOME + offset, atol=0.02)
  # Between the two poses the arm was back home.
  between = q[reached[0]:reached[1]]
  assert np.abs(between - HOME).max(axis=1).min() < 0.02
  np.testing.assert_allclose(run.q_final, HOME, atol=ATOL)


@pytest.mark.parametrize("plane", ["yz", "xy", "xz"])
def test_figure_eight_draws_the_curve_with_the_real_tip(tmp_path, plane):
  params = {"width_m": 0.08, "height_m": 0.04, "period_s": 2.5, "plane": plane, "ramp_s": 0.5}
  # Headroom in rate and acceleration: this is about the path, not the shaping.
  run    = record(sim_config(tmp_path, policy=FIGURE_EIGHT, policy_params=params, runtime={
    "policy_rate_hz": 25, "control_loop": {"safety": {"max_acceleration": 12.0}}}), 3.4)
  fk     = tracker()
  u, v   = {"yz": (1, 2), "xy": (0, 1), "xz": (0, 2)}[plane]
  (w,)   = set(range(3)) - {u, v}
  # The joint goals put the tip on the curve: in its plane, and on Gerono's
  # lemniscate once the ramp is over.
  t, q   = run.rec.series("policy/action_q")
  goal   = (np.array([fk(x) for x in q]) - fk(HOME))[t > t[0] + 0.6]
  np.testing.assert_allclose(goal[:, w], 0.0, atol=1e-4)
  a, b   = goal[:, u] / 0.04, goal[:, v] / 0.02
  np.testing.assert_allclose(b ** 2, 4 * a ** 2 * (1 - a ** 2), atol=0.02)
  # The real tip draws both lobes. Loosely: the trajectory layer shapes each
  # joint on its own, which rounds the curve off and bends it out of plane.
  tip    = run.truth.values("sim/state/ee_pos") - fk(HOME)
  assert 0.028 < tip[:, u].max() < 0.050 and -0.050 < tip[:, u].min() < -0.028
  assert 0.008 < tip[:, v].max() < 0.030 and -0.030 < tip[:, v].min() < -0.008
  assert np.abs(tip[:, w]).max() < 0.02


def test_scripted_teleop_moves_the_follower_like_the_leader(tmp_path):
  """Leader reader -> modality -> manual policy -> control loop -> servos."""
  waypoints = [pose(), pose(pan=0.4, wrist=-0.2, jaw=0.8), pose(pan=-0.2)]
  run = record(sim_config(tmp_path, policy=MANUAL, runtime={
    "leader": {"enabled": True, "target": "chuck_dreamer.runtime.teleop:ScriptedLeaderReader",
               "params": {"waypoints": waypoints, "durations": 0.9}},
  }), 2.8)
  leader = run.rec.values("obs/leader_qpos")
  np.testing.assert_allclose(leader[-1], waypoints[-1], atol=1e-6)
  np.testing.assert_allclose(run.q_final, waypoints[-1], atol=ATOL)
  assert run.truth.values("sim/state/q")[:, 0].max() > 0.3          # it went through the middle waypoint
  assert run.truth.values("sim/state/q")[:, 5].max() > 0.6          # jaw included


def test_manual_without_a_leader_holds_home(tmp_path):
  run = record(sim_config(tmp_path, policy=MANUAL), 0.5)
  np.testing.assert_allclose(run.q_final, HOME, atol=ATOL)
  assert "obs/leader_qpos" not in run.rec.entities


# -- shaping ------------------------------------------------------------------


def test_a_step_command_is_shaped_to_the_velocity_and_acceleration_limits(tmp_path):
  """A policy that jumps 1.2 rad in one step still yields a bounded reference."""
  v_max, a_max = 1.0, 3.0
  run = record(sim_config(tmp_path, policy_params={"q_goal": pose(pan=1.2), "duration_s": 0.01}, runtime={
    "control_loop": {"safety": {"max_velocity": v_max, "max_acceleration": a_max}},
  }), 2.6)
  t, target = run.rec.series("control/q_cmd")
  # Averaged over ~100 ms, so the telemetry stamps' jitter does not matter.
  v = (target[5:, 0] - target[:-5, 0]) / (t[5:] - t[:-5])
  assert 0.5 * v_max < v.max() < 1.15 * v_max
  assert v.min() > -0.1                                             # no ringing back
  np.testing.assert_allclose(run.q_final, pose(pan=1.2), atol=ATOL)


def test_a_slower_limit_makes_a_slower_arm(tmp_path):
  def travelled(name, v_max):
    cfg = sim_config(tmp_path / name, policy_params={"q_goal": pose(pan=1.5), "duration_s": 0.01},
                     runtime={"control_loop": {"safety": {"max_velocity": v_max}}})
    return record(cfg, 1.0).q_final[0]
  assert travelled("slow", 0.3) < 0.4 < travelled("fast", 1.5)


# -- the policy side of the loop ----------------------------------------------


class StubCamera:
  """A camera without a camera: a constant frame with a counter in it."""

  name     = "camera/front"
  produces = ("image",)

  def __init__(self, height: int = 24, width: int = 32) -> None:
    self._frame  = np.zeros((height, width, 3), dtype=np.uint8)
    self._opened = False

  def start(self) -> None:
    self._opened = True

  def stop(self) -> None:
    self._opened = False

  def latest(self):
    if not self._opened:
      return None
    self._frame = self._frame + 1
    return {"image": self._frame}


class BrightnessLocalizer:
  """Perception stand-in: derives an ``object_xy`` from the image."""

  name     = "brightness"
  consumes = ("image",)
  emits    = ("object_xy",)

  def reset(self) -> None:
    pass

  def process(self, data, *, t):
    return {"object_xy": np.array([data["image"].mean() / 100.0, 0.0], dtype=np.float32)}


class FollowObject:
  """Closed loop through perception: pan by the object's x."""

  def reset(self, start) -> None:
    self._q = np.asarray(start, dtype=np.float64)

  def act(self, obs):
    q    = self._q.copy()
    q[0] = min(float(obs.modalities["object_xy"][0]), 0.2)
    return Action(obs, q=q)


def _perceiving(tmp_path, **runtime):
  return sim_config(tmp_path, policy=f"{__name__}:FollowObject", runtime={
    "sensors": {"front": {"target": f"{__name__}:StubCamera", "params": {"height": 24, "width": 32}}},
    "perception": {"object": {"target": f"{__name__}:BrightnessLocalizer"}},
    "required_modalities": ["image", "object_xy"],
    **runtime,
  })


def test_sensor_to_perception_to_policy_to_servo(tmp_path):
  run = record(_perceiving(tmp_path, policy_rate_hz=20), 2.0)
  assert run.q_final[0] == pytest.approx(0.2, abs=ATOL)
  # What the policy saw is in the recording, frame by frame.
  frames = run.rec.cells("camera/image")
  assert len(frames) == len(run.rec.values("obs/object_xy")) > 10
  assert {(f["height"], f["width"]) for f in frames} == {(24, 32)}


def test_a_perception_module_without_its_input_refuses_to_start(tmp_path):
  with pytest.raises(ModalityError):
    Runtime(_perceiving(tmp_path, sensors={"front": None}))
  assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("group", ["sim_camera", "sim_camera_ee"])
def test_the_mujoco_only_perception_variants_are_refused(tmp_path, group):
  """The simulated SO-101 has no rendered scene: asking for one fails at compose time."""
  from chuck_dreamer.config_compose import ConfigError
  with pytest.raises(ConfigError, match="mujoco"):
    sim_config(tmp_path, groups=[f"perception={group}"])


class StallsOnce:
  """Publishes a moving target, then blocks for a while in ``act``."""

  def reset(self, start) -> None:
    self._q, self._n = np.asarray(start, dtype=np.float64), 0

  def act(self, obs):
    self._n += 1
    if self._n == 6:
      time.sleep(0.8)
    return Action(obs, q=self._q + np.array([0.05 * self._n, 0, 0, 0, 0, 0]))


def test_a_stalled_policy_does_not_stall_the_control_loop(tmp_path):
  run     = record(sim_config(tmp_path, policy=f"{__name__}:StallsOnce"), 2.0)
  t_pol   = run.rec.series("policy/seq")[0]
  t, q    = run.truth.series("sim/state/q")
  gap     = int(np.argmax(np.diff(t_pol)))
  assert np.diff(t_pol)[gap] > 0.7
  assert run.rec.events("policy_overrun")
  # Control kept ticking through the gap, and the arm came to rest in it.
  t_ctl   = run.rec.series("control/seq")[0]
  in_gap  = (t_ctl > t_pol[gap]) & (t_ctl < t_pol[gap + 1])
  assert in_gap.sum() > 0.5 * 50 * 0.8
  late    = (t > t_pol[gap + 1] - 0.15) & (t < t_pol[gap + 1] - 0.02)
  assert np.ptp(q[late, 0]) < 2 * STEP_RAD


class DiesMidMotion(StallsOnce):
  def act(self, obs):
    if self._n == 5:
      raise RuntimeError("policy crashed")
    return super().act(obs)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_the_arm_stops_and_shuts_down_cleanly_when_the_policy_dies(tmp_path):
  with running(sim_config(tmp_path, policy=f"{__name__}:DiesMidMotion")) as rt:
    wait_until(lambda: not rt.policy_loop.running, what="the policy to die")
    time.sleep(0.5)
    before = rt.backend.true_positions()
    ticks  = rt.control_loop.ticks
    time.sleep(0.2)
    np.testing.assert_allclose(rt.backend.true_positions(), before, atol=2 * STEP_RAD)
    assert rt.control_loop.ticks > ticks
  assert runtime_threads() == []
  assert rt.sink.path is not None and rt.sink.path.stat().st_size > 0


def test_a_wrongly_shaped_goal_never_moves_the_arm(tmp_path):
  cfg = sim_config(tmp_path, policy=GO_TO_POSE, policy_params={"q_goal": [0.0, 0.0]})
  rt  = Runtime(cfg)
  try:
    with pytest.raises(ValueError, match="shape"):
      rt.start()
    np.testing.assert_allclose(rt.backend.true_positions(), HOME, atol=ATOL)
  finally:
    rt.shutdown()
