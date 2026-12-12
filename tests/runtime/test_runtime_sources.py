"""Tests for :mod:`chuck_dreamer.runtime.sources` (scripted policies).

The scripted producers are :class:`~chuck_dreamer.policy.Policy`
implementations. Their time -> target math (``target_at``) is pure and
asserted directly; ``act(obs)`` is checked to read ``obs.t``; and ``reset``
is checked to accept both a joint vector and a SceneConfig.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.runtime.modalities import RuntimeObservation
from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.sources import GoToPose, ManualPolicy, PoseSequence, SineSweep


def _obs(t: float, n: int = 1) -> RuntimeObservation:
  return RuntimeObservation(t=t, q_meas=np.zeros(n))


# -- GoToPose ----------------------------------------------------------------


def test_go_to_pose_endpoints_and_midpoint():
  p = GoToPose(q_goal=np.array([2.0, -4.0]), duration_s=2.0)
  p.reset(np.array([0.0, 0.0]))
  np.testing.assert_allclose(p.target_at(0.0), [0.0, 0.0])
  np.testing.assert_allclose(p.target_at(1.0), [1.0, -2.0])
  np.testing.assert_allclose(p.target_at(2.0), [2.0, -4.0])


def test_go_to_pose_holds_after_duration():
  p = GoToPose(q_goal=np.array([1.0]), duration_s=1.0)
  p.reset(np.array([0.0]))
  np.testing.assert_allclose(p.target_at(5.0), [1.0])


def test_go_to_pose_respects_nonzero_start():
  p = GoToPose(q_goal=np.array([4.0]), duration_s=4.0)
  p.reset(np.array([2.0]))
  np.testing.assert_allclose(p.target_at(2.0), [3.0])  # halfway 2 -> 4


def test_go_to_pose_act_reads_obs_time():
  p = GoToPose(q_goal=np.array([2.0]), duration_s=2.0)
  p.reset(np.array([0.0]))
  np.testing.assert_allclose(p.act(_obs(1.0)).q, [1.0])


def test_go_to_pose_none_goal_holds_the_reset_pose():
  # `q_goal: null` in config means "go to wherever reset anchors us" -- the
  # runtime resets against the backend's home pose, so this replaces the old
  # "home" sentinel without the harness resolving anything.
  p = GoToPose(q_goal=None, duration_s=2.0)
  p.reset(np.array([0.7, -0.2]))
  np.testing.assert_allclose(p.target_at(0.0), [0.7, -0.2])
  np.testing.assert_allclose(p.target_at(5.0), [0.7, -0.2])


def test_go_to_pose_none_goal_before_reset_raises():
  with pytest.raises(RuntimeError, match="reset"):
    GoToPose(q_goal=None, duration_s=1.0).target_at(0.0)


def test_go_to_pose_rejects_bad_duration():
  with pytest.raises(ValueError, match="duration_s"):
    GoToPose(q_goal=np.array([1.0]), duration_s=0.0)


# -- SineSweep ---------------------------------------------------------------


def test_sine_sweep_at_t0_is_center():
  p = SineSweep(amplitude=1.0, freq_hz=0.5, phase=0.0)
  p.reset(np.array([0.3, -0.2]))
  np.testing.assert_allclose(p.target_at(0.0), [0.3, -0.2], atol=1e-12)


def test_sine_sweep_quarter_period_peak():
  p = SineSweep(amplitude=2.0, freq_hz=0.5, phase=0.0)  # period 2s
  p.reset(np.array([0.0]))
  np.testing.assert_allclose(p.target_at(0.5), [2.0], atol=1e-12)


def test_sine_sweep_per_joint_broadcast():
  p = SineSweep(
    amplitude=np.array([1.0, 2.0]), freq_hz=0.5,
    phase=np.array([0.0, np.pi / 2]),
  )
  p.reset(np.array([0.0, 0.0]))
  np.testing.assert_allclose(p.target_at(0.0), [0.0, 2.0], atol=1e-12)


def test_sine_sweep_explicit_center_overrides_reset():
  p = SineSweep(amplitude=1.0, freq_hz=0.5, center=np.array([5.0]))
  p.reset(np.array([0.0]))
  np.testing.assert_allclose(p.target_at(0.0), [5.0], atol=1e-12)


def test_sine_sweep_act_reads_obs_time():
  p = SineSweep(amplitude=2.0, freq_hz=0.5, phase=0.0)
  p.reset(np.array([0.0]))
  np.testing.assert_allclose(p.act(_obs(0.5)).q, [2.0], atol=1e-12)


def test_sine_sweep_target_before_reset_raises():
  with pytest.raises(RuntimeError, match="reset"):
    SineSweep(amplitude=1.0, freq_hz=0.5).target_at(0.0)


# -- reset accepts a SceneConfig-like object ---------------------------------


def test_reset_accepts_scene_with_joint_initial_qpos():
  scene = SimpleNamespace(joint_initial_qpos=[1.0, 2.0])
  p = GoToPose(q_goal=np.array([3.0, 4.0]), duration_s=2.0)
  p.reset(scene)
  np.testing.assert_allclose(p.target_at(0.0), [1.0, 2.0])


def test_reset_rejects_scene_without_qpos():
  scene = SimpleNamespace(joint_initial_qpos=None)
  p = SineSweep(amplitude=1.0, freq_hz=0.5)
  with pytest.raises(ValueError, match="joint_initial_qpos"):
    p.reset(scene)

# -- constructed straight from config ----------------------------------------


def test_params_accept_omegaconf_lists():
  """Constructors are fed ``runtime.policy.params`` verbatim, so a per-joint
  YAML list arrives as a ListConfig, not a sequence numpy understands."""
  params = OmegaConf.create({"amplitude": [1.0, 2.0], "freq_hz": 0.5,
                             "phase": [0.0, np.pi / 2]})
  p = SineSweep(amplitude=params.amplitude, freq_hz=params.freq_hz,
                phase=params.phase)
  p.reset(np.zeros(2))
  # joint 0 at t=0 sits at center; joint 1 is a quarter period ahead -> at peak.
  np.testing.assert_allclose(p.target_at(0.0), [0.0, 2.0], atol=1e-12)


def test_go_to_pose_accepts_omegaconf_goal():
  cfg = OmegaConf.create({"q_goal": [1.0, 2.0]})
  p = GoToPose(q_goal=cfg.q_goal, duration_s=1.0)
  p.reset(np.zeros(2))
  np.testing.assert_allclose(p.target_at(1.0), [1.0, 2.0])


@pytest.mark.parametrize("factory", [GoToPose, SineSweep, ManualPolicy])
def test_constructs_with_no_params(factory):
  """`target:` with no `params:` must construct -- every parameter has a default."""
  policy = factory()
  policy.reset(np.zeros(3))
  assert policy.act(_obs(0.1, n=3)).q.shape == (3,)


# -- the Action contract -----------------------------------------------------


@pytest.mark.parametrize("make", [
  lambda: GoToPose(q_goal=np.zeros(6), duration_s=1.0),
  lambda: SineSweep(amplitude=0.1, freq_hz=1.0),
  lambda: ManualPolicy(),
])
def test_scripted_policies_return_an_action(make):
  """The runtime channel takes Actions only -- there is no array fallback."""
  policy = make()
  policy.reset(np.zeros(6))
  obs = _obs(0.5, n=6)

  action = policy.act(obs)
  assert isinstance(action, Action)
  assert action.obs is obs          # tied to the observation it answers
  assert action.is_joint_space


# -- PoseSequence ------------------------------------------------------------


def test_pose_sequence_relative_out_hold_and_back():
  p = PoseSequence(poses=[[0.0, 0.4]], move_s=2.0, hold_s=1.0)
  p.reset(np.array([1.0, -1.0]))
  np.testing.assert_allclose(p.target_at(0.0), [1.0, -1.0])
  np.testing.assert_allclose(p.target_at(1.0), [1.0, -0.8])     # min-jerk midpoint
  np.testing.assert_allclose(p.target_at(2.5), [1.0, -0.6])     # holding the pose
  np.testing.assert_allclose(p.target_at(4.0), [1.0, -0.8])     # halfway home
  np.testing.assert_allclose(p.target_at(5.5), [1.0, -1.0])     # back at start
  np.testing.assert_allclose(p.target_at(99.0), [1.0, -1.0])
  assert p.duration_s == pytest.approx(6.0)


def test_pose_sequence_minjerk_starts_and_ends_at_rest():
  p = PoseSequence(poses=[[1.0]], move_s=1.0, hold_s=0.0)
  p.reset(np.zeros(1))
  eps = 1e-3
  assert p.target_at(eps)[0] < 1e-6                      # zero slope at start
  assert 1.0 - p.target_at(1.0 - eps)[0] < 1e-6          # and at the end


def test_pose_sequence_absolute_without_return_and_linear():
  p = PoseSequence(poses=[[1.0], [2.0]], move_s=1.0, hold_s=0.0,
                   relative=False, return_home=False, profile="linear")
  p.reset(np.zeros(1))
  np.testing.assert_allclose(p.target_at(0.5), [0.5])
  np.testing.assert_allclose(p.target_at(1.5), [1.5])
  np.testing.assert_allclose(p.target_at(2.5), [1.0])    # final leg back to start
  np.testing.assert_allclose(p.target_at(3.5), [0.0])


def test_pose_sequence_accepts_omegaconf_and_rejects_bad_input():
  p = PoseSequence(poses=OmegaConf.create([[0.1, 0.2]]))
  p.reset(np.zeros(2))
  assert isinstance(p.act(_obs(0.0, n=2)), Action)
  with pytest.raises(ValueError):
    PoseSequence(poses=[[0.1]], profile="cubic")
  with pytest.raises(ValueError):
    PoseSequence(poses=[[0.1, 0.2]]).reset(np.zeros(3))


# -- FigureEight ---------------------------------------------------------------


def test_figure_eight_starts_at_the_tip_and_traces_two_lobes():
  from chuck_dreamer.runtime.sources import FigureEight

  q0 = np.array([0.0, -1.57, 1.57, 0.0, 0.0, 0.3])
  f  = FigureEight(width_m=0.12, height_m=0.06, period_s=4.0, plane="yz", ramp_s=0.0)
  f.reset(q0)
  start = f.tip_at(0.0)
  np.testing.assert_allclose(f.target_at(0.0), q0, atol=1e-6)

  ts   = np.arange(0.0, 4.0, 0.05)
  tips = np.array([f.tip_at(t) for t in ts])
  assert np.ptp(tips[:, 0]) == pytest.approx(0.0)          # stays in the y-z plane
  assert np.ptp(tips[:, 1]) == pytest.approx(0.12, abs=1e-3)
  assert np.ptp(tips[:, 2]) == pytest.approx(0.06, abs=1e-3)
  for t, p in zip(ts, tips):                                # IK hits every point
    q = f.target_at(t)
    np.testing.assert_allclose(f._tracker(q), p, atol=1e-5)
    assert q[5] == q0[5]                                    # the jaw holds
  np.testing.assert_allclose(f.tip_at(4.0), start, atol=1e-12)


def test_figure_eight_ramps_in_from_rest():
  from chuck_dreamer.runtime.sources import FigureEight

  f = FigureEight(ramp_s=1.0)
  f.reset(np.array([0.0, -1.57, 1.57, 0.0, 0.0, 0.0]))
  step = np.linalg.norm(f.tip_at(0.02) - f.tip_at(0.0))
  assert step < 1e-4                                        # no velocity step at t = 0


RABBIT = np.array([0.0, -1.75, 1.6, 1.2, 0.0, 0.25])


def _trace(f, q_start, period_s=4.0):
  f.reset(q_start)
  qs = np.array([f.target_at(t) for t in np.arange(0.0, 2 * period_s, 0.02)])
  return qs, np.array([f._tracker(q) for q in qs])


def test_figure_eight_from_rabbit_without_a_seed_takes_the_elbow_down_branch():
  # Documents why ik_seed_qpos exists: seeded from the folded pose, the IK
  # swings shoulder_lift past -pi -- beyond the joint limit, so a real arm (or
  # the clipping control loop) cuts the upper lobe off.
  from chuck_dreamer.runtime.sources import FigureEight

  f = FigureEight(center=[0.30, 0.0, 0.10], ramp_s=1.0)
  qs, _ = _trace(f, RABBIT)
  assert qs[:, 1].min() < -np.pi


def test_figure_eight_ik_seed_keeps_the_arm_elbow_up_from_rabbit():
  from chuck_dreamer.runtime.sources import FigureEight

  center = np.array([0.30, 0.0, 0.10])
  f      = FigureEight(center=center, ramp_s=1.0, ik_seed_qpos=[0.0, -0.6, 0.9, 0.6, 0.0])
  qs, tips = _trace(f, RABBIT)
  assert -1.5 < qs[:, 1].min() and qs[:, 1].max() < 0.0      # shoulder_lift stays elbow-up
  np.testing.assert_allclose(qs[:, 5], RABBIT[5])            # the jaw holds its start value
  for t, tip in zip(np.arange(0.0, 8.0, 0.02), tips):
    np.testing.assert_allclose(tip, f.tip_at(t), atol=1e-4)  # IK hits every point
  assert tips[:, 2].max() == pytest.approx(0.13, abs=1e-3)   # full upper lobe
  assert tips[:, 2].min() == pytest.approx(0.07, abs=1e-3)


def test_figure_eight_seed_does_not_move_the_default_center():
  from chuck_dreamer.runtime.sources import FigureEight

  plain  = FigureEight(ramp_s=0.0)
  seeded = FigureEight(ramp_s=0.0, ik_seed_qpos=[0.0, -0.6, 0.9, 0.6, 0.0, 9.9])
  plain.reset(RABBIT)
  seeded.reset(RABBIT)
  np.testing.assert_allclose(seeded.tip_at(0.0), plain.tip_at(0.0))
  assert seeded.target_at(0.0)[5] == RABBIT[5]               # a 6th seed value is ignored


def test_figure_eight_rejects_a_bad_seed_length():
  from chuck_dreamer.runtime.sources import FigureEight

  with pytest.raises(ValueError, match="ik_seed_qpos"):
    FigureEight(ik_seed_qpos=[0.0, 0.1, 0.2])


def test_figure_eight_rejects_an_unknown_plane():
  from chuck_dreamer.runtime.sources import FigureEight

  with pytest.raises(ValueError, match="plane"):
    FigureEight(plane="zz")
