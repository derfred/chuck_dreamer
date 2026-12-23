"""What a run leaves on disk agrees with itself, with the config, and with the arm."""

from __future__ import annotations

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.harness import Runtime

from .harness import STEP_RAD, STOPPED, Recording, pose, record, sim_config, tracker

GOAL = pose(pan=0.5, lift=0.2, elbow=-0.3, jaw=0.5)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
  """One boxed move, shared by the read-only checks below."""
  cfg = sim_config(tmp_path_factory.mktemp("rrd"), groups=["safety=example_box"],
                   policy_params={"q_goal": GOAL, "duration_s": 1.0})
  return record(cfg, 1.8)


def _at(run, entity: str, times: np.ndarray) -> np.ndarray:
  """Ground truth ``entity`` interpolated at ``times``."""
  t, v = run.truth.series(entity)
  return np.stack([np.interp(times, t, col) for col in v.T], axis=1)


def test_the_two_files_open_as_one_recording(run):
  assert run.rec.id == run.truth.id == run.rec.path.stem
  assert run.rec.app_id == run.truth.app_id == "chuck_dreamer"


def test_both_files_carry_the_full_run_setup(run):
  for rec in (run.rec, run.truth):
    assert OmegaConf.to_container(rec.config.runtime.policy.params) == {"q_goal": GOAL, "duration_s": 1.0}
    assert rec.metadata["seed"] == str(run.rt.cfg.seed)
    groups = OmegaConf.create(rec.metadata["composition"]).groups
    assert (groups.rig, groups.backend, groups.safety) == ("example", "sim", "example_box")


def test_every_loop_signal_is_recorded_on_every_tick(run):
  ticks = run.rt.control_loop.ticks
  for name in ("q_meas", "q_cmd", "target", "mode", "clamped", "stale", "dt", "backend_s", "ee_pos",
               "ws_scale", "ws_breach_m", "load", "volt_min"):
    assert len(run.rec._rows[f"control/{name}"]) == ticks, name
  steps = len(run.rec.values("policy/seq"))
  assert steps == len(run.rec.values("obs/joint_qpos")) == len(run.rec.values("policy/action_q"))
  assert run.rt.telemetry.dropped == run.rt.sink.dropped == 0


def test_both_loops_hold_their_rate(run):
  dt = run.rec.values("control/dt")[1:]
  assert np.median(dt) == pytest.approx(1 / 50, rel=0.1)
  assert np.median(run.rec.values("policy/dt")[1:]) == pytest.approx(1 / 10, rel=0.1)


def test_measured_positions_are_the_true_ones_at_the_time_of_the_read(run):
  t, q_read = run.truth.series("sim/bus/q_read")
  # Half a count of rounding, and what float32-free interpolation at 1 kHz leaves.
  np.testing.assert_allclose(q_read, _at(run, "sim/state/q", t), atol=STEP_RAD)
  # The loop saw exactly these readings (the first two prime the backend).
  q_meas = run.rec.values("control/q_meas")
  np.testing.assert_allclose(q_meas, q_read[-len(q_meas):], atol=1e-9)


def test_every_command_reached_the_servos_within_one_count(run):
  sent, received = run.rec.values("control/q_cmd"), run.truth.values("sim/command/q")
  assert len(sent) == len(received)
  # lerobot's int() only ever rounds down, so the error has a sign.
  error = sent - received
  assert error.min() > -1e-9 and error.max() < STEP_RAD + 1e-9
  latency = run.truth.values("sim/command/latency_s")
  assert 0 < latency.min() and np.median(latency) < 0.005


def test_the_logged_tip_is_the_forward_kinematics_of_the_measurement(run):
  fk = tracker()
  q, tip = run.rec.values("control/q_meas"), run.rec.values("control/ee_pos")
  np.testing.assert_allclose(tip, [fk(v) for v in q], atol=1e-9)
  t = run.rec.series("control/ee_pos")[0]
  np.testing.assert_allclose(tip, _at(run, "sim/state/ee_pos", t), atol=0.015)    # and near the true tip


def test_the_policy_observed_what_the_control_loop_measured(run):
  q_meas = run.rec.values("control/q_meas")
  for q in run.rec.values("obs/joint_qpos"):
    assert np.abs(q_meas - q).max(axis=1).min() < 1e-6


def test_the_run_ends_braked_on_the_goal(run):
  modes = run.rec.texts("control/mode")
  # The loop is stopped as soon as it reports BRAKED, usually before a tick logs it.
  assert modes[0] == "normal" and modes[-1] in STOPPED
  assert run.rec.events("mode_change")[0].startswith("mode_change: BRAKING")
  assert run.rt.control_loop.mode is ControlMode.BRAKED
  run.assert_ended_at_rest()
  # A move that starts at rest and is given time ends on the goal.
  np.testing.assert_allclose(run.q_final, GOAL, atol=3 * STEP_RAD)


def test_time_is_monotonic_and_shared(run):
  for rec in (run.rec, run.truth):
    for entity in rec.entities:
      assert np.all(np.diff([t for t, _ in rec._rows[entity]]) >= 0), entity
  t_loop, t_sim = run.rec.series("control/q_meas")[0], run.truth.series("sim/state/q")[0]
  assert 0 <= t_loop[0] < 1.0
  assert t_sim[0] <= t_loop[0] and t_loop[-1] <= t_sim[-1]


# -- naming and switches ------------------------------------------------------


def test_file_names_follow_the_templates(tmp_path):
  cfg = sim_config(tmp_path, runtime={
    "logging": {"name": "{backend}_{policy}_{seed}"}, "backend": {"params": {"trace_name": "truth_{episode}"}}})
  cfg.runtime.duration_s = 0.1
  stem = f"sim_go_to_pose_{cfg.seed}"
  for _ in range(2):                                  # the second run must not overwrite the first
    Runtime(cfg).run()
  assert {p.stem for p in tmp_path.iterdir()} == {stem, f"{stem}-1", f"truth_{stem}", f"truth_{stem}-1"}
  assert Recording(tmp_path / f"truth_{stem}-1.rrd").id == f"{stem}-1"


def test_a_disabled_recording_still_moves_the_arm(tmp_path):
  cfg = sim_config(tmp_path, policy_params={"q_goal": GOAL, "duration_s": 0.3},
                   runtime={"logging": {"enabled": False}, "duration_s": 1.5})
  rt  = Runtime(cfg)
  rt.run()
  np.testing.assert_allclose(rt.backend.sim.true_positions(), GOAL, atol=3 * STEP_RAD)
  assert rt.telemetry.dropped == 0
  assert not list(tmp_path.iterdir())


def test_a_short_trace_window_keeps_only_the_end(tmp_path):
  cfg = sim_config(tmp_path, policy_params={"q_goal": GOAL, "duration_s": 0.8},
                   runtime={"backend": {"params": {"trace_window_s": 0.5}}})
  run = record(cfg, 1.6)
  t   = run.truth.series("sim/state/q")[0]
  assert t[-1] - t[0] < 0.8
  assert t[-1] >= run.rec.series("control/q_meas")[0][-1]
  np.testing.assert_allclose(run.q_final, GOAL, atol=3 * STEP_RAD)
