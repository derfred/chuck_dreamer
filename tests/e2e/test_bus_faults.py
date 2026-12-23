"""A slow, noisy or dead servo bus degrades the run; it never ends it."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from chuck_dreamer.runtime.control_state import FaultFlags
from chuck_dreamer.runtime.harness import Runtime

from .harness import HOME, STEP_RAD, Run, pose, record, running, runtime_threads, sim_config, wait_until

GOAL  = pose(pan=0.5, elbow=-0.3)
ATOL  = 3 * STEP_RAD
MOVE  = {"q_goal": GOAL, "duration_s": 0.8}
V_MAX = 1.5                                           # base max_velocity
HOLD  = 0.1                                           # base stale_hold_s


def _backend(tmp_path, *, control_loop=None, **params):
  return sim_config(tmp_path, policy_params=MOVE, runtime={
    "backend": {"params": params}, "control_loop": control_loop or {}})


def _set_timing(rt, **timing) -> None:
  bus        = rt.backend.sim.bus
  bus.timing = replace(bus.timing, **timing)


def test_lost_packets_are_ridden_out(tmp_path):
  run = record(_backend(tmp_path, timing={"error_prob": 0.15, "timeout_s": 0.004}), 2.0)
  np.testing.assert_allclose(run.q_final, GOAL, atol=ATOL)
  degraded = run.rec.faults()
  assert degraded and all(FaultFlags.BUS_ERROR in f for f in degraded)
  assert len(run.truth.texts("sim/bus/errors")) >= len(degraded)
  assert not run.rec.events("estop")


def test_a_dead_bus_holds_the_arm_and_recovery_is_automatic(tmp_path):
  with running(_backend(tmp_path)) as rt:
    wait_until(lambda: rt.backend.true_positions()[0] > 0.1, what="motion")
    _set_timing(rt, error_prob=1.0, timeout_s=0.002)
    wait_until(lambda: FaultFlags.STALE_Q in rt.control_loop.status().faults, what="staleness")
    assert FaultFlags.BUS_ERROR in rt.control_loop.status().faults
    last_seen = rt.channel.state().q
    time.sleep(0.4)
    # Flying blind, the command may lead the last measurement only by what the
    # velocity limit allows within stale_hold_s.
    held = rt.backend.true_positions()
    assert np.abs(held - last_seen).max() <= V_MAX * HOLD + ATOL
    time.sleep(0.2)
    np.testing.assert_allclose(rt.backend.true_positions(), held, atol=2 * STEP_RAD)
    assert held[0] < 0.45

    _set_timing(rt, error_prob=0.0)
    wait_until(lambda: rt.control_loop.status().faults == FaultFlags.NONE, what="recovery")
    wait_until(lambda: np.abs(rt.backend.true_positions() - GOAL).max() < ATOL, what="the goal")
  assert Run.of(rt).rec.values("control/stale").max() == 1


def test_a_bus_that_is_dead_at_startup_fails_before_any_loop_runs(tmp_path):
  rt = Runtime(_backend(tmp_path, timing={"error_prob": 1.0, "timeout_s": 0.001}))
  with pytest.raises(ConnectionError):
    rt.run()
  assert runtime_threads() == []
  assert not list(tmp_path.iterdir())


def test_a_starved_read_budget_never_becomes_open_loop_motion(tmp_path):
  """Budget below one read: the loop never sees the arm move, so it must not let it."""
  run = record(_backend(tmp_path, control_loop={"read": {"budget_s": 0.0002}}), 1.5)
  assert run.rec.values("control/stale").min() == 1
  assert all(FaultFlags.READ_STARVED in f for f in run.rec.faults())
  assert np.abs(run.truth.values("sim/state/q") - HOME).max() <= V_MAX * HOLD + ATOL


def test_the_current_block_waits_for_budget_but_is_eventually_forced(tmp_path):
  cfg = _backend(tmp_path, control_loop={"read": {"budget_s": 0.0045}},
                 timing={"jitter_s": 0.0}, slow_decimation=2, slow_max_skips=10)
  with running(cfg) as rt:
    slow_reads = lambda: [r for r in list(rt.backend.sim.bus.read_log) if r[3] == 69]  # noqa: E731
    wait_until(slow_reads, what="a forced current read")
    wait_until(lambda: np.abs(rt.backend.true_positions() - GOAL).max() < ATOL, what="the goal")
  assert any(FaultFlags.SLOW_DEFERRED in f for f in Run.of(rt).rec.faults())


def test_a_bus_slower_than_the_control_period_overruns_but_arrives(tmp_path):
  run = record(_backend(tmp_path, timing={"usb_latency_s": 0.030}), 2.4)
  assert run.rec.events("control_overrun")
  assert run.rec.values("control/backend_s").min() >= 0.030
  np.testing.assert_allclose(run.q_final, GOAL, atol=ATOL)


def test_latency_spikes_show_up_in_the_measured_read_time(tmp_path):
  run    = record(_backend(tmp_path, timing={"spike_prob": 0.2, "spike_s": 0.008}), 1.6)
  read_s = run.truth.values("sim/bus/read_s")
  assert 0.05 < np.mean(read_s > 0.008) < 0.45
  assert run.rec.values("control/backend_s").max() > 0.008
  np.testing.assert_allclose(run.q_final, GOAL, atol=ATOL)


@pytest.mark.parametrize("dynamics,flag", [
  ({"temperature_c": 80.0}, FaultFlags.OVER_TEMP),
  ({"voltage_v": 7.0}, FaultFlags.UNDER_VOLT),
  # Accelerates so slowly that a move is acceleration at full load throughout.
  ({"acceleration": 1000.0, "load_at_max_accel": 1.0}, FaultFlags.OVER_LOAD),
])
def test_servo_health_is_flagged_and_recorded(tmp_path, dynamics, flag):
  run = record(_backend(tmp_path, dynamics=dynamics), 1.0)
  assert any(flag in f for f in run.rec.faults())
  assert run.q_final[0] > 0.3                         # advisory: the arm keeps working
  assert run.rec.values("control/volt_min")[-1] == pytest.approx(dynamics.get("voltage_v", 12.0))


def test_degraded_reads_name_their_faults(tmp_path):
  run = record(_backend(tmp_path, dynamics={"temperature_c": 80.0}), 0.3)
  assert "OVER_TEMP" in run.rec.events("read_degraded")[0]


def test_a_healthy_bus_raises_no_flag(tmp_path):
  run = record(_backend(tmp_path), 1.0)
  assert not run.rec.events("read_degraded")
  assert run.rec.values("control/stale").max() == 0
  assert np.abs(run.rec.values("control/load")).max() < 0.9


def test_max_relative_target_caps_every_command(tmp_path):
  """lerobot's own per-write cap sits below the runtime's shaping and still lets it arrive."""
  run  = record(_backend(tmp_path, max_relative_target=1.0), 2.5)
  cmd  = run.truth.values("sim/command/q")[:, 0]
  assert np.abs(np.diff(cmd)).max() <= np.radians(2.0) + ATOL
  np.testing.assert_allclose(run.q_final, GOAL, atol=ATOL)
