"""The simulated arm's ground-truth trace (``runtime/sim_trace.py``)."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.runtime.sim_so101 import SimSO101Backend
from chuck_dreamer.runtime.workspace import build_ee_tracker

_LOWER = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
_UPPER = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])
_HOME  = np.array([0.0, -1.57, 1.57, 0.0, 0.0, 0.0])
_MOVE  = _HOME + np.array([0.8, 0.0, -0.3, 0.0, 0.0, 0.5])


@pytest.fixture
def episode():
  """A short real-time episode: one move, with reads while it plays out."""
  b = SimSO101Backend(lower=_LOWER, upper=_UPPER, home_qpos=_HOME, seed=0)
  b.start()
  b.read_state()
  b.write_positions(_MOVE)
  deadline = time.monotonic() + 0.4
  while time.monotonic() < deadline:
    b.read_state()
  yield b
  b.stop()


def test_replay_reproduces_the_live_arm_exactly(episode):
  sim   = episode.sim
  t     = sim.clock.now()
  live  = sim.true_positions(t)
  again = sim.steps_to_qpos(sim.arm.replay(np.array([sim.arm.t0, t]))["pos"])
  np.testing.assert_allclose(again[0], _HOME, atol=2 * np.pi / 4096)
  np.testing.assert_allclose(again[1], live, atol=1e-9)


def test_replay_rejects_unordered_times(episode):
  with pytest.raises(ValueError, match="ascending"):
    episode.sim.arm.replay(np.array([2.0, 1.0]))


def test_the_trace_holds_state_commands_and_reads(episode):
  tr  = episode.collect_trace(rate_hz=500.0, with_fk=False)
  bus = episode.sim.bus

  assert np.all(np.diff(tr.t) == pytest.approx(1 / 500.0))
  assert tr.q.shape == tr.qd.shape == tr.qdd.shape == (len(tr.t), 6)
  # The move happened, at the servo's own speed, and settled on the command.
  np.testing.assert_allclose(tr.q[-1], tr.cmd_q[-1], atol=1e-9)
  np.testing.assert_allclose(tr.q[-1], _MOVE, atol=2 * np.pi / 4096)
  assert np.abs(tr.qd).max() > 1.0
  # Commands: every write, landing after it was made, with lerobot's truncation.
  assert len(tr.cmd_t_arrive) == len(bus.write_log) >= 1
  assert np.all(tr.cmd_t_arrive > tr.cmd_t_call)
  assert np.all(tr.cmd_q[-1] <= _MOVE + 1e-9)
  # Reads: latched mid-transaction, and quantised to whole counts.
  assert len(tr.read_t_sample) > 5
  assert np.all((tr.read_t_start < tr.read_t_sample) & (tr.read_t_sample < tr.read_t_end))
  steps = (tr.read_q - tr.read_q[0]) / episode.sim.rad_per_step()
  np.testing.assert_allclose(steps, np.round(steps), atol=1e-3)
  assert tr.ee is None


def test_forward_kinematics_of_the_trace(episode):
  tracker = build_ee_tracker(OmegaConf.create({}))
  tr      = episode.collect_trace(rate_hz=200.0)

  assert tr.ee is not None and tr.chain is not None and tr.cmd_ee is not None
  assert tr.chain.shape == (len(tr.t), 6, 3)
  for i in (0, len(tr.t) // 2, -1):
    np.testing.assert_allclose(tr.ee[i], tracker(tr.q[i]), atol=1e-12)
  np.testing.assert_allclose(tr.ee[0], tracker(_HOME), atol=1e-3)
  np.testing.assert_allclose(tr.cmd_ee[-1], tracker(tr.cmd_q[-1]), atol=1e-12)
  # The chain starts at the base and ends at the tip.
  np.testing.assert_allclose(tr.chain[:, -1], tr.ee)


def test_the_trace_is_written_as_its_own_rrd(episode, tmp_path):
  from rerun.experimental import RrdReader  # the locked rerun (0.36); later releases move it to rerun.chunk

  t0   = episode.sim.arm.t0
  path = episode.write_trace(tmp_path / "ep-sim.rrd", recording_id="ep", t0=t0)
  rrd  = RrdReader(path)

  (store,) = rrd.recordings()
  assert (store.application_id, store.recording_id) == ("chuck_dreamer", "ep")
  rows = Counter()
  q_rows = []
  for chunk in rrd.stream():
    rows[str(chunk.entity_path)] += chunk.num_rows
    if str(chunk.entity_path) == "/sim/state/q" and not chunk.is_static:
      q_rows.append(chunk.to_record_batch())
  for entity in ("/sim/state/q", "/sim/state/qd", "/sim/state/qdd", "/sim/command/q",
                 "/sim/command/latency_s", "/sim/bus/q_read", "/sim/bus/read_s",
                 "/sim/state/ee_pos", "/sim/command/ee_pos", "/world/sim/arm",
                 "/world/sim/ee_tip", "/world/sim/ee_path", "/world/sim/command_tip"):
    assert rows[entity] > 0, entity
  # One six-joint vector per sample, on the shared, t0-based "time" timeline.
  first = q_rows[0]
  assert len(first.column("Scalars:scalars")[0]) == 6
  assert first.column("time")[0].value == 0


def test_the_harness_writes_the_trace_next_to_the_episode(tmp_path):
  from rerun.experimental import RrdReader  # the locked rerun (0.36); later releases move it to rerun.chunk

  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.harness import Runtime

  cfg = load_config(overrides=[
    "runtime.backend.target=chuck_dreamer.runtime.sim_so101:SimSO101Backend",
    "runtime.backend.params={seed: 0, home_qpos: [0.0, -1.57, 1.57, 0.0, 0.0, 0.0]}",
    "runtime.duration_s=0.3",
    "runtime.sensors=[]",
    f"runtime.logging.rerun.rrd_dir={tmp_path}",
    "runtime.viewer.enabled=false",
  ])
  rt = Runtime(cfg)
  rt.run()

  episode = rt.sink.path
  assert episode is not None and episode.exists()
  sim = episode.with_name(f"{episode.stem}-sim.rrd")
  assert sim.exists()
  (store,) = RrdReader(sim).recordings()
  assert store.recording_id == episode.stem


def test_the_trace_can_be_turned_off(tmp_path):
  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.harness import Runtime

  cfg = load_config(overrides=[
    "runtime.backend.target=chuck_dreamer.runtime.sim_so101:SimSO101Backend",
    "runtime.backend.params={seed: 0, trace: false, home_qpos: [0.0, -1.57, 1.57, 0.0, 0.0, 0.0]}",
    "runtime.duration_s=0.2",
    "runtime.sensors=[]",
    f"runtime.logging.rerun.rrd_dir={tmp_path}",
    "runtime.viewer.enabled=false",
  ])
  Runtime(cfg).run()
  assert not list(tmp_path.glob("*-sim.rrd"))
  assert list(tmp_path.glob("*.rrd"))
