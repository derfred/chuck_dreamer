"""Unit tests for :class:`chuck_dreamer.runtime.rerun_sink.RerunSink`.

The sink imports ``rerun`` lazily inside its methods, so the shared
``fake_rerun`` fixture (tests/conftest.py) monkeypatches the ``rerun`` module
with a fake that captures every ``log`` call. That lets us assert exactly which
entity paths the sink emits from control telemetry and from observations —
without parsing a ``.rrd`` (the experimental reader doesn't expose entity
contents). A final test exercises the real ``rerun`` path and asserts a
non-empty ``.rrd`` is written and flushed.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from chuck_dreamer.runtime.modalities import EE, IMAGE, OBJECT_XY, RuntimeObservation
from chuck_dreamer.runtime.rerun_sink import RerunSink
from chuck_dreamer.runtime.telemetry import TelemetryQueue, TelemetryRecord


def _wait_until(pred, timeout=2.0):
  deadline = time.monotonic() + timeout
  while not pred() and time.monotonic() < deadline:
    time.sleep(0.005)
  assert pred(), "condition not met before timeout"


# -- control telemetry path ---------------------------------------------------


def test_telemetry_tick_row_logs_control_entities(fake_rerun):
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=2)
  sink.start("ep")
  q.emit(TelemetryRecord(
    t_wall=0.0, t_mono=0.1, tick=3, mode="normal", clamped=True,
    stale=False, dt=0.01,
    q_meas=np.array([0.0, 0.1]), q_cmd=np.array([0.0, 0.2]),
    target=np.array([0.0, 0.3]), seq=5,
  ))
  _wait_until(lambda: "control/q_cmd" in fake_rerun.rec.logged_paths())
  sink.stop()

  paths = fake_rerun.rec.logged_paths()
  assert "control/q_meas" in paths
  assert "control/q_cmd" in paths
  assert "control/target" in paths
  assert "control/clamped" in paths


def test_event_row_logs_textlog(fake_rerun):
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=1)
  sink.start("ep")
  q.emit_event("watchdog_trip", tick=7, detail="stalled")
  _wait_until(lambda: "events" in fake_rerun.rec.logged_paths())
  sink.stop()
  events = fake_rerun.rec.logged("events")
  assert events and "watchdog_trip" in events[0].value


# -- observation path ---------------------------------------------------------


def test_log_observation_logs_camera_and_vectors(fake_rerun):
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=6)
  sink.start("ep")
  obs = RuntimeObservation(
    t=0.2, q_meas=np.zeros(6),
    modalities={
      "t": 0.2, "q_meas": np.zeros(6),
      IMAGE: np.zeros((4, 4, 3), np.uint8),
      EE: np.arange(7, dtype=np.float32),
      OBJECT_XY: np.array([1.0, 2.0], np.float32),
    },
  )
  sink.log_observation(obs, step=2, t=0.2)
  _wait_until(lambda: "camera/image" in fake_rerun.rec.logged_paths())
  sink.stop()

  paths = fake_rerun.rec.logged_paths()
  assert "camera/image" in paths
  assert "obs/joint_qpos" in paths
  assert "obs/ee" in paths
  assert "obs/object_xy" in paths


def test_observation_without_image_skips_camera(fake_rerun):
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=6)
  sink.start("ep")
  obs = RuntimeObservation(t=0.0, q_meas=np.zeros(6),
                           modalities={"t": 0.0, "q_meas": np.zeros(6)})
  sink.log_observation(obs, step=0, t=0.0)
  _wait_until(lambda: "obs/joint_qpos" in fake_rerun.rec.logged_paths())
  sink.stop()
  assert "camera/image" not in fake_rerun.rec.logged_paths()


def test_log_observation_never_blocks_and_counts_drops(fake_rerun):
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=1, obs_queue_maxsize=1)
  # Don't start the logger thread -> the obs queue fills, exercising the
  # drop-on-full guard without a draining consumer.
  obs = RuntimeObservation(t=0.0, q_meas=np.zeros(1),
                           modalities={"t": 0.0, "q_meas": np.zeros(1)})
  for i in range(5):
    sink.log_observation(obs, step=i, t=float(i))   # must never raise
  assert sink.dropped >= 1


# -- real rerun end-to-end ----------------------------------------------------


def test_writes_nonempty_rrd_with_real_rerun(tmp_path: Path):
  q = TelemetryQueue()
  sink = RerunSink(tmp_path, q, n_joints=2)
  sink.start("episode-test")
  q.emit(TelemetryRecord(
    t_wall=0.0, t_mono=0.0, tick=0, mode="normal",
    q_meas=np.zeros(2), q_cmd=np.zeros(2), target=np.zeros(2), seq=0))
  obs = RuntimeObservation(t=0.0, q_meas=np.zeros(2),
                           modalities={"t": 0.0, "q_meas": np.zeros(2),
                                       IMAGE: np.zeros((4, 4, 3), np.uint8)})
  sink.log_observation(obs, step=0, t=0.0)
  time.sleep(0.2)
  sink.stop()

  assert sink.path is not None
  assert sink.path.exists()
  assert sink.path.stat().st_size > 0


def test_policy_row_logs_policy_entities(fake_rerun):
  """A policy row lands under ``policy/*``, not ``control/*``."""
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=2)
  sink.start("ep")
  rec = TelemetryRecord(t_wall=0.0, t_mono=0.5, tick=2)
  with rec.timed("policy_s"):
    pass
  rec.update_policy(dt=0.1)
  rec.seq = 9
  q.emit(rec)
  _wait_until(lambda: "policy/policy_s" in fake_rerun.rec.logged_paths())
  sink.stop()

  paths = fake_rerun.rec.logged_paths()
  for name in ("policy/sensor_s", "policy/perception_s", "policy/act_s",
               "policy/policy_s", "policy/dt", "policy/seq"):
    assert name in paths
  # A policy row must not masquerade as control telemetry.
  assert not any(p.startswith("control/") for p in paths)


def test_policy_rows_do_not_stamp_the_control_step_timeline(fake_rerun):
  """``step`` is the control tick; a policy step is a different sequence."""
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=2)
  sink.start("ep")
  rec = TelemetryRecord(t_wall=0.0, t_mono=0.5, tick=42)
  rec.update_policy(dt=0.1)
  q.emit(rec)
  _wait_until(lambda: "policy/policy_s" in fake_rerun.rec.logged_paths())
  sink.stop()

  steps = [b.get("sequence") for kind, a, b in fake_rerun.rec.events
           if kind == "time" and a == "step"]
  assert 42 not in steps          # the policy step never claimed a control tick


def test_both_producers_share_one_time_epoch(fake_rerun):
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=2)
  sink.start("ep")
  now = time.monotonic()
  q.emit(TelemetryRecord(
    t_wall=0.0, t_mono=now, tick=0, mode="normal",
    q_meas=np.zeros(2), q_cmd=np.zeros(2), target=np.zeros(2), seq=0))
  obs = RuntimeObservation(t=0.0, q_meas=np.zeros(2),
                           modalities={"t": 0.0, "q_meas": np.zeros(2)})
  sink.log_observation(obs, step=0, t=now)
  _wait_until(lambda: "obs/joint_qpos" in fake_rerun.rec.logged_paths()
              and "control/q_meas" in fake_rerun.rec.logged_paths())
  sink.stop()

  times = [b.get("duration") for kind, a, b in fake_rerun.rec.events
           if kind == "time" and a == "time"]
  assert times, "no time-timeline stamps captured"
  # The same raw stamp from either producer maps to the same, near-zero offset.
  assert all(0.0 <= t < 1.0 for t in times), times
  assert max(times) - min(times) < 0.1


def test_tip_rides_as_scalars_and_a_3d_point(fake_rerun):
  """``ee_pos`` is both a scalar trace and a point in the 3-D view."""
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=2)
  sink.start("ep")
  q.emit(TelemetryRecord(
    t_wall=0.0, t_mono=0.0, tick=0, mode="normal",
    q_meas=np.zeros(2), q_cmd=np.zeros(2), target=np.zeros(2), seq=0,
    ee_pos=np.array([0.3, -0.1, 0.2])))
  _wait_until(lambda: "world/ee_tip" in fake_rerun.rec.logged_paths())
  sink.stop()

  assert "control/ee_pos" in fake_rerun.rec.logged_paths()
  np.testing.assert_allclose(
    fake_rerun.rec.logged("control/ee_pos")[0].value, [0.3, -0.1, 0.2])
  # Points3D wants (N, 3), not a bare (3,).
  assert fake_rerun.rec.logged("world/ee_tip")[0].value.shape == (1, 3)


def test_a_record_without_a_tip_logs_no_tip_entities(fake_rerun):
  """No FK model means no tip -- not a zero, which would read as the origin."""
  q = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=2)
  sink.start("ep")
  q.emit(TelemetryRecord(
    t_wall=0.0, t_mono=0.0, tick=0, mode="normal",
    q_meas=np.zeros(2), q_cmd=np.zeros(2), target=np.zeros(2), seq=0))
  _wait_until(lambda: "control/q_meas" in fake_rerun.rec.logged_paths())
  sink.stop()

  paths = fake_rerun.rec.logged_paths()
  assert "control/ee_pos" not in paths
  assert "world/ee_tip" not in paths


# -- run metadata -------------------------------------------------------------


def test_metadata_is_logged_once_as_static_text_documents(fake_rerun):
  sink = RerunSink("unused", TelemetryQueue(), n_joints=1,
                   metadata={"runtime_config": "a: 1\n", "command": "main.py run"})
  sink.start("ep")
  sink.stop()

  rec = fake_rerun.rec
  assert [a.value for a in rec.logged("metadata/runtime_config")] == ["a: 1\n"]
  assert [a.value for a in rec.logged("metadata/command")] == ["main.py run"]
  assert {"metadata/runtime_config", "metadata/command"} <= rec.static_paths


def test_no_metadata_logs_nothing_under_metadata(fake_rerun):
  sink = RerunSink("unused", TelemetryQueue(), n_joints=1)
  sink.start("ep")
  sink.stop()
  assert not [p for p in fake_rerun.rec.logged_paths() if p.startswith("metadata/")]


def test_stop_events_are_logged_as_errors(fake_rerun):
  q    = TelemetryQueue()
  sink = RerunSink("unused", q, n_joints=1)
  sink.start("ep")
  q.emit_event("estop", tick=3, detail="workspace breach")
  q.emit_event("read_degraded", tick=4, detail="STALE_Q")
  q.emit_event("mode_change", tick=5, detail="BRAKING")
  _wait_until(lambda: len(fake_rerun.rec.logged("events")) == 3)
  sink.stop()

  levels = {a.value.split(":")[0]: a.level for a in fake_rerun.rec.logged("events")}
  assert levels == {"estop": "ERROR", "read_degraded": "WARN", "mode_change": "INFO"}
