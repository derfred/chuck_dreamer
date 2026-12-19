"""Tests for :mod:`chuck_dreamer.runtime.telemetry`."""

from __future__ import annotations

import csv
import logging
import time

import pytest

import numpy as np

from chuck_dreamer.runtime.telemetry import (
  CsvSink,
  TelemetryQueue,
  TelemetryRecord,
  record_fieldnames,
)


def _tick_record(tick: int, n: int = 3) -> TelemetryRecord:
  return TelemetryRecord(
    t_wall=time.time(), t_mono=time.monotonic(), tick=tick, mode="normal",
    clamped=False, stale=False, dt=0.02,
    q_meas=np.full(n, 0.1 * tick), q_cmd=np.full(n, 0.1 * tick),
    target=np.full(n, 0.5), seq=tick,
  )


def test_csv_written_with_header_and_rows(tmp_path):
  n = 3
  q = TelemetryQueue(maxsize=100)
  sink = CsvSink(tmp_path / "telemetry.csv", q, n_joints=n, flush_every_n=2)
  sink.start()
  for i in range(5):
    q.emit(_tick_record(i, n))
  sink.stop()

  path = tmp_path / "telemetry.csv"
  assert path.exists()
  with path.open() as f:
    rows = list(csv.DictReader(f))
  assert len(rows) == 5
  assert set(record_fieldnames(n)).issubset(rows[0].keys())
  # Spot-check a per-joint column and the tick index parse cleanly.
  assert int(rows[4]["tick"]) == 4
  assert float(rows[2]["q_cmd_0"]) == 0.2


def test_event_rows_recorded(tmp_path):
  q = TelemetryQueue(maxsize=100)
  sink = CsvSink(tmp_path / "t.csv", q, n_joints=2)
  sink.start()
  q.emit_event("watchdog_trip", tick=7, detail="stall")
  sink.stop()
  with (tmp_path / "t.csv").open() as f:
    rows = list(csv.DictReader(f))
  assert rows[0]["event"] == "watchdog_trip"
  assert rows[0]["detail"] == "stall"
  # Per-joint columns are blank for event rows.
  assert rows[0]["q_cmd_0"] == ""


def test_only_error_level_events_are_logged_when_emitted(caplog):
  q = TelemetryQueue()
  with caplog.at_level(logging.DEBUG, logger="chuck_dreamer.runtime.telemetry"):
    q.emit_event("estop", tick=7, detail="operator")
    q.emit_event("control_overrun", tick=8, detail="late")
    q.emit_event("mode_change", tick=9, detail="BRAKED")
  assert [(r.levelno, r.message) for r in caplog.records] == [(logging.ERROR, "estop at tick 7: operator")]
  assert len(q.drain()) == 3


def test_emit_never_blocks_and_counts_drops():
  q = TelemetryQueue(maxsize=2)
  for i in range(10):
    q.emit(_tick_record(i))  # would block on a plain Queue once full
  assert q.dropped == 8


def test_stop_drains_remaining_records(tmp_path):
  # Many records, slow-ish flush: stop() must drain the tail, not truncate.
  q = TelemetryQueue(maxsize=10000)
  sink = CsvSink(tmp_path / "t.csv", q, n_joints=1, flush_every_n=1000)
  sink.start()
  for i in range(500):
    q.emit(_tick_record(i, n=1))
  sink.stop()
  with (tmp_path / "t.csv").open() as f:
    rows = list(csv.DictReader(f))
  assert len(rows) == 500


# -- policy-thread rows -------------------------------------------------------


def test_policy_row_totals_its_stage_timings():
  """``update_policy`` folds the timed blocks into the flat policy fields."""
  rec = TelemetryRecord(t_wall=time.time(), t_mono=time.monotonic(), tick=7)
  with rec.timed("policy_s"):
    with rec.timed("sensor_s"):
      time.sleep(0.002)
    with rec.timed("perception_s"):
      time.sleep(0.002)
    with rec.timed("act_s"):
      time.sleep(0.002)
  rec.update_policy(dt=0.1)

  assert rec.kind == "policy"
  assert rec.sensor_s > 0 and rec.perception_s > 0 and rec.act_s > 0
  # The stages happened inside the step, so the step bounds their sum.
  assert rec.policy_s >= rec.sensor_s + rec.perception_s + rec.act_s
  assert rec.dt == 0.1


def test_control_rows_default_to_control_kind():
  """Existing control rows keep their shape; ``kind`` discriminates them."""
  assert _tick_record(0).kind == "control"


def test_policy_and_control_rows_share_one_queue(tmp_path):
  """Both loops' rows survive the same queue and sink, tagged by ``kind``."""
  n = 3
  q = TelemetryQueue(maxsize=100)
  sink = CsvSink(tmp_path / "t.csv", q, n_joints=n, flush_every_n=1)
  sink.start()
  q.emit(_tick_record(0, n))
  policy = TelemetryRecord(t_wall=time.time(), t_mono=time.monotonic(), tick=0)
  policy.update_policy(dt=0.1)
  q.emit(policy)
  sink.stop()

  with (tmp_path / "t.csv").open() as f:
    rows = list(csv.DictReader(f))
  kinds = [r["kind"] for r in rows]
  assert kinds == ["control", "policy"]


def test_policy_fields_are_in_the_csv_header():
  cols = record_fieldnames(3)
  for name in ("kind", "sensor_s", "perception_s", "act_s", "policy_s", "action_age_s"):
    assert name in cols


def test_action_age_defaults_to_absent_on_a_control_row():
  """Ticks that consumed no new setpoint report -1, not a stale age."""
  assert _tick_record(0).action_age_s == -1.0


def test_timed_refuses_a_field_the_record_does_not_have():
  """A typo'd block name is an error, not a silently invented attribute."""
  import pytest

  rec = TelemetryRecord(t_wall=0.0, t_mono=0.0, tick=0)
  with pytest.raises(AttributeError, match="no duration field"):
    with rec.timed("sensors"):        # the old label; the field is `sensor_s`
      pass


def test_csv_columns_track_the_dataclass_automatically():
  """The header is derived, so a new field needs no second edit to appear."""
  from dataclasses import fields as dc_fields

  from chuck_dreamer.runtime.telemetry import _ARRAY_FIELDS, _XYZ_FIELDS

  cols = set(record_fieldnames(2))
  xyz  = dict(_XYZ_FIELDS)
  for f in dc_fields(TelemetryRecord):
    if f.name in _ARRAY_FIELDS:
      assert f"{f.name}_0" in cols and f"{f.name}_1" in cols
    elif f.name in xyz:
      # Fixed-width, not joint-width: one column per component.
      for suffix in xyz[f.name]:
        assert f"{f.name}_{suffix}" in cols, f"{f.name}_{suffix} missing"
    else:
      assert f.name in cols, f"{f.name} declared but not a CSV column"


def test_backend_s_includes_the_write_not_just_the_read():
  """Regression: ``backend_s`` used to be summed inside ``update()``, which the
  control loop calls *before* it writes to the backend — so the write half was
  always zero and the metric silently reported read cost only."""
  rec = TelemetryRecord(t_wall=0.0, t_mono=0.0, tick=0)
  with rec.timed("read_state_s"):
    time.sleep(0.002)
  rec.update(dt=0.01)                       # the loop's mid-tick update
  with rec.timed("write_positions_s"):      # the write happens after it
    time.sleep(0.002)

  assert rec.read_state_s > 0 and rec.write_positions_s > 0
  assert rec.backend_s == pytest.approx(rec.read_state_s + rec.write_positions_s)


def test_update_keeps_dt_when_a_later_call_omits_it():
  # The control loop folds a tick in over several update() calls; only the
  # first one carries dt, and the later ones must not reset it to zero.
  rec = TelemetryRecord(t_wall=0.0, t_mono=0.0, tick=0)
  rec.update(dt=0.02)
  rec.update(q_cmd=np.zeros(2), limits={"clamped": True})
  assert rec.dt == pytest.approx(0.02)
  assert rec.clamped


def test_policy_row_records_joint_space_goal_only():
  from chuck_dreamer.policy import Action

  rec = TelemetryRecord(t_wall=0.0, t_mono=0.0, tick=0)
  rec.update_policy(action=Action(None, q=[0.1, 0.2]), dt=0.1)
  np.testing.assert_allclose(rec.action_q, [0.1, 0.2])

  cart = TelemetryRecord(t_wall=0.0, t_mono=0.0, tick=0)
  cart.update_policy(action=Action(None, arm_pos=[0.2, 0.0, 0.1]), dt=0.1)
  assert cart.action_q is None


def test_csv_sink_writes_the_run_metadata_next_to_the_csv(tmp_path):
  import yaml

  q    = TelemetryQueue()
  sink = CsvSink(tmp_path / "telemetry.csv", q, n_joints=1,
                 metadata={"config": "runtime:\n  a: 1\n", "command": "main.py run"})
  sink.start()
  sink.stop()

  assert sink.metadata_path == tmp_path / "telemetry.metadata.yaml"
  assert yaml.safe_load(sink.metadata_path.read_text()) == {
    "config": "runtime:\n  a: 1\n", "command": "main.py run"}


def test_csv_sink_without_metadata_writes_no_sidecar(tmp_path):
  sink = CsvSink(tmp_path / "telemetry.csv", TelemetryQueue(), n_joints=1)
  sink.start()
  sink.stop()
  assert not sink.metadata_path.exists()
