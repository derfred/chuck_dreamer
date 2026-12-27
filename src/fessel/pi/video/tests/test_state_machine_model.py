"""Holds both state machines to their Lean models, plus the regressions the
proofs turned up.

The tables are written by formal/Table.lean from the models formal/LiveStream.lean
and formal/Recording.lean prove things about: every event, from every reachable
state. If a deliberate change fails here, change the model, re-check the proofs
and regenerate the tables (commands in formal/ControlMode.lean).
"""

import json
import time
from pathlib import Path

import pytest
from fessel_schemas import LiveStateValue, ModeTriplet, RecordingStateValue

from video.recording_state_machine import RecordingPipelineHandle, RecordingStateMachine
from video.state_machine import LiveStateMachine, PipelineHandle


def rows(name):
  return json.loads((Path(__file__).parent / name).read_text())


class SilentLive(PipelineHandle):
  """Reports nothing back: the table supplies every event."""

  def start(self):
    pass

  def stop(self):
    pass

  def force_idr(self):
    pass


class SilentRec(RecordingPipelineHandle):
  def start(self):
    pass

  def stop(self):
    pass


def make_live():
  return LiveStateMachine(
    pipeline_factory=SilentLive, publish_state=lambda _s: None, connect_timeout_s=1000
  )


def live_state(sm):
  return {
    "mode": sm.state.value,
    "pipe": sm._pipeline is not None,
    "queued": sm._queued_activate,
    "deadline": sm._connect_deadline is not None,
    "retry": sm._reconnect_at is not None,
  }


def deliver(sm):
  """Handle everything queued, on this thread."""
  while not sm._events.empty():
    sm._dispatch(sm._events.get())


LIVE_EVENTS = {
  "activate": lambda sm: sm.request_activate(),
  "deactivate": lambda sm: sm.request_deactivate(),
  "connected": lambda sm: sm.on_connected(),
  "connect_failed": lambda sm: sm.on_connect_failed(),
  "disconnected": lambda sm: sm.on_disconnected(),
  "exited": lambda sm: sm.on_exited(),
  "retry_due": lambda sm: sm._handle_timers(),
}


@pytest.mark.parametrize(
  "row", rows("live_stream_table.json"), ids=lambda r: f"{r['event']}-{r['before']['mode']}"
)
def test_live_matches_the_model(row):
  sm, before = make_live(), row["before"]
  now = time.monotonic()
  sm._state = LiveStateValue(before["mode"])
  sm._pipeline = SilentLive() if before["pipe"] else None
  sm._queued_activate = before["queued"]
  sm._connect_deadline = now + 1000 if before["deadline"] else None
  sm._reconnect_at = now if before["retry"] else None
  LIVE_EVENTS[row["event"]](sm)
  deliver(sm)
  assert live_state(sm) == row["after"]


def make_rec(finals):
  return RecordingStateMachine(
    pipeline_factory=lambda _rid, _lookback: SilentRec(),
    publish_state=lambda *_: None,
    finalise=lambda meta, _upload: finals.append(meta),
    mode_provider=lambda: ModeTriplet(resolution="1920x1080", fps=30, bitrate_bps=8_000_000),
    start_timeout_s=1000,
  )


@pytest.mark.parametrize(
  "row", rows("recording_table.json"), ids=lambda r: f"{r['event']}-{r['before']['mode']}"
)
def test_recording_matches_the_model(row):
  finals = []
  sm, before, event = make_rec(finals), row["before"], row["event"]
  if before["pending"]:
    assert sm.request_start("queued") is True
  sm._state = RecordingStateValue(before["mode"])
  if before["pipe"]:
    sm._pipeline, sm._cur_id, sm._started_at = SilentRec(), "r", "2026-01-01T00:00:00+00:00"
  sm._start_deadline = time.monotonic() + 1000 if before["deadline"] else None

  if event == "request":
    assert sm.request_start("new") is row["accepts"]
  elif event == "start":
    deliver(sm)
  else:
    queued = [] if sm._events.empty() else [sm._events.get()]
    {
      "stop": sm.request_stop,
      "segment": sm.on_segment,
      "exited": sm.on_exited,
      "failed": sm.on_failed,
    }[event]()
    deliver(sm)
    for ev in queued:
      sm._events.put(ev)

  assert {
    "mode": sm.state.value,
    "pipe": sm._pipeline is not None,
    "pending": sm._start_pending,
    "deadline": sm._start_deadline is not None,
  } == row["after"]
  assert bool(finals) is row["finalises"]


# --- regressions --------------------------------------------------------------


def test_deactivate_while_waiting_to_reconnect_stays_off():
  sm = make_live()
  for event in ("activate", "connected", "disconnected", "deactivate"):
    LIVE_EVENTS[event](sm)
    deliver(sm)
  assert live_state(sm)["retry"] is False
  assert sm.state is LiveStateValue.off


def test_deactivate_cancels_an_activate_queued_during_teardown():
  sm = make_live()
  for event in ("activate", "connected", "deactivate", "activate", "deactivate", "exited"):
    LIVE_EVENTS[event](sm)
    deliver(sm)
  assert sm.state is LiveStateValue.off


def test_a_second_start_is_refused_before_the_worker_reaches_the_first():
  sm = make_rec([])
  assert sm.request_start("r1") is True
  assert sm.request_start("r2") is False
  deliver(sm)
  assert sm.active_recording_id == "r1"
