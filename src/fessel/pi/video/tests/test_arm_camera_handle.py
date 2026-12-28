"""GstArmCameraPipeline's contract with the live state machine, over a fake
pipeline: started is connected, an ERROR or EOS (chuckd's camera has no recent
image) is a dropped session, stop() ends in on_exited. No pipeline runs."""

from __future__ import annotations

import queue
import threading

from gi.repository import GLib, Gst

from video import gst_arm_camera_handle
from video.gst_arm_camera_handle import GstArmCameraPipeline


class FakeMessage:
  def __init__(self, kind) -> None:
    self.type = kind
    self.src = None

  def parse_error(self):
    return "souphttpsrc: could not connect", ""


class FakeBus:
  def __init__(self) -> None:
    self.messages: queue.Queue = queue.Queue()

  def timed_pop_filtered(self, timeout_ns, _types):
    try:
      return self.messages.get(timeout=timeout_ns / 1e9)
    except queue.Empty:
      return None


class FakePipeline:
  def __init__(self, starts: bool = True) -> None:
    self.bus = FakeBus()
    self.states: list = []
    self.starts = starts

  def get_bus(self):
    return self.bus

  def set_state(self, state):
    self.states.append(state)
    if state == Gst.State.PLAYING and not self.starts:
      return Gst.StateChangeReturn.FAILURE
    return Gst.StateChangeReturn.ASYNC

  def get_by_name(self, _name):
    return None


class FakeStateMachine:
  def __init__(self) -> None:
    self.said: list[str] = []
    self.changed = threading.Event()

  def _note(self, what: str) -> None:
    self.said.append(what)
    self.changed.set()

  def on_connected(self):
    self._note("connected")

  def on_connect_failed(self):
    self._note("connect_failed")

  def on_disconnected(self):
    self._note("disconnected")

  def on_exited(self):
    self._note("exited")


def _handle(monkeypatch, pipeline):
  def build(launch):
    if pipeline is None:
      raise GLib.Error("no element souphttpsrc")
    return pipeline

  monkeypatch.setattr(gst_arm_camera_handle, "build_pipeline", build)
  sm = FakeStateMachine()
  return GstArmCameraPipeline(sm=sm, stream="arm-front", launch="souphttpsrc ! ..."), sm


def _wait_for(sm, what: str) -> None:
  for _ in range(50):
    if what in sm.said:
      return
    sm.changed.wait(0.1)
    sm.changed.clear()
  raise AssertionError(f"no {what}: {sm.said}")


def test_a_started_stream_is_connected_and_stops_when_asked(monkeypatch):
  pipeline = FakePipeline()
  handle, sm = _handle(monkeypatch, pipeline)
  handle.start()
  assert sm.said == ["connected"]
  handle.stop()
  assert sm.said == ["connected", "exited"]
  assert pipeline.states == [Gst.State.PLAYING, Gst.State.NULL]


def test_the_end_of_chuckds_stream_is_a_dropped_session(monkeypatch):
  for kind in (Gst.MessageType.EOS, Gst.MessageType.ERROR):
    pipeline = FakePipeline()
    handle, sm = _handle(monkeypatch, pipeline)
    handle.start()
    pipeline.bus.messages.put(FakeMessage(kind))
    _wait_for(sm, "disconnected")
    # The state machine then tears it down.
    handle.stop()
    assert sm.said == ["connected", "disconnected", "exited"]


def test_a_stream_that_cannot_start_failed_to_connect(monkeypatch):
  handle, sm = _handle(monkeypatch, FakePipeline(starts=False))
  handle.start()
  assert sm.said == ["connect_failed"]
  handle, sm = _handle(monkeypatch, None)
  handle.start()
  assert sm.said == ["connect_failed"]
  handle.stop()
  assert sm.said == ["connect_failed", "exited"]
