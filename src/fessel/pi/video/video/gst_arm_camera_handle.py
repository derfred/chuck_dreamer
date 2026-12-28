"""GStreamer-backed PipelineHandle for a live stream of one of the arm's cameras.

chuckd serves each of its cameras as MJPEG; this handle runs the pipeline
pipeline.build_arm_camera_launch describes (pull, decode, encode, WHIP) for as
long as the live state machine wants the stream. Unlike the Pi's own camera,
there is no device to share, so it is a pipeline of its own: built on start(),
gone after stop(). Nothing runs while nobody watches: chuckd keeps reading its
cameras for the arm's policies anyway.

The state-machine callback contract is GstLivePipeline's: a pipeline that
reaches set_state(PLAYING) counts as connected (optimistically, for the same
reason — whipclientsink's bin never aggregates to PLAYING); a pipeline that
cannot be built or started is a failed connect; an ERROR or EOS on its bus is
a dropped session; the end of stop() is on_exited. EOS is how chuckd says its camera has no recent
image, so it too leads to a re-attach with backoff.

The bus is popped on a thread of the handle's own, not watched on a GLib loop:
the capture pipeline's loop belongs to the capture pipeline.
"""

from __future__ import annotations

import logging
import threading

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

from .gst_capture import force_idr  # noqa: E402
from .pipeline import arm_encoder_name, build_pipeline  # noqa: E402
from .state_machine import LiveStateMachine, PipelineHandle  # noqa: E402

log = logging.getLogger(__name__)

# How often the bus thread looks whether it should end.
_BUS_POLL_NS = 200 * Gst.MSECOND


class GstArmCameraPipeline(PipelineHandle):
  def __init__(self, *, sm: LiveStateMachine, stream: str, launch: str) -> None:
    self._sm = sm
    self._stream = stream
    self._launch = launch
    self._pipeline: Gst.Pipeline | None = None
    self._thread: threading.Thread | None = None
    self._stopping = threading.Event()

  def start(self) -> None:
    log.info("starting arm camera stream %s: %s", self._stream, self._launch)
    try:
      pipeline = build_pipeline(self._launch)
    except GLib.Error as e:
      log.error("arm camera stream %s cannot be built: %s", self._stream, e)
      self._sm.on_connect_failed()
      return
    self._pipeline = pipeline
    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
      log.error("arm camera stream %s does not start", self._stream)
      pipeline.set_state(Gst.State.NULL)
      self._pipeline = None
      self._sm.on_connect_failed()
      return
    self._sm.on_connected()
    self._thread = threading.Thread(
      target=self._watch, args=(pipeline,), name=f"live-{self._stream}", daemon=True
    )
    self._thread.start()

  def stop(self) -> None:
    self._stopping.set()
    pipeline, self._pipeline = self._pipeline, None
    if pipeline is not None:
      # Tears whipclientsink's WHIP session down, and closes chuckd's stream.
      pipeline.set_state(Gst.State.NULL)
    thread = self._thread
    if thread is not None and thread is not threading.current_thread():
      thread.join(timeout=5)
    self._sm.on_exited()

  def force_idr(self) -> None:
    if self._pipeline is not None:
      force_idr(self._pipeline.get_by_name(arm_encoder_name(self._stream)))

  def _watch(self, pipeline: Gst.Pipeline) -> None:
    bus = pipeline.get_bus()
    wanted = Gst.MessageType.ERROR | Gst.MessageType.EOS
    while not self._stopping.is_set():
      msg = bus.timed_pop_filtered(_BUS_POLL_NS, wanted)
      if msg is None:
        continue
      if msg.type == Gst.MessageType.ERROR:
        err, _debug = msg.parse_error()
        source = msg.src.get_name() if msg.src else "?"
        log.warning("arm camera stream %s: %s (src=%s)", self._stream, err, source)
      else:
        log.info("arm camera stream %s ended: chuckd has no recent image", self._stream)
      if self._stopping.is_set():
        return
      # The state machine tears this handle down (stop()) and tries again.
      self._sm.on_disconnected()
      return
