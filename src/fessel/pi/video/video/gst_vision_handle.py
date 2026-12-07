"""GStreamer + OpenCV wiring for the vision-analysis branch (V5.1).

The vision appsink lives inside the shared capture pipeline (§2.2, one camera
open fanned via tee_v). This handle connects to that appsink's `new-sample`
signal, runs the OpenCV background subtractor to produce a foreground mask, and
hands the mask to the pure `VisionAnalyzer` (vision.py). The analyzer's
FrameResult events + summary are forwarded to the supplied callbacks, which the
video app turns into MQTT publishes and anomaly-recording triggers.

This is the only place cv2/numpy are imported (lazily), mirroring how the other
handles import `gi`. The pipeline.py builders and vision.py analyzer stay pure
and testable; this module is exercised on the Pi / in the integration harness.

Backpressure (plan §V5.1): the appsink is configured max-buffers=1 drop=true, so
a slow analyzer drops frames at the source rather than processing stale ones.
A heartbeat (frames_processed / frames_dropped / last_frame_at) is published by
the app on a timer; this handle exposes the counters.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from fessel_schemas import SafeBox

from .anomaly_recording import latest_ring_segment
from .pipeline import VISION_APPSINK_NAME
from .vision import FrameResult, Mask, VisionAnalyzer

log = logging.getLogger(__name__)


class _CvMask:
  """A foreground mask backed by a numpy uint8 array (255 = foreground).

  Wraps the BackgroundSubtractor output so the pure analyzer can query it via
  the Mask protocol without importing numpy itself."""

  def __init__(self, mask) -> None:  # noqa: ANN001 — numpy array
    self._mask = mask  # H x W uint8, 0 or 255
    self._h, self._w = mask.shape[:2]

  @property
  def total_pixels(self) -> int:
    return int(self._h * self._w)

  def foreground_pixels(self) -> int:
    import numpy as np

    return int(np.count_nonzero(self._mask))

  def foreground_outside(self, box: SafeBox) -> int:
    import numpy as np

    total_fg = int(np.count_nonzero(self._mask))
    # Clamp the box to the frame and count the foreground inside it; outside is
    # the remainder.
    x0 = max(0, box.x)
    y0 = max(0, box.y)
    x1 = min(self._w, box.x + box.w)
    y1 = min(self._h, box.y + box.h)
    if x1 <= x0 or y1 <= y0:
      return total_fg
    inside = int(np.count_nonzero(self._mask[y0:y1, x0:x1]))
    return total_fg - inside


# on_summary(FrameResult) -> None   (called per processed frame; app rate-limits)
SummaryCallback = Callable[[FrameResult], None]
# on_events(list[(AnomalyType, dict)]) -> None
EventsCallback = Callable[[list], None]


class GstVisionPipeline:
  """Vision analysis attached to the shared capture pipeline's appsink (§2.2).

  The vision appsink lives INSIDE the always-on capture pipeline (one camera
  open, fanned out via tee_v). This handle does NOT own a pipeline; it connects
  the background subtractor + analyzer to that appsink's `new-sample` signal.
  `start()`/`stop()` attach/detach the signal handler — the capture pipeline's
  own lifecycle drives PLAYING/NULL.
  """

  def __init__(
    self,
    *,
    analyzer: VisionAnalyzer,
    capture,  # noqa: ANN001 — GstCapturePipeline
    ring_dir: str,
    on_summary: SummaryCallback,
    on_events: EventsCallback,
    bg_algorithm: str = "MOG2",
    bg_history: int = 500,
    bg_var_threshold: float = 16.0,
    morph_kernel: int = 3,
  ) -> None:
    self._analyzer = analyzer
    self._capture = capture
    self._ring_dir = ring_dir
    self._on_summary = on_summary
    self._on_events = on_events
    self._bg_algorithm = bg_algorithm
    self._bg_history = bg_history
    self._bg_var_threshold = bg_var_threshold
    self._morph_kernel = max(1, morph_kernel)

    self._subtractor = self._make_subtractor()
    self._kernel = self._make_kernel()

    self._lock = threading.Lock()
    self.frames_processed = 0
    self.frames_dropped = 0
    self.last_frame_at: float | None = None
    # time.monotonic() of the last sample the appsink delivered, processed or not:
    # the watchdog's signal that the capture pipeline is still streaming (an
    # analysis error on every frame is degraded vision, not a wedge).
    self.last_sample_at: float | None = None
    self._stopping = False
    self._handler_id: int | None = None
    self._appsink = self._capture.get_by_name(VISION_APPSINK_NAME)

  def _make_subtractor(self):  # noqa: ANN202
    import cv2

    if self._bg_algorithm.upper() == "KNN":
      return cv2.createBackgroundSubtractorKNN(history=self._bg_history, detectShadows=False)
    return cv2.createBackgroundSubtractorMOG2(
      history=self._bg_history, varThreshold=self._bg_var_threshold, detectShadows=False
    )

  def _make_kernel(self):  # noqa: ANN202
    import cv2

    k = self._morph_kernel
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

  def start(self) -> None:
    # Attach to the (already-running) capture pipeline's appsink. The capture
    # pipeline owns PLAYING/NULL; we just consume samples.
    if self._appsink is None:
      log.error("vision appsink %r not found in capture pipeline", VISION_APPSINK_NAME)
      return
    self._handler_id = self._appsink.connect("new-sample", self._on_sample)
    log.info("vision analysis attached to capture appsink")

  def stop(self) -> None:
    self._stopping = True
    if self._appsink is not None and self._handler_id is not None:
      self._appsink.disconnect(self._handler_id)
      self._handler_id = None

  # --- counters for the heartbeat (V5.1) -------------------------------------

  def heartbeat(self) -> dict:
    with self._lock:
      from datetime import datetime, timezone

      last = (
        datetime.fromtimestamp(self.last_frame_at, timezone.utc).isoformat()
        if self.last_frame_at is not None
        else None
      )
      return {
        "last_frame_at": last,
        "frames_processed": self.frames_processed,
        "frames_dropped": self.frames_dropped,
      }

  # --- appsink callback ------------------------------------------------------

  def _on_sample(self, appsink):  # noqa: ANN001, ANN202
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    sample = appsink.emit("pull-sample")
    if sample is None:
      return Gst.FlowReturn.OK
    self.last_sample_at = time.monotonic()
    try:
      self._process_sample(sample)
    except Exception:  # noqa: BLE001 — a single bad frame must not wedge the thread
      log.exception("vision frame processing error")
    return Gst.FlowReturn.OK

  def _process_sample(self, sample) -> None:  # noqa: ANN001
    import cv2
    import numpy as np

    buf = sample.get_buffer()
    caps = sample.get_caps()
    structure = caps.get_structure(0)
    width = structure.get_value("width")
    height = structure.get_value("height")
    ok, mapinfo = buf.map(0)  # Gst.MapFlags.READ == 1; 0 works via PyGObject default
    if not ok:
      return
    try:
      # I420: Y plane is width*height bytes at the front; we only need luma for
      # motion (the subtractor works on grayscale fine, and it's cheap).
      y_plane = np.frombuffer(mapinfo.data[: width * height], dtype=np.uint8).reshape(
        (height, width)
      )
      fg = self._subtractor.apply(y_plane)
      # Morphological open rejects single-pixel noise before counting (V5.2).
      fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)
      # MOG2 emits 0/127/255; treat anything > 0 as foreground.
      mask: Mask = _CvMask((fg > 0).astype(np.uint8) * 255)
    finally:
      buf.unmap(mapinfo)

    result = self._analyzer.process_mask(mask)
    if result.reset_background:
      # Lighting change: start a fresh model so it learns the new brightness
      # in a few frames instead of over `history` frames.
      self._subtractor = self._make_subtractor()
    with self._lock:
      self.frames_processed += 1
      self.last_frame_at = time.time()
    if result.events:
      # Stamp the ring-segment hint only when there is an event to carry it:
      # it is a directory scan, too costly to do on every frame.
      hint = latest_ring_segment_safe(self._ring_dir)
      for _etype, details in result.events:
        if "ring_segment_hint" in details:
          details["ring_segment_hint"] = hint
      self._on_events(result.events)
    self._on_summary(result)


def latest_ring_segment_safe(ring_dir: str) -> str | None:
  from pathlib import Path

  try:
    return latest_ring_segment(Path(ring_dir))
  except Exception:  # noqa: BLE001
    return None
