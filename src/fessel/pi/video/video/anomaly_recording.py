"""Anomaly-triggered recordings (V5.7), assembled by copying from the ring.

When an anomaly fires (safe-box, rest, audio spike), video brackets the moment
with a finite HLS recording covering [trigger - before_seconds, trigger +
after_seconds], written under recordings/anomaly/<id>/ and announced on MQTT
so supervisor and the dashboard can link the anomaly to its evidence.

Like explicit recordings (gst_recording_handle.py), the recording is NOT a
GStreamer branch. The always-on ring already encodes and segments the camera
continuously, so the recorder copies the ring segments that cover the window.
(An earlier version attached a live hlssink2 branch to the running pipeline
for the "after" part; that path fails to link, and its failure handling
deadlocked the vision streaming thread, freezing the whole capture pipeline —
a light switched on/off was enough to trigger it.)

Threading: `trigger()` is called from GStreamer threads (the vision appsink
callback, the audio bus handler). It only updates in-memory state under the
lock — no filesystem work, no callbacks — so it can never stall a streaming
thread. All copying, playlist assembly, metadata writing and the MQTT announce
happen in `tick()`, on the recorder's own worker thread (`start()`), and never
while holding the lock.

Copying is incremental: each tick copies the ring segments of the window that
have been closed since the last tick. The ring keeps rolling (and deleting old
segments) during the after-window, so copying as we go means the before-window
survives regardless of the ring's retention. The newest ring segment is always
skipped — hlssink2 is still writing it.

Coalesce (plan §V5.7): at most one anomaly recording is open at a time. A
trigger arriving while one is open extends its window end to `now +
after_seconds` and is appended to `trigger_events`, rather than starting a
second recording.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from fessel_schemas import AnomalyRecordingMetadata, AnomalyType, ModeTriplet
from fessel_shared import assemble_recording_playlist

log = logging.getLogger(__name__)


def _now_iso() -> str:
  return datetime.now(timezone.utc).isoformat()


def _iso(epoch: float) -> str:
  return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


@dataclass
class AnomalyWindow:
  before_seconds: float = 30.0
  after_seconds: float = 60.0


@dataclass
class _Capture:
  """An open anomaly recording (window not yet closed)."""

  id: str
  anomaly_event_type: AnomalyType
  trigger_ts: str
  window: AnomalyWindow  # as configured at trigger time
  window_start: float  # epoch seconds
  window_end: float  # epoch seconds; pushed out by coalesced triggers
  trigger_events: list[dict] = field(default_factory=list)
  # Ring segments already copied, keyed by (name, mtime_ns), and how many.
  copied: set[tuple[str, int]] = field(default_factory=set)
  n_copied: int = 0
  earliest_segment_ts: str | None = None


def select_ring_segments(ring_dir: Path, start_epoch: float, end_epoch: float) -> list[Path]:
  """The ring .ts segments whose mtime falls in [start, end], in write order.

  mtime-based (the plan's quick first implementation). A segment is written when
  hlssink2 finishes it, so its mtime is ~the wall-clock of its last frame; we
  include any segment whose mtime is >= start (so the segment covering the
  window start is captured) and <= end + a small slack.
  """
  if not ring_dir.is_dir():
    return []
  segs = []
  for p in ring_dir.iterdir():
    if p.suffix != ".ts" or not p.name.startswith("seg-"):
      continue
    try:
      mtime = p.stat().st_mtime
    except OSError:
      continue
    if start_epoch <= mtime <= end_epoch:
      segs.append((mtime, p))
  segs.sort()
  return [p for _, p in segs]


def latest_ring_segment(ring_dir: Path) -> str | None:
  """Name of the most-recently-written ring segment (the `ring_segment_hint`
  stamped on anomaly events at trigger time, V5.3)."""
  if not ring_dir.is_dir():
    return None
  newest: tuple[float, str] | None = None
  for p in ring_dir.iterdir():
    if p.suffix != ".ts" or not p.name.startswith("seg-"):
      continue
    try:
      mtime = p.stat().st_mtime
    except OSError:
      continue
    if newest is None or mtime > newest[0]:
      newest = (mtime, p.name)
  return newest[1] if newest else None


class AnomalyRecorder:
  """Brackets anomalies with finite HLS recordings copied from the ring (V5.7).

  `trigger()` is safe to call from any thread and returns immediately.
  `start()` runs `tick()` every `tick_s` on a worker thread; tests call
  `tick()` directly with an injected clock.
  """

  def __init__(
    self,
    *,
    ring_dir: Path,
    anomaly_dir: Path,
    publish_event: Callable[[str, AnomalyType, str], None],
    window: AnomalyWindow,
    segment_seconds: int,
    mode: ModeTriplet | None = None,
    auto_upload: bool = False,
    flag_for_upload: Callable[[str], None] | None = None,
    now: Callable[[], float] = time.time,
    new_id: Callable[[], str] | None = None,
    tick_s: float = 1.0,
  ) -> None:
    self._ring_dir = Path(ring_dir)
    self._anomaly_dir = Path(anomaly_dir)
    self._publish_event = publish_event
    self._window = window
    self._segment_seconds = max(1, int(segment_seconds))
    # How long after the window end to wait before closing the recording, so
    # the ring segment covering the window end has been closed (and is copied).
    self._settle_s = self._segment_seconds + 1.0
    self._mode = mode
    self._auto_upload = auto_upload
    self._flag_for_upload = flag_for_upload
    self._now = now
    if new_id is None:
      import uuid

      new_id = lambda: str(uuid.uuid4())  # noqa: E731
    self._new_id = new_id
    self._tick_s = tick_s
    self._lock = threading.Lock()
    self._current: _Capture | None = None
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None

  # --- config (SIGHUP reload, §2.13) -----------------------------------------

  def update_window(self, window: AnomalyWindow) -> None:
    """A new window applies to the next anomaly; an open one keeps its window."""
    with self._lock:
      self._window = window

  def update_auto_upload(self, auto_upload: bool) -> None:
    with self._lock:
      self._auto_upload = auto_upload

  # --- trigger (any thread; in-memory only) -----------------------------------

  def trigger(self, event_type: AnomalyType, trigger_ts: str, payload: dict) -> str:
    """Open (or coalesce into) an anomaly recording and return its id."""
    event = {"type": event_type.value, **payload}
    with self._lock:
      now = self._now()
      cap = self._current
      if cap is not None:
        cap.trigger_events.append(event)
        cap.window_end = max(cap.window_end, now + self._window.after_seconds)
        coalesced = True
      else:
        window = AnomalyWindow(self._window.before_seconds, self._window.after_seconds)
        cap = _Capture(
          id=self._new_id(),
          anomaly_event_type=event_type,
          trigger_ts=trigger_ts,
          window=window,
          window_start=now - window.before_seconds,
          window_end=now + window.after_seconds,
          trigger_events=[event],
        )
        self._current = cap
        coalesced = False
    if coalesced:
      log.info("anomaly recording %s coalesced new %s trigger", cap.id, event_type.value)
    else:
      log.info("anomaly recording %s opened (%s)", cap.id, event_type.value)
    return cap.id

  # --- worker -----------------------------------------------------------------

  def start(self) -> None:
    if self._thread is not None:
      return
    self._thread = threading.Thread(target=self._run, name="anomaly-recorder", daemon=True)
    self._thread.start()

  def _run(self) -> None:
    while not self._stop.is_set():
      self.tick()
      self._stop.wait(self._tick_s)

  def tick(self, *, final: bool = False) -> None:
    """Copy newly closed ring segments into the open recording, and close it
    once its window (plus settle time) has passed. `final` closes it now with
    whatever has been copied (shutdown)."""
    with self._lock:
      cap = self._current
      if cap is None:
        return
      now = self._now()
      done = final or now >= cap.window_end + self._settle_s
      if done:
        # Detach under the lock: a trigger from here on opens a new recording,
        # and nothing else touches `cap` any more.
        self._current = None
      copy_until = cap.window_end + self._settle_s if done else now
    try:
      self._copy_new_segments(cap, copy_until)
    except Exception:  # noqa: BLE001 — keep the worker alive; retried next tick
      log.exception("anomaly recording %s: copying ring segments failed", cap.id)
    if done:
      try:
        self._finalise(cap)
      except Exception:  # noqa: BLE001
        log.exception("anomaly recording %s: finalising failed", cap.id)

  def shutdown(self) -> None:
    """Stop the worker and close an open recording with what it has."""
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=5.0)
    self.tick(final=True)

  # --- filesystem work (worker thread, lock NOT held) -------------------------

  def _copy_new_segments(self, cap: _Capture, until: float) -> None:
    newest = latest_ring_segment(self._ring_dir)
    rec_dir = self._anomaly_dir / cap.id
    for src in select_ring_segments(self._ring_dir, cap.window_start, until):
      if src.name == newest:
        continue  # still being written by hlssink2
      try:
        st = src.stat()
      except OSError:
        continue  # rotated out between listing and stat
      key = (src.name, st.st_mtime_ns)
      if key in cap.copied:
        continue
      rec_dir.mkdir(parents=True, exist_ok=True)
      try:
        shutil.copy2(src, rec_dir / f"raw-{cap.n_copied:05d}.ts")
      except OSError:
        log.warning("failed to copy ring segment %s into anomaly recording %s", src, cap.id)
        continue
      cap.copied.add(key)
      cap.n_copied += 1
      if cap.earliest_segment_ts is None:
        cap.earliest_segment_ts = _iso(st.st_mtime)

  def _finalise(self, cap: _Capture) -> None:
    rec_dir = self._anomaly_dir / cap.id
    rec_dir.mkdir(parents=True, exist_ok=True)
    segments = assemble_recording_playlist(rec_dir, self._segment_seconds)
    if segments == 0:
      log.warning("anomaly recording %s has no segments (is the ring running?)", cap.id)
    started_at = cap.earliest_segment_ts or _iso(cap.window_start)
    ended_at = _now_iso()
    meta = AnomalyRecordingMetadata(
      id=cap.id,
      anomaly_event_type=cap.anomaly_event_type,
      trigger_ts=cap.trigger_ts,
      window={
        "before_seconds": cap.window.before_seconds,
        "after_seconds": cap.window.after_seconds,
      },
      trigger_events=cap.trigger_events,
      started_at=started_at,
      ended_at=ended_at,
      operator=None,
      mode=self._mode,
      duration_seconds=_duration_seconds(started_at, ended_at),
      segments=segments,
    )
    self._write_metadata(rec_dir, meta)
    self._publish_event(cap.id, cap.anomaly_event_type, cap.trigger_ts)
    with self._lock:
      auto_upload = self._auto_upload
    if auto_upload and self._flag_for_upload is not None:
      try:
        self._flag_for_upload(cap.id)
      except Exception:  # noqa: BLE001 — auto-flag is best-effort
        log.exception("auto-flag of anomaly recording %s failed", cap.id)
    log.info("anomaly recording %s finalised (%d segments)", cap.id, segments)

  def _write_metadata(self, rec_dir: Path, meta: AnomalyRecordingMetadata) -> None:
    import json
    import os

    path = rec_dir / "metadata.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta.model_dump(mode="json"), indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _duration_seconds(started_iso: str, ended_iso: str) -> int:
  try:
    a = datetime.fromisoformat(started_iso)
    b = datetime.fromisoformat(ended_iso)
    return max(0, int((b - a).total_seconds()))
  except ValueError:
    return 0
