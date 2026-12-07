"""Anomaly-recording tests (V5.7): copy-from-ring, coalesce, metadata.

A tmp ring dir with mtime-stamped segments and an injected clock exercise the
recorder without GStreamer or a worker thread: the tests call `tick()`
directly, as the recorder's worker would.
"""

import json
import os
import threading

from fessel_schemas import AnomalyType

from video.anomaly_recording import (
  AnomalyRecorder,
  AnomalyWindow,
  latest_ring_segment,
  select_ring_segments,
)


class Clock:
  def __init__(self, t: float) -> None:
    self.t = t

  def __call__(self) -> float:
    return self.t


def _write_segment(ring_dir, index, mtime):
  ring_dir.mkdir(parents=True, exist_ok=True)
  p = ring_dir / f"seg-{index:05d}.ts"
  p.write_bytes(bytes([index % 256]))
  os.utime(p, (mtime, mtime))
  return p


def _seed_ring(ring_dir, count, base_mtime):
  """`count` 2s segments, the last one (index count-1) ending at base_mtime."""
  for i in range(count):
    _write_segment(ring_dir, i, base_mtime - (count - 1 - i) * 2)


def _make_recorder(tmp_path, *, window=None, auto_upload=False, clock=None):
  ring = tmp_path / "ring"
  anomaly = tmp_path / "recordings" / "anomaly"
  published = []
  flagged = []
  ids = iter(["anom-1", "anom-2", "anom-3"])
  rec = AnomalyRecorder(
    ring_dir=ring,
    anomaly_dir=anomaly,
    publish_event=lambda aid, etype, ts: published.append((aid, etype, ts)),
    window=window or AnomalyWindow(before_seconds=30, after_seconds=60),
    segment_seconds=2,
    auto_upload=auto_upload,
    flag_for_upload=flagged.append,
    now=clock or Clock(1000.0),
    new_id=lambda: next(ids),
  )
  return rec, ring, anomaly, published, flagged


def _ts_files(d):
  return sorted(p.name for p in d.iterdir() if p.suffix == ".ts") if d.is_dir() else []


def test_select_ring_segments_by_mtime(tmp_path):
  ring = tmp_path / "ring"
  _seed_ring(ring, 10, base_mtime=1000.0)  # segments at t=982,984,...,1000
  segs = select_ring_segments(ring, 970.0, 1000.0)
  assert [p.name for p in segs] == [f"seg-{i:05d}.ts" for i in range(10)]


def test_latest_ring_segment(tmp_path):
  ring = tmp_path / "ring"
  _seed_ring(ring, 5, base_mtime=1000.0)
  assert latest_ring_segment(ring) == "seg-00004.ts"
  assert latest_ring_segment(tmp_path / "nope") is None


def test_trigger_is_in_memory_only(tmp_path):
  """trigger() runs on GStreamer threads: it must not touch the filesystem."""
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path)
  _seed_ring(ring, 20, base_mtime=1000.0)
  assert rec.trigger(AnomalyType.safe_box_violation, "t0", {"x": 1}) == "anom-1"
  assert not anomaly.exists()
  assert published == []


def test_tick_copies_closed_segments_and_skips_the_one_being_written(tmp_path):
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path)
  _seed_ring(ring, 20, base_mtime=1000.0)  # segments at 962, 964, ..., 1000
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  rec.tick()
  # 970..998 are in the before-window [970, 1000]; seg-00019 (t=1000) is the
  # newest, still being written, so it waits for the next tick.
  copied = _ts_files(anomaly / "anom-1")
  assert len(copied) == 15
  assert copied[0] == "raw-00000.ts"
  assert published == []  # window still open


def test_full_window_copied_incrementally_then_finalised(tmp_path):
  clock = Clock(1000.0)
  rec, ring, anomaly, published, _ = _make_recorder(
    tmp_path, window=AnomalyWindow(before_seconds=10, after_seconds=6), clock=clock
  )
  _seed_ring(ring, 10, base_mtime=1000.0)  # ..., 992 (seg 6), ..., 1000 (seg 9)
  rec.trigger(AnomalyType.audio_spike, "t0", {"peak_db": -3})
  rec.tick()
  # The ring rolls on: new segments arrive and the oldest ones are deleted.
  # Copying as we go means the before-window survives the deletion.
  for i, t in enumerate([1002, 1004, 1006, 1008, 1010], start=10):
    _write_segment(ring, i, t)
    (ring / f"seg-{i - 10:05d}.ts").unlink()
    clock.t = t
    rec.tick()
  # Window end 1006 + settle (2s segment + 1s) = 1009 has passed at t=1010.
  rec_dir = anomaly / "anom-1"
  meta = json.loads((rec_dir / "metadata.json").read_text())
  # 990..1008: segments 5..14 (mtime <= window end + settle = 1009), excluding
  # seg 15 (1010, outside the window).
  assert meta["segments"] == 10
  assert _ts_files(rec_dir) == [f"seg-{i:05d}.ts" for i in range(10)]
  assert meta["type"] == "anomaly"
  assert meta["anomaly_event_type"] == "audio_spike"
  assert meta["window"] == {"before_seconds": 10, "after_seconds": 6}
  assert meta["operator"] is None
  assert meta["flagged_for_upload"] is False
  playlist = (rec_dir / "index.m3u8").read_text()
  assert "#EXT-X-ENDLIST" in playlist and "seg-00009.ts" in playlist
  assert published == [("anom-1", AnomalyType.audio_spike, "t0")]


def test_coalesce_extends_the_window_instead_of_a_new_recording(tmp_path):
  clock = Clock(1000.0)
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path, clock=clock)
  _seed_ring(ring, 5, base_mtime=1000.0)
  a1 = rec.trigger(AnomalyType.safe_box_violation, "t0", {"a": 1})
  clock.t = 1050.0
  a2 = rec.trigger(AnomalyType.rest_violation, "t1", {"b": 2})
  assert a1 == a2 == "anom-1"
  # The first window would have closed at 1060 + 3; the second trigger moved
  # it to 1110 + 3.
  clock.t = 1100.0
  rec.tick()
  assert published == []
  clock.t = 1113.0
  rec.tick()
  meta = json.loads((anomaly / "anom-1" / "metadata.json").read_text())
  assert [e["type"] for e in meta["trigger_events"]] == ["safe_box_violation", "rest_violation"]
  assert len(published) == 1


def test_next_anomaly_after_close_is_a_new_recording(tmp_path):
  clock = Clock(1000.0)
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path, clock=clock)
  _seed_ring(ring, 10, base_mtime=1000.0)
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  clock.t = 1063.0
  rec.tick()
  assert rec.trigger(AnomalyType.audio_spike, "t1", {}) == "anom-2"
  assert [p[0] for p in published] == ["anom-1"]


def test_window_change_applies_to_the_next_recording_only(tmp_path):
  clock = Clock(1000.0)
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path, clock=clock)
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  rec.update_window(AnomalyWindow(before_seconds=5, after_seconds=5))
  clock.t = 1063.0
  rec.tick()
  meta = json.loads((anomaly / "anom-1" / "metadata.json").read_text())
  assert meta["window"] == {"before_seconds": 30, "after_seconds": 60}


def test_shutdown_finalises_an_open_recording(tmp_path):
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path)
  _seed_ring(ring, 5, base_mtime=1000.0)
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  rec.shutdown()
  assert (anomaly / "anom-1" / "metadata.json").exists()
  assert len(published) == 1


def test_empty_ring_still_finalises_with_zero_segments(tmp_path):
  clock = Clock(1000.0)
  rec, ring, anomaly, published, _ = _make_recorder(tmp_path, clock=clock)
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  clock.t = 1063.0
  rec.tick()
  meta = json.loads((anomaly / "anom-1" / "metadata.json").read_text())
  assert meta["segments"] == 0
  assert len(published) == 1


def test_auto_upload_flags_when_enabled(tmp_path):
  clock = Clock(1000.0)
  rec, ring, _, _, flagged = _make_recorder(tmp_path, auto_upload=True, clock=clock)
  _seed_ring(ring, 10, base_mtime=1000.0)
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  clock.t = 1063.0
  rec.tick()
  assert flagged == ["anom-1"]


def test_no_auto_upload_by_default(tmp_path):
  clock = Clock(1000.0)
  rec, ring, _, _, flagged = _make_recorder(tmp_path, clock=clock)
  _seed_ring(ring, 10, base_mtime=1000.0)
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  clock.t = 1063.0
  rec.tick()
  assert flagged == []


def test_callbacks_run_without_the_lock_held(tmp_path):
  """The old recorder called back into GStreamer code while holding its lock,
  and the failure callback re-took that (non-reentrant) lock: a deadlock on
  the vision streaming thread. Callbacks must be free to call trigger()."""
  clock = Clock(1000.0)
  seen = []
  rec = None

  def publish(aid, etype, ts):
    # Would block forever if the recorder still held its lock here.
    done = threading.Event()

    def call():
      seen.append(rec.trigger(AnomalyType.audio_spike, "t-next", {}))
      done.set()

    threading.Thread(target=call, daemon=True).start()
    assert done.wait(2.0), "trigger() blocked: publish callback ran under the lock"

  ids = iter(["anom-1", "anom-2"])
  rec = AnomalyRecorder(
    ring_dir=tmp_path / "ring",
    anomaly_dir=tmp_path / "anomaly",
    publish_event=publish,
    window=AnomalyWindow(before_seconds=30, after_seconds=60),
    segment_seconds=2,
    now=clock,
    new_id=lambda: next(ids),
  )
  rec.trigger(AnomalyType.safe_box_violation, "t0", {})
  clock.t = 1063.0
  rec.tick()
  assert seen == ["anom-2"]
