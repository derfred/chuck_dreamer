"""Frame watchdog: a wedged capture pipeline must end the process (so systemd
restarts it) instead of leaving it alive with no frames flowing."""

from video.main import VideoApp


class _FakeVision:
  def __init__(self, last_sample_at=None) -> None:
    self.last_sample_at = last_sample_at


def _app(watchdog=None, vision=None, started_at=1000.0) -> VideoApp:
  cfg = {"storage": {"ssd_path": "/tmp/ssd"}}
  if watchdog is not None:
    cfg["watchdog"] = watchdog
  app = VideoApp(cfg)
  app._gst_vision = vision
  app._vision_started_at = started_at if vision is not None else None
  return app


def test_frames_flowing_is_not_a_stall():
  app = _app(vision=_FakeVision(last_sample_at=1100.0))
  assert app._frame_stall_seconds(1110.0) is None


def test_no_frame_for_longer_than_the_limit_is_a_stall():
  app = _app(vision=_FakeVision(last_sample_at=1100.0))
  assert app._frame_stall_seconds(1131.0) == 31.0


def test_no_first_frame_counts_from_vision_start():
  app = _app(vision=_FakeVision(), started_at=1000.0)
  assert app._frame_stall_seconds(1020.0) is None
  assert app._frame_stall_seconds(1040.0) == 40.0


def test_limit_is_configurable_and_zero_disables():
  app = _app(watchdog={"frame_stall_s": 120}, vision=_FakeVision(last_sample_at=1000.0))
  assert app._frame_stall_seconds(1100.0) is None
  off = _app(watchdog={"frame_stall_s": 0}, vision=_FakeVision(last_sample_at=1000.0))
  assert off._frame_stall_seconds(9999.0) is None


def test_vision_never_started_is_degraded_not_wedged():
  app = _app(vision=None)
  assert app._frame_stall_seconds(9999.0) is None
