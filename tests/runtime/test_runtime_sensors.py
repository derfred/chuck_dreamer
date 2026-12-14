"""Unit tests for the M3 camera sensors.

``SimCameraSensor`` is tested against a real headless ``MujocoBackend`` (skipped
when MuJoCo is absent); ``WebcamSensor`` is tested with a monkeypatched
``cv2.VideoCapture`` so it needs no real camera and no OpenCV at import time.
"""

from __future__ import annotations

import logging
import sys
import time
import types

import numpy as np
import pytest

from chuck_dreamer.runtime.modalities import IMAGE
from chuck_dreamer.runtime.sensors import SimCameraSensor, WebcamSensor


# -- SimCameraSensor ----------------------------------------------------------


def test_sim_camera_renders_configured_size():
  pytest.importorskip("mujoco")
  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.mujoco_backend import MujocoBackend

  backend = MujocoBackend.from_config(load_config(), viewer=False, realtime=False)
  sensor = SimCameraSensor(backend, height=48, width=64, name="camera/front")
  assert sensor.produces == (IMAGE,)
  assert sensor.latest() is None       # nothing before start

  sensor.start()
  try:
    snap = sensor.latest()
    assert snap is not None
    img = snap[IMAGE]
    assert img.shape == (48, 64, 3)
    assert img.dtype == np.uint8
  finally:
    sensor.stop()
    backend.stop()
  assert sensor.latest() is None       # nothing after stop


def test_sim_camera_from_config_parses_render_size():
  pytest.importorskip("mujoco")
  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.mujoco_backend import MujocoBackend

  backend = MujocoBackend.from_config(load_config(), viewer=False, realtime=False)
  sensor = SimCameraSensor.from_config(
    load_config(), backend=backend, render_size="32x40", name="camera/front")
  sensor.start()
  try:
    assert sensor.latest()[IMAGE].shape == (32, 40, 3)
  finally:
    sensor.stop()
    backend.stop()


def test_sim_camera_rejects_non_mujoco_backend():
  class _Bare:
    pass

  with pytest.raises(TypeError):
    SimCameraSensor(_Bare())


# -- WebcamSensor -------------------------------------------------------------


class _FakeCapture:
  """Stand-in for ``cv2.VideoCapture``; class attributes steer one test's device."""

  opened = True
  native_hw: tuple[int, int] | None = None    # (H, W) the device forces, if any
  frames_ok = True
  instances: list["_FakeCapture"] = []

  def __init__(self, device):
    self.device = device
    self.released = False
    self.props: dict[int, float] = {}
    type(self).instances.append(self)

  def isOpened(self):  # noqa: N802
    return type(self).opened

  def set(self, prop, value):
    self.props[prop] = value
    return True

  def get(self, prop):
    native = type(self).native_hw
    if native is not None and prop == _CAP_H:
      return float(native[0])
    if native is not None and prop == _CAP_W:
      return float(native[1])
    return float(self.props.get(prop, 0.0))

  def read(self):
    if not type(self).frames_ok:
      return False, None
    # BGR frame; the sensor converts to RGB.
    return True, np.full((4, 4, 3), [10, 20, 30], dtype=np.uint8)

  def release(self):
    self.released = True


_CAP_W, _CAP_H, _CAP_FPS, _CAP_FOURCC = 3, 4, 5, 6


@pytest.fixture
def fake_cv2(monkeypatch):
  capture = type("_Capture", (_FakeCapture,), {"instances": []})
  fake = types.ModuleType("cv2")
  fake.VideoCapture = capture
  fake.CAP_PROP_FRAME_WIDTH = _CAP_W
  fake.CAP_PROP_FRAME_HEIGHT = _CAP_H
  fake.CAP_PROP_FPS = _CAP_FPS
  fake.CAP_PROP_FOURCC = _CAP_FOURCC
  fake.COLOR_BGR2RGB = 4
  fake.VideoWriter_fourcc = lambda *c: sum(ord(ch) << (8 * i) for i, ch in enumerate(c))

  def cvtColor(frame, code):  # noqa: N802
    return frame[..., ::-1].copy()   # BGR -> RGB

  fake.cvtColor = cvtColor
  monkeypatch.setitem(sys.modules, "cv2", fake)
  return capture


def _wait_for(pred, timeout=2.0):
  end = time.monotonic() + timeout
  while time.monotonic() < end:
    if pred():
      return True
    time.sleep(0.005)
  return False


def test_webcam_latest_non_blocking_and_converts_bgr(fake_cv2):
  sensor = WebcamSensor(device=0, height=4, width=4, poll_rate_hz=200.0)
  assert sensor.latest() is None       # before first frame
  sensor.start()
  try:
    assert _wait_for(lambda: sensor.latest() is not None)
    img = sensor.latest()[IMAGE]
    assert img.shape == (4, 4, 3)
    # BGR [10,20,30] -> RGB [30,20,10]
    np.testing.assert_array_equal(img[0, 0], [30, 20, 10])
  finally:
    sensor.stop()
  assert sensor.latest() is None       # nothing after stop
  assert fake_cv2.instances[0].released


@pytest.mark.parametrize("device, expected", [
  (2, 2),
  ("2", 2),
  ("/dev/v4l/by-id/usb-cam-video-index0", "/dev/v4l/by-id/usb-cam-video-index0"),
])
def test_webcam_opens_index_or_path(fake_cv2, device, expected):
  sensor = WebcamSensor(device=device, height=4, width=4)
  sensor.start()
  sensor.stop()
  assert fake_cv2.instances[0].device == expected


def test_webcam_start_raises_when_device_cannot_open(fake_cv2):
  fake_cv2.opened = False
  sensor = WebcamSensor(device="/dev/video9", height=4, width=4)
  with pytest.raises(RuntimeError, match="/dev/video9"):
    sensor.start()
  assert fake_cv2.instances[0].released
  assert not sensor.running


def test_webcam_applies_fps_and_fourcc(fake_cv2):
  sensor = WebcamSensor(device=0, height=4, width=4, fps=15, fourcc="MJPG")
  sensor.start()
  sensor.stop()
  props = fake_cv2.instances[0].props
  assert props[_CAP_FPS] == 15
  assert props[_CAP_FOURCC] == sum(ord(ch) << (8 * i) for i, ch in enumerate("MJPG"))


def test_webcam_rejects_bad_fourcc():
  with pytest.raises(ValueError):
    WebcamSensor(fourcc="MJPEG")


def test_webcam_warns_when_device_ignores_requested_size(fake_cv2, caplog):
  fake_cv2.native_hw = (720, 1280)
  sensor = WebcamSensor(device=0, height=480, width=640)
  with caplog.at_level(logging.INFO, logger="chuck_dreamer.runtime.sensors"):
    sensor.start()
    sensor.stop()
  assert "1280x720" in caplog.text
  assert any(r.levelno == logging.WARNING and "not the requested 640x480" in r.getMessage()
             for r in caplog.records)


def test_webcam_drops_held_frame_when_reads_fail(fake_cv2, caplog):
  sensor = WebcamSensor(device=0, height=4, width=4, poll_rate_hz=200.0, stale_after_s=0.05)
  sensor.start()
  try:
    assert _wait_for(lambda: sensor.latest() is not None)
    with caplog.at_level(logging.INFO, logger="chuck_dreamer.runtime.sensors"):
      fake_cv2.frames_ok = False           # camera stops delivering
      assert _wait_for(lambda: sensor.latest() is None)
      assert "no frame for" in caplog.text
      fake_cv2.frames_ok = True            # and comes back
      assert _wait_for(lambda: sensor.latest() is not None)
      assert _wait_for(lambda: "recovered" in caplog.text)
  finally:
    sensor.stop()


def test_webcam_from_config_parses_render_size(fake_cv2):
  sensor = WebcamSensor.from_config(None, device="1", render_size="720x1280", fps=30)
  sensor.start()
  sensor.stop()
  props = fake_cv2.instances[0].props
  assert (props[_CAP_H], props[_CAP_W]) == (720, 1280)
  assert fake_cv2.instances[0].device == 1
