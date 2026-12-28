"""The arm's cameras as live streams: the `video.arm` config, and how video
routes the live commands and states of several streams.

No GStreamer: nothing here starts a pipeline.
"""

from __future__ import annotations

import pytest
from fessel_schemas import LiveActivate, LiveDeactivate, LiveStateValue
from fessel_shared import topics

from video.arm_cameras import arm_cameras_from_config
from video.main import VideoApp

ARM = {
  "base_url": "http://192.168.1.40:8080",
  "cameras": {"front": {}, "wrist": {"label": "Gripper"}},
}


class FakeMqtt:
  def __init__(self) -> None:
    self.published: list[tuple[str, dict, int, bool]] = []

  def publish(self, topic, payload, qos=0, retain=False):
    self.published.append((topic, payload, qos, retain))


class FakeStateMachine:
  def __init__(self) -> None:
    self.asked: list[str] = []

  def request_activate(self) -> None:
    self.asked.append("activate")

  def request_deactivate(self) -> None:
    self.asked.append("deactivate")


def _app(tmp_path, **more) -> VideoApp:
  config = {
    "storage": {"ssd_path": str(tmp_path)},
    "whip": {"endpoint": "http://webui:8001/whip/ingest"},
    "camera": {"allow_software_encoder": True},
    **more,
  }
  app = VideoApp(config)
  app._mqtt = FakeMqtt()
  return app


# --- config -------------------------------------------------------------------


def test_without_an_arm_section_there_are_no_arm_cameras():
  assert arm_cameras_from_config(None).cameras == ()
  assert arm_cameras_from_config({"base_url": "http://x"}).cameras == ()


def test_each_arm_camera_is_a_stream_from_chuckd():
  arm = arm_cameras_from_config(ARM)
  front, wrist = arm.cameras
  assert (front.stream, front.camera, front.label) == ("arm-front", "front", "Arm: front")
  assert front.url == "http://192.168.1.40:8080/ui/camera/front/stream"
  assert (wrist.stream, wrist.label) == ("arm-wrist", "Gripper")
  # The live profile of the arm's cameras, not the Pi's.
  assert (arm.resolution, arm.fps, arm.bitrate_bps) == ("640x480", 10, 800_000)


@pytest.mark.parametrize(
  ("arm", "said"),
  [
    ({"cameras": {"front": {}}}, "base_url"),
    ({"base_url": "jetson:8080", "cameras": {"front": {}}}, "base_url"),
    ({"base_url": "http://x", "cameras": ["front"]}, "cameras"),
    ({"base_url": "http://x", "cameras": {"Front Cam": {}}}, "camera name"),
    ({"base_url": "http://x", "cameras": {"front": "big"}}, "mapping"),
    ({"base_url": "http://x", "cameras": {"front": {}}, "fps": 0}, "fps"),
    ({"base_url": "http://x", "cameras": {"front": {}}, "resolution": "large"}, "resolution"),
  ],
)
def test_an_arm_section_that_cannot_work_is_refused(arm, said):
  with pytest.raises(ValueError, match=said):
    arm_cameras_from_config(arm)
  with pytest.raises(ValueError, match=said):
    VideoApp.validate_config({"arm": arm})


# --- the video process --------------------------------------------------------


def test_video_tells_which_streams_there_are(tmp_path):
  app = _app(tmp_path, arm=ARM)
  assert sorted(app._live) == ["arm-front", "arm-wrist", "pi"]
  app._publish_capabilities()
  topic, caps, _qos, retain = app._mqtt.published[-1]
  assert (topic, retain) == (topics.CAPABILITIES, True)
  assert caps["live_streams"] == {
    "pi": {"label": "Pi camera", "state": None},
    "arm-front": {"label": "Arm: front", "state": None},
    "arm-wrist": {"label": "Gripper", "state": None},
  }


def test_a_bad_arm_section_leaves_the_pi_camera(tmp_path):
  app = _app(tmp_path, arm={"cameras": {"front": {}}})
  assert list(app._live) == ["pi"]


def test_the_live_commands_reach_their_stream(tmp_path):
  app = _app(tmp_path, arm=ARM)
  app._live = {name: FakeStateMachine() for name in app._live}
  app._on_activate("t", LiveActivate(stream="arm-front"))
  app._on_activate("t", LiveActivate())  # from before there were several: the Pi's
  app._on_deactivate("t", LiveDeactivate(stream="arm-front"))
  app._on_activate("t", LiveActivate(stream="arm-elsewhere"))  # ignored
  assert {name: sm.asked for name, sm in app._live.items()} == {
    "pi": ["activate"],
    "arm-front": ["activate", "deactivate"],
    "arm-wrist": [],
  }


def test_each_stream_retains_its_state_on_its_topic(tmp_path):
  app = _app(tmp_path, arm=ARM)
  app._publish_live_state("pi", LiveStateValue.running)
  app._publish_live_state("arm-front", LiveStateValue.starting)
  (pi_topic, pi, _, pi_retained), (arm_topic, arm, _, arm_retained) = app._mqtt.published
  assert (pi_topic, pi["stream"], pi["state"], pi_retained) == (
    topics.STATE_LIVE,
    "pi",
    "running",
    True,
  )
  assert (arm_topic, arm["stream"], arm["state"], arm_retained) == (
    "arm/video/state/live/arm-front",
    "arm-front",
    "starting",
    True,
  )


def test_an_arm_stream_sends_to_its_own_whip_endpoint(tmp_path, monkeypatch):
  launches = []
  monkeypatch.setattr(
    "video.main.GstArmCameraPipeline", lambda **kw: launches.append(kw) or object()
  )
  app = _app(tmp_path, arm=ARM)
  app._live["arm-front"]._make_pipeline()
  (made,) = launches
  assert made["stream"] == "arm-front"
  assert 'location="http://192.168.1.40:8080/ui/camera/front/stream"' in made["launch"]
  assert 'whip-endpoint="http://webui:8001/whip/ingest?stream=arm-front"' in made["launch"]
