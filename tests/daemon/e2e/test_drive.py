"""The project's own policies on the daemon's arm, through ``main.py drive``."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from chuck_dreamer.sim_camera import SimCamera, bar

from ..chuckd import wait_until
from .test_recordings import Recording

SOURCES = "chuck_dreamer.policies.sources"
EYES    = f"{__package__}.eyes"
FIND    = "policies.perception={bar: {target: '" + EYES + ":BarFinder'}}"


def poses(*q) -> str:
  return "policies.policy.params.poses=" + str([[float(x) for x in p] for p in q])


def test_go_to_pose_gets_there(rig):
  goal = rig.pose(pan=0.5, elbow=-0.4, jaw=0.3)
  rig.drive("--policy", f"{SOURCES}:GoToPose", "--duration", "2.5", "--no-log", options=[
    f"policies.policy.params.q_goal={[float(x) for x in goal]}", "policies.policy.params.duration_s=1.0"]).ends()
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, goal, atol=2 * rig.within)


def test_a_sine_goes_both_ways_until_ctrl_c(rig):
  sine = rig.drive("--policy", f"{SOURCES}:SineSweep", "--rate", "20", "--no-log", options=[
    "policies.policy.params.amplitude=[0.3,0,0,0,0,0]", "policies.policy.params.freq_hz=0.5"])
  pan = lambda: rig.watch.trace().q[:, 0] - rig.home[0]    # noqa: E731
  wait_until(lambda: pan().max() > 0.2 and pan().min() < -0.2, "both ends of the sine", 20)
  sine.interrupt()
  sine.ends()
  rig.watch.wait_for_rest()
  assert rig.operator.status()["session"] is None


def test_a_pose_sequence_ends_by_itself_back_at_the_start(rig):
  first, second = rig.pose(pan=0.4), rig.pose(roll=-0.5)
  rig.drive("--policy", f"{SOURCES}:PoseSequence", "--no-log", options=[
    poses(first, second), "policies.policy.params.relative=false",
    "policies.policy.params.move_s=1.0", "policies.policy.params.hold_s=0.6"]).ends()
  q = rig.watch.trace().q
  for goal in (first, second):
    assert np.abs(q - goal).max(axis=1).min() < 0.02
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, rig.home, atol=2 * rig.within)


@pytest.mark.parametrize("cartesian", [False, True])
def test_a_figure_eight_is_the_same_by_the_ik_of_either_side(rig, cartesian):
  """The policy solves for the joints itself, or leaves that to the daemon."""
  center = np.array([0.24, 0.0, 0.14])
  rig.drive("--policy", f"{SOURCES}:FigureEight", "--rate", "25", "--duration", "9", "--no-log", options=[
    f"policies.policy.params.cartesian={str(cartesian).lower()}", f"policies.policy.params.center={center.tolist()}",
    "policies.policy.params.width_m=0.08", "policies.policy.params.height_m=0.04", "policies.policy.params.period_s=4"]).ends()
  trace = rig.watch.trace()
  ended = max(s.at for s in trace.seen if s.session is not None)
  tips  = trace.tips()[(trace.at > ended - 4) & (trace.at < ended)] - center
  assert np.abs(tips[:, 0]).max() < 6e-3                              # stays in its plane
  np.testing.assert_allclose(np.abs(tips[:, 1:]).max(axis=0), [0.04, 0.02], atol=6e-3)
  a = np.linspace(0, 2 * np.pi, 400)
  curve = np.stack([0.04 * np.sin(a), 0.02 * np.sin(2 * a)], axis=1)
  off   = np.linalg.norm(tips[:, None, 1:] - curve[None], axis=2).min(axis=1)
  assert off.max() < 6e-3


def test_the_jaw_stays_where_a_cartesian_policy_sent_it(rig):
  rig.drive("--policy", f"{EYES}:Grasp", "--duration", "2.5", "--no-log", options=["policies.policy.params.jaw=0.4"]).ends()
  assert rig.watch.wait_for_rest().q[5] == pytest.approx(0.4, abs=0.02)


def test_a_config_file_says_what_to_run_and_the_recording_keeps_it(rig, tmp_path):
  config = tmp_path / "wave.yaml"
  config.write_text(f"""
daemon: {{safety_profile: careful}}
policies:
  duration_s: 1.0
  logging: {{prefix: wave}}
  policy: {{target: "{SOURCES}:SineSweep", params: {{amplitude: 0.1}}}}
""")
  rig.drive(config=config).ends()
  directory = rig.chuckd.file.parent / "recordings"
  file,     = wait_until(lambda: list(directory.glob("wave-*.rrd")), "the recording")
  assert rig.operator.status()["last_session"]["id"] == 1
  assert len(Recording(file).values("policy/action_q")) >= 5


def test_a_policy_acts_on_what_perception_finds(make_rig, tmp_path):
  camera = SimCamera(tmp_path / "camera")
  shown  = {"at": 1.0}
  stop   = threading.Event()

  def film() -> None:
    while not stop.wait(1 / 30):
      if shown["at"] is not None:
        camera.send(bar(64, 48, shown["at"]))
  thread = threading.Thread(target=film)
  thread.start()
  try:
    rig = make_rig(cameras={"front": {"driver": "socket", "device": str(camera.device), "width": 64, "height": 48,
                                      "stale_after_s": 0.3}})
    looking = rig.drive("--policy", f"{EYES}:LookAtBar", options=[
      FIND, "policies.required_modalities=[bar]", "policies.logging.prefix=look"])
    pan = lambda: rig.watch.now.q[0] - rig.home[0]    # noqa: E731
    wait_until(lambda: pan() > 0.4, "the arm to turn to the bar", 20)
    shown["at"] = 0.0
    wait_until(lambda: pan() < -0.4, "the arm to follow the bar", 20)
    shown["at"] = None                               # without images the arm stays
    time.sleep(1.0)
    rig.watch.assert_stays()
    assert looking.process.poll() is None
    shown["at"] = 1.0
    wait_until(lambda: pan() > 0.4, "the arm to go on", 20)
    looking.interrupt()
    assert "waiting for image" in looking.ends()
    file, = (rig.chuckd.file.parent / "recordings").glob("look-*.rrd")
    assert np.ptp(Recording(file).values("metrics/bar")) > 1.8
  finally:
    stop.set()
    thread.join()
    camera.close()


@pytest.mark.parametrize("args, options, said", [
  (["--policy", f"{EYES}:LookAtBar"], [FIND], "an image is needed"),
  (["--policy", f"{EYES}:LookAtBar"], ["policies.required_modalities=[bar]"], "bar"),
  (["--camera", "side"], [], "no camera/side"),
  (["--safety", "reckless"], [], "reckless"),
  (["--policy", f"{EYES}:Mislabelled"], [], "cartesian/arm"),
  (["--policy", f"{EYES}:Nobody"], [], "Nobody"),
  (["--socket", "/nowhere/chuckd.sock"], [], "no daemon on /nowhere"),
])
def test_what_cannot_work_is_refused_with_a_reason(rig, args, options, said):
  assert said in rig.drive(*args, "--no-log", options=options).ends(1)
  rig.assert_never_moved(rig.home)


def test_a_policy_that_is_too_slow_is_told(rig):
  assert "too slow" in rig.drive("--policy", f"{EYES}:Slow", "--duration", "3", "--no-log").ends()
  rig.assert_never_moved(rig.home)


def test_an_estop_ends_the_policy_with_the_reason(rig):
  sine = rig.drive("--policy", f"{SOURCES}:SineSweep", "--no-log")
  rig.watch.wait_for_motion()
  rig.operator.estop("hand in the way")
  assert "hand in the way" in sine.ends(1)
