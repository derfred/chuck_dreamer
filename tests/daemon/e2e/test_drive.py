"""The project's own policies on the daemon's arm, through ``main.py drive``."""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from chuck_dreamer.sim_camera import SimCamera, bar

from ..chuckd import ROOT, wait_until
from .test_recordings import Recording

SOURCES = "chuck_dreamer.runtime.sources"
EYES    = f"{__package__}.eyes"
FIND    = "runtime.perception={bar: {target: '" + EYES + ":BarFinder'}}"


class Driving:
  """``main.py drive`` in a process of its own."""

  def __init__(self, rig, *args, options=(), config=None) -> None:
    before   = [] if config is None else ["-c", str(config)]
    settings = [a for o in options for a in ("-o", o)]
    # A shell that runs the tests in the background has them ignore Ctrl-C, and
    # a child inherits that, but not a handler.
    before_us = signal.signal(signal.SIGINT, signal.default_int_handler)
    self.process = subprocess.Popen(
      [sys.executable, "main.py", *before, "drive", "--socket", str(rig.chuckd.sock), *args, *settings],
      cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    signal.signal(signal.SIGINT, before_us)

  def ends(self, code: int = 0) -> str:
    """What it said, once it has ended with this exit code."""
    said, _ = self.process.communicate(timeout=30)
    assert self.process.returncode == code, said
    return said


@pytest.fixture
def drive(rig):
  running = []

  def start(*args, on=rig, **more) -> Driving:
    running.append(Driving(on, *args, **more))
    return running[-1]
  yield start
  for d in running:
    d.process.kill()
    d.process.communicate()


def poses(*q) -> str:
  return "runtime.policy.params.poses=" + str([[float(x) for x in p] for p in q])


def test_go_to_pose_gets_there(rig, drive):
  goal = rig.pose(pan=0.5, elbow=-0.4, jaw=0.3)
  drive("--policy", f"{SOURCES}:GoToPose", "--duration", "2.5", "--no-log", options=[
    f"runtime.policy.params.q_goal={[float(x) for x in goal]}", "runtime.policy.params.duration_s=1.0"]).ends()
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, goal, atol=2 * rig.within)


def test_a_sine_goes_both_ways_until_ctrl_c(rig, drive):
  sine = drive("--policy", f"{SOURCES}:SineSweep", "--rate", "20", "--no-log", options=[
    "runtime.policy.params.amplitude=[0.3,0,0,0,0,0]", "runtime.policy.params.freq_hz=0.5"])
  pan = lambda: rig.watch.trace().q[:, 0] - rig.home[0]    # noqa: E731
  wait_until(lambda: pan().max() > 0.2 and pan().min() < -0.2, "both ends of the sine", 20)
  sine.process.send_signal(signal.SIGINT)
  sine.ends()
  rig.watch.wait_for_rest()
  assert rig.operator.status()["session"] is None


def test_a_pose_sequence_ends_by_itself_back_at_the_start(rig, drive):
  first, second = rig.pose(pan=0.4), rig.pose(roll=-0.5)
  drive("--policy", f"{SOURCES}:PoseSequence", "--no-log", options=[
    poses(first, second), "runtime.policy.params.relative=false",
    "runtime.policy.params.move_s=1.0", "runtime.policy.params.hold_s=0.6"]).ends()
  q = rig.watch.trace().q
  for goal in (first, second):
    assert np.abs(q - goal).max(axis=1).min() < 0.02
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, rig.home, atol=2 * rig.within)


@pytest.mark.parametrize("cartesian", [False, True])
def test_a_figure_eight_is_the_same_by_the_ik_of_either_side(rig, drive, cartesian):
  """The policy solves for the joints itself, or leaves that to the daemon."""
  center = np.array([0.24, 0.0, 0.14])
  drive("--policy", f"{SOURCES}:FigureEight", "--rate", "25", "--duration", "9", "--no-log", options=[
    f"runtime.policy.params.cartesian={str(cartesian).lower()}", f"runtime.policy.params.center={center.tolist()}",
    "runtime.policy.params.width_m=0.08", "runtime.policy.params.height_m=0.04", "runtime.policy.params.period_s=4"]).ends()
  trace = rig.watch.trace()
  ended = max(s.at for s in trace.seen if s.session is not None)
  tips  = trace.tips()[(trace.at > ended - 4) & (trace.at < ended)] - center
  assert np.abs(tips[:, 0]).max() < 6e-3                              # stays in its plane
  np.testing.assert_allclose(np.abs(tips[:, 1:]).max(axis=0), [0.04, 0.02], atol=6e-3)
  a = np.linspace(0, 2 * np.pi, 400)
  curve = np.stack([0.04 * np.sin(a), 0.02 * np.sin(2 * a)], axis=1)
  off   = np.linalg.norm(tips[:, None, 1:] - curve[None], axis=2).min(axis=1)
  assert off.max() < 6e-3


def test_the_jaw_stays_where_a_cartesian_policy_sent_it(rig, drive):
  drive("--policy", f"{EYES}:Grasp", "--duration", "2.5", "--no-log", options=["runtime.policy.params.jaw=0.4"]).ends()
  assert rig.watch.wait_for_rest().q[5] == pytest.approx(0.4, abs=0.02)


def test_a_config_file_says_what_to_run_and_the_recording_keeps_it(rig, drive, tmp_path):
  config = tmp_path / "wave.yaml"
  config.write_text(f"""
daemon: {{safety_profile: careful}}
runtime:
  duration_s: 1.0
  logging: {{prefix: wave}}
  policy: {{target: "{SOURCES}:SineSweep", params: {{amplitude: 0.1}}}}
""")
  drive(config=config).ends()
  directory = rig.chuckd.file.parent / "recordings"
  file,     = wait_until(lambda: list(directory.glob("wave-*.rrd")), "the recording")
  assert rig.operator.status()["last_session"]["id"] == 1
  assert len(Recording(file).values("policy/action_q")) >= 5


def test_a_policy_acts_on_what_perception_finds(make_rig, drive, tmp_path):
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
    looking = drive("--policy", f"{EYES}:LookAtBar", on=rig, options=[
      FIND, "runtime.required_modalities=[bar]", "runtime.logging.prefix=look"])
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
    looking.process.send_signal(signal.SIGINT)
    assert "waiting for image" in looking.ends()
    file, = (rig.chuckd.file.parent / "recordings").glob("look-*.rrd")
    assert np.ptp(Recording(file).values("metrics/bar")) > 1.8
  finally:
    stop.set()
    thread.join()
    camera.close()


@pytest.mark.parametrize("args, options, said", [
  (["--policy", f"{EYES}:LookAtBar"], [FIND], "an image is needed"),
  (["--policy", f"{EYES}:LookAtBar"], ["runtime.required_modalities=[bar]"], "bar"),
  (["--camera", "side"], [], "no camera/side"),
  (["--safety", "reckless"], [], "reckless"),
  (["--policy", f"{EYES}:Mislabelled"], [], "cartesian/arm"),
  (["--policy", f"{EYES}:Nobody"], [], "Nobody"),
  (["--socket", "/nowhere/chuckd.sock"], [], "no daemon on /nowhere"),
])
def test_what_cannot_work_is_refused_with_a_reason(rig, drive, args, options, said):
  assert said in drive(*args, "--no-log", options=options).ends(1)
  rig.assert_never_moved(rig.home)


def test_a_policy_that_is_too_slow_is_told(rig, drive):
  assert "too slow" in drive("--policy", f"{EYES}:Slow", "--duration", "3", "--no-log").ends()
  rig.assert_never_moved(rig.home)


def test_an_estop_ends_the_policy_with_the_reason(rig, drive):
  sine = drive("--policy", f"{SOURCES}:SineSweep", "--no-log")
  rig.watch.wait_for_motion()
  rig.operator.estop("hand in the way")
  assert "hand in the way" in sine.ends(1)
