"""Policy scripts on the daemon's arm: the examples, and what ``run`` does."""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest

from chuck_dreamer.sim_camera import SimCamera, bar

from ..chuckd import ROOT, wait_until
from .test_recordings import Recording

EXAMPLES = ROOT / "examples"
LOOK     = "run(LookAtBar(), name='look', perception=[BarFinder()])"
#: Goes to the middle of the box, or not at all.
SETTLE   = """
with Survey() as survey:
  box = survey.profile.workspace
  if box is None:
    raise Unsupported(f"not without a box, and {survey.profile.name} has none")
  survey.prefer("camera/front")
  survey.run(Settler((box.lower + box.upper) / 2, jaw=survey.robot.arm.upper[-1] / 2))
"""


def numbers(q) -> list[float]:
  return [float(x) for x in q]


def test_go_to_pose_gets_there(rig):
  goal = rig.pose(pan=0.5, elbow=-0.4, jaw=0.3)
  rig.drive(f"run(GoToPose({numbers(goal)}, duration_s=1.0))", "--duration", "2.5", "--no-log").ends()
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, goal, atol=2 * rig.within)


def test_a_sine_goes_both_ways_until_ctrl_c(rig):
  sine = rig.drive("run(SineSweep([0.3, 0, 0, 0, 0, 0], freq_hz=0.5))", "--rate", "20", "--no-log")
  pan = lambda: rig.watch.trace().q[:, 0] - rig.home[0]    # noqa: E731
  wait_until(lambda: pan().max() > 0.2 and pan().min() < -0.2, "both ends of the sine", 20)
  sine.interrupt()
  sine.ends()
  rig.watch.wait_for_rest()
  assert rig.operator.status()["session"] is None


def test_a_pose_sequence_ends_by_itself_back_at_the_start(rig, tmp_path):
  first, second = rig.pose(pan=0.4), rig.pose(roll=-0.5)
  file = tmp_path / "poses.json"
  file.write_text(json.dumps([numbers(first), numbers(second)]))
  rig.drive(EXAMPLES / "poses.py", str(file), "--move", "1.0", "--hold", "0.6", "--no-log").ends()
  q = rig.watch.trace().q
  for goal in (first, second):
    assert np.abs(q - goal).max(axis=1).min() < 0.02
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, rig.home, atol=2 * rig.within)


@pytest.mark.parametrize("example, args", [
  ("figure_eight", []), ("sine_sweep", []), ("go_to_pose", ["0.3", "-0.4", "0.7", "0.8", "0", "0.3"])])
def test_the_examples_move_the_arm(rig, example, args):
  rig.drive(EXAMPLES / f"{example}.py", *args, "--duration", "2", "--no-log").ends()
  assert np.ptp(rig.watch.trace().q, axis=0).max() > 0.05


@pytest.mark.parametrize("cartesian", [False, True])
def test_a_figure_eight_is_the_same_by_the_ik_of_either_side(rig, cartesian):
  """The policy solves for the joints itself, or leaves that to the daemon."""
  center = np.array([0.24, 0.0, 0.14])
  rig.drive(f"run(FigureEight(cartesian={cartesian}, center={center.tolist()}, width_m=0.08, height_m=0.04, period_s=4))",
            "--rate", "25", "--duration", "9", "--no-log").ends()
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
  rig.drive("run(Grasp(jaw=0.4))", "--duration", "2.5", "--no-log").ends()
  assert rig.watch.wait_for_rest().q[5] == pytest.approx(0.4, abs=0.02)


def test_a_policy_sets_itself_up_for_the_robot(rig):
  rig.drive(SETTLE, "--duration", "3", "--no-log").ends()
  q = rig.watch.wait_for_rest().q
  np.testing.assert_allclose(rig.watch.trace().tips()[-1], [0.3, 0.0, 0.16], atol=5e-3)
  assert q[5] == pytest.approx(rig.upper[5] / 2, abs=0.02)


def test_a_dry_run_says_what_was_found_and_moves_nothing(rig):
  said = rig.drive(SETTLE, "--dry-run").ends()
  assert "action space:   cartesian/arm" in said and "missing:        camera/front: the daemon has no camera/front" in said
  rig.assert_never_moved(rig.home)


def test_a_policy_goes_on_without_what_it_only_prefers(rig):
  script = "with Survey() as survey:\n  assert survey.prefer('camera/front') is None\n  survey.run(Glance())"
  assert "sees False" in rig.drive(script, "--duration", "1", "--no-log").ends()


def test_the_recording_keeps_the_script_and_its_options(rig):
  code = "run(SineSweep(0.1), name='wave', safety='careful', duration_s=30)"
  rig.drive(code, "--duration", "1").ends()              # the command line wins
  directory = rig.chuckd.file.parent / "recordings"
  file,     = wait_until(lambda: list(directory.glob("wave-*.rrd")), "the recording")
  assert rig.operator.status()["last_session"]["id"] == 1
  recording = Recording(file)
  assert len(recording.values("policy/action_q")) >= 5
  assert code in recording.text("metadata/script")[0]
  assert "--duration 1" in recording.text("metadata/command")[0]


def test_the_recording_has_what_a_policy_says_about_itself(rig):
  said = rig.drive("run(Talker(), name='talk', metadata={'checkpoint': 7})").ends(1)
  assert said.count("cannot record junk") == 1 and "lost the thread" in said
  time.sleep(0.5)                                  # the arm comes to rest, and the file is written
  file, = (rig.chuckd.file.parent / "recordings").glob("talk-*.rrd")
  r     = Recording(file)
  assert r.text("metadata/checkpoint") == ["7"]
  assert set(r.values("metrics/plan/cost").ravel()) == {2.5} and set(r.text("metrics/phase")) == {"approach"}
  np.testing.assert_array_equal(r.values("metrics/counts")[0], [0, 1, 2])
  assert "metrics/junk" not in r.rows
  # At the time of the observation, not when it came.
  n = len(r.rows["metrics/t"])
  assert n >= 4
  np.testing.assert_allclose(np.sort(r.times("metrics/t")), np.sort(r.times("obs/joints"))[:n], atol=1e-6)
  log = r.text("policy/log")
  assert any("cannot record junk" in line for line in log)
  assert "talker: half way" in log and "RuntimeError: lost the thread" in log[-1]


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
    looking = rig.drive(LOOK)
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
    assert "waiting for camera/front" in looking.ends()
    file, = (rig.chuckd.file.parent / "recordings").glob("look-*.rrd")
    assert np.ptp(Recording(file).values("metrics/bar")) > 1.8
  finally:
    stop.set()
    thread.join()
    camera.close()


@pytest.mark.parametrize("script, args, said", [
  (LOOK, [], "bar is needed, but bar_finder makes it from image, but the daemon has no camera"),
  ("run(LookAtBar())", [], "bar is needed, but the daemon has no bar"),
  ("run(SineSweep())", ["--require", "camera/wrist|tip/world"], "one of camera/wrist, tip/world is needed"),
  ("run(SineSweep())", ["--action-space", "cartesian/world"], "cannot act in cartesian/world"),
  ("run(Grasp(jaw=0.4))", ["--action-space", "joints"], "acts in cartesian/arm, but joints"),
  ("run(SineSweep())", ["--camera", "side"], "no camera/side"),
  ("run(SineSweep())", ["--safety", "reckless"], "reckless"),
  ("run(SineSweep(), safety='reckless')", [], "reckless"),
  ("run(Mislabelled())", [], "cartesian/arm"),
  (SETTLE, ["--safety", "unboxed"], "unboxed has none"),
  (SETTLE, ["--require", "camera/front"], "camera/front is needed, but the daemon has no camera/front"),
  ("run(SineSweep())", ["--socket", "/nowhere/chuckd.sock"], "no daemon on /nowhere"),
])
def test_what_cannot_work_is_refused_with_a_reason(rig, script, args, said):
  assert said in rig.drive(script, "--no-log", *args).ends(1)
  rig.assert_never_moved(rig.home)


def test_a_policy_that_is_too_slow_is_told(rig):
  assert "too slow" in rig.drive("run(Slow())", "--duration", "3", "--no-log").ends()
  rig.assert_never_moved(rig.home)


def test_an_estop_ends_the_policy_with_the_reason(rig):
  sine = rig.drive("run(SineSweep())", "--no-log")
  rig.watch.wait_for_motion()
  rig.operator.estop("hand in the way")
  assert "hand in the way" in sine.ends(1)
