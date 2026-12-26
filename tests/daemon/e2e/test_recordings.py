"""What is left of a session in its recording."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError
from chuck_dreamer.sim_camera import SimCamera, bar

from ..chuckd import wait_until


class Recording:
  """Everything in an ``.rrd``: per entity, its rows with their times."""

  def __init__(self, path: Path) -> None:
    from rerun.chunk import RrdReader

    self.rows: dict[str, list[dict]] = {}
    for chunk in RrdReader(str(path)).stream():
      name = str(chunk.entity_path).strip("/")
      self.rows.setdefault(name, []).extend(chunk.to_record_batch().to_pylist())

  def times(self, entity: str) -> np.ndarray:
    return np.array([_seconds(r["time"]) for r in self.rows[entity]])

  def column(self, entity: str, component: str) -> list:
    """The values of the one component whose name ends so, in the order of time."""
    rows = sorted(self.rows[entity], key=lambda r: _seconds(r["time"]) if "time" in r else 0)
    (key,) = [k for k in rows[0] if k.lower().endswith(component)]
    return [r[key] for r in rows]

  def values(self, entity: str) -> np.ndarray:
    return np.array(self.column(entity, "scalars"), float)

  def text(self, entity: str) -> list[str]:
    return [t[0] for t in self.column(entity, "text")]


def _seconds(t) -> float:
  return t.total_seconds() if hasattr(t, "total_seconds") else float(t) / 1e9


def recording_of(rig, policy) -> Recording:
  """The recording of a policy, once it is whole."""
  (session,) = policy.notes("session")
  path = Path(rig.chuckd.config["recording"]["dir"]) / f"{session['recording']}.rrd"
  time.sleep(0.5)                    # the arm comes to rest, and the file is written
  return Recording(path)


def test_a_recording_has_what_the_arm_did_and_what_the_policy_wanted(rig):
  goal   = rig.pose(pan=0.4)
  policy = rig.policy("reach", goals=[goal], recording={"prefix": "lift", "metadata": {"task": "test"}})
  wait_until(lambda: (s := rig.operator.status()["session"]) and s["recording"], "the recording to be announced")
  assert policy.wait() == 0
  assert policy.notes("session")[0]["recording"].startswith("lift-episode-2")
  r = recording_of(rig, policy)

  measured = r.values("control/q_meas")
  np.testing.assert_allclose(measured[0], rig.home, atol=rig.within)
  np.testing.assert_allclose(measured[-1], goal, atol=2 * rig.within)
  # Every tick, on a clock that began with the session.
  times = np.sort(r.times("control/q_meas"))
  assert abs(times[0]) < 0.1 and np.median(np.diff(times)) == pytest.approx(0.02, abs=0.002)
  np.testing.assert_allclose(r.values("control/ee_pos")[-1], rig.watch.trace().tips()[-1], atol=2e-3)

  steps = policy.steps
  np.testing.assert_allclose(r.values("obs/joints")[:len(steps)], [s["q"] for s in steps])
  np.testing.assert_allclose(r.values("policy/action_q"), [s["target"] for s in steps])
  assert (r.values("policy/latency_s") < 0.2).all()
  np.testing.assert_allclose(r.values("metrics/distance").ravel(),
                             [np.abs(np.subtract(s["target"], s["q"])).max() for s in steps])
  assert set(r.text("metrics/says")) == {"on my way"} and len(r.rows["metrics/mask"]) == len(steps)

  assert r.text("metadata/task") == ["test"]
  assert r.text("metadata/session_client") == ["reach"] and r.text("metadata/session_profile") == ["careful"]
  assert r.text("metadata/daemon_config") == [rig.chuckd.file.read_text()]


@pytest.mark.parametrize("end", ["killed", "e-stop"])
def test_a_recording_shows_how_it_ended(rig, end):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5), recording=True)
  rig.watch.wait_for_motion(0.2)
  if end == "killed":
    policy.kill()
  else:
    rig.operator.estop("hand in the way")
  rig.watch.wait_for_rest()
  r = recording_of(rig, policy)
  events = r.text("events")
  assert any(("lost" if end == "killed" else "hand in the way") in e for e in events), events
  modes = r.text("control/mode")
  assert modes[-1] == ("braked" if end == "killed" else "estop")
  # It does not go on for ever after that.
  assert modes.count(modes[-1]) < 25


def test_a_daemon_that_ends_leaves_a_whole_recording(rig):
  policy = rig.policy("lean", goal=rig.pose(roll=2.5), recording=True)
  rig.watch.wait_for_motion(0.2)
  assert rig.chuckd.stop() == 0
  r = recording_of(rig, policy)
  assert any("shutting down" in e for e in r.text("events"))
  assert r.text("control/mode")[-1] == "braked"


def test_recordings_do_not_overwrite_each_other(rig):
  names = []
  for _ in range(3):
    with rig.operator.session("test", rate_hz=10, recording=True) as arm:
      names.append(arm.recording)
  with rig.operator.session("test", rate_hz=10) as arm:
    assert arm.recording is None
  assert len(set(names)) == 3
  time.sleep(0.5)
  files = {p.stem for p in Path(rig.chuckd.config["recording"]["dir"]).iterdir()}
  assert files == set(names)
  with pytest.raises(DaemonError, match="prefix") as e:
    rig.operator.session("test", rate_hz=10, recording={"prefix": "../../etc/x"})
  assert e.value.code == "recording_unavailable"
  assert rig.operator.status()["session"] is None


@pytest.mark.parametrize("fourcc", ["RGB3", "MJPG"])
def test_the_images_a_policy_saw_are_recorded_once(make_rig, tmp_path, fourcc):
  camera = SimCamera(tmp_path / "camera")
  stop   = threading.Event()
  image  = bar(64, 48, 0.0)
  jpeg   = cv2.imencode(".jpg", image)[1].tobytes()

  def film() -> None:
    while not stop.wait(0.1):        # slower than the policy looks
      camera.send_encoded(fourcc, 64, 48, image.tobytes() if fourcc == "RGB3" else jpeg)
  thread = threading.Thread(target=film)
  thread.start()
  try:
    rig = make_rig(cameras={"front": {"driver": "socket", "device": str(camera.device), "width": 64, "height": 48}})
    policy = rig.policy("reach", goals=[rig.pose(pan=0.4)], modalities=["joints", "camera/front"], recording=True)
    assert policy.wait() == 0
    r = recording_of(rig, policy)
  finally:
    stop.set()
    thread.join()
    camera.close()
  seconds = policy.steps[-1]["t"]
  assert 7 * seconds < len(r.rows["camera/front"]) < 11 * seconds + 2
  # The first was taken before the session, and says so.
  assert -0.3 < r.times("camera/front").min() < 0.0
  data = np.array(r.column("camera/front", "buffer" if fourcc == "RGB3" else "blob")[0], np.uint8).ravel()
  if fourcc == "MJPG":
    assert data.tobytes() == jpeg, "kept as the camera sent it"
  else:
    np.testing.assert_array_equal(data.reshape(image.shape), image)
