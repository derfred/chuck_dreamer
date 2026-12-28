"""What policies see through the daemon's cameras, and what happens when they are lost."""

from __future__ import annotations

import subprocess
import threading
import time

import cv2
import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError
from chuck_dreamer.sim_camera import SimCamera, bar

from ..chuckd import Chuckd, wait_until
from ..sim_arm import SimArm

WIDTH, HEIGHT = 64, 48
FRONT         = "camera/front"
STALE_AFTER_S = 0.3


@pytest.fixture
def driver() -> str:
  return "fake"                      # the arm has no part in this


class Scene:
  """What the camera looks at: the same image, 30 times a second."""

  def __init__(self, device, image: np.ndarray) -> None:
    self.camera = SimCamera(device)
    self.image  = image
    #: How to put the image on the wire; for instance as a JPEG.
    self.encode = None
    self.age_s  = 0.0
    self.frozen = False
    self._stop  = threading.Event()
    self._thread = threading.Thread(target=self._run)
    self._thread.start()

  def _run(self) -> None:
    while not self._stop.wait(1 / 30):
      if self.frozen:
        continue
      image, t = self.image, time.monotonic() - self.age_s
      if self.encode is None:
        self.camera.send(image, t)
      else:
        self.camera.send_encoded(*self.encode(image), t)

  def close(self) -> None:
    if not self._stop.is_set():
      self._stop.set()
      self._thread.join()
      self.camera.close()


@pytest.fixture
def make_scene(tmp_path):
  scenes = []

  def make(image=None) -> Scene:
    scenes.append(Scene(tmp_path / "camera", bar(WIDTH, HEIGHT, 0.5) if image is None else image))
    return scenes[-1]
  yield make
  for scene in scenes:
    scene.close()


def table(device, **more):
  return {"front": {"driver": "socket", "device": str(device), "width": WIDTH, "height": HEIGHT,
                    "stale_after_s": STALE_AFTER_S, **more}}


@pytest.fixture
def scene(make_scene) -> Scene:
  return make_scene()


@pytest.fixture
def cam_rig(make_rig, scene):
  return make_rig(cameras=table(scene.camera.device, description="the table, from the front"))


def see(rig):
  return rig.operator.observe([FRONT])


# -- images ------------------------------------------------------------------------

def test_a_policy_steers_by_what_it_sees(cam_rig, scene):
  policy = cam_rig.policy("follow", camera=FRONT, reach_rad=0.3, modalities=["joints", FRONT])
  for at, pan in [(1.0, 0.3), (0.0, -0.3)]:
    scene.image = bar(WIDTH, HEIGHT, at)
    wait_until(lambda: abs(cam_rig.watch.now.q[0] - pan) < 0.03, f"the arm to pan to {pan}")
  assert policy.running
  assert all(step["accepted"] for step in policy.steps)


def test_the_daemon_tells_what_its_cameras_offer(cam_rig):
  assert cam_rig.operator.robot.cameras["front"].trouble is None
  about = cam_rig.operator.info["modalities"][FRONT]
  assert about["shape"] == [HEIGHT, WIDTH, 3] and about["dtype"] == "u8"
  assert about["rate_hz"] == 30 and about["description"] == "the table, from the front"
  image = see(cam_rig)[FRONT]
  assert image.shape == (HEIGHT, WIDTH, 3) and image.dtype == np.uint8
  # An onlooker who does not choose gets everything.
  assert FRONT in cam_rig.operator.observe().data


def jpeg(image) -> bytes:
  ok, data = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
  assert ok
  return data.tobytes()


def without_huffman_tables(data: bytes) -> bytes:
  """As many webcams send them: the decoder is expected to know the tables."""
  out = data
  while (at := out.find(b"\xff\xc4")) >= 0:
    out = out[:at] + out[at + 2 + int.from_bytes(out[at + 2:at + 4], "big"):]
  assert len(out) < len(data)
  return out


def yuyv(image) -> bytes:
  y, u, v = np.moveaxis(cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb), 2, 0)[[0, 2, 1]].astype(float)
  y       = 16 + y * 219 / 255       # to limited range
  u, v    = (128 + (c - 128) * 224 / 255 for c in (u, v))
  out     = np.empty((HEIGHT, WIDTH, 2))
  out[..., 0]    = y
  out[:, ::2, 1] = u[:, ::2]
  out[:, 1::2, 1] = v[:, ::2]
  return out.round().astype(np.uint8).tobytes()


@pytest.mark.parametrize("fourcc, encode, within", [
  ("RGB3", np.ndarray.tobytes, 0),
  ("BGR3", lambda i: i[..., ::-1].tobytes(), 0),
  ("YUYV", yuyv, 4),
  ("MJPG", jpeg, 6),
  ("MJPG", lambda i: without_huffman_tables(jpeg(i)), 6),
], ids=["RGB3", "BGR3", "YUYV", "MJPG", "MJPG without tables"])
def test_images_arrive_as_rgb_whatever_the_camera_sends(make_rig, make_scene, fourcc, encode, within):
  # Four fields of different colours: nothing can be swapped or upside down.
  image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
  image[:HEIGHT // 2, :WIDTH // 2] = (200, 40, 30)
  image[:HEIGHT // 2, WIDTH // 2:] = (30, 180, 60)
  image[HEIGHT // 2:, :WIDTH // 2] = (20, 50, 210)
  image[HEIGHT // 2:, WIDTH // 2:] = (240, 230, 220)
  scene = make_scene(image)
  scene.encode = lambda i: (fourcc, WIDTH, HEIGHT, encode(i))
  time.sleep(0.1)
  rig = make_rig(cameras=table(scene.camera.device))
  wrong = np.abs(see(rig)[FRONT].astype(int) - image).max(axis=2)
  # Compression blurs the border between two fields.
  middle = np.ix_(np.abs(np.arange(HEIGHT) - HEIGHT // 2) > 8, np.abs(np.arange(WIDTH) - WIDTH // 2) > 8)
  assert wrong[middle].max() <= within


def test_the_age_of_an_image_counts_from_when_it_was_taken(cam_rig, scene):
  assert see(cam_rig).age_s[FRONT] < 0.1
  scene.age_s = 0.2
  time.sleep(0.1)
  assert 0.2 <= see(cam_rig).age_s[FRONT] < 0.3


# -- cameras that fail ---------------------------------------------------------------

@pytest.mark.parametrize("failure", ["frozen", "gone"])
def test_a_policy_is_told_when_it_cannot_see(cam_rig, scene, make_scene, failure):
  """It gets no old image for a new one, and the arm is not affected."""
  scene.image = bar(WIDTH, HEIGHT, 1.0)
  policy = cam_rig.policy("follow", camera=FRONT, reach_rad=0.3, modalities=["joints", FRONT])
  policy.wait_for_steps(3)
  if failure == "frozen":
    scene.frozen = True
  else:
    scene.close()
  failed = time.monotonic()
  wait_until(lambda: policy.steps[-1]["missing"] == [FRONT], "the policy to miss its image")
  assert time.monotonic() - failed < STALE_AFTER_S + 0.3
  camera = wait_until(lambda: (c := cam_rig.operator.status()["cameras"][FRONT])["trouble"] and c, "a reason")
  assert camera["age_s"] > STALE_AFTER_S
  with cam_rig.chuckd.connect() as newcomer:
    assert newcomer.robot.cameras["front"].trouble
  with pytest.raises(DaemonError, match="no image"):
    cam_rig.operator.session("late", rate_hz=10, modalities=["joints", FRONT])

  if failure == "frozen":
    scene.frozen = False
  else:
    scene = make_scene()
  scene.image = bar(WIDTH, HEIGHT, 0.0)
  wait_until(lambda: cam_rig.watch.now.q[0] < -0.25, "the arm to follow what the policy sees again")
  assert policy.running and cam_rig.operator.status()["cameras"][FRONT]["trouble"] is None
  cam_rig.assert_no_faults()


def test_a_policy_that_needs_no_camera_works_without_it(cam_rig, scene):
  scene.close()
  wait_until(lambda: see(cam_rig).missing == (FRONT,), "the image to go")
  assert cam_rig.policy("reach", goals=[cam_rig.pose(pan=0.2)]).wait() == 0
  blind = cam_rig.policy("reach", goals=[cam_rig.home], modalities=["joints", FRONT])
  assert blind.wait() == 3
  assert blind.ended["code"] == "modality_unavailable"


def test_damaged_frames_are_left_out(cam_rig, scene):
  scene.encode = lambda i: ("MJPG", WIDTH, HEIGHT, jpeg(i)[:200])
  wait_until(lambda: see(cam_rig).missing == (FRONT,), "the last good image to age")
  assert "JPEG" in cam_rig.operator.status()["cameras"][FRONT]["trouble"]
  scene.encode = None
  wait_until(lambda: FRONT in see(cam_rig).data, "good images")


def test_a_camera_may_take_a_while_to_deliver_its_first_image(make_rig, scene):
  """Longer than one that is running may be quiet."""
  scene.frozen = True
  thaw = threading.Timer(2.0, lambda: setattr(scene, "frozen", False))
  thaw.start()
  try:
    rig = make_rig(cameras=table(scene.camera.device))
    assert FRONT in see(rig).data
  finally:
    thaw.join()


# -- cameras to be refused -------------------------------------------------------------

@pytest.mark.parametrize("case, said", [
  ("not there", "No such file"), ("another size", f"{WIDTH}x{HEIGHT}, not 640x480")])
def test_a_wrong_camera_is_refused_before_the_arm_is_touched(binary, tmp_path, scene, case, said):
  cameras = {"not there": table(tmp_path / "nothing"),
             "another size": table(scene.camera.device, width=640, height=480)}[case]
  arm = SimArm(tmp_path, [0.0, -0.5, 0.8, 0.8, 0.0, 0.3], (-0.174, 1.75))
  try:
    chuckd = Chuckd(binary, tmp_path, {"arm": arm.config(), "cameras": cameras})
    run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=20)
    assert run.returncode == 1
    assert FRONT in run.stderr and said in run.stderr, run.stderr
    assert arm.state()["torque"] == [0] * 6
  finally:
    arm.close()


# -- the control loop --------------------------------------------------------------------

def test_large_images_do_not_slow_the_control_loop(make_rig, make_scene):
  scene = make_scene(np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8))
  rig   = make_rig(cameras=table(scene.camera.device, width=1920, height=1080))
  stop  = threading.Event()
  seen  = [0] * 3

  def look(i: int) -> None:
    with rig.chuckd.connect() as daemon:
      while not stop.wait(1 / 30):
        seen[i] += daemon.observe([FRONT])[FRONT].shape == (1080, 1920, 3)

  onlookers = [threading.Thread(target=look, args=(i,)) for i in range(len(seen))]
  for thread in onlookers:
    thread.start()
  try:
    t0, before = time.monotonic(), rig.operator.status()["ticks"]
    assert rig.policy("reach", rate_hz=50, goals=[rig.pose(pan=0.5), rig.home]).wait() == 0
    ticks = (rig.operator.status()["ticks"] - before) / (time.monotonic() - t0)
  finally:
    stop.set()
    for thread in onlookers:
      thread.join()
  assert min(seen) > 10
  assert ticks == pytest.approx(50, rel=0.05)
  rig.assert_no_faults()
