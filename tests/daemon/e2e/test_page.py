"""The operator's page: what it is told, and what its buttons do. How it looks in
a browser is not tested."""

from __future__ import annotations

import http.client
import json
import time

import cv2
import numpy as np
import pytest

from chuck_dreamer.sim_camera import bar

from ..chuckd import wait_until
from .test_cameras import HEIGHT, WIDTH, make_scene, table  # noqa: F401
from .test_http import free_port
from .test_safety import ESCAPES


class Page:
  """A browser that has the page open."""

  def __init__(self) -> None:
    self.port = free_port()
    self.host = f"127.0.0.1:{self.port}"

  def ask(self, method: str, path: str, **headers: str):
    connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
    try:
      connection.request(method, path, headers=headers)
      answer = connection.getresponse()
      return answer.status, answer.getheader("Content-Type"), answer.read()
    finally:
      connection.close()

  @property
  def state(self):
    code, _, body = self.ask("GET", "/ui/state")
    assert code == 200
    return json.loads(body)

  def press(self, button: str, estop: int | None = None, origin: str | None = None):
    path = f"/ui/{button}" + ("" if estop is None else f"?estop={estop}")
    code, _, body = self.ask("POST", path, Origin=origin or f"http://{self.host}")
    return code, json.loads(body)


@pytest.fixture
def page() -> Page:
  return Page()


@pytest.fixture
def make_paged(make_rig, page):
  return lambda **more: make_rig(http={"listen": page.host}, **more)


def test_the_page_is_there_and_shows_the_arm(make_paged, page):
  rig = make_paged()
  code, kind, body = page.ask("GET", "/")
  assert code == 200 and kind.startswith("text/html") and b"STOP" in body
  # It needs nothing from elsewhere: the arm's network may have no internet.
  assert b"http://" not in body and b"https://" not in body

  seen = page.state
  np.testing.assert_allclose(seen["q"], rig.home, atol=rig.within)
  np.testing.assert_allclose(seen["tip"], rig.watch.trace().tips()[-1], atol=2e-3)
  assert seen["home"] == seen["home"] == list(rig.home)
  assert seen["box"]["upper"] == rig.profiles["careful"]["workspace"]["upper"]
  assert (seen["breached"], seen["outside_m"], seen["status"]["mode"]) == (False, 0, "braked")
  if rig.sim is not None:
    assert len(seen["temp"]) == len(seen["load"]) == len(seen["volt"]) == 6
  policy = rig.policy("reach", goals=[rig.pose(pan=0.1)])
  assert policy.wait() == 0
  wait_until(lambda: [e["name"] for e in page.state["events"]][-2:] == ["session_start", "session_end"], "both events")


def test_an_operator_stops_the_arm_releases_it_and_sends_it_back(make_paged, page):
  rig    = make_paged(arm={"home": [0.3, -0.5, 0.8, 0.8, 0.0, 0.3]}, safety={"return_velocity": 0.5})
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  assert page.state["status"]["session"]["client"] == "lean"
  assert page.press("pause")[0] == 200
  rig.watch.wait_for_rest()
  assert page.state["status"]["paused"]
  assert page.press("resume")[0] == 200
  rig.watch.wait_for_motion(0.1)
  assert page.press("stop")[0] == 200
  assert policy.wait() == 3 and "operator's page" in policy.ended["message"]

  stop = page.state["status"]["estop"]["id"]
  # Another one than the page showed, or none.
  for wrong in (None, stop + 1):
    for button in ("release", "limp", "home"):
      code, said = page.press(button, wrong)
      assert code == 409 and str(stop) in said["error"]
  assert page.press("release", stop)[0] == 200
  rig.watch.assert_stays()
  assert page.press("home")[0] == 200
  assert page.state["status"]["returning"] == "home"
  wait_until(lambda: page.state["status"]["mode"] == "braked", "the arm to get there", 20)
  seen = page.state
  np.testing.assert_allclose(seen["q"], seen["home"], atol=0.02)
  assert page.press("limp")[0] == 200 and page.state["status"]["mode"] == "limp"
  assert page.press("hold")[0] == 200 and page.state["status"]["mode"] == "braked"


def test_an_arm_outside_its_box_is_brought_back_from_the_page(make_paged, make_rig, page):
  rig  = make_paged(at=make_rig().pose(**ESCAPES["left"]), safety={"return_velocity": 0.5})
  seen = wait_until(lambda: (s := page.state)["status"]["estop"] and s, "the e-stop")
  assert seen["breached"] and seen["outside_m"] > 0
  assert page.press("rest", seen["status"]["estop"]["id"])[0] == 200
  wait_until(lambda: page.state["status"]["mode"] == "braked", "the arm to get there", 20)
  assert not page.state["breached"]
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, rig.rest, atol=2 * rig.within)


def test_other_pages_cannot_press_its_buttons(make_paged, page):
  rig = make_paged()
  for origin in ("http://example.org", "null", f"http://127.0.0.1:{page.port + 1}"):
    assert page.press("stop", origin=origin)[0] == 403
  assert page.ask("POST", "/ui/stop")[0] == 403
  assert page.ask("GET", "/ui/stop")[0] == 404
  assert page.press("dance")[0] == 404
  assert rig.operator.status()["estop"] is None


def test_it_shows_the_cameras(make_paged, make_scene, page):    # noqa: F811
  image = bar(WIDTH, HEIGHT, 0.5)
  scene = make_scene(image)
  make_paged(cameras=table(scene.camera.device))
  code, kind, body = page.ask("GET", "/ui/camera/front?123")
  assert (code, kind) == (200, "image/jpeg")
  seen = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
  assert np.abs(seen.astype(int) - image).mean() < 3
  assert page.ask("GET", "/ui/camera/back")[0] == 503
  scene.close()
  wait_until(lambda: page.state["status"]["cameras"]["camera/front"]["trouble"], "the camera to be missed")
  wait_until(lambda: page.ask("GET", "/ui/camera/front")[0] == 503, "the last image to age")


class Stream:
  """A camera's stream, as the page or fessel's Pi reads it."""

  def __init__(self, page: Page, path: str) -> None:
    self.connection = http.client.HTTPConnection("127.0.0.1", page.port, timeout=5)
    self.connection.request("GET", path)
    self.answer = self.connection.getresponse()
    self.kind = self.answer.getheader("Content-Type")

  def next(self):
    """The next image, or None if the stream has ended."""
    boundary = self.answer.readline()
    if boundary == b"--frame--\r\n":
      return None
    assert boundary == b"--frame\r\n", boundary
    headers = {}
    while (line := self.answer.readline().decode().strip()):
      name, value = line.split(":", 1)
      headers[name.lower()] = value.strip()
    assert headers["content-type"] == "image/jpeg"
    body = self.answer.read(int(headers["content-length"]))
    assert self.answer.read(2) == b"\r\n"
    return cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]

  def close(self) -> None:
    # The answer keeps the socket open, and the daemon sending.
    self.answer.close()
    self.connection.close()


def test_it_streams_the_cameras(make_paged, make_scene, page):    # noqa: F811
  scene = make_scene(bar(WIDTH, HEIGHT, 0.2))
  make_paged(cameras=table(scene.camera.device))
  stream = Stream(page, "/ui/camera/front/stream?123")
  try:
    assert (stream.answer.status, stream.kind) == (200, "multipart/x-mixed-replace; boundary=frame")
    # Longer than the patience the daemon has with a request (2 s): a stream
    # is not cut off by it.
    until = time.monotonic() + 3
    while time.monotonic() < until:
      assert np.abs(stream.next().astype(int) - scene.image).mean() < 3
    scene.image = bar(WIDTH, HEIGHT, 0.8)
    wait_until(lambda: np.abs(stream.next().astype(int) - scene.image).mean() < 3, "the new image")
    # A camera without new images ends its stream; a new one waits for them.
    scene.frozen = True
    wait_until(lambda: stream.next() is None, "the end of the stream")
  finally:
    stream.close()
  assert page.ask("GET", "/ui/camera/front/stream")[0] == 503
  scene.frozen = False
  wait_until(lambda: page.ask("GET", "/ui/camera/front")[0] == 200, "new images")
  again = Stream(page, "/ui/camera/front/stream")
  try:
    assert again.answer.status == 200 and again.next() is not None
  finally:
    again.close()
  assert page.ask("GET", "/ui/camera/back/stream")[0] == 503
  assert page.ask("POST", "/ui/camera/front/stream", Origin=f"http://{page.host}")[0] == 404


def test_streams_leave_room_for_the_page(make_paged, make_scene, page):    # noqa: F811
  scene = make_scene()
  make_paged(cameras=table(scene.camera.device))
  streams = [Stream(page, "/ui/camera/front/stream") for _ in range(8)]
  try:
    assert all(s.answer.status == 200 for s in streams)
    assert page.ask("GET", "/ui/camera/front/stream")[0] == 503
    assert page.ask("GET", "/ui/state")[0] == 200
  finally:
    for s in streams:
      s.close()

  def one_more() -> bool:
    stream = Stream(page, "/ui/camera/front/stream")
    stream.close()
    return stream.answer.status == 200
  wait_until(one_more, "a stream to be free again")
