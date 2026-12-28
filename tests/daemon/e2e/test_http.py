"""The status over HTTP, and fessel's buttons."""

from __future__ import annotations

import http.client
import importlib.util
import json
import socket
import subprocess
import sys

import cv2
import numpy as np
import pytest

from chuck_dreamer.sim_camera import bar

from ..chuckd import ROOT, Chuckd, wait_until
from .test_cameras import HEIGHT, WIDTH, make_scene, table  # noqa: F401

TOKEN = "correct-horse-battery-staple"


class Web:
  """Somebody else on the network."""

  def __init__(self, port: int) -> None:
    self.port = port

  def ask(self, method: str, path: str, headers: dict[str, str] | None = None, body: str | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
    try:
      connection.request(method, path, body, headers or {})
      answer = connection.getresponse()
      return answer.status, json.loads(answer.read())
    finally:
      connection.close()

  def press(self, button: str, token: str = TOKEN):
    return self.ask("POST", f"/control/{button}", {"Authorization": f"Bearer {token}"})

  @property
  def state(self) -> str:
    return self.ask("GET", "/state")[1]["state"]


def free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return int(s.getsockname()[1])


@pytest.fixture
def web() -> Web:
  return Web(free_port())


@pytest.fixture
def token_file(tmp_path):
  file = tmp_path / "token"
  file.write_text(TOKEN + "\n")
  return file


@pytest.fixture
def rig(make_rig, web, token_file):
  return make_rig(http={"listen": f"127.0.0.1:{web.port}", "token_file": str(token_file)})


def test_the_buttons_pause_resume_and_stop_the_arm(rig, web):
  assert web.press("resume")[0] == 409, "nothing to resume"
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  assert web.state == "active"
  assert web.press("pause") == (200, {"state": "paused"})
  rig.watch.wait_for_rest()
  rig.watch.assert_stays()
  assert web.press("resume") == (200, {"state": "active"})
  rig.watch.wait_for_motion(0.1)
  assert web.press("stop") == (200, {"state": "stopped"})
  assert policy.wait() == 3 and "stop button" in policy.ended["message"]
  code, said = web.press("resume")
  assert code == 409 and said["state"] == "stopped", "a button must not release an e-stop"
  rig.watch.assert_stays()


@pytest.fixture
def jetson():
  """The module of fessel's client."""
  pytest.importorskip("httpx")
  spec   = importlib.util.spec_from_file_location("fessel_jetson", ROOT / "src/fessel/pi/supervisor/supervisor/jetson.py")
  jetson = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = jetson      # for its dataclasses
  spec.loader.exec_module(jetson)
  return jetson


def test_fessels_own_client_understands_it(rig, web, jetson):
  client = jetson.JetsonClient(jetson.JetsonConfig(f"http://127.0.0.1:{web.port}", auth_token=TOKEN))
  try:
    said = client.state()
    assert said["state"] == "paused" and said["arm"].pop("ticks") > 0
    assert said["arm"] == {"mode": "braked", "faults": [], "breach": None}
    assert client.stop() == {"state": "stopped"}
    with pytest.raises(jetson.JetsonError) as refused:
      client.resume()
    assert refused.value.status == 409
  finally:
    client.close()


def test_fessel_sees_the_cameras(make_rig, make_scene, web, token_file, jetson):    # noqa: F811
  scene = make_scene(bar(WIDTH, HEIGHT, 0.5))
  make_rig(cameras=table(scene.camera.device), http={"listen": f"127.0.0.1:{web.port}", "token_file": str(token_file)})
  client = jetson.JetsonClient(jetson.JetsonConfig(f"http://127.0.0.1:{web.port}", auth_token=TOKEN))
  try:
    assert client.cameras() == ["front"]
    image = client.camera_image("front")
    assert cv2.imdecode(np.frombuffer(image.jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (HEIGHT, WIDTH, 3)
    assert 0 <= image.age_s < 1
    with pytest.raises(jetson.JetsonError) as missing:
      client.camera_image("back")
    assert missing.value.status == 404
  finally:
    client.close()
  for path in ("/cameras", "/camera/front"):
    assert web.ask("GET", path)[0] == 401


def test_a_breach_is_told(make_rig, web):
  """The arm starts outside its box."""
  rig = make_rig(at=[1.2, -0.5, 0.8, 0.8, 0.0, 0.3], http={"listen": f"127.0.0.1:{web.port}"})
  wait_until(lambda: web.state == "stopped", "the e-stop")
  arm = web.ask("GET", "/state")[1]["arm"]
  assert arm["mode"] == "estop" and len(arm["breach"]["ee_pos"]) == 3 and arm["breach"]["outside_by_m"] > 0
  assert rig.operator.status()["estop"]["breach"] == arm["breach"]


def test_only_those_with_the_token_have_buttons(rig, web):
  rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.1)
  good = {"Authorization": f"Bearer {TOKEN}"}
  for headers in ({}, {"Authorization": f"Bearer {TOKEN}x"}, {"Authorization": TOKEN}):
    assert web.ask("POST", "/control/pause", headers)[0] == 401
  assert web.ask("POST", "/control/pause", {**good, "Origin": "http://example.org"})[0] == 403
  assert web.ask("GET", "/control/pause", good)[0] == 405
  assert web.ask("GET", "/control/dance", good)[0] == 404
  assert web.state == "active"
  assert web.ask("POST", "/control/pause", good, body="{}")[0] == 200


def test_without_a_token_there_are_no_buttons(make_rig, web):
  rig = make_rig(http={"listen": f"127.0.0.1:{web.port}"})
  assert web.ask("GET", "/healthz") == (200, {"status": "ok", "version": "dev"})
  assert web.press("stop")[0] == 403
  assert rig.operator.status()["estop"] is None


def test_those_who_say_nothing_keep_nobody_waiting(rig, web):
  silent = [socket.create_connection(("127.0.0.1", web.port)) for _ in range(10)]
  try:
    silent[0].sendall(b"POST /control/st")
    assert web.press("stop") == (200, {"state": "stopped"})
  finally:
    for s in silent:
      s.close()


@pytest.mark.parametrize("wrong", ["short", "missing", "taken"])
def test_what_cannot_work_ends_the_daemon_at_the_start(binary, tmp_path, token_file, web, wrong):
  token = {"short": tmp_path / "short", "missing": tmp_path / "nowhere"}.get(wrong, token_file)
  if wrong == "short":
    token.write_text("abc")
  with socket.socket() as other:
    if wrong == "taken":
      other.bind(("127.0.0.1", web.port))
      other.listen()
    chuckd = Chuckd(binary, tmp_path, {"http": {"listen": f"127.0.0.1:{web.port}", "token_file": str(token)}})
    run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  assert run.returncode == 1 and (str(web.port) if wrong == "taken" else str(token)) in run.stderr
