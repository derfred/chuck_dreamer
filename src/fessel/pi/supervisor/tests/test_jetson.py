"""Jetson HTTP control client tests (S3.2).

Load-bearing behaviours:
  - every call carries the descriptive User-Agent (so the Jetson side and
    logs can attribute the traffic to supervisor);
  - an optional pre-shared token is sent as a Bearer header when configured;
  - a non-2xx response is raised as JetsonError carrying the status (not
    swallowed);
  - a transport error (timeout / connection refused) is raised as JetsonError.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from supervisor.jetson import USER_AGENT, JetsonClient, JetsonConfig, JetsonError


def client_with(handler, *, auth_token=None):
  transport = httpx.MockTransport(handler)
  http = httpx.Client(
    base_url="http://jetson:8080",
    transport=transport,
    headers=(
      {"User-Agent": USER_AGENT} | ({"Authorization": f"Bearer {auth_token}"} if auth_token else {})
    ),
  )
  return JetsonClient(
    JetsonConfig(base_url="http://jetson:8080", auth_token=auth_token), client=http
  )


def test_pause_sends_user_agent_and_returns_body():
  seen = {}

  def handler(request: httpx.Request) -> httpx.Response:
    seen["ua"] = request.headers.get("user-agent")
    seen["path"] = request.url.path
    return httpx.Response(200, json={"state": "paused"})

  c = client_with(handler)
  assert c.pause() == {"state": "paused"}
  assert seen["ua"] == USER_AGENT
  assert seen["path"] == "/control/pause"


def test_auth_token_sent_as_bearer():
  seen = {}

  def handler(request: httpx.Request) -> httpx.Response:
    seen["auth"] = request.headers.get("authorization")
    return httpx.Response(200, json={})

  c = client_with(handler, auth_token="s3cr3t")
  c.resume()
  assert seen["auth"] == "Bearer s3cr3t"


def test_non_2xx_raises_with_status():
  def handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, text="boom")

  c = client_with(handler)
  with pytest.raises(JetsonError) as ei:
    c.stop()
  assert ei.value.status == 500
  assert ei.value.action == "stop"


def test_transport_error_raises():
  def handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused")

  c = client_with(handler)
  with pytest.raises(JetsonError) as ei:
    c.state()
  assert ei.value.status is None


def test_state_returns_jetson_view():
  def handler(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/state"
    return httpx.Response(200, json={"state": "active", "home": True})

  c = client_with(handler)
  assert c.state() == {"state": "active", "home": True}


# --- the arm's cameras ---------------------------------------------------------


class Cameras:
  """A Jetson with cameras, and a clock."""

  def __init__(self):
    self.t = 100.0
    self.asked = []
    self.answer = lambda path: httpx.Response(
      200, content=b"jpeg", headers={"Content-Type": "image/jpeg", "X-Image-Age-Ms": "120"}
    )
    transport = httpx.MockTransport(self._handle)
    self.client = JetsonClient(
      JetsonConfig(base_url="http://jetson:8080"),
      client=httpx.Client(base_url="http://jetson:8080", transport=transport),
      now=lambda: self.t,
    )

  def _handle(self, request):
    self.asked.append(request.url.raw_path.decode())
    return self.answer(request.url.path)


def test_the_cameras_are_listed():
  c = Cameras()
  c.answer = lambda _: httpx.Response(200, json={"cameras": ["front", "wrist"]})
  assert c.client.cameras() == ["front", "wrist"]
  assert c.asked == ["/cameras"]


def test_an_image_is_reused_for_a_moment_and_ages_meanwhile():
  c = Cameras()
  first = c.client.camera_image("front")
  assert first.jpeg == b"jpeg" and first.age_s == pytest.approx(0.12)
  c.t += 0.4
  assert c.client.camera_image("front").age_s == pytest.approx(0.52)
  assert c.asked == ["/camera/front"]
  c.client.camera_image("wrist")
  c.t += 0.2
  c.client.camera_image("front")
  assert c.asked == ["/camera/front", "/camera/wrist", "/camera/front"]


def test_a_failure_is_reused_too():
  c = Cameras()
  c.answer = lambda _: httpx.Response(503, json={"error": "no recent image"})
  for _ in range(2):
    with pytest.raises(JetsonError) as ei:
      c.client.camera_image("front")
    assert (ei.value.status, ei.value.detail) == (503, "no recent image")
  assert len(c.asked) == 1


def test_many_who_watch_ask_the_jetson_once_and_do_not_hold_up_a_stop():
  c = Cameras()
  asked, go = threading.Event(), threading.Event()
  image = c.answer

  def slow(path):
    if path == "/control/stop":
      return httpx.Response(200, json={"state": "stopped"})
    asked.set()
    assert go.wait(5)
    return image(path)

  c.answer = slow
  with ThreadPoolExecutor(8) as pool:
    watching = [pool.submit(c.client.camera_image, "front") for _ in range(8)]
    try:
      assert asked.wait(5)
      assert c.client.stop() == {"state": "stopped"}
      assert not any(w.done() for w in watching)
    finally:
      go.set()
    assert all(w.result().jpeg == b"jpeg" for w in watching)
  assert c.asked == ["/camera/front", "/control/stop"]


def test_what_is_no_image_is_not_passed_on():
  c = Cameras()
  c.answer = lambda _: httpx.Response(200, text="<html>", headers={"Content-Type": "text/html"})
  with pytest.raises(JetsonError):
    c.client.camera_image("front")
  with pytest.raises(JetsonError):
    c.client.cameras()
