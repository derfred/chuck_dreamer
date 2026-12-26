"""Policies on another computer: over TCP, with a token and compressed images."""

from __future__ import annotations

import queue
import socket
import struct
import subprocess
import threading
import time

import cv2
import numpy as np
import pytest

from chuck_dreamer.daemon import Daemon, DaemonError, protocol
from chuck_dreamer.sim_camera import bar

from ..chuckd import Chuckd, wait_until
from .test_cameras import FRONT, HEIGHT, WIDTH, jpeg, make_scene, table  # noqa: F401
from .test_http import free_port

TOKEN = "correct-horse-battery-staple"
EYES  = f"{__package__}.eyes"


@pytest.fixture
def driver() -> str:
  return "fake"                      # the arm has no part in this


class Network:
  """What is between the policy and the daemon: slow if asked to, and breakable."""

  def __init__(self, port: int) -> None:
    self.delay_s   = 0.0             # each way
    self.unplugged = False           # nothing arrives any more, and nobody is told
    self.carried   = 0               # bytes, towards the policy
    self._to       = port
    self._sockets: list[socket.socket] = []
    self._listener = socket.create_server(("127.0.0.1", 0))
    self.address   = f"tcp://127.0.0.1:{self._listener.getsockname()[1]}"
    threading.Thread(target=self._accept, daemon=True).start()

  def _accept(self) -> None:
    while True:
      try:
        near, _ = self._listener.accept()
        far = socket.create_connection(("127.0.0.1", self._to))
      except OSError:
        return
      self._sockets += [near, far]
      for a, b in ((near, far), (far, near)):
        a.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        way: queue.Queue[tuple[float, bytes]] = queue.Queue()
        threading.Thread(target=self._take, args=(a, way, b is near), daemon=True).start()
        threading.Thread(target=self._give, args=(b, way), daemon=True).start()

  def _take(self, sock: socket.socket, way: queue.Queue, back: bool) -> None:
    data = b"-"
    while data:
      try:
        data = sock.recv(1 << 16)
      except OSError:
        data = b""
      if not self.unplugged:
        self.carried += len(data) if back else 0
        way.put((time.monotonic() + self.delay_s, data))

  def _give(self, sock: socket.socket, way: queue.Queue) -> None:
    while True:
      due, data = way.get()
      time.sleep(max(0.0, due - time.monotonic()))
      try:
        if not data:
          sock.shutdown(socket.SHUT_WR)
          return
        sock.sendall(data)
      except OSError:
        return

  def close(self) -> None:
    for sock in (self._listener, *self._sockets):
      sock.close()


@pytest.fixture
def token_file(tmp_path):
  file = tmp_path / "token"
  file.write_text(TOKEN + "\n")
  return file


@pytest.fixture
def port() -> int:
  return free_port()


@pytest.fixture
def network(port):
  network = Network(port)
  yield network
  network.close()


@pytest.fixture
def make_remote(make_rig, port, network, token_file, monkeypatch):
  """A rig whose policies come over the network. They inherit the token."""
  monkeypatch.setenv("CHUCKD_TOKEN", TOKEN)

  def make(server=None, **more):
    rig = make_rig(server={"listen": f"127.0.0.1:{port}", "token_file": str(token_file), **(server or {})}, **more)
    rig.address = network.address
    return rig
  return make


# -- driving -----------------------------------------------------------------------

@pytest.mark.parametrize("delay_s", [0.0, 0.05])
def test_a_policy_drives_the_arm_over_the_network(make_remote, network, delay_s):
  network.delay_s = delay_s
  rig    = make_remote()
  policy = rig.policy("reach", goals=[rig.pose(pan=0.4), rig.home])
  assert policy.wait() == 0
  assert all(step["accepted"] for step in policy.steps)
  np.testing.assert_allclose(rig.watch.wait_for_rest().q, rig.home, atol=rig.within)
  rig.assert_no_faults()


def test_drive_works_over_the_network(make_remote, make_scene, token_file, monkeypatch):    # noqa: F811
  monkeypatch.delenv("CHUCKD_TOKEN")
  scene = make_scene(bar(WIDTH, HEIGHT, 1.0))
  rig   = make_remote(cameras=table(scene.camera.device))
  args  = ("--policy", f"{EYES}:LookAtBar", "--duration", "2.5", "--no-log")
  look  = "policies.perception={bar: {target: '" + EYES + ":BarFinder'}}"
  assert "token" in rig.drive(*args, options=[look]).ends(1)
  assert "no token" in rig.drive(*args, "--token-file", str(token_file) + "x", options=[look]).ends(1)
  rig.assert_never_moved(rig.home)
  rig.drive(*args, "--token-file", str(token_file), options=[look]).ends()
  assert rig.watch.wait_for_rest().q[0] - rig.home[0] > 0.35


def test_the_arm_is_stopped_from_a_shell_on_another_computer(make_remote, network):
  from chuck_dreamer.daemon.__main__ import main

  rig    = make_remote()
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.1)
  assert main(["--socket", network.address, "stop", "enough"]) == 0
  assert policy.wait() == 3 and "enough" in policy.ended["message"]


# -- a network that fails ------------------------------------------------------------

def test_a_pulled_cable_stops_the_arm_and_frees_it_for_another(make_remote, network):
  rig    = make_remote(server={"idle_timeout_s": 1.5})
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.2)
  network.unplugged = True
  cut = time.monotonic()
  rest = rig.watch.wait_for_rest().q
  assert rest[4] < 2.0, "it went on to its goal"
  moving = rig.watch.trace()
  last   = moving.at[np.abs(moving.q - rest).max(axis=1) > 1e-6].max()
  assert last - cut < 0.5 + 0.8 / 2.0 + 0.3                  # policy_timeout_s, braking, and some
  wait_until(lambda: rig.operator.status()["session"] is None, "the session to end")
  assert time.monotonic() - cut < 1.5 + 0.5
  network.unplugged = False
  assert rig.policy("reach", goals=[rig.home]).wait() == 0
  assert policy.wait(20) == 3 and policy.ended["code"] == "disconnected"


def test_a_policy_that_dies_ends_its_session_at_once(make_remote):
  rig    = make_remote()
  policy = rig.policy("lean", goal=rig.pose(roll=2.5))
  rig.watch.wait_for_motion(0.1)
  policy.kill()
  wait_until(lambda: rig.operator.status()["session"] is None, "the session to end", 1.0)
  rig.watch.wait_for_rest()


# -- who may connect -----------------------------------------------------------------

def test_only_those_with_the_token_get_in(make_remote, network, port, monkeypatch):
  rig = make_remote()
  monkeypatch.delenv("CHUCKD_TOKEN")
  for token in (None, TOKEN + "x", TOKEN[:-1]):
    with pytest.raises(DaemonError) as refused:
      Daemon(network.address, token=token)
    assert refused.value.code == "unauthorized"
  with Daemon(network.address, token=TOKEN) as daemon:
    assert daemon.status()["mode"] == "braked"
    assert daemon.reload() == []

  # Whatever else comes first is not done, not even an e-stop.
  with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
    protocol.send(sock, {"id": 1, "op": "estop", "reason": "a stranger"})
    assert protocol.receive(sock)["error"]["code"] == "unauthorized"
    assert sock.recv(1) == b""
  with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
    sock.sendall(struct.pack("<I", 1 << 20))                 # too much for a hello
    assert sock.recv(1) == b""
  assert rig.operator.status()["estop"] is None


def test_those_who_say_nothing_keep_nobody_waiting(make_remote, network, port):
  make_remote()
  silent = [socket.create_connection(("127.0.0.1", port), timeout=8) for _ in range(10)]
  try:
    silent[0].sendall(b"\x20\x00")
    t0 = time.monotonic()
    Daemon(network.address).close()
    assert time.monotonic() - t0 < 1
    assert silent[0].recv(1) == b"", "hung up on after a while"
  finally:
    for sock in silent:
      sock.close()


@pytest.mark.parametrize("wrong", ["no token", "short token", "token only", "taken"])
def test_what_cannot_work_ends_the_daemon_at_the_start(binary, tmp_path, token_file, port, wrong):
  server = {"listen": f"127.0.0.1:{port}", "token_file": str(token_file)}
  if wrong == "no token":
    del server["token_file"]
  if wrong == "token only":
    del server["listen"]
  if wrong == "short token":
    token_file.write_text("abc")
  with socket.socket() as other:
    if wrong == "taken":
      other.bind(("127.0.0.1", port))
      other.listen()
    chuckd = Chuckd(binary, tmp_path, {"server": server})
    run    = subprocess.run([str(binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  said = {"short token": str(token_file), "taken": str(port)}.get(wrong, "server.token_file")
  assert run.returncode == 1 and said in run.stderr


# -- images --------------------------------------------------------------------------

def fields() -> np.ndarray:
  """Soft colours, all different: nothing can be swapped or upside down."""
  y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
  return np.stack([x * 255 // WIDTH, y * 255 // HEIGHT, 255 - x * 255 // WIDTH], axis=2).astype(np.uint8)


def test_images_are_small_and_nearly_the_same_or_exact(make_remote, make_scene, network):    # noqa: F811
  image = fields()
  scene = make_scene(image)
  make_remote(cameras=table(scene.camera.device))
  sizes = {}
  for how, within in (("jpeg", 12), ("raw", 0)):
    with Daemon(network.address, images=how) as daemon:
      before = network.carried
      seen   = daemon.observe([FRONT])[FRONT]
      sizes[how] = network.carried - before
    assert seen.shape == image.shape and seen.dtype == np.uint8
    assert np.abs(seen.astype(int) - image).max() <= within
  assert sizes["jpeg"] < sizes["raw"] / 3                    # so small an image is mostly tables
  with Daemon(network.address) as daemon:
    assert np.any(daemon.observe([FRONT])[FRONT] != image), "over the network it is JPEG by default"


def test_what_the_camera_compressed_is_not_compressed_again(make_remote, make_scene, network):    # noqa: F811
  scene = make_scene(fields())
  data  = jpeg(scene.image)
  scene.encode = lambda _: ("MJPG", WIDTH, HEIGHT, data)
  time.sleep(0.1)
  make_remote(cameras=table(scene.camera.device))
  with Daemon(network.address) as daemon:
    sent = daemon.request("observe", modalities=[FRONT], images="jpeg")["data"][FRONT]["value"]
    assert bytes(sent["jpeg"]) == data
    here = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(daemon.observe([FRONT])[FRONT], here)
