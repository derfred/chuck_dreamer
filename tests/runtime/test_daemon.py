"""``chuckd`` and its Python side, as processes talking over real sockets."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import termios
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from chuck_dreamer.config import load_config
from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_loop import LoopStatus
from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.control_state import FaultFlags
from chuck_dreamer.runtime.daemon import Client, DaemonError, recorder, wire
from chuck_dreamer.runtime.daemon.config import daemon_config, placement, runs_in_python
from chuck_dreamer.runtime.daemon.launch import OwnDaemon
from chuck_dreamer.runtime.daemon.provider import Provider
from chuck_dreamer.runtime.daemon.remote import RemoteRuntime
from chuck_dreamer.runtime.harness import build_backend
from chuck_dreamer.runtime.modalities import EE, IMAGE, ModalityError
from chuck_dreamer.runtime.status_server import status_payload
from chuck_dreamer.runtime.workspace import build_ee_tracker

from .conftest import control_tick_rows, policy_step_rows
from .test_feetech_native import _GOAL, _POSITION, _TORQUE, _Servos

_RUST = Path(__file__).resolve().parents[2] / "rust"
_GOTO = "chuck_dreamer.runtime.sources:GoToPose"


@pytest.fixture(scope="session")
def chuckd() -> str:
  """The daemon as the sources are now."""
  if shutil.which("cargo") is None:
    pytest.skip("needs cargo to build chuckd")
  out = subprocess.run(
    ["cargo", "build", "--locked", "-p", "chuckd", "--message-format=json"],
    cwd=_RUST, check=True, stdout=subprocess.PIPE, text=True).stdout
  built = [json.loads(line) for line in out.splitlines()]
  return next(m["executable"] for m in built if m.get("executable"))


@pytest.fixture
def box(monkeypatch, chuckd):
  """A directory with a path short enough for sockets, and the environment to match."""
  with tempfile.TemporaryDirectory(prefix="cd-", dir="/tmp") as d:
    monkeypatch.setenv("CHUCKD", chuckd)
    monkeypatch.setenv("CHUCKD_SOCKET", f"{d}/s")
    yield Path(d)


def _cfg(*overrides: str):
  return load_config(overrides=["runtime.logging.enabled=false", *overrides])


class Daemon:
  """A ``chuckd`` started from a config, without the launcher."""

  def __init__(self, chuckd: str, box: Path, cfg, backend=None, **changes) -> None:
    backend     = backend or build_backend(cfg)
    self.socket = box / "s"
    config      = daemon_config(cfg, backend, socket=self.socket, provider_socket=box / "s.device") | changes
    (box / "c.json").write_text(json.dumps(config))
    self.process = subprocess.Popen([chuckd, str(box / "c.json")], stderr=subprocess.PIPE, text=True)
    self.log: list[str] = []
    ready = threading.Event()

    def read() -> None:
      for line in self.process.stderr:
        self.log.append(line)
        if "ready on" in line:
          ready.set()
      ready.set()

    self._reader = threading.Thread(target=read, daemon=True)
    self._reader.start()
    assert ready.wait(10)

  def client(self, name: str = "") -> Client:
    return Client(self.socket, name=name)

  def end(self, sig: int = signal.SIGTERM) -> int:
    self.process.send_signal(sig)
    code = self.process.wait(10)
    self._reader.join()
    return code


@pytest.fixture
def start(chuckd, box):
  running: list[Daemon] = []

  def _start(*overrides: str, backend=None, **changes) -> Daemon:
    running.append(Daemon(chuckd, box, _cfg(*overrides), backend, **changes))
    return running[-1]

  yield _start
  for d in running:
    if d.process.poll() is None:
      d.end(signal.SIGKILL)


def _until(what, timeout: float = 5.0) -> None:
  deadline = time.monotonic() + timeout
  while not what():
    assert time.monotonic() < deadline, "timed out"
    time.sleep(0.01)


def _drive(arm: Client, q: np.ndarray, *, timeout: float = 5.0) -> None:
  """Act on ``q`` at 50 Hz until the arm is there."""
  t0 = time.monotonic()
  while True:
    arm.act(q, t_obs=time.monotonic() - t0)
    if np.allclose(arm.observe().control.q, q, atol=2e-3):
      return
    assert time.monotonic() < t0 + timeout, arm.observe()
    time.sleep(0.02)


# -- who may do what ----------------------------------------------------------


def test_one_client_controls_and_others_only_watch(start):
  d = start()
  with d.client("first") as first, d.client("second") as second:
    goal = first.observe().control.q + 0.1
    with pytest.raises(DaemonError, match="does not hold control"):
      first.act(goal, t_obs=0.0)
    first.acquire()
    with pytest.raises(DaemonError, match="first holds control"):
      second.acquire()
    with pytest.raises(DaemonError, match="does not hold control"):
      second.act(goal, t_obs=0.0)
    _drive(first, goal)
    assert np.allclose(second.observe().control.q, goal, atol=2e-3)
    assert not second.end()
    assert second.status()["holder"]["client"] == "first"


def test_a_client_that_goes_leaves_a_braked_arm_for_the_next(start):
  d = start()
  with d.client() as watcher:
    arm  = d.client()
    home = arm.observe().control.q
    arm.acquire()
    for i in range(10):                              # on its way, far from done
      arm.act(home + 1.0, t_obs=i * 0.02)
      time.sleep(0.02)
    arm.close()
    _until(lambda: watcher.observe().mode is ControlMode.BRAKED)
    held = watcher.observe().control.q
    assert np.all(held > home) and np.all(held < home + 0.9)
    time.sleep(0.2)
    assert np.allclose(watcher.observe().control.q, held, atol=1e-3)
    held = watcher.observe().control.q

    # Nothing of the old session moves the arm in the new one.
    watcher.acquire()
    time.sleep(0.2)
    assert watcher.observe().mode is ControlMode.NORMAL
    assert np.allclose(watcher.observe().control.q, held, atol=1e-9)
    _drive(watcher, home)


def test_a_client_that_stalls_lets_the_arm_come_to_rest(start):
  with start().client() as arm:
    arm.acquire()
    arm.act(arm.observe().control.q + 1.0, t_obs=0.0)
    time.sleep(1.5)
    held = arm.observe().control.q
    time.sleep(0.2)
    assert np.array_equal(arm.observe().control.q, held)


def test_an_estop_outlives_the_client_and_needs_an_operator(start):
  d = start()
  with d.client("operator") as operator:
    policy = d.client()
    policy.acquire()
    operator.estop("test")
    assert policy.act(policy.observe().control.q + 0.5, t_obs=0.0) is ControlMode.ESTOP
    with pytest.raises(DaemonError, match="may not release"):
      policy.release()
    policy.close()
    _until(lambda: operator.status()["holder"] is None)
    with pytest.raises(DaemonError, match=r"e-stopped \(test\)"):
      operator.acquire()
    before = operator.observe().control.q
    assert operator.release()["arm"]["mode"] == "normal"
    time.sleep(0.2)                                  # the refused setpoint must not come back
    assert np.array_equal(operator.observe().control.q, before)
    operator.acquire()
  assert d.end() == 0
  assert any("estop" in line and "test" in line for line in d.log)


def test_an_operator_can_take_control_away(start):
  d = start()
  with d.client() as policy, d.client() as operator:
    policy.acquire()
    assert operator.end(force=True)
    assert operator.observe().mode is ControlMode.BRAKED
    with pytest.raises(DaemonError, match="does not hold control"):
      policy.act(np.zeros(6), t_obs=0.0)


def test_bad_requests_do_no_harm(start):
  d = start()
  with d.client() as arm:
    arm.acquire()
    with pytest.raises(DaemonError, match="5 joints"):
      arm.act(np.zeros(5), t_obs=0.0)
    with pytest.raises(ValueError):
      arm.act(np.full(6, np.nan), t_obs=0.0)
    with pytest.raises(DaemonError, match="unknown operation"):
      arm.call("dance")
    raw = socket.socket(socket.AF_UNIX)
    raw.connect(str(d.socket))
    raw.sendall(b"GET / HTTP/1.1\r\n\r\n")
    assert raw.recv(1) == b""                        # hung up on
    raw.close()
    assert arm.observe().mode is ControlMode.NORMAL


def test_the_workspace_box_holds_against_a_client(start):
  home = [0.0, -1.57, 1.57, 0.0, 0.0, 0.0]
  tip  = np.asarray(build_ee_tracker(_cfg().runtime)(np.array(home)))
  lo, hi = (tip - 0.05).tolist(), (tip + 0.05).tolist()
  d = start(f"runtime.control_loop.safety.workspace=[{lo}, {hi}]", "runtime.control_loop.safety.workspace_margin_m=0.02",
            f"runtime.control_loop.joint_limits.home_qpos={home}")
  with d.client() as arm:
    assert arm.info["boxed"] and np.allclose(arm.observe().tip, tip)
    arm.acquire()
    for i in range(75):
      arm.act(np.array([1.5, *home[1:]]), t_obs=i * 0.02)        # swing it out sideways
      time.sleep(0.02)
    seen = arm.observe()
    assert seen.mode is ControlMode.NORMAL
    assert np.all(seen.tip > lo) and np.all(seen.tip < hi)
    assert np.abs(seen.tip - tip).max() > 0.03, "it went up to the wall"


# -- the process ----------------------------------------------------------------


def test_a_second_daemon_is_refused_and_a_dead_ones_socket_is_not(start, box, chuckd):
  d      = start()
  second = subprocess.run([chuckd, str(box / "c.json")], capture_output=True, text=True, timeout=10)
  assert second.returncode == 1 and "already answers" in second.stderr
  d.client().close()
  assert (box / "s").stat().st_mode & 0o777 == 0o600
  d.end(signal.SIGKILL)
  assert (box / "s").exists()
  with start().client() as arm:
    arm.acquire()


def test_a_missing_device_stops_it_before_the_arm_moves(start):
  d = start('runtime.sensors={front: {target: "chuck_dreamer.runtime.sensors:WebcamSensor", '
            'params: {device: /dev/none}}}')
  assert d.process.wait(5) == 1
  assert "camera /dev/none" in d.log[-1]


def test_the_status_endpoint_answers_like_the_in_process_one(start):
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
  d = start("runtime.status_server.enabled=true", f"runtime.status_server.port={port}")

  def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
      return json.load(r)

  assert get("/healthz") == {"status": "ok"}
  got = get("/state?x=1")
  assert got == status_payload(LoopStatus(ControlMode.NORMAL, FaultFlags.NONE, None, got["arm"]["ticks"]))
  with d.client() as c:
    c.estop()
  assert get("/state")["state"] == "stopped"


# -- the real arm's servos -------------------------------------------------------


@pytest.fixture
def servos(monkeypatch, tmp_path):
  """The emulated follower, calibrated, with lerobot's calibration file for it."""
  import lerobot.utils.constants as constants

  s, motors = _Servos(), {}
  for i, name in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"), 1):
    motors[name] = {"id": i, "drive_mode": 0, "homing_offset": -20 * i, "range_min": 700 + 10 * i, "range_max": 3300}
    for addr, value in ((9, 700 + 10 * i), (11, 3300), (31, 0x800 | 20 * i)):       # bit 11 is the sign
      s.mem[i][addr:addr + 2] = value.to_bytes(2, "little")
  path = tmp_path / "robots" / "so_follower" / "bench.json"
  path.parent.mkdir(parents=True)
  path.write_text(json.dumps(motors))
  monkeypatch.setattr(constants, "HF_LEROBOT_CALIBRATION", tmp_path)
  yield s
  s.close()


def _arm(servos, *more: str) -> list[str]:
  return [
    'runtime.backend.target="chuck_dreamer.runtime.feetech_backend:FeetechBackend"',
    f"runtime.backend.params={{port: {servos.port}, calibration_id: bench, home_qpos: [0, 0, 1, 0, 0, 0]}}",
    "runtime.control_loop.safety.allow_no_workspace=true", *more]


def _torque(servos) -> set[int]:
  return {m[_TORQUE] for m in servos.mem.values()}


def test_the_servos_are_set_up_without_a_jump_and_driven(start, servos):
  for m in servos.mem.values():
    m[_GOAL:_GOAL + 2] = (900).to_bytes(2, "little")          # where they would jump to
  d = start(*_arm(servos))
  assert _torque(servos) == {1}, d.log
  assert set(servos.goals()) == {2048}
  assert [servos.mem[1][a] for a in (21, 23, 22)] == [16, 0, 32]           # P, I, D

  with d.client() as arm:
    goal    = arm.observe().control.q
    goal[0] += 0.2
    arm.acquire()
    _drive(arm, goal)
    assert arm.observe().control.volt is not None
  assert abs(servos.goals()[0] - (2048 + 0.2 * 4095 / (2 * np.pi))) <= 2
  assert d.end() == 0
  assert _torque(servos) == {0}                               # limp, as configured


def test_a_restarted_daemon_takes_the_arm_over_without_letting_go(start, servos):
  start(*_arm(servos)).end(signal.SIGKILL)
  assert _torque(servos) == {1}
  servos.log.clear()
  # A real port forgets who had it when that process dies; the emulator's end
  # keeps this one open.
  fcntl.ioctl(servos._slave, termios.TIOCNXCL)
  d = start(*_arm(servos))
  assert not [w for w in servos.log if w[1] != _GOAL], "no register but the goal may be written"
  assert any("already holding" in line for line in d.log)


def test_an_arm_that_does_not_match_its_calibration_is_left_alone(start, servos):
  servos.mem[3][31] += 1
  d = start(*_arm(servos))
  assert d.process.wait(5) == 1
  assert "servo 3 has homing_offset" in d.log[-1] and not servos.log


def test_a_servo_a_turn_away_is_not_put_under_torque(start, servos):
  servos.mem[5][_POSITION:_POSITION + 2] = (2048 + 4096).to_bytes(2, "little")
  d = start(*_arm(servos))
  assert d.process.wait(5) == 1
  assert "servo 5 is at 6144" in d.log[-1] and not servos.log


def test_a_leader_arm_is_read_and_stays_limp(start, servos, tmp_path):
  shutil.copytree(tmp_path / "robots" / "so_follower", tmp_path / "teleoperators" / "so_leader")
  d = start("runtime.leader.enabled=true", 'runtime.leader.target="chuck_dreamer.runtime.teleop:LerobotLeaderReader"',
            f"runtime.leader.params={{port: {servos.port}, calibration_id: bench}}")
  with d.client() as c:
    assert c.info["modalities"] == ["leader_qpos"]
    first = c.observe().leader
    assert first.ok and _torque(servos) == {0}
    servos.mem[1][_POSITION:_POSITION + 2] = (2148).to_bytes(2, "little")       # moved by hand
    _until(lambda: c.observe().leader.q[0] > first.q[0] + 0.1)
    servos.muted = True
    _until(lambda: not c.observe().leader.ok and c.observe().leader.age > 0.3)


# -- backends in Python --------------------------------------------------------


class _Breaking(FakeBackend):
  broken = False

  def read_state(self, budget_s=float("inf")):
    if self.broken:
      raise OSError("gone")
    return super().read_state(budget_s)


def test_a_provided_backend_is_driven_and_its_failure_estops(start, box):
  backend  = _Breaking(6, np.full(6, -2.0), np.full(6, 2.0))
  assert runs_in_python(backend)
  provider = Provider(_cfg(), backend, box / "s.device")
  provider.start()
  try:
    d = start(backend=backend)
    with d.client() as arm:
      arm.acquire()
      _drive(arm, np.full(6, 0.2))
      assert np.allclose(backend.last_positions(), 0.2, atol=2e-3)
      backend.broken = True
      _until(lambda: arm.observe().mode is ControlMode.ESTOP)
      assert "gone" in arm.status()["failure"]
    with d.client() as operator, pytest.raises(DaemonError, match="restart the daemon"):
      operator.release()
  finally:
    provider.stop()


def test_a_physical_backend_in_python_is_refused(box):
  class Physical(FakeBackend):
    physical = True

  with pytest.raises(ValueError, match="physical arm"):
    daemon_config(_cfg(), Physical(6, np.full(6, -2.0), np.full(6, 2.0)), socket=box / "s", provider_socket=box / "p")


# -- the runtime's policy half -------------------------------------------------


def test_a_policy_runs_against_mujoco_behind_the_daemon(box):
  """Launcher, provider, daemon and policy loop, with a sensor on the far side."""
  cfg    = _cfg('runtime.backend.target="chuck_dreamer.runtime.mujoco_backend:MujocoBackend"', "runtime.backend.params={}",
                'runtime.perception={ee: {target: "chuck_dreamer.runtime.perception:EePoseModule"}}',
                "runtime.required_modalities=[ee]", "runtime.duration_s=1.0", f'runtime.policy.target="{_GOTO}"',
                "runtime.policy.params={}")
  daemon = OwnDaemon(cfg)
  try:
    rt   = RemoteRuntime(cfg, daemon.socket)
    seen = []
    act  = rt.policy.act
    rt.policy.act = lambda obs: seen.append(obs) or act(obs)   # type: ignore[method-assign]
    rt.run()
    assert len(seen) >= 8
    assert seen[-1].get(EE).shape == (7,) and seen[-1].control.qd is not None
    with Client(daemon.socket) as c:
      assert c.observe().mode is ControlMode.BRAKED
  finally:
    daemon.stop()
  assert not (box / "s").exists()


def test_a_run_needs_what_its_config_expects_of_the_daemon(start):
  d = start()
  with pytest.raises(ValueError, match="started without"):
    RemoteRuntime(_cfg('runtime.sensors={front: {target: "chuck_dreamer.runtime.sensors:WebcamSensor"}}'), d.socket)
  with pytest.raises(ModalityError):
    RemoteRuntime(_cfg("runtime.required_modalities=[image]"), d.socket)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_policy_that_fails_ends_the_run(start):
  d  = start()
  rt = RemoteRuntime(_cfg(), d.socket)
  rt.policy.act = lambda obs: 1 / 0                            # type: ignore[method-assign]
  with pytest.raises(RuntimeError, match="policy loop has failed"):
    rt.run()
  with d.client() as c:
    assert c.status()["holder"] is None


def test_the_recording_survives_a_crashed_policy(start, fake_rerun, tmp_path):
  d      = start()
  policy = d.client()
  sid    = policy.acquire(record=True)
  q      = policy.observe().control.q
  now    = time.monotonic()
  policy.act(q + 0.1, t_obs=0.0)
  policy.log("obs", t=now, step=0, arrays={"q_meas": q, IMAGE: np.full((2, 3, 3), 7, np.uint8), EE: np.arange(7.0)})
  policy.log("policy", t=now, t_wall=0.0, tick=0, act_s=0.5, seq=1, action_q=q.tolist())
  time.sleep(0.2)
  policy._sock.close()

  path = recorder.record({"socket": str(d.socket), "session": sid, "dir": str(tmp_path), "recording_id": "x",
                          "n_joints": 6, "metadata": {"config": "c"}})
  rec  = fake_rerun.rec
  assert path == tmp_path / "x.rrd" and rec.flushed
  assert np.array_equal(rec.logged("camera/image")[0].value, np.full((2, 3, 3), 7))
  assert rec.logged("obs/ee")[0].value == list(range(7))
  assert policy_step_rows(rec)[0]["act_s"] == 0.5
  modes = [r["mode"] for r in control_tick_rows(rec)]
  assert modes[0] == "normal" and modes[-1] in ("braking", "braked")
  assert any("BRAKED" in e.value for e in rec.logged("events"))
  times = [kw["duration"] for kind, name, kw in rec.events if kind == "time" and name == "time"]
  assert -0.1 < min(times) and max(times) < 5.0


# -- without a daemon ------------------------------------------------------------


def test_components_go_where_what_they_need_is(monkeypatch):
  cfg = _cfg(
    'runtime.sensors={cam: {target: "chuck_dreamer.runtime.sensors:WebcamSensor"}, '
    'sim: {target: "chuck_dreamer.runtime.sensors:SimCameraSensor"}}',
    'runtime.perception={ee: {target: "chuck_dreamer.runtime.perception:EePoseModule"}, '
    'obj: {target: "chuck_dreamer.runtime.perception_object:ObjectLocalizerModule"}}',
    "runtime.leader.enabled=true")
  monkeypatch.setattr("sys.platform", "linux")
  p = placement(cfg)
  assert [len(x) for x in (p.cameras, p.provider_sensors, p.provider_modules, p.policy_sensors, p.policy_perception)] \
    == [1, 1, 1, 0, 1]
  assert not p.daemon_leader                                  # the default is a fake one
  monkeypatch.setattr("sys.platform", "darwin")
  assert len(placement(cfg).policy_sensors) == 1


def test_messages_keep_their_arrays():
  a, b = socket.socketpair()
  sent = {"img": np.arange(24, dtype=np.uint8).reshape(2, 4, 3), "f": np.arange(6.0).reshape(2, 3).T,
          "scalar": np.float32(3), "empty": np.zeros((0, 3))}
  with a, b:
    wire.send(a, {"op": "x"}, sent)
    a.close()
    header, got = wire.recv(b)
    assert header == {"op": "x"} and wire.recv(b) is None
  for k, v in sent.items():
    assert np.array_equal(got[k], v) and got[k].shape == np.shape(v) and got[k].flags.writeable


def test_the_socket_path_can_be_set(monkeypatch):
  from chuck_dreamer.runtime.daemon import default_socket
  monkeypatch.delenv("CHUCKD_SOCKET", raising=False)
  monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/7")
  assert default_socket() == Path("/run/user/7/chuckd.sock")
  monkeypatch.delenv("XDG_RUNTIME_DIR")
  assert default_socket() == Path(f"/tmp/chuckd-{os.getuid()}.sock")
