"""End-to-end tests for client-server mode: :class:`RuntimeServer` + remote policy.

A real unix socket in ``tmp_path``, a FakeBackend plant, and a real
:func:`run_policy_client` in a thread — so the pickle framing, the RemotePolicy
handshake, session lifecycle, RPCs and per-session recording are all exercised
across the actual process boundary (threads here, processes on the robot).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from chuck_dreamer.config import load_config
from chuck_dreamer.runtime import transport
from chuck_dreamer.runtime.harness import PolicyLoop
from chuck_dreamer.runtime.remote import run_policy_client
from chuck_dreamer.runtime.server import RuntimeServer

from .conftest import policy_step_rows
from .test_runtime_harness import merge_runtime


def _cfg(tmp_path: Path, **runtime_overrides):
  cfg = load_config()
  base = {
    "control_loop": {"rate_hz": 200},
    "policy_rate_hz": 50,
    "sensors": [],
    "logging": {"dir": str(tmp_path / "rrd")},
    "viewer": {"enabled": False},
    "server": {"socket_path": str(tmp_path / "runtime.sock"), "action_timeout_s": 0.5},
  }
  cfg.runtime = merge_runtime(cfg.runtime, base, runtime_overrides)
  return cfg


def _wait_for(cond, timeout: float = 5.0) -> bool:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if cond():
      return True
    time.sleep(0.01)
  return cond()


@pytest.fixture
def server(tmp_path, fake_rerun):
  cfg = _cfg(tmp_path)
  srv = RuntimeServer(cfg)
  srv.start()
  yield srv
  srv.request_shutdown()
  srv.shutdown()


class RawClient:
  """A control-only connection: hello, then request/response RPCs."""

  def __init__(self, socket_path: str):
    self.conn = transport.connect(socket_path)
    self.conn.send({"kind": "hello", "protocol": transport.PROTOCOL_VERSION})
    ack = self.conn.recv()
    assert isinstance(ack, dict) and ack.get("kind") == "hello_ack", ack
    self.ack = ack
    self._id = 0

  def rpc(self, method: str, params: dict | None = None) -> dict:
    self._id += 1
    self.conn.send({"kind": "rpc", "id": self._id, "method": method, "params": params or {}})
    while True:
      msg = self.conn.recv()
      assert msg is not None, "server closed the connection"
      if msg.get("kind") == "rpc_result" and msg.get("id") == self._id:
        return msg

  def close(self) -> None:
    self.conn.close()


def _run_client(socket_path: str, cfg, params: dict):
  """run_policy_client in a thread; returns (thread, result-dict)."""
  result: dict = {}

  def target():
    try:
      result["summary"] = run_policy_client(
        socket_path, cfg, session_params=params, echo=lambda _s: None)
    except Exception as exc:                                # noqa: BLE001
      result["error"] = exc

  t = threading.Thread(target=target, daemon=True, name="test-client")
  t.start()
  return t, result


def _status(srv: RuntimeServer, socket_path: str) -> dict:
  ctl = RawClient(socket_path)
  try:
    assert ctl.rpc("status")["ok"]
    return ctl.rpc("status")["result"]
  finally:
    ctl.close()


# -- sessions -------------------------------------------------------------------


def test_session_streams_actions_records_and_brakes_on_end(server, tmp_path, fake_rerun):
  cfg = _cfg(tmp_path)
  sock = str(tmp_path / "runtime.sock")

  t, res = _run_client(sock, cfg, {"policy": "sine_sweep", "duration_s": 0.4})
  assert _wait_for(lambda: server._session is not None), "session never started"
  mid = _status(server, sock)
  assert mid["session"] is not None and mid["session"]["policy"] == "sine_sweep"
  assert mid["control_running"] and mid["ticks"] > 0

  t.join(timeout=10)
  assert "error" not in res, f"client failed: {res.get('error')}"
  summary = res["summary"]
  assert summary["end_reason"] == "duration"
  assert summary["recording"] and summary["recording"].endswith(".rrd")

  # After the session: arm braked (holding, backend NOT torn down), control
  # loop still alive, actions actually flowed, and the episode was recorded.
  assert _wait_for(lambda: server._session is None)
  st = _status(server, sock)
  assert st["mode"] == "braked"
  assert st["control_running"]
  assert st["session"] is None
  assert st["channel_seq"] > 0, "no actions reached the control channel"
  assert st["ticks"] > mid["ticks"]
  assert fake_rerun.rec.saved_path == summary["recording"]
  assert len(policy_step_rows(fake_rerun.rec)) > 0, "no policy observations were recorded"


def test_a_second_session_releases_the_braked_control_loop(server, tmp_path):
  cfg = _cfg(tmp_path)
  sock = str(tmp_path / "runtime.sock")

  t1, res1 = _run_client(sock, cfg, {"policy": "sine_sweep", "duration_s": 0.3})
  t1.join(timeout=10)
  assert "error" not in res1, f"first client failed: {res1.get('error')}"
  assert _wait_for(lambda: server._session is None)
  assert server.plant.control_loop.mode.value == "braked"

  seq_before = server.plant.channel.seq
  t2, res2 = _run_client(sock, cfg, {"policy": "sine_sweep", "duration_s": 0.3})
  assert _wait_for(lambda: server._session is not None)
  # the new session released BRAKED -> NORMAL
  assert _wait_for(lambda: server.plant.control_loop.mode.value == "normal")
  t2.join(timeout=10)
  assert "error" not in res2, f"second client failed: {res2.get('error')}"
  assert server.plant.channel.seq > seq_before
  # same plant throughout: the backend was never rebuilt or stopped
  assert server.plant.control_loop.running


def test_concurrent_second_session_is_rejected(server, tmp_path):
  cfg = _cfg(tmp_path)
  sock = str(tmp_path / "runtime.sock")
  t, res = _run_client(sock, cfg, {"policy": "sine_sweep", "duration_s": 1.0})
  assert _wait_for(lambda: server._session is not None)
  ctl = RawClient(sock)
  try:
    r = ctl.rpc("session.start", {"policy": "other"})
    assert not r["ok"] and "already active" in r["error"]
  finally:
    ctl.close()
  t.join(timeout=10)


def test_stop_during_startup_cannot_leave_a_policy_thread_running(server, tmp_path, monkeypatch):
  starting = threading.Event()
  resume = threading.Event()
  start = PolicyLoop.start

  def delayed_start(loop):
    starting.set()
    assert resume.wait(5)
    start(loop)

  monkeypatch.setattr(PolicyLoop, "start", delayed_start)
  sock = str(tmp_path / "runtime.sock")
  ctl = RawClient(sock)
  client, result = _run_client(sock, _cfg(tmp_path), {})
  assert starting.wait(5)
  loop = server._session.loop
  stopped = threading.Event()

  def stop():
    ctl.rpc("session.stop")
    stopped.set()

  stopper = threading.Thread(target=stop, daemon=True)
  stopper.start()
  try:
    assert not stopped.wait(0.1)
  finally:
    resume.set()
    stopper.join(timeout=5)
    client.join(timeout=5)
    ctl.close()
  assert stopped.is_set()
  assert result["summary"]["end_reason"] == "session.stop"
  assert not loop.running


def test_client_disconnect_ends_session_and_holds(server, tmp_path):
  """A crashed client must not leave the policy loop running: the session ends,
  the control loop brakes and holds (backend stays connected -> torque on)."""
  sock = str(tmp_path / "runtime.sock")

  conn = transport.connect(sock)
  conn.send({"kind": "hello", "protocol": transport.PROTOCOL_VERSION})
  assert conn.recv()["kind"] == "hello_ack"
  conn.send({"kind": "rpc", "id": 1, "method": "session.start",
             "params": {"policy": "sine_sweep", "duration_s": None}})
  assert _wait_for(lambda: server._session is not None)
  # simulate a crash: vanish without session.stop
  conn._sock.close()   # abrupt close, no clean EOF frame handling on our side

  assert _wait_for(lambda: server._session is None), "session did not end on disconnect"
  assert _wait_for(lambda: server.plant.control_loop.mode.value == "braked")
  assert server.plant.control_loop.running, "control loop must survive a client crash"
  assert server.plant.backend is not None


# -- control RPCs -----------------------------------------------------------------


def test_estop_release_and_status_rpcs(server, tmp_path):
  cfg = _cfg(tmp_path)
  sock = str(tmp_path / "runtime.sock")
  t, res = _run_client(sock, cfg, {"policy": "sine_sweep", "duration_s": 2.0})
  assert _wait_for(lambda: server._session is not None)
  ctl = RawClient(sock)
  try:
    r = ctl.rpc("estop", {"timeout": 2.0})
    assert r["ok"] and r["result"]["mode"] == "estop"
    assert server.plant.control_loop.mode.value == "estop"

    r = ctl.rpc("release", {"timeout": 2.0})
    assert r["ok"] and r["result"]["mode"] == "normal"

    st = ctl.rpc("status")["result"]
    assert st["session"]["policy"] == "sine_sweep"
    assert st["q"] is not None and len(st["q"]) == 6

    r = ctl.rpc("session.stop")
    assert r["ok"]
  finally:
    ctl.close()
  t.join(timeout=10)
  assert _wait_for(lambda: server._session is None)
  assert server.plant.control_loop.mode.value == "braked"


def test_config_rpc_returns_startup_config(server, tmp_path):
  ctl = RawClient(str(tmp_path / "runtime.sock"))
  try:
    r = ctl.rpc("config")
    assert r["ok"] and "control_loop" in r["result"]["runtime_yaml"]
  finally:
    ctl.close()


def test_unknown_session_options_are_rejected_before_start(server, tmp_path):
  ctl = RawClient(str(tmp_path / "runtime.sock"))
  try:
    r = ctl.rpc("session.start", {"duration": 1})
    assert not r["ok"] and "duration" in r["error"]
    assert server._session is None
  finally:
    ctl.close()


def test_set_rpc_live_config_and_boot_fixed_keys_rejected(server, tmp_path):
  sock = str(tmp_path / "runtime.sock")
  ctl = RawClient(sock)
  try:
    r = ctl.rpc("set", {"key": "read.budget_s", "value": 0.005})
    assert r["ok"], r
    assert server.plant.control_loop.budget_s == 0.005

    r = ctl.rpc("set", {"key": "safety.max_velocity", "value": 0.7})
    assert r["ok"], r
    assert server.plant.control_loop._traj_cfg.v_max.max() == 0.7
    assert server.cfg.runtime.control_loop.safety.max_velocity != 0.7

    r = ctl.rpc("set", {"key": "safety.max_velocity", "value": -1})
    assert not r["ok"]
    assert server.plant.control_loop._traj_cfg.v_max.max() == 0.7

    # boot-fixed / unknown keys are refused
    r = ctl.rpc("set", {"key": "control_loop.joint_limits.lower", "value": [0.0] * 6})
    assert not r["ok"]
    r = ctl.rpc("set", {"key": "read.budget_s", "value": -1.0})
    assert not r["ok"]
    r = ctl.rpc("set", {"key": "nonsense.key", "value": 1})
    assert not r["ok"]
  finally:
    ctl.close()


def test_invalid_workspace_update_preserves_the_active_box(server):
  loop = server.plant.control_loop
  ok, detail = loop.request_config({"safety.workspace": [[-1] * 3, [1] * 3]})
  assert ok, detail
  original = loop._workspace
  assert original is not None
  for box in (None, [[2] * 3, [3] * 3]):
    ok, _ = loop.request_config({"safety.workspace": box})
    assert not ok
    assert loop._workspace is original


def test_set_policy_rate_during_session(server, tmp_path):
  cfg = _cfg(tmp_path)
  sock = str(tmp_path / "runtime.sock")
  t, res = _run_client(sock, cfg, {"policy": "sine_sweep", "duration_s": 1.5})
  assert _wait_for(lambda: server._session is not None)
  ctl = RawClient(sock)
  try:
    r = ctl.rpc("set", {"key": "policy_rate_hz", "value": 25.0})
    assert r["ok"] and r["result"]["rate_hz"] == 25.0
    assert _wait_for(lambda: abs(server._session.loop.rate_hz - 25.0) < 1e-9)
    # without a session the key is meaningless
    r = ctl.rpc("session.stop")
    assert r["ok"]
    assert _wait_for(lambda: server._session is None)
    r = ctl.rpc("set", {"key": "policy_rate_hz", "value": 10.0})
    assert not r["ok"]
  finally:
    ctl.close()
  t.join(timeout=10)


def test_live_config_in_session_start_params(server, tmp_path):
  cfg = _cfg(tmp_path)
  sock = str(tmp_path / "runtime.sock")
  t, res = _run_client(sock, cfg, {
    "policy": "sine_sweep", "duration_s": 0.3,
    "live_config": {"read.budget_s": 0.003},
  })
  t.join(timeout=10)
  assert "error" not in res, f"client failed: {res.get('error')}"
  assert server.plant.control_loop.budget_s == 0.003
  # a rejected live_config aborts the session start
  ctl = RawClient(sock)
  try:
    r = ctl.rpc("session.start", {"policy": "x", "live_config": {
      "read.budget_s": 0.007, "read.stale_hold_s": -1,
    }})
    assert not r["ok"]
    assert server._session is None
    assert server.plant.control_loop.budget_s == 0.003
  finally:
    ctl.close()
