"""The runtime's read-only HTTP status endpoint (``runtime.status_server``)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.control_loop import BreachRecord, ControlLoop, LoopStatus
from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.control_state import ControlState, FaultFlags
from chuck_dreamer.runtime.status_server import (
  StatusServer, build_status_server, fault_names, status_payload,
)
from chuck_dreamer.runtime.telemetry import TelemetryQueue

_N = 6


def _get(server: StatusServer, path: str) -> tuple[int, dict]:
  host, port = server.address
  try:
    with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=2.0) as r:
      return r.status, json.loads(r.read())
  except urllib.error.HTTPError as e:
    return e.code, json.loads(e.read())


@pytest.fixture
def serve():
  servers: list[StatusServer] = []

  def _serve(status) -> StatusServer:
    s = StatusServer(status, host="127.0.0.1", port=0)
    s.start()
    servers.append(s)
    return s

  yield _serve
  for s in servers:
    s.stop()


@pytest.mark.parametrize("mode, state", [
  (ControlMode.NORMAL, "active"),
  (ControlMode.BRAKING, "paused"),
  (ControlMode.BRAKED, "paused"),
  (ControlMode.ESTOP, "stopped"),
])
def test_mode_maps_onto_the_jetson_state(mode, state):
  body = status_payload(LoopStatus(mode=mode, faults=FaultFlags.NONE, breach=None, ticks=3))
  assert body == {"state": state, "arm": {"mode": mode.value, "faults": [], "breach": None, "ticks": 3}}


def test_faults_are_listed_by_name():
  assert fault_names(FaultFlags.NONE) == []
  assert fault_names(FaultFlags.OVER_TEMP | FaultFlags.UNDER_VOLT) == ["OVER_TEMP", "UNDER_VOLT"]


def test_state_serves_the_breach(serve):
  breach = BreachRecord(ee_pos=(0.1, 0.2, 0.3), outside_by_m=0.03, tick=7, t_wall=123.0)
  server = serve(lambda: LoopStatus(ControlMode.ESTOP, FaultFlags.OVER_LOAD, breach, 9))
  code, body = _get(server, "/state")
  assert code == 200
  assert body == {"state": "stopped", "arm": {
    "mode": "estop", "faults": ["OVER_LOAD"], "ticks": 9,
    "breach": {"ee_pos": [0.1, 0.2, 0.3], "outside_by_m": 0.03, "tick": 7, "t_wall": 123.0}}}


def test_healthz_and_unknown_paths(serve):
  server = serve(lambda: LoopStatus(ControlMode.NORMAL, FaultFlags.NONE, None, 0))
  assert _get(server, "/healthz") == (200, {"status": "ok"})
  assert _get(server, "/nope")[0] == 404


def test_there_are_no_control_routes(serve):
  server = serve(lambda: LoopStatus(ControlMode.ESTOP, FaultFlags.NONE, None, 0))
  host, port = server.address
  req = urllib.request.Request(f"http://{host}:{port}/control/resume", data=b"", method="POST")
  with pytest.raises(urllib.error.HTTPError) as exc:
    urllib.request.urlopen(req, timeout=2.0)
  assert exc.value.code == 501   # BaseHTTPRequestHandler: no do_POST


def test_a_failing_snapshot_is_a_500_not_a_dead_server(serve):
  def boom():
    raise RuntimeError("nope")
  server = serve(boom)
  assert _get(server, "/state")[0] == 500
  assert _get(server, "/healthz")[0] == 200


def test_disabled_by_default():
  assert build_status_server(OmegaConf.create({"enabled": False, "host": "127.0.0.1", "port": 0}), lambda: None) is None
  assert build_status_server(None, lambda: None) is None


def test_serves_a_live_control_loop():
  cfg = OmegaConf.create({
    "policy_rate_hz": 10,
    "control_loop": {
      "rate_hz": 200.0,
      "safety": {"max_velocity": 1.5, "max_acceleration": 3.0, "coast_to_stop_time": 0.1},
      "read": {"budget_s": "max", "stale_hold_s": 0.1},
    },
  })
  backend = FakeBackend(_N, lower=np.full(_N, -2.0), upper=np.full(_N, 2.0))
  channel = ControlChannel()
  loop    = ControlLoop(cfg, backend, channel, TelemetryQueue())
  server  = build_status_server(OmegaConf.create({"enabled": True, "host": "127.0.0.1", "port": 0}), loop.status)
  assert server is not None
  backend.start()
  loop.start()
  server.start()
  try:
    deadline = time.monotonic() + 1.0
    while loop.ticks == 0 and time.monotonic() < deadline:
      time.sleep(0.005)
    code, body = _get(server, "/state")
    assert code == 200
    assert body["state"] == "active"
    assert body["arm"]["mode"] == "normal"
    assert body["arm"]["ticks"] > 0

    assert loop.request_estop()
    assert _get(server, "/state")[1]["state"] == "stopped"

    # Faults come from the latest published control state.
    channel.publish_state(ControlState(now=0.0, q=np.zeros(_N), faults=FaultFlags.OVER_TEMP))
    assert "OVER_TEMP" in loop.status().faults.name
  finally:
    server.stop()
    loop.stop()
    backend.stop()
