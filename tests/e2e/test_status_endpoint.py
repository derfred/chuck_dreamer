"""The HTTP status endpoint, watched through a run the way the supervisor does."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from chuck_dreamer.runtime.harness import Runtime

from .harness import pose, running, shove, sim_config, wait_until

OUTSIDE = pose(pan=1.0, lift=0.8, elbow=-0.8)          # tip beyond the example box's y- wall


def _config(tmp_path, port: int = 0, **runtime):
  return sim_config(tmp_path, groups=["safety=example_box"], runtime={
    "status_server": {"enabled": True, "port": port}, **runtime})


def _get(rt, path: str = "/state"):
  host, port = rt.status_server.address
  with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=2.0) as r:
    return json.load(r)


def test_the_endpoint_follows_the_arm_through_a_breach_and_back(tmp_path):
  with running(_config(tmp_path)) as rt:
    assert _get(rt, "/healthz") == {"status": "ok"}
    first = wait_until(lambda: (s := _get(rt))["arm"]["ticks"] > 0 and s, what="ticks")
    assert first["state"] == "active"
    assert first["arm"]["mode"] == "normal" and first["arm"]["breach"] is None and first["arm"]["faults"] == []

    shove(rt, OUTSIDE)
    stopped = wait_until(lambda: (s := _get(rt))["state"] == "stopped" and s, what="the stop")
    assert stopped["arm"]["mode"] == "estop"
    assert stopped["arm"]["breach"]["outside_by_m"] > 0.003
    assert stopped["arm"]["breach"]["ee_pos"][1] < -0.2

    shove(rt, pose())
    assert rt.control_loop.release(timeout=2.0)
    healthy = _get(rt)
    assert healthy["state"] == "active" and healthy["arm"]["breach"] is None
    assert healthy["arm"]["ticks"] > first["arm"]["ticks"]


def test_servo_faults_are_listed(tmp_path):
  hot = {"params": {"dynamics": {"temperature_c": 80.0, "voltage_v": 7.0}}}
  with running(_config(tmp_path, backend=hot)) as rt:
    faults = wait_until(lambda: _get(rt)["arm"]["faults"], what="faults")
  assert faults == ["OVER_TEMP", "UNDER_VOLT"]


def test_the_endpoint_cannot_move_or_stop_the_arm(tmp_path):
  with running(_config(tmp_path)) as rt:
    host, port = rt.status_server.address
    for path in ("/state", "/control/stop", "/control/resume"):
      with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(f"http://{host}:{port}{path}", data=b"{}", timeout=2.0)
      assert err.value.code == 501
    assert _get(rt)["state"] == "active"


def test_the_port_is_released_after_the_run(tmp_path):
  with running(_config(tmp_path / "a")) as rt:
    _, port = rt.status_server.address
    with pytest.raises(OSError):                       # taken: refused before anything starts
      Runtime(_config(tmp_path / "b", port=port))
  with pytest.raises(urllib.error.URLError):
    _get(rt)
  with running(_config(tmp_path / "c", port=port)) as again:
    assert _get(again, "/healthz") == {"status": "ok"}
