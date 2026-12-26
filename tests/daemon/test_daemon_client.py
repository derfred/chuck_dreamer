"""The Python client against a real daemon. What the daemon itself decides is
tested in ``rust/daemon/tests``; here it is that both speak the same protocol."""

from __future__ import annotations

import socket
import struct
import subprocess
import threading
import time

import numpy as np
import pytest

from chuck_dreamer.daemon import Daemon, DaemonError, SessionEnded, protocol

from .chuckd import ROOT, wait_until


def test_discovery_names_what_a_session_can_ask_for(sock):
  with Daemon(sock) as daemon:
    info = daemon.info
    assert info["protocol"] == protocol.VERSION
    assert info["action_spaces"] == ["joints", "cartesian/arm"]
    assert info["default_profile"] == "careful"
    assert info["safety_profiles"]["careful"]["workspace"]["upper"] == [0.45, 0.20, 0.30]
    assert info["safety_profiles"]["unboxed"]["workspace"] is None
    obs = daemon.observe()
    assert set(obs.data) == set(info["modalities"])
    for name, about in info["modalities"].items():
      assert list(obs[name].shape) == about["shape"]
      assert obs[name].dtype == np.dtype(about["dtype"].replace("f64", "float64"))
      assert 0 <= obs.age_s[name] < 1


def test_the_robot_is_what_the_daemon_offers(sock):
  with Daemon(sock) as daemon:
    robot = daemon.robot
  assert robot.arm.joints[-1] == "gripper" and robot.arm.upper[-1] == 1.75
  assert robot.modalities["tip/arm"].shape == (3,) and robot.modalities["tip/arm"].frame == "arm"
  assert robot.cameras == {} and robot.action_spaces == ("joints", "cartesian/arm")
  assert robot.profile is robot.profiles["careful"] and robot.profile.description == "slow, inside the box"
  np.testing.assert_array_equal(robot.profile.workspace.upper, [0.45, 0.20, 0.30])
  assert robot.profiles["unboxed"].workspace is None
  with pytest.raises(ValueError):
    robot.arm.home[0] = 1


def test_the_reported_tip_is_the_one_of_the_python_model(sock):
  pytest.importorskip("pinocchio")
  from chuck_dreamer.common.fk import FK

  with Daemon(sock) as daemon:
    obs = daemon.observe()
  fk = FK(ROOT / "assets/urdf/SO101/so101_new_calib.urdf")
  np.testing.assert_allclose(obs["tip/arm"], fk(obs["joints"][:5]), atol=1e-9)


def test_a_policy_drives_the_arm_to_its_target(sock):
  with Daemon(sock) as daemon:
    with daemon.session("test", rate_hz=20, profile="unboxed") as arm:
      assert (arm.profile, arm.recording) == ("unboxed", None)
      np.testing.assert_array_equal(arm.start_q, arm.home_q)
      goal = arm.home_q + [0.2, 0, 0, 0, 0, 0.1]
      times = []
      for obs in arm.steps():
        times.append(obs.t)
        assert arm.act(obs, goal).accepted
        arm.log(obs, value=0.5, step=len(times), note="ok", image=np.zeros((2, 3, 3), np.uint8))
        if np.allclose(obs["joints"], goal, atol=1e-3):
          break
        assert obs.t < 5
      assert np.median(np.diff(times)) == pytest.approx(0.05, abs=0.02)
    assert daemon.status()["session"] is None
    with pytest.raises(SessionEnded):
      arm.observe()


def test_a_line_of_text_needs_a_level_and_a_past(sock):
  with Daemon(sock) as daemon, daemon.session("test", rate_hz=10) as arm:
    obs = arm.observe()
    arm.record(obs, {}, [{"level": "warn", "text": "hm", "age_s": 0.5}])
    for line in ({"level": "loud", "text": "hm"}, {"level": "info", "text": "hm", "age_s": -1.0}):
      with pytest.raises(DaemonError) as e:
        arm.record(obs, {}, [line])
      assert e.value.code == "bad_request"


@pytest.mark.parametrize("given, sent", [("int32", "i64"), ("uint16", "i64"), ("float16", "f32"), ("uint8", "u8"), ("bool", "bool")])
def test_arrays_are_sent_as_a_type_that_holds_them(given, sent):
  message = protocol.encode_array(np.ones(3, given))
  assert message["dtype"] == sent
  np.testing.assert_array_equal(protocol.decode_array(message), np.ones(3))


def test_errors_have_codes_and_leave_the_connection_usable(sock):
  with Daemon(sock) as daemon, Daemon(sock) as other:
    with pytest.raises(DaemonError, match="careful") as e:
      daemon.session("test", rate_hz=10, profile="fast")
    assert e.value.code == "unknown_profile"
    with pytest.raises(DaemonError) as e:
      daemon.request("observe", modalitys=[])
    assert e.value.code == "bad_request"
    with daemon.session("test", rate_hz=10) as arm:
      with pytest.raises(DaemonError, match="test") as e:
        other.session("other", rate_hz=10)
      assert e.value.code == "busy"
      obs = arm.observe()
      with pytest.raises(DaemonError) as e:
        arm.act(obs, np.full(6, np.nan))
      assert e.value.code == "invalid_action"
      with pytest.raises(DaemonError) as e:
        arm.act(obs, pos=[0.2, 0, 0.1], jaw=0.1)
      assert e.value.code == "invalid_action"
      assert arm.act(obs, arm.home_q).accepted
      assert arm.act(obs, arm.home_q).reason == "stale_observation"


def test_steps_wait_out_a_pause(sock):
  with Daemon(sock) as daemon, Daemon(sock) as operator:
    with daemon.session("test", rate_hz=20) as arm:
      steps = arm.steps()
      before = next(steps)
      assert operator.pause()["paused"]
      assert arm.act(before, arm.home_q).reason == "paused"
      threading.Timer(0.5, operator.resume).start()
      t0 = time.monotonic()
      after = next(steps)
      assert time.monotonic() - t0 > 0.3
      assert not after.paused and after.t - before.t < 0.3
      assert arm.act(after, arm.home_q).accepted


def test_an_estop_ends_the_loop_with_its_reason(sock):
  with Daemon(sock) as daemon, Daemon(sock) as operator:
    with pytest.raises(SessionEnded, match="hand in the way"):
      with daemon.session("test", rate_hz=20) as arm:
        for i, obs in enumerate(arm.steps()):
          if i == 2:
            operator.estop("hand in the way")
          else:
            arm.act(obs, arm.home_q)
    with pytest.raises(DaemonError) as e:
      daemon.session("test", rate_hz=20)
    assert e.value.code == "estopped"
    assert operator.release(operator.status()["estop"]["id"])["mode"] == "braked"
    daemon.session("test", rate_hz=20).end()


def test_hanging_up_ends_the_session(sock):
  with Daemon(sock) as operator:
    daemon = Daemon(sock)
    daemon.session("test", rate_hz=20)
    daemon.close()
    wait_until(lambda: operator.status()["session"] is None, "the session to end")
    assert "lost" in operator.status()["last_session"]["reason"]


def test_a_policy_error_is_not_hidden_by_a_lost_connection(sock):
  daemon = Daemon(sock)
  with pytest.raises(ZeroDivisionError):
    with daemon.session("test", rate_hz=20):
      daemon.close()
      raise ZeroDivisionError


def test_requests_may_be_sent_ahead_and_garbage_only_hurts_its_sender(sock):
  with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(5)
    s.connect(str(sock))
    for i in range(5):
      protocol.send(s, {"id": i, "op": "status"})
    assert [protocol.receive(s)["id"] for _ in range(5)] == list(range(5))
    s.sendall(struct.pack("<I", 1) + b"\xc1")
    assert protocol.receive(s)["error"]["code"] == "bad_request"
    s.sendall(struct.pack("<I", 0xFFFFFFFF))
    with pytest.raises(ConnectionError):
      protocol.receive(s)
  Daemon(sock).close()


def test_the_daemon_ends_in_order_and_runs_once(start):
  chuckd = start()
  second = subprocess.run([str(chuckd.binary), str(chuckd.file)], capture_output=True, text=True, timeout=10)
  assert second.returncode == 1 and "already answers" in second.stderr
  with chuckd.connect() as daemon:
    daemon.session("test", rate_hz=20)
    assert chuckd.stop() == 0
    assert not chuckd.sock.exists()
    with pytest.raises(OSError):
      daemon.status()


@pytest.mark.parametrize("dtype", ["?", "u1", "<i8", "<f4", "<f8", ">f8"])
def test_arrays_survive_the_trip(dtype):
  a = np.arange(6).reshape(2, 3).astype(dtype)
  b = protocol.decode_array(protocol.encode_array(a))
  np.testing.assert_array_equal(a, b)


def test_an_array_type_the_daemon_does_not_know_is_refused():
  with pytest.raises(TypeError, match="complex"):
    protocol.encode_array(np.zeros(2, complex))
