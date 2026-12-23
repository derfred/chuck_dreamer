"""The Feetech backend against six emulated servos on a pseudo-terminal.

Everything is real here except the servos: lerobot opens the port, checks and
configures the motors, and the native driver takes the port over. What the
pty cannot show is timing, and USB adapters.
"""

from __future__ import annotations

import os
import select
import threading
import time
import tty
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.control_loop import ControlLoop
from chuck_dreamer.runtime.control_state import FaultFlags
from chuck_dreamer.runtime.feetech_backend import FeetechBackend
from chuck_dreamer.runtime.telemetry import TelemetryQueue

pytest.importorskip("lerobot.motors.motors_bus")
from lerobot.motors import MotorCalibration  # noqa: E402

_LOWER = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
_UPPER = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])
_POSE  = np.array([0.5, -1.0, 1.0, 0.3, -0.4, 0.7])

# STS3215 control table and protocol
_MODEL, _TORQUE, _GOAL, _POSITION                 = 3, 40, 42, 56
_PING, _READ, _WRITE, _SYNC_READ, _SYNC_WRITE     = 1, 2, 3, 0x82, 0x83
_BROADCAST                                        = 0xFE


class _Servos:
  """Six ideal STS3215 on a pty: a servo under torque is at its goal at once."""

  def __init__(self) -> None:
    self._master, slave = os.openpty()
    tty.setraw(slave)
    self._slave    = slave              # keeps the pty alive between two openings
    self.port      = os.ttyname(slave)
    self.mem       = {i: bytearray(256) for i in range(1, 7)}
    self.log: list[tuple[int, int, bytes]] = []        # (id, addr, data) of every write
    self.muted     = False
    for m in self.mem.values():
      m[_MODEL:_MODEL + 2]       = (777).to_bytes(2, "little")
      m[_POSITION:_POSITION + 2] = (2048).to_bytes(2, "little")
      m[62], m[63]               = 120, 31              # 12 V, 31 C
    self._stop   = threading.Event()
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def close(self) -> None:
    self._stop.set()
    self._thread.join()
    os.close(self._master)
    os.close(self._slave)

  def goals(self) -> list[int]:
    return [int.from_bytes(m[_GOAL:_GOAL + 2], "little") for m in self.mem.values()]

  def _run(self) -> None:
    buf = b""
    while not self._stop.is_set():
      if select.select([self._master], [], [], 0.05)[0]:
        buf += os.read(self._master, 4096)
      while len(buf) >= 4 and len(buf) >= 4 + buf[3]:
        packet, buf = buf[:4 + buf[3]], buf[4 + buf[3]:]
        assert packet[:2] == b"\xff\xff" and packet[-1] == self._checksum(packet[2:-1])
        if not self.muted:
          self._execute(packet[2], packet[4], packet[5:-1])

  @staticmethod
  def _checksum(body: bytes) -> int:
    return ~sum(body) & 0xFF

  def _answer(self, id_: int, data: bytes = b"") -> None:
    body = bytes([id_, len(data) + 2, 0]) + data
    os.write(self._master, b"\xff\xff" + body + bytes([self._checksum(body)]))

  def _execute(self, id_: int, instruction: int, p: bytes) -> None:
    if instruction == _PING:
      for i in self.mem if id_ == _BROADCAST else [id_]:
        self._answer(i)
    elif instruction == _READ:
      self._answer(id_, bytes(self.mem[id_][p[0]:p[0] + p[1]]))
    elif instruction == _SYNC_READ:
      for i in p[2:]:
        self._answer(i, bytes(self.mem[i][p[0]:p[0] + p[1]]))
    elif instruction == _WRITE:
      self._store(id_, p[0], p[1:])
      self._answer(id_)
    elif instruction == _SYNC_WRITE:
      size = p[1] + 1
      for at in range(2, len(p), size):
        self._store(p[at], p[0], p[at + 1:at + size])
    else:
      raise AssertionError(f"unexpected instruction {instruction:#x}")

  def _store(self, id_: int, addr: int, data: bytes) -> None:
    m = self.mem[id_]
    m[addr:addr + len(data)] = data
    self.log.append((id_, addr, data))
    if addr == _GOAL and m[_TORQUE]:
      m[_POSITION:_POSITION + 2] = data[:2]


@pytest.fixture
def servos():
  s = _Servos()
  yield s
  s.close()


def _backend(servos, transport, **kw):
  b    = FeetechBackend(port=servos.port, lower=_LOWER, upper=_UPPER, home_qpos=np.zeros(6),
                        calibrate=False, transport=transport, **kw)
  make = b._make_follower

  def calibrated():
    follower = make()
    follower.bus.calibration = {
      name: MotorCalibration(id=motor.id, drive_mode=0, homing_offset=0, range_min=700 + 10 * motor.id, range_max=3300)
      for name, motor in follower.bus.motors.items()}
    return follower

  b._make_follower = calibrated
  return b


def _torque(servos) -> list[int]:
  return [m[_TORQUE] for m in servos.mem.values()]


def test_native_measures_and_commands(servos):
  b = _backend(servos, "native", slow_decimation=1)
  b.start()
  b.write_positions(_POSE)
  # A sync-write is not answered; the read that follows it is processed after it.
  st = b.read_state()
  np.testing.assert_allclose(st.q, _POSE, atol=2e-3)
  assert st.faults == FaultFlags.NONE
  np.testing.assert_allclose(st.volt, 12.0)
  np.testing.assert_allclose(st.temp, 31.0)
  assert st.curr is not None
  b.stop()


def test_both_transports_agree(servos):
  """Same counts, same radians, same goals: the calibration is applied alike."""
  rng   = np.random.default_rng(0)
  poses = rng.uniform(_LOWER, _UPPER, (20, 6))
  seen  = {}
  for transport in ("lerobot", "native"):
    b = _backend(servos, transport)
    b.start()
    seen[transport] = []
    for q in poses:
      b.write_positions(q)
      seen[transport].append((b.read_state().q, servos.goals()))
    b.stop()
  for (q_a, goals_a), (q_b, goals_b) in zip(seen["lerobot"], seen["native"], strict=True):
    np.testing.assert_allclose(q_a, q_b, atol=1e-9)
    assert goals_a == goals_b


def test_the_control_loop_drives_the_servos(servos):
  b = _backend(servos, "native")
  b.start()
  cfg = OmegaConf.create({"policy_rate_hz": 10, "control_loop": {
    "rate_hz": 100, "safety": {"max_velocity": 10.0, "max_acceleration": 100.0}}})
  channel, telemetry = ControlChannel(), TelemetryQueue()
  loop = ControlLoop(cfg, b, channel, telemetry)
  loop.start()
  channel.publish(Action(SimpleNamespace(t=0.0), q=_POSE))
  deadline = time.monotonic() + 5.0
  while np.abs(b.last_positions() - _POSE).max() > 5e-3 and time.monotonic() < deadline:
    time.sleep(0.01)
  loop.stop()
  b.stop()
  np.testing.assert_allclose(channel.state().q, _POSE, atol=5e-3)
  assert not [r for r in telemetry.drain() if r.event in ("read_degraded", "control_failed")]


def test_the_torque_stays_on_through_the_handover(servos):
  b = _backend(servos, "native")
  b.start()
  # lerobot switches the torque off to configure the servos, and back on.
  # Nothing may switch it off after that.
  assert _torque(servos) == [1] * 6
  torque_writes = [d[0] for _, addr, d in servos.log if addr == _TORQUE]
  assert torque_writes[-6:] == [1] * 6
  b.stop()


@pytest.mark.parametrize("limp", [True, False])
@pytest.mark.parametrize("transport", ["lerobot", "native"])
def test_stop_leaves_the_torque_as_configured(servos, transport, limp):
  b = _backend(servos, transport, disable_torque_on_disconnect=limp)
  b.start()
  b.stop()
  assert _torque(servos) == [0 if limp else 1] * 6
  with pytest.raises(RuntimeError, match="before start"):
    b.read_state()


def test_the_arm_can_be_started_again(servos):
  b = _backend(servos, "native")
  for _ in range(2):
    b.start()
    assert b.read_state().faults == FaultFlags.NONE
    b.stop()


def test_a_silent_bus_is_a_flag_and_recovers(servos):
  b = _backend(servos, "native")
  b.start()
  q = b.last_positions()
  servos.muted = True
  st = b.read_state()
  assert st.faults & FaultFlags.BUS_ERROR
  np.testing.assert_array_equal(st.q, q)
  servos.muted = False
  time.sleep(0.05)
  assert b.read_state().faults == FaultFlags.NONE
  b.stop()


def test_a_failed_handover_ends_as_lerobot_would_have(servos, monkeypatch):
  b = _backend(servos, "native")
  monkeypatch.setattr(b, "_schedule", {})               # refused by the driver
  with pytest.raises((KeyError, TypeError, ValueError)):
    b.start()
  assert _torque(servos) == [0] * 6                     # not left stiff with nobody on the bus
  with pytest.raises(RuntimeError, match="before start"):
    b.read_state()


@pytest.mark.parametrize("kw", [{"use_degrees": False}, {"max_relative_target": 5.0}, {"transport": "usb"}])
def test_what_the_native_transport_cannot_do_is_refused(kw):
  with pytest.raises(ValueError, match="transport"):
    FeetechBackend(port="/dev/null", lower=_LOWER, upper=_UPPER, home_qpos=np.zeros(6), **{"transport": "native", **kw})
