"""Six STS3215 servos as they appear on their bus: registers and packets."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .motion import Servo, ServoDynamics

JOINTS    = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MAX_COUNT = 4095

_BROADCAST = 254
_PING, _READ, _WRITE, _SYNC_READ, _SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83

# Registers below this one are kept without power, if written while unlocked.
_EEPROM_END = 40

# As they come from the factory, where that is not 0. Not what a driver wants,
# so that one which does not set them up stands out.
_FACTORY = {
  "model_number": 777, "return_delay_time": 250, "max_position_limit": MAX_COUNT, "max_torque_limit": 1000,
  "phase": 0x1C, "p_coefficient": 32, "d_coefficient": 32, "protection_current": 500, "overload_torque": 80,
  "lock": 1,
}


@dataclass(frozen=True)
class Calibration:
  """lerobot's calibration of the arm, and what its jaw range means in radians."""

  id:            tuple[int, ...]
  homing_offset: tuple[int, ...]
  range_min:     tuple[int, ...]
  range_max:     tuple[int, ...]
  drive_mode:    tuple[int, ...]
  jaw:           tuple[float, float]

  @classmethod
  def load(cls, path: Path, jaw: tuple[float, float]) -> Calibration:
    servos = [json.loads(path.read_text())[joint] for joint in JOINTS]
    fields = ("id", "homing_offset", "range_min", "range_max", "drive_mode")
    return cls(**{f: tuple(int(s[f]) for s in servos) for f in fields}, jaw=jaw)

  @staticmethod
  def write_example(path: Path) -> None:
    path.write_text(json.dumps({
      joint: {
        "id": i + 1, "drive_mode": 0, "homing_offset": (-1) ** i * 100 * (i + 1),
        "range_min": 2000 if joint == "gripper" else 0, "range_max": 3400 if joint == "gripper" else MAX_COUNT,
      } for i, joint in enumerate(JOINTS)}, indent=2))

  def _scale(self) -> tuple[np.ndarray, np.ndarray]:
    """``(offset, slope)`` of counts over radians."""
    lo, hi = np.array(self.range_min, float), np.array(self.range_max, float)
    slope  = np.full(6, MAX_COUNT / (2 * math.pi))
    offset = (lo + hi) / 2
    slope[5]  = (hi[5] - lo[5]) / (self.jaw[1] - self.jaw[0])
    offset[5] = lo[5] - self.jaw[0] * slope[5]
    if self.drive_mode[5]:
      slope[5]  = -slope[5]
      offset[5] = lo[5] + hi[5] - offset[5]
    return offset, slope

  def to_counts(self, q: Any) -> np.ndarray:
    offset, slope = self._scale()
    return np.asarray(offset + np.asarray(q, dtype=np.float64) * slope)

  def to_radians(self, counts: Any) -> np.ndarray:
    offset, slope = self._scale()
    return np.asarray((np.asarray(counts, dtype=np.float64) - offset) / slope)


class Arm(Protocol):
  """What moves when the servos do. Positions in counts, times on ``time.monotonic``."""

  def sample(self, t: float) -> dict[str, np.ndarray]:
    """``pos``, ``vel`` (a second), and ``load``, from -1 to 1, of each servo."""

  def set_goal(self, counts: np.ndarray, t: float) -> None: ...

  def hold(self, joints: list[bool]) -> None:
    """Which servos have torque."""

  def advance(self, t: float) -> None: ...

  def place(self, counts: np.ndarray) -> None:
    """Put it somewhere else."""


class WeightlessArm:
  """Goes where it is sent, and stays where it is let go of."""

  def __init__(self, counts: np.ndarray, dynamics: ServoDynamics | None = None) -> None:
    self._dyn    = dynamics or ServoDynamics()
    self._servos = [Servo(p, V=self._dyn.max_speed, A=self._dyn.acceleration) for p in np.clip(counts, 0, MAX_COUNT)]
    self._t      = time.monotonic()

  def sample(self, t: float) -> dict[str, np.ndarray]:
    self.advance(t)
    acc = np.array([s.acc for s in self._servos])
    return {"pos": np.array([s.pos for s in self._servos]), "vel": np.array([s.vel for s in self._servos]),
            "load": np.clip(acc / self._dyn.acceleration * self._dyn.load_at_max_accel, -1, 1)}

  def set_goal(self, counts: np.ndarray, t: float) -> None:
    self.advance(t)
    for servo, goal in zip(self._servos, np.clip(counts, 0, MAX_COUNT)):
      servo.goal = float(goal)

  def hold(self, joints: list[bool]) -> None:
    pass                             # `Servos` sends those without torque to where they are

  def advance(self, t: float) -> None:
    if t > self._t:
      for servo in self._servos:
        servo.advance(t - self._t)
      self._t = t

  def place(self, counts: np.ndarray) -> None:
    for servo, position in zip(self._servos, counts):
      servo.pos, servo.vel = float(position), 0.0


class Servos:
  """The arm behind its bus. Times are on ``time.monotonic``."""

  def __init__(self, calibration: Calibration, arm: Arm) -> None:
    import rustypot

    model = rustypot.find_model("sts3215")
    assert model is not None
    self._definition = model[1]
    self.calibration = calibration
    self.temperature = 30.0
    self.voltage     = 12.0
    self.arm         = arm
    #: Where the arm really was: ``(time, radians)`` whenever the bus was used.
    self.trace: deque[tuple[float, list[float]]] = deque(maxlen=100_000)
    #: How often a servo that was holding has let go.
    self.let_go = 0
    self._holding = [False] * 6
    self._eeprom = [bytearray(128) for _ in JOINTS]
    for i in range(6):
      for name, value in _FACTORY.items():
        self._store(self._eeprom[i], name, value)
      for name, value in (
        ("id", calibration.id[i]), ("homing_offset", calibration.homing_offset[i]),
        ("min_position_limit", calibration.range_min[i]), ("max_position_limit", calibration.range_max[i]),
      ):
        self._store(self._eeprom[i], name, value)
    self.power_on()

  def power_on(self) -> None:
    """As after a power cut: limp, and only the EEPROM remembers anything."""
    self._ram = [bytearray(e) for e in self._eeprom]
    self._apply_goals(time.monotonic())

  # -- registers ---------------------------------------------------------------

  def _register(self, name: str) -> Any:
    register = self._definition.register(name)
    if register is None:
      raise KeyError(name)
    return register

  def _store(self, memory: bytearray, name: str, value: int) -> None:
    r = self._register(name)
    if r.sign_bit is not None and value < 0:
      value = -value | 1 << r.sign_bit
    memory[r.addr:r.addr + r.size] = int(value).to_bytes(r.size, "little")

  def _load(self, memory: bytearray, name: str) -> int:
    r   = self._register(name)
    raw = int.from_bytes(memory[r.addr:r.addr + r.size], "little")
    if r.sign_bit is not None and raw >> r.sign_bit & 1:
      return -int(raw & (1 << r.sign_bit) - 1)
    return raw

  def register(self, name: str) -> list[int]:
    """One register of every servo."""
    self._measure(time.monotonic())
    return [self._load(m, name) for m in self._ram]

  def set_register(self, name: str, joint: int, value: int) -> None:
    """Change a register behind the driver's back, for good."""
    for memory in (self._ram[joint], self._eeprom[joint]):
      self._store(memory, name, value)
    self._apply_goals(time.monotonic())

  def _measure(self, t: float) -> None:
    """Bring the registers that report the arm's state up to date."""
    s = self.arm.sample(t)
    self.trace.append((t, self.calibration.to_radians(s["pos"]).tolist()))
    for i, memory in enumerate(self._ram):
      load = float(s["load"][i])
      for name, value in (
        ("present_position", np.clip(round(s["pos"][i]), 0, MAX_COUNT)), ("present_velocity", round(s["vel"][i])),
        ("present_load", round(load * 1000)), ("present_voltage", round(self.voltage * 10)),
        ("present_temperature", round(self.temperature)),
        ("present_current", round(abs(load) * ServoDynamics.stall_current_a / 0.0065)),
      ):
        self._store(memory, name, int(value))

  def _apply_goals(self, t: float) -> None:
    """Send every servo to its goal register, or nowhere if it is limp."""
    holding       = [bool(self._load(m, "torque_enable")) for m in self._ram]
    self.let_go  += sum(was and not now for was, now in zip(self._holding, holding))
    self._holding = holding
    self.arm.hold(holding)
    at    = self.arm.sample(t)["pos"]
    goals = [
      np.clip(self._load(m, "goal_position"), self._load(m, "min_position_limit"), self._load(m, "max_position_limit"))
      if holding[i] else at[i] for i, m in enumerate(self._ram)]
    self.arm.set_goal(np.array(goals, dtype=np.float64), t)

  def push(self, q: Any) -> None:
    """Put the arm somewhere else, as a hand would. It stays if it is limp."""
    t = time.monotonic()
    self.arm.advance(t)
    self.arm.place(self.calibration.to_counts(q))
    self._apply_goals(t)

  # -- packets -----------------------------------------------------------------

  def answer(self, servo: int, instruction: int, params: bytes, t: float) -> bytes:
    """What the servos put on the bus in return for one instruction at ``t``."""
    ids = [m[5] for m in self._ram]
    if instruction in (_SYNC_READ, _READ):
      addr, length = params[0], params[1]
      asked        = params[2:] if instruction == _SYNC_READ else bytes([servo])
      self._measure(t)
      return b"".join(_status(i, bytes(self._ram[ids.index(i)][addr:addr + length])) for i in asked if i in ids)
    if instruction == _SYNC_WRITE:
      addr, length = params[0], params[1]
      for k in range(2, len(params), 1 + length):
        if params[k] in ids:
          self._write(ids.index(params[k]), addr, params[k + 1:k + 1 + length])
      self._measure(t)
      self._apply_goals(t)
      return b""
    if servo in ids and instruction in (_PING, _WRITE):
      if instruction == _WRITE:
        self._write(ids.index(servo), params[0], params[1:])
        self._apply_goals(t)
      return _status(servo, b"")
    return b""

  def _write(self, joint: int, addr: int, data: bytes) -> None:
    memory = self._ram[joint]
    if addr < _EEPROM_END and not self._load(memory, "lock"):
      self._eeprom[joint][addr:addr + len(data)] = data
    memory[addr:addr + len(data)] = data


def _checksum(body: bytes) -> int:
  return ~sum(body) & 0xFF


def _status(servo: int, data: bytes) -> bytes:
  body = bytes([servo, len(data) + 2, 0]) + data
  return b"\xff\xff" + body + bytes([_checksum(body)])


def take_packet(buffer: bytearray) -> tuple[int, int, bytes] | None:
  """Remove the next ``(servo, instruction, params)`` from what was received."""
  while True:
    start = buffer.find(b"\xff\xff")
    if start < 0:
      del buffer[:-1]
      return None
    del buffer[:start]
    if len(buffer) < 4 or len(buffer) < 4 + buffer[3]:
      return None
    packet = bytes(buffer[:4 + buffer[3]])
    if len(packet) >= 6 and packet[-1] == _checksum(packet[2:-1]):
      del buffer[:len(packet)]
      return packet[2], packet[4], packet[5:-1]
    del buffer[:1]                                       # not the start of a packet after all
