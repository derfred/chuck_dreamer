"""The real SO-101 follower behind the backend protocol, with a budgeted read.

lerobot connects, calibrates and configures the arm. From then on a servo
driver in ``chuck_rt`` (``rust/core/src/feetech.rs``) schedules the bus:
position, velocity, load, voltage and temperature in one transaction every
tick, the motor current now and then, both within the tick's budget. The
control loop talks to that driver directly (:meth:`FeetechBackend.native_driver`).

What carries the bytes is the ``transport``:

``"lerobot"``
  Every transaction is a call into lerobot's bus, which needs the GIL: the
  control thread still waits for the other Python threads.

``"native"``
  The driver takes over the serial port once lerobot has configured the arm,
  and no transaction involves Python. lerobot closes the port without
  switching the torque off, so the arm holds its pose during the handover.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, ClassVar

import chuck_rt
import numpy as np

from .control_state import ControlState, state_from_native
from .teleop import (
  _FOLLOWER_JOINTS,
  _LEADER_MOTORS,
  follower_qpos_to_action,
  leader_action_to_follower_qpos,
)

logger = logging.getLogger(__name__)

_N_JOINTS   = len(_LEADER_MOTORS)
_TRANSPORTS = ("lerobot", "native")


class _LerobotBus:
  """lerobot's follower as the servo driver's bus: one method per transaction.

  Called on whichever thread runs the driver, one call at a time.
  """

  def __init__(self, follower: Any, *, jaw_lower: float, jaw_upper: float) -> None:
    self._follower = follower
    self._jaw      = {"jaw_lower": jaw_lower, "jaw_upper": jaw_upper}
    self._ids      = [follower.bus.motors[m].id for m in _LEADER_MOTORS]
    self._checked: set[int] = set()       # blocks whose layout has been checked

  def read_block(self, addr: int, length: int) -> list[bytes]:
    """Every motor's bytes for one span of the control table.

    An alarm bit in a status (overload, overheat) is not a refusal: the data
    is valid, and the health flags judge the values themselves.
    """
    bus = self._follower.bus
    try:
      read_raw    = bus._connected_bus.sync_read_raw_with_error
      definitions = [bus._definitions[i] for i in self._ids]
    except (AttributeError, KeyError) as e:
      raise chuck_rt.BlockUnsupported(f"bus has no rustypot raw sync-read: {e!r}") from e
    if addr not in self._checked:
      _check_layout(definitions, addr)
      self._checked.add(addr)

    answers = read_raw(self._ids, addr, length)
    refused = [f"ID {i} (status 0x{status:02x})"
               for i, d, (_, status) in zip(self._ids, definitions, answers, strict=True) if d.refuses(status)]
    if refused:
      raise RuntimeError(f"block read @{addr}+{length} refused by motor {', '.join(refused)}")
    return [bytes(data) for data, _ in answers]

  def to_radians(self, counts: list[int]) -> np.ndarray:
    """Position counts by lerobot's calibration, as ``get_observation`` has them."""
    norm = self._follower.bus._normalize(dict(zip(self._ids, counts, strict=True)))
    return leader_action_to_follower_qpos(
      {f"{m}.pos": float(norm[i]) for m, i in zip(_LEADER_MOTORS, self._ids, strict=True)}, **self._jaw)

  def read_positions(self) -> np.ndarray:
    obs = self._follower.get_observation()
    return leader_action_to_follower_qpos({k: v for k, v in obs.items() if k.endswith(".pos")}, **self._jaw)

  def write_positions(self, q: np.ndarray) -> None:
    self._follower.send_action(follower_qpos_to_action(q, **self._jaw))

  def disable_torque(self) -> None:
    self._follower.bus.disable_torque()


def _check_layout(definitions: list[Any], block: int) -> None:
  """Refuse a block whose registers sit elsewhere on the servos on this bus.

  The driver decodes the STS3215's layout; on another servo the span would
  decode into garbage.
  """
  for block_addr, name, addr, size, sign_bit in chuck_rt.FEETECH_REGISTERS:
    if block_addr != block:
      continue
    want = (addr, size, "unsigned" if sign_bit is None else "sign_magnitude", sign_bit, "little")
    for d in definitions:
      r   = d.register(name)
      got = None if r is None else (r.addr, r.size, r.encoding, r.sign_bit, d.word_order)
      if got != want:
        raise chuck_rt.BlockUnsupported(f"register {name} is {got} on this servo, not {want}")


def daemon_arm(
  kind: str, name: str, calibration_id: str | None, *, port: str, jaw: tuple[float, float],
) -> dict[str, Any]:
  """An SO-101 for ``chuckd``, from the calibration file lerobot keeps for it."""
  from lerobot.motors.feetech import FeetechMotorsBus                  # type: ignore[import-untyped]
  from lerobot.utils.constants import HF_LEROBOT_CALIBRATION           # type: ignore[import-untyped]

  path = HF_LEROBOT_CALIBRATION / kind / name / f"{calibration_id}.json"
  try:
    motors = json.loads(path.read_text())
  except FileNotFoundError:
    raise ValueError(f"no calibration at {path}: calibrate the arm with lerobot first, and set its calibration_id") from None
  return {
    "port":      port,
    "baudrate":  FeetechMotorsBus.default_baudrate,
    "timeout_s": FeetechMotorsBus.default_timeout / 1000.0,
    "servos": [
      {**{k: int(motors[m][k]) for k in ("id", "range_min", "range_max", "homing_offset")},
       "inverted": bool(motors[m]["drive_mode"])}
      for m in _LEADER_MOTORS],
    "jaw": list(jaw),
  }


class FeetechBackend:
  """Real SO-101 follower, behind the backend protocol.

  ``lower`` / ``upper`` are the configured per-joint position bounds (radians,
  follower order) reported verbatim by :meth:`joint_limits`; their last entry is
  the jaw range the gripper percentage maps into.

  ``home_qpos`` is the arm's rest pose (radians, follower order) and is
  **required**: a real follower has no model to derive one from, and the rest
  pose of a physical arm is a deliberate choice about where it should sit —
  there is no default that is right by accident. It must lie within the
  envelope.

  ``transport`` is ``"lerobot"`` or ``"native"`` (see the module docstring).
  The native one needs ``use_degrees`` and has no ``max_relative_target``.
  """

  # Drives a real arm: the runtime refuses it without a workspace box
  # (runtime.control_loop.safety.allow_no_workspace opts out).
  physical: ClassVar[bool] = True

  def __init__(
    self,
    *,
    port: str,
    lower: np.ndarray,
    upper: np.ndarray,
    home_qpos: np.ndarray,
    calibration_id: str | None = None,
    use_degrees: bool = True,
    slow_decimation: int = 25,
    slow_max_skips: int = 200,
    stale_after_s: float = 0.100,
    temp_limit_c: float = 65.0,
    load_limit: float = 0.90,
    volt_min: float = 9.0,
    calibrate: bool = True,
    max_relative_target: float | None = None,
    disable_torque_on_disconnect: bool = True,
    position_p_coefficient: int | None = None,
    position_i_coefficient: int | None = None,
    position_d_coefficient: int | None = None,
    transport: str = "lerobot",
  ) -> None:
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != (_N_JOINTS,) or hi.shape != (_N_JOINTS,):
      raise ValueError(
        f"FeetechBackend drives {_N_JOINTS} joints ({', '.join(_FOLLOWER_JOINTS)}); "
        f"got limit shapes lower={lo.shape}, upper={hi.shape}")
    if np.any(hi < lo):
      raise ValueError("every upper bound must be >= its lower bound")
    home = np.asarray(home_qpos, dtype=np.float64)
    if home.shape != (_N_JOINTS,):
      raise ValueError(
        f"home_qpos must have shape ({_N_JOINTS},); got {home.shape}")
    if np.any(home < lo) or np.any(home > hi):
      raise ValueError(
        "home_qpos must lie within the joint envelope; got "
        f"{np.asarray(home).tolist()} outside [{lo.tolist()}, {hi.tolist()}]")
    if int(slow_decimation) < 1:
      raise ValueError("slow_decimation must be >= 1")
    if int(slow_max_skips) < 1:
      raise ValueError("slow_max_skips must be >= 1")
    if float(stale_after_s) <= 0:
      raise ValueError("stale_after_s must be positive")
    if transport not in _TRANSPORTS:
      raise ValueError(f"transport must be one of {_TRANSPORTS}; got {transport!r}")
    if transport == "native" and not use_degrees:
      raise ValueError("transport 'native' needs use_degrees=True")
    if transport == "native" and max_relative_target is not None:
      # lerobot reads the position once more before every write for it. The
      # loop's velocity limit bounds the step already.
      raise ValueError("transport 'native' does not support max_relative_target; use transport 'lerobot'")

    self._port                            = port
    self._lower                           = lo.copy()
    self._upper                           = hi.copy()
    self._home                            = home.copy()
    self._jaw_lower                       = float(lo[-1])
    self._jaw_upper                       = float(hi[-1])
    self._calibration_id                  = calibration_id
    self._use_degrees                     = bool(use_degrees)
    self._schedule                        = {
      "slow_decimation": int(slow_decimation),
      "slow_max_skips":  int(slow_max_skips),
      "stale_after_s":   float(stale_after_s),
      "temp_limit_c":    float(temp_limit_c),
      "load_limit":      float(load_limit),
      "volt_min":        float(volt_min),
    }
    self._transport                       = transport
    self._calibrate                       = bool(calibrate)
    self._max_relative_target             = max_relative_target
    self._disable_torque_on_disconnect    = bool(disable_torque_on_disconnect)
    # Servo position-loop gains, written by lerobot's configure() on every
    # connect. None keeps lerobot's own default (P=16, I=0, D=32 in 0.6.1); a
    # low P is the usual reason a joint sags short of its target under gravity.
    self._servo_gains                     = {
      k: int(v) for k, v in (
        ("position_p_coefficient", position_p_coefficient),
        ("position_i_coefficient", position_i_coefficient),
        ("position_d_coefficient", position_d_coefficient),
      ) if v is not None
    }

    self._follower: Any = None  # lerobot SO101Follower (untyped), built in start()
    # Serialises every bus transaction and caches the last measurement.
    self._driver: chuck_rt.FeetechDriver | None = None

  @classmethod
  def from_config(
    cls, cfg, *, port: str | None = None, home_qpos=None, **params,
  ) -> FeetechBackend:
    """Build from ``cfg.runtime`` (the harness backend convention).

    The harness calls ``backend.from_config(cfg, **runtime.backend.params)``; the
    configured ``params`` (``port``, ``home_qpos``, ``calibration_id``,
    ``slow_decimation``, …) flow through as keyword arguments. The joint-space
    envelope and jaw bounds are pulled from
    ``runtime.control_loop.joint_limits`` so the backend reports exactly the
    bounds the control loop limits against.

    ``port`` and ``home_qpos`` are the two settings that describe *this arm*
    rather than the control policy, so both live in ``runtime.backend.params``
    and both are required — there is no sane default for either.
    """
    from omegaconf import OmegaConf

    limits = cfg.runtime.control_loop.joint_limits
    if limits.get("lower") is None or limits.get("upper") is None:
      raise ValueError(
        "FeetechBackend needs explicit runtime.control_loop.joint_limits."
        "lower/upper (radians) — there is no model to read joint limits from")

    def _arr(node) -> np.ndarray:
      return np.asarray(
        OmegaConf.to_container(node, resolve=True)
        if OmegaConf.is_config(node) else node, dtype=np.float64)

    resolved_port = port if port is not None else params.pop("port", None)
    if resolved_port is None:
      raise ValueError(
        "FeetechBackend requires a serial `port`: choose a rig (-g rig=<name>, "
        "runtime.rig.follower_port) or set runtime.backend.params.port")
    resolved_home = home_qpos if home_qpos is not None else params.pop("home_qpos", None)
    if resolved_home is None:
      raise ValueError(
        "FeetechBackend requires an explicit `home_qpos` (radians, follower "
        "order): choose a rig (-g rig=<name>, runtime.rig.home_qpos) or set "
        "runtime.backend.params.home_qpos. A real arm's rest pose "
        "is a physical choice; there is no safe default")
    return cls(
      port=str(resolved_port),
      lower=_arr(limits.lower),
      upper=_arr(limits.upper),
      home_qpos=_arr(resolved_home),
      **params,
    )

  # -- backend protocol -----------------------------------------------------

  @property
  def n_joints(self) -> int:
    return _N_JOINTS

  def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
    return self._lower.copy(), self._upper.copy()

  @property
  def home_qpos(self) -> np.ndarray:
    return self._home.copy()

  def _make_follower(self) -> Any:
    """Construct the (unconnected) lerobot follower this backend drives.

    The one seam between this backend and the hardware: everything else talks
    to whatever this returns through lerobot's follower/bus surface.
    :class:`~chuck_dreamer.runtime.sim_so101.SimSO101Backend` overrides it to
    hand back a simulated arm, so the scheduling, decoding and fault handling
    run unchanged against the simulation.
    """
    # Lazy import: keeps module import hardware-free (no serial libs loaded
    # unless a real follower is actually constructed). Mirrors the leader reader.
    from lerobot.robots.so_follower import (  # type: ignore[import-untyped]
      SO101Follower,
      SO101FollowerConfig,
    )

    cfg = SO101FollowerConfig(
      port=self._port,
      id=self._calibration_id,
      use_degrees=self._use_degrees,
      max_relative_target=self._max_relative_target,
      disable_torque_on_disconnect=self._disable_torque_on_disconnect,
      **self._servo_gains,
    )
    return SO101Follower(cfg)

  def daemon_config(self) -> dict[str, Any]:
    """This arm for ``chuckd``, which drives it without lerobot or this class.

    lerobot has to have calibrated the arm before: the daemon reads its
    calibration file, and refuses servos that do not agree with it.
    """
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig  # type: ignore[import-untyped]

    if not self._use_degrees or self._max_relative_target is not None:
      raise ValueError("the daemon needs use_degrees=True, and has no max_relative_target: "
                       "the control loop limits the velocity")
    defaults = SOFollowerRobotConfig(port=self._port)
    gains    = [self._servo_gains.get(k, getattr(defaults, k))
                for k in (f"position_{c}_coefficient" for c in "pid")]
    return {
      "kind": "feetech",
      "arm": daemon_arm("robots", SOFollower.name, self._calibration_id, port=self._port,
                        jaw=(self._jaw_lower, self._jaw_upper)),
      "gains": gains,
      "limp_on_exit": self._disable_torque_on_disconnect,
      **self._schedule,
    }

  def start(self) -> None:
    follower = self._make_follower()
    follower.connect(calibrate=self._calibrate)
    try:
      if self._transport == "native":
        driver = self._take_over_port(follower)
      else:
        driver = chuck_rt.FeetechDriver.over_python(
          _LerobotBus(follower, jaw_lower=self._jaw_lower, jaw_upper=self._jaw_upper), self._schedule)
      self._follower, self._driver = follower, driver
      # Measure once before any loop runs: last_positions() then always has an
      # answer, and an arm that cannot be read fails here.
      self.read_state(math.inf)
    except BaseException:
      if self._driver is None:
        self._follower = follower
      self.stop()
      raise

  def _take_over_port(self, follower: Any) -> chuck_rt.FeetechDriver:
    """Move the bus from lerobot to the native driver, torque staying on."""
    bus    = follower.bus
    servos = []
    for m in _LEADER_MOTORS:
      c = bus.calibration[m]
      servos.append((bus.motors[m].id, c.range_min, c.range_max, bool(c.drive_mode)))
    bus.disconnect(disable_torque=False)
    return chuck_rt.FeetechDriver.open_serial(
      self._port, bus.default_baudrate, bus.default_timeout / 1000.0,
      servos, (self._jaw_lower, self._jaw_upper), self._schedule)

  def stop(self) -> None:
    # Safe to call during shutdown even if never started; never raise.
    follower, driver = self._follower, self._driver
    self._follower   = self._driver = None
    try:
      if driver is not None:
        try:
          if self._transport == "native" and self._disable_torque_on_disconnect:
            driver.disable_torque()
        finally:
          driver.close()
      elif self._transport == "native" and follower is not None and not follower.bus.is_connected:
        # The handover failed half way: nobody holds the port, and the torque
        # is still on. lerobot takes the port back to end as it would have.
        follower.bus.connect(handshake=False)
    except Exception:
      logger.exception("releasing the servo bus failed; the arm may still be under torque")
    if follower is not None and (self._transport == "lerobot" or follower.bus.is_connected):
      try:
        follower.disconnect()
      except Exception:
        logger.exception("follower disconnect failed")

  # -- I/O --------------------------------------------------------------------

  def native_driver(self) -> chuck_rt.FeetechDriver:
    """What the control loop drives instead of calling this object per tick."""
    return self._started("native_driver")

  def _started(self, what: str) -> chuck_rt.FeetechDriver:
    if self._driver is None:
      raise RuntimeError(f"FeetechBackend.{what} before start()")
    return self._driver

  def read_state(self, budget_s: float = math.inf) -> ControlState:
    """Measure the arm within ``budget_s``, joint positions first.

    The schedule, in priority order:

    1. Position, velocity, load, voltage and temperature share a transaction,
       made whenever its estimated cost fits the budget.
    2. If the budget will not cover even that, the cached position is returned
       with a truthful ``q_age`` and ``READ_STARVED``.
    3. The current is read every ``slow_decimation`` ticks if the slack left
       covers it. After ``slow_max_skips`` denials one read is forced through.

    A bus error becomes a flag on the cached position. Raises only when there
    has never been a position to return.
    """
    fields, note = self._started("read_state").read_state(float(budget_s))
    if note:
      logger.warning("%s", note)
    return state_from_native(fields)

  def last_positions(self) -> np.ndarray:
    """Freshest cached reading, no bus I/O — the observer (policy-loop) path.

    ``start()`` primes the cache, so this is always answerable after start.
    """
    q = self._started("last_positions").last_positions()
    assert q is not None, "start() must prime the cache"
    return q

  def write_positions(self, q: np.ndarray) -> None:
    """Command joint setpoints (follower-ordered radians) to the servos."""
    driver = self._started("write_positions")
    q      = np.asarray(q, dtype=np.float64)
    if q.shape != (_N_JOINTS,):
      raise ValueError(f"write_positions expects ({_N_JOINTS},); got {q.shape}")
    driver.write_positions(q)

  def disable_torque(self) -> None:
    """Let the arm go limp, to be moved by hand."""
    self._started("disable_torque").disable_torque()
