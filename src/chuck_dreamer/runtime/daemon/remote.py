"""The runtime's policy half, with the arm behind a daemon.

:class:`RemoteRuntime` runs the same :class:`~..harness.PolicyLoop` as the
in-process :class:`~..harness.Runtime`. The adapters below stand in for the
objects the loop would otherwise share with the control thread.
"""

from __future__ import annotations

import dataclasses
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from omegaconf import DictConfig

from ...policy import Action
from ..control_mode import ControlMode
from ..control_state import ControlState
from ..harness import PolicyLoop, Runtime, build_component
from ..modalities import (
  EE,
  IMAGE,
  LEADER_QPOS,
  OBJECT_UV,
  OBJECT_XY,
  Q_MEAS,
  check_required,
  compose_modalities,
  required_modalities,
)
from ..perception import PerceptionPipeline
from ..telemetry import TelemetryRecord
from ..threads import ManagedThread
from .client import Client, Observation
from .config import placement
from . import recorder

if TYPE_CHECKING:
  from ..modalities import RuntimeObservation
  from ..perception import PerceptionModule
  from ..sensors import Sensor
  from ..teleop import LeaderState

logger = logging.getLogger(__name__)


class RemoteArm:
  """What the daemon says about its arm, where a backend is asked for it."""

  def __init__(self, client: Client) -> None:
    info          = client.info
    self.home_qpos = np.asarray(info["home"], dtype=np.float64)
    self._limits   = np.asarray(info["lower"], dtype=np.float64), np.asarray(info["upper"], dtype=np.float64)
    self.n_joints  = len(self.home_qpos)

  def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
    return self._limits


class RemoteChannel:
  """The control channel. ``state()`` takes the snapshot the whole step uses."""

  def __init__(self, client: Client) -> None:
    self._client = client
    self._mode   = ControlMode.NORMAL
    self.seen: Observation | None = None

  def state(self) -> ControlState | None:
    self.seen = self._client.observe()
    return self.seen.control

  def publish(self, action: Action) -> None:
    mode = self._client.act(action.q, t_obs=float(action.obs.t), t_created=action.t_created)
    if mode is not self._mode:
      if mode is ControlMode.ESTOP:
        logger.error("the arm is e-stopped and ignores the policy; `python main.py arm release` once it is safe")
      else:
        logger.info("the arm is in mode %s", mode.value)
      self._mode = mode


class RemoteLeader:
  def __init__(self, channel: RemoteChannel) -> None:
    self._channel = channel

  def start(self) -> None: ...
  def stop(self) -> None: ...

  def latest(self) -> LeaderState | None:
    return None if self._channel.seen is None else self._channel.seen.leader


class RemoteSensors:
  """Every sensor on the daemon's side, as one."""

  name = "daemon"

  def __init__(self, channel: RemoteChannel, produces: tuple[str, ...]) -> None:
    self._channel = channel
    self.produces = produces

  def start(self) -> None: ...
  def stop(self) -> None: ...

  def latest(self) -> dict[str, np.ndarray] | None:
    return None if self._channel.seen is None else self._channel.seen.frames


class RemoteRecording:
  """The policy loop's recording sink and telemetry queue, kept by the daemon."""

  def __init__(self, client: Client, channel: RemoteChannel) -> None:
    self._client  = client
    self._channel = channel

  def log_observation(self, obs: RuntimeObservation, *, step: int, t: float) -> None:
    arrays = {Q_MEAS: np.asarray(obs.q_meas, dtype=np.float32)}
    if obs.leader_qpos is not None:
      arrays[LEADER_QPOS] = np.asarray(obs.leader_qpos, dtype=np.float32)
    # The daemon adds the frames it sent for this step, so only what was made
    # here has to travel back.
    sent = self._channel.seen.frames if self._channel.seen is not None else {}
    for name, dtype in ((IMAGE, np.uint8), (EE, np.float32), (OBJECT_XY, np.float32), (OBJECT_UV, np.float32)):
      value = obs.modalities.get(name)
      if value is not None and value is not sent.get(name):
        arrays[name] = np.asarray(value, dtype=dtype)
    self._client.log("obs", t=t, step=step, arrays=arrays)

  def emit(self, rec: TelemetryRecord) -> None:
    fields = {f.name: getattr(rec, f.name) for f in dataclasses.fields(rec) if f.name not in ("kind", "t_mono")}
    # NaN and None are defaults on the other side, too.
    fields = {k: v for k, v in fields.items() if isinstance(v, (int, float, str)) and v == v}
    if rec.action_q is not None:
      fields["action_q"] = rec.action_q.tolist()
    self._client.log("policy", t=rec.t_mono, **fields)

  def emit_event(self, name: str, *, tick: int = -1, detail: str = "") -> None:
    self._client.log("event", t=time.monotonic(), t_wall=time.time(), tick=tick, event=name, detail=detail)


class RemoteRuntime(Runtime):
  """Runs ``cfg``'s policy, perception and own sensors against a daemon.

  Backend, safety, control loop and status endpoint are the daemon's, as it
  was started; those parts of ``cfg`` are not used here.
  """

  def __init__(self, cfg: DictConfig, socket: str | Path | None = None) -> None:       # pylint: disable=super-init-not-called
    self.cfg    = cfg
    rt          = cfg.runtime
    self.output = self._build_output(cfg)
    self.client = Client(socket, name=self.output.fields["policy"])
    try:
      self._build(cfg, rt)
    except BaseException:
      self.client.close()
      raise
    self._recorder: subprocess.Popen[bytes] | None = None
    self._duration_s     = None if rt.duration_s is None else float(rt.duration_s)
    self._viewer_enabled = False                 # it is with the backend
    self._shutdown       = threading.Event()

  def _build(self, cfg: DictConfig, rt: DictConfig) -> None:
    info, where = self.client.info, placement(cfg)
    if float(rt.policy_rate_hz) != info["policy_rate_hz"]:
      logger.warning("the policy runs at %g Hz, the daemon plans for %g Hz (runtime.policy_rate_hz)",
                     float(rt.policy_rate_hz), info["policy_rate_hz"])
    if not info["boxed"]:
      logger.warning("the daemon runs the arm without a workspace box")

    arm              = RemoteArm(self.client)
    self.backend     = cast(Any, arm)
    channel          = RemoteChannel(self.client)
    self.channel     = cast(Any, channel)
    recording        = RemoteRecording(self.client, channel) if self.output.enabled else None
    self.policy      = self._build_policy(rt)

    remote       = frozenset(info["modalities"])
    self.leader  = cast(Any, RemoteLeader(channel)) if LEADER_QPOS in remote else None
    if where.daemon_leader and self.leader is None:
      raise ValueError("runtime.leader is a real leader arm, and the daemon was started without one")
    if self.leader is None:
      self.leader = self._build_leader(rt)
    own          = [cast("Sensor", build_component(cfg, e, None)) for e in where.policy_sensors]
    self.sensors = [cast("Sensor", RemoteSensors(channel, tuple(sorted(remote - {LEADER_QPOS})))), *own]
    modules      = [cast("PerceptionModule", build_component(cfg, e, None)) for e in where.policy_perception]
    self.perception = PerceptionPipeline(modules)
    self.available  = compose_modalities(self.sensors, modules, leader_present=self.leader is not None)
    if where.cameras or where.provider_sensors or where.provider_modules:
      configured = {IMAGE} if where.cameras or where.provider_sensors else set()
      if where.provider_modules:
        configured.add(EE)
      if missing := configured - remote:
        raise ValueError(f"the config has sensors for {sorted(missing)} that belong to the daemon, "
                         "which was started without them")
    check_required(required_modalities(rt), self.available)

    self.policy_loop = PolicyLoop(
      self.policy, self.channel, self.backend, rate_hz=float(rt.policy_rate_hz),
      leader=self.leader, sensors=self.sensors, perception=self.perception,
      sink=cast(Any, recording), telemetry=cast(Any, recording))

  def start(self) -> None:
    for s in self.sensors:
      s.start()
    if self.leader is not None:
      self.leader.start()
    session = self.client.acquire(record=self.output.enabled)
    if self.output.enabled:
      self._recorder = recorder.spawn(self.client.path, session, self.output, n_joints=self.backend.n_joints)
    self.policy_loop.start()

  def run(self) -> None:
    try:
      super().run()
    except BaseException:
      self.client.close()                        # start() may have failed half way
      raise

  def _wait(self) -> None:
    deadline = None if self._duration_s is None else time.monotonic() + self._duration_s
    while not self._shutdown.wait(0.1):
      if not cast(ManagedThread, self.policy_loop).running:
        raise RuntimeError("the policy loop has failed; its error is above")
      if deadline is not None and time.monotonic() >= deadline:
        return

  def shutdown(self) -> None:
    self.policy_loop.stop()
    for s in self.sensors:
      s.stop()
    if self.leader is not None:
      self.leader.stop()
    try:
      self.client.end()                          # returns with the arm at rest
    except (OSError, RuntimeError) as e:
      logger.error("could not end the session: %s", e)
    self.client.close()
    if self._recorder is not None:
      try:
        self._recorder.wait(30.0)
      except subprocess.TimeoutExpired:
        logger.warning("the recorder is still writing %s", self.output.path)
