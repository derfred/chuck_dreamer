"""The runtime orchestrator: build from config, run both loops, shut down.

:class:`Runtime` is the M0 "process that boots from a YAML session config":
it constructs the backend, channel, policy, telemetry sink, and the two loops
from ``cfg.runtime``, then owns their lifecycle. A SIGINT handler
(installed on the main thread) sets a shutdown event; the main thread waits
on it (or drives the viewer when enabled) and runs the ordered shutdown.

The producer is a :class:`~chuck_dreamer.policy.Policy`, built from
``runtime.policy`` by the same ``{target, params}`` registry path as the
backend (M0/M1 ships the scripted
:class:`~chuck_dreamer.runtime.sources.GoToPose` /
:class:`~chuck_dreamer.runtime.sources.SineSweep`; M6 swaps in Dreamer by
pointing that target elsewhere). :class:`PolicyLoop` calls ``policy.act(obs)``
each step with a :class:`RuntimeObservation` carrying elapsed time and the control loop's own
measurement of the arm.

Shutdown ordering (project plan): stop the policy loop first (no new
setpoints), ask the control loop to brake and wait for the arm to stop, then
stop the control loop, backend, and finally the sink (which drains + flushes —
the "flushed logs" guarantee).
"""

from __future__ import annotations

import inspect
import logging
import shlex
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..policy import Action, Policy
from .backend import RobotBackend, ViewableBackend
from .control_channel import ControlChannel
from .control_loop import ControlLoop, build_control_config
from .status_server import StatusServer, build_status_server
from .modalities import (
  RuntimeObservation,
  check_required,
  compose_modalities,
  required_modalities,
)
from .perception import PerceptionPipeline
from .recording import EpisodeAware, EpisodeOutput, RecordingSink, component_name
from ..config_compose import component_list
from .registry import BACKEND_SHORTHANDS, POLICY_SHORTHANDS, construct, import_symbol
from .rerun_sink import RerunSink
from .telemetry import DiscardSink, TelemetryQueue, TelemetryRecord
from .threads import PacedLoop

if TYPE_CHECKING:
  from .perception import PerceptionModule
  from .sensors import Sensor
  from .teleop import LeaderReader

logger = logging.getLogger(__name__)

_FAKE_BACKEND_TARGET = "chuck_dreamer.runtime.backend:FakeBackend"


class StepPolicy(Protocol):
  """What :class:`PolicyLoop` actually needs from a policy.

  Structurally the same as :class:`~chuck_dreamer.policy.Policy`, except ``act``
  may return ``None``: "no new setpoint this step" (a remote policy whose
  client timed out or vanished). The loop then simply keeps the last published
  action. A plain ``Policy`` (``act -> Action``) satisfies this protocol.
  """
  def reset(self, start: Any) -> None: ...
  def act(self, obs: Any) -> Action | None: ...


class PolicyLoop(PacedLoop):
  def __init__(
    self,
    policy: StepPolicy,
    channel: ControlChannel,
    backend: RobotBackend,
    *,
    rate_hz: float,
    leader: "LeaderReader | None" = None,
    sensors: "list[Sensor] | None" = None,
    perception: PerceptionPipeline | None = None,
    sink: RecordingSink | None = None,
    telemetry: TelemetryQueue | None = None,
  ) -> None:
    super().__init__("runtime-policy", rate_hz)
    self._policy     = policy
    self._channel    = channel
    self._backend    = backend
    self._leader     = leader
    self._sensors    = sensors or []
    self._perception = perception or PerceptionPipeline([])
    self._sink       = sink
    self._telemetry  = telemetry
    # Only for the overrun event, which fires outside the loop body.
    self._step       = 0

  @property
  def steps(self) -> int:
    """How many policy steps have run (the overrun counter's companion)."""
    return self._step

  def _on_start(self) -> None:
    self._policy.reset(self._backend.home_qpos)
    self._perception.reset()

  def _on_overrun(self, late_by_s: float) -> None:
    if self._telemetry is not None:
      self._telemetry.emit_event(
        "policy_overrun", tick=self._step, detail=f"late_by={late_by_s:.4f}s")

  def _run(self) -> None:
    t0        = time.monotonic()
    last_time = t0
    step      = 0

    for _ in self.paced():
      t_mono  = time.monotonic()
      t       = t_mono - t0
      control = self._channel.state()

      if control is None:
        continue
      metrics = TelemetryRecord(t_wall=time.time(), t_mono=time.monotonic(), tick=step)

      with metrics.timed("policy_s"):
        leader = self._leader.latest() if self._leader is not None else None

        data: dict[str, Any] = {"t": t, "q_meas": control.q}
        if leader is not None:
          data["leader_qpos"] = leader.q
        with metrics.timed("sensor_s"):
          for s in self._sensors:
            snap = s.latest()
            if snap:
              data.update(snap)
        with metrics.timed("perception_s"):
          data = self._perception.run(data, t=t)

        obs = RuntimeObservation.build(t=t, control=control, leader=leader, modalities=data)

        with metrics.timed("act_s"):
          action = self._policy.act(obs)
        # A policy may legitimately return None ("no new setpoint this step") --
        # e.g. a remote policy whose client timed out -- in which case the last
        # published action simply stays in force (the loop coasts on it).
        if action is not None:
          self._channel.publish(action)

      if self._sink is not None:
        self._sink.log_observation(obs, step=step, t=t_mono)

      if self._telemetry is not None:
        now = time.monotonic()
        metrics.update_policy(action=action, dt=now - last_time)
        last_time = now
        self._telemetry.emit(metrics)
      step       = step + 1
      self._step = step


class Plant:
  """The process-persistent half of the runtime: backend, control loop, channel,
  telemetry, leader, sensors, perception.

  Built and started once, torn down once. :class:`Runtime` layers a single
  policy + recording on top of it (one-shot mode); :class:`~chuck_dreamer.runtime.server.RuntimeServer`
  layers any number of sessions (remote policy + per-session recording) on top.
  Everything safety-critical — the control loop, the safety limiter, the bus —
  lives here and never restarts between sessions.
  """

  def __init__(self, cfg: DictConfig) -> None:
    self.cfg   = cfg
    rt_cfg     = cfg.runtime

    self.backend      = self._build_backend(rt_cfg)
    self.channel      = ControlChannel()
    self.telemetry    = TelemetryQueue(maxsize=int(rt_cfg.logging.queue_maxsize))
    self.control_loop = ControlLoop(build_control_config(rt_cfg, n_joints=self.backend.n_joints), self.backend, self.channel, self.telemetry)
    # Read-only HTTP view of the loop's safety state (off by default). Bound
    # here so a port clash fails before any thread starts.
    self.status_server: StatusServer | None = build_status_server(rt_cfg.get("status_server"), self.control_loop.status)
    self.leader       = self._build_leader(rt_cfg)

    # Observation half (M3): sensors + perception pipeline, then compose the
    # active modality set and fail fast (spec §9.1 step 4-5) before any thread
    # starts if a required modality is unproduced.
    self.sensors     = self._build_sensors(rt_cfg)
    self.perception  = self._build_perception(rt_cfg)
    self.available   = compose_modalities(self.sensors, self.perception.modules, leader_present=self.leader is not None)
    check_required(required_modalities(rt_cfg), self.available)

  def start(self) -> None:
    """Bring the plant online: bus/physics first, then sensors, control, leader."""
    self.backend.start()
    for s in self.sensors:   # after backend: SimCameraSensor renders its model/data
      s.start()
    self.control_loop.start()
    if self.status_server is not None:
      self.status_server.start()
    if self.leader is not None:
      self.leader.start()

  def stop(self) -> None:
    """Brake, then tear down in reverse; never raises midway."""
    if not self.control_loop.stop_for_shutdown():
      logger.warning("control loop did not come to rest in time; tearing down anyway")
    self.control_loop.stop()
    if self.status_server is not None:   # after the loop: it reports the brake/e-stop above
      self.status_server.stop()
    for s in self.sensors:
      s.stop()
    if self.leader is not None:
      self.leader.stop()
    self.backend.stop()

  # -- construction helpers -------------------------------------------------

  def _build_backend(self, rt: DictConfig) -> RobotBackend:
    """Construct the configured backend; it is the source of truth for the
    joint count, the joint envelope and the home pose.

    ``FakeBackend`` is the one backend with no model of its own, so the
    runtime hands it the configured envelope (and home pose, when set) at
    construction; everything else either reads config itself via
    ``from_config`` or carries its own geometry.
    """
    # `runtime.backend` is always a mapping {target: str, params: {...}}.
    target               = str(rt.backend.target)
    params               = _params_dict(rt.backend.get("params"))
    spec: dict[str, Any] = {"target": target, "params": params}
    _check_physical_arm_is_boxed(target, rt)

    if target == _FAKE_BACKEND_TARGET:
      limits = rt.control_loop.joint_limits
      if limits.get("lower") is None or limits.get("upper") is None:
        raise ValueError(
          "runtime.control_loop.joint_limits.lower/upper must be set for "
          "FakeBackend (it has no model to read joint limits from)")
      lower = _to_seq(limits.lower)
      upper = _to_seq(limits.upper)
      n     = len(lower)
      if len(upper) != n:
        raise ValueError(
          f"joint_limits.lower/upper length mismatch: {n} vs {len(upper)}")
      home = limits.get("home_qpos")
      return cast(RobotBackend, construct(
        spec, n_joints=n, lower=np.asarray(lower, dtype=np.float64),
        upper=np.asarray(upper, dtype=np.float64),
        q_init=None if home is None else _to_array(home, n)))

    # A config-aware backend (e.g. MujocoBackend, which samples a scene from
    # cfg) exposes a `from_config` classmethod; prefer it and feed it `params`
    # as kwargs. Otherwise construct the class directly from the spec.
    factory     = import_symbol(target)
    from_config = getattr(factory, "from_config", None)
    if callable(from_config):
      return cast(RobotBackend, from_config(self.cfg, **params))
    return cast(RobotBackend, construct(spec))

  def _build_leader(self, rt: DictConfig) -> "LeaderReader | None":
    """Construct the leader-reader when a leader is enabled, else None.

    The leader is a *sensor*, decoupled from the policy: it is read and exposed
    as the ``leader_qpos`` modality whenever ``runtime.leader.enabled`` is true,
    independent of the configured policy (spec §3.8 — "the leader modality is also
    available to any other policy that declares it"). ``ManualPolicy`` consumes
    it but does not require it, and any other policy may read it too.

    Reuses the construct/from_config convention from :meth:`_build_backend`. The
    follower jaw bounds (the last joint) are injected from the backend's joint
    limits so the gripper percentage->radian mapping always agrees with the
    bounds the control loop limits against; they are not read from config.
    """
    leader_cfg = rt.get("leader")
    if leader_cfg is None or not bool(leader_cfg.get("enabled")):
      return None

    target               = str(leader_cfg.target)
    params               = _params_dict(leader_cfg.get("params"))
    lower, upper         = self.backend.joint_limits()
    jaw_lo               = float(lower[-1])
    jaw_hi               = float(upper[-1])
    spec: dict[str, Any] = {"target": target, "params": params}

    # One construction contract (LeaderReader docstring): the resolved jaw
    # bounds are injected on *every* path, so a config-aware reader can never
    # silently miss the safety envelope. from_config is preferred (it also
    # absorbs params leaked from a previous target after a config merge);
    # readers without one get a direct construct with the same injection.
    factory     = import_symbol(target)
    from_config = getattr(factory, "from_config", None)
    if callable(from_config):
      return cast("LeaderReader",
                  from_config(self.cfg, jaw_lower=jaw_lo, jaw_upper=jaw_hi, **params))
    return cast("LeaderReader", construct(spec, jaw_lower=jaw_lo, jaw_upper=jaw_hi))

  def _build_sensors(self, rt: DictConfig) -> "list[Sensor]":
    """Construct the configured camera sensors (spec §3.1).

    Reuses the construct/from_config convention from :meth:`_build_backend`.
    Sensors that need the backend (``SimCameraSensor`` renders its model/data)
    get it injected when their ``from_config`` accepts a ``backend`` keyword.
    """
    return [
      cast("Sensor", self._construct_component(entry))
      for entry in component_list(rt.get("sensors"), "runtime.sensors")
    ]

  def _build_perception(self, rt: DictConfig) -> PerceptionPipeline:
    """Construct the ordered perception pipeline (spec §3.2).

    Same construction convention as sensors; modules run inline at the start of
    each policy step. Empty by default (the M3 scaffold) — enable modules
    (``EePoseModule`` / ``ObjectLocalizerModule``) explicitly in config.
    """
    modules = [
      cast("PerceptionModule", self._construct_component(entry))
      for entry in component_list(rt.get("perception"), "runtime.perception")
    ]
    return PerceptionPipeline(modules)

  def _construct_component(self, entry) -> Any:
    """Build one sensor / perception module from a ``{target, params}`` entry.

    Prefers a ``from_config`` classmethod (fed ``self.cfg`` + params), injecting
    ``backend=self.backend`` only when the factory accepts it; falls back to
    direct ``construct`` of the spec, again injecting ``backend`` only if the
    constructor takes it. This mirrors :meth:`_build_backend` / :meth:`_build_leader`.
    """
    target               = str(entry["target"])
    params               = _params_dict(entry.get("params"))
    spec: dict[str, Any] = {"target": target, "params": params}
    factory              = import_symbol(target)

    from_config = getattr(factory, "from_config", None)
    if callable(from_config):
      kwargs = dict(params)
      if "backend" in inspect.signature(from_config).parameters:
        kwargs["backend"] = self.backend
      return from_config(self.cfg, **kwargs)

    extra: dict[str, Any] = {}
    if "backend" in inspect.signature(factory).parameters:
      extra["backend"] = self.backend
    return construct(spec, **extra)


class Runtime:
  """Boots the SO-101 runtime from ``cfg`` and owns its thread lifecycle.

  One-shot mode: a :class:`Plant` plus one policy and one recording, run until
  SIGINT / duration / viewer close. For a persistent plant with swappable remote
  policies (client-server mode), see
  :class:`~chuck_dreamer.runtime.server.RuntimeServer`.
  """

  backend: RobotBackend

  def __init__(self, cfg: DictConfig) -> None:
    self.cfg = cfg
    rt_cfg   = cfg.runtime

    self.plant = Plant(cfg)
    # The plant's components are the runtime's public surface.
    self.backend       = self.plant.backend
    self.channel       = self.plant.channel
    self.telemetry     = self.plant.telemetry
    self.control_loop  = self.plant.control_loop
    self.status_server = self.plant.status_server
    self.leader        = self.plant.leader
    self.sensors       = self.plant.sensors
    self.perception    = self.plant.perception
    self.available     = self.plant.available

    # One recording per episode (spec §3.11). Episode lifecycle is M7; until
    # then a single episode spans the run. Resolved before anything is built so
    # a bad name or format fails fast.
    self.output  = build_output(cfg)
    n_joints     = self.backend.n_joints

    self.sink: RecordingSink
    if self.output.enabled:
      rerun_cfg = rt_cfg.logging.get("rerun") or {}
      self.sink = RerunSink(
        self.output.dir, self.telemetry, n_joints=n_joints,
        obs_queue_maxsize=int(rerun_cfg.get("obs_queue_maxsize", 256)),
        metadata=self.output.metadata,
      )
    else:
      self.sink = DiscardSink(self.telemetry)

    self.policy       = build_policy(rt_cfg)
    self.policy_loop = PolicyLoop(
      self.policy, self.channel, self.backend,
      rate_hz=float(rt_cfg.policy_rate_hz), leader=self.leader,
      sensors=self.sensors, perception=self.perception, sink=self.sink,
      telemetry=self.telemetry,
    )

    self._duration_s     = None if rt_cfg.duration_s is None else float(rt_cfg.duration_s)
    self._viewer_enabled = bool(rt_cfg.viewer.enabled)
    self._shutdown       = threading.Event()

  def _episode_aware(self) -> list[EpisodeAware]:
    """Components that write files of their own alongside the recording."""
    return [c for c in (self.backend,) if isinstance(c, EpisodeAware)]

  # -- lifecycle ------------------------------------------------------------

  def start(self) -> None:
    # NB: drives the self.* aliases, not plant.start(): tests (and callers)
    # may replace individual components (rt.leader = ...) after construction.
    for c in self._episode_aware():
      c.on_episode_start(self.output)
    self.backend.start()
    for s in self.sensors:   # after backend: SimCameraSensor renders its model/data
      s.start()
    self.sink.start(self.output.recording_id)
    self.control_loop.start()
    if self.status_server is not None:
      self.status_server.start()
    if self.leader is not None:
      self.leader.start()
    self.policy_loop.start()

  def request_shutdown(self) -> None:
    self._shutdown.set()

  def run(self) -> None:
    """Boot, run until SIGINT / duration / viewer close, then shut down."""
    installed = _install_sigint(self.request_shutdown)
    self.start()
    try:
      if self._viewer_enabled:
        run_viewer_loop(self.backend, self._shutdown, self._duration_s)
      else:
        self._shutdown.wait(self._duration_s)  # None blocks until SIGINT
    finally:
      if installed is not None:
        signal.signal(signal.SIGINT, installed)
      self.shutdown()

  def _end_episode(self) -> None:
    """Let components finish their own files, once the recording is closed."""
    output = self.output.with_t0(self.sink.t0)
    for c in self._episode_aware():
      try:
        c.on_episode_end(output)
      except Exception:                                     # noqa: BLE001
        logger.exception("%s failed to finish its episode output", type(c).__name__)

  def shutdown(self) -> None:
    # stop new setpoints, brake, flush, tear down.
    self.policy_loop.stop()
    for s in self.sensors:   # no more observations after the policy loop stops
      s.stop()
    if self.leader is not None:
      self.leader.stop()
    if not self.control_loop.stop_for_shutdown():
      logger.warning("control loop did not come to rest in time; tearing down anyway")
    self.control_loop.stop()
    if self.status_server is not None:   # last: it reports the brake/e-stop above
      self.status_server.stop()
    self.backend.stop()
    self.sink.stop()  # drains both queues + flushes the .rrd (one per episode)
    self._end_episode()
    if self.telemetry.dropped:
      logger.warning("dropped %d telemetry records (queue full)", self.telemetry.dropped)
    if self.sink.dropped:
      logger.warning("dropped %d observation records (rerun queue full)", self.sink.dropped)


def build_policy(rt: DictConfig) -> Policy:
  """Construct the policy from ``runtime.policy`` (the ``{target, params}`` registry spec).

  Used by :class:`Runtime` for the in-process policy and by a remote client
  (``run --remote``) to build the policy it runs in its own process.
  """
  spec    = _registry_spec(rt.get("policy"))
  factory = import_symbol(spec["target"])
  params  = _accepted_params(factory, spec["params"], spec["target"])
  return cast(Policy, construct({"target": spec["target"], "params": params}))


def build_output(cfg: DictConfig, *, policy_name: str | None = None) -> EpisodeOutput:
  """Resolve ``runtime.logging`` into this episode's recording destination.

  ``policy_name`` overrides the ``{policy}`` naming field (server mode, where
  the policy runs remotely and its name arrives with the session).
  """
  rt     = cfg.runtime
  policy = _registry_spec(rt.get("policy"))["target"] if rt.get("policy") is not None else "none"
  fields = {
    "policy":  policy_name if policy_name is not None else component_name(str(policy), POLICY_SHORTHANDS),
    "backend": component_name(str(rt.backend.target), BACKEND_SHORTHANDS),
    "seed":    cfg.get("seed"),
  }
  output = EpisodeOutput.from_config(rt.logging, fields=fields, metadata=recording_metadata(cfg))
  if output.enabled and output.format != "rerun":
    raise NotImplementedError(
      f"runtime.logging.format={output.format!r} is reserved but has no writer yet; use 'rerun'")
  return output


def run_viewer_loop(backend: RobotBackend, shutdown: threading.Event, duration_s: float | None) -> None:
  """Drive the backend's viewer on the calling (main) thread (macOS requirement)."""
  if not isinstance(backend, ViewableBackend):
    logger.warning("viewer enabled but backend is not viewable; waiting headless")
    shutdown.wait(duration_s)
    return
  # The viewer reads the backend's mjData on this (main) thread while the
  # physics thread writes it; serialize sync() against mj_step under the
  # backend's lock. draw_overlays acquires that lock internally (briefly),
  # so it must run OUTSIDE the `with` to avoid re-entrant deadlock.
  deadline = None if duration_s is None else time.monotonic() + duration_s
  with backend.open_viewer() as viewer:
    while viewer.is_running() and not shutdown.is_set():
      backend.draw_overlays(viewer)
      with backend.physics_lock():
        viewer.sync()
      if deadline is not None and time.monotonic() >= deadline:
        break
      shutdown.wait(1.0 / 60.0)


def _to_yaml(node) -> str:
  """``node`` as YAML, resolved where it can be."""
  try:
    return OmegaConf.to_yaml(node, resolve=True)
  except Exception:                                      # noqa: BLE001
    # An interpolation that does not resolve yet must not cost the recording.
    return OmegaConf.to_yaml(node)


def recording_metadata(cfg: DictConfig) -> dict[str, str]:
  """How the run was set up, as ``{key: text}``; every file an episode writes carries it.

  ``config`` is the fully merged config (defaults, groups, ``-c``, ``-o``).
  The command line and seed are kept because they are invisible afterwards.
  """
  meta = {"config": _to_yaml(cfg), "command": shlex.join(sys.argv)}
  if cfg.get("composition") is not None:
    meta["composition"] = OmegaConf.to_yaml(cfg.composition)
  if cfg.get("seed") is not None:
    meta["seed"] = str(cfg.seed)
  return meta


# -- small config coercions ----------------------------------------------------


def _registry_spec(node) -> dict[str, Any]:
  """Coerce a ``{target, params}`` config node to a plain registry spec.

  Accepts the shorthand where the node is just the import-path string, so
  ``policy: "pkg.mod:Thing"`` and the mapping form both construct.
  """
  if isinstance(node, str):
    return {"target": node, "params": {}}
  if node is None or node.get("target") is None:
    raise ValueError(
      "runtime.policy needs a 'target' import path, e.g. "
      "'chuck_dreamer.runtime.sources:SineSweep'")
  return {"target": str(node.target), "params": _params_dict(node.get("params"))}


def _accepted_params(factory, params: dict[str, Any], target: str) -> dict[str, Any]:
  """``params`` filtered to the keyword arguments ``factory`` actually accepts.

  A factory taking ``**kwargs`` accepts everything, so nothing is dropped there.
  """
  try:
    sig = inspect.signature(factory)
  except (TypeError, ValueError):
    return params  # not introspectable; let the constructor speak for itself
  if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
    return params
  accepted = {
    name for name, p in sig.parameters.items()
    if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
  }
  unknown = sorted(set(params) - accepted)
  if unknown:
    raise ValueError(
      f"{target} does not take the params {unknown} (it takes {sorted(accepted)}); "
      "check runtime.policy.params for typos")
  return params


def _check_physical_arm_is_boxed(target: str, rt: DictConfig) -> None:
  """Refuse a physical arm without a Cartesian workspace box, unless explicitly allowed.

  Checked before the backend is even constructed. ``allow_no_workspace`` is
  the explicit opt-out (``-g safety=unboxed``).
  """
  if not bool(getattr(import_symbol(target), "physical", False)):
    return
  safety = rt.control_loop.safety
  if safety.get("workspace") is None and not bool(safety.get("allow_no_workspace", False)):
    raise ValueError(
      f"{target} drives a physical arm, and runtime.control_loop.safety.workspace is not "
      "set. Choose a workspace box (-g safety=<variant>, see `python main.py config groups`), "
      "or run deliberately without one: -g safety=unboxed "
      "(runtime.control_loop.safety.allow_no_workspace=true).")


def _params_dict(params_cfg) -> dict[str, Any]:
  """Coerce a registry-spec ``params`` config node to a plain str-keyed dict."""
  raw = (
    OmegaConf.to_container(params_cfg, resolve=True)
    if OmegaConf.is_config(params_cfg) else (params_cfg or {})
  )
  return {str(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}


def _to_seq(value) -> list:
  """Coerce a config sequence node to a plain list (length is the joint count)."""
  raw = (OmegaConf.to_container(value, resolve=True)
         if OmegaConf.is_config(value) else value)
  if not isinstance(raw, (list, tuple)):
    raise ValueError(f"expected a sequence, got {type(raw).__name__}")
  return list(raw)


def _to_array(value, n: int) -> np.ndarray:
  """Coerce a scalar or sequence config value to a length-``n`` float array."""
  arr = np.asarray(OmegaConf.to_container(value, resolve=True)
                   if OmegaConf.is_config(value) else value, dtype=np.float64)
  if arr.ndim == 0:
    arr = np.full(n, float(arr))
  if arr.shape != (n,):
    raise ValueError(f"expected length-{n} value, got shape {arr.shape}")
  return arr


def _install_sigint(handler):
  """Install a SIGINT handler that calls ``handler``; return the previous one.

  Returns ``None`` (and installs nothing) when not on the main thread —
  ``signal.signal`` only works there, so tests that build a Runtime off the
  main thread silently skip it and drive shutdown directly.
  """
  if threading.current_thread() is not threading.main_thread():
    return None
  previous = signal.getsignal(signal.SIGINT)
  signal.signal(signal.SIGINT, lambda *_: handler())
  return previous
