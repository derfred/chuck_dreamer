"""What runs where, and the file ``chuckd`` is started with."""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

from ...config_compose import component_list
from ..backend import FakeBackend, RobotBackend
from ..control_loop import check_home_inside_workspace
from ..control_state import parse_read_budget
from ..feetech_backend import FeetechBackend, daemon_arm
from ..harness import _params_dict
from ..modalities import LEADER_QPOS
from ..registry import import_symbol
from ..sensors import WebcamSensor
from ..teleop import LerobotLeaderReader
from ..workspace import WorkspaceLimiter, build_ee_tracker, build_workspace_limiter
from .client import default_socket


@dataclass
class Placement:
  """The configured components by the process that runs them."""

  cameras:           list[Any] = field(default_factory=list)   # the daemon
  provider_sensors:  list[Any] = field(default_factory=list)   # the process with the Python backend
  provider_modules:  list[Any] = field(default_factory=list)
  policy_sensors:    list[Any] = field(default_factory=list)   # the policy process
  policy_perception: list[Any] = field(default_factory=list)
  daemon_leader:     bool      = False


def placement(cfg: DictConfig) -> Placement:
  """Sort the configured sensors, perception modules and leader.

  The daemon reads webcams (on Linux) and a real leader arm. What needs the
  backend object goes where that lives. Everything else, so any component of
  your own, stays with the policy.
  """
  rt, p = cfg.runtime, Placement()
  for entry in component_list(rt.get("sensors"), "runtime.sensors"):
    factory = import_symbol(str(entry["target"]))
    if factory is WebcamSensor and sys.platform == "linux":
      p.cameras.append(entry)
    elif _needs_backend(factory):
      p.provider_sensors.append(entry)
    else:
      p.policy_sensors.append(entry)
  for entry in component_list(rt.get("perception"), "runtime.perception"):
    factory = import_symbol(str(entry["target"]))
    if not _needs_backend(factory):
      p.policy_perception.append(entry)
    elif getattr(factory, "consumes", None) == ():
      p.provider_modules.append(entry)
    else:
      raise ValueError(f"{entry['target']} needs both the backend and other modalities; with the daemon "
                       "these are in different processes")
  leader          = rt.get("leader")
  p.daemon_leader = (leader is not None and bool(leader.get("enabled"))
                     and import_symbol(str(leader.target)) is LerobotLeaderReader)
  return p


def _needs_backend(factory: Any) -> bool:
  build = getattr(factory, "from_config", None)
  return "backend" in inspect.signature(build if callable(build) else factory).parameters


def socket_path(cfg: DictConfig) -> Path:
  configured = (cfg.runtime.get("daemon") or {}).get("socket")
  return Path(str(configured)).expanduser() if configured else default_socket()


def daemon_config(
  cfg: DictConfig, backend: RobotBackend, *, socket: Path, provider_socket: Path, provided: tuple[str, ...] = (),
) -> dict[str, Any]:
  """The daemon's config file. Raises for whatever it could not run.

  ``backend`` is only asked for its settings. ``provided`` are the modalities
  the provider's sensors deliver.
  """
  rt, where    = cfg.runtime, placement(cfg)
  lower, upper = backend.joint_limits()
  home         = np.asarray(backend.home_qpos, dtype=np.float64)
  jaw          = (float(lower[-1]), float(upper[-1]))

  modalities = list(provided) + [m for _ in where.cameras for m in WebcamSensor.produces]
  if where.daemon_leader:
    modalities.append(LEADER_QPOS)
  if len(set(modalities)) != len(modalities):
    raise ValueError(f"two sensors produce the same modality: {sorted(modalities)}")

  status = rt.get("status_server")
  return {
    "socket":             str(socket),
    "control":            _control(rt, lower, upper, home),
    "backend":            _backend(backend, provider_socket),
    "home":               home.tolist(),
    "leader":             _leader(rt, jaw) if where.daemon_leader else None,
    "cameras":            [_camera(e) for e in where.cameras],
    "provider_sensor_hz": 2.0 * float(rt.policy_rate_hz) if provided else None,
    "modalities":         modalities,
    "status": None if status is None or not bool(status.get("enabled", False)) else {
      "host": str(status.get("host", "127.0.0.1")), "port": int(status.get("port", 8081))},
  }


def runs_in_python(backend: RobotBackend) -> bool:
  """Whether the daemon has to be handed this backend by a provider."""
  return type(backend) not in (FakeBackend, FeetechBackend)


def _backend(backend: RobotBackend, provider_socket: Path) -> dict[str, Any]:
  if type(backend) is FakeBackend:
    return {"kind": "fake"}
  if type(backend) is FeetechBackend:
    return backend.daemon_config()
  if getattr(backend, "physical", False):
    raise ValueError(f"{type(backend).__name__} drives a physical arm from Python; the daemon does not, "
                     "since a crash or a stall there would leave the arm uncontrolled")
  return {"kind": "provider", "socket": str(provider_socket)}


def _control(rt: DictConfig, lower: np.ndarray, upper: np.ndarray, home: np.ndarray) -> dict[str, Any]:
  loop, safety = rt.control_loop, rt.control_loop.safety
  read         = loop.get("read") or {}
  coast        = safety.get("coast_to_stop_time")
  budget       = parse_read_budget(read)

  def per_joint(value: Any) -> list[float]:
    return [float(v) for v in np.broadcast_to(np.asarray(value, dtype=np.float64), lower.shape)]

  tracker   = build_ee_tracker(rt)
  workspace = build_workspace_limiter(rt, tracker=tracker, home_qpos=home)
  if workspace is not None:
    check_home_inside_workspace(workspace, home)
  return {
    "rate_hz":        float(loop.rate_hz),
    "budget_s":       budget if np.isfinite(budget) else None,
    "stale_hold_s":   float(read.get("stale_hold_s", 0.100)),
    "policy_rate_hz": float(rt.policy_rate_hz),
    "coast_s":        None if coast is None else float(coast),
    "lower":          lower.tolist(),
    "upper":          upper.tolist(),
    "v_max":          per_joint(safety.max_velocity),
    "a_max":          per_joint(safety.max_acceleration),
    **_fk(rt),
    "workspace":      None if workspace is None else _workspace(workspace),
  }


def _fk(rt: DictConfig) -> dict[str, Any]:
  from ...common import FK_MODEL_PATH
  from ...common.fk import load_fk_dq

  fk = rt.get("fk") or {}
  dq = np.zeros(5) if fk.get("dq_dir") is None else load_fk_dq(str(fk.get("dq_dir")))
  return {"urdf": str(Path(str(fk.get("model") or FK_MODEL_PATH)).resolve()), "dq": dq.tolist()}


def _workspace(limiter: WorkspaceLimiter) -> dict[str, Any]:
  return {
    "pieces": [
      [[a.tolist(), float(b), bool(o)] for a, b, o in zip(p.A, p.b, p.open, strict=True)]
      for p in limiter.region.pieces],
    "margin_m":     limiter.margin_m,
    "inset_m":      limiter.inset_m,
    "breach_tol_m": limiter.breach_tol_m,
  }


def _leader(rt: DictConfig, jaw: tuple[float, float]) -> dict[str, Any]:
  from lerobot.teleoperators.so_leader import SOLeader  # type: ignore[import-untyped]

  params = _params_dict(rt.leader.get("params"))
  if not params.get("port"):
    raise ValueError("the leader arm needs runtime.leader.params.port (or --leader-port)")
  if not bool(params.get("use_degrees", True)):
    raise ValueError("the daemon reads the leader arm with use_degrees=True only")
  return daemon_arm("teleoperators", SOLeader.name, params.get("calibration_id"), port=str(params["port"]), jaw=jaw)


def _camera(entry: Any) -> dict[str, Any]:
  # The sensor resolves its own params, and opens nothing before start().
  cam = WebcamSensor.from_config(None, **_params_dict(entry.get("params")))
  return {"modality": WebcamSensor.produces[0], **cam.daemon_config()}
