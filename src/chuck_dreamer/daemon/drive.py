"""Runs a :class:`~chuck_dreamer.policy.Policy` on the arm of a daemon.

A policy names what it needs with modalities of the training vocabulary
(``image``, ``joints``, ``ee``, ...). Those the daemon has are translated, those
that perception modules make are computed here, before every action. What takes
too long to compute makes the policy slower, or the daemon refuse its actions,
but never the arm unsafe. While something it needs is missing, such as the image
of a lost camera, the policy is not asked, and the arm stays where it was sent.
"""

from __future__ import annotations

import logging
import shlex
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..policy import Action, ActionSpaceError, Policy
from ..policies.modalities import (
  EE, IMAGE, JOINTS, LEADER_QPOS, PROPRIO, Q_MEAS, ModalityError, RuntimeObservation, T, check_required, compose_modalities,
)
from ..policies.perception import PerceptionModule, PerceptionPipeline
from ..policies.registry import (
  POLICY_SHORTHANDS, accepted_params, component_name, construct, import_symbol, params_dict, registry_spec,
)
from ..policies.teleop import LeaderReader, LeaderState
from .client import ActResult, Arm, Daemon, Observation

logger = logging.getLogger(__name__)

# The daemon's modalities behind each of ours. An image comes from a camera.
SOURCES: dict[str, tuple[str, ...]] = {
  Q_MEAS: ("joints",), JOINTS: ("joints",), PROPRIO: ("joints",), EE: ("tip/arm", "tip_quat/arm"),
}
CAMERA = "camera/"
LEADER = "leader"


@dataclass
class Translation:
  """From the daemon's modalities to ours."""

  wanted: list[str]                 # of the daemon
  camera: str | None                # the modality that is the image
  names:  set[str]                  # ours
  needed: set[str]                  # of ours or theirs: nothing goes without these

  def __call__(self, obs: Observation) -> dict[str, np.ndarray]:
    """All there is this time: a camera may be lost for a while."""
    data = dict(obs.data)
    for name in self.names - set(data):
      sources = (self.camera,) if name == IMAGE else (LEADER,) if name == LEADER_QPOS else SOURCES[name]
      if all(s in obs.data for s in sources):
        data[name] = np.concatenate([obs[s] for s in sources]) if len(sources) > 1 else obs[cast(str, sources[0])]
    return data


def translation(offered: Iterable[str], needed: Iterable[str], camera: str | None = None) -> Translation:
  """What to ask the daemon for, so that there is what is ``needed``.

  An image is only asked for if something needs one, or ``camera`` names it, and
  the leader only if something needs that.
  Whatever the daemon calls by the same name is passed on as it is.
  """
  offered, needed = set(offered), set(needed)
  cameras = sorted(m for m in offered if m.startswith(CAMERA))
  chosen  = None
  if camera is not None:
    chosen = camera if camera.startswith(CAMERA) else CAMERA + camera
    if chosen not in cameras:
      raise ModalityError(f"the daemon has no {chosen}; its cameras: {', '.join(cameras) or 'none'}")
  elif IMAGE in needed:
    if len(cameras) != 1:
      raise ModalityError(f"an image is needed; set daemon.camera to one of: {', '.join(cameras) or 'none there'}")
    chosen = cameras[0]
  names = {ours for ours, theirs in SOURCES.items() if offered.issuperset(theirs)}
  want  = {theirs for ours in names for theirs in SOURCES[ours]} | (needed & offered)
  if chosen is not None:
    names.add(IMAGE)
    want.add(chosen)
  if LEADER_QPOS in needed and LEADER in offered:
    names.add(LEADER_QPOS)
    want.add(LEADER)
  return Translation(sorted(want), chosen, names, needed & (names | offered))


@dataclass
class Drive:
  """A policy, what it needs, and how to run it."""

  policy:        Policy
  rate_hz:       float                    = 10.0
  perception:    list[PerceptionModule]   = field(default_factory=list)
  required:      frozenset[str]           = frozenset()
  name:          str                      = "policy"       # for operators to see
  profile:       str | None               = None
  camera:        str | None               = None
  duration_s:    float | None             = None           # None: the policy's own, or for ever
  recording:     bool | Mapping[str, Any] = False
  #: Makes a leader that is read here rather than by the daemon, given the jaw's
  #: lower and upper limit.
  leader:        Callable[[float, float], LeaderReader] | None = None

  def run(self, daemon: Daemon) -> None:
    """Until the policy is done or the time is up. Raises when the daemon ends it."""
    required  = self.required | set(getattr(self.policy, "requires", ()))
    needed    = required | {c for m in self.perception for c in m.consumes}
    made      = {e for m in self.perception for e in m.emits}
    if self.leader is not None:
      made.add(LEADER_QPOS)
    translate = translation(daemon.info["modalities"], needed - made, self.camera)
    if self.leader is None and LEADER_QPOS in needed - translate.names:
      raise ModalityError("a leader is needed: the daemon has none, and policies.leader.enabled is not set")
    check_required(required, compose_modalities(
      {*translate.names, *translate.wanted}, self.perception, leader_present=self.leader is not None))
    if self.leader is None:
      self._session(daemon, translate, None)
      return
    limits = daemon.info["arm"]
    leader = self.leader(limits["lower"][-1], limits["upper"][-1])
    translate.needed.update({LEADER_QPOS} & needed)
    try:
      leader.start()
      self._session(daemon, translate, leader)
    finally:
      leader.stop()

  def _session(self, daemon: Daemon, translate: Translation, leader: LeaderReader | None) -> None:

    space = str(getattr(self.policy, "action_space", JOINTS))
    with daemon.session(self.name, rate_hz=self.rate_hz, modalities=translate.wanted, action_space=space,
                        profile=self.profile, recording=self.recording) as arm:
      if arm.recording:
        logger.info("the daemon records this as %s", arm.recording)
      self._steps(arm, translate, leader)

  def _steps(self, arm: Arm, translate: Translation, leader: LeaderReader | None) -> None:
    pipeline = PerceptionPipeline(self.perception)
    pipeline.reset()
    self.policy.reset(arm.home_q)
    # Only known once the policy has been reset.
    until   = self.duration_s if self.duration_s is not None else getattr(self.policy, "duration_s", None)
    jaw     = float(arm.start_q[-1])
    refused = 0
    blind   = False
    for obs in arm.steps():
      t = cast(float, obs.t)
      if until is not None and t >= until:
        break
      data: dict[str, Any] = {T: t, **translate(obs)}
      seen  = set(data)
      state = _leader_state(leader, obs)
      if state is not None:
        data[LEADER_QPOS] = state.q
      if gone := translate.needed - set(data):
        if not blind:
          logger.warning("waiting for %s", ", ".join(sorted(gone)))
        blind = True
        continue
      blind = False
      data = pipeline.run(data, t=t)
      action = self.policy.act(RuntimeObservation(
        t=t, q_meas=obs["joints"], leader_qpos=None if state is None else state.q, modalities=data, leader=state))
      jaw    = jaw if action.jaw is None else action.jaw
      result = send(arm, obs, action, jaw)
      if not result.accepted:
        refused += 1
        if result.reason != "paused" and (refused == 1 or refused % 50 == 0):
          logger.warning("%d actions refused so far, the last as %s: is the policy too slow for %g Hz?",
                         refused, result.reason, self.rate_hz)
      made = {name: value for name, value in data.items() if name not in seen}
      if made and arm.recording:
        arm.log(obs, **made)


def _leader_state(leader: LeaderReader | None, obs: Observation) -> LeaderState | None:
  """Where the leader is, whoever reads it, unless it has fallen silent."""
  if leader is not None:
    state = leader.latest()
    return state if state is not None and state.ok else None
  if LEADER not in obs.data:
    return None
  age = obs.age_s[LEADER]
  return LeaderState(q=obs[LEADER], now=time.monotonic() - age, age=age)


def send(arm: Arm, obs: Observation, action: Action, jaw: float) -> ActResult:
  """An action, in the session's action space. ``jaw`` goes with a Cartesian one."""
  given = JOINTS if action.is_joint_space else f"cartesian/{action.frame.value}"
  if given != arm.action_space:
    raise ActionSpaceError(f"the policy sent {action}, but its action_space is {arm.action_space!r}")
  if action.is_joint_space:
    return arm.act(obs, action.q)
  return arm.act(obs, pos=action.pos, quat=action.quat, jaw=jaw)


# -- from the config ---------------------------------------------------------------

def from_config(cfg: DictConfig) -> Drive:
  """The policy and perception under ``cfg.policies``, to run as ``cfg.daemon`` says."""
  from ..config_compose import component_list

  rt     = cfg.policies
  spec   = registry_spec(rt.policy)
  params = accepted_params(import_symbol(spec["target"]), spec["params"], spec["target"])
  name   = component_name(spec["target"], POLICY_SHORTHANDS)
  recording = {"prefix": rt.logging.get("prefix") or name, "metadata": recording_metadata(cfg)}
  return Drive(
    policy=cast(Policy, construct({"target": spec["target"], "params": params})),
    rate_hz=float(rt.policy_rate_hz),
    perception=[_perception_module(cfg, entry) for entry in component_list(rt.get("perception"), "policies.perception")],
    required=frozenset(str(m) for m in rt.get("required_modalities") or ()),
    name=name,
    profile=cfg.daemon.safety_profile,
    camera=cfg.daemon.camera,
    duration_s=None if rt.duration_s is None else float(rt.duration_s),
    leader=(lambda lower, upper: build_leader(cfg, lower, upper)) if rt.leader.enabled else None,
    recording=recording if rt.logging.enabled else False,
  )


def _perception_module(cfg: DictConfig, entry: Mapping[str, Any]) -> PerceptionModule:
  target, params = str(entry["target"]), params_dict(entry.get("params"))
  factory        = import_symbol(target)
  build          = getattr(factory, "from_config", None)
  if callable(build):
    return cast(PerceptionModule, build(cfg, **params))
  return cast(PerceptionModule, construct({"target": target, "params": params}))


def build_leader(cfg: DictConfig, jaw_lower: float, jaw_upper: float) -> LeaderReader:
  """The reader under ``policies.leader``, whether enabled or not."""
  leader_cfg           = cfg.policies.leader
  target               = str(leader_cfg.target)
  params               = params_dict(leader_cfg.get("params"))
  spec: dict[str, Any] = {"target": target, "params": params}

  # One construction contract (LeaderReader docstring): the resolved jaw
  # bounds are injected on *every* path, so a config-aware reader can never
  # silently miss the limits of its jaw. from_config is preferred (it also
  # absorbs params leaked from a previous target after a config merge);
  # readers without one get a direct construct with the same injection.
  factory     = import_symbol(target)
  from_config = getattr(factory, "from_config", None)
  if callable(from_config):
    return cast(LeaderReader, from_config(cfg, jaw_lower=jaw_lower, jaw_upper=jaw_upper, **params))
  return cast(LeaderReader, construct(spec, jaw_lower=jaw_lower, jaw_upper=jaw_upper))


def recording_metadata(cfg: DictConfig) -> dict[str, str]:
  """How the run was set up, as ``{key: text}``; the daemon writes it into the recording.

  ``config`` is the fully merged config (defaults, groups, ``-c``, ``-o``).
  The command line and seed are kept because they are invisible afterwards.
  """
  meta = {"config": _to_yaml(cfg), "command": shlex.join(sys.argv)}
  if cfg.get("composition") is not None:
    meta["composition"] = OmegaConf.to_yaml(cfg.composition)
  if cfg.get("seed") is not None:
    meta["seed"] = str(cfg.seed)
  return meta


def _to_yaml(node) -> str:
  """``node`` as YAML, resolved where it can be."""
  try:
    return OmegaConf.to_yaml(node, resolve=True)
  except Exception:                                      # noqa: BLE001
    # An interpolation that does not resolve yet must not cost the recording.
    return OmegaConf.to_yaml(node)
