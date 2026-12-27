"""Looks over what a daemon offers, takes what a script asks for, and runs a policy with it.

A script asks a :class:`Survey`, one thing at a time, and decides itself what to
do when something is not there::

  with Survey() as survey:
    wrist = survey.prefer("camera/wrist")                       # None if there is none
    front = survey.require("camera/front")                      # or it raises Unsupported
    space = survey.require_action_space("cartesian/table", "cartesian/arm")
    survey.run(Grasp(camera=wrist or front, cartesian=space))

Each ``prefer...`` gives the first of its arguments there is, or None; each
``require...`` the same, or raises :class:`~chuck_dreamer.policies.Unsupported`
with the reason. In ``with``, that ends the script with the reason.

A policy is not asked while something required is missing, but goes on without
what was only preferred: ``"camera/wrist" in obs.modalities`` tells it each time.

The command line has the last word: ``--without`` hides a modality from the
survey, ``--action-space``, ``--safety`` and ``--camera`` replace what the script
asks for, ``--require`` and ``--prefer`` add to it, and ``--dry-run`` says what
would be asked of the daemon, and moves nothing.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self

from ..daemon.client import Daemon
from ..daemon.protocol import DaemonError
from ..daemon.robot import CAMERA, Profile, Robot
from ..policy import Policy
from .drive import LEADER, SOURCES, Drive, Translation, arguments, recording_metadata, snake_case
from .modalities import EE, IMAGE, JOINTS, LEADER_QPOS, PROPRIO, Q_MEAS, T, Unsupported
from .perception import PerceptionModule
from .teleop import LeaderReader

logger = logging.getLogger(__name__)

#: Taken whenever there is what they come from; nobody is told when there is not.
ALWAYS = (Q_MEAS, JOINTS, PROPRIO, EE)


class NoDaemon(Exception):
  """There is no daemon to survey, or it would not let us in."""


@dataclass(frozen=True)
class Plan:
  """What to ask the daemon for, and how to make of it what the policy sees."""

  action_space: str
  profile:      Profile
  translate:    Translation
  perception:   tuple[PerceptionModule, ...] = ()
  leader:       LeaderReader | None = field(default=None, repr=False)


class Survey:
  """A daemon's robot, and what a script has chosen of it so far.

  It connects, with the options of the command line
  (:func:`~chuck_dreamer.policies.arguments`), when it is first asked.
  """

  def __init__(self, args: argparse.Namespace | None = None) -> None:
    self.args        = arguments().parse_args() if args is None else args
    self.without     = frozenset(self._option("without") or ())
    #: What was asked for and found, by what was asked: ``{"camera/wrist|camera/front": "camera/front"}``.
    self.required:  dict[str, str] = {}
    self.preferred: dict[str, str] = {}
    #: What was preferred and not found, and why.
    self.missing:   dict[str, str] = {}
    self.perception: tuple[PerceptionModule, ...] = ()
    self.leader:     LeaderReader | None = None
    self._camera:    str | None = None
    self._space:     str | None = None
    self._profile:   Profile | None = None
    self._daemon:    Daemon | None = None

  # -- the daemon ------------------------------------------------------------------

  @property
  def daemon(self) -> Daemon:
    if self._daemon is None:
      args = self.args
      try:
        token = args.token_file.expanduser().read_text().strip() if self._option("token_file") else None
      except OSError as e:
        raise NoDaemon(f"no token: {e}") from e
      try:
        self._daemon = Daemon(args.socket, token=token, images=self._option("images"))
      except (DaemonError, ValueError) as e:
        raise NoDaemon(str(e)) from e
      except OSError as e:
        raise NoDaemon(f"no daemon on {args.socket}: {e}") from e
    return self._daemon

  @property
  def robot(self) -> Robot:
    """All the daemon offers: arm, modalities, action spaces, safety profiles."""
    return self.daemon.robot

  def close(self) -> None:
    if self._daemon is not None:
      self._daemon.close()

  def __enter__(self) -> Self:
    return self

  def __exit__(self, kind: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None) -> bool:
    """Hangs up, and ends the script with the reason if it is one a user can act on."""
    self.close()
    if isinstance(e, KeyboardInterrupt):
      logger.info("stopped; the arm holds")
      return True
    if isinstance(e, DaemonError):
      sys.exit(f"{e} (or give --no-log)" if e.code == "recording_unavailable" else str(e))
    if isinstance(e, (Unsupported, NoDaemon)):
      sys.exit(str(e))
    if isinstance(e, ConnectionError):
      sys.exit(f"lost the daemon: {e}")
    return False

  # -- where modalities come from --------------------------------------------------

  def use_perception(self, *modules: PerceptionModule) -> Survey:
    """Modules that make modalities from others, in this order, before every action."""
    self.perception = (*self.perception, *modules)
    return self

  def use_leader(self, leader: LeaderReader) -> Survey:
    """A leader that stands in for the daemon's, for ``leader_qpos``."""
    self.leader = leader
    return self

  def use_camera(self, name: str) -> str:
    """The daemon's camera that is ``image``; ``--camera`` wins. Raises if there is none such."""
    cli     = self._option("camera")
    chosen  = cli or name
    chosen  = chosen if chosen.startswith(CAMERA) else CAMERA + chosen
    cameras = sorted(n for n in self.robot.modalities if n.startswith(CAMERA))
    if chosen not in cameras:
      raise Unsupported(f"the daemon has no {chosen}; its cameras: {', '.join(cameras) or 'none'}")
    self._camera = chosen
    return chosen

  # -- modalities ------------------------------------------------------------------

  def why_not(self, name: str) -> str | None:
    """None if there is ``name``, else why not."""
    return self._why_not(name, len(self.perception))

  def prefer(self, *names: str) -> str | None:
    """The first of ``names`` there is, which the policy will then be given when
    there is one; or None. ``"a|b"`` is the same as ``"a", "b"``."""
    names = _split(names)
    found, why = self._first(names)
    if found is None:
      self.missing["|".join(names)] = why
      return None
    self.preferred["|".join(names)] = found
    return found

  def require(self, *names: str) -> str:
    """The first of ``names`` there is, without which the policy will not be asked.
    Raises :class:`~chuck_dreamer.policies.Unsupported` if there is none."""
    names = _split(names)
    found, why = self._first(names)
    if found is None:
      need = names[0] if len(names) == 1 else f"one of {', '.join(names)}"
      raise Unsupported(f"{need} is needed, but {why}")
    self.required["|".join(names)] = found
    self.preferred.pop("|".join(names), None)
    return found

  def _first(self, names: tuple[str, ...]) -> tuple[str | None, str]:
    reasons = []
    for name in names:
      why = self.why_not(name)
      if why is None:
        return name, ""
      reasons.append(why)
    return None, "; ".join(reasons)

  def _why_not(self, name: str, before: int) -> str | None:
    modules = self.perception
    if name in self.without:
      return f"{name} is left out"
    if name == T:
      return None
    for i in reversed(range(before)):
      if name in modules[i].emits:
        for c in modules[i].consumes:
          if (why := self._why_not(c, i)) is not None:
            return f"{modules[i].name} makes it from {c}, but {why}"
        return None
    if name == IMAGE:
      camera, why = self._image()
      return why if camera is None else self._why_not(camera, 0)
    if name == LEADER_QPOS:
      if self.leader is not None:
        return None
      return None if (why := self._why_not(LEADER, 0)) is None else f"{why}, nor does the script give one"
    if SOURCES.get(name, (name,)) != (name,):                 # joints is joints
      return next((why for s in SOURCES[name] if (why := self._why_not(s, 0)) is not None), None)
    offered = self.robot.modalities.get(name)
    if offered is None:
      return f"the daemon has no {name}"
    return f"{name} has none now: {offered.trouble}" if offered.trouble else None

  def _image(self) -> tuple[str | None, str]:
    """The camera that is ``image``, or why there is none."""
    if self._camera is None and self._option("camera"):
      self.use_camera(self._option("camera"))
    if self._camera is not None:
      return self._camera, ""
    cameras = sorted(n for n in self.robot.modalities if n.startswith(CAMERA) and n not in self.without)
    if len(cameras) == 1:
      return cameras[0], ""
    if not cameras:
      return None, "the daemon has no camera"
    return None, f"there are several cameras; choose one with use_camera or --camera: {', '.join(cameras)}"

  # -- how it acts, and how safely -------------------------------------------------

  def prefer_action_space(self, *spaces: str) -> str | None:
    """The first of ``spaces`` the daemon can act in, or None. ``--action-space`` replaces them."""
    candidates = (self._option("action_space"),) if self._option("action_space") else spaces
    self._space = next((s for s in candidates if s in self.robot.action_spaces), None)
    return self._space

  def require_action_space(self, *spaces: str) -> str:
    """The same, or raises."""
    if (space := self.prefer_action_space(*spaces)) is None:
      candidates = (self._option("action_space"),) if self._option("action_space") else spaces
      raise Unsupported(f"the daemon cannot act in {' or '.join(candidates)}; it can in {', '.join(self.robot.action_spaces)}")
    return space

  def prefer_profile(self, *names: str) -> Profile | None:
    """The first of the daemon's safety profiles ``names``, or None. ``--safety`` replaces them."""
    candidates = (self._option("safety"),) if self._option("safety") else names
    profiles   = self.robot.profiles
    self._profile = next((profiles[n] for n in candidates if n in profiles), None)
    return self._profile

  def require_profile(self, *names: str) -> Profile:
    """The same, or raises."""
    if (profile := self.prefer_profile(*names)) is None:
      candidates = (self._option("safety"),) if self._option("safety") else names
      raise Unsupported(f"no safety profile {' or '.join(map(repr, candidates))}; there are {', '.join(self.robot.profiles)}")
    return profile

  @property
  def profile(self) -> Profile:
    """The safety profile in force: the one chosen, ``--safety``, or the daemon's default."""
    if self._profile is None:
      return self.require_profile(self._option("safety")) if self._option("safety") else self.robot.profile
    return self._profile

  # -- running ---------------------------------------------------------------------

  def plan(self, policy: Any = None) -> Plan:
    """What to ask the daemon for: all that was chosen, what ``policy`` says it
    ``requires`` and ``prefers``, and what the command line adds. Raises if
    something required is not there."""
    for need in (*getattr(policy, "requires", ()), *(self._option("require") or ())):
      self.require(need)
    for need in (*getattr(policy, "prefers", ()), *(self._option("prefer") or ())):
      if "|".join(_split((need,))) not in self.required:
        self.prefer(need)
    if (self._camera or self._option("camera")) and self.why_not(IMAGE) is None:     # chosen, so taken
      self.preferred.setdefault(IMAGE, IMAGE)
    declared = getattr(policy, "action_space", None)
    space    = self._space
    if space is None:
      space = self.require_action_space(*((declared,) if declared else (JOINTS,)))
    if declared is not None and declared != space:
      raise Unsupported(f"the policy acts in {declared}, but {space} was chosen")

    end      = len(self.perception)
    # So that each module runs when there is what it needs.
    silent   = [n for n in (*ALWAYS, *(e for m in self.perception for e in m.emits)) if self.why_not(n) is None]
    needed   = {"joints"}.union(*(self._sources(n, end) for n in self.required.values()))
    present  = needed.union(*(self._sources(n, end) for n in (*self.preferred.values(), *silent)))
    names    = {n for n in present if n in SOURCES or n == IMAGE or (n == LEADER_QPOS and self.leader is None)}
    camera   = self._image()[0] if IMAGE in names else None
    wanted   = sorted(n for n in present if n in self.robot.modalities)
    return Plan(space, self.profile, Translation(wanted, camera, names, needed), self.perception, self.leader)

  def _sources(self, name: str, before: int) -> set[str]:
    """What must be in an observation, before perception, for there to be ``name``."""
    if name == T:
      return set()
    for i in reversed(range(before)):
      if name in self.perception[i].emits:
        return set().union(*(self._sources(c, i) for c in self.perception[i].consumes))
    if name == IMAGE:
      camera = self._image()[0]
      return {IMAGE, *self._sources(camera, 0)} if camera else {IMAGE}
    if name == LEADER_QPOS:
      return {LEADER_QPOS} if self.leader is not None else {LEADER_QPOS, LEADER}
    return {name, *SOURCES.get(name, ())}

  def describe(self, plan: Plan | None = None) -> str:
    """What was chosen, for people to read."""
    p     = self.profile
    lines = [f"safety profile: {p.name}" + (f" ({p.description})" if p.description else "")]
    if plan is not None:
      lines.append(f"action space:   {plan.action_space}")
    for kind, chosen in (("required ", self.required), ("preferred", self.preferred)):
      lines += [f"{kind}:      {need}" + (f" -> {name}" if name != need else "") for need, name in chosen.items()]
    lines += [f"missing:        {need}: {why}" for need, why in self.missing.items()]
    if plan is not None:
      lines.append(f"asks for:       {', '.join(plan.translate.wanted)}")
    return "\n".join(lines)

  def run(
    self,
    policy: Policy,
    *,
    name: str | None = None,
    rate_hz: float = 10.0,
    duration_s: float | None = None,
    record: bool = True,
    metadata: Mapping[str, Any] | None = None,
  ) -> None:
    """Run ``policy`` on the daemon's arm with what was chosen, until it is done or Ctrl-C.

    ``--rate``, ``--duration`` and ``--no-log`` win over what is given here.
    ``name`` is what operators see, and how its recordings start; by default
    that of the class. ``duration_s``: by default the policy's own, or for ever.
    ``metadata`` are facts about this run for the recording, such as the checkpoint.
    """
    logging.basicConfig(level=logging.INFO)
    plan = self.plan(policy)
    if self._option("dry_run"):
      print(self.describe(plan))
      sys.exit(0)
    logger.info("chosen\n%s", self.describe(plan))
    either = lambda option, given: given if self._option(option) is None else self._option(option)     # noqa: E731
    name   = name or snake_case(type(policy).__name__)
    record = record and not self._option("no_log")
    about  = {**recording_metadata(), **{key: str(value) for key, value in (metadata or {}).items()}}
    Drive(policy, plan, rate_hz=either("rate", rate_hz), name=name, duration_s=either("duration", duration_s),
          recording={"prefix": name, "metadata": about} if record else False).run(self.daemon)

  def _option(self, name: str) -> Any:
    return getattr(self.args, name, None)


def _split(names: tuple[str, ...]) -> tuple[str, ...]:
  split = tuple(n.strip() for name in names for n in name.split("|") if n.strip())
  if not split:
    raise ValueError(f"no modality in {names!r}")
  return split


def run(
  policy: Policy,
  *,
  name: str | None = None,
  rate_hz: float = 10.0,
  duration_s: float | None = None,
  safety: str | None = None,
  camera: str | None = None,
  perception: tuple[PerceptionModule, ...] | list[PerceptionModule] = (),
  leader: LeaderReader | None = None,
  record: bool = True,
  metadata: Mapping[str, Any] | None = None,
  args: argparse.Namespace | None = None,
) -> None:
  """Run ``policy`` on the daemon's arm, with what it ``requires`` and ``prefers``.

  For scripts that need to choose nothing more; the command line wins over what
  is given here, and what cannot be had ends the script with the reason.
  ``metadata`` are facts about this run for the recording, such as the checkpoint.
  """
  with Survey(args) as survey:
    survey.use_perception(*perception)
    if leader is not None:
      survey.use_leader(leader)
    if safety is not None:
      survey.require_profile(safety)
    if camera is not None:
      survey.use_camera(camera)
    survey.run(policy, name=name, rate_hz=rate_hz, duration_s=duration_s, record=record, metadata=metadata)
