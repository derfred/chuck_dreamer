"""Runs a :class:`~chuck_dreamer.policy.Policy` on the arm of a daemon.

:func:`run` is all that a script needs; examples are in ``examples/``.

A policy names what it needs with modalities of the training vocabulary
(``image``, ``joints``, ``ee``, ...). Those the daemon has are translated, those
that perception modules make are computed here, before every action. What takes
too long to compute makes the policy slower, or the daemon refuse its actions,
but never the arm unsafe. While something it needs is missing, such as the image
of a lost camera, the policy is not asked, and the arm stays where it was sent.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shlex
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..daemon.client import ActResult, Arm, Daemon, Observation
from ..daemon.protocol import SOCKET, DaemonError
from ..daemon.robot import CAMERA
from ..policy import Action, ActionSpaceError, Policy
from .journal import Journal
from .modalities import (
  EE, IMAGE, JOINTS, LEADER_QPOS, PROPRIO, Q_MEAS, ModalityError, RuntimeObservation, T, Unsupported, check_required, compose_modalities,
)
from .perception import PerceptionModule, PerceptionPipeline
from .teleop import LeaderReader, LeaderState

logger = logging.getLogger(__name__)

# The daemon's modalities behind each of ours. An image comes from a camera.
SOURCES: dict[str, tuple[str, ...]] = {
  Q_MEAS: ("joints",), JOINTS: ("joints",), PROPRIO: ("joints",), EE: ("tip/arm", "tip_quat/arm"),
}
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
      raise ModalityError(f"an image is needed; choose one with `camera` or --camera: {', '.join(cameras) or 'none there'}")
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
  perception:    Sequence[PerceptionModule] = ()
  name:          str                      = "policy"       # for operators to see
  profile:       str | None               = None
  camera:        str | None               = None
  duration_s:    float | None             = None           # None: the policy's own, or for ever
  recording:     bool | Mapping[str, Any] = False
  #: One that stands in for the daemon's.
  leader:        LeaderReader | None      = None

  def run(self, daemon: Daemon) -> None:
    """Until the policy is done or the time is up. Raises when the daemon ends it."""
    robot = daemon.robot
    if self.profile is not None:
      if self.profile not in robot.profiles:
        raise Unsupported(f"no safety profile {self.profile!r}; there are {', '.join(robot.profiles)}")
      robot = replace(robot, profile=robot.profiles[self.profile])
    # What it says about itself, such as `requires`, may depend on the robot.
    if callable(setup := getattr(self.policy, "setup", None)):
      setup(robot)
    required  = frozenset(getattr(self.policy, "requires", ()))
    needed    = required | {c for m in self.perception for c in m.consumes}
    made      = {e for m in self.perception for e in m.emits}
    if self.leader is not None:
      made.add(LEADER_QPOS)
    translate = translation(robot.modalities, needed - made, self.camera)
    if self.leader is None and LEADER_QPOS in needed - translate.names:
      raise ModalityError("a leader is needed: the daemon has none, and the script gives none")
    check_required(required, compose_modalities(
      {*translate.names, *translate.wanted}, self.perception, leader_present=self.leader is not None))
    if self.leader is None:
      self._session(daemon, translate, None)
      return
    translate.needed.update({LEADER_QPOS} & needed)
    try:
      self.leader.start()
      self._session(daemon, translate, self.leader)
    finally:
      self.leader.stop()

  def _session(self, daemon: Daemon, translate: Translation, leader: LeaderReader | None) -> None:

    space = str(getattr(self.policy, "action_space", JOINTS))
    with daemon.session(self.name, rate_hz=self.rate_hz, modalities=translate.wanted, action_space=space,
                        profile=self.profile, recording=self.recording) as arm:
      if arm.recording:
        logger.info("the daemon records this as %s", arm.recording)
      with Journal(arm) as journal:
        self._steps(arm, translate, leader, journal)

  def _steps(self, arm: Arm, translate: Translation, leader: LeaderReader | None, journal: Journal) -> None:
    pipeline = PerceptionPipeline(list(self.perception))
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
        journal.send(obs, {})
        continue
      blind = False
      data = pipeline.run(data, t=t)
      given  = RuntimeObservation(
        t=t, q_meas=obs["joints"], leader_qpos=None if state is None else state.q, modalities=data, leader=state)
      action = self.policy.act(given)
      jaw    = jaw if action.jaw is None else action.jaw
      result = send(arm, obs, action, jaw)
      if not result.accepted:
        refused += 1
        if result.reason != "paused" and (refused == 1 or refused % 50 == 0):
          logger.warning("%d actions refused so far, the last as %s: is the policy too slow for %g Hz?",
                         refused, result.reason, self.rate_hz)
      made = {name: value for name, value in data.items() if name not in seen}
      journal.send(obs, {**made, **given.metrics})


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


# -- scripts -----------------------------------------------------------------------

def arguments(description: str | None = None) -> argparse.ArgumentParser:
  """The options of every policy script. Add your own, and give :func:`run` the result as ``args``."""
  ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--socket", default=os.environ.get("CHUCKD_SOCKET", SOCKET),
                  help=f"of the daemon, or tcp://host:port; by default $CHUCKD_SOCKET, or {SOCKET}")
  ap.add_argument("--token-file", type=Path, help="for a daemon on another computer; or put the token in $CHUCKD_TOKEN")
  ap.add_argument("--images", choices=("raw", "jpeg"), help="how they are sent; by default jpeg over the network, else raw")
  ap.add_argument("--safety", metavar="PROFILE", help="a safety profile of the daemon")
  ap.add_argument("--camera", help="the daemon's camera that is the modality `image`")
  ap.add_argument("--rate", type=float, metavar="HZ", help="actions a second")
  ap.add_argument("--duration", type=float, metavar="S", help="seconds until it ends")
  ap.add_argument("--no-log", action="store_true", help="do not have the daemon record the session")
  return ap


def run(
  policy: Policy,
  *,
  name: str | None = None,
  rate_hz: float = 10.0,
  duration_s: float | None = None,
  safety: str | None = None,
  camera: str | None = None,
  perception: Sequence[PerceptionModule] = (),
  leader: LeaderReader | None = None,
  record: bool = True,
  metadata: Mapping[str, Any] | None = None,
  args: argparse.Namespace | None = None,
) -> None:
  """Run ``policy`` on the daemon's arm, until it is done or Ctrl-C.

  For scripts: it reads the command line (:func:`arguments`), whose options win
  over what is given here, and ends the process with a message if something is
  wrong. Elsewhere use :class:`Drive`.

  ``name`` is what operators see, and how its recordings start; by default that
  of the class. ``duration_s``: by default the policy's own, or for ever.
  ``safety`` is one of the daemon's profiles, by default the daemon's default.
  ``camera`` is only needed to choose one of several. ``perception`` runs in
  this order before every action. ``leader`` stands in for the daemon's.
  ``metadata`` are facts about this run for the recording, such as the checkpoint.
  """
  args = arguments().parse_args() if args is None else args
  logging.basicConfig(level=logging.INFO)
  either = lambda option, given: given if option is None else option      # noqa: E731
  name   = name or snake_case(type(policy).__name__)
  about  = {**recording_metadata(), **{key: str(value) for key, value in (metadata or {}).items()}}
  drive  = Drive(
    policy, rate_hz=either(args.rate, rate_hz), perception=perception, name=name,
    profile=either(args.safety, safety), camera=either(args.camera, camera),
    duration_s=either(args.duration, duration_s), leader=leader,
    recording={"prefix": name, "metadata": about} if record and not args.no_log else False)
  try:
    token = args.token_file.expanduser().read_text().strip() if args.token_file else None
  except OSError as e:
    sys.exit(f"no token: {e}")
  try:
    daemon = Daemon(args.socket, token=token, images=args.images)
  except (DaemonError, ValueError) as e:
    sys.exit(str(e))
  except OSError as e:
    sys.exit(f"no daemon on {args.socket}: {e}")
  try:
    with daemon:
      drive.run(daemon)
  except KeyboardInterrupt:
    logger.info("stopped; the arm holds")
  except DaemonError as e:
    sys.exit(f"{e} (or give --no-log)" if e.code == "recording_unavailable" else str(e))
  except Unsupported as e:
    sys.exit(str(e))
  except ConnectionError as e:
    sys.exit(f"lost the daemon: {e}")


def snake_case(name: str) -> str:
  """``PickCube`` -> ``pick_cube``."""
  return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).lower()


def recording_metadata() -> dict[str, str]:
  """What is run, as ``{key: text}``; the daemon writes it into the recording."""
  meta   = {"command": shlex.join(sys.argv)}
  script = getattr(sys.modules.get("__main__"), "__file__", None)
  if script is not None:
    try:
      meta["script"] = Path(script).read_text()
    except (OSError, UnicodeDecodeError):
      pass                           # not a reason not to run
  return meta
