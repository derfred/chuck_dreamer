"""Runs a :class:`~chuck_dreamer.policy.Policy` on the arm of a daemon.

:func:`~chuck_dreamer.policies.run` or a :class:`~chuck_dreamer.policies.Survey`
is all that a script needs; examples are in ``examples/``. The survey chooses
what to ask the daemon for; :class:`Drive` asks for it and runs the policy.

A policy names what it needs with modalities of the training vocabulary
(``image``, ``joints``, ``ee``, ...) or the daemon's. Those the daemon has are translated, those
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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..daemon.client import ActResult, Arm, Daemon, Observation
from ..daemon.protocol import SOCKET
from ..policy import Action, ActionSpaceError, Policy
from .journal import Journal
from .modalities import EE, IMAGE, JOINTS, LEADER_QPOS, PROPRIO, Q_MEAS, RuntimeObservation, T
from .perception import PerceptionPipeline
from .teleop import LeaderReader, LeaderState

if TYPE_CHECKING:
  from .survey import Plan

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


@dataclass
class Drive:
  """A policy, what to ask the daemon for, and how long and how fast to run it."""

  policy:        Policy
  plan:          Plan
  rate_hz:       float                    = 10.0
  name:          str                      = "policy"       # for operators to see
  duration_s:    float | None             = None           # None: the policy's own, or for ever
  recording:     bool | Mapping[str, Any] = False

  def run(self, daemon: Daemon) -> None:
    """Until the policy is done or the time is up. Raises when the daemon ends it."""
    leader = self.plan.leader
    if leader is None:
      self._session(daemon, self.plan.translate, None)
      return
    try:
      leader.start()
      self._session(daemon, self.plan.translate, leader)
    finally:
      leader.stop()

  def _session(self, daemon: Daemon, translate: Translation, leader: LeaderReader | None) -> None:
    plan = self.plan
    with daemon.session(self.name, rate_hz=self.rate_hz, modalities=translate.wanted, action_space=plan.action_space,
                        profile=plan.profile.name, recording=self.recording) as arm:
      if arm.recording:
        logger.info("the daemon records this as %s", arm.recording)
      with Journal(arm) as journal:
        self._steps(arm, translate, leader, journal)

  def _steps(self, arm: Arm, translate: Translation, leader: LeaderReader | None, journal: Journal) -> None:
    pipeline = PerceptionPipeline(list(self.plan.perception))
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
          logger.warning("waiting for %s", ", ".join(sorted(gone & set(translate.wanted) or gone)))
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
  """The options of every policy script. Add your own, and give the result to
  :func:`~chuck_dreamer.policies.run` or a :class:`~chuck_dreamer.policies.Survey` as ``args``."""
  ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--socket", default=os.environ.get("CHUCKD_SOCKET", SOCKET),
                  help=f"of the daemon, or tcp://host:port; by default $CHUCKD_SOCKET, or {SOCKET}")
  ap.add_argument("--token-file", type=Path, help="for a daemon on another computer; or put the token in $CHUCKD_TOKEN")
  ap.add_argument("--images", choices=("raw", "jpeg"), help="how they are sent; by default jpeg over the network, else raw")
  ap.add_argument("--safety", metavar="PROFILE", help="a safety profile of the daemon")
  ap.add_argument("--camera", help="the daemon's camera that is the modality `image`")
  ap.add_argument("--require", action="append", default=[], metavar="MODALITY",
                  help="needed besides what the script says; a|b: one of these, the first there is")
  ap.add_argument("--prefer", action="append", default=[], metavar="MODALITY", help="taken if there is one, as --require")
  ap.add_argument("--without", action="append", default=[], metavar="MODALITY", help="not taken, even if there is one")
  ap.add_argument("--action-space", help="instead of what the script says, such as cartesian/table")
  ap.add_argument("--dry-run", action="store_true", help="say what would be asked of the daemon, and move nothing")
  ap.add_argument("--rate", type=float, metavar="HZ", help="actions a second")
  ap.add_argument("--duration", type=float, metavar="S", help="seconds until it ends")
  ap.add_argument("--no-log", action="store_true", help="do not have the daemon record the session")
  return ap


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
