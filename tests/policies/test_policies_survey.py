"""What a :class:`~chuck_dreamer.policies.Survey` finds on a robot, without a daemon."""

from __future__ import annotations

import numpy as np
import pytest

from chuck_dreamer.daemon import ArmInfo, Box, Modality, Profile, Robot
from chuck_dreamer.policies import Survey, Unsupported, arguments


def robot(*cameras: str, lost: dict[str, str] | None = None, leader: bool = False) -> Robot:
  lost  = lost or {}
  names = ["joints", "tip/arm", "tip_quat/arm", "tip/table", *(f"camera/{c}" for c in cameras), *(["leader"] if leader else [])]
  zeros = np.zeros(6)
  box   = Box(np.zeros(3), np.ones(3), None)
  profiles = {name: Profile(name, None, zeros, zeros, 0.5, 0.2, workspace) for name, workspace in (("careful", box), ("unboxed", None))}
  return Robot(
    arm=ArmInfo("fake", ("a", "b", "c", "d", "e", "jaw"), zeros, zeros, zeros, zeros, 100.0),
    modalities={n: Modality(n, "f64", (3,), "m", None, 30.0, n, lost.get(n)) for n in names},
    action_spaces=("joints", "cartesian/arm", "cartesian/table"), profiles=profiles, profile=profiles["careful"])


class FakeDaemon:
  def __init__(self, robot: Robot) -> None:
    self.robot = robot

  def close(self) -> None:
    pass


def survey(on: Robot, *argv: str) -> Survey:
  s = Survey(arguments().parse_args(list(argv)))
  s._daemon = FakeDaemon(on)          # type: ignore[assignment]
  return s


class Bar:
  name, consumes, emits = "bar_finder", ("image",), ("bar",)


def test_what_is_required_is_asked_for_and_waited_for():
  s = survey(robot("front", "wrist"))
  assert s.require("camera/front") == "camera/front" and s.require("tip/table") == "tip/table"
  plan = s.plan()
  assert {"camera/front", "tip/table", "joints", "tip/arm"} <= set(plan.translate.wanted)
  assert plan.translate.needed >= {"camera/front", "tip/table", "joints"}
  assert "camera/wrist" not in plan.translate.wanted and "tip/arm" not in plan.translate.needed


def test_of_several_the_first_there_is_is_taken():
  assert survey(robot("front", "wrist")).require("camera/wrist", "camera/front") == "camera/wrist"
  assert survey(robot("front")).require("camera/wrist|camera/front") == "camera/front"
  assert survey(robot("front", "wrist", lost={"camera/wrist": "unplugged"})).prefer("camera/wrist", "camera/front") == "camera/front"
  with pytest.raises(Unsupported, match="one of camera/wrist, camera/front is needed, but the daemon has no camera/wrist"):
    survey(robot("side")).require("camera/wrist", "camera/front")


def test_what_is_only_preferred_may_be_missing_and_is_not_waited_for():
  s = survey(robot("front", lost={"camera/front": "too dark"}))
  assert s.prefer("camera/wrist") is None and s.prefer("camera/front") is None
  assert s.missing == {"camera/wrist": "the daemon has no camera/wrist", "camera/front": "camera/front has none now: too dark"}
  assert s.why_not("camera/front") == "camera/front has none now: too dark" and s.why_not("tip/table") is None
  s = survey(robot("front"))
  assert s.prefer("camera/front") == "camera/front"
  plan = s.plan()
  assert "camera/front" in plan.translate.wanted and "camera/front" not in plan.translate.needed


def test_the_command_line_adds_and_takes_away():
  s = survey(robot("front"), "--require", "tip/table", "--prefer", "camera/wrist|camera/front")
  s.plan()
  assert s.required == {"tip/table": "tip/table"} and s.preferred == {"camera/wrist|camera/front": "camera/front"}
  s = survey(robot("front"), "--without", "camera/front")
  assert s.prefer("camera/front") is None and s.missing == {"camera/front": "camera/front is left out"}
  assert "camera/front" not in s.plan().translate.wanted
  with pytest.raises(Unsupported, match="tip/table is needed, but tip/table is left out"):
    survey(robot(), "--without", "tip/table").require("tip/table")
  with pytest.raises(Unsupported, match="tip/world is needed"):
    survey(robot(), "--require", "tip/world").plan()


def test_an_image_comes_from_the_only_camera_or_the_chosen_one():
  s = survey(robot("front"))
  s.require("image")
  assert s.plan().translate.camera == "camera/front"
  with pytest.raises(Unsupported, match="several cameras.*--camera"):
    survey(robot("front", "wrist")).require("image")
  s = survey(robot("front", "wrist"))
  assert s.use_camera("wrist") == "camera/wrist" and s.require("image") == "image"
  assert s.plan().translate.camera == "camera/wrist"
  s = survey(robot("front", "wrist"), "--camera", "front")
  assert s.use_camera("wrist") == "camera/front"                                # the command line wins
  assert survey(robot("front", "wrist"), "--camera", "front").plan().translate.camera == "camera/front"
  with pytest.raises(Unsupported, match="no camera/side"):
    survey(robot("front"), "--camera", "side").plan()


def test_perception_makes_what_is_needed_from_what_there_is():
  s = survey(robot("front")).use_perception(Bar())
  assert s.require("bar") == "bar" and {"image", "camera/front"} <= s.plan().translate.needed
  with pytest.raises(Unsupported, match="bar is needed, but bar_finder makes it from image, but the daemon has no camera"):
    survey(robot()).use_perception(Bar()).require("bar")
  plan = survey(robot("front")).use_perception(Bar()).plan()
  assert "camera/front" in plan.translate.wanted and "camera/front" not in plan.translate.needed     # it runs when it can


def test_a_policy_says_what_it_requires_prefers_and_does():
  class Policy:
    requires     = ("tip/table",)
    prefers      = ("camera/wrist|camera/front",)
    action_space = "cartesian/table"
  s    = survey(robot("front"))
  plan = s.plan(Policy())
  assert s.required == {"tip/table": "tip/table"} and s.preferred == {"camera/wrist|camera/front": "camera/front"}
  assert plan.action_space == "cartesian/table"
  s = survey(robot())
  s.require_action_space("cartesian/arm")
  with pytest.raises(Unsupported, match="acts in cartesian/table, but cartesian/arm"):
    s.plan(Policy())


def test_the_first_action_space_the_daemon_has():
  assert survey(robot()).prefer_action_space("cartesian/world", "cartesian/table") == "cartesian/table"
  assert survey(robot()).prefer_action_space("cartesian/world") is None
  assert survey(robot()).plan().action_space == "joints"
  assert survey(robot(), "--action-space", "cartesian/arm").prefer_action_space("cartesian/table") == "cartesian/arm"
  with pytest.raises(Unsupported, match="cannot act in cartesian/world"):
    survey(robot()).require_action_space("cartesian/world")


def test_a_leader_from_the_daemon_or_the_script():
  s = survey(robot(leader=True))
  s.require("leader_qpos")
  assert "leader" in s.plan().translate.wanted and "leader_qpos" in s.plan().translate.names
  s = survey(robot()).use_leader(object())          # type: ignore[arg-type]
  s.require("leader_qpos")
  assert "leader" not in s.plan().translate.wanted and "leader_qpos" in s.plan().translate.needed
  with pytest.raises(Unsupported, match="leader_qpos is needed, but the daemon has no leader, nor does the script give one"):
    survey(robot()).require("leader_qpos")


def test_the_safety_profile_is_the_daemons_or_the_chosen_one():
  assert survey(robot()).profile.name == "careful"
  assert survey(robot()).prefer_profile("reckless", "unboxed").name == "unboxed"
  assert survey(robot()).prefer_profile("reckless") is None
  assert survey(robot(), "--safety", "unboxed").require_profile("careful").workspace is None
  assert survey(robot(), "--safety", "unboxed").profile.name == "unboxed"
  with pytest.raises(Unsupported, match="no safety profile 'reckless'; there are careful, unboxed"):
    survey(robot()).require_profile("reckless")


def test_what_was_chosen_is_told():
  s = survey(robot())
  s.require("tip/table")
  s.prefer("camera/wrist")
  said = s.describe(s.plan())
  assert "safety profile: careful" in said and "required :      tip/table" in said and "action space:   joints" in said
  assert "missing:        camera/wrist: the daemon has no camera/wrist" in said
