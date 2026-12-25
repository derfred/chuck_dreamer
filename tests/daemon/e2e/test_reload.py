"""Changing the daemon's config file while it runs."""

from __future__ import annotations

import numpy as np
import pytest

from chuck_dreamer.daemon import DaemonError
from chuck_dreamer.daemon.__main__ import main as shell

from ..chuckd import _toml, wait_until
from .test_recordings import Recording


def edit(rig, table: str, **values) -> None:
  """Change the config file: ``edit(rig, "safety.profiles.careful", max_velocity=0.3)``."""
  at = rig.chuckd.config
  for name in table.split("."):
    at = at.setdefault(name, {})
  at.update(values)
  rig.chuckd.file.write_text(_toml(rig.chuckd.config))


def test_a_paused_policy_goes_on_at_the_new_speed(rig):
  edit(rig, "safety.profiles.careful", max_velocity=0.4)
  assert rig.operator.reload() == ["safety.profiles.careful"]
  policy = rig.policy("lean", goal=rig.pose(roll=2.6), profile="careful", recording=True)
  rig.watch.wait_for_motion(0.4)
  with pytest.raises(DaemonError, match="pause it first"):
    rig.operator.reload()
  rig.operator.pause()
  paused = rig.watch.wait_for_rest().at
  first  = rig.watch.trace().top_speeds()[4]
  edit(rig, "safety.profiles.careful", max_velocity=0.8)
  assert rig.operator.reload() == ["safety.profiles.careful"]
  rig.watch.assert_stays()
  rig.operator.resume()
  rig.watch.wait_for_motion(0.9)
  assert policy.running
  assert 0.2 < first < 0.4 * 1.1 < 0.5 < rig.watch.trace(paused).top_speeds()[4]

  rig.operator.end_session(force=True)
  assert policy.wait() == 3
  file, = (rig.chuckd.file.parent / "recordings").glob("*.rrd")
  told  = wait_until(lambda: Recording(file).text("daemon_config"), "the new config in the recording")
  assert len(told) == 1 and "max_velocity = 0.8" in told[0]


def test_an_arm_found_outside_a_wrong_box_is_freed_by_a_right_one(make_rig):
  rig = make_rig(at=[1.2, -0.5, 0.8, 0.8, 0.0, 0.3])
  stop = wait_until(lambda: rig.operator.status()["estop"], "the e-stop")
  assert stop["breach"]
  edit(rig, "safety.profiles.careful.workspace", lower=[-0.1, -0.2, 0.02], upper=[0.45, 0.45, 0.3])
  assert rig.operator.reload() == ["safety.profiles.careful"]
  rig.operator.release(rig.operator.status()["estop"]["id"])
  rig.watch.assert_stays()
  assert rig.operator.status()["estop"] is None
  goal = np.array([1.0, -0.5, 0.8, 0.8, 0.0, 0.3])
  assert rig.policy("reach", goals=[goal]).wait() == 0


@pytest.mark.parametrize("table, values, code, said", [
  ("safety.profiles.careful", {"max_velocity": -1.0}, "invalid_config", "careful"),
  ("safety.profiles.careful", {"max_velocitee": 1.0}, "invalid_config", "max_velocitee"),
  ("arm", {"home": [0.1, -0.5, 0.8, 0.8, 0.0, 0.3]}, "restart_needed", "arm"),
  ("control", {"rate_hz": 25.0}, "restart_needed", "control.rate_hz"),
  ("safety.profiles.careful.workspace", {"lower": [0.4, -0.2, 0.02], "funnel_m": 0.005}, "invalid_config", ""),
])
def test_what_cannot_be_taken_over_changes_nothing(rig, table, values, code, said):
  before = rig.operator.info["safety_profiles"]
  edit(rig, "safety.profiles.new", **rig.profiles["careful"])       # fine in itself
  edit(rig, table, **values)
  if code == "invalid_config" and not said:
    # The rest pose is outside; a corridor to it would make this valid.
    del rig.chuckd.config["safety"]["profiles"]["careful"]["workspace"]["funnel_m"]
    edit(rig, table)
  with pytest.raises(DaemonError, match=said) as refused:
    rig.operator.reload()
  assert refused.value.code == code
  assert rig.chuckd.connect().info["safety_profiles"] == before
  rig.assert_never_moved(rig.home)


def test_a_box_that_the_resting_arm_is_outside_of_is_refused(rig):
  """It would e-stop at once."""
  assert rig.policy("reach", goals=[rig.pose(pan=0.5)]).wait() == 0
  edit(rig, "safety.profiles.careful.workspace", lower=[0.15, -0.05, 0.02])
  with pytest.raises(DaemonError, match="outside the box"):
    rig.operator.reload()
  rig.watch.assert_stays()
  assert rig.operator.status()["estop"] is None


def test_profiles_come_and_go(rig, capsys):
  edit(rig, "safety.profiles.new", **{**rig.profiles["careful"], "max_velocity": 0.3})
  edit(rig, "safety", default="new")
  assert shell(["--socket", str(rig.chuckd.sock), "reload"]) == 0
  assert capsys.readouterr().out == "changed: safety.default, safety.profiles.new\n"
  assert rig.policy("reach", goals=[rig.pose(roll=0.4)]).wait() == 0
  assert rig.operator.status()["profile"] == "new"
  # Without the one that is in force the default takes its place.
  del rig.chuckd.config["safety"]["profiles"]["new"]
  edit(rig, "safety", default="careful")
  rig.operator.reload()
  assert rig.operator.status()["profile"] == "careful"
  assert "new" not in rig.operator.info["safety_profiles"]
  assert rig.operator.reload() == []


def test_recordings_can_go_elsewhere(rig, tmp_path):
  edit(rig, "recording", dir=str(tmp_path / "elsewhere"))
  assert rig.operator.reload() == ["recording"]
  assert rig.policy("reach", goals=[rig.pose(roll=0.1)], recording=True).wait() == 0
  file, = wait_until(lambda: list((tmp_path / "elsewhere").glob("*.rrd")), "the recording")
