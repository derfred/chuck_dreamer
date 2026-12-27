"""What a policy script gives :func:`~chuck_dreamer.policies.run`, and the command line."""

from __future__ import annotations

import sys

import pytest

from chuck_dreamer.policies import SineSweep, Survey, arguments, survey
from chuck_dreamer.policies.drive import Drive, recording_metadata, snake_case

from .test_policies_survey import robot


@pytest.fixture
def ran(monkeypatch):
  """What would have been driven, and with which connection."""
  seen = {}

  class Daemon:
    robot = robot("front", "side")

    def __init__(self, address, **options):
      seen.update(address=address, **options)

    def close(self):
      pass

    def __enter__(self):
      return self

    def __exit__(self, *exc):
      pass
  monkeypatch.setattr(survey, "Daemon", Daemon)
  monkeypatch.setattr(Drive, "run", lambda self, daemon: seen.update(drive=self))
  monkeypatch.delenv("CHUCKD_SOCKET", raising=False)
  return seen


def test_the_command_line_wins_over_the_script(ran):
  given = dict(rate_hz=20, duration_s=5, safety="careful", camera="front")
  survey.run(SineSweep(), **given, args=arguments().parse_args([]))
  d = ran["drive"]
  assert (d.rate_hz, d.duration_s, d.plan.profile.name, d.plan.translate.camera) == (20, 5, "careful", "camera/front")
  assert ran["address"] == "/tmp/chuckd.sock"
  survey.run(SineSweep(), **given, args=arguments().parse_args(
    ["--rate", "8", "--duration", "0", "--safety", "unboxed", "--camera", "side", "--socket", "/x", "--images", "jpeg"]))
  d = ran["drive"]
  assert (d.rate_hz, d.duration_s, d.plan.profile.name, d.plan.translate.camera) == (8, 0, "unboxed", "camera/side")
  assert (ran["address"], ran["images"]) == ("/x", "jpeg")


def test_the_environment_says_where_the_daemon_is(ran, monkeypatch):
  monkeypatch.setenv("CHUCKD_SOCKET", "/elsewhere")
  survey.run(SineSweep(), args=arguments().parse_args([]))
  assert ran["address"] == "/elsewhere"


def test_a_script_records_unless_it_or_the_command_line_says_no(ran):
  survey.run(SineSweep(), args=arguments().parse_args([]))
  assert ran["drive"].name == "sine_sweep" and ran["drive"].recording["prefix"] == "sine_sweep"
  survey.run(SineSweep(), record=False, args=arguments().parse_args([]))
  assert ran["drive"].recording is False
  survey.run(SineSweep(), args=arguments().parse_args(["--no-log"]))
  assert ran["drive"].recording is False


def test_a_script_reads_its_own_command_line(ran, monkeypatch):
  monkeypatch.setattr(sys, "argv", ["wave.py", "--duration", "3"])
  survey.run(SineSweep())
  assert ran["drive"].duration_s == 3


def test_a_script_chooses_and_makes_its_policy_from_that(ran):
  with Survey(arguments().parse_args(["--rate", "5"])) as s:
    camera = s.prefer("camera/wrist", "camera/side")
    assert camera == "camera/side" and s.prefer("camera/wrist") is None
    s.run(SineSweep())
  d = ran["drive"]
  assert d.rate_hz == 5 and d.name == "sine_sweep" and "camera/side" in d.plan.translate.wanted


def test_what_is_required_and_not_there_ends_the_script_with_why(ran):
  with pytest.raises(SystemExit, match="camera/wrist is needed, but the daemon has no camera/wrist"), \
       Survey(arguments().parse_args([])) as s:
    s.require("camera/wrist")
    s.run(SineSweep())
  assert "drive" not in ran


def test_without_with_it_raises(ran):
  s = Survey(arguments().parse_args([]))
  with pytest.raises(survey.Unsupported):
    s.require("camera/wrist")


def test_a_dry_run_says_what_would_be_asked_for_and_runs_nothing(ran, capsys):
  with pytest.raises(SystemExit) as ended, Survey(arguments().parse_args(["--dry-run"])) as s:
    s.require("camera/front")
    s.run(SineSweep())
  assert ended.value.code == 0 and "required :      camera/front" in capsys.readouterr().out
  assert "drive" not in ran


def test_names_of_classes():
  assert [snake_case(n) for n in ("PickCubeV2", "EEPolicy", "GoToPose")] == ["pick_cube_v2", "ee_policy", "go_to_pose"]


def test_a_recording_gets_the_script(monkeypatch, tmp_path):
  script = tmp_path / "wave.py"
  script.write_text("run(...)")
  monkeypatch.setattr(sys, "argv", [str(script), "--rate", "3"])
  monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script), raising=False)
  assert recording_metadata() == {"command": f"{script} --rate 3", "script": "run(...)"}
