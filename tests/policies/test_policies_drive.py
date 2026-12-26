"""What a policy script gives :func:`~chuck_dreamer.policies.run`, and the command line."""

from __future__ import annotations

import sys

import pytest

from chuck_dreamer.policies import SineSweep, arguments, drive
from chuck_dreamer.policies.drive import recording_metadata, snake_case


@pytest.fixture
def ran(monkeypatch):
  """What would have been driven, and with which connection."""
  seen = {}

  class Daemon:
    def __init__(self, address, **options):
      seen.update(address=address, **options)

    def __enter__(self):
      return self

    def __exit__(self, *exc):
      pass
  monkeypatch.setattr(drive, "Daemon", Daemon)
  monkeypatch.setattr(drive.Drive, "run", lambda self, daemon: seen.update(drive=self))
  monkeypatch.delenv("CHUCKD_SOCKET", raising=False)
  return seen


def test_the_command_line_wins_over_the_script(ran):
  given = dict(rate_hz=20, duration_s=5, safety="careful", camera="front")
  drive.run(SineSweep(), **given, args=arguments().parse_args([]))
  d = ran["drive"]
  assert (d.rate_hz, d.duration_s, d.profile, d.camera) == (20, 5, "careful", "front")
  assert ran["address"] == "/tmp/chuckd.sock"
  drive.run(SineSweep(), **given, args=arguments().parse_args(
    ["--rate", "8", "--duration", "0", "--safety", "bold", "--camera", "side", "--socket", "/x", "--images", "jpeg"]))
  d = ran["drive"]
  assert (d.rate_hz, d.duration_s, d.profile, d.camera) == (8, 0, "bold", "side")
  assert (ran["address"], ran["images"]) == ("/x", "jpeg")


def test_the_environment_says_where_the_daemon_is(ran, monkeypatch):
  monkeypatch.setenv("CHUCKD_SOCKET", "/elsewhere")
  drive.run(SineSweep(), args=arguments().parse_args([]))
  assert ran["address"] == "/elsewhere"


def test_a_script_records_unless_it_or_the_command_line_says_no(ran):
  drive.run(SineSweep(), args=arguments().parse_args([]))
  assert ran["drive"].name == "sine_sweep" and ran["drive"].recording["prefix"] == "sine_sweep"
  drive.run(SineSweep(), record=False, args=arguments().parse_args([]))
  assert ran["drive"].recording is False
  drive.run(SineSweep(), args=arguments().parse_args(["--no-log"]))
  assert ran["drive"].recording is False


def test_a_script_reads_its_own_command_line(ran, monkeypatch):
  monkeypatch.setattr(sys, "argv", ["wave.py", "--duration", "3"])
  drive.run(SineSweep())
  assert ran["drive"].duration_s == 3


def test_names_of_classes():
  assert [snake_case(n) for n in ("PickCubeV2", "EEPolicy", "GoToPose")] == ["pick_cube_v2", "ee_policy", "go_to_pose"]


def test_a_recording_gets_the_script(monkeypatch, tmp_path):
  script = tmp_path / "wave.py"
  script.write_text("run(...)")
  monkeypatch.setattr(sys, "argv", [str(script), "--rate", "3"])
  monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script), raising=False)
  assert recording_metadata() == {"command": f"{script} --rate 3", "script": "run(...)"}
