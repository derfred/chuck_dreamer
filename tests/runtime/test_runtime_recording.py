"""Recording names, destinations and the episode hook (``runtime/recording.py``)."""

from __future__ import annotations

from datetime import datetime

import pytest
from omegaconf import OmegaConf

from chuck_dreamer.runtime.recording import EpisodeOutput, component_name, resolve_name
from chuck_dreamer.runtime.registry import BACKEND_SHORTHANDS, POLICY_SHORTHANDS

_WHEN   = datetime(2026, 12, 11, 5, 55, 52)
_FIELDS = {"policy": "go_to_pose", "backend": "sim", "seed": 7}


def _name(**kw):
  kw.setdefault("name", None)
  kw.setdefault("prefix", None)
  kw.setdefault("suffix", None)
  return resolve_name(default_suffix="episode", fields=_FIELDS, when=_WHEN, **kw)


@pytest.mark.parametrize(("kw", "expected"), [
  ({}, "episode-20261211-055552"),
  ({"prefix": "lift"}, "lift-episode-20261211-055552"),
  ({"prefix": ""}, "episode-20261211-055552"),
  ({"suffix": "{policy}"}, "go_to_pose-20261211-055552"),
  ({"prefix": "lift", "suffix": "{backend}"}, "lift-sim-20261211-055552"),
  ({"name": "{policy}-{time}"}, "go_to_pose-20261211-055552"),
  ({"name": "{policy}-s{seed}-{time:%H%M}"}, "go_to_pose-s7-0555"),
  ({"name": "fixed"}, "fixed"),
])
def test_names(kw, expected):
  assert _name(**kw) == expected


def test_name_excludes_prefix_and_suffix():
  with pytest.raises(ValueError, match="either `name` or `prefix`/`suffix`"):
    _name(name="x", prefix="y")
  with pytest.raises(ValueError, match="either `name` or `prefix`/`suffix`"):
    _name(name="x", suffix="y")


def test_unknown_placeholders_are_named():
  with pytest.raises(ValueError, match=r"unknown placeholder \{task\}.*\{policy\}"):
    _name(name="{task}-{time}")


def test_empty_names_are_rejected():
  with pytest.raises(ValueError, match="empty name"):
    _name(name="")


def test_component_names():
  assert component_name(POLICY_SHORTHANDS["poses"], POLICY_SHORTHANDS) == "poses"
  assert component_name(BACKEND_SHORTHANDS["sim"], BACKEND_SHORTHANDS) == "sim"
  assert component_name("my.pkg:PickCubeV2", {}) == "pick_cube_v2"
  assert component_name("my.pkg.EEPolicy", {}) == "ee_policy"


def test_output_from_config(tmp_path):
  cfg = OmegaConf.create({"dir": str(tmp_path), "prefix": "lift"})
  out = EpisodeOutput.from_config(cfg, fields=_FIELDS, when=_WHEN)
  assert out.enabled and out.format == "rerun"
  assert out.path == tmp_path / "lift-episode-20261211-055552.rrd"
  assert out.recording_id == out.name == "lift-episode-20261211-055552"
  assert out.prefix == "lift" and out.t0 is None
  assert out.with_t0(1.5).t0 == 1.5


def test_taken_names_are_numbered(tmp_path):
  cfg = OmegaConf.create({"dir": str(tmp_path), "name": "run"})
  (tmp_path / "run.rrd").touch()
  (tmp_path / "run-1.rrd").touch()
  out = EpisodeOutput.from_config(cfg, fields=_FIELDS, when=_WHEN)
  assert out.name == "run-2"
  assert out.unique_path("run", ".rrd") == tmp_path / "run-2.rrd"
  assert out.unique_path("other") == tmp_path / "other.rrd"


def test_the_legacy_rrd_dir_still_works(tmp_path):
  cfg = OmegaConf.create({"rerun": {"rrd_dir": str(tmp_path / "old")}})
  assert EpisodeOutput.from_config(cfg, fields=_FIELDS).dir == tmp_path / "old"


def test_unknown_formats_are_rejected():
  with pytest.raises(ValueError, match="format"):
    EpisodeOutput.from_config(OmegaConf.create({"format": "csv"}), fields=_FIELDS)


# -- through the harness ------------------------------------------------------


def _runtime(tmp_path, *overrides):
  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.harness import Runtime

  return Runtime(load_config(overrides=[
    "runtime.duration_s=0.2",
    "runtime.sensors=[]",
    f"runtime.logging.dir={tmp_path}",
    "runtime.viewer.enabled=false",
    *overrides,
  ]))


def test_the_recording_takes_the_configured_name(tmp_path):
  rt = _runtime(tmp_path, "runtime.logging.name='{backend}-{policy}'", "runtime.policy.target=chuck_dreamer.runtime.sources:SineSweep")
  rt.run()
  assert rt.sink.path == tmp_path / "fake-sine_sweep.rrd"
  assert rt.sink.path.exists()


def test_recording_can_be_disabled(tmp_path):
  rt = _runtime(tmp_path, "runtime.logging.enabled=false")
  rt.run()
  assert not list(tmp_path.iterdir())
  assert rt.sink.path is None
  # The control loop's telemetry was drained, not dropped.
  assert rt.telemetry.dropped == 0


def test_hdf5_is_reserved(tmp_path):
  with pytest.raises(NotImplementedError, match="hdf5"):
    _runtime(tmp_path, "runtime.logging.format=hdf5")


def test_episode_aware_backends_are_told_about_the_episode(tmp_path, monkeypatch):
  from chuck_dreamer.runtime.backend import FakeBackend

  seen: list[tuple[str, EpisodeOutput]] = []
  monkeypatch.setattr(FakeBackend, "on_episode_start", lambda self, out: seen.append(("start", out)), raising=False)
  monkeypatch.setattr(FakeBackend, "on_episode_end", lambda self, out: seen.append(("end", out)), raising=False)

  rt = _runtime(tmp_path)
  rt.run()
  assert [k for k, _ in seen] == ["start", "end"]
  start, end = seen[0][1], seen[1][1]
  assert start.t0 is None and end.t0 == rt.sink.t0
  assert end.path == rt.sink.path


def test_every_policy_shorthand_resolves():
  from chuck_dreamer.runtime.registry import import_symbol

  assert POLICY_SHORTHANDS["figure_eight"] == "chuck_dreamer.runtime.sources:FigureEight"
  for short, target in {**POLICY_SHORTHANDS, **BACKEND_SHORTHANDS}.items():
    if short != "mujoco":                       # needs the MuJoCo extras
      assert callable(import_symbol(target)), short


def test_the_policy_loop_records_to_any_sink(tmp_path):
  from chuck_dreamer.runtime.harness import PolicyLoop
  from chuck_dreamer.runtime.recording import RecordingSink
  from chuck_dreamer.runtime.telemetry import DiscardSink

  class _ListSink(DiscardSink):
    """Not a RerunSink: records observations in a list."""

    def __init__(self, queue_):
      super().__init__(queue_)
      self.steps: list[int] = []

    def log_observation(self, obs, *, step, t):
      self.steps.append(step)

  rt   = _runtime(tmp_path, "runtime.logging.enabled=false")
  sink = _ListSink(rt.telemetry)
  _: RecordingSink = sink                       # satisfies the protocol (mypy)
  rt.sink = sink
  rt.policy_loop = PolicyLoop(
    rt.policy, rt.channel, rt.backend, rate_hz=50.0, leader=rt.leader,
    sensors=rt.sensors, perception=rt.perception, sink=sink)
  rt.run()
  assert sink.steps and sink.steps == list(range(len(sink.steps)))
