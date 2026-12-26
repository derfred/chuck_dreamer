"""Building a policy from its config, and what a recording is told about it."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from chuck_dreamer.config import load_config
from chuck_dreamer.daemon.drive import from_config, recording_metadata
from chuck_dreamer.policies.registry import POLICY_SHORTHANDS, accepted_params, component_name, import_symbol, registry_spec
from chuck_dreamer.policies.sources import GoToPose


def test_every_policy_shorthand_resolves():
  assert POLICY_SHORTHANDS["figure_eight"] == "chuck_dreamer.policies.sources:FigureEight"
  for short, target in POLICY_SHORTHANDS.items():
    assert callable(import_symbol(target)), short


def test_component_names():
  assert component_name(POLICY_SHORTHANDS["poses"], POLICY_SHORTHANDS) == "poses"
  assert component_name("my.pkg:PickCubeV2", {}) == "pick_cube_v2"
  assert component_name("my.pkg.EEPolicy", {}) == "ee_policy"


def test_an_unknown_policy_param_is_an_error_not_a_warning():
  with pytest.raises(ValueError, match=r"does not take the params \['duraton_s'\]"):
    accepted_params(GoToPose, {"duraton_s": 1.0}, "GoToPose")
  assert accepted_params(GoToPose, {"duration_s": 1.0}, "GoToPose") == {"duration_s": 1.0}


def test_a_policy_without_a_target_fails_loudly():
  with pytest.raises(ValueError, match="target"):
    registry_spec(OmegaConf.create({"target": None}))


def test_switching_the_policy_does_not_carry_the_old_params():
  # On top of the base's SineSweep, whose params GoToPose would refuse.
  cfg = load_config(aliases={"policies.policy.target": POLICY_SHORTHANDS["go_to_pose"]})
  assert isinstance(from_config(cfg).policy, GoToPose)


def test_recordings_carry_the_config_and_how_it_was_composed():
  cfg  = load_config(groups=["machine=h200"])
  meta = recording_metadata(cfg)
  assert OmegaConf.create(meta["composition"]).groups.machine == "h200"
  assert meta["seed"] == str(cfg.seed) and meta["command"]
  full = OmegaConf.create(meta["config"])
  assert set(full.keys()) >= {"policies", "model", "training"} and full.training.batch_size == 128
