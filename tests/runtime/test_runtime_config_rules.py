"""Runtime rules that ride on the composed config: boxed hardware, strict policy params, provenance."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from chuck_dreamer.config import load_config
from chuck_dreamer.runtime.harness import _accepted_params, _check_physical_arm_is_boxed, recording_metadata
from chuck_dreamer.runtime.sources import GoToPose

FEETECH = "chuck_dreamer.runtime.feetech_backend:FeetechBackend"
SIM     = "chuck_dreamer.runtime.sim_so101:SimSO101Backend"


def test_a_physical_arm_without_a_box_is_refused():
  rt = load_config().runtime
  with pytest.raises(ValueError, match="drives a physical arm"):
    _check_physical_arm_is_boxed(FEETECH, rt)


def test_a_physical_arm_runs_with_a_box_or_an_explicit_opt_out():
  _check_physical_arm_is_boxed(FEETECH, load_config(groups=["safety=example_box"]).runtime)
  _check_physical_arm_is_boxed(FEETECH, load_config(groups=["safety=unboxed"]).runtime)


def test_simulated_and_fake_arms_need_no_box():
  rt = load_config().runtime
  _check_physical_arm_is_boxed(SIM, rt)
  _check_physical_arm_is_boxed("chuck_dreamer.runtime.backend:FakeBackend", rt)


def test_an_unknown_policy_param_is_an_error_not_a_warning():
  with pytest.raises(ValueError, match=r"does not take the params \['duraton_s'\]"):
    _accepted_params(GoToPose, {"duraton_s": 1.0}, "GoToPose")
  assert _accepted_params(GoToPose, {"duration_s": 1.0}, "GoToPose") == {"duration_s": 1.0}


def test_the_cli_policy_switch_no_longer_carries_the_old_params():
  # --policy go_to_pose on top of the base's SineSweep used to leak amplitude/freq_hz/phase.
  cfg    = load_config(aliases={"runtime.policy.target": "chuck_dreamer.runtime.sources:GoToPose"})
  params = OmegaConf.to_container(cfg.runtime.policy.params)
  assert _accepted_params(GoToPose, params, "GoToPose") == {}


def test_recordings_carry_the_composition():
  meta = recording_metadata(load_config(groups=["safety=example_box"]))
  comp = OmegaConf.create(meta["composition"])
  assert comp.groups.safety == "example_box"
