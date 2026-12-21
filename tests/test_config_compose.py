"""Config composition: base, groups, profiles, overrides (:mod:`chuck_dreamer.config_compose`).

Most tests build a throwaway config dir (groups + profiles) and pass it as
``config_dirs``, so they exercise the search path the way a user's own
directory would, without touching configs/.
"""

from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner
from omegaconf import OmegaConf

from chuck_dreamer.config import group_variants, load_composed, load_config
from chuck_dreamer.config_compose import (
  BASE_DIR, ENV_PATH, Composition, ConfigError, component_list,
)


def _write(root: Path, rel: str, text: str) -> Path:
  path = root / rel
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(textwrap.dedent(text))
  return path


@pytest.fixture
def cdir(tmp_path: Path) -> Path:
  """A user config dir with a `safety2` and a `cams` group."""
  d = tmp_path / "cfg"
  _write(d, "safety2/_group.yaml", "package: runtime.control_loop.safety\ndefault: null\norder: 20\n")
  _write(d, "safety2/box.yaml", "workspace: [[0.1, -0.1, 0.0], [0.3, 0.1, 0.2]]\nworkspace_funnel_m: 0.03\n")
  _write(d, "safety2/tight.yaml", "defaults: [box]\nworkspace_margin_m: 0.02\n")
  _write(d, "safety2/other.yaml", "workspace: [[0.2, -0.1, 0.0], [0.4, 0.1, 0.2]]\n")
  _write(d, "cams/_group.yaml", "package: runtime\ndefault: null\norder: 30\n")
  _write(d, "cams/one.yaml", """
    sensors:
      front: {target: "pkg.mod:Cam", params: {device: 0}}
    """)
  _write(d, "cams/two.yaml", """
    defaults: [one]
    sensors:
      wrist: {target: "pkg.mod:Cam", params: {device: 1}, order: -1}
    perception:
      ee: {target: "pkg.mod:Ee"}
      obj: {target: "pkg.mod:Obj", order: 5}
    """)
  return d


def _compose(cdir: Path, **kw):
  return load_composed(config_dirs=[str(cdir)], **kw)


# -- the base ---------------------------------------------------------------------


def test_the_base_alone_composes_with_nothing_chosen():
  composed = load_composed()
  cfg      = composed.cfg
  assert cfg.runtime.backend.target == "chuck_dreamer.runtime.backend:FakeBackend"
  assert list(cfg.runtime.sensors) == [] and list(cfg.runtime.perception) == []
  assert cfg.runtime.control_loop.safety.workspace is None
  assert all(v is None for v in composed.choices.values())
  assert composed.layers[0] == "base/root.yaml"


def test_every_base_file_owns_its_own_top_level_keys():
  tops = [set(OmegaConf.load(p).keys()) for p in BASE_DIR.glob("*.yaml")]
  assert sum(len(t) for t in tops) == len(set().union(*tops))


# -- group choices -------------------------------------------------------------------


def test_a_variant_mounts_at_its_package(cdir):
  cfg = _compose(cdir, groups=["safety2=box"]).cfg
  assert list(cfg.runtime.control_loop.safety.workspace[1]) == [0.3, 0.1, 0.2]
  assert cfg.runtime.control_loop.safety.max_velocity == 1.5        # base value kept


def test_the_command_line_choice_replaces_the_profiles_and_nothing_leaks(cdir):
  # The profile picks `box` (which sets a funnel); -g picks `other`. Only
  # `other` merges, so box's funnel must not survive.
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - safety2: box\n")
  composed = _compose(cdir, profile="bench", groups=["safety2=other"])
  safety   = composed.cfg.runtime.control_loop.safety
  assert list(safety.workspace[0]) == [0.2, -0.1, 0.0]
  assert safety.workspace_funnel_m is None
  assert composed.choice_sources["safety2"] == "-g safety2=other"


def test_null_unselects_a_group(cdir):
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - safety2: box\n")
  cfg = _compose(cdir, profile="bench", groups=["safety2=null"]).cfg
  assert cfg.runtime.control_loop.safety.workspace is None


def test_a_variant_inherits_from_another_in_its_group(cdir):
  safety = _compose(cdir, groups=["safety2=tight"]).cfg.runtime.control_loop.safety
  assert safety.workspace_margin_m == 0.02 and safety.workspace_funnel_m == 0.03


def test_variant_cycles_are_reported(cdir):
  _write(cdir, "safety2/a.yaml", "defaults: [b]\n")
  _write(cdir, "safety2/b.yaml", "defaults: [a]\n")
  with pytest.raises(ConfigError, match="cycle"):
    _compose(cdir, groups=["safety2=a"])


def test_unknown_groups_and_variants_list_the_choices(cdir):
  with pytest.raises(ConfigError, match=r"available: \['box', 'other', 'tight'\]"):
    _compose(cdir, groups=["safety2=boxx"])
  with pytest.raises(ConfigError, match="no config group 'nope'"):
    _compose(cdir, groups=["nope=x"])
  assert group_variants("safety2", [str(cdir)]) == ["box", "other", "tight"]


def test_a_group_default_applies_unless_overridden(cdir):
  _write(cdir, "safety2/_group.yaml", "package: runtime.control_loop.safety\ndefault: box\n")
  assert _compose(cdir).cfg.runtime.control_loop.safety.workspace is not None
  assert _compose(cdir, groups=["safety2=null"]).cfg.runtime.control_loop.safety.workspace is None


# -- profiles and -c files -------------------------------------------------------------


def test_profiles_inherit_choices_and_bodies_child_wins(cdir):
  _write(cdir, "profiles/base_bench.yaml", """
    defaults:
      - safety2: box
      - cams: one
    runtime: {duration_s: 10, policy_rate_hz: 5}
    """)
  _write(cdir, "profiles/bench.yaml", """
    defaults:
      - base_bench
      - safety2: other
    runtime: {duration_s: 20}
    """)
  composed = _compose(cdir, profile="bench")
  assert composed.choices["safety2"] == "other" and composed.choices["cams"] == "one"
  assert composed.cfg.runtime.duration_s == 20 and composed.cfg.runtime.policy_rate_hz == 5


def test_profile_cycles_are_reported(cdir):
  _write(cdir, "profiles/a.yaml", "defaults: [b]\n")
  _write(cdir, "profiles/b.yaml", "defaults: [a]\n")
  with pytest.raises(ConfigError, match="cycle"):
    _compose(cdir, profile="a")


def test_a_c_file_can_choose_variants_and_ranks_above_the_profile(cdir, tmp_path):
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - safety2: box\nruntime: {duration_s: 1}\n")
  c = _write(tmp_path, "run.yaml", "defaults:\n  - safety2: other\nruntime: {duration_s: 2}\n")
  composed = _compose(cdir, profile="bench", config_path=[str(c)])
  assert composed.choices["safety2"] == "other" and composed.cfg.runtime.duration_s == 2


def test_meta_keys_that_only_variants_may_use_are_rejected_in_profiles(cdir):
  _write(cdir, "profiles/bad.yaml", "requires: {cams: one}\n")
  with pytest.raises(ConfigError, match="only appear in a group variant"):
    _compose(cdir, profile="bad")


def test_a_c_file_may_not_swap_a_component_the_command_line_chose(tmp_path):
  c = _write(tmp_path, "run.yaml", "runtime:\n  backend:\n    target: chuck_dreamer.runtime.backend:FakeBackend\n")
  with pytest.raises(ConfigError, match="command line chose backend=sim"):
    load_composed([str(c)], groups=["backend=sim"])


# -- collisions and requirements ------------------------------------------------------


def test_two_groups_setting_the_same_key_is_an_error(cdir):
  _write(cdir, "more/_group.yaml", "package: runtime\norder: 40\n")
  _write(cdir, "more/clash.yaml", "sensors:\n  front: {target: 'pkg.mod:Other'}\n")
  with pytest.raises(ConfigError, match=r"both set runtime\.sensors\.front"):
    _compose(cdir, groups=["cams=one", "more=clash"])


def test_override_lets_the_later_group_win(cdir):
  _write(cdir, "more/_group.yaml", "package: runtime\norder: 40\n")
  _write(cdir, "more/clash.yaml", """
    override: [runtime.sensors.front]
    sensors:
      front: {target: 'pkg.mod:Other'}
    """)
  cfg = _compose(cdir, groups=["cams=one", "more=clash"]).cfg
  assert [e["target"] for e in cfg.runtime.sensors] == ["pkg.mod:Other"]


def test_requires_names_the_unmet_choice_and_who_made_it():
  with pytest.raises(ConfigError, match=r"requires backend in \['mujoco'\].*backend=fake \(chosen by -g backend=fake\)"):
    load_composed(groups=["perception=sim_camera", "backend=fake"])
  cfg = load_composed(groups=["perception=sim_camera", "backend=mujoco"]).cfg
  assert cfg.runtime.sensors[0]["target"].endswith("SimCameraSensor")


# -- component maps and component specs -------------------------------------------------


def test_component_maps_merge_by_name_and_come_out_ordered(cdir):
  cfg = _compose(cdir, groups=["cams=two"]).cfg
  assert [e["params"]["device"] for e in cfg.runtime.sensors] == [1, 0]   # wrist has order -1
  assert [e["target"] for e in cfg.runtime.perception] == ["pkg.mod:Ee", "pkg.mod:Obj"]
  assert all("order" not in e for e in cfg.runtime.sensors)


def test_a_null_entry_drops_an_inherited_component(cdir):
  cfg = _compose(cdir, groups=["cams=two"], overrides=["runtime.sensors.front=null"]).cfg
  assert [e["params"]["device"] for e in cfg.runtime.sensors] == [1]


def test_one_entry_is_addressable_by_name(cdir):
  cfg = _compose(cdir, groups=["cams=one"], overrides=["runtime.sensors.front.params.device=3"]).cfg
  assert cfg.runtime.sensors[0]["params"] == {"device": 3}


def test_a_list_still_works_and_replaces_the_whole_map(cdir):
  cfg = _compose(cdir, groups=["cams=two"], overrides=["runtime.sensors=[]"]).cfg
  assert list(cfg.runtime.sensors) == []
  assert len(cfg.runtime.perception) == 2


def test_changing_an_entrys_target_replaces_the_entry(cdir, tmp_path):
  c = _write(tmp_path, "run.yaml", "runtime:\n  sensors:\n    front: {target: 'pkg.mod:Other', params: {x: 1}}\n")
  cfg = _compose(cdir, groups=["cams=one"], config_path=[str(c)]).cfg
  assert cfg.runtime.sensors[0] == {"target": "pkg.mod:Other", "params": {"x": 1}}


def test_an_entry_without_a_target_is_an_error():
  with pytest.raises(ConfigError, match=r"runtime\.sensors\.cam needs a `target`"):
    load_composed(overrides=["runtime.sensors.cam.params.device=1"])


def test_changing_a_policy_target_drops_the_old_params():
  composed = load_composed(overrides=["runtime.policy.target=chuck_dreamer.runtime.sources:GoToPose"])
  assert dict(composed.cfg.runtime.policy.params) == {}
  assert any("old params dropped" in s for s in composed.provenance["runtime.policy.params"])


def test_params_set_with_the_new_target_survive():
  cfg = load_config(overrides=[
    "runtime.policy.target=chuck_dreamer.runtime.sources:GoToPose",
    "runtime.policy.params.duration_s=2.0",
  ])
  assert dict(cfg.runtime.policy.params) == {"duration_s": 2.0}


def test_the_same_target_keeps_merging_params():
  cfg = load_config(overrides=[
    "runtime.policy.target=chuck_dreamer.runtime.sources:SineSweep",
    "runtime.policy.params.amplitude=0.1",
  ])
  assert cfg.runtime.policy.params.freq_hz == 0.25 and cfg.runtime.policy.params.amplitude == 0.1


def test_component_list_accepts_maps_and_lists():
  assert component_list({"a": {"target": "x", "order": 2}, "b": {"target": "y"}, "c": None}) == [
    {"target": "y"}, {"target": "x"}]
  assert component_list([{"target": "x"}]) == [{"target": "x"}]
  assert component_list(None) == []


# -- strict keys ------------------------------------------------------------------------


def test_a_misspelled_key_is_an_error_naming_the_file(tmp_path):
  c = _write(tmp_path, "run.yaml", "runtime:\n  control_loop:\n    safety:\n      workspace_marign_m: 0.1\n")
  with pytest.raises(ConfigError, match=r"run\.yaml: unknown key runtime\.control_loop\.safety\.workspace_marign_m"):
    load_config([str(c)])
  with pytest.raises(ConfigError, match="-o runtime.duraton_s=1: unknown key"):
    load_config(overrides=["runtime.duraton_s=1"])


def test_component_params_and_tag_weights_are_open():
  cfg = load_config(overrides=[
    "runtime.backend.params.anything=1", "runtime.leader.params.port=/dev/x",
    "training.data.tag_weights.real=2.0",
  ])
  assert cfg.runtime.backend.params.anything == 1
  assert cfg.training.data.tag_weights.real == 2.0


def test_the_loaded_config_is_not_locked_for_code_that_adds_keys():
  cfg = load_config()
  cfg.runtime.something_new = 1
  assert cfg.runtime.something_new == 1


def test_a_renamed_key_is_moved_with_a_warning(tmp_path, caplog):
  c = _write(tmp_path, "old.yaml", "runtime:\n  logging:\n    rerun:\n      rrd_dir: /tmp/old\n")
  with caplog.at_level(logging.WARNING):
    cfg = load_config([str(c)])
  assert cfg.runtime.logging.dir == "/tmp/old"
  assert "is now `runtime.logging.dir`" in caplog.text


# -- validation ---------------------------------------------------------------------------


@pytest.mark.parametrize("override, message", [
  ('runtime.control_loop.safety.workspace_margin_m="0.05"', "workspace_margin_m must be a positive number"),
  ("runtime.control_loop.safety.workspace=[0.1,0.2,0.3,0.4,0.5,0.6]", "workspace must be null or two corners"),
  ("runtime.control_loop.safety.workspace=[[0.1,0.2,0.3],[0.1,0.4,0.5]]", "flat on some axis"),
  ("runtime.control_loop.safety.workspace_funnel_m=0", "workspace_funnel_m must be null or a positive"),
  ("runtime.control_loop.safety.max_velocity=[1.0,-1.0]", "max_velocity must be a positive"),
  ("runtime.control_loop.safety.allow_no_workspace=1", "allow_no_workspace must be true or false"),
  ("runtime.rig.home_qpos=[0.0,0.0]", "home_qpos has 2 joints; joint_limits has 6"),
  ("runtime.rig.follower_port=1", "follower_port must be null or a string"),
])
def test_safety_and_rig_values_are_type_checked(override, message):
  with pytest.raises(ConfigError, match=message):
    load_config(overrides=[override])


# -- rig, machine, backends, perception (the repository's groups) --------------------------


def test_the_rig_reaches_the_backends(tmp_path):
  d = tmp_path / "mine"
  _write(d, "rig/arm.yaml", "home_qpos: [0.0, -1.75, 1.6, 1.2, 0.0, 0.0]\nfollower_port: /dev/ttyA\n")
  cfg = load_config(config_dirs=[str(d)], groups=["rig=arm", "backend=feetech"])
  rt  = OmegaConf.to_container(cfg.runtime, resolve=True)
  assert rt["backend"]["params"]["port"] == "/dev/ttyA"
  assert rt["backend"]["params"]["home_qpos"][1] == -1.75
  assert rt["control_loop"]["joint_limits"]["home_qpos"][1] == -1.75


def test_rig_ports_can_come_from_the_environment(monkeypatch):
  monkeypatch.setenv("CHUCK_FOLLOWER_PORT", "/dev/from-env")
  cfg = load_config(groups=["rig=example", "backend=feetech"])
  assert cfg.runtime.backend.params.port == "/dev/from-env"


def test_backend_variants_replace_the_base_params():
  cfg = load_config(groups=["backend=sim"])
  assert cfg.runtime.backend.target.endswith("SimSO101Backend")
  assert set(cfg.runtime.backend.params) == {"home_qpos"}


def test_machine_h200_is_a_whole_tree_variant():
  cfg = load_config(groups=["machine=h200"])
  assert cfg.hardware.device == "cuda" and cfg.training.batch_size == 128


def test_the_webcam_smoke_profile():
  cfg = load_config(profile="webcam_smoke", overrides=["runtime.sensors.front.params.device=/dev/video2"])
  assert cfg.runtime.backend.target.endswith("FakeBackend")
  assert [e["params"]["device"] for e in cfg.runtime.sensors] == ["/dev/video2"]


# -- search path ---------------------------------------------------------------------------


def test_user_dirs_come_from_the_environment_and_shadow_the_repo(tmp_path, monkeypatch):
  d = tmp_path / "mine"
  _write(d, "safety/example_box.yaml", "workspace: [[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]]\n")
  assert list(load_config(groups=["safety=example_box"]).runtime.control_loop.safety.workspace[1]) == [0.45, 0.2, 0.3]
  monkeypatch.setenv(ENV_PATH, str(d))
  assert list(load_config(groups=["safety=example_box"]).runtime.control_loop.safety.workspace[1]) == [0.1, 0.1, 0.1]


def test_a_missing_config_dir_is_an_error(tmp_path):
  with pytest.raises(ConfigError, match="does not exist"):
    load_config(config_dirs=[str(tmp_path / "nope")])


# -- provenance and the composition record ----------------------------------------------------


def test_explain_lists_every_layer_that_set_a_key_in_order(cdir):
  composed = _compose(cdir, groups=["safety2=tight"], overrides=["runtime.control_loop.safety.workspace_margin_m=0.04"])
  (path, sources), = composed.explain("runtime.control_loop.safety.workspace_margin_m")
  assert sources[0] == "base/runtime.yaml"
  assert sources[1].startswith("safety2=tight")
  assert sources[-1] == "-o runtime.control_loop.safety.workspace_margin_m=0.04"


def test_the_composition_is_recorded_and_rebuilds_the_same_config(cdir):
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - safety2: box\n")
  first = _compose(cdir, profile="bench", groups=["cams=one"], aliases={"runtime.duration_s": 3})
  rec   = Composition.from_dict(OmegaConf.to_container(first.cfg.composition))
  assert rec.groups["safety2"] == "box" and rec.aliases == {"runtime.duration_s": 3}
  again = load_composed(
    rec.configs, overrides=[f"{k}={v}" for k, v in rec.aliases.items()] + rec.overrides,
    profile=rec.profile, groups=[f"{g}={'null' if v is None else v}" for g, v in rec.groups.items()],
    config_dirs=rec.config_dirs,
  )
  strip = lambda c: {k: v for k, v in OmegaConf.to_container(c).items() if k not in ("seed", "composition")}  # noqa: E731
  assert strip(again.cfg) == strip(first.cfg)
  assert "-p" in rec.command_line() and "safety2=box" in rec.command_line()


# -- the `config` CLI ------------------------------------------------------------------------


def _cli(*args):
  from chuck_dreamer.cli import cli
  from chuck_dreamer.config_cli import config_cmd

  cli.add_command(config_cmd)
  return CliRunner().invoke(cli, list(args), catch_exceptions=False)


def test_config_show_explain_and_groups():
  out = _cli("-g", "safety=example_box", "config", "show", "--explain", "runtime.control_loop.safety.workspace")
  assert out.exit_code == 0, out.output
  assert "* safety=example_box (configs/safety/example_box.yaml)" in out.output
  out = _cli("config", "groups")
  assert "example_box" in out.output and "webcam_smoke" in out.output


def test_config_show_reports_errors_without_a_traceback():
  out = _cli("config", "show", "-o", "runtime.nope=1")
  assert out.exit_code != 0 and "unknown key runtime.nope" in out.output


def test_config_rebuild_from_a_saved_config(tmp_path):
  cfg  = load_config(groups=["safety=example_box"], overrides=["runtime.duration_s=4"])
  path = tmp_path / "saved.yaml"
  path.write_text(OmegaConf.to_yaml(cfg))
  out  = _cli("config", "rebuild", str(path))
  assert out.exit_code == 0, out.output
  assert "-g safety=example_box" in out.output and "-o runtime.duration_s=4" in out.output
