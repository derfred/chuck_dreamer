"""Config composition: base, groups, profiles, overrides (:mod:`chuck_dreamer.config_compose`).

Most tests build a throwaway config dir (groups + profiles) and pass it as
``config_dirs``, so they exercise the search path the way a user's own
directory would, without touching configs/.
"""

from __future__ import annotations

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
  """A user config dir with an `optim` and an `eyes` group."""
  d = tmp_path / "cfg"
  _write(d, "optim/_group.yaml", "package: training.optimizer\ndefault: null\norder: 20\n")
  _write(d, "optim/fast.yaml", "wm_lr: 0.01\nadam_eps: 0.03\n")
  _write(d, "optim/faster.yaml", "defaults: [fast]\nactor_lr: 0.02\n")
  _write(d, "optim/other.yaml", "wm_lr: 0.05\n")
  _write(d, "eyes/_group.yaml", "package: policies\ndefault: null\norder: 30\n")
  _write(d, "eyes/one.yaml", """
    perception:
      front: {target: "pkg.mod:Eye", params: {x: 0}}
    """)
  _write(d, "eyes/two.yaml", """
    defaults: [one]
    perception:
      last: {target: "pkg.mod:Eye", params: {x: 2}, order: 5}
      first: {target: "pkg.mod:Eye", params: {x: 1}, order: -1}
    """)
  return d


def _compose(cdir: Path, **kw):
  return load_composed(config_dirs=[str(cdir)], **kw)


# -- the base ---------------------------------------------------------------------


def test_the_base_alone_composes_with_nothing_chosen():
  composed = load_composed()
  cfg      = composed.cfg
  assert cfg.policies.policy.target == "chuck_dreamer.policies.sources:SineSweep"
  assert list(cfg.policies.perception) == []
  assert all(v is None for v in composed.choices.values())
  assert composed.layers[0] == "base/root.yaml"


def test_every_base_file_owns_its_own_top_level_keys():
  tops = [set(OmegaConf.load(p).keys()) for p in BASE_DIR.glob("*.yaml")]
  assert sum(len(t) for t in tops) == len(set().union(*tops))


# -- group choices -------------------------------------------------------------------


def test_a_variant_mounts_at_its_package(cdir):
  optimizer = _compose(cdir, groups=["optim=fast"]).cfg.training.optimizer
  assert optimizer.wm_lr == 0.01
  assert optimizer.gradient_clipping == 100.0                       # base value kept


def test_the_command_line_choice_replaces_the_profiles_and_nothing_leaks(cdir):
  # The profile picks `fast` (which sets adam_eps); -g picks `other`. Only
  # `other` merges, so the adam_eps of `fast` must not survive.
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - optim: fast\n")
  composed = _compose(cdir, profile="bench", groups=["optim=other"])
  assert composed.cfg.training.optimizer.wm_lr == 0.05
  assert composed.cfg.training.optimizer.adam_eps == 1e-5
  assert composed.choice_sources["optim"] == "-g optim=other"


def test_null_unselects_a_group(cdir):
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - optim: fast\n")
  cfg = _compose(cdir, profile="bench", groups=["optim=null"]).cfg
  assert cfg.training.optimizer.wm_lr == 6e-4


def test_a_variant_inherits_from_another_in_its_group(cdir):
  optimizer = _compose(cdir, groups=["optim=faster"]).cfg.training.optimizer
  assert optimizer.actor_lr == 0.02 and optimizer.adam_eps == 0.03


def test_variant_cycles_are_reported(cdir):
  _write(cdir, "optim/a.yaml", "defaults: [b]\n")
  _write(cdir, "optim/b.yaml", "defaults: [a]\n")
  with pytest.raises(ConfigError, match="cycle"):
    _compose(cdir, groups=["optim=a"])


def test_unknown_groups_and_variants_list_the_choices(cdir):
  with pytest.raises(ConfigError, match=r"available: \['fast', 'faster', 'other'\]"):
    _compose(cdir, groups=["optim=fst"])
  with pytest.raises(ConfigError, match="no config group 'nope'"):
    _compose(cdir, groups=["nope=x"])
  assert group_variants("optim", [str(cdir)]) == ["fast", "faster", "other"]


def test_a_group_default_applies_unless_overridden(cdir):
  _write(cdir, "optim/_group.yaml", "package: training.optimizer\ndefault: fast\n")
  assert _compose(cdir).cfg.training.optimizer.wm_lr == 0.01
  assert _compose(cdir, groups=["optim=null"]).cfg.training.optimizer.wm_lr == 6e-4


# -- profiles and -c files -------------------------------------------------------------


def test_profiles_inherit_choices_and_bodies_child_wins(cdir):
  _write(cdir, "profiles/base_bench.yaml", """
    defaults:
      - optim: fast
      - eyes: one
    policies: {duration_s: 10, policy_rate_hz: 5}
    """)
  _write(cdir, "profiles/bench.yaml", """
    defaults:
      - base_bench
      - optim: other
    policies: {duration_s: 20}
    """)
  composed = _compose(cdir, profile="bench")
  assert composed.choices["optim"] == "other" and composed.choices["eyes"] == "one"
  assert composed.cfg.policies.duration_s == 20 and composed.cfg.policies.policy_rate_hz == 5


def test_profile_cycles_are_reported(cdir):
  _write(cdir, "profiles/a.yaml", "defaults: [b]\n")
  _write(cdir, "profiles/b.yaml", "defaults: [a]\n")
  with pytest.raises(ConfigError, match="cycle"):
    _compose(cdir, profile="a")


def test_a_c_file_can_choose_variants_and_ranks_above_the_profile(cdir, tmp_path):
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - optim: fast\npolicies: {duration_s: 1}\n")
  c = _write(tmp_path, "run.yaml", "defaults:\n  - optim: other\npolicies: {duration_s: 2}\n")
  composed = _compose(cdir, profile="bench", config_path=[str(c)])
  assert composed.choices["optim"] == "other" and composed.cfg.policies.duration_s == 2


def test_meta_keys_that_only_variants_may_use_are_rejected_in_profiles(cdir):
  _write(cdir, "profiles/bad.yaml", "requires: {eyes: one}\n")
  with pytest.raises(ConfigError, match="only appear in a group variant"):
    _compose(cdir, profile="bad")


def test_a_c_file_may_not_swap_a_component_the_command_line_chose(cdir, tmp_path):
  _write(cdir, "task/_group.yaml", "package: policies.policy\n")
  _write(cdir, "task/hold.yaml", "target: chuck_dreamer.policies.sources:GoToPose\n")
  c = _write(tmp_path, "run.yaml", "policies:\n  policy:\n    target: chuck_dreamer.policies.sources:ManualPolicy\n")
  with pytest.raises(ConfigError, match="command line chose task=hold"):
    _compose(cdir, config_path=[str(c)], groups=["task=hold"])


# -- collisions and requirements ------------------------------------------------------


def test_two_groups_setting_the_same_key_is_an_error(cdir):
  _write(cdir, "more/_group.yaml", "package: policies\norder: 40\n")
  _write(cdir, "more/clash.yaml", "perception:\n  front: {target: 'pkg.mod:Other'}\n")
  with pytest.raises(ConfigError, match=r"both set policies\.perception\.front"):
    _compose(cdir, groups=["eyes=one", "more=clash"])


def test_override_lets_the_later_group_win(cdir):
  _write(cdir, "more/_group.yaml", "package: policies\norder: 40\n")
  _write(cdir, "more/clash.yaml", """
    override: [policies.perception.front]
    perception:
      front: {target: 'pkg.mod:Other'}
    """)
  cfg = _compose(cdir, groups=["eyes=one", "more=clash"]).cfg
  assert [e["target"] for e in cfg.policies.perception] == ["pkg.mod:Other"]


def test_requires_names_the_unmet_choice_and_who_made_it(cdir):
  _write(cdir, "optim/picky.yaml", "requires: {eyes: two}\nwm_lr: 0.07\n")
  with pytest.raises(ConfigError, match=r"requires eyes in \['two'\].*eyes=one \(chosen by -g eyes=one\)"):
    _compose(cdir, groups=["optim=picky", "eyes=one"])
  assert _compose(cdir, groups=["optim=picky", "eyes=two"]).cfg.training.optimizer.wm_lr == 0.07


# -- component maps and component specs -------------------------------------------------


def test_component_maps_merge_by_name_and_come_out_ordered(cdir):
  cfg = _compose(cdir, groups=["eyes=two"]).cfg
  assert [e["params"]["x"] for e in cfg.policies.perception] == [1, 0, 2]
  assert all("order" not in e for e in cfg.policies.perception)


def test_a_null_entry_drops_an_inherited_component(cdir):
  cfg = _compose(cdir, groups=["eyes=two"], overrides=["policies.perception.front=null"]).cfg
  assert [e["params"]["x"] for e in cfg.policies.perception] == [1, 2]


def test_one_entry_is_addressable_by_name(cdir):
  cfg = _compose(cdir, groups=["eyes=one"], overrides=["policies.perception.front.params.x=3"]).cfg
  assert cfg.policies.perception[0]["params"] == {"x": 3}


def test_a_list_still_works_and_replaces_the_whole_map(cdir):
  cfg = _compose(cdir, groups=["eyes=two"], overrides=["policies.perception=[{target: 'pkg.mod:Other'}]"]).cfg
  assert list(cfg.policies.perception) == [{"target": "pkg.mod:Other"}]


def test_changing_an_entrys_target_replaces_the_entry(cdir, tmp_path):
  c = _write(tmp_path, "run.yaml", "policies:\n  perception:\n    front: {target: 'pkg.mod:Other', params: {x: 1}}\n")
  cfg = _compose(cdir, groups=["eyes=one"], config_path=[str(c)]).cfg
  assert cfg.policies.perception[0] == {"target": "pkg.mod:Other", "params": {"x": 1}}


def test_an_entry_without_a_target_is_an_error():
  with pytest.raises(ConfigError, match=r"policies\.perception\.cam needs a `target`"):
    load_composed(overrides=["policies.perception.cam.params.x=1"])


def test_changing_a_policy_target_drops_the_old_params():
  composed = load_composed(overrides=["policies.policy.target=chuck_dreamer.policies.sources:GoToPose"])
  assert dict(composed.cfg.policies.policy.params) == {}
  assert any("old params dropped" in s for s in composed.provenance["policies.policy.params"])


def test_params_set_with_the_new_target_survive():
  cfg = load_config(overrides=[
    "policies.policy.target=chuck_dreamer.policies.sources:GoToPose",
    "policies.policy.params.duration_s=2.0",
  ])
  assert dict(cfg.policies.policy.params) == {"duration_s": 2.0}


def test_the_same_target_keeps_merging_params():
  cfg = load_config(overrides=[
    "policies.policy.target=chuck_dreamer.policies.sources:SineSweep",
    "policies.policy.params.amplitude=0.1",
  ])
  assert cfg.policies.policy.params.freq_hz == 0.25 and cfg.policies.policy.params.amplitude == 0.1


def test_component_list_accepts_maps_and_lists():
  assert component_list({"a": {"target": "x", "order": 2}, "b": {"target": "y"}, "c": None}) == [
    {"target": "y"}, {"target": "x"}]
  assert component_list([{"target": "x"}]) == [{"target": "x"}]
  assert component_list(None) == []


# -- strict keys ------------------------------------------------------------------------


def test_a_misspelled_key_is_an_error_naming_the_file(tmp_path):
  c = _write(tmp_path, "run.yaml", "policies:\n  logging:\n    prefx: lift\n")
  with pytest.raises(ConfigError, match=r"run\.yaml: unknown key policies\.logging\.prefx"):
    load_config([str(c)])
  with pytest.raises(ConfigError, match="-o policies.duraton_s=1: unknown key"):
    load_config(overrides=["policies.duraton_s=1"])


def test_component_params_and_tag_weights_are_open():
  cfg = load_config(overrides=[
    "policies.policy.params.anything=1", "policies.leader.params.port=/dev/x",
    "training.data.tag_weights.real=2.0",
  ])
  assert cfg.policies.policy.params.anything == 1
  assert cfg.training.data.tag_weights.real == 2.0


def test_the_loaded_config_is_not_locked_for_code_that_adds_keys():
  cfg = load_config()
  cfg.policies.something_new = 1
  assert cfg.policies.something_new == 1


def test_a_key_of_the_in_process_runtime_says_where_to_look_now(tmp_path):
  c = _write(tmp_path, "old.yaml", "runtime:\n  control_loop:\n    safety: {max_velocity: 1.0}\n")
  with pytest.raises(ConfigError, match=r"old\.yaml: `runtime\.control_loop` is gone.*\[safety\]"):
    load_config([str(c)])


def test_the_section_runtime_is_called_policies_now(tmp_path):
  c = _write(tmp_path, "old.yaml", "runtime: {duration_s: 3}\n")
  with pytest.raises(ConfigError, match=r"old\.yaml: `runtime` is gone.*`policies`"):
    load_config([str(c)])
  with pytest.raises(ConfigError, match=r"`runtime` is gone.*`policies`"):
    load_config(overrides=["runtime.policy.params.x=1"])


# -- the repository's groups ---------------------------------------------------------------


def test_machine_h200_is_a_whole_tree_variant():
  cfg = load_config(groups=["machine=h200"])
  assert cfg.hardware.device == "cuda" and cfg.training.batch_size == 128


# -- search path ---------------------------------------------------------------------------


def test_user_dirs_come_from_the_environment_and_shadow_the_repo(tmp_path, monkeypatch):
  d = tmp_path / "mine"
  _write(d, "machine/h200.yaml", "training: {batch_size: 7}\n")
  assert load_config(groups=["machine=h200"]).training.batch_size == 128
  monkeypatch.setenv(ENV_PATH, str(d))
  assert load_config(groups=["machine=h200"]).training.batch_size == 7


def test_a_missing_config_dir_is_an_error(tmp_path):
  with pytest.raises(ConfigError, match="does not exist"):
    load_config(config_dirs=[str(tmp_path / "nope")])


# -- provenance and the composition record ----------------------------------------------------


def test_explain_lists_every_layer_that_set_a_key_in_order(cdir):
  composed = _compose(cdir, groups=["optim=faster"], overrides=["training.optimizer.actor_lr=0.04"])
  (path, sources), = composed.explain("training.optimizer.actor_lr")
  assert sources[0] == "base/training.yaml"
  assert sources[1].startswith("optim=faster")
  assert sources[-1] == "-o training.optimizer.actor_lr=0.04"


def test_the_composition_is_recorded_and_rebuilds_the_same_config(cdir):
  _write(cdir, "profiles/bench.yaml", "defaults:\n  - optim: fast\n")
  first = _compose(cdir, profile="bench", groups=["eyes=one"], aliases={"policies.duration_s": 3})
  rec   = Composition.from_dict(OmegaConf.to_container(first.cfg.composition))
  assert rec.groups["optim"] == "fast" and rec.aliases == {"policies.duration_s": 3}
  again = load_composed(
    rec.configs, overrides=[f"{k}={v}" for k, v in rec.aliases.items()] + rec.overrides,
    profile=rec.profile, groups=[f"{g}={'null' if v is None else v}" for g, v in rec.groups.items()],
    config_dirs=rec.config_dirs,
  )
  strip = lambda c: {k: v for k, v in OmegaConf.to_container(c).items() if k not in ("seed", "composition")}  # noqa: E731
  assert strip(again.cfg) == strip(first.cfg)
  assert "-p" in rec.command_line() and "optim=fast" in rec.command_line()


# -- the `config` CLI ------------------------------------------------------------------------


def _cli(*args):
  from chuck_dreamer.cli import cli
  from chuck_dreamer.config_cli import config_cmd

  cli.add_command(config_cmd)
  return CliRunner().invoke(cli, list(args), catch_exceptions=False)


def test_config_show_explain_and_groups():
  out = _cli("-g", "machine=h200", "config", "show", "--explain", "training.batch_size")
  assert out.exit_code == 0, out.output
  assert "* machine=h200 (configs/machine/h200.yaml)" in out.output
  out = _cli("config", "groups")
  assert "machine" in out.output and "h200" in out.output


def test_config_show_reports_errors_without_a_traceback():
  out = _cli("config", "show", "-o", "policies.nope=1")
  assert out.exit_code != 0 and "unknown key policies.nope" in out.output


def test_config_rebuild_from_a_saved_config(tmp_path):
  cfg  = load_config(groups=["machine=h200"], overrides=["policies.duration_s=4"])
  # Of when there were more groups.
  cfg.composition.groups.backend = None
  path = tmp_path / "saved.yaml"
  path.write_text(OmegaConf.to_yaml(cfg))
  out  = _cli("config", "rebuild", "--show", str(path))
  assert out.exit_code == 0, out.output
  assert "-g machine=h200" in out.output and "backend" not in out.output.splitlines()[0] and "-o policies.duration_s=4" in out.output
