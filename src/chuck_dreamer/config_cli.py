"""`config` CLI: inspect the composed config and rebuild a past one.

    python main.py -p bench config show policies.policy
    python main.py -p bench config show --explain policies.policy
    python main.py config groups
    python main.py config rebuild runtime_logs/rrd/episode-20261215-101500.rrd
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import click
from omegaconf import OmegaConf

from .cli import config_args, override_option
from .config import load_composed
from .config_compose import (
  Composition, ConfigError, PROFILES_DIR, _display, _git_state, discover_groups, search_dirs,
)

_CONFIG_METADATA_KEY = "config_yaml"   # dreamer.*_model.CONFIG_METADATA_KEY


@click.group("config")
def config_cmd() -> None:
  """Inspect the composed config, its groups and where values come from."""


def _compose(ctx: click.Context, overrides) -> Any:
  try:
    return load_composed(**config_args(ctx), overrides=overrides)
  except ConfigError as e:
    raise click.ClickException(str(e)) from e


@config_cmd.command("show")
@click.argument("key", required=False, default="")
@click.option("--explain", is_flag=True,
              help="List, for every value under KEY, the layers that set it (last one wins).")
@click.option("--resolve", is_flag=True, help="Resolve ${...} interpolations in the printed values.")
@override_option
@click.pass_context
def show_cmd(ctx, key, explain, resolve, overrides):
  """Print the composed config (or the subtree at KEY)."""
  composed = _compose(ctx, overrides)
  click.echo("# group choices:")
  for group, variant in sorted(composed.choices.items()):
    click.echo(f"#   {group:<12} {str(variant):<16} ({composed.choice_sources[group]})")
  if explain:
    entries = composed.explain(key)
    if not entries:
      raise click.ClickException(f"no key {key!r} in the config")
    for path, sources in entries:
      click.echo(f"{path}:")
      for i, source in enumerate(sources):
        mark = "*" if i == len(sources) - 1 else " "
        click.echo(f"  {mark} {source}")
    return
  node = OmegaConf.select(composed.cfg, key) if key else composed.cfg
  if node is None and key:
    raise click.ClickException(f"no key {key!r} in the config (or it is null)")
  if OmegaConf.is_config(node):
    click.echo(OmegaConf.to_yaml(node, resolve=resolve))
  else:
    click.echo(f"{key}: {node}")


@config_cmd.command("groups")
@click.pass_context
def groups_cmd(ctx):
  """List the config groups, their variants, and the profiles."""
  dirs = search_dirs(config_args(ctx)["config_dirs"])
  for info in sorted(discover_groups(dirs).values(), key=lambda g: (g.order, g.name)):
    click.echo(f"{info.name}  (mounts at {info.package}; default: {info.default})")
    for name, path in sorted(info.variants.items()):
      click.echo(f"    {name:<20} {_display(path)}")
  profiles: dict[str, Path] = {}
  for d in dirs:
    for p in sorted((d / PROFILES_DIR).glob("*.yaml")):
      profiles.setdefault(p.stem, p)
  click.echo("profiles")
  for name, path in sorted(profiles.items()):
    click.echo(f"    {name:<20} {_display(path)}")


def _read_composition(path: Path) -> dict[str, Any]:
  """The composition record stored in a recording, checkpoint or config file."""
  text: str | None = None
  if path.suffix == ".rrd":
    from rerun.chunk import RrdReader

    for chunk in RrdReader(str(path)).stream():
      if str(chunk.entity_path) == "/metadata/composition":
        text = chunk.to_record_batch().to_pydict()["TextDocument:text"][0][0]
        break
    if text is None:
      raise click.ClickException(f"{path} has no metadata/composition (recorded before it existed?)")
  elif path.suffix == ".safetensors":
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
      yaml_str = (f.metadata() or {}).get(_CONFIG_METADATA_KEY)
    if not yaml_str:
      raise click.ClickException(f"{path} has no embedded config")
    text = OmegaConf.to_yaml(OmegaConf.create(yaml_str).get("composition") or {})
  else:
    raw = OmegaConf.load(path)
    text = OmegaConf.to_yaml(raw.composition if "composition" in raw else raw)
  record = OmegaConf.to_container(OmegaConf.create(text), resolve=False)
  if not isinstance(record, dict) or not record:
    raise click.ClickException(f"{path} carries no composition record")
  return {str(k): v for k, v in record.items()}


@config_cmd.command("rebuild")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--show", is_flag=True, help="Also print the rebuilt config.")
def rebuild_cmd(source: Path, show: bool):
  """Compose the config a recording / checkpoint / config file was made with, again.

  Prints the command-line arguments that reproduce it. The groups are pinned
  to their recorded choices, so a changed profile does not change the result;
  the files themselves are read as they are now, so a different git commit
  is reported.
  """
  comp  = Composition.from_dict(_read_composition(source))
  known = discover_groups(search_dirs(comp.config_dirs))
  # Of a group there is no longer, no choice is no loss.
  comp.groups = {g: v for g, v in comp.groups.items() if v is not None or g in known}
  head, dirty = _git_state()
  if comp.git_commit and head and comp.git_commit != head:
    click.echo(f"# note: composed at commit {comp.git_commit[:12]}, the checkout is at {head[:12]}; "
               f"`git checkout {comp.git_commit[:12]}` to rebuild it exactly", err=True)
  if comp.git_dirty:
    click.echo("# note: the original checkout had uncommitted changes", err=True)
  if dirty:
    click.echo("# note: this checkout has uncommitted changes", err=True)
  overrides = [f"{k}={v}" for k, v in comp.aliases.items()] + list(comp.overrides)
  args = comp.command_line() + ["<command>"] + [a for o in overrides for a in ("-o", o)]
  click.echo("python main.py " + " ".join(shlex.quote(a) for a in args))
  if show:
    try:
      composed = load_composed(
        comp.configs, overrides=overrides, profile=comp.profile,
        groups=[f"{g}={'null' if v is None else v}" for g, v in comp.groups.items()],
        config_dirs=comp.config_dirs,
      )
    except ConfigError as e:
      raise click.ClickException(str(e)) from e
    click.echo(OmegaConf.to_yaml(composed.cfg))
