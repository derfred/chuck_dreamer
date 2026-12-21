"""Root Click group and shared decorators for the chuck_dreamer CLI.

The ``cli`` group and ``override_option`` live here (rather than in
``main.py``) so that the per-module command files under
``chuck_dreamer/*/cli.py`` can import them without an import cycle:
``main.py`` imports the command modules, the command modules import
this, and this imports nothing from them.
"""
from __future__ import annotations

import logging
from typing import Any

import click

logger = logging.getLogger(__name__)


override_option = click.option(
  "-o", "--override", "overrides", multiple=True, metavar="KEY=VALUE",
  help="Dotted-path config override, repeatable (e.g. -o training.optimizer.wm_lr=3e-4 "
       "-o model.rssm.hidden_size=256). Values are parsed as YAML scalars.",
)


def config_args(ctx: click.Context) -> dict[str, Any]:
  """The root group's config selection, as keyword arguments for ``load_config``."""
  obj = ctx.find_root().obj or {}
  return {
    "config_path": list(obj.get("config_path", [])),
    "profile":     obj.get("profile"),
    "groups":      list(obj.get("groups", [])),
    "config_dirs": list(obj.get("config_dirs", [])),
  }


@click.group()
@click.option(
  '--config', '-c', 'config_paths', type=str, multiple=True,
  help=(
    'Path to a YAML overlay of the whole tree. Repeatable: later files merge '
    'on top of earlier ones, above the profile and group variants. A file may '
    'pick group variants in a `defaults:` list, like a profile.'
  ),
)
@click.option(
  '--profile', '-p', 'profile', type=str, default=None,
  help='Named profile (profiles/<name>.yaml on the config search path) or a profile file.',
)
@click.option(
  '--group', '-g', 'groups', type=str, multiple=True, metavar='GROUP=VARIANT',
  help='Choose a config group variant, e.g. -g safety=example_box (GROUP=null: none). '
       'Repeatable; wins over the profile\'s and -c files\' choices. '
       'List them with `config groups`.',
)
@click.option(
  '--config-dir', 'config_dirs', type=click.Path(file_okay=False), multiple=True,
  help='Extra directory of groups/profiles, searched before configs/ '
       '(also: CHUCK_CONFIG_PATH, os.pathsep-separated).',
)
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, config_paths, profile, groups, config_dirs, verbose):
  """Chuck Dreamer CLI - Robotics ML with MLX."""
  if verbose:
    logging.getLogger().setLevel(logging.DEBUG)

  ctx.ensure_object(dict)
  ctx.obj['config_path'] = list(config_paths)
  ctx.obj['profile']     = profile
  ctx.obj['groups']      = list(groups)
  ctx.obj['config_dirs'] = list(config_dirs)
