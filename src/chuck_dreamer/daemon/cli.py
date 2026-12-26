"""``main.py drive``: run a policy on the arm of a daemon."""

from __future__ import annotations

import logging
from pathlib import Path

import click

from ..cli import config_args, override_option
from ..config import load_composed
from ..policies.modalities import ModalityError
from ..policies.registry import POLICY_SHORTHANDS
from .protocol import DaemonError

logger = logging.getLogger(__name__)


@click.command("drive")
@click.option("--policy", default=None,
              help=f"One of {', '.join(sorted(POLICY_SHORTHANDS))}, or an import path 'pkg.mod:Class' "
                   "(alias for -o policies.policy.target=...). Its parameters: -o policies.policy.params.X=...")
@click.option("--socket", default=None, help="Of the daemon, or tcp://host:port (alias for -o daemon.socket=...).")
@click.option("--token-file", default=None,
              help="For a daemon on another computer (alias for -o daemon.token_file=...). Or put the token in $CHUCKD_TOKEN.")
@click.option("--safety", default=None, help="A safety profile of the daemon (alias for -o daemon.safety_profile=...).")
@click.option("--camera", default=None, help="The daemon's camera that is the modality `image` (alias for -o daemon.camera=...).")
@click.option("--rate", "rate_hz", default=None, type=float, help="Actions a second (alias for -o policies.policy_rate_hz=...).")
@click.option("--duration", "duration_s", default=None, type=float, help="Seconds until it ends. By default when the policy is done, or never.")
@click.option("--log/--no-log", "log", default=None, help="Have the daemon record the session (default) or not.")
@override_option
@click.pass_context
def drive_cmd(ctx, policy, socket, token_file, safety, camera, rate_hz, duration_s, log, overrides):
  """Run a policy on the arm of a running daemon (rust/README.md)."""
  from .client import Daemon
  from .drive import from_config

  cfg = load_composed(
    **config_args(ctx),
    overrides=overrides,
    aliases={
      "policies.policy.target":    None if policy is None else POLICY_SHORTHANDS.get(policy, policy),
      "daemon.socket":             socket,
      "daemon.token_file":         token_file,
      "daemon.safety_profile":     safety,
      "daemon.camera":             camera,
      "policies.policy_rate_hz":   rate_hz,
      "policies.duration_s":       duration_s,
      "policies.logging.enabled":  log,
    },
  ).cfg
  drive = from_config(cfg)
  try:
    token = Path(cfg.daemon.token_file).expanduser().read_text().strip() if cfg.daemon.token_file else None
  except OSError as e:
    raise click.ClickException(f"no token: {e}") from e
  try:
    daemon = Daemon(cfg.daemon.socket, token=token, images=cfg.daemon.images)
  except (DaemonError, ValueError) as e:
    raise click.ClickException(str(e)) from e
  except OSError as e:
    raise click.ClickException(f"no daemon on {cfg.daemon.socket}: {e}") from e
  try:
    with daemon:
      drive.run(daemon)
  except KeyboardInterrupt:
    logger.info("stopped; the arm holds")
  except DaemonError as e:
    hint = " (or give --no-log)" if e.code == "recording_unavailable" else ""
    raise click.ClickException(f"{e}{hint}") from e
  except ModalityError as e:
    raise click.ClickException(str(e)) from e
  except ConnectionError as e:
    raise click.ClickException(f"lost the daemon: {e}") from e
