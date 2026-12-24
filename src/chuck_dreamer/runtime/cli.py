"""CLI of the SO-101 runtime: `run`, `daemon` and `arm`."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import click
from omegaconf import DictConfig, OmegaConf

from chuck_dreamer.config import group_variants, load_composed

from ..cli import config_args, override_option
from .registry import BACKEND_SHORTHANDS, POLICY_SHORTHANDS

logger = logging.getLogger(__name__)


def _backend_target(backend: str | None) -> str | None:
  """Resolve a --backend shorthand to an import path; pass anything else through."""
  return None if backend is None else BACKEND_SHORTHANDS.get(backend, backend)


def _policy_target(policy: str | None) -> str | None:
  """Resolve a --policy shorthand to an import path; pass anything else through."""
  return None if policy is None else POLICY_SHORTHANDS.get(policy, policy)


def _arm_options(command: Callable[..., Any]) -> Callable[..., Any]:
  """The options that say which arm to drive, for `run` and `daemon`."""
  for option in reversed((
    click.option("--backend", default=None, type=str,
                 help="Backend: a variant of the `backend` config group -- 'fake' | 'mujoco' | "
                      "'feetech' | 'sim' (ideal simulated SO-101 behind the real Feetech "
                      "backend) -- (alias for -g backend=...), or any import path (alias for "
                      "-o runtime.backend.target=...)."),
    click.option("--leader-port", "leader_port", default=None, type=str, help="Serial port for the SO-101 leader arm"),
    click.option("--viewer/--no-viewer", "viewer", default=None,
                 help="Open the MuJoCo 3D viewer (MujocoBackend only). Off by default."),
    click.option("--seed", default=None, type=int, help="Random seed (random if omitted)"),
    override_option,
  )):
    command = option(command)
  return command


def _compose(ctx, *, backend, leader_port, viewer, seed, overrides, aliases: dict[str, Any]) -> DictConfig:
  """The config of a command with :func:`_arm_options`, printed as it is used."""
  args           = config_args(ctx)
  backend_target = None
  if backend is not None:
    if backend in group_variants("backend", args["config_dirs"]):
      args["groups"] = [*args["groups"], f"backend={backend}"]
    else:
      backend_target = _backend_target(backend)

  composed = load_composed(
    **args,
    overrides=overrides,
    aliases={
      "seed":                       seed,
      "runtime.backend.target":     backend_target,
      # --leader-port enables the real leader sensor on that port.
      "runtime.leader.enabled":     None if leader_port is None else True,
      "runtime.leader.target":      None if leader_port is None else "chuck_dreamer.runtime.teleop:LerobotLeaderReader",
      "runtime.leader.params.port": leader_port,
      "runtime.viewer.enabled":     viewer,
      **aliases,
    },
  )
  click.echo("Runtime config:")
  click.echo(OmegaConf.to_yaml(composed.cfg.runtime))
  click.echo("Safety settings from:")
  for path, sources in composed.explain("runtime.control_loop.safety"):
    click.echo(f"  {path.removeprefix('runtime.control_loop.safety.')}: {sources[-1]}")
  return composed.cfg


@click.command("run")
@_arm_options
@click.option("--policy", "policy", default=None, type=str,
              help="Policy to drive the arm: the shorthands 'go_to_pose' | "
                   "'sine_sweep' | 'manual' | 'poses' | 'figure_eight', or any import path (alias for "
                   "-o runtime.policy.target=...). Params in config that the "
                   "chosen policy does not take are ignored with a warning; "
                   "tune it with -o runtime.policy.params.X=...")
@click.option("--duration", "duration_s", default=None, type=float,
              help="Run for this many seconds, then stop. Omit to run until Ctrl-C.")
@click.option("--log-dir", "--rrd-dir", "log_dir", default=None, type=str,
              help="Recording output directory (alias for -o runtime.logging.dir=...).")
@click.option("--log/--no-log", "log", default=None,
              help="Record the run (default) or not (alias for -o runtime.logging.enabled=...).")
@click.option("--connect", is_flag=False, flag_value="", default=None, metavar="[SOCKET]",
              help="Run only the policy, against a running `daemon`. That one's backend, sensors "
                   "and safety settings apply, not this command's.")
@click.option("--daemon", "own_daemon", is_flag=True,
              help="Start a daemon for this run and drive the arm through it.")
@click.pass_context
def run_cmd(ctx, backend, policy, leader_port, viewer, duration_s, log_dir, log, seed, connect, own_daemon, overrides):
  """Run the runtime: spin the control + policy loops against a backend."""
  if connect is not None and own_daemon:
    raise click.UsageError("--connect uses a running daemon, --daemon starts one: give one of them")
  # The leader is decoupled from the policy, but the common intent of
  # --leader-port is pass-through teleop, so default --policy to manual when it
  # isn't given (an explicit --policy wins).
  if leader_port is not None and policy is None:
    policy = "manual"
  cfg = _compose(
    ctx, backend=backend, leader_port=leader_port, viewer=viewer, seed=seed, overrides=overrides,
    aliases={
      "runtime.policy.target":   _policy_target(policy),
      "runtime.duration_s":      duration_s,
      "runtime.logging.dir":     log_dir,
      "runtime.logging.enabled": log,
    })

  if own_daemon:
    from chuck_dreamer.runtime.daemon.launch import OwnDaemon
    from chuck_dreamer.runtime.daemon.remote import RemoteRuntime

    daemon = OwnDaemon(cfg)
    try:
      RemoteRuntime(cfg, daemon.socket).run()
    finally:
      daemon.stop()
  elif connect is not None:
    from chuck_dreamer.runtime.daemon.config import socket_path
    from chuck_dreamer.runtime.daemon.remote import RemoteRuntime

    RemoteRuntime(cfg, connect or socket_path(cfg)).run()
  else:
    from chuck_dreamer.runtime.harness import Runtime

    Runtime(cfg).run()


@click.command("daemon")
@_arm_options
@click.pass_context
def daemon_cmd(ctx, backend, leader_port, viewer, seed, overrides):
  """Run the arm without a policy, for `run --connect` to drive.

  Owns the arm, its safety limits, cameras and leader arm. It holds the arm
  where it is until a policy takes control, and again whenever one leaves.
  """
  from chuck_dreamer.runtime.daemon.launch import serve

  serve(_compose(ctx, backend=backend, leader_port=leader_port, viewer=viewer, seed=seed, overrides=overrides,
                 aliases={}))


@click.command("arm")
@click.argument("action", type=click.Choice(["status", "estop", "release", "end"]))
@click.option("--socket", default=None, type=str,
              help="The daemon's socket (default: $CHUCKD_SOCKET, or the usual place).")
def arm_cmd(action, socket):
  """Look at or stop the arm of a running daemon.

  estop freezes the arm until release. end takes control away from the
  current policy: the arm brakes and holds.
  """
  from chuck_dreamer.runtime.daemon.client import Client, DaemonError

  try:
    with Client(socket, name="operator") as arm:
      if action == "estop":
        arm.estop("requested by an operator")
      elif action == "release":
        arm.release()
      elif action == "end":
        arm.end(force=True)
      click.echo(json.dumps(arm.status(), indent=2))
  except (OSError, DaemonError) as e:
    raise click.ClickException(str(e)) from None
