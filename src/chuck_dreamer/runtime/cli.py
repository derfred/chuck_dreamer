"""`run` CLI: launch the SO-101 pushing runtime (:class:`Runtime`)."""

from __future__ import annotations

import logging

import click
from omegaconf import OmegaConf

from chuck_dreamer.config import load_config

from ..cli import override_option
from .registry import BACKEND_SHORTHANDS, POLICY_SHORTHANDS

logger = logging.getLogger(__name__)


def _backend_target(backend: str | None) -> str | None:
  """Resolve a --backend shorthand to an import path; pass anything else through."""
  return None if backend is None else BACKEND_SHORTHANDS.get(backend, backend)


def _policy_target(policy: str | None) -> str | None:
  """Resolve a --policy shorthand to an import path; pass anything else through."""
  return None if policy is None else POLICY_SHORTHANDS.get(policy, policy)


@click.command("run")
@click.option("--backend", default=None, type=str,
              help="Backend: the shorthands 'fake' | 'mujoco' | 'feetech' | 'sim' "
                   "(ideal simulated SO-101 behind the real Feetech backend), or any "
                   "import path (alias for -o runtime.backend.target=...). Ignored with --remote.")
@click.option("--policy", "policy", default=None, type=str,
              help="Policy to drive the arm: the shorthands 'go_to_pose' | "
                   "'sine_sweep' | 'manual' | 'poses' | 'figure_eight', or any import path (alias for "
                   "-o runtime.policy.target=...). Params in config that the "
                   "chosen policy does not take are ignored with a warning; "
                   "tune it with -o runtime.policy.params.X=...")
@click.option("--remote", "--socket", "remote", default=None, type=str, metavar="SOCKET",
              help="Client-server mode: do not boot a local runtime; connect to a "
                   "`main.py serve` process at this unix socket and run the policy "
                   "(chosen with --policy / -o runtime.policy...) in THIS process, "
                   "streaming actions to the server.")
@click.option("--leader-port", "leader_port", default=None, type=str,
              help="Serial port for the SO-101 leader arm (ignored with --remote; "
                   "the leader lives on the server)")
@click.option("--viewer/--no-viewer", "viewer", default=None,
              help="Open the MuJoCo 3D viewer (MujocoBackend only). Off by default.")
@click.option("--duration", "duration_s", default=None, type=float,
              help="Run for this many seconds, then stop. Omit to run until Ctrl-C. "
                   "With --remote: session duration on the server (omit = until server stops the session).")
@click.option("--log-dir", "--rrd-dir", "log_dir", default=None, type=str,
              help="Recording output directory (alias for -o runtime.logging.dir=...).")
@click.option("--log/--no-log", "log", default=None,
              help="Record the run (default) or not (alias for -o runtime.logging.enabled=...).")
@click.option("--seed", default=None, type=int, help="Random seed (random if omitted)")
@override_option
@click.pass_context
def run_cmd(ctx, backend, policy, leader_port, remote, viewer, duration_s, log_dir, log, seed, overrides):
  """Run the runtime: spin the control + policy loops against a backend."""
  from chuck_dreamer.runtime.harness import Runtime

  # --leader-port enables the real leader sensor on that port. The leader is
  # decoupled from the policy, but the common intent is pass-through teleop, so
  # default --policy to manual when it isn't given (an explicit --policy wins).
  leader_enabled = True if leader_port is not None else None
  leader_target = (
    "chuck_dreamer.runtime.teleop:LerobotLeaderReader" if leader_port is not None else None
  )
  if leader_port is not None and policy is None:
    policy = "manual"

  cfg = load_config(
    ctx.obj["config_path"],
    overrides=overrides,
    aliases={
      "seed":                       seed,
      "runtime.backend.target":     _backend_target(backend),
      "runtime.policy.target":      _policy_target(policy),
      "runtime.leader.enabled":     leader_enabled,
      "runtime.leader.target":      leader_target,
      "runtime.leader.params.port": leader_port,
      "runtime.viewer.enabled":     viewer,
      "runtime.duration_s":         duration_s,
      "runtime.logging.dir":        log_dir,
      "runtime.logging.enabled":    log,
    },
  )

  if remote is not None:
    # Client-server mode: the plant (backend, control loop, sensors, recording)
    # lives in the `serve` process; this process only builds the policy and
    # streams actions to it.
    from chuck_dreamer.runtime.recording import component_name
    from chuck_dreamer.runtime.registry import POLICY_SHORTHANDS
    from chuck_dreamer.runtime.remote import run_policy_client

    target = _policy_target(policy) or str(cfg.runtime.policy.target)
    session_params = {
      "policy": component_name(target, POLICY_SHORTHANDS),
      "duration_s": duration_s,
      "logging": {k: v for k, v in (("dir", log_dir), ("enabled", log)) if v is not None},
    }
    click.echo(f"Attaching to runtime server at {remote} "
               f"(policy={session_params['policy']})")
    summary = run_policy_client(remote, cfg, session_params=session_params)
    click.echo(f"Session finished: {summary}")
    return

  click.echo("Runtime config:")
  click.echo(OmegaConf.to_yaml(cfg.runtime))
  Runtime(cfg).run()


@click.command("serve")
@click.option("--socket", "socket_path", default=None, type=str, metavar="PATH",
              help="Unix socket to listen on (alias for -o runtime.server.socket_path=...).")
@click.option("--backend", default=None, type=str,
              help="Backend: the shorthands 'fake' | 'mujoco' | 'feetech' | 'sim', or any "
                   "import path (alias for -o runtime.backend.target=...).")
@click.option("--viewer/--no-viewer", "viewer", default=None,
              help="Open the MuJoCo 3D viewer (MujocoBackend only). Off by default.")
@click.option("--log-dir", "--rrd-dir", "log_dir", default=None, type=str,
              help="Default recording output directory for sessions "
                   "(alias for -o runtime.logging.dir=...).")
@click.option("--seed", default=None, type=int, help="Random seed (random if omitted)")
@override_option
@click.pass_context
def serve_cmd(ctx, socket_path, backend, viewer, log_dir, seed, overrides):
  """Run the runtime as a persistent server: plant boots once, policy clients
  attach with `main.py run --remote <socket>`. Runs until Ctrl-C; only then is
  the backend disconnected (and torque dropped)."""
  from chuck_dreamer.runtime.server import RuntimeServer

  cfg = load_config(
    ctx.obj["config_path"],
    overrides=overrides,
    aliases={
      "seed":                       seed,
      "runtime.backend.target":     _backend_target(backend),
      "runtime.viewer.enabled":     viewer,
      "runtime.logging.dir":        log_dir,
      "runtime.server.socket_path": socket_path,
    },
  )
  click.echo("Runtime server config:")
  click.echo(OmegaConf.to_yaml(cfg.runtime))
  RuntimeServer(cfg).serve()
