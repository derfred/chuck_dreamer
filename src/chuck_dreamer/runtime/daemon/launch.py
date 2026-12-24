"""Starting ``chuckd`` from the composed config.

For the real arm (and the fake one) this process turns into the daemon: no
Python is left. A backend written in Python stays here, served to the daemon
by a :class:`~.provider.Provider`, and so does its viewer.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from ..backend import RobotBackend, ViewableBackend
from ..harness import build_backend, run_viewer
from ..recording import EpisodeAware, EpisodeOutput
from .client import Client
from .config import daemon_config, placement, runs_in_python, socket_path

logger = logging.getLogger(__name__)

_EOF_FLAG = "--exit-on-stdin-eof"
_RUST     = Path(__file__).resolve().parents[4] / "rust"


def find_binary(cfg: DictConfig) -> str:
  """``runtime.daemon.binary``, ``$CHUCKD``, a release build in this repo, or ``chuckd`` on the PATH."""
  named = (cfg.runtime.get("daemon") or {}).get("binary") or os.environ.get("CHUCKD")
  if named:
    if not os.access(str(named), os.X_OK):
      raise FileNotFoundError(f"{named} is not an executable chuckd")
    return str(named)
  built = _RUST / "target" / "release" / "chuckd"
  found = str(built) if built.exists() else shutil.which("chuckd")
  if found is None:
    raise FileNotFoundError(f"chuckd is not built: run `cargo build --release -p chuckd` in {_RUST}")
  return found


def _write(path: Path, text: str) -> Path:
  """Write a file only this user can read: it may hold a whole config."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.unlink(missing_ok=True)
  with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
    f.write(text)
  return path


def _answers(socket: Path) -> bool:
  try:
    Client(socket, timeout=2.0).close()
  except ConnectionError:
    return False
  return True


def serve(cfg: DictConfig, *, exit_on_stdin_eof: bool = False) -> None:
  """Be the daemon until told to end by a signal (or the end of stdin)."""
  binary, socket = find_binary(cfg), socket_path(cfg).resolve()
  if _answers(socket):
    raise RuntimeError(f"a daemon already answers on {socket}")
  backend     = build_backend(cfg)
  config_file = socket.with_name(socket.name + ".json")
  flags       = [_EOF_FLAG] if exit_on_stdin_eof else []

  if runs_in_python(backend):
    _serve_with_provider(cfg, backend, binary, socket, config_file, exit_on_stdin_eof)
    return
  where = placement(cfg)
  if where.provider_sensors or where.provider_modules:
    targets = [str(e["target"]) for e in where.provider_sensors + where.provider_modules]
    raise ValueError(f"{targets} need a backend in Python, not {type(backend).__name__}")
  config = daemon_config(cfg, backend, socket=socket, provider_socket=socket)
  _write(config_file, json.dumps(config, allow_nan=False))
  sys.stdout.flush()
  sys.stderr.flush()
  os.execv(binary, [binary, str(config_file), *flags])


def _serve_with_provider(
  cfg: DictConfig, backend: RobotBackend, binary: str, socket: Path, config_file: Path, exit_on_stdin_eof: bool,
) -> None:
  from .provider import Provider

  provider_socket = socket.with_name(socket.name + ".device")
  provider        = Provider(cfg, backend, provider_socket)
  config          = daemon_config(cfg, backend, socket=socket, provider_socket=provider_socket, provided=provider.produces)
  _write(config_file, json.dumps(config, allow_nan=False))

  ending = threading.Event()

  def end_after(wait: Callable[[], Any]) -> None:
    def run() -> None:
      wait()
      ending.set()
    threading.Thread(target=run, daemon=True).start()

  for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, lambda *_: ending.set())
  if exit_on_stdin_eof:
    end_after(sys.stdin.buffer.read)

  if isinstance(backend, EpisodeAware):
    # Policies come and go here, so there is no episode to write files for.
    backend.on_episode_start(EpisodeOutput(enabled=False, format="rerun", dir=Path(), name="", when=datetime.now()))
  provider.start()
  try:
    # It ends when its stdin does, so it cannot outlive its arm. In a session
    # of its own, a Ctrl-C reaches it through us only.
    child = subprocess.Popen([binary, str(config_file), _EOF_FLAG], stdin=subprocess.PIPE, start_new_session=True)
    try:
      end_after(child.wait)
      if bool(cfg.runtime.viewer.enabled) and isinstance(backend, ViewableBackend):
        run_viewer(backend, ending)
      else:
        ending.wait()
    finally:
      assert child.stdin is not None
      child.stdin.close()
      code = child.wait()
  finally:
    provider.stop()
  if code != 0:
    raise RuntimeError(f"chuckd ended with status {code}")


class OwnDaemon:
  """A daemon that lives as long as this process wants it to."""

  def __init__(self, cfg: DictConfig, *, timeout: float = 60.0) -> None:
    self.socket = socket_path(cfg).resolve()
    if _answers(self.socket):
      raise RuntimeError(f"a daemon already answers on {self.socket}; use it with --connect")
    find_binary(cfg)
    config = _write(self.socket.with_name(self.socket.name + ".yaml"), OmegaConf.to_yaml(cfg))
    # In a session of its own, so that a Ctrl-C ends the policy first.
    self._process: subprocess.Popen[Any] = subprocess.Popen(
      [sys.executable, "-m", "chuck_dreamer.runtime.daemon", str(config), _EOF_FLAG],
      stdin=subprocess.PIPE, start_new_session=True)
    deadline = time.monotonic() + timeout
    try:
      while not _answers(self.socket):
        if self._process.poll() is not None:
          raise RuntimeError("the daemon did not start; its error is above")
        if time.monotonic() >= deadline:
          raise TimeoutError(f"the daemon did not come up within {timeout:.0f} s")
        time.sleep(0.05)
    except BaseException:
      self.stop()
      raise

  def stop(self, timeout: float = 20.0) -> None:
    """Bring the arm to rest and end the daemon."""
    assert self._process.stdin is not None
    self._process.stdin.close()
    try:
      self._process.wait(timeout)
    except subprocess.TimeoutExpired:
      logger.error("the daemon (pid %d) does not end; it is left running", self._process.pid)
