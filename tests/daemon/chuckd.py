"""Runs the real ``chuckd`` for tests."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from chuck_dreamer.daemon import Daemon

ROOT    = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "configs/daemon/fake.toml"


def build() -> Path:
  """The binary ``$CHUCKD`` names, or one built from the sources as they are now."""
  if given := os.environ.get("CHUCKD"):
    return Path(given).resolve(strict=True)
  if shutil.which("cargo") is None:
    pytest.skip("needs cargo to build chuckd, or $CHUCKD to name one")
  # Asked for its path, since a cargo setting may move the target directory.
  built = subprocess.run(
    ["cargo", "build", "--quiet", "--locked", "--bin", "chuckd", "--message-format=json"],
    cwd=ROOT / "rust", check=True, stdout=subprocess.PIPE, text=True)
  paths = [json.loads(line).get("executable") for line in built.stdout.splitlines()]
  return Path(next(p for p in paths if p))


def wait_until(condition: Callable[[], Any], what: str, timeout: float = 10.0) -> Any:
  """Poll until ``condition()`` is truthy, and return it."""
  deadline = time.monotonic() + timeout
  while not (value := condition()):
    assert time.monotonic() < deadline, f"timed out after {timeout} s waiting for {what}"
    time.sleep(0.005)
  return value


class Chuckd:
  """One daemon with a config and a socket of its own.

  ``overrides`` are merged into the example config, table by table. The daemon
  refuses keys it does not know, so a misspelt one fails the test.
  """

  def __init__(self, binary: Path, directory: Path, overrides: dict[str, Any] | None = None) -> None:
    self.binary = binary
    self.sock   = directory / "sock"
    self.file   = directory / "config.toml"
    config      = example()
    config["server"]["socket"] = str(self.sock)
    config["arm"]["urdf"]      = str((EXAMPLE.parent / config["arm"]["urdf"]).resolve())
    config["recording"]["dir"] = str(directory / "recordings")
    self.config = _merge(config, overrides or {})
    self.file.write_text(_toml(self.config))
    self.process: subprocess.Popen[bytes] | None = None

  @property
  def running(self) -> bool:
    return self.process is not None and self.process.poll() is None

  def start(self) -> Chuckd:
    assert not self.running
    # Its log goes to our stderr, which pytest shows when a test fails.
    self.process = subprocess.Popen([str(self.binary), str(self.file)])
    wait_until(self._answers, "chuckd to get ready", 60)      # it may start a simulation
    return self

  def _answers(self) -> bool:
    assert self.running, "chuckd ended"
    try:
      self.connect().close()
    except (FileNotFoundError, ConnectionRefusedError):    # no socket yet, or one left by a killed daemon
      return False
    return True

  def connect(self) -> Daemon:
    return Daemon(self.sock)

  def send_signal(self, number: signal.Signals) -> None:
    assert self.process is not None
    self.process.send_signal(number)

  def wait(self, timeout: float = 10.0) -> int:
    assert self.process is not None
    return self.process.wait(timeout)

  def stop(self) -> int:
    """End it in order, and return its exit code."""
    self.send_signal(signal.SIGTERM)
    return self.wait()

  def kill(self) -> None:
    self.send_signal(signal.SIGKILL)
    self.wait()


def example() -> dict[str, Any]:
  return tomllib.loads(EXAMPLE.read_text())


def _merge(into: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
  out = dict(into)
  for key, value in overrides.items():
    old = out.get(key)
    out[key] = _merge(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
  return out


def _toml(table: dict[str, Any], path: str = "") -> str:
  """TOML of plain values: JSON writes strings, finite numbers and lists the same way."""
  own    = [f"{k} = {json.dumps(v, allow_nan=False)}" for k, v in table.items() if not isinstance(v, dict)]
  tables = [_toml(v, f"{path}{k}.") for k, v in table.items() if isinstance(v, dict)]
  return "\n".join(([f"[{path[:-1]}]"] if path else []) + own + tables)
