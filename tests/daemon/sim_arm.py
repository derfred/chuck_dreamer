"""Runs the simulated SO-101 (``chuck_dreamer.sim_arm``) for tests."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .chuckd import ROOT


class SimArm:
  """A simulated arm in a process of its own, and what can happen to an arm."""

  def __init__(self, directory: Path, start: Sequence[float], jaw: tuple[float, float]) -> None:
    self.port        = directory / "so101"
    self.calibration = directory / "calibration.json"
    numbers = lambda flag, values: [flag, *(repr(float(v)) for v in values)]     # noqa: E731
    self._run(["-m", "chuck_dreamer.sim_arm", "--port", str(self.port),
               "--calibration", str(self.calibration), *numbers("--start", start), *numbers("--jaw", jaw)])

  def _run(self, args: list[str]) -> None:
    self._process = subprocess.Popen(
      [sys.executable, *args, "--control"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    self._answer()                   # it is there

  def _answer(self) -> dict[str, Any]:
    assert self._process.stdout is not None
    line = self._process.stdout.readline()
    assert line, "the simulated arm has ended"
    return dict(json.loads(line))

  def _ask(self, op: str, **args: Any) -> dict[str, Any]:
    assert self._process.stdin is not None
    self._process.stdin.write(json.dumps({"op": op, **args}) + "\n")
    self._process.stdin.flush()
    return self._answer()

  def config(self) -> dict[str, Any]:
    """For the daemon's table ``arm``."""
    return {"driver": "feetech", "feetech": {"port": str(self.port), "calibration": str(self.calibration)}}

  def state(self) -> dict[str, Any]:
    """Where the arm is now, rad, the torque of its servos, and how often one let go."""
    return self._ask("state")

  def trace(self, since: float = 0.0) -> dict[str, Any]:
    """Where it really was, whenever its bus was used."""
    return self._ask("trace", since=since)

  def register(self, name: str) -> list[int]:
    return list(self._ask("register", name=name)["values"])

  def set_register(self, name: str, joint: int, value: int) -> None:
    self._ask("set_register", name=name, joint=joint, value=value)

  def push(self, q: Sequence[float]) -> None:
    """Move it by force."""
    self._ask("push", q=[float(x) for x in q])

  def health(self, *, temperature: float = 30.0, voltage: float = 12.0) -> None:
    self._ask("health", temperature=temperature, voltage=voltage)

  def noise(self, *, lost: float = 0.0, garbled: float = 0.0, late: float = 0.0) -> None:
    """Fractions of the servos' answers that go wrong."""
    self._ask("noise", lost=lost, garbled=garbled, late=late)

  def power(self, on: bool) -> None:
    self._ask("power", on=on)

  def plug(self, in_: bool) -> None:
    self._ask("plug", in_=in_)

  def close(self) -> None:
    assert self._process.stdin is not None and self._process.stdout is not None
    self._process.stdin.close()
    self._process.wait(timeout=10)
    self._process.stdout.close()


class SimRobot(SimArm):
  """The one of ``main.py simulate``: an arm with weight, a table and a camera."""

  def __init__(self, directory: Path, start: Sequence[float], jaw: tuple[float, float], *options: str) -> None:
    self.directory   = directory
    self.port        = directory / "port"
    self.calibration = directory / "calibration.json"
    self.camera      = directory / "camera"
    joined = lambda values: ",".join(repr(float(v)) for v in values)             # noqa: E731
    self._run(["main.py", "simulate", "--dir", str(directory), "--start", joined(start), "--jaw", joined(jaw), *options])

  def world(self) -> dict[str, Any]:
    """Where the tip and the object really are, in the world, m."""
    return self._ask("world")
