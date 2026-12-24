"""A connection to ``chuckd``. A policy process needs nothing else::

    with Client(name="my policy") as arm:
      arm.acquire()
      while running:
        obs = arm.observe()                  # the latest of everything
        arm.act(policy(obs), t_obs=t)        # joint positions, rad

The daemon drives the arm at its own rate, within limits a client cannot
change. When the client leaves, dies, or stops acting, the arm brakes and
holds. After an e-stop, ``acquire`` is refused until an operator has released
it (``python main.py arm release``).
"""

from __future__ import annotations

import math
import os
import socket
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..control_mode import ControlMode
from ..control_state import ControlState, FaultFlags
from ..teleop import LeaderState
from . import wire

PROTOCOL = 1


class DaemonError(RuntimeError):
  """The daemon refused a request."""


def default_socket() -> Path:
  """Where the daemon listens unless told otherwise (also: ``CHUCKD_SOCKET``)."""
  if path := os.environ.get("CHUCKD_SOCKET"):
    return Path(path)
  run = os.environ.get("XDG_RUNTIME_DIR")
  return Path(run) / "chuckd.sock" if run else Path(f"/tmp/chuckd-{os.getuid()}.sock")


@dataclass(frozen=True, slots=True)
class Observation:
  mode:    ControlMode
  control: ControlState | None            # None: nothing measured yet
  tip:     np.ndarray | None              # (3,) measured tip, arm frame, metres
  leader:  LeaderState | None
  frames:  dict[str, np.ndarray]          # by modality; a sensor without current data is absent
  ages:    dict[str, float]               # seconds since each frame was taken


class Client:
  """One connection; safe to share between threads, one request at a time."""

  def __init__(self, path: str | Path | None = None, *, name: str = "", timeout: float = 10.0) -> None:
    self.path    = Path(path) if path is not None else default_socket()
    self.name    = name or f"process {os.getpid()}"
    self.session: int | None = None
    self._lock   = threading.Lock()
    self._sock   = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    self._sock.settimeout(timeout)
    try:
      self._sock.connect(str(self.path))
      self.info = self.call("hello")
    except BaseException as e:
      self._sock.close()
      if isinstance(e, (FileNotFoundError, ConnectionRefusedError)):
        raise ConnectionError(f"no daemon on {self.path}: start one with `python main.py daemon`") from None
      raise
    if self.info["protocol"] != PROTOCOL:
      self.close()
      raise DaemonError(f"the daemon speaks protocol {self.info['protocol']}, this client {PROTOCOL}: rebuild chuckd")

  def close(self) -> None:
    """Disconnect. In control, this ends the session: the arm brakes and holds."""
    self._sock.close()

  def __enter__(self) -> Client:
    return self

  def __exit__(self, *_: Any) -> None:
    self.close()

  def call(self, op: str, **fields: Any) -> dict[str, Any]:
    return self._exchange({"op": op, **fields})[0]

  def _exchange(
    self, header: dict[str, Any], arrays: Mapping[str, np.ndarray] | None = None,
  ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with self._lock:
      try:
        wire.send(self._sock, header, arrays)
        reply = wire.recv(self._sock)
      except OSError:
        # The next reply would answer this request.
        self._sock.close()
        raise
    if reply is None:
      raise ConnectionError("the daemon has ended")
    if "error" in reply[0]:
      raise DaemonError(reply[0]["error"])
    return reply

  # -- in control -----------------------------------------------------------

  def acquire(self, *, record: bool = False) -> int:
    """Take control: the arm follows this connection's actions until it ends."""
    self.session = int(self.call("acquire", client=self.name, record=record)["session"])
    return self.session

  def act(self, q: np.ndarray, *, t_obs: float, t_created: float | None = None) -> ControlMode:
    """Send a setpoint (rad) and return the arm's mode; only ``NORMAL`` follows it.

    ``t_obs`` is the policy's own time of the observation it answers: the
    planner looks at the intervals. ``t_created`` is ``time.monotonic()``.
    """
    age   = 0.0 if t_created is None else time.monotonic() - t_created
    reply = self.call("act", q=np.asarray(q, dtype=np.float64).tolist(), t_obs=float(t_obs), age=age)
    return ControlMode(reply["mode"])

  def log(self, kind: str, *, t: float, arrays: Mapping[str, np.ndarray] | None = None, **fields: Any) -> None:
    """Add to the session's recording something that happened at ``time.monotonic() == t``."""
    self._exchange({"op": "log", "kind": kind, "age": time.monotonic() - t, **fields}, arrays)

  def end(self, *, force: bool = False) -> bool:
    """Give up control, returning once the arm is at rest. ``force``: whoever holds it."""
    ended = bool(self.call("end", force=force)["ended"])
    self.session = None
    return ended

  # -- anyone ---------------------------------------------------------------

  def observe(self) -> Observation:
    header, frames = self._exchange({"op": "observe"})
    now     = time.monotonic()
    control = tip = leader = None
    if (c := header["control"]) is not None:
      tip     = np.asarray(c["tip"])
      control = ControlState(
        now=now - c["age"], q=np.asarray(c["q"]), q_age=c["q_age"],
        **{k: None if c[k] is None else np.asarray(c[k]) for k in ("qd", "load", "volt", "temp", "curr")},
        slow_age=math.inf if c["slow_age"] is None else c["slow_age"],
        read_s=c["read_s"], faults=FaultFlags(c["faults"]), tick=c["tick"])
    if (s := header["leader"]) is not None:
      leader = LeaderState(q=np.asarray(s["q"]), now=now - s["age"], age=s["age"], ok=s["ok"])
    return Observation(ControlMode(header["mode"]), control, tip, leader, frames, header["ages"])

  def estop(self, reason: str = "requested") -> dict[str, Any]:
    """Freeze the arm now; it stays frozen until released."""
    return self.call("estop", reason=reason)

  def release(self) -> dict[str, Any]:
    """Clear an e-stop. Refused for the connection in control."""
    return self.call("release")

  def status(self) -> dict[str, Any]:
    return self.call("status")

  def records(self, session: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The next entries of a session's recording; waits a little for some."""
    return self._exchange({"op": "records", "session": session})
