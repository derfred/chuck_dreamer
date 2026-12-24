"""Serves a backend written in Python, such as MuJoCo, to ``chuckd``.

For simulated arms only. The daemon asks for every reading and write over a
socket, and e-stops if an answer takes longer than a second.
"""

from __future__ import annotations

import logging
import math
import os
import socket
import threading
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

from ..backend import RobotBackend
from ..control_state import ControlState
from ..harness import build_component
from . import wire
from .config import placement

logger = logging.getLogger(__name__)


class Provider:
  """The backend, and the sensors that need it, behind a socket."""

  def __init__(self, cfg: DictConfig, backend: RobotBackend, path: Path) -> None:
    where          = placement(cfg)
    self._backend  = backend
    self._path     = path
    self._sensors  = [build_component(cfg, e, backend) for e in where.provider_sensors]
    self._modules  = [build_component(cfg, e, backend) for e in where.provider_modules]
    self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    self.produces: tuple[str, ...] = (
      *(m for s in self._sensors for m in s.produces), *(m for p in self._modules for m in p.emits))

  def start(self) -> None:
    self._backend.start()
    for s in self._sensors:
      s.start()
    self._path.unlink(missing_ok=True)
    old = os.umask(0o177)
    try:
      self._listener.bind(str(self._path))
    finally:
      os.umask(old)
    self._listener.listen()
    threading.Thread(target=self._accept, name="provider", daemon=True).start()

  def stop(self) -> None:
    self._listener.close()
    self._path.unlink(missing_ok=True)
    for s in self._sensors:
      s.stop()
    self._backend.stop()

  def _accept(self) -> None:
    while True:
      try:
        sock, _ = self._listener.accept()
      except OSError:
        return
      # A thread each: a slow render must not delay the control loop's reads,
      # and a renderer stays on the thread that created it.
      threading.Thread(target=self._serve, args=(sock,), name="provider-client", daemon=True).start()

  def _serve(self, sock: socket.socket) -> None:
    with sock:
      try:
        while (request := wire.recv(sock)) is not None:
          try:
            header, arrays = self._answer(request[0])
          except Exception as e:                            # noqa: BLE001
            logger.exception("the backend failed")
            header, arrays = {"error": f"{type(e).__name__}: {e}"}, {}
          wire.send(sock, header, arrays)
      except OSError as e:
        logger.debug("the daemon has gone: %s", e)

  def _answer(self, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    match request["op"]:
      case "read":
        budget = request["budget_s"]
        return _state(self._backend.read_state(math.inf if budget is None else budget)), {}
      case "write":
        self._backend.write_positions(np.asarray(request["q"], dtype=np.float64))
        return {}, {}
      case "sensors":
        arrays: dict[str, np.ndarray] = {}
        for s in self._sensors:
          arrays.update(s.latest() or {})
        for m in self._modules:
          arrays.update(m.process({}, t=0.0))
        return {}, arrays
      case op:
        raise ValueError(f"unknown operation {op!r}")


def _state(s: ControlState) -> dict[str, Any]:
  def vector(v: np.ndarray | None) -> list[float] | None:
    return None if v is None else np.asarray(v, dtype=np.float64).tolist()

  return {
    "q": vector(s.q), "q_age": float(s.q_age), "read_s": float(s.read_s), "faults": int(s.faults),
    "slow_age": float(s.slow_age) if math.isfinite(s.slow_age) else None,
    **{k: vector(getattr(s, k)) for k in ("qd", "load", "volt", "temp", "curr")},
  }
