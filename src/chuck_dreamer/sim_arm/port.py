"""The servos' serial port, as a pseudo-terminal under a name of its own."""

from __future__ import annotations

import errno
import os
import select
import time
import tty
from pathlib import Path

import numpy as np

from ..runtime.sim_so101 import BusTiming, RealClock
from .servos import Servos, take_packet


# Longer than a driver waits, as when the computer has other things to do.
LATE_S = 0.015


class SerialPort:
  """Serves the servos to whoever opens ``path``, at the speed of a real bus."""

  def __init__(self, path: Path, servos: Servos, timing: BusTiming, seed: int | None = None) -> None:
    self.path    = path
    self.servos  = servos
    self.timing  = timing
    self.powered = True          # without power the port is there, but nobody answers
    self.lost    = 0.0           # fraction of the answers that do not arrive
    self.garbled = 0.0           # fraction of the answers with a wrong bit
    self.late    = 0.0           # fraction of the answers held up for LATE_S
    self._rng    = np.random.default_rng(seed)
    self._clock  = RealClock()
    self._buffer = bytearray()
    self._master: int | None = None
    self._name   = ""
    self._used   = False
    self.plug_in()

  def plug_in(self) -> None:
    if self._master is not None:
      return
    self._master, slave = os.openpty()
    self._used = False
    self._buffer.clear()
    tty.setraw(slave)
    self._name = os.ttyname(slave)
    os.close(slave)
    # In one step, so that the path always leads somewhere.
    new = self.path.with_name(self.path.name + ".new")
    new.unlink(missing_ok=True)
    new.symlink_to(self._name)
    new.replace(self.path)

  def unplug(self) -> None:
    if self._master is not None:
      # Unless another arm has been plugged in under the same name.
      if self.path.is_symlink() and os.readlink(self.path) == self._name:
        self.path.unlink()
      os.close(self._master)
      self._master = None

  def serve(self, timeout: float, also: int | None = None) -> bool:
    """Answer what arrives within ``timeout``. Returns early, with ``True``,
    when the file descriptor ``also`` has something to read."""
    fds = [fd for fd in (self._master, also) if fd is not None]
    if not fds:
      time.sleep(timeout)
      return False
    ready = select.select(fds, [], [], timeout)[0]
    if self._master in ready:
      self._receive()
    return also in ready

  def _receive(self) -> None:
    assert self._master is not None
    t = self._clock.now()
    try:
      self._buffer += os.read(self._master, 4096)
      self._used = True
    except OSError as e:
      if e.errno != errno.EIO:
        raise
      # Nobody has the port open. If somebody had, they may have claimed it for
      # themselves, which only a new terminal forgets.
      if self._used:
        os.close(self._master)
        self._master = None
        self.plug_in()
      else:
        time.sleep(0.002)
      return
    while (packet := take_packet(self._buffer)) is not None:
      self._answer(*packet, t)

  def _answer(self, servo: int, instruction: int, params: bytes, t: float) -> None:
    if not self.powered:
      return
    # Servos act when the instruction reaches them, not when it is sent.
    arrived = t + self.timing.usb_latency_s / 2 + self.timing.wire_s(len(params) + 6)
    self._clock.sleep_until(arrived)
    data = self.servos.answer(servo, instruction, params, arrived)
    if not data or self._rng.random() < self.lost:
      return
    if self._rng.random() < self.garbled:
      data = data[:-1] + bytes([data[-1] ^ 1])
    if self._rng.random() < self.late:
      self._clock.sleep_until(self._clock.now() + LATE_S)
    late = self._rng.exponential(self.timing.jitter_s) if self.timing.jitter_s else 0.0
    self._clock.sleep_until(arrived + self.timing.wire_s(len(data)) + self.timing.usb_latency_s / 2 + late)
    assert self._master is not None
    try:
      os.write(self._master, data)
    except OSError as e:
      if e.errno != errno.EIO:                           # hung up in the meantime
        raise
