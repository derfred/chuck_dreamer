"""What a policy has to say about itself, on its way to the daemon's recording."""

from __future__ import annotations

import logging
import time
import traceback
from collections import deque
from collections.abc import Mapping
from typing import Any

from ..daemon.client import Arm, Observation, encode_metrics
from ..daemon.protocol import DaemonError, SessionEnded

logger = logging.getLogger(__name__)

# More lines than this between two observations, and the oldest are lost.
MAX_LINES = 200


class Journal(logging.Handler):
  """For one session: metrics about an observation, and whatever is said through
  ``logging`` in the meantime, by any thread, from the level INFO up.

  Trouble with a metric is worth a warning, not the run.
  """

  def __init__(self, arm: Arm) -> None:
    super().__init__(logging.INFO)
    self.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    self._arm = arm
    self._obs: Observation | None = None
    self._lines: deque[tuple[float, str, str]] = deque(maxlen=MAX_LINES)
    self._refused: set[str] = set()

  def __enter__(self) -> Journal:
    if self._arm.recording:
      logging.getLogger().addHandler(self)
    return self

  def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
    logging.getLogger().removeHandler(self)
    # A failure of the policy itself. The others are the daemon's, which knows.
    if isinstance(exc, Exception) and not isinstance(exc, (DaemonError, OSError)):
      self._note("error", "".join(traceback.format_exception(exc)).rstrip())
    try:
      if self._obs is not None:
        self.send(self._obs, {})
    except (DaemonError, OSError):
      pass                             # the session is over; there is nobody left to tell

  def emit(self, record: logging.LogRecord) -> None:
    try:
      self._note(_level(record.levelno), self.format(record))
    except Exception:                  # noqa: BLE001
      self.handleError(record)

  def _note(self, level: str, text: str) -> None:
    self._lines.append((time.monotonic(), level, text))

  def send(self, obs: Observation, metrics: Mapping[str, Any]) -> None:
    """Both, if there is anything and somebody records it."""
    if not self._arm.recording:
      return
    self._obs = obs
    lines = [self._lines.popleft() for _ in range(len(self._lines))]
    if not metrics and not lines:
      return
    try:
      encode_metrics(metrics)
    except (TypeError, ValueError):
      metrics = {name: value for name, value in metrics.items() if self._can_send(name, value)}
    now = time.monotonic()
    try:
      self._arm.record(obs, metrics, [{"level": level, "text": text, "age_s": now - at} for at, level, text in lines])
    except SessionEnded:
      raise
    except DaemonError as e:
      self._refuse("this", e)

  def _can_send(self, name: str, value: Any) -> bool:
    try:
      encode_metrics({name: value})
      return True
    except (TypeError, ValueError) as e:
      self._refuse(name, e)
      return False

  def _refuse(self, name: str, why: Exception) -> None:
    if name not in self._refused:
      self._refused.add(name)
      logger.warning("cannot record %s: %s", name, why)


def _level(number: int) -> str:
  return "error" if number >= logging.ERROR else "warn" if number >= logging.WARNING else "info"
