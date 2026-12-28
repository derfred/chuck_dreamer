"""Where a policy's metrics and messages go when they cannot go into a recording."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from chuck_dreamer.daemon import DaemonError, SessionEnded
from chuck_dreamer.policies.journal import MAX_LINES, Journal


class Arm:
  def __init__(self, recording="x", error=None):
    self.recording, self.error, self.sent = recording, error, []

  def record(self, obs, metrics, lines):
    if self.error is not None:
      raise self.error
    self.sent.append((obs, metrics, lines))


OBS = SimpleNamespace(id=1)


def test_nothing_is_sent_when_nobody_records():
  arm = Arm(recording=None)
  with Journal(arm) as journal:
    assert journal not in logging.getLogger().handlers
    journal.send(OBS, {"x": 1})
  assert arm.sent == []


def test_messages_go_with_the_next_observation_and_the_last_ones_at_the_end():
  arm = Arm()
  log = logging.getLogger("somebody")
  with Journal(arm) as journal:
    log.error("before the first")
    journal.send(OBS, {})
    journal.send(OBS, {})              # nothing to say, nothing sent
    log.error("at the end")
  assert [[line["text"] for line in lines] for _, _, lines in arm.sent] == [["somebody: before the first"], ["somebody: at the end"]]
  assert journal not in logging.getLogger().handlers


def test_a_flood_of_messages_loses_the_oldest():
  arm = Arm()
  with Journal(arm) as journal:
    for n in range(MAX_LINES + 5):
      logging.getLogger("flood").error("%d", n)
    journal.send(OBS, {})
  ((_, _, lines),) = arm.sent
  assert len(lines) == MAX_LINES and lines[0]["text"] == "flood: 5"


def test_a_refusal_is_a_warning_but_the_end_of_the_session_is_the_end(caplog):
  with Journal(Arm(error=DaemonError("bad_request", "too much"))) as journal:
    journal.send(OBS, {"x": 1})
    journal.send(OBS, {"x": 1})
  assert caplog.text.count("too much") == 1
  with pytest.raises(SessionEnded):
    with Journal(Arm(error=SessionEnded("session_ended", "e-stop"))) as journal:
      journal.send(OBS, {"x": 1})
