"""Replays histories of ``formal/ControlLoop.lean`` on the real ``ControlLoop._tick``.

``formal/Table.lean`` writes pseudo-random histories, with other threads acting
between the phases of a tick, and the model's state after each tick. The
planner, limiter and backend are stand-ins that do what the history says; the
theorems hold whatever those do.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.policy import Action
from chuck_dreamer.runtime import control_loop
from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.control_mode import InvalidTransition
from chuck_dreamer.runtime.telemetry import TelemetryQueue

_HISTORIES   = json.loads((Path(__file__).parent / "control_loop_table.json").read_text())
_COAST_TICKS = 3
_Q           = np.zeros(1)


class _Trajectory:
  """The model's ``Traj``."""

  def __init__(self, rig, kind="hold", left=0):
    self.rig, self.kind, self.left, self.expired = rig, kind, left, False

  @property
  def stationary(self):
    return self.kind == "hold"

  def stop(self, q=None):
    return _Trajectory(self.rig)

  def brake(self, q=None):
    if self.kind == "hold" or (self.kind == "coast" and self.expired):
      return _Trajectory(self.rig)
    return _Trajectory(self.rig, "coast", _COAST_TICKS)

  def update(self, action, state, q_ref_actual=None):
    self.rig.followed.append(action.seq)
    return _Trajectory(self.rig, "segment", self.rig.step["left"])

  def tick(self, dt):
    self.rig.others("planned")
    if self.kind != "hold":
      if self.left == 0:
        self.expired = True
        return None
      self.left -= 1
    return _Q, _Q, _Q


class _Rig(FakeBackend):
  def __init__(self, monkeypatch):
    super().__init__(1)
    self.clock, self.followed, self.moves = 0, [], 0
    monkeypatch.setattr(control_loop, "time", SimpleNamespace(monotonic=lambda: self.clock, time=lambda: 0.0))
    self.channel = ControlChannel()
    self.loop    = control_loop.ControlLoop(OmegaConf.create({
      "policy_rate_hz": 10,
      "control_loop": {"rate_hz": 50, "safety": {"max_velocity": 1.0, "max_acceleration": 1.0}},
    }), self, self.channel, TelemetryQueue())
    self.modes   = self.loop._modes
    self.state   = control_loop._TickState(trajectory=_Trajectory(self), q_cmd=_Q, last_time=0.0)

    take, limit = self.modes.take, self.loop._safety_limit

    def take_then_others():
      taken = take()
      self.others("taken")
      return taken

    def limit_or_refuse(*args):
      if self.step["outcome"] != "refused":
        return limit(*args)
      self.loop._latch_estop("refused")
      return None, {}

    monkeypatch.setattr(self.modes, "take", take_then_others)
    monkeypatch.setattr(self.loop, "_safety_limit", limit_or_refuse)

  def write_positions(self, q):
    if self.step["outcome"] == "failed":
      raise OSError("bus")
    self.moves += self.state.trajectory.kind != "hold"

  def others(self, phase):
    """What the other threads do at this point of the tick; once."""
    for name, *args in self.step.pop(phase, ()):
      if name == "tock":
        self.clock += 1
      elif name == "estop":
        self.modes.latch_estop("")
      elif name == "brake":
        self.modes.request_brake()
      elif name == "publish":
        seq, created, usable = args
        self.channel.publish(Action(SimpleNamespace(t=0.0), q=_Q if usable else _Q * np.nan, seq=seq, t_created=created))
      else:
        try:
          self.modes.release(*args)
        except InvalidTransition:
          pass

  def tick(self, step):
    self.step = dict(step)
    self.others("before")
    try:
      self.loop._tick(self.state)
    except OSError as exc:
      self.loop._on_tick_error(self.state, exc)

  def observed(self):
    mode, _, stop_id = self.modes.snapshot()
    traj             = self.state.trajectory
    return {"mode": mode.value, "entered": self.modes._entered, "stop_id": stop_id,
            "traj": [traj.kind, traj.left], "followed": self.followed, "moves": self.moves}


@pytest.mark.parametrize("n", range(len(_HISTORIES)))
def test_the_loop_matches_the_model(n, monkeypatch):
  rig = _Rig(monkeypatch)
  for i, step in enumerate(_HISTORIES[n]):
    rig.tick(step)
    assert rig.observed() == step["after"], f"tick {i}: {step}"


def test_the_histories_reach_what_matters():
  ticks = [t for h in _HISTORIES for t in h]
  assert {t["after"]["mode"] for t in ticks} == {"normal", "braking", "braked", "estop"}
  assert {t["after"]["traj"][0] for t in ticks} == {"hold", "segment", "coast"}
  assert sum(len(h[-1]["after"]["followed"]) for h in _HISTORIES) > 50
