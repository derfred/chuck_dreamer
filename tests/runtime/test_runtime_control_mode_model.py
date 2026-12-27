"""Holds :mod:`chuck_dreamer.runtime.control_mode` to its Lean model.

``control_mode_table.json`` is written by ``formal/Table.lean`` from the model
that ``formal/ControlMode.lean`` proves things about: every call, from every
kind of state. Each call depends only on the state it starts in, so agreeing on
every single step means agreeing on every sequence of them.

If a deliberate change to the machine fails here, change the model, re-check
the proofs and regenerate the table (commands in ``ControlMode.lean``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chuck_dreamer.runtime.control_mode import _TRANSITIONS, ControlMode, ControlModeMachine, EstopLatch, InvalidTransition

ROWS = json.loads((Path(__file__).parent / "control_mode_table.json").read_text())

# Each call, and what it should return given the state (before, after) it.
CALLS = {
  "latch_estop":   (lambda m: m.latch_estop("new", "q"),            lambda b, a: b["mode"] != "estop"),
  "update_latch":  (lambda m: m.update_latch(lambda old: old + "+"), lambda b, a: None),
  "request_brake": (lambda m: m.request_brake(),                    lambda b, a: ControlMode(a["mode"])),
  "braked":        (lambda m: m.braked(),                           lambda b, a: ControlMode(a["mode"])),
  "release 2":     (lambda m: m.release(2),                         lambda b, a: ControlMode(a["mode"])),
  "release 1":     (lambda m: m.release(1),                         lambda b, a: ControlMode(a["mode"])),
  "take":          (lambda m: m.take(),                             lambda b, a: (ControlMode(b["mode"]), b["entered"])),
}


def _machine(state: dict) -> ControlModeMachine:
  m          = ControlModeMachine(ControlMode(state["mode"]))
  m._latch   = None if state["latch"] is None else EstopLatch(*state["latch"])
  m._entered = state["entered"]
  m._stop_id = state["stop_id"]
  return m


def _state(m: ControlModeMachine) -> dict:
  latch = None if m._latch is None else [m._latch.reason, m._latch.payload]
  return {"mode": m._mode.value, "latch": latch, "entered": m._entered, "stop_id": m._stop_id}


def test_the_table_covers_every_call_from_every_mode():
  assert {(r["op"], r["before"]["mode"]) for r in ROWS} == {(op, mode.value) for op in CALLS for mode in _TRANSITIONS}


@pytest.mark.parametrize("row", ROWS, ids=lambda r: f"{r['op']}-{r['before']['mode']}")
def test_the_machine_does_what_the_model_does(row):
  m              = _machine(row["before"])
  call, returned = CALLS[row["op"]]
  if row["raises"] is not None:
    with pytest.raises(InvalidTransition, match=row["raises"]):
      call(m)
  else:
    assert call(m) == returned(row["before"], row["after"])
  assert _state(m) == row["after"]
