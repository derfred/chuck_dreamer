"""Holds ``CommandGate`` to ``formal/CommandGate.lean``, and checks what the model leaves out."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from chuck_dreamer.runtime.command_gate import CommandGate

_N = 6


def _gate(lim=1.0, v_max=1.0, n=_N):
  return CommandGate(np.full(n, -lim), np.full(n, lim), np.full(n, v_max))


def test_the_gate_matches_the_model():
  rows = json.loads((Path(__file__).parent / "command_gate_table.json").read_text())
  assert rows

  def vec(x):
    return np.array([float(Fraction(x))])

  for row in rows:
    wall = float(Fraction(row["wall"]))
    want = np.array([np.nan]) if row["want"] is None else vec(row["want"])
    sent = _gate(n=1).admit(want, last=vec(row["last"]), meas=vec(row["meas"]), dt=float(Fraction(row["reach"])),
                            acceptable=lambda q: bool(q[0] <= wall))
    assert (sent is None) == (row["sent"] is None), row
    if sent is not None:
      assert sent[0] == vec(row["sent"])[0], row


def test_the_guarantees_hold_for_arbitrary_input():
  # Floating point, several joints and extreme values, which the model has not.
  rng  = np.random.default_rng(0)
  gate = _gate()
  last = np.zeros(_N)
  for _ in range(5000):
    meas = np.clip(last + rng.normal(0, 0.2, _N), -1.2, 1.2)
    want = rng.choice([rng.normal(0, 1, _N), rng.normal(0, 1e200, _N), last])
    dt   = rng.choice([0.0, 0.005, 0.05])
    out  = gate.admit(want, last=last, meas=meas, dt=dt, acceptable=lambda q: True)
    assert out is not None
    assert np.all(np.abs(out) <= 1.0)
    assert np.all(out <= np.maximum(last, meas) + dt + 1e-12)
    assert np.all(out >= np.minimum(last, meas) - dt - 1e-12)
    last = out


@pytest.mark.parametrize("bad", [
  np.full(_N, np.nan), np.array([0.0] * 5 + [np.inf]), np.zeros(5), np.zeros((1, _N)),
])
def test_a_malformed_command_or_measurement_is_refused(bad):
  gate, ok = _gate(), np.zeros(_N)
  assert gate.admit(bad, last=ok, meas=ok, dt=0.01, acceptable=lambda q: True) is None
  assert gate.admit(ok, last=ok, meas=bad, dt=0.01, acceptable=lambda q: True) is None


@pytest.mark.parametrize("lower, upper, v_max", [
  ([0.0], [0.0, 1.0], [1.0]), ([1.0], [0.0], [1.0]), ([np.nan], [1.0], [1.0]), ([0.0], [1.0], [np.inf]), ([0.0], [1.0], [-1.0]),
])
def test_unusable_limits_are_rejected_at_construction(lower, upper, v_max):
  with pytest.raises(ValueError):
    CommandGate(np.array(lower), np.array(upper), np.array(v_max))
