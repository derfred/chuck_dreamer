"""Holds the workspace ramp and the trajectory planner to their Lean models.

The tables are written by ``formal/Table.lean`` from the models that
``formal/Workspace.lean`` and ``formal/Trajectory.lean`` prove things about.
The models use exact fractions, so these are samples compared to rounding.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from chuck_dreamer.runtime.control_trajectory import _basis, _coeffs
from chuck_dreamer.runtime.workspace import ConvexPiece, WorkspaceLimiter


def _rows(name: str) -> list[dict]:
  return json.loads((Path(__file__).parent / name).read_text())


def _num(text: str) -> float:
  return float(Fraction(text))


def test_the_ramp_matches_the_model():
  rows = _rows("workspace_table.json")
  assert rows
  for row in rows:
    # One dimension is enough: each wall's normal is +-x, picked so that a unit
    # step along x moves towards it by `move`.
    gap     = np.array([_num(w["gap"]) for w in row["walls"]])
    move    = np.array([_num(w["move"]) for w in row["walls"]])
    piece   = ConvexPiece(np.stack([move, 0 * move, 0 * move], axis=1), gap, np.array([w["open"] for w in row["walls"]]))
    limiter = WorkspaceLimiter(None, None, margin_m=_num(row["margin"]), inset_m=_num(row["inset"]))
    scale   = limiter._scale_for(piece, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert scale == pytest.approx(_num(row["scale"]), rel=1e-12, abs=1e-15), row


def test_the_planner_matches_the_model():
  rows = _rows("trajectory_table.json")
  assert rows
  basis = _basis(0.25)
  for row in rows:
    c = _coeffs(*(np.array([_num(x)]) for x in row["args"]), 1.0)      # T = 1: w = v, z = a
    np.testing.assert_allclose(c[0], [_num(x) for x in row["coeffs"]], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose([c[0] @ b for b in basis], [_num(x) for x in row["at_quarter"]], rtol=1e-12, atol=1e-14)
