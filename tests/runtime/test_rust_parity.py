"""The Rust tip FK against Pinocchio, which the rest of the code still uses.

The rest of the control core is covered by its own Rust tests and by
``test_runtime_golden.py``.
"""

from __future__ import annotations

import math

import chuck_rt
import numpy as np
import pytest

from chuck_dreamer.common import FK_MODEL_PATH
from chuck_dreamer.common.fk import FK

_DQ = np.array([0.02, -0.01, 0.03, 0.0, -0.02])


def test_fk_parity():
  rng = np.random.default_rng(0)
  py  = FK(FK_MODEL_PATH)
  rs  = chuck_rt.ArmFk(FK_MODEL_PATH, _DQ)
  for q in [np.zeros(5), *rng.uniform(-math.pi, math.pi, (500, 5))]:
    np.testing.assert_allclose(rs(q), py(q, _DQ), rtol=0, atol=1e-12)
    np.testing.assert_allclose(rs.jacobian(q), py.jacobian(q, _DQ), rtol=0, atol=1e-12)
    np.testing.assert_allclose(rs.chain(q), py.fk_chain(q, _DQ), rtol=0, atol=1e-12)


def test_fk_reports_a_missing_urdf(tmp_path):
  with pytest.raises(FileNotFoundError):
    chuck_rt.ArmFk(tmp_path / "none.urdf")


def test_a_non_finite_measurement_is_refused():
  """NaN compares as neither inside nor outside, so it must not reach the check."""
  wall    = (np.array([[0.0, 0.0, 1.0]]), np.array([10.0]), [False])
  limiter = chuck_rt.WorkspaceLimiter(chuck_rt.ArmFk(FK_MODEL_PATH), [wall], margin_m=0.05, inset_m=0.0, breach_tol_m=0.0)
  with pytest.raises(ValueError, match="q_meas"):
    limiter.limit(np.full(6, np.nan), np.zeros(6))
