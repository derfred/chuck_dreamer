"""Fixtures of the end-to-end suite."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from ..chuckd import example
from ..sim_arm import SimArm
from .harness import Rig


def pytest_collection_modifyitems(items):
  """Everything in this directory is marked ``e2e`` (``-m "not e2e"`` leaves it out)."""
  here = Path(__file__).parent
  for item in items:
    if here in item.path.parents:
      item.add_marker(pytest.mark.e2e)


@pytest.fixture(params=["fake", "servos"])
def driver(request) -> str:
  """Every test runs with both arms: one that lands on every command, and
  simulated servos at the end of a serial line."""
  return request.param


@pytest.fixture
def make_rig(start, driver, tmp_path) -> Iterator[Callable[..., Rig]]:
  """A rig whose arm is at first in the pose ``at``, or else at home. Keyword
  arguments are tables of the daemon's config: ``make_rig(server={...})``.
  ``prepare`` gets the simulated servos before the daemon does."""
  rigs: list[Rig] = []
  arms: list[SimArm] = []

  def make(at=None, prepare: Callable[[SimArm], Any] | None = None,
           arm: dict[str, Any] | None = None, **overrides) -> Rig:
    table = example()["arm"]
    pose  = [float(x) for x in (table["home"] if at is None else at)]
    sim   = None
    if driver == "servos":
      directory = tmp_path / str(len(arms))
      directory.mkdir()
      sim   = SimArm(directory, pose, (table["lower"][-1], table["upper"][-1]))
      arms.append(sim)
      if prepare is not None:
        prepare(sim)
      given = sim.config()
      given["feetech"].update((arm or {}).get("feetech", {}))
    else:
      given = {"fake_start": pose}
    rigs.append(Rig(start(arm={**(arm or {}), **given}, **overrides), sim))
    return rigs[-1]

  yield make
  try:
    for rig in rigs:
      rig.close()
  finally:
    for sim in arms:
      sim.close()


@pytest.fixture
def rig(make_rig) -> Rig:
  """A rig as in ``configs/daemon/fake.toml``, but for the arm."""
  return make_rig()
