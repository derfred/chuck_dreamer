"""Fixtures of the end-to-end suite."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from .harness import Rig


def pytest_collection_modifyitems(items):
  """Everything in this directory is marked ``e2e`` (``-m "not e2e"`` leaves it out)."""
  here = Path(__file__).parent
  for item in items:
    if here in item.path.parents:
      item.add_marker(pytest.mark.e2e)


@pytest.fixture
def make_rig(start) -> Iterator[Callable[..., Rig]]:
  """A rig with tables of the daemon's config changed: ``make_rig(server={...})``."""
  rigs: list[Rig] = []

  def make(**overrides) -> Rig:
    rigs.append(Rig(start(**overrides)))
    return rigs[-1]

  yield make
  for rig in rigs:
    rig.close()


@pytest.fixture
def rig(make_rig) -> Rig:
  """A rig as in ``configs/daemon/fake.toml``."""
  return make_rig()
