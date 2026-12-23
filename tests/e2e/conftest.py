"""Fixtures of the end-to-end suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from .harness import runtime_threads


def pytest_collection_modifyitems(items):
  """Everything in this directory carries the ``e2e`` marker (``-m "not e2e"`` skips it)."""
  here = Path(__file__).parent
  for item in items:
    if here in item.path.parents:
      item.add_marker(pytest.mark.e2e)


@pytest.fixture(autouse=True)
def _no_thread_outlives_a_test():
  """A runtime that shut down (or refused to start) leaves no thread behind."""
  yield
  assert runtime_threads() == []
