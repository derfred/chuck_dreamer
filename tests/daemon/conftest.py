"""A real ``chuckd`` with the fake arm, on a socket of its own."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from .chuckd import Chuckd, build


@pytest.fixture(scope="session")
def binary() -> Path:
  return build()


@pytest.fixture
def start(binary: Path) -> Iterator[Callable[..., Chuckd]]:
  """Start a daemon; keyword arguments are tables of its config, over the example's."""
  daemons: list[Chuckd] = []
  # Not tmp_path: a socket's path may only have about 100 characters.
  with tempfile.TemporaryDirectory(prefix="chuckd-") as tmp:
    def run(**overrides) -> Chuckd:
      directory = Path(tmp) / str(len(daemons))
      directory.mkdir()
      daemons.append(Chuckd(binary, directory, overrides))
      return daemons[-1].start()

    yield run
    for daemon in daemons:
      if daemon.running:
        daemon.stop()


@pytest.fixture
def sock(start) -> Path:
  return start().sock
