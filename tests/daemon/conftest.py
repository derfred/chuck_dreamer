"""A real ``chuckd`` with the fake arm, on a socket of its own."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterator

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def chuckd() -> Path:
  """The daemon, built from the sources as they are now."""
  if shutil.which("cargo") is None:
    pytest.skip("needs cargo to build chuckd")
  subprocess.run(["cargo", "build", "--quiet", "--locked", "--bin", "chuckd"], cwd=ROOT / "rust", check=True)
  return ROOT / "rust/target/debug/chuckd"


@pytest.fixture
def start(chuckd: Path) -> Iterator[Callable[..., tuple[Path, subprocess.Popen]]]:
  """Start a daemon; keyword arguments replace text in its config."""
  processes = []
  # Not tmp_path: a socket's path may only have about 100 characters.
  with tempfile.TemporaryDirectory(prefix="chuckd-") as tmp:
    def run(replace: dict[str, str] | None = None) -> tuple[Path, subprocess.Popen]:
      sock   = Path(tmp) / "sock"
      text   = (ROOT / "configs/daemon/fake.toml").read_text()
      wanted = {
        '"/tmp/chuckd.sock"': f'"{sock}"',
        '"../../assets':      f'"{ROOT}/assets',
        **(replace or {}),
      }
      for old, new in wanted.items():
        assert old in text
        text = text.replace(old, new)
      config = Path(tmp) / "config.toml"
      config.write_text(text)
      process = subprocess.Popen([str(chuckd), str(config)])
      processes.append(process)
      deadline = time.monotonic() + 10
      while not sock.exists():
        assert process.poll() is None, "chuckd ended"
        assert time.monotonic() < deadline, "chuckd does not get ready"
        time.sleep(0.01)
      return sock, process

    yield run
    for process in processes:
      process.terminate()
      process.wait(timeout=10)


@pytest.fixture
def sock(start) -> Path:
  return start()[0]
