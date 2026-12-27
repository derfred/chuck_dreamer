"""What ``chuckd`` runs for its driver ``mujoco``: ``main.py simulate``, in a
directory of its own, until its stdin is closed."""

from __future__ import annotations

import sys
import tempfile

from ..common.headless import draw_without_a_display


def main() -> None:
  draw_without_a_display()
  from .cli import simulate_cmd

  with tempfile.TemporaryDirectory(prefix="chuck-sim-") as directory:
    simulate_cmd(["--dir", directory, "--control", *sys.argv[1:]], prog_name="python -m chuck_dreamer.sim_robot")


if __name__ == "__main__":
  main()
