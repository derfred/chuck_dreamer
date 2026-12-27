"""Rendering on a computer without a display."""

import os
import platform


def draw_without_a_display() -> None:
  """Have MuJoCo draw with EGL if there is no screen. Call it before the first ``import mujoco``."""
  if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
