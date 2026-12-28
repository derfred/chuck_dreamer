"""The scene's camera, in a process of its own: drawing an image can take longer
than the arm's driver waits for an answer."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..sim_camera import SimCamera


class CameraProcess:
  """Draws the scene as :meth:`show` last had it, ``fps`` times a second."""

  def __init__(self, model: Any, device: Path, width: int, height: int, fps: float) -> None:
    spawn       = multiprocessing.get_context("spawn")       # OpenGL does not survive a fork
    self._state = spawn.Array("d", 1 + model.nq)             # when, on time.monotonic, and qpos
    self._process = spawn.Process(
      target=_film, args=(model, self._state, str(device), width, height, fps, os.getpid()), daemon=True)
    device.unlink(missing_ok=True)
    self._process.start()
    while not device.exists():
      if not self._process.is_alive():
        raise RuntimeError("the simulated camera did not start")
      time.sleep(0.01)

  def show(self, t: float, qpos: np.ndarray) -> None:
    with self._state.get_lock():
      self._state[:] = [t, *qpos]

  @property
  def running(self) -> bool:
    return self._process.is_alive()

  def close(self) -> None:
    self._process.terminate()
    self._process.join()


def _film(model: Any, state: Any, device: str, width: int, height: int, fps: float, parent: int) -> None:
  import mujoco

  signal.signal(signal.SIGINT, signal.SIG_IGN)               # the parent ends us
  data     = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height, width)
  # The first image takes longest. Only then is the camera there.
  mujoco.mj_forward(model, data)
  renderer.update_scene(data, camera="main_camera")
  renderer.render()
  camera   = SimCamera(device)
  due      = time.monotonic()
  while os.getppid() == parent:
    with state.get_lock():
      t, *qpos = state[:]
    if t:
      data.qpos[:] = qpos
      mujoco.mj_forward(model, data)
      renderer.update_scene(data, camera="main_camera")
      camera.send(renderer.render(), t)
    due = max(due + 1 / fps, time.monotonic())
    time.sleep(max(0.0, due - time.monotonic()))
