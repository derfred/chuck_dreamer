"""``main.py simulate``: an arm, a table and a camera for ``chuckd``, in MuJoCo."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import click

from ..cli import config_args, override_option
from ..config import load_config

# The rest pose of configs/daemon/mujoco.toml, folded.
FOLDED = "0,-1.57,1.57,0,0,0"
DRAW_S = 1 / 30


@click.command("simulate")
@click.option("--dir", "directory", type=click.Path(path_type=Path, file_okay=False), default=Path("/tmp/chuck-sim"),
              show_default=True, help="Where to put port, camera, calibration.json and table.json, for the daemon's config.")
@click.option("--start", default=FOLDED, show_default=True, help="Pose the arm is in at first, rad, as the real arm has it.")
@click.option("--jaw", default="-0.174,1.75", show_default=True, help="The jaw's bounds in the daemon's config, rad.")
@click.option("--size", default="640x480", show_default=True, metavar="WxH", help="Of the camera's images.")
@click.option("--fps", default=30.0, show_default=True, help="Of the camera; 0 for none.")
@click.option("--viewer", is_flag=True, help="Show the scene in a window.")
@click.option("--control", is_flag=True, hidden=True)
@override_option
@click.pass_context
def simulate_cmd(ctx, directory, start, jaw, size, fps, viewer, control, overrides):
  """Simulate the robot alone, for a daemon with the drivers `feetech` and `socket`.

  With configs/daemon/mujoco.toml the daemon does this by itself.

  The scene is one of the training scenes (`env`, `seed`)."""
  from ..sim.scene_builder import SceneBuilder
  from ..sim.scene_generator import SceneGenerator
  from ..sim_arm.__main__ import run
  from ..sim_arm.port import BusTiming, SerialPort
  from ..sim_arm.servos import Calibration, Servos
  from .arm import ARM_IN_BASE, MujocoArm
  from .camera import CameraProcess

  numbers       = lambda text: [float(x) for x in text.split(",")]    # noqa: E731
  width, height = (int(n) for n in size.split("x"))
  scene = SceneGenerator(load_config(**config_args(ctx), overrides=overrides)).sample()
  model = SceneBuilder().build(scene, render_size=(height, width))

  directory.mkdir(parents=True, exist_ok=True)
  calibrated = directory / "calibration.json"
  if not calibrated.exists():
    Calibration.write_example(calibrated)
  shut, opened = numbers(jaw)
  calibration  = Calibration.load(calibrated, (shut, opened))
  # World coordinates are those of the table.
  origin = model.body("Base").pos + ARM_IN_BASE
  (directory / "table.json").write_text(json.dumps({"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": origin.tolist()}))

  # The camera first: it takes a while, and the physics would stand still.
  camera = CameraProcess(model, directory / "camera", width, height, fps) if fps > 0 else None
  arm    = MujocoArm(scene, model, calibration, numbers(start))
  window = _window(model) if viewer else None
  drawn  = 0.0

  def tick() -> None:
    nonlocal drawn
    arm.advance(time.monotonic())
    if arm.t < drawn + DRAW_S:
      return
    drawn = arm.t
    if camera is not None:
      if not camera.running:
        raise click.ClickException("the camera has ended")
      camera.show(arm.t, arm.data.qpos)
    if window is not None:
      window(arm.data.qpos)

  def world() -> dict[str, Any]:
    return {"tip": arm.data.site("ee_tip").xpos.tolist(), "target": arm.data.body("target_object").xpos.tolist()}

  port = SerialPort(directory / "port", Servos(calibration, arm=arm), BusTiming())
  try:
    run(port, {"directory": str(directory)}, control=control, tick=tick, more={"world": world})
  finally:
    if camera is not None:
      camera.close()


def _window(model: Any) -> Any:
  """A viewer with a copy of the scene, so that it cannot hold up the physics."""
  import mujoco
  import mujoco.viewer

  data   = mujoco.MjData(model)
  window = mujoco.viewer.launch_passive(model, data)

  def show(qpos: Any) -> None:
    if not window.is_running():
      raise KeyboardInterrupt        # closed
    with window.lock():
      data.qpos[:] = qpos
      mujoco.mj_forward(model, data)
    window.sync()
  return show
