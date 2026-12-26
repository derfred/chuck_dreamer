"""The arm of a MuJoCo scene as six servos: goals and positions in encoder counts."""

from __future__ import annotations

import time
from typing import Any

import mujoco  # type: ignore[import-untyped]
import numpy as np

from ..sim.scene_config import SceneConfig
from ..sim_arm.servos import Calibration

# The model's lift and elbow are zero with the arm folded, those of the real arm
# (and of its URDF) with the arm stretched out. The model's pan goes the other
# way round. ``q_model = SIGN * q + OFFSET``.
SIGN   = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
OFFSET = np.array([0.0, -np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0])

#: Origin of the URDF's arm frame in the model's base, m. The axes are those of
#: the world. The two models then have the tip within 1.5 mm of each other.
ARM_IN_BASE = np.array([0.0064, 0.0, 0.0024])

# Physics that is further behind than this has been held up, and does not catch up.
_LATE_S = 0.25


class MujocoArm:
  """What ``Servos`` drives. Physics runs along with ``time.monotonic``, whenever
  somebody looks: call :meth:`advance` often. Until the servos get torque for the
  first time, everything stands still, as if somebody held the arm."""

  def __init__(self, scene: SceneConfig, model: Any, calibration: Calibration, start: Any) -> None:
    self.model, self.data = model, mujoco.MjData(model)
    self.t            = time.monotonic()
    self._begun       = False
    self._calibration = calibration
    joints     = [model.joint(name) for name in scene.joint_names]
    self._qpos = np.array([j.qposadr[0] for j in joints])
    self._dof  = np.array([j.dofadr[0] for j in joints])
    self._act  = np.array([model.actuator(name).id for name in scene.actuator_names])
    self._gain = model.actuator_gainprm[self._act].copy(), model.actuator_biasprm[self._act].copy()
    self._force = model.actuator_forcerange[self._act, 1].copy()
    self.place(calibration.to_counts(start))

  def _radians(self) -> np.ndarray:
    return np.asarray((self.data.qpos[self._qpos] - OFFSET) * SIGN)

  def sample(self, t: float) -> dict[str, np.ndarray]:
    self.advance(t)
    ahead = np.clip(t - self.t, 0.0, self.model.opt.timestep)
    v     = self.data.qvel[self._dof] * SIGN
    pos   = self._calibration.to_counts(self._radians() + v * ahead)
    return {"pos": pos, "vel": self._calibration.to_counts(v) - self._calibration.to_counts(np.zeros(6)),
            "load": self.data.actuator_force[self._act] * SIGN / self._force}

  def advance(self, t: float) -> None:
    if not self._begun or t - self.t > _LATE_S:
      self.t = t - self.model.opt.timestep
    while self._begun and self.t + self.model.opt.timestep <= t:
      mujoco.mj_step(self.model, self.data)
      self.t += self.model.opt.timestep

  def set_goal(self, counts: np.ndarray, t: float) -> None:
    self.advance(t)
    self.data.ctrl[self._act] = self._calibration.to_radians(counts) * SIGN + OFFSET

  def hold(self, joints: list[bool]) -> None:
    """Which servos have torque. The rest of the arm falls."""
    self._begun |= any(joints)
    on = np.array(joints, dtype=np.float64)[:, None]
    self.model.actuator_gainprm[self._act] = self._gain[0] * on
    self.model.actuator_biasprm[self._act] = self._gain[1] * on

  def place(self, counts: np.ndarray) -> None:
    self.data.qpos[self._qpos] = self._calibration.to_radians(counts) * SIGN + OFFSET
    self.data.qvel[self._dof]  = 0.0
    mujoco.mj_forward(self.model, self.data)
