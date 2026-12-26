"""Policies and perception for the scripts of tests."""

from __future__ import annotations

import logging

import numpy as np

from chuck_dreamer.policies import Unsupported
from chuck_dreamer.policy import Action


class BarFinder:
  """Perception: where the bright bar of an image is, from -1, left, to 1, right."""

  name     = "bar_finder"
  consumes = ("image",)
  emits    = ("bar",)

  def __init__(self, threshold: float = 128) -> None:
    self.threshold = threshold

  def reset(self) -> None:
    pass

  def process(self, data, *, t):
    bright = np.flatnonzero(data["image"].mean(axis=(0, 2)) > self.threshold)
    return {"bar": np.array([2 * bright.mean() / (data["image"].shape[1] - 1) - 1])}


class LookAtBar:
  """Turns the arm to where the bar is."""

  requires: tuple[str, ...] = ("bar",)

  def __init__(self, gain: float = 0.5) -> None:
    self.gain = gain

  def reset(self, start) -> None:
    self.start = np.array(start)

  def act(self, obs) -> Action:
    q = self.start.copy()
    q[0] += self.gain * float(obs.modalities["bar"][0])
    return Action(obs, q=q)


class Settler(LookAtBar):
  """Goes, by what the robot offers, to the middle of the box, or not at all."""

  def setup(self, robot) -> None:
    if robot.profile.workspace is None:
      raise Unsupported(f"not without a box, and {robot.profile.name} has none")
    self.requires     = ("tip/arm",)
    self.action_space = "cartesian/arm"
    self.middle       = (robot.profile.workspace.lower + robot.profile.workspace.upper) / 2
    self.jaw          = robot.arm.upper[-1] / 2

  def act(self, obs) -> Action:
    assert "tip/arm" in obs.modalities
    return Action(obs, arm_pos=self.middle, jaw=self.jaw)


class Talker(LookAtBar):
  """Says all sorts of things about itself, and then fails."""

  requires = ()

  def act(self, obs) -> Action:
    obs.log({"plan/cost": 2.5}, t=obs.t, counts=np.arange(3, dtype=np.int32), phase="approach", junk=object())
    if obs.t > 0.5:
      logging.getLogger("talker").warning("half way")
      raise RuntimeError("lost the thread")
    return Action(obs, q=self.start)


class Mislabelled(LookAtBar):
  """Says it sends the position of the tip, but sends joints."""

  requires = ()
  action_space = "cartesian/arm"

  def act(self, obs) -> Action:
    return Action(obs, q=self.start)


class Slow(LookAtBar):
  """Thinks for longer than an observation is good for."""

  requires = ()

  def act(self, obs) -> Action:
    import time
    time.sleep(0.8)
    return Action(obs, q=self.start)


class Grasp:
  """Closes the jaw where the tip is, and then does not mention it any more."""

  action_space = "cartesian/arm"

  def __init__(self, jaw: float) -> None:
    self.jaw = jaw

  def reset(self, start) -> None:
    self.tip = None

  def act(self, obs) -> Action:
    if self.tip is None:
      self.tip = obs.modalities["tip/arm"]
      return Action(obs, arm_pos=self.tip, jaw=self.jaw)
    return Action(obs, arm_pos=self.tip)
