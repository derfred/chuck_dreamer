"""What a daemon offers, for policies and people to look at."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

CAMERA = "camera/"


@dataclass(frozen=True)
class ArmInfo:
  """Joint vectors are in the order of ``joints``, the jaw last; rad."""

  driver: str
  joints: tuple[str, ...]
  lower:  np.ndarray
  upper:  np.ndarray
  home:   np.ndarray               # where experiments start
  rest:   np.ndarray               # where it can go limp without support
  control_rate_hz: float


@dataclass(frozen=True)
class Modality:
  """Something a policy can ask for, and find in ``obs.modalities`` by this name."""

  name:        str
  dtype:       str                 # as in the protocol: u8, f64, ...
  shape:       tuple[int, ...]
  unit:        str
  frame:       str | None          # arm or table, for a place
  rate_hz:     float
  description: str
  trouble:     str | None          # why there was none when we connected


@dataclass(frozen=True)
class Box:
  """What the tip may not leave; arm frame, m."""

  lower:    np.ndarray
  upper:    np.ndarray
  funnel_m: float | None           # half-width of the corridor to a rest pose outside


@dataclass(frozen=True)
class Profile:
  """Safety limits. The daemon keeps to them whatever a policy sends."""

  name:                  str
  description:           str | None
  max_velocity:          np.ndarray      # rad/s, per joint
  max_acceleration:      np.ndarray      # rad/s^2, per joint
  policy_timeout_s:      float           # the arm stops when no action comes for this long
  max_observation_age_s: float           # actions computed from an older one are refused
  workspace:             Box | None      # None: the tip may go anywhere


@dataclass(frozen=True)
class Robot:
  """An arm and its senses, as of when we connected."""

  arm:           ArmInfo
  modalities:    dict[str, Modality]
  action_spaces: tuple[str, ...]
  profiles:      dict[str, Profile]
  #: The one in force: the daemon's default, or what the script or its user chose.
  profile:       Profile

  @property
  def cameras(self) -> dict[str, Modality]:
    """By their own names, without ``camera/``."""
    return {name.removeprefix(CAMERA): m for name, m in self.modalities.items() if name.startswith(CAMERA)}

  @classmethod
  def from_info(cls, info: Mapping[str, Any]) -> Robot:
    """From the daemon's answer to ``hello``."""
    arm = info["arm"]
    profiles = {name: _profile(name, p) for name, p in info["safety_profiles"].items()}
    return cls(
      arm=ArmInfo(
        driver=arm["driver"], joints=tuple(arm["joints"]), lower=_vector(arm["lower"]), upper=_vector(arm["upper"]),
        home=_vector(arm["home"]), rest=_vector(arm["rest"]), control_rate_hz=arm["control_rate_hz"]),
      modalities={
        name: Modality(name, m["dtype"], tuple(m["shape"]), m["unit"], m["frame"], m["rate_hz"], m["description"], m["trouble"])
        for name, m in info["modalities"].items()},
      action_spaces=tuple(info["action_spaces"]), profiles=profiles, profile=profiles[info["default_profile"]])

  def describe(self) -> str:
    """For people to read."""
    arm  = self.arm
    rows = [("", "lower", "upper", "home", "rest"),
            *((name, *(f"{v[i]:.2f}" for v in (arm.lower, arm.upper, arm.home, arm.rest))) for i, name in enumerate(arm.joints))]
    out  = [f"arm: {arm.driver}, {arm.control_rate_hz:g} Hz; joints in rad", *_table(rows, numbers=True),
            "", f"action spaces: {', '.join(self.action_spaces)}", "", "modalities:"]
    out += _table([(m.name, "x".join(map(str, m.shape)) + f" {m.dtype}", m.unit, f"{m.rate_hz:g} Hz",
                    m.description + (f"; NONE NOW: {m.trouble}" if m.trouble else "")) for m in self.modalities.values()])
    out += ["", "safety profiles:"]
    out += _table([(p.name + (" *" if p is self.profile else ""), f"{_most(p.max_velocity)} rad/s", f"{_most(p.max_acceleration)} rad/s²",
                    _corners(p.workspace), p.description or "") for p in self.profiles.values()])
    return "\n".join([*out, "  * unless another is asked for"])


def _vector(values: Any) -> np.ndarray:
  array = np.array(values, dtype=np.float64)
  array.flags.writeable = False        # shared by all who look
  return array


def _profile(name: str, p: Mapping[str, Any]) -> Profile:
  box = p["workspace"]
  return Profile(
    name=name, description=p["description"], max_velocity=_vector(p["max_velocity"]),
    max_acceleration=_vector(p["max_acceleration"]), policy_timeout_s=p["policy_timeout_s"],
    max_observation_age_s=p["max_observation_age_s"],
    workspace=None if box is None else Box(_vector(box["lower"]), _vector(box["upper"]), box["funnel_m"]))


def _most(per_joint: np.ndarray) -> str:
  low, high = per_joint.min(), per_joint.max()
  return f"{high:g}" if low == high else f"{low:g} to {high:g}"


def _corners(box: Box | None) -> str:
  if box is None:
    return "no box"
  return ", ".join(f"{axis} {low:g} to {high:g}" for axis, low, high in zip("xyz", box.lower, box.upper)) + " m"


def _table(rows: list[tuple[str, ...]], numbers: bool = False) -> list[str]:
  widths = [max(len(cell) for cell in column) for column in zip(*rows)]
  align  = lambda i, cell: cell.rjust(widths[i]) if numbers and i else cell.ljust(widths[i])    # noqa: E731
  return ["  " + "  ".join(align(i, cell) for i, cell in enumerate(row)).rstrip() for row in rows]
