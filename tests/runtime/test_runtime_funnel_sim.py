"""The home funnel (``workspace_funnel_m``) on the simulated SO-101.

Validates the cases analysed when the funnel was designed -- an arm resting
in a folded "rabbit" pose behind a box set in front of it -- against the real
:class:`ControlLoop` and :class:`SimSO101Backend` (production Feetech backend,
realistic bus timing, 12-bit encoders, lerobot's goal truncation), judged by
the simulator's ground truth rather than by what the loop believes.

The rabbit pose and box are the ones the funnel was sized with. Joint poses
are pinned (not sampled) so every run drives the same motions.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.control_loop import ControlLoop
from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.sim_so101 import SimSO101Backend
from chuck_dreamer.runtime.telemetry import TelemetryQueue
from chuck_dreamer.runtime.workspace import WorkspaceBox, build_ee_tracker

_LOWER  = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
_UPPER  = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])
_RABBIT = np.array([0.0, -1.75, 1.6, 1.2, 0.0, 0.0])          # tip ~(0.159, 0, 0.007): behind the box
_BOX    = [[0.22, -0.15, 0.0], [0.40, 0.15, 0.20]]
_FUNNEL = 0.03

# Poses with the tip inside the box (random in-limit joint poses, pinned).
_IN_BOX = [
  np.array([-0.1012, -2.6854, 2.4739, 0.3812, -1.2101, 0.0]),  # tip (0.280, 0.032, 0.032)
  np.array([-0.2694, -1.7706, 2.1771, -0.5145, -0.0419, 0.0]), # tip (0.231, 0.053, 0.082)
]
# Whose way home bulges ~2 mm out of a straight joint-space corridor.
_BULGES_HOME = np.array([-0.3498, -0.2969, 0.4653, 1.089, 1.6754, 0.0])
# Tips 3 cm beyond the centre of a slanted funnel face (toward +y / -y of the corridor).
_PAST_FACE_PLUS_Y  = np.array([-0.7677, -1.7471, 1.4676, 1.0174, -0.0489, 0.0])
_PAST_FACE_MINUS_Y = np.array([0.7677, -1.7472, 1.4677, 1.0173, 0.0485, 0.0])


@pytest.fixture(autouse=True)
def _quiet_bus_warnings():
  logger = logging.getLogger("chuck_dreamer.runtime.feetech_backend")
  level  = logger.level
  logger.setLevel(logging.ERROR)
  yield
  logger.setLevel(level)


@pytest.fixture(scope="module")
def tip():
  return build_ee_tracker(OmegaConf.create({}))


def _cfg(funnel=_FUNNEL):
  return OmegaConf.create({
    "policy_rate_hz": 10,
    "control_loop": {
      "rate_hz": 50.0,
      "joint_limits": {"lower": _LOWER.tolist(), "upper": _UPPER.tolist()},
      "safety": {"max_velocity": 1.5, "max_acceleration": 3.0, "coast_to_stop_time": 0.1,
                 "workspace": _BOX, "workspace_margin_m": 0.05, "workspace_funnel_m": funnel},
      "read": {"budget_s": "max", "stale_hold_s": 0.1},
    },
  })


class _Obs:
  def __init__(self, t: float) -> None:
    self.t = t


class _Rig:
  """Control loop on the simulated arm (home = rabbit), with a 1 kHz truth recorder."""

  def __init__(self, *, funnel=_FUNNEL, q_init=_RABBIT, seed=0) -> None:
    self.backend = SimSO101Backend(lower=_LOWER, upper=_UPPER, home_qpos=_RABBIT, q_init=q_init, seed=seed)
    self.backend.start()
    self.channel   = ControlChannel()
    self.telemetry = TelemetryQueue()
    try:
      self.loop = ControlLoop(_cfg(funnel), self.backend, self.channel, self.telemetry)
    except Exception:
      self.backend.stop()
      raise
    assert self.loop._workspace is not None
    self.region = self.loop._workspace.region
    self.truth: list[np.ndarray] = []
    self._done = threading.Event()
    self._t0   = time.monotonic()

  def __enter__(self) -> "_Rig":
    threading.Thread(target=self._record, daemon=True).start()
    self.loop.start()
    time.sleep(0.2)
    return self

  def __exit__(self, *exc) -> None:
    self.loop.stop()
    self._done.set()
    self.backend.stop()

  def _record(self) -> None:
    while not self._done.is_set():
      self.truth.append(self.backend.true_positions())
      time.sleep(0.001)

  def go(self, q, dwell: float = 2.5) -> np.ndarray:
    self.channel.publish(Action(_Obs(time.monotonic() - self._t0), q=np.asarray(q, dtype=float)))
    time.sleep(dwell)
    return self.backend.true_positions()

  def breaches(self) -> list:
    return [r for r in self.telemetry.drain() if r.event == "workspace_breach"]

  def worst_excursion_m(self, tip) -> float:
    return max(self.region.outside_by(tip(q)) for q in self.truth)


def _tip_err_m(tip, q, goal) -> float:
  return float(np.linalg.norm(tip(q) - tip(goal)))


# -- the claim the funnel addresses --------------------------------------------


def test_without_a_funnel_a_rabbit_rest_pose_behind_the_box_is_refused(tip):
  assert not WorkspaceBox.from_corners(*_BOX).contains(tip(_RABBIT))
  with pytest.raises(ValueError, match="workspace_funnel_m"):
    _Rig(funnel=None)


# -- start and end at home -------------------------------------------------------


def test_the_arm_boots_at_rabbit_works_in_the_box_and_returns_home(tip):
  box = WorkspaceBox.from_corners(*_BOX)
  with _Rig() as rig:
    for goal in _IN_BOX:
      at_goal = rig.go(goal)
      assert box.contains(tip(at_goal), tol=1e-3)
      assert _tip_err_m(tip, at_goal, goal) < 0.002
      assert _tip_err_m(tip, rig.go(_RABBIT), _RABBIT) < 0.001
    assert rig.loop.mode is ControlMode.NORMAL
    assert not rig.breaches()
  # Ground truth, not the loop's belief: the tip never left box + funnel.
  assert rig.worst_excursion_m(tip) == 0.0


# -- boot drift: the measured rest pose is not the configured one -----------------


def test_sideways_drift_at_boot_is_absorbed_by_the_funnel():
  q0 = _RABBIT + np.array([0.35, 0, 0, 0, 0, 0])                # tip 4 cm sideways
  with _Rig(q_init=q0) as rig:
    time.sleep(0.2)
    assert rig.loop.mode is ControlMode.NORMAL
    assert not rig.breaches()


def test_drift_back_toward_the_base_beyond_the_cube_breaches_at_boot(tip):
  q0 = _RABBIT + np.array([0, 0, 0, 0.3, 0, 0])                 # tip 4.5 cm back, 1.5 cm down
  assert np.linalg.norm(tip(q0) - tip(_RABBIT)) > _FUNNEL
  with _Rig(q_init=q0) as rig:
    time.sleep(0.2)
    assert rig.loop.mode is ControlMode.ESTOP
    breaches = rig.breaches()
    assert breaches and breaches[0].tick == 0


# -- funnel width -----------------------------------------------------------------


def test_a_too_thin_funnel_stalls_the_way_home_without_an_estop(tip):
  """With a 2 mm cube the corridor is narrower than the arc of a joint-space move."""
  with _Rig(funnel=0.002) as rig:
    rig.go(_BULGES_HOME)
    back = rig.go(_RABBIT)
    assert _tip_err_m(tip, back, _RABBIT) > 0.01                 # held at a wall, short of home
    assert rig.loop.mode is ControlMode.NORMAL
    assert not rig.breaches()


def test_a_3cm_funnel_brings_the_same_move_home(tip):
  with _Rig() as rig:
    rig.go(_BULGES_HOME)
    assert _tip_err_m(tip, rig.go(_RABBIT), _RABBIT) < 0.001
    assert not rig.breaches()


# -- pressing against a slanted funnel wall ----------------------------------------


def test_a_slanted_funnel_wall_holds_the_true_tip(tip):
  with _Rig() as rig:
    rig.go(_PAST_FACE_MINUS_Y)
    assert rig.loop.mode is ControlMode.NORMAL
    assert not rig.breaches()
  assert rig.worst_excursion_m(tip) < 0.0005


@pytest.mark.xfail(strict=True, reason=(
  "Same gap as the box walls: the ramp converges the commanded tip onto the wall "
  "with zero tolerance, lerobot truncates goals toward zero and positions come "
  "back quantised, so the measured tip reads a fraction of a millimetre outside "
  "and latches a breach. Which face trips depends on the truncation direction: "
  "the mirror-image -y face above holds. Fixed by the breach tolerance on "
  "t3/sim-safeguard-edge-cases, which this branch does not include."))
def test_pressing_the_mirror_image_wall_does_not_trip_a_breach():
  with _Rig() as rig:
    rig.go(_PAST_FACE_PLUS_Y)
    assert rig.loop.mode is ControlMode.NORMAL
    assert not rig.breaches()
