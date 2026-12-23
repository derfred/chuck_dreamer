"""Tests for the Cartesian workspace envelope (``runtime/workspace.py``).

Two halves, matching the feature's two promises: the *limiter* tapers a
command's Cartesian speed to zero at the box wall and never lets the tip
cross it, and the *control loop* latches an e-stop the moment the measured tip
is outside — one that an explicit ``release()`` only clears once the arm is
back inside.

Most of these run on a three-axis gantry rather than the real arm: the
property under test is the limiter's arithmetic, and a gantry makes the
geometry legible (``ee = q[:3]``, identity Jacobian) instead of requiring the
reader to hold a five-link chain in their head. The tests on the real arm's
model are marked, and skip when the URDF is absent.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from pathlib import Path

import chuck_rt
import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.common import FK_MODEL_PATH
from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_loop import ControlLoop
from chuck_dreamer.runtime.control_mode import ControlMode
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.telemetry import TelemetryQueue
from chuck_dreamer.runtime.workspace import (
  EeTracker,
  WorkspaceBox,
  WorkspaceFunnel,
  WorkspaceLimiter,
  build_workspace_limiter,
)

_N = 6


def _gantry_urdf() -> str:
  """An arm whose tip *is* the first three joints, so the Jacobian is I.

  Keeps the limiter's geometry readable: a box in "joint space" is the same
  box in "tip space", so an assertion about the tip is one about the command.
  """
  joints = [("shoulder_pan", "prismatic", "1 0 0"), ("shoulder_lift", "prismatic", "0 1 0"),
            ("elbow_flex", "prismatic", "0 0 1"), ("wrist_flex", "revolute", "1 0 0"),
            ("wrist_roll", "revolute", "0 0 1"), ("tip", "fixed", "0 0 1")]
  links  = [f"l{i}" for i in range(len(joints))] + ["gripper_frame_link"]
  xml    = "".join(f'<link name="{name}"/>' for name in links)
  for (name, kind, axis), parent, child in zip(joints, links, links[1:], strict=False):
    xml += (f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
            f'<axis xyz="{axis}"/></joint>')
  return f'<robot name="gantry">{xml}</robot>'


def _gantry() -> EeTracker:
  with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "gantry.urdf"
    path.write_text(_gantry_urdf())
    return EeTracker(chuck_rt.ArmFk(path))


_GANTRY = _gantry()


def _q(x=0.0, y=0.0, z=0.0):
  """A full follower-ordered joint vector whose gantry tip is ``(x, y, z)``."""
  return np.array([x, y, z, 0.0, 0.0, 0.0])


def _limiter(**kw):
  box = kw.pop("box", WorkspaceBox(lower=np.zeros(3), upper=np.ones(3)))
  kw.setdefault("margin_m", 0.1)
  return WorkspaceLimiter(_GANTRY, box, **kw)


def _ws_cfg(workspace=None, **safety):
  """A runtime-shaped config with the given envelope under control_loop.safety."""
  if workspace is not None:
    safety["workspace"] = workspace
  return OmegaConf.create({"control_loop": {"safety": safety}})


# -- the box -----------------------------------------------------------------


def test_box_rejects_an_empty_axis():
  # A box with no interior would clamp every command to a plane; that is a
  # config error, not a very tight envelope.
  with pytest.raises(ValueError, match="empty on some axis"):
    WorkspaceBox(lower=np.zeros(3), upper=np.array([1.0, 0.0, 1.0]))


def test_a_box_is_spanned_by_its_corners_in_either_order():
  # Config states two opposite corners; which one is "lower" is not the
  # operator's problem.
  a = WorkspaceBox.from_corners([0.4, -0.2, 0.3], [0.1, 0.2, 0.0])
  np.testing.assert_allclose(a.lower, [0.1, -0.2, 0.0])
  np.testing.assert_allclose(a.upper, [0.4, 0.2, 0.3])

  b = WorkspaceBox.from_corners([0.1, 0.2, 0.0], [0.4, -0.2, 0.3])
  np.testing.assert_allclose(b.lower, a.lower)
  np.testing.assert_allclose(b.upper, a.upper)


def test_box_measures_how_far_outside_a_point_is():
  box = WorkspaceBox(lower=np.zeros(3), upper=np.ones(3))
  assert box.outside_by(np.array([0.5, 0.5, 0.5])) == 0.0
  assert box.outside_by(np.array([0.5, 0.5, 1.25])) == pytest.approx(0.25)
  # The reported breach is the worst axis, not their sum.
  assert box.outside_by(np.array([-0.1, 0.5, 1.3])) == pytest.approx(0.3)


# -- the velocity taper ------------------------------------------------------


def test_a_step_far_from_every_wall_passes_untouched():
  lim = _limiter()
  cmd = _q(0.5, 0.5, 0.55)
  out, info = lim.limit(_q(0.5, 0.5, 0.5), cmd)

  assert info.scale == 1.0
  assert not info.limited
  np.testing.assert_allclose(out, cmd)


def test_the_step_is_damped_inside_the_margin():
  # margin 0.1, tip 0.05 from the wall: the outward budget is d * (d/margin)
  # = 0.05 * 0.5 = 0.025, so a 0.05 step is halved.
  lim  = _limiter(margin_m=0.1)
  meas = _q(0.5, 0.5, 0.95)
  out, info = lim.limit(meas, _q(0.5, 0.5, 1.0))

  assert info.scale == pytest.approx(0.5)
  assert info.limited
  assert lim.ee_pos(out)[2] == pytest.approx(0.975)


def test_the_taper_reaches_zero_at_the_wall():
  # Exactly on the wall there is no outward budget left, so the command holds.
  lim  = _limiter(margin_m=0.1)
  meas = _q(0.5, 0.5, 1.0)
  out, info = lim.limit(meas, _q(0.5, 0.5, 1.5))

  assert info.scale == 0.0
  np.testing.assert_allclose(out, meas)


def test_retreat_from_a_wall_is_never_slowed():
  # The arm must always be able to come back from a boundary it is pressed
  # against, or a release could never recover.
  lim  = _limiter(margin_m=0.1)
  meas = _q(0.5, 0.5, 1.0)
  cmd  = _q(0.5, 0.5, 0.5)
  out, info = lim.limit(meas, cmd)

  assert info.scale == 1.0
  np.testing.assert_allclose(out, cmd)


def test_the_binding_axis_scales_the_whole_step():
  # One scalar for every joint: the path keeps its direction instead of being
  # bent sideways along the wall it is approaching.
  lim  = _limiter(margin_m=0.1)
  meas = _q(0.5, 0.5, 0.95)
  out, _ = lim.limit(meas, _q(0.6, 0.7, 1.0))     # z binds at 0.5

  step = lim.ee_pos(out) - lim.ee_pos(meas)
  np.testing.assert_allclose(step, np.array([0.05, 0.10, 0.025]))


def test_repeated_commands_at_a_wall_converge_without_crossing():
  lim  = _limiter(margin_m=0.1)
  q    = _q(0.5, 0.5, 0.5)
  for _ in range(500):
    q, _ = lim.limit(q, q + _q(z=0.05))           # keep pushing at the wall
    assert lim.box.contains(lim.ee_pos(q))
  # It should have made it deep into the margin, just never through the wall.
  assert lim.ee_pos(q)[2] > 0.99


def test_the_jaw_is_passed_through_unscaled_when_the_tip_is_free():
  # The jaw does not move the tip, so a gripper command far from any wall is
  # not something the envelope has an opinion about.
  lim  = _limiter()
  meas = _q(0.5, 0.5, 0.5)
  cmd  = meas.copy()
  cmd[5] = 1.0
  out, info = lim.limit(meas, cmd)

  assert info.scale == 1.0
  assert out[5] == 1.0


# -- breach ------------------------------------------------------------------


def test_a_measured_tip_outside_the_box_is_a_breach_and_holds():
  lim  = _limiter()
  meas = _q(0.5, 0.5, 1.4)
  out, info = lim.limit(meas, _q(0.5, 0.5, 1.5))

  assert info.breached
  assert info.breach_m == pytest.approx(0.4)
  assert info.scale == 0.0
  np.testing.assert_allclose(out, meas)           # hold, do not "fix" it


# -- against the real arm model ----------------------------------------------


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_real_fk_never_lets_the_tip_leave_the_box():
  # The Jacobian is a first-order estimate, so a big enough step can predict an
  # in-box endpoint that the true kinematics put outside; the limiter verifies
  # against real FK for exactly this reason. Steps here are 5x a control tick's.
  ee  = EeTracker(chuck_rt.ArmFk(FK_MODEL_PATH))
  rng = np.random.default_rng(0)
  p0  = ee(np.zeros(6))
  box = WorkspaceBox(lower=p0 - 0.08, upper=p0 + 0.08)
  lim = WorkspaceLimiter(ee, box, margin_m=0.03)

  q = np.zeros(6)
  assert box.contains(lim.ee_pos(q))
  for _ in range(300):
    q, _ = lim.limit(q, q + np.concatenate([rng.uniform(-0.15, 0.15, 5), [0.0]]))
    assert box.outside_by(lim.ee_pos(q)) == 0.0


# -- construction from config ------------------------------------------------


def test_no_limiter_without_a_box():
  # The envelope is opt-in, and stating a box is the opt-in -- there is no
  # separate enable flag to leave switched off by accident.
  assert build_workspace_limiter(OmegaConf.create({"control_loop": {}})) is None
  assert build_workspace_limiter(_ws_cfg()) is None


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_a_box_is_read_from_its_two_corners():
  lim = build_workspace_limiter(_ws_cfg([[0.1, -0.2, 0.0], [0.4, 0.2, 0.3]]))

  assert lim is not None
  np.testing.assert_allclose(lim.box.lower, [0.1, -0.2, 0.0])
  np.testing.assert_allclose(lim.box.upper, [0.4, 0.2, 0.3])


def test_a_box_that_is_not_two_corners_is_a_config_error():
  with pytest.raises(ValueError, match="two opposite corners"):
    build_workspace_limiter(_ws_cfg([0.1, -0.2, 0.0]))
  with pytest.raises(ValueError, match="two opposite corners"):
    build_workspace_limiter(_ws_cfg([[0.1, -0.2, 0.0], [0.4, 0.2, 0.3], [0.0, 0.0, 0.0]]))


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_the_margin_is_read_from_the_safety_block():
  cfg = _ws_cfg([[0.1, -0.2, 0.0], [0.4, 0.2, 0.3]], workspace_margin_m=0.02)
  lim = build_workspace_limiter(cfg)

  assert lim is not None
  assert lim.margin_m == pytest.approx(0.02)


# -- in the control loop -----------------------------------------------------


def _loop_cfg(rate_hz=200.0):
  return OmegaConf.create({
    "policy_rate_hz": 10,
    "control_loop": {
      "rate_hz": rate_hz,
      "safety": {"max_velocity": 1.5, "max_acceleration": 3.0,
                 "coast_to_stop_time": 0.1},
      "read": {"budget_s": "max", "stale_hold_s": 0.1},
    },
  })


class _Obs:
  def __init__(self, t=0.0):
    self.t = t


def _running_loop(q_init, limiter):
  """A started ControlLoop over a FakeBackend seeded at ``q_init``."""
  backend = FakeBackend(_N, lower=np.full(_N, -2.0), upper=np.full(_N, 2.0), q_init=q_init)
  backend.start()
  loop = ControlLoop(_loop_cfg(), backend, ControlChannel(), TelemetryQueue(), workspace=limiter)
  loop.start()
  return backend, loop


def _teleported_out(limiter, *, to=None):
  """A running loop whose arm has been moved outside the box behind its back.

  Boots inside the envelope (the loop refuses to start otherwise) and then
  writes the joints directly, which is the software stand-in for the arm being
  shoved, slipping, or coming back from a power cycle somewhere else.
  """
  backend, loop = _running_loop(_q(0.5, 0.5, 0.5), limiter)
  assert _wait_for(lambda: loop.ticks > 2)
  _shove(backend, to if to is not None else _q(0.5, 0.5, 1.5))
  return backend, loop


def _shove(backend, q):
  """Move the arm just before the loop's next read.

  Written from here instead, the move could land between a read and the write
  that follows it, which would undo it unseen.
  """
  read, done = backend.read_state, threading.Event()

  def shoved(budget_s):
    backend.read_state = read
    backend.write_positions(q)
    done.set()
    return read(budget_s)

  backend.read_state = shoved
  assert done.wait(2.0)


def _wait_for(predicate, timeout=2.0):
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if predicate():
      return True
    time.sleep(0.005)
  return False


def test_the_loop_estops_when_the_measured_tip_is_outside_the_box():
  backend, loop = _teleported_out(_limiter())
  try:
    assert _wait_for(lambda: loop.mode is ControlMode.ESTOP)
  finally:
    loop.stop()
    backend.stop()


def _breached_run():
  """A run whose arm is shoved outside: every command written, and its records."""
  writes  = []
  telem   = TelemetryQueue()
  backend = FakeBackend(_N, lower=np.full(_N, -2.0), upper=np.full(_N, 2.0), q_init=_q(0.5, 0.5, 0.5))
  backend.start()
  loop    = ControlLoop(_loop_cfg(), backend, ControlChannel(), telem, workspace=_limiter())
  loop.start()
  assert _wait_for(lambda: loop.ticks > 2)
  write = backend.write_positions
  backend.write_positions = lambda q: (writes.append(np.array(q)), write(q))[1]
  _shove(backend, _q(0.5, 0.5, 1.4))
  assert _wait_for(lambda: loop.mode is ControlMode.ESTOP)
  time.sleep(0.05)       # the breach persists: it must not re-announce every tick
  loop.stop()
  backend.stop()
  return writes, telem.drain()


def test_a_breach_estop_is_logged_once_with_where_the_tip_was(caplog):
  with caplog.at_level(logging.ERROR, logger="chuck_dreamer.runtime.telemetry"):
    _, records = _breached_run()
  logged = [r.message for r in caplog.records]
  assert len(logged) == 2
  assert logged[0].startswith("workspace_breach") and "outside_by=0.4000m" in logged[0]
  assert logged[1].startswith("estop") and "workspace breach" in logged[1]
  events = [r.event for r in records if r.event]
  assert events.count("workspace_breach") == 1
  assert events.count("estop") == 1


def test_a_breach_aborts_the_write_on_the_tick_it_is_detected():
  """A breached tick writes nothing at all, and says why.

  The breach is found after the mode was taken for this tick, so the ESTOP it
  latches only governs the next one. Without the abort, the loop would spend
  one further tick of planned motion on an arm already outside the box.
  """
  writes, records = _breached_run()
  rows  = [r for r in records if r.kind == "control" and not r.event]
  first = next(i for i, r in enumerate(rows) if r.ws_breach_m > 0.0)
  assert rows[first].ws_breach_m == pytest.approx(0.4)
  assert rows[first].q_cmd is None
  # Nor is anything written while it stays out: the shove is the last write.
  assert all(r.q_cmd is None for r in rows[first:])
  np.testing.assert_array_equal(writes[-1], _q(0.5, 0.5, 1.4))


def test_the_breach_estop_is_latched_against_release_until_the_arm_is_back_inside():
  backend, loop = _teleported_out(_limiter())
  try:
    assert _wait_for(lambda: loop.mode is ControlMode.ESTOP)

    # Releasing with the tip still outside re-latches on the next tick: nothing
    # commands motion outside the box, so recovery is physical.
    loop.release(timeout=0.5)
    assert _wait_for(lambda: loop.mode is ControlMode.ESTOP)

    # Move the arm back inside "by hand", then release for real.
    backend.write_positions(_q(0.5, 0.5, 0.5))
    assert loop.release(timeout=1.0)
    time.sleep(0.05)
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()
    backend.stop()


def test_the_loop_holds_the_tip_inside_the_box_while_a_policy_drives_it_out():
  # An unconstrained command straight through the +z wall; the envelope must
  # hold the arm inside without ever tripping the breach e-stop.
  box     = WorkspaceBox(lower=np.zeros(3), upper=np.ones(3))
  limiter = WorkspaceLimiter(_GANTRY, box, margin_m=0.1)
  backend, loop = _running_loop(_q(0.5, 0.5, 0.5), limiter)
  try:
    loop._channel.publish(Action(_Obs(0.0), q=_q(0.5, 0.5, 1.9)))
    # The taper is asymptotic, so give it enough ticks to press up to the wall.
    assert _wait_for(lambda: backend.last_positions()[2] > 0.9, timeout=3.0)

    assert loop.mode is ControlMode.NORMAL          # limited, not breached
    assert box.contains(limiter.ee_pos(backend.last_positions()))
  finally:
    loop.stop()
    backend.stop()


def test_a_box_that_excludes_the_home_pose_is_refused_at_construction():
  # Such a runtime would e-stop on its first tick with nothing able to release
  # it, so the mistyped bound is caught where the message can explain itself
  # rather than as a mysterious latched freeze at boot.
  backend = FakeBackend(_N, lower=np.full(_N, -2.0), upper=np.full(_N, 2.0),
                        q_init=_q(0.5, 0.5, 1.5))
  backend.start()
  try:
    with pytest.raises(ValueError, match="does not contain the arm's home pose"):
      ControlLoop(_loop_cfg(), backend, ControlChannel(), TelemetryQueue(),
                  workspace=_limiter())
  finally:
    backend.stop()


def test_the_loop_runs_unconstrained_when_no_envelope_is_configured():
  # The envelope is opt-in; without it the loop is exactly as it was.
  backend, loop = _running_loop(_q(0.5, 0.5, 0.5), None)
  try:
    loop._channel.publish(Action(_Obs(0.0), q=_q(0.5, 0.5, 1.9)))
    assert _wait_for(lambda: backend.last_positions()[2] > 1.5, timeout=3.0)
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()
    backend.stop()


# -- the home funnel ---------------------------------------------------------
#
# A box set in front of a folded rest pose does not contain it: the arm would
# breach on its first tick, and a reset would stop at the box wall short of
# home. The funnel widens the envelope to the convex hull of the box and a
# small cube around the home tip, a corridor the arm can leave and re-enter by.

_UNIT = WorkspaceBox(lower=np.zeros(3), upper=np.ones(3))
_HOME = np.array([0.5, 0.5, -1.0])   # one box-height below the box


def _funnel(radius_m=0.05, home=_HOME):
  return WorkspaceFunnel(_UNIT, home=home, radius_m=radius_m)


def _drive(lim, q, goal, *, step=0.02, ticks=400):
  """Step ``q`` toward ``goal`` through the limiter, like a slew-limited source.

  Returns the final pose, failing if any tick breached the envelope.
  """
  for _ in range(ticks):
    delta = goal - q
    n     = np.linalg.norm(delta)
    cmd   = goal if n <= step else q + delta * (step / n)
    q, info = lim.limit(q, cmd)
    assert not info.breached
  return q


def test_the_funnel_contains_the_box_home_and_the_corridor_between():
  f = _funnel()
  assert f.contains(_HOME)
  assert f.contains(_HOME + 0.04)                     # the cube's slop around home
  assert f.contains(np.array([0.5, 0.5, -0.5]))       # halfway down the corridor
  for corner in ([0, 0, 0], [1, 1, 1], [1, 0, 1], [0, 1, 0]):
    assert f.contains(np.array(corner, dtype=float))


def test_the_funnel_tapers_and_does_not_open_the_rest_of_the_space():
  f = _funnel()
  assert not f.contains(np.array([0.5, 0.5, -1.2]))   # past home
  assert not f.contains(np.array([1.5, 0.5, 0.5]))    # beside the box
  assert not f.contains(np.array([0.5, 0.5, 1.2]))    # above the box
  # Near home the corridor is barely wider than the cube; it is not the
  # box's footprint extruded down to home.
  assert not f.contains(np.array([0.9, 0.5, -0.8]))
  assert f.outside_by(np.array([0.5, 0.5, -1.2])) == pytest.approx(0.15)
  assert f.outside_by(np.array([0.5, 0.5, 0.5])) == 0.0


def test_the_funnel_radius_must_be_positive():
  with pytest.raises(ValueError, match="radius must be positive"):
    _funnel(radius_m=0.0)


def test_the_arm_can_leave_home_for_the_box_and_come_back():
  box_only = _limiter()
  home     = _q(*_HOME)
  # Without the funnel the rest pose is already a breach: the arm cannot move.
  out, info = box_only.limit(home, _q(0.5, 0.5, 0.5))
  assert info.breached
  np.testing.assert_allclose(out, home)

  lim = _limiter(box=_funnel())
  q   = _drive(lim, home, _q(0.5, 0.5, 0.5))
  np.testing.assert_allclose(q, _q(0.5, 0.5, 0.5), atol=1e-9)
  q   = _drive(lim, q, home)
  np.testing.assert_allclose(q, home, atol=1e-9)


def test_the_funnel_walls_hold_a_command_that_leaves_the_corridor():
  lim = _limiter(box=_funnel())
  # From halfway down the corridor, a command sideways out of it.
  q = _drive(lim, _q(0.5, 0.5, -0.5), _q(1.5, 0.5, -0.5))
  assert lim.region.contains(lim.ee_pos(q))
  assert lim.ee_pos(q)[0] < 0.8                       # stopped at the slanted wall


def test_the_box_is_still_the_configured_box_under_a_funnel():
  lim = _limiter(box=_funnel())
  np.testing.assert_allclose(lim.box.lower, _UNIT.lower)
  np.testing.assert_allclose(lim.box.upper, _UNIT.upper)


def test_a_funnel_needs_the_home_pose():
  cfg = _ws_cfg([[0.1, -0.2, 0.0], [0.4, 0.2, 0.3]], workspace_funnel_m=0.03)
  with pytest.raises(ValueError, match="needs the arm's home pose"):
    build_workspace_limiter(cfg, tracker=_GANTRY)


def test_the_funnel_is_built_from_config_around_the_home_tip():
  cfg = _ws_cfg([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], workspace_funnel_m=0.05)
  lim = build_workspace_limiter(cfg, tracker=_GANTRY, home_qpos=_q(*_HOME))

  assert lim is not None
  assert isinstance(lim.region, WorkspaceFunnel)
  assert lim.region.contains(_HOME)
  np.testing.assert_allclose(lim.box.upper, [1.0, 1.0, 1.0])


def test_the_loop_starts_at_a_home_outside_the_box_when_a_funnel_is_set():
  home = _q(*_HOME)
  # The box alone is refused at construction, as before ...
  backend = FakeBackend(_N, lower=np.full(_N, -2.0), upper=np.full(_N, 2.0), q_init=home)
  backend.start()
  try:
    with pytest.raises(ValueError, match="workspace_funnel_m"):
      ControlLoop(_loop_cfg(), backend, ControlChannel(), TelemetryQueue(), workspace=_limiter())
  finally:
    backend.stop()

  # ... the funnel lets it boot, run into the box, and return home.
  backend, loop = _running_loop(home, _limiter(box=_funnel()))
  try:
    loop._channel.publish(Action(_Obs(0.0), q=_q(0.5, 0.5, 0.5)))
    assert _wait_for(lambda: backend.last_positions()[2] > 0.49, timeout=5.0)
    loop._channel.publish(Action(_Obs(1.0), q=home))
    assert _wait_for(lambda: backend.last_positions()[2] < -0.99, timeout=5.0)
    assert loop.mode is ControlMode.NORMAL
  finally:
    loop.stop()
    backend.stop()


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_real_fk_folded_rest_pose_reaches_a_box_in_front_through_the_funnel():
  # A folded rest pose, its tip ~6 cm short of a box set in front of the arm,
  # and joint-space moves out to poses inside the box and back again.
  ee     = EeTracker(chuck_rt.ArmFk(FK_MODEL_PATH))
  rest   = np.array([0.0, -1.75, 1.6, 1.2, 0.0, 0.0])
  box    = WorkspaceBox.from_corners([0.22, -0.15, 0.0], [0.40, 0.15, 0.20])
  assert not box.contains(ee(rest))

  lim    = WorkspaceLimiter(ee, WorkspaceFunnel(box, home=ee(rest), radius_m=0.03), margin_m=0.02)
  goals  = [np.array([0.0, -0.6, 0.9, 0.6, 0.0, 0.0]),
            np.array([0.4, -0.4, 0.7, 0.6, 0.0, 0.0]),
            np.array([-0.4, -0.2, 0.4, 0.8, 0.0, 0.0])]
  for goal in goals:
    assert box.contains(ee(goal))
    q = _drive(lim, rest, goal, step=0.01, ticks=600)
    np.testing.assert_allclose(q, goal, atol=1e-6)
    q = _drive(lim, q, rest, step=0.01, ticks=600)
    np.testing.assert_allclose(q, rest, atol=1e-6)


# -- breach status ------------------------------------------------------------


def test_status_reports_the_breach_behind_the_latch_and_clears_it_on_release():
  backend, loop = _teleported_out(_limiter())
  try:
    assert _wait_for(lambda: loop.status().breach is not None)
    status = loop.status()
    assert status.mode is ControlMode.ESTOP
    assert status.breach.outside_by_m == pytest.approx(0.5)
    assert len(status.breach.ee_pos) == 3

    # A release with the tip still outside re-latches: the breach stays shown.
    loop.release(timeout=0.5)
    assert _wait_for(lambda: loop.mode is ControlMode.ESTOP and loop.status().breach is not None)

    backend.write_positions(_q(0.5, 0.5, 0.5))
    assert loop.release(timeout=1.0)
    assert _wait_for(lambda: loop.status().breach is None)
    assert loop.status().mode is ControlMode.NORMAL
  finally:
    loop.stop()
    backend.stop()


def test_status_has_no_breach_for_an_operator_estop():
  backend, loop = _running_loop(_q(0.5, 0.5, 0.5), _limiter())
  try:
    assert loop.request_estop()
    status = loop.status()
    assert status.mode is ControlMode.ESTOP
    assert status.breach is None
  finally:
    loop.stop()
    backend.stop()


# -- the funnel is a corridor, not a hull --------------------------------------
#
# The bench of 2026-12-19: a box in front of the arm, the folded rest pose's
# tip behind it *and* below its floor. The old convex-hull funnel turned the
# box's floor into a plane slanting from under home up to the far edge, and
# teleop reached the table under most of the box.

_BENCH_BOX  = WorkspaceBox.from_corners([0.173, -0.243, 0.046], [0.429, 0.174, 0.451])
_BENCH_HOME = np.array([0.1367, 0.0097, -0.0144])


def _bench_funnel(**kw):
  return WorkspaceFunnel(_BENCH_BOX, home=_BENCH_HOME, radius_m=0.03, **kw)


def test_the_bench_funnel_enters_through_the_back_face_not_the_floor():
  # Home is beyond both x- (3.6 cm) and z- (6.0 cm); the floor is never chosen
  # while there is another face.
  assert _bench_funnel().face == "x-"


@pytest.mark.parametrize("tip", [
  [0.227, -0.0109, -0.0006],    # the teleop run's table contact (was 0.0 mm outside the hull)
  [0.221, 0.1521, 0.0308],      # the walls run's breach point
  [0.25, 0.0, 0.02],
  [0.30, 0.0, 0.0],
])
def test_the_floor_under_the_box_stays_closed(tip):
  f = _bench_funnel()
  assert not f.contains(np.array(tip))
  assert f.outside_by(np.array(tip)) == pytest.approx(_BENCH_BOX.outside_by(np.array(tip)))


def test_nothing_under_over_or_beside_the_box_is_opened():
  f   = _bench_funnel()
  rng = np.random.default_rng(0)
  pts = rng.uniform([-0.1, -0.5, -0.2], [0.7, 0.5, 0.7], size=(20000, 3))
  # Every point the funnel adds lies behind the x- face, i.e. between the box and home.
  added = [p for p in pts if f.contains(p) and not _BENCH_BOX.contains(p)]
  assert added, "the corridor should add some space"
  assert max(p[0] for p in added) <= _BENCH_BOX.lower[0] + 1e-9


def test_the_bench_funnel_holds_home_and_the_corridor():
  f = _bench_funnel()
  assert f.contains(_BENCH_HOME)
  assert f.contains(_BENCH_HOME + np.array([0.02, -0.02, 0.02]))      # the cube's slop
  mid = 0.5 * (_BENCH_HOME + np.array([0.173, 0.0, 0.2]))
  assert f.contains(mid)
  assert f.contains(np.array([0.30, 0.0, 0.20]))                      # the box itself


def test_the_arm_passes_from_home_into_the_box_and_back_without_stalling():
  lim  = _limiter(box=_bench_funnel(), margin_m=0.05, inset_m=0.002, breach_tol_m=0.003)
  home = _q(*_BENCH_HOME)
  goal = _q(0.25, 0.0, 0.35)          # the straight line to it crosses the x- face
  q    = _drive(lim, home, goal, step=0.005, ticks=200)
  np.testing.assert_allclose(q, goal, atol=1e-9)
  q    = _drive(lim, q, home, step=0.005, ticks=200)
  np.testing.assert_allclose(q, home, atol=1e-9)


def test_the_funnel_face_can_be_named_and_is_checked():
  assert _bench_funnel(face="z-").face == "z-"
  with pytest.raises(ValueError, match="not beyond that face"):
    _bench_funnel(face="x+")
  with pytest.raises(ValueError, match="must be one of"):
    _bench_funnel(face="front")


def test_a_home_inside_the_box_needs_no_corridor():
  f = WorkspaceFunnel(_BENCH_BOX, home=np.array([0.3, 0.0, 0.2]), radius_m=0.03)
  assert f.face is None
  assert len(f.pieces) == 1
  assert not f.contains(np.array([0.3, 0.0, 0.0]))


def test_the_funnel_face_comes_from_config():
  cfg = _ws_cfg([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], workspace_funnel_m=0.05, workspace_funnel_face="z-")
  lim = build_workspace_limiter(cfg, tracker=_GANTRY, home_qpos=_q(-0.5, 0.5, -0.5))
  assert lim.region.face == "z-"


# -- inset and breach tolerance -----------------------------------------------
#
# The limiter used to converge on the wall itself, and the breach check had no
# tolerance: one encoder count past it (0.0-0.6 mm on 2026-12-19) latched the
# e-stop while the operator was simply holding against the wall.


def test_the_taper_brings_the_tip_to_rest_at_the_inset_not_the_wall():
  lim = _limiter(margin_m=0.1, inset_m=0.002)
  q   = _drive(lim, _q(0.5, 0.5, 0.5), _q(0.5, 0.5, 1.5), step=0.01, ticks=2000)
  z   = lim.ee_pos(q)[2]
  assert z <= 1.0 - 0.002 + 1e-9
  assert z > 1.0 - 0.003               # and it does get there


def test_a_tip_within_the_tolerance_outside_is_not_a_breach():
  lim = _limiter(margin_m=0.1, inset_m=0.002, breach_tol_m=0.003)
  out, info = lim.limit(_q(0.5, 0.5, 1.001), _q(0.5, 0.5, 1.001))
  assert info.breach_m == pytest.approx(0.001)
  assert not info.breached


def test_a_tip_beyond_the_tolerance_is_a_breach():
  lim = _limiter(margin_m=0.1, inset_m=0.002, breach_tol_m=0.003)
  meas = _q(0.5, 0.5, 1.004)
  out, info = lim.limit(meas, _q(0.5, 0.5, 0.9))
  assert info.breached
  np.testing.assert_allclose(out, meas)


def test_on_the_wall_the_tip_may_retreat_or_slide_but_not_go_further_out():
  lim  = _limiter(margin_m=0.1, inset_m=0.002, breach_tol_m=0.003)
  meas = _q(0.5, 0.5, 1.001)           # 1 mm past the wall, inside the tolerance

  # Pushing further out: the command goes back to the inset line, not past it.
  out, _ = lim.limit(meas, _q(0.5, 0.5, 1.01))
  assert lim.ee_pos(out)[2] == pytest.approx(0.998, abs=1e-5)
  # Retreating is free.
  out, info = lim.limit(meas, _q(0.5, 0.5, 0.95))
  assert info.scale == 1.0
  np.testing.assert_allclose(lim.ee_pos(out), [0.5, 0.5, 0.95])
  # Sliding along the wall too, at the inset line.
  out, info = lim.limit(meas, _q(0.6, 0.5, 1.001))
  assert info.scale == 1.0
  np.testing.assert_allclose(lim.ee_pos(out), [0.6, 0.5, 0.998], atol=1e-5)


def test_sag_past_the_command_does_not_ratchet_the_arm_through_the_wall():
  # The arm settles 1 mm beyond whatever it is told (gravity toward the
  # wall). Holding by re-commanding the measurement walked it out by 1 mm a
  # tick; commanding the inset line is a fixed point.
  lim = _limiter(margin_m=0.05, inset_m=0.002, breach_tol_m=0.003)
  sag = _q(0.0, 0.0, 0.001)
  cmd = _q(0.5, 0.5, 0.9)
  for _ in range(2000):
    meas      = cmd + sag
    cmd, info = lim.limit(meas, meas + _q(0.0, 0.0, 0.01))   # operator keeps pushing
    assert not info.breached
  assert lim.ee_pos(cmd + sag)[2] == pytest.approx(0.999, abs=1e-4)


def test_holding_against_a_wall_with_encoder_noise_never_latches():
  # Measured pose = last command + up to an encoder count of noise, while the
  # source keeps pushing outward: the situation of the floor teleop run.
  lim = _limiter(margin_m=0.05, inset_m=0.002, breach_tol_m=0.003)
  rng = np.random.default_rng(1)
  q   = _q(0.5, 0.5, 0.9)
  for _ in range(3000):
    meas    = q + np.r_[rng.uniform(-0.0005, 0.0005, 3), np.zeros(3)]
    q, info = lim.limit(meas, meas + _q(0.0, 0.0, 0.01))
    assert not info.breached
  assert lim.ee_pos(q)[2] < 1.0


def test_inset_and_tolerance_come_from_config():
  cfg = _ws_cfg([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], workspace_inset_m=0.004, workspace_breach_tol_m=0.006)
  lim = build_workspace_limiter(cfg, tracker=_GANTRY)
  assert (lim.inset_m, lim.breach_tol_m) == (0.004, 0.006)


@pytest.mark.skipif(not FK_MODEL_PATH.exists(), reason="SO-101 URDF not present")
def test_real_fk_bench_rest_pose_reaches_the_box_through_the_back_face():
  # The 2026-12-19 rig: joint-space moves from its folded rest pose into the
  # box and back. The rest->goal arc crosses x = 0.17 a few cm above the base
  # origin, so it needs a floor near z = 0 (where the table actually is); the
  # 0.046 floor probed off the base plate stops it at the face's lower edge.
  ee   = EeTracker(chuck_rt.ArmFk(FK_MODEL_PATH))
  rest = np.array([-0.083, -1.801, 1.7, 1.303, -0.196, -0.171])
  box  = WorkspaceBox.from_corners([0.173, -0.243, 0.0], [0.429, 0.174, 0.451])
  f    = WorkspaceFunnel(box, home=ee(rest), radius_m=0.03)
  assert f.face == "x-"
  lim  = WorkspaceLimiter(ee, f, margin_m=0.05, inset_m=0.002, breach_tol_m=0.003)
  for goal in ([0.13, 0.371, -0.184, 0.257, -0.329, -0.174],
               [0.618, -0.144, 0.615, 0.259, -0.329, -0.174],
               [0.044, -0.149, 0.876, 0.258, -0.329, -0.174]):
    goal = np.array(goal)
    assert box.contains(ee(goal))
    q = _drive(lim, rest, goal, step=0.01, ticks=1500)
    np.testing.assert_allclose(q, goal, atol=1e-6)
    q = _drive(lim, q, rest, step=0.01, ticks=1500)
    np.testing.assert_allclose(q, rest, atol=1e-6)
