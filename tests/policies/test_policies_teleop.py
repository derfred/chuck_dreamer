"""Tests for teleop on the policy's side: leader readers, mapping, ManualPolicy.

No real hardware: the leader-action mapping is pure; the real
:class:`LerobotLeaderReader` is exercised with a monkeypatched lerobot stub.
The arm following a leader is tested in ``tests/daemon/e2e/test_leader.py``.
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.config import load_config
from chuck_dreamer.daemon.drive import build_leader, from_config
from chuck_dreamer.policies.modalities import RuntimeObservation
from chuck_dreamer.policies.sources import ManualPolicy
from chuck_dreamer.policies.teleop import (
  FakeLeaderReader,
  LerobotLeaderReader,
  ScriptedLeaderReader,
  leader_action_to_follower_qpos,
)

_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _action(angular_deg, gripper_pct) -> dict[str, float]:
  d = {f"{m}.pos": float(angular_deg[i]) for i, m in enumerate(_MOTORS[:5])}
  d["gripper.pos"] = float(gripper_pct)
  return d


# -- leader_action_to_follower_qpos (pure) -----------------------------------


def test_mapping_angular_deg_to_rad():
  action = _action([90.0, -45.0, 0.0, 180.0, -90.0], gripper_pct=0.0)
  q = leader_action_to_follower_qpos(action, jaw_lower=-0.174, jaw_upper=1.75)
  np.testing.assert_allclose(q[:5], np.deg2rad([90.0, -45.0, 0.0, 180.0, -90.0]))


def test_mapping_gripper_percent_to_jaw_range():
  lo, hi = -0.174, 1.75
  q0   = leader_action_to_follower_qpos(_action([0] * 5, 0.0), jaw_lower=lo, jaw_upper=hi)
  q50  = leader_action_to_follower_qpos(_action([0] * 5, 50.0), jaw_lower=lo, jaw_upper=hi)
  q100 = leader_action_to_follower_qpos(_action([0] * 5, 100.0), jaw_lower=lo, jaw_upper=hi)
  assert q0[5]   == pytest.approx(lo)
  assert q50[5]  == pytest.approx(lo + 0.5 * (hi - lo))
  assert q100[5] == pytest.approx(hi)


def test_mapping_gripper_percent_is_clamped():
  lo, hi = -0.174, 1.75
  q_neg = leader_action_to_follower_qpos(_action([0] * 5, -20.0), jaw_lower=lo, jaw_upper=hi)
  q_big = leader_action_to_follower_qpos(_action([0] * 5, 150.0), jaw_lower=lo, jaw_upper=hi)
  assert q_neg[5] == pytest.approx(lo)
  assert q_big[5] == pytest.approx(hi)


def test_mapping_raises_on_missing_motor():
  bad = _action([0] * 5, 0.0)
  del bad["wrist_roll.pos"]
  with pytest.raises(ValueError, match="wrist_roll.pos"):
    leader_action_to_follower_qpos(bad, jaw_lower=0.0, jaw_upper=1.0)


# -- FakeLeaderReader ---------------------------------------------------------


def test_fake_leader_none_then_pose_and_is_immutable():
  r = FakeLeaderReader()
  assert r.latest() is None
  pose = np.arange(6, dtype=np.float64)
  r.set_pose(pose)
  got = r.latest()
  np.testing.assert_array_equal(got.q, pose)
  assert got.ok
  with pytest.raises(ValueError):     # the shared reading is not writeable
    got.q[0] = 999.0
  pose[0] = 999.0                     # nor does mutating the caller's array reach it
  np.testing.assert_array_equal(r.latest().q, np.arange(6, dtype=np.float64))


def test_fake_leader_reports_age_against_the_sampler_clock():
  r = FakeLeaderReader(pose=np.zeros(6))
  first = r.latest().age
  time.sleep(0.02)
  assert r.latest().age > first       # age grows between samples, storage unchanged


def test_fake_leader_can_report_a_failed_poll():
  r = FakeLeaderReader(pose=np.zeros(6))
  assert r.latest().ok
  r.set_pose(np.zeros(6), ok=False)
  assert not r.latest().ok


def test_fake_leader_rejects_wrong_shape():
  with pytest.raises(ValueError):
    FakeLeaderReader(pose=np.zeros(3))


# -- ScriptedLeaderReader ----------------------------------------------------

# `pose_at` is pure (elapsed seconds -> pose), so the script is asserted without
# threads or sleeps -- the same convention the scripted policies use for
# `target_at`. Only the clock-anchoring tests actually start the reader.

_WPS = [
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
  [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
]


def test_scripted_leader_interpolates_between_waypoints():
  r = ScriptedLeaderReader(_WPS, durations=2.0)
  np.testing.assert_allclose(r.pose_at(0.0), _WPS[0])
  np.testing.assert_allclose(r.pose_at(1.0), [0.5, 1.0, 0.0, 0.0, 0.0, 0.0])
  np.testing.assert_allclose(r.pose_at(2.0), _WPS[1])
  np.testing.assert_allclose(r.pose_at(3.0), [1.0, 2.0, 1.5, 0.0, 0.0, 0.0])
  np.testing.assert_allclose(r.pose_at(4.0), _WPS[2])
  assert r.total_duration_s == pytest.approx(4.0)


def test_scripted_leader_holds_the_last_waypoint_by_default():
  r = ScriptedLeaderReader(_WPS, durations=1.0)
  np.testing.assert_allclose(r.pose_at(2.0), _WPS[2])
  np.testing.assert_allclose(r.pose_at(1e6), _WPS[2])


def test_scripted_leader_loops_back_to_the_start():
  r = ScriptedLeaderReader(_WPS, durations=1.0, loop=True)
  # One full pass is 2s, so t=2 wraps to the script's start, not its end.
  np.testing.assert_allclose(r.pose_at(2.0), _WPS[0])
  np.testing.assert_allclose(r.pose_at(2.5), r.pose_at(0.5))


def test_scripted_leader_accepts_per_leg_durations():
  r = ScriptedLeaderReader(_WPS, durations=[1.0, 3.0])
  np.testing.assert_allclose(r.pose_at(1.0), _WPS[1])       # first leg is short
  np.testing.assert_allclose(r.pose_at(2.5), [1.0, 2.0, 1.5, 0.0, 0.0, 0.0])
  assert r.total_duration_s == pytest.approx(4.0)


def test_scripted_leader_clamps_negative_time_to_the_start():
  r = ScriptedLeaderReader(_WPS, durations=1.0)
  np.testing.assert_allclose(r.pose_at(-5.0), _WPS[0])


def test_scripted_leader_single_waypoint_is_a_constant_pose():
  r = ScriptedLeaderReader([[0.1] * 6])
  assert r.total_duration_s == 0.0
  np.testing.assert_allclose(r.pose_at(0.0), [0.1] * 6)
  np.testing.assert_allclose(r.pose_at(99.0), [0.1] * 6)


def test_scripted_leader_accepts_omegaconf_params():
  """Waypoints arrive from YAML as a ListConfig, not a sequence numpy takes."""
  cfg = OmegaConf.create({"waypoints": _WPS, "durations": [1.0, 3.0]})
  r   = ScriptedLeaderReader(cfg.waypoints, durations=cfg.durations)
  np.testing.assert_allclose(r.pose_at(1.0), _WPS[1])


def test_scripted_leader_is_none_before_start_then_tracks_the_clock():
  r = ScriptedLeaderReader(_WPS, durations=10.0)
  assert r.latest() is None            # no motion until the clock is anchored
  r.start()
  first = r.latest()
  np.testing.assert_allclose(first.q, _WPS[0], atol=1e-2)
  assert first.ok and first.age < 0.1  # synthesised fresh, so never stale
  with pytest.raises(ValueError):      # the shared reading is not writeable
    first.q[0] = 999.0


def test_scripted_leader_start_is_idempotent():
  r = ScriptedLeaderReader(_WPS, durations=10.0)
  r.start()
  time.sleep(0.05)
  before = r.latest().q.copy()
  r.start()                            # a second start must not rewind the script
  assert r.latest().q[0] >= before[0]


def test_scripted_leader_rejects_bad_scripts():
  with pytest.raises(ValueError):
    ScriptedLeaderReader([])                             # no waypoints
  with pytest.raises(ValueError):
    ScriptedLeaderReader(_WPS, durations=[1.0])          # wrong per-leg count
  with pytest.raises(ValueError):
    ScriptedLeaderReader(_WPS, durations=0.0)            # non-positive duration


def test_scripted_leader_from_config_requires_waypoints():
  with pytest.raises(ValueError, match="waypoints"):
    ScriptedLeaderReader.from_config(None)


def test_scripted_leader_from_config_ignores_stale_params(caplog):
  """A target swap can leak the fake leader's `pose` in; it is dropped loudly."""
  r = ScriptedLeaderReader.from_config(None, waypoints=_WPS, durations=1.0, pose=None)
  assert r.total_duration_s == pytest.approx(2.0)
  assert "pose" in caplog.text


# -- ManualPolicy ------------------------------------------------------------


def _obs(t=0.0, q_meas=None, leader=None, n=6) -> RuntimeObservation:
  return RuntimeObservation(
    t=t,
    q_meas=np.zeros(n) if q_meas is None else np.asarray(q_meas, dtype=np.float64),
    leader_qpos=None if leader is None else np.asarray(leader, dtype=np.float64),
  )


def test_manual_policy_passes_leader_through():
  p = ManualPolicy()
  p.reset(np.zeros(6))
  leader = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6])
  np.testing.assert_array_equal(p.act(_obs(leader=leader)).q, leader)


def test_manual_policy_holds_last_leader_when_absent():
  p = ManualPolicy()
  p.reset(np.zeros(6))
  leader = np.full(6, 0.42)
  p.act(_obs(leader=leader))            # remembers it
  # Next step has no leader reading -> hold the last commanded pose.
  np.testing.assert_array_equal(p.act(_obs(leader=None)).q, leader)


def test_manual_policy_falls_back_to_qmeas_at_boot():
  p = ManualPolicy()
  q_meas = np.full(6, -0.3)
  # No reset, no leader yet: must still return something sane (measured pose).
  np.testing.assert_array_equal(p.act(_obs(q_meas=q_meas, leader=None)).q, q_meas)


# -- RuntimeObservation backward-compat --------------------------------------


def test_observation_two_arg_construct_has_no_leader():
  obs = RuntimeObservation(t=1.0, q_meas=np.zeros(6))
  assert obs.has_leader is False
  assert obs.leader_qpos is None


def test_observation_with_leader_present():
  obs = RuntimeObservation(t=1.0, q_meas=np.zeros(6), leader_qpos=np.ones(6))
  assert obs.has_leader is True


# -- LerobotLeaderReader (monkeypatched lerobot, no device) ------------------


class _StubLeader:
  """Stand-in for lerobot SO101Leader: programmable get_action, no serial."""

  def __init__(self, config):
    self.config = config
    self.connected = False
    self._action = _action([10.0, 20.0, 30.0, 40.0, 50.0], gripper_pct=100.0)
    self._raise = False
    self.calls = 0

  def connect(self, calibrate=True):
    self.connected = True

  def disconnect(self):
    self.connected = False

  def get_action(self):
    self.calls += 1
    if self._raise:
      raise RuntimeError("simulated serial hiccup")
    return dict(self._action)


@pytest.fixture
def stub_lerobot(monkeypatch):
  """Install a fake ``lerobot.teleoperators.so_leader`` module for the lazy import."""
  created: list[_StubLeader] = []

  def _factory(config):
    leader = _StubLeader(config)
    created.append(leader)
    return leader

  class _Config:
    def __init__(self, *, port, use_degrees=True, id=None):
      self.port = port
      self.use_degrees = use_degrees
      self.id = id

  mod = types.ModuleType("lerobot.teleoperators.so_leader")
  mod.SO101Leader = _factory                     # type: ignore[attr-defined]
  mod.SOLeaderTeleopConfig = _Config             # type: ignore[attr-defined]
  monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
  monkeypatch.setitem(sys.modules, "lerobot.teleoperators", types.ModuleType("lerobot.teleoperators"))
  monkeypatch.setitem(sys.modules, "lerobot.teleoperators.so_leader", mod)
  return created


def test_lerobot_reader_reads_on_demand_and_maps(stub_lerobot):
  r = LerobotLeaderReader(port="/dev/null", jaw_lower=-0.174, jaw_upper=1.75)
  assert r.latest() is None                   # nothing before connect
  r.start()
  try:
    state = r.latest()                        # reads the bus on this thread
    assert state is not None
    np.testing.assert_allclose(state.q[:5], np.deg2rad([10.0, 20.0, 30.0, 40.0, 50.0]))
    assert state.q[5] == pytest.approx(1.75)  # gripper 100% -> jaw upper
    assert state.ok
    assert state.age < 0.1                    # read inline: essentially fresh
  finally:
    r.stop()
  assert r.latest() is None


def test_lerobot_reader_reads_every_call(stub_lerobot):
  """No caching between calls: each latest() is a fresh bus transaction."""
  r = LerobotLeaderReader(port="/dev/null", jaw_lower=0.0, jaw_upper=1.0)
  r.start()
  try:
    before = stub_lerobot[0].calls
    r.latest()
    r.latest()
    assert stub_lerobot[0].calls == before + 2
  finally:
    r.stop()


def test_lerobot_reader_holds_last_value_over_a_failed_read(stub_lerobot):
  """A serial error must not raise: this runs on the policy thread."""
  r = LerobotLeaderReader(port="/dev/null", jaw_lower=0.0, jaw_upper=1.0)
  r.start()
  try:
    good = r.latest()
    assert good.ok
    stub_lerobot[0]._raise = True               # subsequent reads now throw
    held = r.latest()                           # returns rather than raising
    assert held is not None
    assert not held.ok                          # and says the read failed
    np.testing.assert_array_equal(held.q, good.q)   # last good value held
    # `now` is not refreshed over a failure, so age keeps growing: that is what
    # separates "one hiccup" from "the leader is gone".
    later = r.latest()
    assert later.age > held.age
  finally:
    r.stop()


def test_lerobot_reader_returns_none_if_it_never_succeeded(stub_lerobot):
  """A leader that fails from the first read has no value to hold."""
  r = LerobotLeaderReader(port="/dev/null", jaw_lower=0.0, jaw_upper=1.0)
  r.start()
  stub_lerobot[0]._raise = True
  try:
    assert r.latest() is None
  finally:
    r.stop()


# -- the leader from the config ----------------------------------------------


def _leader(target: str, **params):
  return load_config(overrides=["policies.leader.enabled=true", f"policies.leader.target=chuck_dreamer.policies.teleop:{target}",
                                *(f"policies.leader.params.{k}={v}" for k, v in params.items())])


def test_there_is_no_leader_unless_enabled():
  assert from_config(load_config()).leader is None


def test_an_enabled_leader_does_not_depend_on_the_policy():
  # The leader is a sensor, not tied to ManualPolicy: the default policy is a sine.
  leader = from_config(_leader("FakeLeaderReader")).leader
  assert leader is not None and isinstance(leader(-0.1, 1.5), FakeLeaderReader)


def test_the_real_leader_gets_the_limits_of_the_jaw_and_ignores_params_of_another():
  reader = build_leader(_leader("LerobotLeaderReader", pose="null", port="/dev/ttyFAKE"), -0.1, 1.5)
  assert isinstance(reader, LerobotLeaderReader)
  assert (reader._port, reader._jaw_lower, reader._jaw_upper) == ("/dev/ttyFAKE", -0.1, 1.5)


def test_the_real_leader_needs_a_port():
  # At build time, not at start() on the bench.
  with pytest.raises(ValueError, match="port"):
    build_leader(_leader("LerobotLeaderReader"), -0.1, 1.5)
