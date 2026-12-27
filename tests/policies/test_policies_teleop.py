"""Tests for teleop on the policy's side: stand-ins for a leader, ManualPolicy.

The arm following a leader is tested in ``tests/daemon/e2e/test_leader.py``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from chuck_dreamer.policies.modalities import RuntimeObservation
from chuck_dreamer.policies.sources import ManualPolicy
from chuck_dreamer.policies.teleop import (
  FakeLeaderReader,
  ScriptedLeaderReader,
)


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
