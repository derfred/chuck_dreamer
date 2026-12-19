"""Ground truth of a simulated SO-101 episode, as its own Rerun recording.

The runtime's ``.rrd`` holds what the *control loop* saw and sent, once per
tick. With :class:`~chuck_dreamer.runtime.sim_so101.SimSO101Backend` there is
also an exact answer to "what did the arm actually do": the ideal servos move
in closed form, so the start pose plus every goal and the instant it landed
reproduce the motion at any resolution. This module turns that log -- and the
bus transactions around it -- into a second ``.rrd``.

The file shares the episode's ``application_id``, ``recording_id`` and
``time`` timeline (zero at the sink's epoch), so opening both together in the
viewer merges them into one recording::

    rerun runtime_logs/rrd/episode-<time>.rrd runtime_logs/rrd/episode-sim-<time>.rrd

Entities (joint vectors are follower-ordered radians; Cartesian is arm frame,
metres):

``sim/state/{q,qd,qdd}``
    The exact servo state, resampled at ``rate_hz``.
``sim/command/q``, ``sim/command/latency_s``
    Each goal as the servos received it (after lerobot's ``int()``
    truncation), stamped at the instant it landed; and how long it spent
    between the write call and landing.
``sim/bus/q_read``, ``sim/bus/read_s``, ``sim/bus/errors``
    What every position read returned (12-bit counts, stamped at the instant
    the servos latched them), each transaction's duration, and failed reads.
``sim/state/ee_pos``, ``sim/command/ee_pos``, ``world/sim/...``
    Forward kinematics of the above, at ``trace_fk_rate_hz``: the tip as a
    time series, the arm's joint chain and tip in 3D, the whole tip path, and
    the commanded tip.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .teleop import _LEADER_MOTORS

if TYPE_CHECKING:
  from .sim_so101 import SimSO101Follower
  from .workspace import EeTracker

logger = logging.getLogger(__name__)

__all__ = ["SimTrace", "collect_trace", "write_trace_rrd"]

_PRESENT_POSITION_ADDR = 56


@dataclass
class SimTrace:
  """One episode's ground truth. Times are the sim clock (``time.monotonic``)."""

  t: np.ndarray                 # (N,) resampled instants
  q: np.ndarray                 # (N, 6) rad
  qd: np.ndarray                # (N, 6) rad/s
  qdd: np.ndarray               # (N, 6) rad/s^2
  cmd_t_call: np.ndarray        # (M,) write call
  cmd_t_arrive: np.ndarray      # (M,) goal latched by the servos
  cmd_q: np.ndarray             # (M, 6) rad, as received
  read_t_start: np.ndarray      # (K,) position reads only
  read_t_sample: np.ndarray     # (K,) registers latched
  read_t_end: np.ndarray        # (K,)
  read_q: np.ndarray            # (K, 6) rad, quantised as returned
  error_t: np.ndarray           # (E,) failed read transactions, start time
  fk_t: np.ndarray | None = None        # (F,) instants FK was evaluated at (a subset of t)
  ee: np.ndarray | None = None          # (F, 3) tip
  chain: np.ndarray | None = None       # (F, 6, 3) joint frames + tip
  cmd_ee: np.ndarray | None = None      # (M, 3) commanded tip


def collect_trace(
  sim: "SimSO101Follower",
  *,
  rate_hz: float = 1000.0,
  t_end: float | None = None,
  tracker: "EeTracker | None" = None,
  fk_rate_hz: float = 100.0,
) -> SimTrace:
  """Replay ``sim``'s kept history into a :class:`SimTrace`.

  The trace spans the arm's kept window (from ``arm.replay_t0``) to ``t_end``,
  which defaults to the sim clock's now. With a ``tracker`` and a positive
  ``fk_rate_hz`` the joint states are also run through forward kinematics, at
  that (lower) rate: FK is the expensive part of a long trace.
  """
  arm, bus = sim.arm, sim.bus
  t_end    = sim.clock.now() if t_end is None else float(t_end)
  t_first  = arm.replay_t0
  n        = max(2, int(np.floor((t_end - t_first) * rate_hz)) + 1)
  t        = np.linspace(t_first, t_first + (n - 1) / rate_hz, n)
  state    = arm.replay(t)
  scale    = sim.rad_per_step()

  writes = list(bus.write_log)
  reads  = [r for r in bus.read_log if r[3] == _PRESENT_POSITION_ADDR]
  n_j    = len(_LEADER_MOTORS)

  def col(rows, i, width=None):
    if not rows:
      return np.empty((0,) if width is None else (0, width))
    return np.array([r[i] for r in rows], dtype=np.float64)

  trace = SimTrace(
    t=t,
    q=sim.steps_to_qpos(state["pos"]),
    qd=state["vel"] * scale,
    qdd=state["acc"] * scale,
    cmd_t_call=col(writes, 0),
    cmd_t_arrive=col(writes, 1),
    cmd_q=sim.steps_to_qpos(col(writes, 2, n_j)),
    read_t_start=col(reads, 0),
    read_t_sample=col(reads, 1),
    read_t_end=col(reads, 2),
    read_q=sim.steps_to_qpos(col(reads, 4, n_j)),
    error_t=np.array([e[0] for e in bus.error_log], dtype=np.float64),
  )
  if tracker is not None and fk_rate_hz > 0:
    stride       = max(1, int(round(rate_hz / fk_rate_hz)))
    trace.fk_t   = t[::stride]
    trace.chain  = np.stack([tracker.chain(q) for q in trace.q[::stride]])
    trace.ee     = trace.chain[:, -1, :]
    trace.cmd_ee = np.array([tracker(q) for q in trace.cmd_q]).reshape(-1, 3)
  return trace


def write_trace_rrd(
  trace: SimTrace,
  path: str | Path,
  *,
  recording_id: str,
  t0: float,
  application_id: str = "chuck_dreamer",
  skeleton_hz: float = 30.0,
  metadata: Mapping[str, str] | None = None,
) -> Path:
  """Write ``trace`` to ``path`` as a Rerun recording; returns the path.

  ``t0`` is the monotonic instant that is zero on the ``time`` timeline; pass
  the episode sink's epoch so both files line up. ``metadata`` (the episode's
  run setup, ``{key: text}``) goes in as static ``metadata/<key>`` text
  documents, as in the episode recording.
  """
  import rerun as rr

  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  rec  = rr.RecordingStream(application_id=application_id, recording_id=recording_id)
  rec.save(str(path))
  for key, text in (metadata or {}).items():
    rec.log(f"metadata/{key}", rr.TextDocument(text), static=True)

  joints = list(_LEADER_MOTORS)
  xyz    = ["x", "y", "z"]

  def series(entity: str, times: np.ndarray, values: np.ndarray, names: list[str], *, points: bool = False) -> None:
    style = rr.SeriesPoints(names=names, marker_sizes=[2.0] * len(names)) if points else rr.SeriesLines(names=names)
    rec.log(entity, style, static=True)
    if len(times) == 0:
      return
    values = np.asarray(values, dtype=np.float64).reshape(len(times), -1)
    rec.send_columns(
      entity,
      indexes=[rr.TimeColumn("time", duration=times - t0)],
      columns=rr.Scalars.columns(scalars=values).partition([values.shape[1]] * len(times)),
    )

  series("sim/state/q",   trace.t, trace.q,   joints)
  series("sim/state/qd",  trace.t, trace.qd,  joints)
  series("sim/state/qdd", trace.t, trace.qdd, joints)
  series("sim/command/q", trace.cmd_t_arrive, trace.cmd_q, joints, points=True)
  series("sim/command/latency_s", trace.cmd_t_arrive, trace.cmd_t_arrive - trace.cmd_t_call, ["latency_s"], points=True)
  series("sim/bus/q_read", trace.read_t_sample, trace.read_q, joints, points=True)
  series("sim/bus/read_s", trace.read_t_sample, trace.read_t_end - trace.read_t_start, ["read_s"], points=True)
  for t_err in trace.error_t:
    rec.set_time("time", duration=float(t_err - t0))
    rec.log("sim/bus/errors", rr.TextLog("read failed (no status packet)", level=rr.TextLogLevel.WARN))

  if trace.fk_t is not None and trace.ee is not None and trace.chain is not None and trace.cmd_ee is not None:
    fk_t = trace.fk_t
    series("sim/state/ee_pos",   fk_t, trace.ee, xyz)
    series("sim/command/ee_pos", trace.cmd_t_arrive, trace.cmd_ee, xyz, points=True)
    if len(fk_t):
      rec.log("world/sim/ee_path", rr.LineStrips3D([trace.ee], radii=0.001, colors=[[90, 160, 255]]), static=True)
    # The skeleton is decimated further: a 3D frame per FK sample would
    # dominate the file for no visual gain.
    stride = max(1, int(round(1.0 / (skeleton_hz * np.median(np.diff(fk_t)))))) if len(fk_t) > 1 else 1
    for i in range(0, len(fk_t), stride):
      rec.set_time("time", duration=float(fk_t[i] - t0))
      rec.log("world/sim/arm", rr.LineStrips3D([trace.chain[i]], radii=0.004, colors=[[200, 200, 200]]))
      rec.log("world/sim/ee_tip", rr.Points3D(trace.ee[i].reshape(1, 3), radii=0.006, colors=[[90, 160, 255]]))
    for t_cmd, p in zip(trace.cmd_t_arrive, trace.cmd_ee):
      rec.set_time("time", duration=float(t_cmd - t0))
      rec.log("world/sim/command_tip", rr.Points3D(p.reshape(1, 3), radii=0.004, colors=[[255, 140, 60]]))

  rec.flush()
  return path
