"""Writes one session's recording: ``python -m chuck_dreamer.runtime.daemon.recorder``.

It pulls the entries from the daemon rather than from the policy, so a policy
that crashes still leaves a complete recording, brake included. Its settings
come as JSON on stdin.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..modalities import IMAGE, LEADER_QPOS, Q_MEAS
from ..recording import EpisodeOutput
from ..rerun_sink import RerunSink, _ObsSnapshot
from ..telemetry import TelemetryQueue, TelemetryRecord
from .client import Client, DaemonError

logger = logging.getLogger(__name__)

_BASE    = (IMAGE, Q_MEAS, LEADER_QPOS)
_VECTORS = ("q_meas", "q_cmd", "target", "ee_pos", "load", "action_q")


def spawn(socket: Path, session: int, output: EpisodeOutput, *, n_joints: int) -> subprocess.Popen[bytes]:
  """Record ``session`` in a process that a Ctrl-C or our crash does not end."""
  spec = {
    "socket": str(socket), "session": session, "dir": str(output.dir.resolve()),
    "recording_id": output.recording_id, "n_joints": n_joints, "metadata": dict(output.metadata),
  }
  process = subprocess.Popen(
    [sys.executable, "-m", "chuck_dreamer.runtime.daemon.recorder"], stdin=subprocess.PIPE, start_new_session=True)
  assert process.stdin is not None
  with process.stdin as f:
    f.write(json.dumps(spec).encode())
  return process


def record(spec: dict[str, Any]) -> Path | None:
  """Write the recording ``spec`` describes until its session has ended."""
  sink = RerunSink(spec["dir"], TelemetryQueue(), n_joints=spec["n_joints"], metadata=spec["metadata"])
  sink.open(spec["recording_id"])
  dropped = 0
  try:
    with Client(spec["socket"], name="recorder") as daemon:
      ended = False
      while not ended:
        batch, arrays  = daemon.records(spec["session"])
        ended, dropped = batch["ended"], batch["dropped"]
        write(sink, batch["records"], arrays)
  except (OSError, DaemonError) as e:
    logger.error("the recording ends early: %s", e)
  finally:
    sink.stop()
  if dropped:
    logger.warning("the recording lacks %d entries: the recorder fell behind", dropped)
  return sink.path


def write(sink: RerunSink, records: list[dict[str, Any]], arrays: dict[str, np.ndarray]) -> None:
  """Write a batch, whose times count from the start of the session."""
  named: dict[int, dict[str, np.ndarray]] = {}
  for key, a in arrays.items():
    index, name = key.split("/", 1)
    named.setdefault(int(index), {})[name] = a
  for i, r in enumerate(records):
    r["t_mono"] += sink.t0
    if r["kind"] == "obs":
      have = named.get(i, {})
      sink._log_observation_snapshot(_ObsSnapshot(
        r["step"], r["t_mono"], image=have.get(IMAGE), q_meas=have[Q_MEAS], leader_qpos=have.get(LEADER_QPOS),
        vectors={k: v for k, v in have.items() if k not in _BASE and v.ndim == 1}))
      continue
    if r["kind"] == "event":
      r["kind"] = "control"          # as the in-process runtime writes them
    for k in _VECTORS:
      if r.get(k) is not None:
        r[k] = np.asarray(r[k], dtype=np.float64)
    if r.get("volt_min", 0.0) is None:
      r["volt_min"] = float("nan")
    sink._log_telemetry(TelemetryRecord(**r))


if __name__ == "__main__":
  logging.basicConfig(level=logging.INFO)
  path = record(json.load(sys.stdin))
  logger.info("wrote %s", path)
