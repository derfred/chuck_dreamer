"""Policies for the end-to-end tests, each run in a process of its own:

    python -m tests.daemon.e2e.policies SOCKET ACCOUNT '{"policy": "reach", ...}'

The process keeps an account of what it saw and did, one JSON object a line in
the file ACCOUNT. It exits with 0 when the policy is done, with 3 when the daemon
ended it, and dies of its own errors like any Python program.
"""

from __future__ import annotations

import json
import signal
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from chuck_dreamer.daemon import Arm, Daemon, DaemonError, Observation

ENDED_BY_DAEMON = 3

# From an observation to joints, or the other arguments of `Arm.act`, or None when done.
Policy = Callable[[Observation], "np.ndarray | dict[str, Any] | None"]


def reach(arm: Arm, *, goals: Sequence[Sequence[float]], tolerance: float = 1e-3) -> Policy:
  """Go to each goal in turn; done at the last."""
  left = [np.array(g) for g in goals]

  def policy(obs: Observation) -> np.ndarray | None:
    while left and np.allclose(obs["joints"], left[0], rtol=0, atol=tolerance):
      left.pop(0)
    return left[0] if left else None
  return policy


def lean(arm: Arm, *, goal: Sequence[float], for_s: float = 60.0) -> Policy:
  """Head for a goal, whether or not it can be reached, for a while."""
  target = np.array(goal)
  return lambda obs: target if (obs.t or 0.0) < for_s else None


def sway(arm: Arm, *, joint: int, amplitude: float, hz: float, for_s: float) -> Policy:
  """Move one joint around where the arm started, a new target every step."""
  def policy(obs: Observation) -> np.ndarray | None:
    t = obs.t or 0.0
    q = arm.start_q.copy()
    q[joint] += amplitude * (1 - np.cos(2 * np.pi * hz * t)) / 2
    return q if t < for_s else None
  return policy


def visit(arm: Arm, *, points: Sequence[Sequence[float]], jaw: float, tip: str = "tip/arm",
          quat: Sequence[float] | None = None, tolerance: float = 2e-3, for_s: float = 60.0) -> Policy:
  """Take the tip to each point in turn; done at the last, or when time is up."""
  left = [np.array(p) for p in points]

  def policy(obs: Observation) -> dict[str, Any] | None:
    while left and np.linalg.norm(obs[tip] - left[0]) < tolerance and abs(obs["joints"][5] - jaw) < 0.02:
      left.pop(0)
    if not left or (obs.t or 0.0) > for_s:
      return None
    return {"pos": left[0], "quat": quat, "jaw": jaw}
  return policy


def circle(arm: Arm, *, center: Sequence[float], radius: float, period_s: float, for_s: float) -> Policy:
  """Take the tip round and round, a new target every step."""
  def policy(obs: Observation) -> dict[str, Any] | None:
    a = 2 * np.pi * (obs.t or 0.0) / period_s
    p = np.array(center) + [0.0, radius * np.sin(a), radius * (1 - np.cos(a))]
    return {"pos": p, "jaw": arm.start_q[5]} if (obs.t or 0.0) < for_s else None
  return policy


def follow(arm: Arm, *, camera: str, reach_rad: float) -> Policy:
  """Pan towards the brightest column of an image, for ever. Without an image,
  stay: the target is where the arm is."""
  def policy(obs: Observation) -> np.ndarray:
    q = arm.start_q.copy()
    if camera in obs.missing:
      return obs["joints"]
    brightness = obs[camera].astype(float).sum(axis=(0, 2))
    q[0] += reach_rad * (2 * brightness.argmax() / (len(brightness) - 1) - 1)
    return q
  return policy


def crash(arm: Arm, *, goal: Sequence[float], after_s: float) -> Policy:
  """Head for a goal and fail on the way."""
  def policy(obs: Observation) -> np.ndarray:
    if (obs.t or 0.0) > after_s:
      raise ZeroDivisionError("a bug in the policy")
    return np.array(goal)
  return policy


POLICIES: dict[str, Callable[..., Policy]] = {f.__name__: f for f in (reach, lean, sway, visit, circle, follow, crash)}


def main(
  socket: str,
  account: str,
  *,
  policy: str,
  rate_hz: float,
  profile: str | None,
  think_s: float,
  modalities: Sequence[str] = ("joints",),
  recording: Any = False,
  action_space: str = "joints",
  **params: Any,
) -> int:
  with open(account, "w", buffering=1) as out:     # by line, to be read while we run
    def note(kind: str, **fields: Any) -> None:
      out.write(json.dumps({"kind": kind, **fields}) + "\n")

    try:
      with Daemon(socket) as daemon, daemon.session(
          policy, rate_hz=rate_hz, profile=profile, modalities=modalities,
          recording=recording, action_space=action_space) as arm:
        note("session", id=arm.id, profile=arm.profile, start_q=arm.start_q.tolist(), recording=arm.recording)
        decide = POLICIES[policy](arm, **params)
        for obs in arm.steps():
          target = decide(obs)
          if target is None:
            break
          time.sleep(think_s)
          fields = target if isinstance(target, dict) else {"q": target}
          result = arm.act(obs, **fields)
          if recording and "q" in fields:
            arm.log(obs, distance=float(np.abs(fields["q"] - obs["joints"]).max()), says="on my way",
                    mask=np.eye(4, dtype=np.uint8))
          wanted = np.asarray(fields.get("q", fields.get("pos")))
          note("step", at=time.monotonic(), obs=obs.id, t=obs.t, q=obs["joints"].tolist(), target=wanted.tolist(),
               ik_error_m=result.ik_error_m, ik_error_rad=result.ik_error_rad,
               accepted=result.accepted, reason=result.reason, missing=obs.missing)
    except (DaemonError, OSError) as e:
      note("ended", code=getattr(e, "code", "disconnected"), message=str(e))
      return ENDED_BY_DAEMON
    note("done")
    return 0


if __name__ == "__main__":
  # A shell may have us started with Ctrl-C ignored.
  signal.signal(signal.SIGINT, signal.default_int_handler)
  sys.exit(main(sys.argv[1], sys.argv[2], **json.loads(sys.argv[3])))
