"""The machinery of the daemon's end-to-end suite.

Three parties meet in every test, as they will on the robot:

- ``chuckd``, the real binary, which owns the arm;
- a policy in a Python process of its own (``policies.py``), which can be
  stalled, interrupted and killed;
- a :class:`Watch`, an onlooker that notes where the arm is and never touches
  it. Tests judge by what it saw, not by what the policy believes.

Nothing here depends on the arm being the fake one, or knows what the daemon
does inside.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chuck_dreamer.common.fk import FK
from chuck_dreamer.daemon import Daemon

from ..chuckd import ROOT, Chuckd, wait_until

POSITIONING = 5    # joints that place the tip; the last one is the jaw


@dataclass(frozen=True)
class Seen:
  """One measurement of the arm, and how the daemon was at that time."""

  at:      float          # when it was measured, on `time.monotonic`
  q:       np.ndarray
  mode:    str
  faults:  tuple[str, ...]
  session: int | None


class Trace:
  """What the arm did over some time."""

  def __init__(self, seen: list[Seen]) -> None:
    assert seen, "the watch saw nothing"
    self.seen = seen
    self.at   = np.array([s.at for s in seen])
    self.q    = np.array([s.q for s in seen])

  @property
  def modes(self) -> set[str]:
    return {s.mode for s in self.seen}

  @property
  def faults(self) -> set[str]:
    return {f for s in self.seen for f in s.faults}

  def tips(self) -> np.ndarray:
    """Where the tip was, by Pinocchio rather than by the daemon's own kinematics."""
    fk = FK(ROOT / "assets/urdf/SO101/so101_new_calib.urdf")
    return np.array([fk(q[:POSITIONING]) for q in self.q])

  def velocities(self, window_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """``(t, v)``: mean joint velocities over windows of at least ``window_s``.

    Long enough that a millisecond of doubt about when something was measured
    does not matter. A mean over any window obeys the limit of the whole.
    """
    ends  = np.searchsorted(self.at, self.at + window_s)
    first = np.flatnonzero(ends < len(self.at))
    last  = ends[first]
    dt    = self.at[last] - self.at[first]
    return self.at[first], (self.q[last] - self.q[first]) / dt[:, None]

  def top_speeds(self) -> np.ndarray:
    """The highest speed of each joint; zero if this is too short to tell."""
    _, v = self.velocities()
    return np.abs(v).max(axis=0, initial=0.0)

  def top_accelerations(self) -> np.ndarray:
    """The highest acceleration of each joint, from velocities 0.1 s apart."""
    at, v = self.velocities(0.1)
    later = np.searchsorted(at, at + 0.1)
    first = np.flatnonzero(later < len(at))
    last  = later[first]
    return np.abs((v[last] - v[first]) / (at[last] - at[first])[:, None]).max(axis=0, initial=0.0)


class Watch:
  """Notes every measurement of the arm, over a connection of its own."""

  def __init__(self, daemon: Daemon) -> None:
    self._daemon = daemon
    self._seen: list[Seen] = []
    self._stop   = threading.Event()
    self._error: BaseException | None = None
    self._thread = threading.Thread(target=self._run, name="watch", daemon=True)
    self._thread.start()
    self.now                         # so that there is something to look at from the start

  def _run(self) -> None:
    try:
      while not self._stop.wait(0.004):
        t0  = time.monotonic()
        obs = self._daemon.observe()
        t1  = time.monotonic()
        # Not known well enough when it was measured. The next is not far.
        if t1 - t0 > 0.004:
          continue
        at = (t0 + t1) / 2 - obs.age_s["joints"]
        # The same measurement again, or one that a longer round trip reordered.
        if self._seen and at < self._seen[-1].at + 0.005 and np.array_equal(obs["joints"], self._seen[-1].q):
          continue
        self._seen.append(Seen(at, obs["joints"], obs.mode, obs.faults, obs.session))
    except OSError:
      pass                           # the daemon is gone, and with it what there was to see
    except BaseException as e:
      self._error = e

  def close(self) -> None:
    self._stop.set()
    self._thread.join()
    self._daemon.close()
    if self._error is not None:
      raise self._error

  @property
  def now(self) -> Seen:
    """The next measurement from here on."""
    n = len(self._seen)
    wait_until(lambda: len(self._seen) > n or self._error, "a measurement of the arm")
    return self._seen[-1]

  def trace(self, since: float = -np.inf) -> Trace:
    """Everything seen, or what was measured after ``since``."""
    return Trace([s for s in list(self._seen) if s.at > since])

  def wait_for_motion(self, by: float = 0.05) -> Seen:
    """Wait until a joint is ``by`` rad from where it is now."""
    start = self.now.q
    wait_until(lambda: np.abs(self._seen[-1].q - start).max() > by, "the arm to move")
    return self._seen[-1]

  def wait_for_rest(self, for_s: float = 0.3, timeout: float = 5.0) -> Seen:
    """Wait until the arm has stood still for ``for_s``."""
    begun = time.monotonic()

    def rests() -> bool:
      recent = [s for s in self._seen[-1000:] if s.at > time.monotonic() - for_s]
      return (time.monotonic() > begun + for_s and len(recent) > 3
              and bool(np.ptp([s.q for s in recent], axis=0).max() < 1e-6))
    wait_until(rests, "the arm to rest", timeout)
    return self._seen[-1]

  def assert_stays(self, for_s: float = 0.4) -> None:
    """The arm stands still, now and for a while."""
    since = self.now.at
    time.sleep(for_s)
    moved = np.ptp(self.trace(since).q, axis=0).max()
    assert moved < 1e-6, f"the arm moved by {moved} rad"


class PolicyProcess:
  """A policy, running on its own."""

  def __init__(self, sock: Path, account: Path, params: dict[str, Any]) -> None:
    self._account = account
    self._process = subprocess.Popen(
      [sys.executable, "-m", f"{__package__}.policies", str(sock), str(account), json.dumps(params)], cwd=ROOT)

  def notes(self, kind: str) -> list[dict[str, Any]]:
    """What it has noted so far, of one kind."""
    if not self._account.exists():
      return []
    # The last line may be half written.
    lines = self._account.read_text().split("\n")[:-1]
    return [n for n in map(json.loads, lines) if n["kind"] == kind]

  @property
  def steps(self) -> list[dict[str, Any]]:
    return self.notes("step")

  @property
  def ended(self) -> dict[str, Any]:
    """How the daemon ended it."""
    (note,) = self.notes("ended")
    return note

  @property
  def running(self) -> bool:
    return self._process.poll() is None

  def wait_for_steps(self, n: int = 1) -> PolicyProcess:
    """Wait until it has taken ``n`` more steps."""
    goal = len(self.steps) + n

    def there() -> bool:
      enough = len(self.steps) >= goal
      assert enough or self.running, f"the policy ended after {len(self.steps)} steps"
      return enough
    wait_until(there, f"{n} steps of the policy")
    return self

  def wait(self, timeout: float = 15.0) -> int:
    """Its exit code, once it has ended."""
    return self._process.wait(timeout)

  def interrupt(self) -> None:
    self._process.send_signal(signal.SIGINT)

  def stall(self) -> None:
    """Stop it where it is, its connection still open."""
    self._process.send_signal(signal.SIGSTOP)

  def go_on(self) -> None:
    self._process.send_signal(signal.SIGCONT)

  def kill(self) -> None:
    self._process.kill()
    self._process.wait()


class Rig:
  """A daemon, somebody watching the arm, an operator, and room for policies."""

  def __init__(self, chuckd: Chuckd) -> None:
    self.chuckd   = chuckd
    self.home     = np.array(chuckd.config["arm"]["home"])
    self.lower    = np.array(chuckd.config["arm"]["lower"])
    self.upper    = np.array(chuckd.config["arm"]["upper"])
    self.profiles = chuckd.config["safety"]["profiles"]
    self.policies: list[PolicyProcess] = []
    self._connect()

  def _connect(self) -> None:
    self.operator = self.chuckd.connect()
    self.watch    = Watch(self.chuckd.connect())

  def policy(
    self,
    policy: str,
    *,
    rate_hz: float = 20.0,
    profile: str | None = None,
    think_s: float = 0.0,
    **params: Any,
  ) -> PolicyProcess:
    """Start one of ``policies.py``. It thinks for ``think_s`` before each action."""
    account = self.chuckd.file.with_name(f"policy-{len(self.policies)}.jsonl")
    params  = json.loads(json.dumps(params, default=np.ndarray.tolist))
    process = PolicyProcess(self.chuckd.sock, account, {
      "policy": policy, "rate_hz": rate_hz, "profile": profile, "think_s": think_s, **params})
    self.policies.append(process)
    return process

  def pose(self, **offsets: float) -> np.ndarray:
    """Home, with some joints moved by so many radians."""
    names = ("pan", "lift", "elbow", "wrist", "roll", "jaw")
    q     = self.home.copy()
    for name, value in offsets.items():
      q[names.index(name)] += value
    return q

  def outside(self, tips: np.ndarray, profile: str = "careful") -> np.ndarray:
    """How far each tip is outside the box of a profile, m; 0 inside."""
    box = self.profiles[profile]["workspace"]
    return np.maximum(np.maximum(box["lower"] - tips, tips - box["upper"]), 0.0).max(axis=-1)

  def reboot(self) -> None:
    """Start the daemon again after it has ended."""
    self._disconnect()
    self.chuckd.start()
    self._connect()

  def _disconnect(self) -> None:
    self.operator.close()
    self.watch.close()
    self._check(self.watch.trace())

  def _check(self, trace: Trace) -> None:
    """What no policy, operator or accident may ever bring about."""
    assert (trace.q >= self.lower - 1e-9).all() and (trace.q <= self.upper + 1e-9).all(), "beyond the joint limits"
    fastest = np.max([np.broadcast_to(p["max_velocity"], len(self.home)) for p in self.profiles.values()], axis=0)
    assert (trace.top_speeds() <= 1.1 * fastest).all(), f"faster than any profile allows: {trace.top_speeds()}"

  def close(self) -> None:
    for policy in self.policies:
      policy.kill()
    self._disconnect()
    if self.chuckd.running:
      assert self.chuckd.stop() == 0, "chuckd did not end in order"
