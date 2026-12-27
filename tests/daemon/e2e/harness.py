"""The machinery of the daemon's end-to-end suite.

Three parties meet in every test, as they will on the robot:

- ``chuckd``, the real binary, which owns the arm;
- a policy in a Python process of its own (``policies.py``), which can be
  stalled, interrupted and killed;
- a :class:`Watch`, an onlooker that notes where the arm is and never touches
  it. Tests judge by what it saw, not by what the policy believes.

Nothing here knows what the daemon does inside. The arm is either the daemon's
own fake one, or simulated servos at the end of a serial line, in yet another
process (``Rig.sim``).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from chuck_dreamer.common.fk import FK
from chuck_dreamer.daemon import Daemon

from ..chuckd import ROOT, Chuckd, wait_until
from ..sim_arm import SimArm

STEP_RAD    = 2 * np.pi / 4096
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
  """What the arm did over some time.

  Speeds are means over ``window_s``, accelerations over half of it: long enough
  that some doubt about when something was measured, or done, does not matter. A
  mean over any window obeys the limit of the whole.
  """

  def __init__(self, seen: list[Seen], window_s: float = 0.2) -> None:
    self.window_s = window_s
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

  def velocities(self, window_s: float) -> tuple[np.ndarray, np.ndarray]:
    """``(t, v)``: mean joint velocities over windows of at least ``window_s``."""
    ends  = np.searchsorted(self.at, self.at + window_s)
    first = np.flatnonzero(ends < len(self.at))
    last  = ends[first]
    dt    = self.at[last] - self.at[first]
    return self.at[first], (self.q[last] - self.q[first]) / dt[:, None]

  def top_speeds(self) -> np.ndarray:
    """The highest speed of each joint; zero if this is too short to tell."""
    _, v = self.velocities(self.window_s)
    return np.abs(v).max(axis=0, initial=0.0)

  def top_accelerations(self) -> np.ndarray:
    """The highest acceleration of each joint."""
    at, v = self.velocities(self.window_s / 2)
    later = np.searchsorted(at, at + self.window_s / 2)
    first = np.flatnonzero(later < len(at))
    last  = later[first]
    return np.abs((v[last] - v[first]) / (at[last] - at[first])[:, None]).max(axis=0, initial=0.0)


class Watch:
  """Notes every measurement of the arm, over a connection of its own."""

  def __init__(self, daemon: Daemon, window_s: float) -> None:
    self.window_s = window_s         # for its traces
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
        obs = self._daemon.observe(["joints"])
        t1  = time.monotonic()
        # Not known well enough when it was measured. The next is not far.
        if t1 - t0 > 0.004:
          continue
        at = (t0 + t1) / 2 - obs.age_s["joints"]
        if self._seen:
          last = self._seen[-1]
          # The same measurement again, or one that a longer round trip reordered.
          if at < last.at + 0.005 and np.array_equal(obs["joints"], last.q) and obs.faults == last.faults:
            continue
          at = max(at, last.at)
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
    return Trace([s for s in list(self._seen) if s.at > since], self.window_s)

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

  def __init__(self, sock: Path | str, account: Path, params: dict[str, Any]) -> None:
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


#: What the scripts of tests may use.
IMPORTS = f"""from chuck_dreamer.policies import *
from {__package__}.eyes import *
"""


class Driving:
  """A policy script in a process of its own."""

  def __init__(self, script: Path, sock: Path | str, *args: str) -> None:
    # A shell that runs the tests in the background has them ignore Ctrl-C, and
    # a child inherits that, but not a handler.
    before_us = signal.signal(signal.SIGINT, signal.default_int_handler)
    self.process = subprocess.Popen(
      [sys.executable, str(script), "--socket", str(sock), *args],
      cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    signal.signal(signal.SIGINT, before_us)

  def interrupt(self) -> None:
    self.process.send_signal(signal.SIGINT)

  def ends(self, code: int = 0) -> str:
    """What it said, once it has ended with this exit code."""
    said, _ = self.process.communicate(timeout=30)
    assert self.process.returncode == code, said
    return said


class Rig:
  """A daemon, somebody watching the arm, an operator, and room for policies."""

  def __init__(self, chuckd: Chuckd, sim: SimArm | None = None) -> None:
    self.chuckd   = chuckd
    self.sim      = sim
    #: How far a joint may be from where it was sent. An encoder has 4096 steps
    #: a turn; goals are rounded down to one, positions to the nearest.
    self.within   = 1e-3 if sim is None else 2 * STEP_RAD
    # A command that is late on the serial line, or repeated after a bad answer,
    # makes for a short stretch that is faster than the plan.
    self.window_s = 0.2 if sim is None else 0.4
    #: Set by tests that move the arm by force, past all limits.
    self.pushed   = False
    self.rest     = np.array(chuckd.config["arm"]["rest"])
    self.home     = np.array(chuckd.config["arm"].get("home", self.rest))
    self.lower    = np.array(chuckd.config["arm"]["lower"])
    self.upper    = np.array(chuckd.config["arm"]["upper"])
    self.profiles = chuckd.config["safety"]["profiles"]
    #: Where policies find the daemon.
    self.address: Path | str = chuckd.sock
    self.policies: list[PolicyProcess] = []
    self.driving: list[Driving] = []
    self._connect()

  def _connect(self) -> None:
    self.operator = self.chuckd.connect()
    self.watch    = Watch(self.chuckd.connect(), self.window_s)

  def policy(
    self,
    policy: str,
    *,
    rate_hz: float = 20.0,
    profile: str | None = None,
    think_s: float = 0.0,
    modalities: Sequence[str] = ("joints",),
    recording: Any = False,
    action_space: str = "joints",
    **params: Any,
  ) -> PolicyProcess:
    """Start one of ``policies.py``. It thinks for ``think_s`` before each action."""
    account = self.chuckd.file.with_name(f"policy-{len(self.policies)}.jsonl")
    if policy == "reach":
      params = {"tolerance": self.within, **params}
    params  = json.loads(json.dumps(params, default=np.ndarray.tolist))
    process = PolicyProcess(self.address, account, {
      "policy": policy, "rate_hz": rate_hz, "profile": profile, "think_s": think_s,
      "modalities": list(modalities), "recording": recording, "action_space": action_space, **params})
    self.policies.append(process)
    return process

  def drive(self, script: str | Path, *args: str) -> Driving:
    """Run a policy script: one of ``examples/`` by its path, or the code of one,
    which comes after :data:`IMPORTS`."""
    if isinstance(script, str):
      code   = script
      script = self.chuckd.file.with_name(f"script-{len(self.driving)}.py")
      script.write_text(IMPORTS + code)
    self.driving.append(Driving(script, self.address, *args))
    return self.driving[-1]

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

  def motion(self) -> Trace:
    """What the arm did since it was switched on, as exactly as can be known."""
    if self.sim is None:
      # The fake arm is where the tick before sent it, so that is the time its
      # pose belongs to: a tick may come late. Further apart than this, and the
      # watch has missed one.
      seen = self.watch.trace().seen
      return Trace([replace(s, at=before.at) for before, s in zip(seen, seen[1:]) if s.at - before.at < 0.03],
                   self.window_s)
    real = self.sim.trace()
    return Trace([Seen(t, np.array(q), "", (), None) for t, q in zip(real["t"], real["q"])],
                 self.window_s)

  def assert_no_faults(self, since: float = -np.inf) -> None:
    """The daemon had nothing to complain about."""
    trace  = self.watch.trace(since)
    faults = [s.faults for s in trace.seen if s.faults]
    if self.sim is not None:
      # Where many tests share a computer, a simulated servo may now and then
      # answer too late. That is one measurement less, and no more.
      assert len(faults) <= max(2, 0.03 * len(trace.seen)), f"{len(faults)} of {len(trace.seen)} with faults"
      faults = [f for f in faults if f != ("BUS_ERROR",)]
    assert not faults, f"faults: {set(faults)}"

  def assert_never_moved(self, q: np.ndarray) -> None:
    """In all this time the arm has been at ``q``."""
    seen = self.watch.trace().q
    assert np.ptp(seen, axis=0).max() < 1e-6
    np.testing.assert_allclose(seen[0], q, rtol=0, atol=self.within)

  def reboot(self) -> None:
    """Start the daemon again after it has ended."""
    self._disconnect()
    self.chuckd.start()
    self._connect()

  def _disconnect(self) -> None:
    self.operator.close()
    self.watch.close()
    if self.pushed:
      return
    self._check(self.watch.trace())
    if self.sim is not None:
      self._check(self.motion())

  def _check(self, trace: Trace) -> None:
    """What no policy, operator or accident may ever bring about."""
    slack = 1e-9 if self.sim is None else STEP_RAD
    assert (trace.q >= self.lower - slack).all() and (trace.q <= self.upper + slack).all(), "beyond the joint limits"
    fastest = np.max([np.broadcast_to(p["max_velocity"], len(self.home)) for p in self.profiles.values()], axis=0)
    assert (trace.top_speeds() <= 1.1 * fastest).all(), f"faster than any profile allows: {trace.top_speeds()}"

  def close(self) -> None:
    for policy in self.policies:
      policy.kill()
    for driving in self.driving:
      driving.process.kill()
      driving.process.communicate()
    self._disconnect()
    if self.chuckd.running:
      assert self.chuckd.stop() == 0, "chuckd did not end in order"
