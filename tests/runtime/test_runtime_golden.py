"""The control loop and workspace limiter against recorded reference runs.

``golden/control_loop.npz`` was recorded from the pure-Python control loop
at commit dfcd848, the last one before the control path moved to Rust. Every
run is driven by a scripted backend with a scripted clock, so what the loop
commands does not depend on how fast the machine is: the same script must give
the same commands, telemetry and events.

``python -m tests.runtime.test_runtime_golden OUT.npz`` records the file again,
from whatever implementation is checked out.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from chuck_dreamer.policy import Action
from chuck_dreamer.runtime.backend import FakeBackend
from chuck_dreamer.runtime.control_channel import ControlChannel
from chuck_dreamer.runtime.control_loop import ControlLoop
from chuck_dreamer.runtime.control_state import ControlState, FaultFlags
from chuck_dreamer.runtime.telemetry import TelemetryQueue
from chuck_dreamer.runtime.workspace import WorkspaceBox, WorkspaceFunnel, WorkspaceLimiter, build_ee_tracker

GOLDEN = Path(__file__).parent / "golden" / "control_loop.npz"

_N     = 6
_LOWER = np.array([-1.92, -1.80, -1.69, -1.66, -2.74, -0.17])
_UPPER = np.array([1.92, 1.75, 1.70, 1.66, 2.84, 1.75])
_REST  = np.array([0.0, -1.75, 1.6, 1.2, 0.0, 0.0])          # folded, tip short of the box
_BOX   = [[0.22, -0.15, 0.0], [0.40, 0.15, 0.20]]
_IN    = [np.array([0.0, -0.6, 0.9, 0.6, 0.0, 0.0]),         # tips inside the box
          np.array([0.4, -0.4, 0.7, 0.6, 0.0, 0.5]),
          np.array([-0.4, -0.2, 0.4, 0.8, 0.0, 0.0])]
_TICKS = 400

SCENARIOS = ["free-0", "box-1", "breach-0"]


class _Obs:
  def __init__(self, t):
    self.t = t


class _ScriptedBackend(FakeBackend):
  """An arm that lags its command, on a clock and a fault schedule of its own.

  Requests to the loop are made from inside ``read_state``, i.e. at a known
  tick; they pass ``timeout=0`` because the loop is waiting for this very call.
  """

  def __init__(self, scenario: str) -> None:
    kind, seed    = scenario.split("-")
    super().__init__(_N, lower=_LOWER, upper=_UPPER, q_init=_REST if kind != "free" else np.zeros(_N))
    self.kind     = kind
    self.rng      = np.random.default_rng(int(seed))
    self.i        = -1                       # -1 is the priming read
    self.now      = 100.0
    self.meas     = self.home_qpos
    self.goal     = self.meas.copy()
    self.target   = self.meas.copy()
    self.writes: list[tuple[int, np.ndarray]] = []
    self.done     = threading.Event()
    self.loop: ControlLoop
    self.channel: ControlChannel

  def write_positions(self, q):
    self.goal = np.asarray(q, dtype=np.float64).copy()
    self.writes.append((self.i, self.goal))

  def _publish(self, q):
    self.target = np.asarray(q, dtype=np.float64)
    self.channel.publish(Action(_Obs(self.now - 100.0), q=self.target, t_created=self.now - 0.004))

  def _script(self):
    i, rng = self.i, self.rng
    if self.kind == "free":
      if i % 5 == 0 and not 180 <= i < 200:
        # Small moves with reversals and zero components, now and then a jump
        # past the joint limits.
        step = rng.normal(0.0, 0.25, _N) * (rng.random(_N) < 0.8)
        self._publish(self.target + step if rng.random() < 0.9 else rng.uniform(-2.5, 2.5, _N))
    else:
      if i % 5 == 0 and i < 200:
        goal = [*_IN, _REST][(i // 50) % 4]
        self._publish(self.target + np.clip(goal - self.target, -0.25, 0.25))
      if i % 5 == 0 and i >= 200:            # lean on the walls
        self._publish(self.target + rng.normal(0.0, 0.15, _N))
    if i == 120:
      self.loop.stop_for_shutdown(timeout=0.0)
    if i == 150:
      self.loop.release(timeout=0.0)
    if i == 230:
      self.loop.request_estop(timeout=0.0, reason="scripted")
    if i == 250:
      self.loop.release(timeout=0.0)
    if self.kind == "breach":
      if i in (90, 300):                     # shoved out of the box
        self.meas = np.array([1.2, 0.3, 0.2, 0.0, 0.0, 0.0])
      if i == 100:                           # still outside: must latch again
        self.loop.release(timeout=0.0)
      if i == 110:
        self.meas = _REST.copy()
        self.loop.release(timeout=0.0)

  def read_state(self, budget_s=math.inf):
    del budget_s
    if self.i >= 0:
      self.now += float(self.rng.choice([0.02, self.rng.uniform(0.01, 0.12)], p=[0.85, 0.15]))
      self._script()
    # In a breach nothing is written, so the arm stays where it was shoved.
    hold      = self.kind == "breach" and (90 <= self.i < 110 or self.i >= 300)
    self.meas = self.meas if hold else self.meas + 0.6 * (self.goal - self.meas)
    faults, q_age = FaultFlags.NONE, 0.0
    if 40 <= self.i < 52:                    # a starved read that ages out
      q_age  = 0.02 * (self.i - 39)
      faults = FaultFlags.READ_STARVED | (FaultFlags.STALE_Q if q_age > 0.1 else FaultFlags.NONE)
    if self.i in (60, 61):
      faults = FaultFlags.OVER_TEMP
    self.i += 1
    if self.i > _TICKS + 2:
      self.done.set()
    return ControlState(
      now=self.now, q=self.meas.copy(), q_age=q_age, faults=faults,
      load=np.linspace(-0.5, 0.5, _N), volt=np.linspace(11.0, 12.0, _N))


def _cfg(kind: str):
  safety = {"max_velocity": 1.5, "max_acceleration": 6.0, "coast_to_stop_time": 0.1}
  if kind != "free":
    safety |= {"workspace": _BOX, "workspace_funnel_m": 0.03, "workspace_margin_m": 0.03,
               "workspace_inset_m": 0.002, "workspace_breach_tol_m": 0.003}
  return OmegaConf.create({
    "policy_rate_hz": 10,
    # Fast wall-clock pacing; the planner only sees the scripted clock.
    "control_loop": {"rate_hz": 1000.0, "safety": safety, "read": {"budget_s": "max", "stale_hold_s": 0.1}},
  })


def _stack(rows, name, width):
  return np.array([np.full(width, np.nan) if getattr(r, name) is None else getattr(r, name) for r in rows])


def run_scenario(name: str) -> dict[str, np.ndarray]:
  backend         = _ScriptedBackend(name)
  backend.channel = ControlChannel()
  telemetry       = TelemetryQueue()
  loop            = ControlLoop(_cfg(backend.kind), backend, backend.channel, telemetry)
  backend.loop    = loop
  loop.start()
  assert backend.done.wait(20.0), "the scripted run did not finish"
  loop.stop()

  records = [r for r in telemetry.drain() if r.tick < _TICKS]
  rows    = [r for r in records if not r.event]
  assert [r.tick for r in rows] == list(range(_TICKS))
  # Overruns are about this machine, not about the script.
  events  = [[r.tick, r.event, r.detail] for r in records if r.event and r.event != "control_overrun"]
  writes  = [(i, q) for i, q in backend.writes if i <= _TICKS]
  out     = {
    "events":      np.array(json.dumps(events)),
    "modes":       np.array(json.dumps([r.mode for r in rows])),
    "write_ticks": np.array([i for i, _ in writes]),
    "writes":      np.array([q for _, q in writes]),
  }
  for field in ("dt", "clamped", "stale", "action_age_s", "q_age", "faults", "ws_scale", "ws_breach_m", "volt_min"):
    out[field] = np.array([float(getattr(r, field)) for r in rows])
  for field, width in (("q_meas", _N), ("q_cmd", _N), ("target", _N), ("load", _N), ("ee_pos", 3)):
    out[field] = _stack(rows, field, width)
  return out


def _limiter(kind: str) -> WorkspaceLimiter:
  tracker = build_ee_tracker(OmegaConf.create({}))
  box     = WorkspaceBox.from_corners(*_BOX)
  region  = box if kind == "box" else WorkspaceFunnel(box, home=tracker(_REST), radius_m=0.03)
  return WorkspaceLimiter(tracker, region, margin_m=0.05, inset_m=0.002, breach_tol_m=0.003)


def record_limiter(kind: str) -> dict[str, np.ndarray]:
  """Random walks that press the tip against the envelope from the inside."""
  lim  = _limiter(kind)
  rng  = np.random.default_rng(1)
  rows = []
  for i in range(16):
    q     = _REST if kind == "funnel" and i % 2 else _IN[i % 3]
    drift = rng.normal(0.0, 0.03, _N)
    for _ in range(30):
      cmd       = q + drift + rng.normal(0.0, 0.01, _N)
      out, info = lim.limit(q, cmd)
      rows.append((q, cmd, out, info.scale, info.breach_m, info.breached))
      if info.breached:
        break
      q = out + rng.normal(0.0, 0.01, _N)
  cols = list(zip(*rows, strict=True))
  return dict(zip(("q_meas", "q_cmd", "out", "scale", "breach_m", "breached"), map(np.array, cols), strict=True))


# -- the tests ----------------------------------------------------------------


@pytest.fixture(scope="module")
def golden():
  with np.load(GOLDEN) as f:
    return dict(f)


def _of(golden, prefix):
  return {k.removeprefix(prefix + "/"): v for k, v in golden.items() if k.startswith(prefix + "/")}


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_loop_commands_what_the_recorded_run_did(golden, name):
  want, got = _of(golden, name), run_scenario(name)
  assert got.keys() == want.keys()
  assert json.loads(str(got["events"])) == json.loads(str(want["events"]))
  assert json.loads(str(got["modes"])) == json.loads(str(want["modes"]))
  for key in want.keys() - {"events", "modes"}:
    np.testing.assert_allclose(got[key], want[key], rtol=0, atol=1e-7, err_msg=key)


def test_the_recorded_runs_cover_the_interesting_ticks(golden):
  """The comparison above is only worth something if the runs go somewhere."""
  runs   = [_of(golden, n) for n in SCENARIOS]
  modes  = {m for r in runs for m in json.loads(str(r["modes"]))}
  events = [e for r in runs for _, e, _ in json.loads(str(r["events"]))]
  assert modes == {"normal", "braking", "braked", "estop"}
  assert events.count("workspace_breach") == 3
  assert {"estop", "mode_change", "read_degraded"} <= set(events)
  scale = np.concatenate([r["ws_scale"] for r in runs])
  assert np.any((scale > 0) & (scale < 1)) and np.any(scale == 0)
  assert any(np.any(r["stale"] > 0) for r in runs)
  assert any(np.any((r["clamped"] > 0) & (r["ws_scale"] == 1)) for r in runs)
  assert any(len(r["writes"]) < _TICKS for r in runs)       # breached ticks write nothing


@pytest.mark.parametrize("kind", ["box", "funnel"])
def test_the_limiter_reproduces_the_recorded_steps(golden, kind):
  want = _of(golden, f"limiter-{kind}")
  lim  = _limiter(kind)
  for i, (q, cmd) in enumerate(zip(want["q_meas"], want["q_cmd"], strict=True)):
    out, info = lim.limit(q, cmd)
    assert info.breached == want["breached"][i]
    assert info.breach_m == pytest.approx(want["breach_m"][i], abs=1e-12)
    assert info.scale == pytest.approx(want["scale"][i], abs=1e-9)
    np.testing.assert_allclose(out, want["out"][i], rtol=0, atol=1e-8)
  assert np.any(want["breached"]) and np.any(want["scale"] == 1.0)
  assert np.any((want["scale"] > 0) & (want["scale"] < 1))


if __name__ == "__main__":
  logging.disable(logging.CRITICAL)
  runs  = {n: run_scenario(n) for n in SCENARIOS}
  runs |= {f"limiter-{k}": record_limiter(k) for k in ("box", "funnel")}
  np.savez_compressed(sys.argv[1], **{f"{n}/{k}": v for n, r in runs.items() for k, v in r.items()})
