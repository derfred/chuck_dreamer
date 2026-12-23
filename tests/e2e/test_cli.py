"""``python main.py ... run --backend sim`` as a user types it: a real process each time."""

from __future__ import annotations

import json
import re
import shlex
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from .harness import HOME, STEP_RAD, STOPPED, Recording, pose, wait_until

REPO    = Path(__file__).parents[2]
TIMEOUT = 90.0
RIG     = ["-g", "rig=example"]


def _main(*args: str, stdin: str | None = None, script: str = "main.py") -> subprocess.CompletedProcess[str]:
  return subprocess.run([sys.executable, script, *args], cwd=REPO, input=stdin,
                        capture_output=True, text=True, timeout=TIMEOUT)


def _run(log_dir: Path, *args: str, root: list[str] | None = None) -> tuple[Recording, Recording]:
  """A successful sim run; returns its recording and the ground truth."""
  p = _main(*RIG, *(root or []), "run", "--backend", "sim", "--log-dir", str(log_dir), *args)
  assert p.returncode == 0, p.stderr[-3000:]
  return _recordings(log_dir)


def _recordings(log_dir: Path) -> tuple[Recording, Recording]:
  truth   = [p for p in log_dir.glob("*.rrd") if "episode-sim" in p.name]
  episode = [p for p in log_dir.glob("*.rrd") if "episode-sim" not in p.name]
  assert len(truth) == len(episode) == 1
  return Recording(episode[0]), Recording(truth[0])


@pytest.mark.parametrize("policy,params,moves", [
  ("go_to_pose", {"q_goal": pose(pan=0.4), "duration_s": 0.5}, True),
  ("sine_sweep", {"amplitude": 0.2, "freq_hz": 1.0}, True),
  ("poses", {"poses": [[0.3, 0, 0, 0, 0, 0]], "move_s": 0.5, "hold_s": 0.1}, True),
  ("figure_eight", {"period_s": 2.0}, True),
  ("manual", {}, False),
])
def test_every_policy_shorthand_runs(tmp_path, policy, params, moves):
  overrides = [a for k, v in params.items() for a in ("-o", f"runtime.policy.params.{k}={v}")]
  rec, truth = _run(tmp_path, "--policy", policy, "--duration", "1.2", *overrides)
  travel = np.abs(truth.values("sim/state/q") - HOME).max()
  assert travel > 0.1 if moves else travel < 3 * STEP_RAD
  assert rec.texts("control/mode")[-1] in STOPPED
  assert "run --backend sim" in rec.metadata["command"]


def test_ctrl_c_brakes_flushes_and_exits_cleanly(tmp_path):
  log = tmp_path / "stderr.log"
  with log.open("w") as err:
    proc = subprocess.Popen(
      [sys.executable, "main.py", *RIG, "run", "--backend", "sim", "--policy", "sine_sweep", "--log-dir", str(tmp_path / "rrd"),
       "-o", "runtime.status_server.enabled=true", "-o", "runtime.status_server.port=0"],
      cwd=REPO, stdout=subprocess.DEVNULL, stderr=err)
    try:
      url = wait_until(lambda: re.search(r"listening on (http://\S+)", log.read_text()), timeout=TIMEOUT, what="the status server")[1]

      def ticking():
        with urllib.request.urlopen(f"{url}/state", timeout=2.0) as r:
          return json.load(r)["arm"]["ticks"] > 40
      wait_until(ticking, timeout=30.0, what="the loop")
      proc.send_signal(signal.SIGINT)
      assert proc.wait(timeout=30.0) == 0, log.read_text()[-3000:]
    finally:
      proc.kill()
      proc.wait()
  rec, truth = _recordings(tmp_path / "rrd")
  assert rec.texts("control/mode")[-1] in STOPPED
  np.testing.assert_allclose(truth.values("sim/state/qd")[-1], 0.0, atol=1e-6)


def test_no_log_writes_nothing(tmp_path):
  p = _main(*RIG, "run", "--backend", "sim", "--duration", "0.3", "--no-log", "--log-dir", str(tmp_path / "rrd"))
  assert p.returncode == 0, p.stderr[-3000:]
  assert not (tmp_path / "rrd").exists()


def test_a_personal_config_dir_shapes_the_run(tmp_path):
  """Own rig, own box, own profile, as the README describes for a bench."""
  home = pose(pan=0.2)
  conf = tmp_path / "conf"
  for name, body in {
    "rig/bench.yaml":      {"home_qpos": home},
    "safety/my_box.yaml":  {"workspace": [[0.10, -0.25, 0.02], [0.45, 0.25, 0.30]]},
    "profiles/bench.yaml": {"defaults": [{"rig": "bench"}, {"backend": "sim"}, {"safety": "my_box"}],
                            "runtime": {"policy": {"target": "chuck_dreamer.runtime.sources:GoToPose"}}},
  }.items():
    (conf / name).parent.mkdir(parents=True, exist_ok=True)
    (conf / name).write_text(OmegaConf.to_yaml(OmegaConf.create(body)))
  p = _main("--config-dir", str(conf), "-p", "bench", "run", "--duration", "0.4", "--log-dir", str(tmp_path / "rrd"))
  assert p.returncode == 0, p.stderr[-3000:]
  assert "workspace: safety=my_box" in p.stdout
  rec, truth = _recordings(tmp_path / "rrd")
  np.testing.assert_allclose(truth.values("sim/state/q")[-1], home, atol=3 * STEP_RAD)
  assert rec.config.runtime.control_loop.safety.workspace[0][1] == -0.25


def test_a_recording_rebuilds_into_the_same_run(tmp_path):
  first, truth = _run(tmp_path / "a", "--policy", "go_to_pose", "--duration", "1.0", "--seed", "7",
                      "-o", f"runtime.policy.params.q_goal={pose(pan=0.3)}", "-o", "runtime.policy.params.duration_s=0.3",
                      root=["-g", "safety=example_box"])
  p = _main("config", "rebuild", str(first.path))
  assert p.returncode == 0, p.stderr[-3000:]
  args  = shlex.split(p.stdout.strip().splitlines()[-1])
  assert args[:2] == ["python", "main.py"]
  args  = ["run" if a == "<command>" else a for a in args[2:]]
  # An option would lose to the recorded `-o`s; a later `-o` wins.
  again = _main(*args, "-o", f"runtime.logging.dir={tmp_path / 'b'}")
  assert again.returncode == 0, again.stderr[-3000:]

  second, truth2 = _recordings(tmp_path / "b")
  one, two = (OmegaConf.to_container(r.config) for r in (first, second))
  for cfg in (one, two):
    cfg.pop("composition")
    cfg["runtime"]["logging"].pop("dir")
  assert one == two
  np.testing.assert_allclose(truth2.values("sim/state/q")[-1], truth.values("sim/state/q")[-1], atol=2 * STEP_RAD)


@pytest.mark.parametrize("args,message", [
  (["-o", "runtime.policy.params.amplitud=1"], "amplitud"),
  (["-o", "runtime.control_lop.rate_hz=10"], "control_lop"),
  (["-o", "runtime.backend.params.timing={latency: 1}"], "unknown BusTiming"),
  (["-o", "runtime.control_loop.safety.workspace=[[1, 1, 1], [2, 2, 2]]"], "does not contain the arm's home pose"),
], ids=["policy-param", "config-key", "backend-param", "home-outside-box"])
def test_a_bad_setup_fails_with_a_reason_and_records_nothing(tmp_path, args, message):
  p = _main(*RIG, "run", "--backend", "sim", "--duration", "0.3", "--log-dir", str(tmp_path / "rrd"), *args)
  assert p.returncode != 0
  assert message in p.stderr
  assert not (tmp_path / "rrd").exists()


def test_probe_box_dry_run_records_the_home_tip(tmp_path):
  """The lab's box-probing script against the same simulated arm (``--sim``)."""
  out = tmp_path / "box.json"
  p   = _main(*RIG, "--sim", "--out", str(out), "record", script="scripts/lab/probe_box.py",
              stdin="home\nin object corner\nx+\nundo\nq\n")
  assert p.returncode == 0, p.stderr[-3000:]
  points = json.loads(out.read_text())["points"]
  assert [pt["tag"] for pt in points] == ["home", "in"]
  np.testing.assert_allclose(points[0]["tip"], [0.2508, 0.0, 0.1420], atol=2e-3)
