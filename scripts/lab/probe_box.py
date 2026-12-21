#!/usr/bin/env python3
"""Find the workspace box by touching its walls with the real SO-101 follower.

Torque is switched OFF right after connecting: you move the arm by hand and the
script reads the tip through the same ``FeetechBackend`` + FK the runtime uses
(same calibration, same ``runtime.fk`` correction, same frame: arm base,
metres). So a box built from these numbers means the same thing as the
``ws_breach_m`` / ``ee_pos`` the control loop reports.

SUPPORT THE ARM before starting: it goes limp.

Config selection works like ``main.py``: ``--config-dir``, ``-p``, ``-g``,
``-c``, ``-o``. The rig variant supplies port, calibration id and home pose.

Modes:

  watch   Live tip readout (mm, arm frame). Ctrl-C to stop.
  record  Prompted capture. Hold the tip where you want and type a tag + Enter;
          the tip is averaged over ~0.5 s and stored. Tags:

            x- x+ y- y+ z- z+   a hazard on that side of the box (table
                                surface = z-, back plate = x-, camera post on
                                the left = y+, ...). The box wall goes
                                --clearance inside the most restrictive touch.
            in                  a point the task must reach (object area
                                corners, push start/end). Checked to be inside
                                the box and outside the slowdown margin.
            home                the tip at the rest pose (for the funnel check).
            (empty)             just print the current tip, store nothing.
            undo                drop the last stored point.
            box                 print the box the points so far give.
            q                   finish: print the box + YAML, save JSON.

          Points are appended to --out (JSON) as you go, so a crash loses
          nothing; re-running with the same --out continues the session.

Example:

  python scripts/lab/probe_box.py --config-dir ~/chuck -g rig=bench record \\
      --out ~/chuck/probe/bench_box.json --clearance 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

WALLS = {"x-": (0, -1), "x+": (0, +1), "y-": (1, -1), "y+": (1, +1), "z-": (2, -1), "z+": (2, +1)}
AXES  = "xyz"


# -- hardware ----------------------------------------------------------------


def _compose(args):
  from chuck_dreamer.config import load_composed

  groups = list(args.group)
  if args.sim:
    groups.append("backend=sim")
  elif not any(g.startswith("backend=") for g in groups):
    groups.append("backend=feetech")
  # The probe never commands motion and must run before any box exists.
  overrides = [*args.override, "runtime.control_loop.safety.workspace=null"]
  return load_composed(
    list(args.config) or None, overrides,
    profile=args.profile, groups=groups, config_dirs=list(args.config_dir),
  ).cfg


def _build(args):
  from omegaconf import OmegaConf

  from chuck_dreamer.runtime.workspace import build_ee_tracker

  cfg    = _compose(args)
  b      = cfg.runtime.backend
  params = OmegaConf.to_container(b.get("params") or {}, resolve=True)
  assert isinstance(params, dict)
  if args.port:
    params["port"] = args.port
  if not args.sim:
    if not params.get("port"):
      sys.exit("no serial port: choose a rig (-g rig=<name>), set CHUCK_FOLLOWER_PORT, or pass --port")
    if not params.get("calibration_id"):
      print("[warn] no calibration_id in the rig: lerobot looks for 'None.json'. "
            "Use the id you calibrated/teleop with, or the angles are meaningless.")
    # Never run lerobot's interactive calibration from here: a mismatch should
    # be seen, not papered over mid-probe.
    params["calibrate"] = False
  if params.get("home_qpos") is None:
    sys.exit("no home_qpos: choose a rig (-g rig=<name>) that sets runtime.rig.home_qpos")

  from importlib import import_module
  mod, _, name = str(b.target).partition(":")
  backend = getattr(import_module(mod), name).from_config(cfg, **params)
  return cfg, backend, build_ee_tracker(cfg.runtime)


def _go_limp(backend) -> None:
  bus = getattr(getattr(backend, "_follower", None), "bus", None)
  if bus is not None and hasattr(bus, "disable_torque"):
    bus.disable_torque()
    print("torque OFF -- the arm is limp, move it by hand.")
  else:
    print("[sim] no torque to disable; the simulated arm stays where it is.")


def _tip(backend, tracker, n: int = 1, dt: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
  """Mean tip (m) and q over ``n`` reads, plus the tip's spread (m, max axis std)."""
  qs, ps = [], []
  for _ in range(n):
    q = backend.read_state().q
    qs.append(q)
    ps.append(tracker(q))
    if dt:
      time.sleep(dt)
  ps_a = np.asarray(ps)
  return ps_a.mean(axis=0), np.mean(qs, axis=0), float(ps_a.std(axis=0).max())


def _mm(p) -> str:
  return "[" + ", ".join(f"{v * 1000:+7.1f}" for v in p) + "] mm"


# -- box from points ---------------------------------------------------------


def suggest_box(points: list[dict], clearance: float):
  """Per-axis bounds from tagged hazard touches, ``None`` where no touch yet."""
  lower: list[float | None] = [None, None, None]
  upper: list[float | None] = [None, None, None]
  for pt in points:
    if pt["tag"] not in WALLS:
      continue
    axis, sign = WALLS[pt["tag"]]
    v = pt["tip"][axis]
    if sign < 0:   # wall below/behind: the box starts clearance above the highest touch
      lower[axis] = v + clearance if lower[axis] is None else max(lower[axis], v + clearance)
    else:
      upper[axis] = v - clearance if upper[axis] is None else min(upper[axis], v - clearance)
  return lower, upper


def report(points: list[dict], clearance: float, margin: float, funnel: float | None) -> None:
  lower, upper = suggest_box(points, clearance)
  print(f"\nbox from {sum(p['tag'] in WALLS for p in points)} hazard touches "
        f"(clearance {clearance * 1000:.0f} mm):")
  for i, a in enumerate(AXES):
    lo = "  ???  " if lower[i] is None else f"{lower[i]:+.3f}"
    hi = "  ???  " if upper[i] is None else f"{upper[i]:+.3f}"
    print(f"  {a}: {lo} .. {hi} m")
  missing = [f"{a}{s}" for i, a in enumerate(AXES) for s, v in (("-", lower[i]), ("+", upper[i])) if v is None]
  if missing:
    print(f"  missing walls: {' '.join(missing)} -- touch something on those sides (or a reach limit).")
    return
  lo, hi = np.asarray(lower), np.asarray(upper)
  if np.any(hi - lo <= 2 * margin):
    print(f"  ! box is not wider than 2x the slowdown margin ({margin * 1000:.0f} mm) on some axis: "
          f"the arm would crawl everywhere. Lower workspace_margin_m or re-probe.")
  if np.any(hi <= lo):
    print("  ! box is empty on some axis: the hazards overlap after clearance.")
    return

  for pt in points:
    if pt["tag"] != "in":
      continue
    p   = np.asarray(pt["tip"])
    gap = float(np.min(np.minimum(p - lo, hi - p)))
    state = "OUTSIDE" if gap < 0 else ("inside, in slowdown margin" if gap < margin else "inside")
    print(f"  in-point {pt.get('note') or ''} {_mm(p)}: {state} (nearest wall {gap * 1000:+.0f} mm)")

  homes = [pt for pt in points if pt["tag"] == "home"]
  need_funnel = False
  if homes:
    p   = np.asarray(homes[-1]["tip"])
    out = float(np.max(np.maximum(np.maximum(lo - p, p - hi), 0.0)))
    if out > 0:
      need_funnel = True
      print(f"  home tip {_mm(p)} is {out * 1000:.0f} mm outside the box: a home funnel is needed.")
    else:
      print(f"  home tip {_mm(p)} is inside the box: no funnel needed.")

  f = funnel if funnel is not None else 0.03
  print("\n# ---- paste into <config dir>/safety/<name>.yaml ----")
  print(f"# Probed {time.strftime('%Y-%m-%d')}: hazards inset by {clearance * 1000:.0f} mm. Arm frame, metres.")
  print(f"workspace: [[{lo[0]:.3f}, {lo[1]:.3f}, {lo[2]:.3f}], [{hi[0]:.3f}, {hi[1]:.3f}, {hi[2]:.3f}]]")
  print(f"workspace_margin_m: {margin:.3f}")
  if need_funnel or funnel is not None:
    print(f"workspace_funnel_m: {f:.3f}")
  print("# ----------------------------------------------------")


# -- modes -------------------------------------------------------------------


def cmd_watch(backend, tracker, rate_hz: float) -> None:
  print("Ctrl-C to stop.\n        tip x/y/z (arm frame)")
  try:
    while True:
      p, _, _ = _tip(backend, tracker)
      print(f"\r  {_mm(p)}   ", end="", flush=True)
      time.sleep(1.0 / rate_hz)
  except KeyboardInterrupt:
    print()


def cmd_record(backend, tracker, args) -> None:
  out = Path(args.out).expanduser()
  points: list[dict] = json.loads(out.read_text())["points"] if out.exists() else []
  if points:
    print(f"continuing {out}: {len(points)} points already stored")

  def save() -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"points": points, "clearance": args.clearance}, indent=1))

  print("tags: x- x+ y- y+ z- z+ | in [note] | home | undo | box | q   (empty line: show tip)")
  while True:
    try:
      line = input("tag> ").strip()
    except (EOFError, KeyboardInterrupt):
      print()
      break
    tag, _, note = line.partition(" ")
    if tag == "q":
      break
    if tag == "box":
      report(points, args.clearance, args.margin, args.funnel)
      continue
    if tag == "undo":
      if points:
        print(f"dropped {points.pop()}")
        save()
      continue
    p, q, spread = _tip(backend, tracker, n=10, dt=0.05)
    if tag == "":
      print(f"  tip {_mm(p)}")
      continue
    if tag not in WALLS and tag not in ("in", "home"):
      print(f"  unknown tag {tag!r}")
      continue
    if spread > 0.002:
      print(f"  ! tip moved {spread * 1000:.1f} mm during the capture: hold still and repeat. Not stored.")
      continue
    points.append({"tag": tag, "note": note, "tip": p.tolist(), "q": q.tolist(), "t": time.time()})
    save()
    print(f"  stored #{len(points)} {tag} {note} tip {_mm(p)}")
  save()
  report(points, args.clearance, args.margin, args.funnel)
  print(f"\npoints saved to {out}")
  write_test_overlays(points, out)


def _pose_overlay(poses: list[list[float]], comment: str, move_s: float) -> str:
  rows = "\n".join("        - [" + ", ".join(f"{v:+.4f}" for v in q) + "]" for q in poses)
  return (f"# {comment}\n# Absolute joint targets recorded by probe_box.py (radians, follower order).\n"
          "runtime:\n  policy:\n    target: \"chuck_dreamer.runtime.sources:PoseSequence\"\n"
          f"    params:\n      relative: false\n      move_s: {move_s}\n      hold_s: 3.0\n"
          f"      poses:\n{rows}\n")


def write_test_overlays(points: list[dict], out: Path) -> None:
  """Overlay files (-c) that drive the arm at what was probed, for validation.

  walls: per wall, the most restrictive hazard touch -- the arm is commanded
  *to the hazard* and must stop ``clearance`` short of it. reach: every
  ``in`` point -- the arm must get there.
  """
  walls = []
  for tag, (axis, sign) in WALLS.items():
    touches = [p for p in points if p["tag"] == tag]
    if touches:
      worst = (max if sign < 0 else min)(touches, key=lambda p: p["tip"][axis])
      walls.append(worst["q"])
  reach = [p["q"] for p in points if p["tag"] == "in"]
  for name, poses, comment in (
    ("walls", walls, "Wall test: each pose is a hazard touch; the box must stop the tip short of it."),
    ("reach", reach, "Reach test: each pose is a point the task needs; the arm must get there."),
  ):
    if poses:
      path = out.with_name(f"{out.stem}_{name}.yaml")
      path.write_text(_pose_overlay(poses, comment, move_s=6.0))
      print(f"wrote {path} ({len(poses)} poses)")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config-dir", action="append", default=[], help="personal config dir (repeatable)")
  ap.add_argument("-p", "--profile", default=None)
  ap.add_argument("-g", "--group", action="append", default=[], help="group=variant (repeatable)")
  ap.add_argument("-c", "--config", action="append", default=[], help="YAML overlay (repeatable)")
  ap.add_argument("-o", "--override", action="append", default=[], help="key=value (repeatable)")
  ap.add_argument("--port", help="serial port (overrides the rig's)")
  ap.add_argument("--sim", action="store_true", help="dry run against the simulated SO-101")
  ap.add_argument("--rate", type=float, default=10.0, help="watch refresh rate, Hz")
  ap.add_argument("--out", default="probe_box.json", help="record: points file (JSON)")
  ap.add_argument("--clearance", type=float, default=0.02, help="record: wall inset from a hazard touch, m")
  ap.add_argument("--margin", type=float, default=0.05, help="record: slowdown margin to suggest, m")
  ap.add_argument("--funnel", type=float, default=None, help="record: funnel half-width to suggest, m")
  ap.add_argument("mode", choices=("watch", "record"))
  args = ap.parse_args()

  _, backend, tracker = _build(args)
  backend.start()
  try:
    _go_limp(backend)
    if args.mode == "watch":
      cmd_watch(backend, tracker, args.rate)
    else:
      cmd_record(backend, tracker, args)
  finally:
    backend.stop()


if __name__ == "__main__":
  main()
