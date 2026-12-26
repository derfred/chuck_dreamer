#!/usr/bin/env python3
"""Find the workspace box by touching its walls with the real arm.

The daemon lets the arm go limp, you move it by hand, and it says where the tip
is: with the kinematics, calibration and frame it later enforces the box in.

SUPPORT THE ARM before starting: it drops. When you are done it holds again
wherever you leave it, unless you say ``--stay-limp``.

  watch   Where the tip is, until Ctrl-C.
  record  Hold the tip somewhere, type a tag and Enter. Tags:

            x- x+ y- y+ z- z+   a hazard on that side (the table is z-, a back
                                plate x-, a camera post on the left y+). The
                                wall goes --clearance inside the worst touch.
            in [note]           a point the task must reach: checked to be in
                                the box, and out of the slowdown margin.
            home                the tip at the rest pose, to see if it needs a
                                funnel.
            (empty)             where the tip is, without keeping it.
            undo                forget the last point.
            box                 the box so far.
            q                   done: print the table for the daemon's config.

          At the end it also writes poses to try the box with, next to --out:

            python main.py -c bench_box_walls.yaml drive    # stops short of each
            python main.py -c bench_box_reach.yaml drive    # gets to each

          Points are kept in --out (JSON) at once. The same --out goes on with
          them.

  python scripts/lab/probe_box.py record --out ~/chuck/bench_box.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from chuck_dreamer.daemon import Daemon, DaemonError
from chuck_dreamer.daemon.__main__ import SOCKET

WALLS  = {"x-": (0, -1), "x+": (0, +1), "y-": (1, -1), "y+": (1, +1), "z-": (2, -1), "z+": (2, +1)}
STILL  = 0.002     # m, how far the tip may wander while it is measured


def mm(p: Any) -> str:
  return "[" + ", ".join(f"{v * 1000:+7.1f}" for v in p) + "] mm"


# -- the box from the points -----------------------------------------------------

def suggest_box(points: list[dict[str, Any]], clearance: float) -> tuple[np.ndarray, np.ndarray]:
  """Its corners, NaN where nothing has been touched yet."""
  lower, upper = np.full(3, np.nan), np.full(3, np.nan)
  for point in points:
    if point["tag"] in WALLS:
      axis, sign = WALLS[point["tag"]]
      if sign < 0:
        lower[axis] = np.fmax(lower[axis], point["tip"][axis] + clearance)
      else:
        upper[axis] = np.fmin(upper[axis], point["tip"][axis] - clearance)
  return lower, upper


def report(points: list[dict[str, Any]], clearance: float, margin: float, funnel: float) -> str:
  """The box, what is wrong with it, and the table for the config."""
  lower, upper = suggest_box(points, clearance)
  missing      = [tag for tag, (axis, sign) in WALLS.items() if np.isnan((lower if sign < 0 else upper)[axis])]
  if missing:
    return f"still to be touched, or at the end of the arm's reach: {' '.join(missing)}"
  if (upper <= lower).any():
    return f"no box: with a clearance of {clearance * 1000:.0f} mm the hazards leave nothing between them"

  out = []
  if (upper - lower <= 2 * margin).any():
    out.append(f"! it is slow everywhere: less than twice the margin of {margin * 1000:.0f} mm across")
  needs_funnel = False
  for point in points:
    tip = np.asarray(point["tip"])
    gap = float(np.minimum(tip - lower, upper - tip).min())
    if point["tag"] == "in":
      state = "OUTSIDE" if gap < 0 else "in the slowdown margin" if gap < margin else "fine"
      out.append(f"in {point['note'] or '-'}: {state}, {gap * 1000:+.0f} mm to the nearest wall")
    elif point["tag"] == "home":
      needs_funnel = gap < 0

  corner = lambda p: "[" + ", ".join(f"{v:.3f}" for v in p) + "]"     # noqa: E731
  out += ["", f"# Probed {time.strftime('%Y-%m-%d')}, {clearance * 1000:.0f} mm inside the hazards.",
          "[safety.profiles.careful.workspace]", f"lower = {corner(lower)}", f"upper = {corner(upper)}",
          f"margin_m = {margin:.3f}"]
  if needs_funnel:
    out.append(f"funnel_m = {funnel:.3f}         # the rest pose is outside")
  return "\n".join(out)


def poses_to_try(points: list[dict[str, Any]]) -> dict[str, list[list[float]]]:
  """The worst touch of each wall, where the box has to stop the arm short, and
  the points it has to get to."""
  walls = []
  for tag, (axis, sign) in WALLS.items():
    if touches := [p for p in points if p["tag"] == tag]:
      walls.append((max if sign < 0 else min)(touches, key=lambda p: p["tip"][axis])["q"])
  return {"walls": walls, "reach": [p["q"] for p in points if p["tag"] == "in"]}


def write_poses(points: list[dict[str, Any]], out: Path) -> None:
  for name, poses in poses_to_try(points).items():
    if poses:
      rows = "\n".join("        - [" + ", ".join(f"{v:.4f}" for v in q) + "]" for q in poses)
      path = out.with_name(f"{out.stem}_{name}.yaml")
      path.write_text(f"""# Joint poses found by probe_box.py, rad.
policies:
  policy:
    target: "chuck_dreamer.policies.sources:PoseSequence"
    params:
      relative: false
      move_s: 6.0
      hold_s: 3.0
      poses:
{rows}
""")
      print(f"# {name}: {path}")


# -- the arm -----------------------------------------------------------------------

def measure(daemon: Daemon, for_s: float) -> tuple[np.ndarray, np.ndarray, float]:
  """Mean tip, m, and joints, rad, and how far the tip wandered, m."""
  tips, joints = [], []
  until = time.monotonic() + for_s
  while True:
    obs = daemon.observe(["tip/arm", "joints"])
    tips.append(obs["tip/arm"])
    joints.append(obs["joints"])
    if time.monotonic() >= until:
      return np.mean(tips, axis=0), np.mean(joints, axis=0), float(np.ptp(tips, axis=0).max())
    time.sleep(0.03)


def watch(daemon: Daemon) -> None:
  try:
    while True:
      tip, _, _ = measure(daemon, 0.0)
      print(f"\r  {mm(tip)}   ", end="", flush=True)
      time.sleep(0.1)
  except KeyboardInterrupt:
    print()


def record(daemon: Daemon, args: argparse.Namespace) -> None:
  out    = Path(args.out).expanduser()
  points = json.loads(out.read_text())["points"] if out.exists() else []
  if points:
    print(f"going on with the {len(points)} points of {out}")

  def save() -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"points": points}, indent=1))

  print("x- x+ y- y+ z- z+ | in [note] | home | undo | box | q    (empty: show the tip)")
  while True:
    try:
      tag, _, note = input("tag> ").strip().partition(" ")
    except (EOFError, KeyboardInterrupt):
      print()
      break
    if tag == "q":
      break
    if tag == "box":
      print(report(points, args.clearance, args.margin, args.funnel))
      continue
    if tag == "undo":
      if points:
        gone = points.pop()
        print(f"  forgot {gone['tag']} {mm(gone['tip'])}")
        save()
      continue
    if tag not in ("", "in", "home", *WALLS):
      print(f"  no tag {tag!r}")
      continue
    tip, joints, wandered = measure(daemon, 0.5)
    if tag == "":
      print(f"  tip {mm(tip)}")
    elif wandered > STILL:
      print(f"  ! not kept: the tip moved by {wandered * 1000:.1f} mm. Hold still and repeat.")
    else:
      points.append({"tag": tag, "note": note, "tip": tip.tolist(), "q": joints.tolist()})
      save()
      print(f"  {len(points)}: {tag} {note} {mm(tip)}")
  print(report(points, args.clearance, args.margin, args.funnel))
  write_poses(points, out)


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--socket", default=os.environ.get("CHUCKD_SOCKET", SOCKET), help="of the daemon")
  ap.add_argument("--stay-limp", action="store_true", help="do not have the arm hold at the end")
  ap.add_argument("--out", default="probe_box.json", help="file of the points")
  ap.add_argument("--clearance", type=float, default=0.02, help="from a hazard to the wall, m")
  ap.add_argument("--margin", type=float, default=0.05, help="slowdown margin to suggest, m")
  ap.add_argument("--funnel", type=float, default=0.03, help="funnel_m to suggest if the rest pose is outside")
  ap.add_argument("mode", choices=("watch", "record"))
  args = ap.parse_args()
  try:
    with Daemon(args.socket) as daemon:
      stop = daemon.status()["estop"]
      if stop is not None:
        print(f"this clears e-stop {stop['id']}: {stop['reason']}")
      input("The arm will drop. Support it, then press Enter. ")
      daemon.limp(None if stop is None else stop["id"])
      try:
        if args.mode == "watch":
          watch(daemon)
        else:
          record(daemon, args)
      finally:
        if not args.stay_limp:
          daemon.hold()
          print("the arm holds where it is")
  except (DaemonError, OSError) as e:
    print(e, file=sys.stderr)
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
