"""Watch and stop the arm from a shell, whoever is driving it:

    python -m chuck_dreamer.daemon status
    python -m chuck_dreamer.daemon stop hand in the way
    python -m chuck_dreamer.daemon release 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import Daemon, DaemonError, Robot
from .protocol import SOCKET


def describe(status: dict[str, Any]) -> str:
  """What an operator wants to know, a line each."""
  going = f" to its {status['returning']} pose" if status["returning"] else ""
  lines = [("arm", status["mode"] + going + (", paused" if status["paused"] else ""))]
  if status["failure"]:
    lines.append(("failure", f"{status['failure']}; restart the daemon"))
  if status["faults"]:
    lines.append(("faults", ", ".join(status["faults"])))
  if stop := status["estop"]:
    where = f", the tip is {stop['breach']['outside_by_m']:.3f} m outside its box" if stop["breach"] else ""
    lines.append(("e-stop", f"{stop['id']}: {stop['reason']}{where}"))
  if session := status["session"]:
    record = f", recorded to {session['recording']}" if session["recording"] else ""
    lines.append(("session", f"{session['id']}: {session['client']} for {session['held_s']:.0f} s{record}"))
  elif last := status["last_session"]:
    lines.append(("session", f"none; the last, {last['id']}: {last['client']}, {last['reason']}"))
  else:
    lines.append(("session", "none yet"))
  lines.append(("profile", status["profile"]))
  for name, camera in status["cameras"].items():
    age = "no image yet" if camera["age_s"] is None else f"last image {camera['age_s']:.2f} s ago"
    lines.append((name, age + (f"; {camera['trouble']}" if camera["trouble"] else "")))
  if leader := status["leader"]:
    lines.append(("leader", f"last answer {leader['age_s']:.2f} s ago" + (f"; {leader['trouble']}" if leader["trouble"] else "")))
  return "\n".join(f"{what:<9} {text}" for what, text in lines)


def parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(prog="python -m chuck_dreamer.daemon", description="Watch and stop the arm.")
  ap.add_argument("--socket", default=os.environ.get("CHUCKD_SOCKET", SOCKET),
                  help=f"of the daemon, or tcp://host:port; by default $CHUCKD_SOCKET, or {SOCKET}")
  ap.add_argument("--token-file", type=Path, help="for a daemon on another computer; or put the token in $CHUCKD_TOKEN")
  ap.add_argument("--json", action="store_true", help="print the daemon's answer as it is")
  sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")
  sub.add_parser("status", help="how the arm is, and who drives it")
  sub.add_parser("info", help="what the daemon offers to policies")
  sub.add_parser("pause", help="brake and hold; the policy goes on after resume")
  sub.add_parser("resume", help="let a paused policy go on")
  sub.add_parser("end", help="end the session, whoever holds it")
  stop = sub.add_parser("stop", help="e-stop: freeze the arm, end the session")
  stop.add_argument("reason", nargs="*", help="for the others to read")
  release = sub.add_parser("release", help="clear an e-stop; the arm goes on holding")
  release.add_argument("estop", type=int, help="its number, from status")
  limp = sub.add_parser("limp", help="take the torque off, to move the arm by hand. IT DROPS: support it")
  limp.add_argument("estop", type=int, nargs="?", help="the number of the e-stop this clears, if there is one")
  for pose, what in (("home", "home pose, where experiments start"), ("rest", "rest pose, where it can go limp")):
    go = sub.add_parser(pose, help=f"send the arm to its {what}. IT MOVES, slowly, in any state, box or not, and ends the session")
    go.add_argument("estop", type=int, nargs="?", help="the number of the e-stop this clears, if there is one")
  sub.add_parser("hold", help="have an arm that is limp, or going home or to its rest pose, hold the pose it is in")
  sub.add_parser("reload", help="read the config file again; pause the policy first, if there is one")
  return ap


def run(daemon: Daemon, args: argparse.Namespace) -> dict[str, Any]:
  match args.command:
    case "info":
      return daemon.info
    case "stop":
      return daemon.estop(" ".join(args.reason) or "requested from a shell")
    case "end":
      daemon.end_session(force=True)
      return daemon.status()
    case "reload":
      return {"changed": daemon.reload()}
    case "release" | "limp":
      return dict(getattr(daemon, args.command)(args.estop))
    case "home" | "rest":
      return daemon.return_to(args.command, args.estop)
    case simple:                     # status, pause, resume, hold
      return dict(getattr(daemon, simple)())


def main(argv: list[str] | None = None) -> int:
  args = parser().parse_args(argv)
  try:
    token = args.token_file and args.token_file.read_text().strip()
  except OSError as e:
    print(f"no token: {e}", file=sys.stderr)
    return 2
  try:
    with Daemon(args.socket, token=token) as daemon:
      answer = run(daemon, args)
  except DaemonError as e:
    print(f"refused: {e}", file=sys.stderr)
    return 1
  except OSError as e:
    print(f"no daemon on {args.socket}: {e}", file=sys.stderr)
    return 2
  if args.json:
    print(json.dumps(answer, indent=2))
  elif args.command == "info":
    print(Robot.from_info(answer).describe())
  elif args.command == "reload":
    print("changed: " + (", ".join(answer["changed"]) or "nothing"))
  else:
    print(describe(answer))
  return 0


if __name__ == "__main__":
  sys.exit(main())
