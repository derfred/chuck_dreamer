"""Runs the simulated arm. With ``--control`` it takes commands on stdin, one JSON
object a line, answers each with one on stdout, and ends with its stdin."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from ..runtime.sim_so101 import BusTiming
from .port import SerialPort
from .servos import Calibration, Servos


def obey(port: SerialPort, op: str, **args: Any) -> dict[str, Any]:
  """Do to the arm what would otherwise take a hand, a hammer or a screwdriver."""
  servos = port.servos
  if op == "state":
    now = time.monotonic()
    q   = servos.calibration.to_radians(servos.arm.sample(now)["pos"])
    return {"t": now, "q": q.tolist(), "torque": servos.register("torque_enable"),
            "let_go": servos.let_go}
  if op == "trace":                                      # where the arm really was, since `since`
    rows = [row for row in servos.trace if row[0] > args["since"]]
    return {"t": [t for t, _ in rows], "q": [q for _, q in rows]}
  if op == "register":
    return {"values": servos.register(args["name"])}
  if op == "set_register":
    servos.set_register(**args)
  elif op == "push":
    servos.push(args["q"])
  elif op == "health":
    servos.temperature, servos.voltage = args["temperature"], args["voltage"]
  elif op == "noise":
    port.lost, port.garbled, port.late = args["lost"], args["garbled"], args["late"]
  elif op == "power":
    if args["on"] and not port.powered:
      servos.power_on()
    port.powered = args["on"]
    if not port.powered:
      for joint in range(6):
        servos.set_register("torque_enable", joint, 0)
  elif op == "plug":
    port.plug_in() if args["in_"] else port.unplug()
  else:
    raise ValueError(f"unknown op {op!r}")
  return {}


def main() -> None:
  parser = argparse.ArgumentParser(prog="python -m chuck_dreamer.sim_arm", description="An SO-101 on a simulated serial port.")
  parser.add_argument("--port", type=Path, required=True, help="where to put the port, for the daemon's arm.feetech.port")
  parser.add_argument("--calibration", type=Path, required=True,
                      help="lerobot calibration file of the arm to simulate; an example is written if there is none")
  parser.add_argument("--start", type=float, nargs=6, default=[0.0, -1.57, 1.57, 0.0, 0.0, 0.0], metavar="RAD",
                      help="pose the arm is in at first")
  parser.add_argument("--jaw", type=float, nargs=2, default=[-0.174, 1.75], metavar="RAD",
                      help="the jaw's bounds in the daemon's config")
  parser.add_argument("--control", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args()

  if not args.calibration.exists():
    Calibration.write_example(args.calibration)
  servos = Servos(Calibration.load(args.calibration, tuple(args.jaw)), args.start)
  port   = SerialPort(args.port, servos, BusTiming())
  print(json.dumps({"port": str(args.port), "calibration": str(args.calibration)}), flush=True)
  stdin = sys.stdin.fileno() if args.control else None
  try:
    while True:
      if port.serve(1.0, also=stdin):
        # Commands come one at a time, each after the last one's answer.
        line = sys.stdin.readline()
        if not line:
          break
        print(json.dumps(obey(port, **json.loads(line))), flush=True)
  except KeyboardInterrupt:
    pass
  finally:
    port.unplug()


if __name__ == "__main__":
  main()
