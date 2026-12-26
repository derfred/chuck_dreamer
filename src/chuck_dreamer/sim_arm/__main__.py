"""Runs the simulated arm. With ``--control`` it takes commands on stdin, one JSON
object a line, answers each with one on stdout, and ends with its stdin."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..runtime.sim_so101 import BusTiming
from .port import SerialPort
from .servos import Calibration, Servos, WeightlessArm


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
  calibration = Calibration.load(args.calibration, tuple(args.jaw))
  servos      = Servos(calibration, WeightlessArm(calibration.to_counts(args.start)))
  run(SerialPort(args.port, servos, BusTiming()), {"port": str(args.port), "calibration": str(args.calibration)}, args.control)


def run(port: SerialPort, about: dict[str, Any], control: bool, tick: Callable[[], None] | None = None,
        more: Mapping[str, Callable[[], dict[str, Any]]] | None = None) -> None:
  """Serve the port until it ends. ``tick`` is called every few milliseconds;
  ``more`` has further commands."""
  print(json.dumps(about), flush=True)
  stdin = sys.stdin.fileno() if control else None
  try:
    while True:
      asked = port.serve(1.0 if tick is None else 0.004, also=stdin)
      if tick is not None:
        tick()
      if asked:
        # Commands come one at a time, each after the last one's answer.
        line = sys.stdin.readline()
        if not line:
          break
        command = json.loads(line)
        extra   = (more or {}).get(command["op"])
        print(json.dumps(obey(port, **command) if extra is None else extra()), flush=True)
  except KeyboardInterrupt:
    pass
  finally:
    port.unplug()


if __name__ == "__main__":
  main()
