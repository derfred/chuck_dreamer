#!/usr/bin/env python3
"""Read the real SO-101 follower with torque OFF: joint angles, FK tip, servo setup.

Lab tool for the hardware playbook (docs/lab/hardware-playbook.md). It reads
through the very same ``FeetechBackend`` the runtime drives, so the numbers it
prints are exactly the ``q`` the control loop sees -- same calibration file,
same degree/percentage mapping, same follower joint order.

Modes:

  info   One-shot report: calibration file + whether the motors agree with it,
         per-joint calibrated range (and a suggested ``joint_limits`` block),
         servo PID / acceleration registers, voltage, temperature.
  watch  Live readout while you move the arm by hand: joint angles (deg + rad)
         and the FK tip in the arm frame (mm). Ctrl-C prints the last pose as a
         ready-to-paste ``home_qpos``.
  pose   One reading, printed as a ``home_qpos`` / ``q_goal`` YAML line.

Torque is disabled right after connecting (lerobot enables it in configure())
and stays off: SUPPORT THE ARM before starting, it will go limp.

Usage:
  python scripts/lab/probe_joints.py -c configs/lab/so101.yaml info
  python scripts/lab/probe_joints.py -c configs/lab/so101.yaml watch
  python scripts/lab/probe_joints.py -c configs/lab/so101.yaml --port /dev/ttyACM0 pose
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_MARGIN_DEG = 3.0   # suggested limits sit this far inside the calibrated range


def _build_backend(args):
  from omegaconf import OmegaConf

  from chuck_dreamer.config import load_config
  from chuck_dreamer.runtime.feetech_backend import FeetechBackend

  cfg    = load_config(list(args.config) or None)
  params = OmegaConf.to_container(cfg.runtime.backend.get("params") or {}, resolve=True)
  assert isinstance(params, dict)
  # The lab overlay marks per-arm values as ??? (OmegaConf "missing").
  params = {k: (None if v == "???" else v) for k, v in params.items()}
  if args.port:
    params["port"] = args.port
  if args.id:
    params["calibration_id"] = args.id
  if not params.get("port"):
    sys.exit("no serial port: pass --port or set runtime.backend.params.port")
  if not params.get("calibration_id"):
    print("[warn] no calibration id: lerobot will look for 'None.json'. Pass --id <the id you teleop with>.")

  lo = np.asarray(OmegaConf.to_container(cfg.runtime.control_loop.joint_limits.lower), dtype=float)
  hi = np.asarray(OmegaConf.to_container(cfg.runtime.control_loop.joint_limits.upper), dtype=float)
  # The probe never commands motion, so the home pose only has to satisfy the
  # constructor's "inside the envelope" check.
  params["home_qpos"] = np.clip(np.zeros(len(lo)), lo, hi).tolist()
  # Never run lerobot's interactive calibration from here: we want to *see* a
  # mismatch, not paper over it.
  params["calibrate"] = False
  backend = FeetechBackend.from_config(cfg, **params)
  return cfg, backend


def _build_fk(cfg):
  try:
    from chuck_dreamer.runtime.workspace import build_ee_tracker
    return build_ee_tracker(cfg.runtime)
  except Exception as exc:                                   # noqa: BLE001
    print(f"[warn] no FK available ({exc}); tip position will not be shown")
    return None


def _go_limp(backend) -> None:
  backend._follower.bus.disable_torque()


def _fmt_pose(q: np.ndarray) -> str:
  return "[" + ", ".join(f"{v:+.3f}" for v in q) + "]"


def cmd_info(cfg, backend) -> None:
  f   = backend._follower
  bus = f.bus
  print(f"calibration id   : {f.id}")
  print(f"calibration file : {getattr(f, 'calibration_fpath', '?')}")
  try:
    ok = bool(f.is_calibrated)
  except Exception as exc:                                   # noqa: BLE001
    ok = False
    print(f"  (could not compare motors with file: {exc})")
  print(f"motors match file: {'YES' if ok else 'NO  <-- angles are NOT trustworthy; fix calibration first'}")
  print()

  print("calibrated range (lerobot DEGREES mode: 0 deg = middle of the recorded range)")
  print(f"  {'joint':<14s} {'min_cnt':>7s} {'max_cnt':>7s} {'min_deg':>8s} {'max_deg':>8s}")
  lo_s, hi_s = [], []
  for name in JOINTS:
    c = bus.calibration[name]
    if name == "gripper":
      print(f"  {name:<14s} {c.range_min:>7d} {c.range_max:>7d} {'0 %':>8s} {'100 %':>8s}")
      continue
    half = (c.range_max - c.range_min) / 2 * 360.0 / 4095.0
    print(f"  {name:<14s} {c.range_min:>7d} {c.range_max:>7d} {-half:>8.1f} {half:>8.1f}")
    # Rounded *inward* to the printed precision, so pasting the printed
    # numbers can never land a hair outside the servo range.
    lim = math.floor(math.radians(max(half - _MARGIN_DEG, 0.0)) * 1000.0) / 1000.0
    lo_s.append(-lim)
    hi_s.append(lim)
  lo, hi = backend.joint_limits()
  lo_s.append(float(lo[-1]))
  hi_s.append(float(hi[-1]))
  print()
  print(f"suggested joint_limits ({_MARGIN_DEG:.0f} deg inside the calibrated range; jaw kept from config):")
  print(f"  lower: {_fmt_pose(np.asarray(lo_s))}")
  print(f"  upper: {_fmt_pose(np.asarray(hi_s))}")
  print("configured joint_limits:")
  print(f"  lower: {_fmt_pose(lo)}")
  print(f"  upper: {_fmt_pose(hi)}")
  # Tolerance of 1e-3 rad (0.06 deg): limits are typed in at 3 decimals, and
  # nothing below that is a real disagreement with the servo range.
  tol = 1e-3
  outside = [JOINTS[i] for i in range(5) if lo[i] < lo_s[i] - tol or hi[i] > hi_s[i] + tol]
  narrower = [JOINTS[i] for i in range(5) if lo[i] > lo_s[i] + 0.05 or hi[i] < hi_s[i] - 0.05]
  if outside:
    print(f"  ! wider than the servo range on: {', '.join(outside)} (servo will clip; runtime won't know)")
  if narrower:
    print(f"  ! much narrower than the servo range on: {', '.join(narrower)} (runtime will clamp targets there)")
  print()

  print("servo registers")
  regs = ("P_Coefficient", "I_Coefficient", "D_Coefficient", "Acceleration",
          "Maximum_Acceleration", "Return_Delay_Time", "Min_Position_Limit", "Max_Position_Limit")
  print("  " + f"{'joint':<14s}" + "".join(f"{r.replace('_Coefficient', '').replace('_Position_Limit', 'Lim')[:10]:>11s}" for r in regs))
  for name in JOINTS:
    vals = []
    for r in regs:
      try:
        vals.append(str(bus.read(r, name, normalize=False)))
      except Exception:                                      # noqa: BLE001
        vals.append("-")
    print("  " + f"{name:<14s}" + "".join(f"{v:>11s}" for v in vals))
  print()

  st = backend.read_state()
  if st.volt is not None:
    print(f"voltage V        : {_fmt_pose(st.volt)}   (min {np.min(st.volt):.1f})")
  if st.temp is not None:
    print(f"temperature C    : {_fmt_pose(st.temp)}")
  print(f"q (rad)          : {_fmt_pose(st.q)}")
  print(f"read_state took  : {st.read_s * 1e3:.1f} ms")


def cmd_watch(cfg, backend, fk, rate_hz: float) -> None:
  print("torque OFF -- move the arm by hand. Ctrl-C to stop.\n")
  hdr = "  ".join(f"{n[:11]:>11s}" for n in JOINTS)
  print(f"{hdr}   tip x/y/z mm (arm frame)")
  q = None
  try:
    while True:
      q   = backend.read_state().q
      deg = np.degrees(q[:5])
      cols = [f"{d:+7.1f}deg" for d in deg] + [f"{q[5]:+7.3f}rad"]
      tip = ""
      if fk is not None:
        p   = fk(q) * 1000.0
        tip = f"   {p[0]:+7.1f} {p[1]:+7.1f} {p[2]:+7.1f}"
      print("\r" + "  ".join(f"{c:>11s}" for c in cols) + tip, end="", flush=True)
      time.sleep(1.0 / rate_hz)
  except KeyboardInterrupt:
    print()
  if q is not None:
    print(f"\nlast pose (rad): home_qpos: {_fmt_pose(q)}")


def cmd_pose(cfg, backend, fk) -> None:
  q = np.mean([backend.read_state().q for _ in range(10)], axis=0)
  print(f"q_rad: {_fmt_pose(q)}")
  print(f"q_deg: {_fmt_pose(np.degrees(q[:5]))}  (jaw {q[5]:+.3f} rad)")
  if fk is not None:
    print(f"tip_mm (arm frame): {_fmt_pose(fk(q) * 1000.0)}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("-c", "--config", action="append", default=[], help="config overlay(s), e.g. configs/lab/so101.yaml")
  ap.add_argument("--port", help="serial port (overrides runtime.backend.params.port)")
  ap.add_argument("--id", help="lerobot calibration id (overrides runtime.backend.params.calibration_id)")
  ap.add_argument("--rate", type=float, default=10.0, help="watch refresh rate, Hz")
  ap.add_argument("mode", choices=("info", "watch", "pose"))
  args = ap.parse_args()

  cfg, backend = _build_backend(args)
  fk = None if args.mode == "info" else _build_fk(cfg)
  backend.start()
  try:
    _go_limp(backend)
    if args.mode == "info":
      cmd_info(cfg, backend)
    elif args.mode == "watch":
      cmd_watch(cfg, backend, fk, args.rate)
    else:
      cmd_pose(cfg, backend, fk)
  finally:
    backend.stop()


if __name__ == "__main__":
  main()
