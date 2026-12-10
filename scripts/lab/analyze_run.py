#!/usr/bin/env python3
"""Turn one runtime ``.rrd`` into the lab report the hardware playbook asks for.

Reads the telemetry the runtime already records (``control/*``, ``policy/*``,
``events``) and answers the playbook's questions in order:

  1. Timing    -- is the control loop on schedule, and how long does the bus take?
  2. Safety    -- did a limiter (joint clamp, stale clamp, workspace) change the command?
  3. Tracking  -- per joint: did the *command* reach the policy's goal, and did the
                  *arm* reach the command? Steady-state error, lag, servo load.
  4. Smoothness -- is the command smooth, and is the arm smoother or rougher than it?

and ends with a list of findings pointing at the playbook step to look at next.

Usage:
  python scripts/lab/analyze_run.py runtime_logs/rrd/episode-20261210-141500.rrd
  python scripts/lab/analyze_run.py --latest runtime_logs/rrd
  python scripts/lab/analyze_run.py RUN.rrd --settle 1.0 --joints 1,2
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

JOINTS = ("pan", "lift", "elbow", "w_flex", "w_roll", "jaw")


# -- loading -------------------------------------------------------------------


def _timeline_seconds(col) -> np.ndarray:
  import pyarrow as pa

  if pa.types.is_duration(col.type) or pa.types.is_timestamp(col.type):
    return col.cast(pa.int64()).to_numpy(zero_copy_only=False) / 1e9
  return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)


def load_rrd(path: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[tuple[float, str, str]]]:
  """``{entity: (t_seconds, values[N, d])}`` for scalars, plus text rows."""
  import pyarrow as pa
  from rerun.experimental import RrdReader

  parts: dict[str, list[tuple[np.ndarray, list]]] = {}
  texts: list[tuple[float, str, str]] = []
  for chunk in RrdReader(str(path)).stream():
    if chunk.is_static:
      continue
    entity = str(chunk.entity_path).lstrip("/")
    if entity.startswith("__"):
      continue
    rb = chunk.to_record_batch()
    names = rb.schema.names
    if "time" not in names:
      continue
    t = _timeline_seconds(rb.column(names.index("time")))
    for i, name in enumerate(names):
      if name.endswith("Scalars:scalars") or name.endswith(":scalars"):
        col = rb.column(i)
        if isinstance(col, pa.ChunkedArray):
          col = col.combine_chunks()
        rows = col.to_pylist()
        parts.setdefault(entity, []).append((t, rows))
      elif name.endswith(":text"):
        for ti, row in zip(t, rb.column(i).to_pylist()):
          if row:
            texts.append((float(ti), entity, str(row[0] if isinstance(row, list) else row)))

  out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
  for entity, chunks in parts.items():
    ts, vals = [], []
    for t, rows in chunks:
      for ti, row in zip(t, rows):
        if row is None:
          continue
        ts.append(ti)
        vals.append(np.asarray(row, dtype=np.float64).reshape(-1))
    if not ts:
      continue
    width = max(v.size for v in vals)
    arr   = np.full((len(vals), width), np.nan)
    for k, v in enumerate(vals):
      arr[k, : v.size] = v
    t_arr = np.asarray(ts)
    order = np.argsort(t_arr, kind="stable")
    out[entity] = (t_arr[order], arr[order])
  texts.sort()
  return out, texts


# -- helpers -------------------------------------------------------------------


def pct(x: np.ndarray, q: float) -> float:
  return float(np.nanpercentile(x, q)) if x.size else float("nan")


def ms(x: float) -> str:
  return "   -  " if not np.isfinite(x) else f"{x * 1e3:6.1f}"


def deg(x: float) -> str:
  return "    -" if not np.isfinite(x) else f"{np.degrees(x):+6.2f}"


def roughness(t: np.ndarray, q: np.ndarray) -> np.ndarray:
  """RMS of the 2nd difference after removing a smooth trend, per joint (rad/s^2).

  The 2nd difference of a smooth motion is small and slowly varying; steps,
  stutters and buzzing make it spiky. Comparing command vs measurement tells
  whether the roughness is *in* the command or added by the servo / mechanics.
  """
  if q.shape[0] < 7:
    return np.full(q.shape[1], np.nan)
  # Differentiate on the nominal tick spacing, not the logged stamps: a value
  # read at a jittered instant is still the value for *that tick*, and dividing
  # by the jittered interval would turn timestamp noise into fake roughness.
  h  = float(np.median(np.diff(t)))
  if not h > 0:
    return np.full(q.shape[1], np.nan)
  a  = np.diff(q, n=2, axis=0) / (h * h)
  k  = 5
  ker = np.ones(k) / k
  trend = np.vstack([np.convolve(a[:, j], ker, mode="same") for j in range(a.shape[1])]).T
  r = a - trend
  return np.sqrt(np.nanmean(r[k:-k] ** 2, axis=0))


def at(t_src: np.ndarray, v_src: np.ndarray, t: np.ndarray) -> np.ndarray:
  """Zero-order-hold ``v_src`` onto times ``t``."""
  idx = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, len(t_src) - 1)
  return v_src[idx]


def find_holds(t: np.ndarray, q: np.ndarray, min_s: float) -> list[tuple[float, float]]:
  """``(t_start, t_end)`` of the stretches where the policy goal stood still."""
  if q.shape[0] < 2:
    return []
  still = np.all(np.abs(np.diff(q, axis=0)) < 1e-6, axis=1)
  out, start = [], None
  for k, s in enumerate(still):
    if s and start is None:
      start = k
    if (not s or k == len(still) - 1) and start is not None:
      end = k + 1 if s else k
      if t[end] - t[start] >= min_s:
        out.append((float(t[start]), float(t[end])))
      start = None
  return out


def holds(t_g, qg, t_c, qc, t_m, qm, ee, joints, settle, find) -> None:
  """Per-hold settled error: one row per pose the policy held (PoseSequence runs)."""
  segs = find_holds(t_g, qg, min_s=1.0) if qg.size else []
  if not segs:
    return
  t_e, pe = ee
  names = "  ".join(f"{JOINTS[j]:>6s}" for j in joints)
  print(f"3b. HOLDS -- settled error per held pose, meas - goal in deg (last {settle:.1f} s of each hold)")
  print(f"   #   t_hold        {names}   max|err|  tip x/y/z mm (FK of measured)")
  worst = 0.0
  for i, (a, b) in enumerate(segs):
    w = (t_m >= max(a, b - settle)) & (t_m <= b)
    if not np.any(w):
      continue
    goal = at(t_g, qg, np.array([b]))[0]
    err  = np.nanmean(qm[w], axis=0) - goal
    cerr = np.nanmean(at(t_c, qc, t_m[w]), axis=0) - goal
    e    = np.degrees(err[joints])
    m    = float(np.nanmax(np.abs(e[:5] if len(joints) > 5 else e)))
    worst = max(worst, m)
    tip = ""
    if pe.size:
      we = (t_e >= max(a, b - settle)) & (t_e <= b)
      if np.any(we):
        p = np.nanmean(pe[we], axis=0) * 1000.0
        tip = f"  {p[0]:+7.1f} {p[1]:+7.1f} {p[2]:+7.1f}"
    flag = "  <- cmd short of goal (limiter)" if np.nanmax(np.abs(cerr[:5])) > np.radians(1.0) else ""
    print(f"   {i:<3d} {a:5.1f}-{b:5.1f}s  " + "  ".join(f"{v:+6.2f}" for v in e) + f"   {m:6.2f}{tip}{flag}")
  print(f"   worst settled error over all holds: {worst:.2f} deg (jaw excluded)\n")
  if worst > 2.0:
    find.append(f"worst settled hold error {worst:.1f} deg -> step 2 table / step 5 acceptance")


# -- report --------------------------------------------------------------------


def report(path: Path, *, period: float, settle: float, joints: list[int]) -> None:
  data, texts = load_rrd(path)
  find: list[str] = []

  def get(name):
    return data.get(name, (np.zeros(0), np.zeros((0, 1))))

  t_dt, dt = get("control/dt")
  dt = dt[:, 0]
  print(f"== {path.name}")
  if t_dt.size == 0:
    print("no control telemetry in this recording")
    return
  dur = t_dt[-1] - t_dt[0]
  print(f"duration {dur:.1f} s, {t_dt.size} control ticks ({t_dt.size / max(dur, 1e-9):.1f} Hz achieved)\n")

  # 1. timing -----------------------------------------------------------------
  print("1. TIMING                    p50     p95     p99     max   (ms)")
  t_bs, bs = get("control/backend_s")
  t_pd, pdt = get("policy/dt")
  t_aa, aa = get("control/action_age_s")
  for label, arr in (("control dt", dt[1:]), ("bus read+write", bs[:, 0] if bs.size else bs),
                     ("policy dt", pdt[1:, 0] if pdt.size else pdt),
                     ("action age at pickup", aa[:, 0] if aa.size else aa)):
    arr = np.asarray(arr, dtype=float).reshape(-1)
    if arr.size == 0:
      continue
    print(f"   {label:<22s} {ms(pct(arr, 50))}  {ms(pct(arr, 95))}  {ms(pct(arr, 99))}  {ms(float(np.nanmax(arr)))}")
  late = float(np.mean(dt[1:] > 1.5 * period)) if dt.size > 1 else 0.0
  print(f"   ticks later than 1.5x period ({period * 1e3:.0f} ms): {late * 100:.1f} %")
  if late > 0.01:
    find.append(f"control loop late on {late * 100:.1f}% of ticks -> playbook step 3.1 (timing)")
  if bs.size and pct(bs[:, 0], 95) > 0.7 * period:
    find.append(f"bus read+write p95 {pct(bs[:, 0], 95) * 1e3:.1f} ms is >70% of the {period * 1e3:.0f} ms tick -> step 3.1")

  ev = Counter()
  for _, ent, txt in texts:
    if ent == "events":
      ev[txt.split(":", 1)[0]] += 1
  if ev:
    print("   events: " + ", ".join(f"{k} x{v}" for k, v in ev.most_common()))
  first = [(t, txt) for t, ent, txt in texts if ent == "events"][:8]
  for t, txt in first:
    print(f"     t={t:7.2f}s  {txt[:110]}")
  print()

  # 2. safety -----------------------------------------------------------------
  print("2. LIMITERS (share of ticks)")
  for name, label in (("control/clamped", "joint/workspace clamp"), ("control/stale", "stale-measurement clamp")):
    _, v = get(name)
    if v.size:
      share = float(np.mean(v[:, 0] > 0))
      print(f"   {label:<26s} {share * 100:6.1f} %")
      if share > 0.005:
        find.append(f"{label} active on {share * 100:.1f}% of ticks -> step 2 table (clamp row)")
  _, ws = get("control/ws_scale")
  if ws.size:
    share = float(np.mean(ws[:, 0] < 0.999))
    print(f"   {'workspace slowdown':<26s} {share * 100:6.1f} %")
  _, vm = get("control/volt_min")
  if vm.size:
    print(f"   supply voltage min/median  {np.nanmin(vm):.1f} / {np.nanmedian(vm):.1f} V")
    # Relative, not absolute: SO-101 servos come in 7.4 V and 12 V variants.
    if np.nanmin(vm) < 0.85 * np.nanmedian(vm):
      find.append(f"servo voltage dipped to {np.nanmin(vm):.1f} V (median {np.nanmedian(vm):.1f} V) "
                  "-> check the power supply (step 3.2)")
  print()

  # 3. tracking ---------------------------------------------------------------
  t_m, qm = get("control/q_meas")
  t_c, qc = get("control/q_cmd")
  t_r, qr = get("control/target")
  t_g, qg = get("policy/action_q")
  t_l, ld = get("control/load")
  if qm.size == 0 or qc.size == 0:
    print("3. TRACKING: no q_meas / q_cmd logged")
    return
  n = qm.shape[1]
  joints = [j for j in joints if j < n] or list(range(n))

  t_end  = t_m[-1]
  last   = t_m >= t_end - settle
  qm_end = np.nanmean(qm[last], axis=0)
  qc_end = np.nanmean(at(t_c, qc, t_m[last]), axis=0)
  qg_end = np.nanmean(at(t_g, qg, t_m[last]), axis=0) if qg.size else np.full(n, np.nan)
  lag    = np.abs(at(t_c, qc, t_m) - qm)
  moving = np.ptp(qc, axis=0) > np.radians(1.0)

  print(f"3. TRACKING (deg; 'end' = mean over the last {settle:.1f} s)")
  print("   joint    goal_end  cmd_end  meas_end  cmd-goal  meas-cmd  max|meas-cmd|  load_end  load_max")
  for j in joints:
    lj_end = np.nanmean(at(t_l, ld, t_m[last])[:, j]) if ld.size else np.nan
    lj_max = np.nanmax(np.abs(ld[:, j])) if ld.size else np.nan
    e_cg   = qc_end[j] - qg_end[j]
    e_mc   = qm_end[j] - qc_end[j]
    print(f"   {JOINTS[j] if j < len(JOINTS) else j:<7s} {deg(qg_end[j])}   {deg(qc_end[j])}   {deg(qm_end[j])}   "
          f"{deg(e_cg)}    {deg(e_mc)}       {np.degrees(np.nanmax(lag[:, j])):6.2f}     "
          f"{lj_end:+.2f}     {lj_max:.2f}")
    if np.isfinite(e_cg) and abs(e_cg) > np.radians(1.0):
      find.append(f"{JOINTS[j]}: command ended {np.degrees(e_cg):+.1f} deg from the policy goal "
                  "(limiter or run too short) -> step 2 table")
    if abs(e_mc) > np.radians(2.0):
      tag = " with high load" if np.isfinite(lj_end) and abs(lj_end) > 0.3 else ""
      find.append(f"{JOINTS[j]}: arm settled {np.degrees(e_mc):+.1f} deg off its command{tag} "
                  "-> step 2 table (servo / gravity / calibration rows)")
  print()

  holds(t_g, qg, t_c, qc, t_m, qm, get("control/ee_pos"), joints, settle, find)

  # 4. smoothness ---------------------------------------------------------------
  print("4. SMOOTHNESS (RMS residual acceleration, rad/s^2; lower = smoother)")
  r_ref = roughness(t_r, qr) if qr.size else np.full(n, np.nan)
  r_cmd = roughness(t_c, qc)
  r_mea = roughness(t_m, qm)
  print("   joint      ref     cmd    meas   meas/cmd")
  for j in joints:
    ratio = r_mea[j] / r_cmd[j] if r_cmd[j] > 1e-9 else np.nan
    print(f"   {JOINTS[j] if j < len(JOINTS) else j:<7s} {r_ref[j]:7.2f} {r_cmd[j]:7.2f} {r_mea[j]:7.2f}   {ratio:6.1f}")
    if not moving[j]:
      continue
    if np.isfinite(r_ref[j]) and r_cmd[j] > 2.0 * max(r_ref[j], 0.05):
      find.append(f"{JOINTS[j]}: command rougher than the planner's reference -> a limiter is "
                  "chopping it (step 3.3)")
    elif r_cmd[j] > 3.0:
      find.append(f"{JOINTS[j]}: the planned command itself is rough -> step 3.3 (timing / re-seeding)")
    if np.isfinite(ratio) and ratio > 3.0:
      find.append(f"{JOINTS[j]}: arm {ratio:.0f}x rougher than its command -> servo / mechanics (step 3.2)")
  print()

  print("FINDINGS")
  if not find:
    print("   none -- the run looks clean on every check above")
  for f in dict.fromkeys(find):
    print(f"   - {f}")
  print()


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("path", type=Path, help=".rrd file (or a directory with --latest)")
  ap.add_argument("--latest", action="store_true", help="analyse the newest .rrd in the directory")
  ap.add_argument("--rate", type=float, default=50.0, help="configured control rate, Hz (default 50)")
  ap.add_argument("--settle", type=float, default=1.0, help="seconds at the end averaged as 'final' (default 1.0)")
  ap.add_argument("--joints", default="", help="comma-separated joint indices to report (default all)")
  args = ap.parse_args()

  path = args.path
  if args.latest or path.is_dir():
    rrds = sorted(path.glob("*.rrd"), key=lambda p: p.stat().st_mtime)
    if not rrds:
      raise SystemExit(f"no .rrd files in {path}")
    path = rrds[-1]
  joints = [int(x) for x in re.split(r"[,\s]+", args.joints) if x] if args.joints else []
  report(path, period=1.0 / args.rate, settle=args.settle, joints=joints)


if __name__ == "__main__":
  main()
