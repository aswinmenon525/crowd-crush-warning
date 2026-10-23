"""
Run the risk logic on measured TRAJECTORIES instead of video.

Real crowd experiments publish where every person was in every frame
(for example the Juelich pedestrian-dynamics data archive: text files
"id frame x y z" in cm, one file per run, with the frame rate stated in
the description). This feeds those positions straight into the same
per-zone density, velocity variance, pressure and RiskEstimator that
crowd_risk.py uses, so the decision logic can be tested on real people
with no detection or optical-flow error.

    python src/eval_trajectories.py run.txt --fps 16 --unit cm --grid 4x3 \\
        --calib-s 10 --event-s 30
    python src/eval_trajectories.py run.txt --fps 25 --unit cm \\
        --area -2,-1,2,4 --grid 2x3          # zones over this region only, metres

Velocity: displacement over --dt seconds (default 1/3 s, the same window
as the video pipeline), per person. Output: a CSV with the same columns
as crowd_risk.py (frame, t_s, zone, count, rho, mean_speed, var_speed,
pressure, state), so src/evaluate.py can read it, and the first alarms.

Check the file layout before running: some archives add header lines
(skipped when they start with #) or put z in a fifth column (ignored).
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowd_risk import RiskEstimator  # noqa: E402

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def load(path, unit, cols):
    rows = []
    ci, cf, cx, cy = cols
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.replace(",", " ").split()
            try:
                rows.append((int(float(p[ci])), int(float(p[cf])),
                             float(p[cx]) * UNITS[unit], float(p[cy]) * UNITS[unit]))
            except (ValueError, IndexError):
                continue                       # a text header line
    if not rows:
        raise SystemExit(f"no 'id frame x y' rows found in {path}")
    return np.array(rows)


def velocities(data, lag):
    """Per row: velocity (m/s per frame-lag unit is fixed later) or NaN."""
    pos = {(int(i), int(f)): (x, y) for i, f, x, y in data}
    v = np.full((len(data), 2), np.nan)
    for k, (i, f, x, y) in enumerate(data):
        old = pos.get((int(i), int(f) - lag))
        if old is not None:
            v[k] = (x - old[0], y - old[1])
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj")
    ap.add_argument("--fps", type=float, required=True,
                    help="frame rate of the trajectory file")
    ap.add_argument("--unit", choices=list(UNITS), default="cm")
    ap.add_argument("--cols", default="0,1,2,3",
                    help="column numbers of id, frame, x, y (from 0)")
    ap.add_argument("--area", default=None, metavar="x0,y0,x1,y1",
                    help="region to divide into zones, metres "
                         "(default: everything the people cover)")
    ap.add_argument("--grid", default="4x3")
    ap.add_argument("--dt", type=float, default=0.33,
                    help="seconds over which speed is measured")
    ap.add_argument("--calib-s", type=float, required=True,
                    help="calm seconds at the start to learn normal from")
    ap.add_argument("--event-s", type=float, default=None,
                    help="when the danger starts, if known")
    ap.add_argument("--min-samples", type=int, default=3)
    ap.add_argument("--k-warn", type=float, default=6.0)
    ap.add_argument("--k-crit", type=float, default=8.0)
    ap.add_argument("--stall-speed", type=float, default=0.70)
    ap.add_argument("--min-people", type=int, default=4)
    ap.add_argument("--out", default=None, help="CSV (default: next to input)")
    a = ap.parse_args()

    data = load(a.traj, a.unit, [int(c) for c in a.cols.split(",")])
    lag = max(1, int(round(a.dt * a.fps)))
    vel = velocities(data, lag) / (lag / a.fps)                 # m/s

    gx, gy = (int(v) for v in a.grid.lower().split("x"))
    if a.area:
        x0, y0, x1, y1 = (float(v) for v in a.area.split(","))
    else:
        x0, y0 = data[:, 2].min(), data[:, 3].min()
        x1, y1 = data[:, 2].max(), data[:, 3].max()
    xe, ye = np.linspace(x0, x1, gx + 1), np.linspace(y0, y1, gy + 1)
    area = np.outer(np.diff(ye), np.diff(xe)).ravel()
    n = gx * gy
    print(f"[geom] zones over x {x0:.1f}..{x1:.1f} m, y {y0:.1f}..{y1:.1f} m: "
          f"{gx}x{gy} zones of {area[0]:.1f} m^2")

    by_frame = defaultdict(list)
    for k, f in enumerate(data[:, 1].astype(int)):
        by_frame[f].append(k)
    frames = sorted(by_frame)
    f0 = frames[0]
    risk = RiskEstimator(n, k_warn=a.k_warn, k_crit=a.k_crit,
                         stall_speed=a.stall_speed, min_people=a.min_people)
    out = a.out or os.path.splitext(a.traj)[0] + "_risk.csv"
    first = {}
    with open(out, "w", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["frame", "t_s", "zone", "count", "rho", "mean_speed",
                    "var_speed", "pressure", "state"])
        for f in frames:
            t = (f - f0) / a.fps
            idx = np.array(by_frame[f])
            x, y, v = data[idx, 2], data[idx, 3], vel[idx]
            inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            ix = np.clip(np.searchsorted(xe, x, "right") - 1, 0, gx - 1)
            iy = np.clip(np.searchsorted(ye, y, "right") - 1, 0, gy - 1)
            zi = (iy * gx + ix)[inside]
            counts = np.bincount(zi, minlength=n).astype(float)
            rho = counts / area
            ok = inside & ~np.isnan(v[:, 0])
            zv, vv = (iy * gx + ix)[ok], v[ok]
            c = np.maximum(np.bincount(zv, minlength=n), 1)
            spd = np.bincount(zv, weights=np.linalg.norm(vv, axis=1), minlength=n) / c
            sx = np.bincount(zv, weights=vv[:, 0], minlength=n) / c
            sy = np.bincount(zv, weights=vv[:, 1], minlength=n) / c
            s2 = np.bincount(zv, weights=(vv * vv).sum(1), minlength=n) / c
            var = np.maximum(s2 - sx ** 2 - sy ** 2, 0.0)
            var = np.where(np.bincount(zv, minlength=n) >= a.min_samples, var, 0.0)
            P = risk.update(t, rho, var, spd, counts)
            if t < a.calib_s:
                risk.add_baseline()
                states = ["CALIB"] * n
            else:
                if not risk.calibrated:
                    risk.calibrate()
                states = risk.states()
                for s in ("WARNING", "STALLED", "CRITICAL"):
                    if s in states:
                        first.setdefault(s, t)
            for k in range(n):
                w.writerow([f, f"{t:.2f}", k, int(counts[k]), f"{rho[k]:.3f}",
                            f"{spd[k]:.3f}", f"{var[k]:.5f}", f"{P[k]:.5f}", states[k]])

    print(f"[run] {len(frames)} frames, {len(np.unique(data[:, 0]))} people, "
          f"speed over {lag} frames ({lag / a.fps:.2f} s)")
    for s, t in sorted(first.items(), key=lambda kv: kv[1]):
        print(f"first {s:8s}: {t:.1f} s")
    if not first:
        print("no alarm: every zone stayed SAFE")
    if a.event_s is not None:
        t1 = min(first.values()) if first else None
        if t1 is None:
            print(f"vs event at {a.event_s:.1f} s: missed")
        elif t1 < a.event_s:
            print(f"vs event at {a.event_s:.1f} s: FALSE ALARM "
                  f"{a.event_s - t1:.1f} s before it")
        else:
            print(f"vs event at {a.event_s:.1f} s: first alarm "
                  f"{t1 - a.event_s:.1f} s after it")
    print(f"per-zone log -> {out}")


if __name__ == "__main__":
    main()
