"""
Run the risk logic on measured TRAJECTORIES instead of video.

Real crowd experiments publish where every person was in every frame
(for example the Juelich pedestrian-dynamics data archive: text files
"id frame x y z" in cm or m, one file per run, with the frame rate stated
in the description). This feeds those positions straight into the same
per-zone density, velocity variance, pressure and RiskEstimator that
crowd_risk.py uses, so the decision logic can be tested on real people
with no detection or optical-flow error.

    python src/eval_trajectories.py run.txt --fps 16 --unit cm --grid 4x3 \\
        --calib-s 10 --event-s 30
    python src/eval_trajectories.py run.txt --fps 25 --unit cm \\
        --area -2,-1,2,4 --grid 2x3          # zones over this region only, metres

Learning "normal" from another run (as an installed camera would learn
from an ordinary busy day at its venue, not from the first seconds of
each clip):

    python src/eval_trajectories.py narrow_exit.txt --fps 16 --unit cm \\
        --area 0,-4,1.8,4 --grid 1x4 \\
        --calib-from wide_exit.txt --calib-frames 400,1284

--render out.mp4 draws the people (dots) and the zone states over time.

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
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowd_risk import RISK_ORDER, STATE_BGR, RiskEstimator  # noqa: E402

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}
ALARMS = ("WARNING", "STALLED", "CRITICAL")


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


def velocities(data, lag, fps):
    """Per row: velocity in m/s over `lag` frames, NaN if not yet tracked."""
    pos = {(int(i), int(f)): (x, y) for i, f, x, y in data}
    v = np.full((len(data), 2), np.nan)
    for k, (i, f, x, y) in enumerate(data):
        old = pos.get((int(i), int(f) - lag))
        if old is not None:
            v[k] = (x - old[0], y - old[1])
    return v / (lag / fps)


class Zones:
    def __init__(self, x0, y0, x1, y1, gx, gy):
        self.x0, self.y0, self.x1, self.y1, self.gx, self.gy = x0, y0, x1, y1, gx, gy
        self.xe, self.ye = np.linspace(x0, x1, gx + 1), np.linspace(y0, y1, gy + 1)
        self.area = np.outer(np.diff(self.ye), np.diff(self.xe)).ravel()
        self.n = gx * gy

    def stats(self, x, y, v, min_samples):
        n = self.n
        inside = (x >= self.x0) & (x < self.x1) & (y >= self.y0) & (y < self.y1)
        ix = np.clip(np.searchsorted(self.xe, x, "right") - 1, 0, self.gx - 1)
        iy = np.clip(np.searchsorted(self.ye, y, "right") - 1, 0, self.gy - 1)
        z = iy * self.gx + ix
        counts = np.bincount(z[inside], minlength=n).astype(float)
        ok = inside & ~np.isnan(v[:, 0])
        zv, vv = z[ok], v[ok]
        c = np.maximum(np.bincount(zv, minlength=n), 1)
        spd = np.bincount(zv, weights=np.linalg.norm(vv, axis=1), minlength=n) / c
        sx = np.bincount(zv, weights=vv[:, 0], minlength=n) / c
        sy = np.bincount(zv, weights=vv[:, 1], minlength=n) / c
        s2 = np.bincount(zv, weights=(vv * vv).sum(1), minlength=n) / c
        var = np.maximum(s2 - sx ** 2 - sy ** 2, 0.0)       # Var(vx) + Var(vy)
        var = np.where(np.bincount(zv, minlength=n) >= min_samples, var, 0.0)
        return counts, counts / self.area, var, spd


def frames_of(data, fps, dt, frame_range=None):
    """Yield (frame, x, y, v) per frame, in order."""
    lag = max(1, int(round(dt * fps)))
    vel = velocities(data, lag, fps)
    by_frame = defaultdict(list)
    for k, f in enumerate(data[:, 1].astype(int)):
        by_frame[f].append(k)
    for f in sorted(by_frame):
        if frame_range and not frame_range[0] <= f <= frame_range[1]:
            continue
        idx = np.array(by_frame[f])
        yield f, data[idx, 2], data[idx, 3], vel[idx]


class Renderer:
    """People as dots, zones coloured by state; metres -> pixels."""

    def __init__(self, path, zones, fps, px=60, margin=0.5, rotate=False):
        import cv2
        self.cv2, self.z, self.px, self.m, self.rot = cv2, zones, px, margin, rotate
        w = (zones.x1 - zones.x0 + 2 * margin) * px
        h = (zones.y1 - zones.y0 + 2 * margin) * px
        self.W, self.H = (int(h), int(w)) if rotate else (int(w), int(h))
        self.W += self.W % 2
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                  (self.W, self.H + 40))

    def p(self, x, y):
        u = (x - self.z.x0 + self.m) * self.px
        v = (y - self.z.y0 + self.m) * self.px
        return (int(v), int(u)) if self.rot else (int(u), int(v))

    def frame(self, t, x, y, counts, spd, states, title):
        cv2, z = self.cv2, self.z
        img = np.full((self.H + 40, self.W, 3), 235, np.uint8)
        for k in range(z.n):
            ix, iy = k % z.gx, k // z.gx
            a, b = self.p(z.xe[ix], z.ye[iy]), self.p(z.xe[ix + 1], z.ye[iy + 1])
            col = STATE_BGR[states[k]]
            if states[k] in ALARMS:
                ov = img.copy()
                cv2.rectangle(ov, a, b, col, -1)
                img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
            cv2.rectangle(img, a, b, col, 2)
            lo = (min(a[0], b[0]) + 3, min(a[1], b[1]) + 14)
            cv2.putText(img, f"n={int(counts[k])} v={spd[k]:.2f}", lo, 0, 0.4,
                        (20, 20, 20), 1, cv2.LINE_AA)
        r = max(2, int(0.2 * self.px))
        for xi, yi in zip(x, y):
            cv2.circle(img, self.p(xi, yi), r, (60, 60, 60), -1)
        worst = max(states, key=RISK_ORDER.index)
        cv2.rectangle(img, (0, self.H), (self.W, self.H + 40), STATE_BGR[worst], -1)
        cv2.putText(img, f"{title}  t={t:5.1f}s  overall: {worst}", (8, self.H + 26),
                    0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        self.vw.write(img)

    def close(self):
        self.vw.release()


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
    ap.add_argument("--calib-s", type=float, default=None,
                    help="calm seconds at the start to learn normal from")
    ap.add_argument("--calib-from", default=None, metavar="TXT",
                    help="learn normal from this OTHER run instead (same "
                         "--area/--grid; same --fps/--unit unless --ref-*)")
    ap.add_argument("--calib-frames", default=None, metavar="A,B",
                    help="frame range of --calib-from to learn from")
    ap.add_argument("--ref-fps", type=float, default=None)
    ap.add_argument("--ref-unit", choices=list(UNITS), default=None)
    ap.add_argument("--event-s", type=float, default=None,
                    help="when the danger starts, if known")
    ap.add_argument("--min-samples", type=int, default=3)
    ap.add_argument("--k-warn", type=float, default=6.0)
    ap.add_argument("--k-crit", type=float, default=8.0)
    ap.add_argument("--stall-speed", type=float, default=0.70)
    ap.add_argument("--min-people", type=int, default=4)
    ap.add_argument("--out", default=None, help="CSV (default: next to input)")
    ap.add_argument("--render", default=None, metavar="MP4")
    ap.add_argument("--rotate", action="store_true",
                    help="draw x downwards (long corridors along y fit a screen)")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    if (a.calib_s is None) == (a.calib_from is None):
        raise SystemExit("give exactly one of --calib-s or --calib-from")

    cols = [int(c) for c in a.cols.split(",")]
    data = load(a.traj, a.unit, cols)
    gx, gy = (int(v) for v in a.grid.lower().split("x"))
    if a.area:
        x0, y0, x1, y1 = (float(v) for v in a.area.split(","))
    else:
        x0, y0 = data[:, 2].min(), data[:, 3].min()
        x1, y1 = data[:, 2].max(), data[:, 3].max()
    zones = Zones(x0, y0, x1, y1, gx, gy)
    print(f"[geom] zones over x {x0:.1f}..{x1:.1f} m, y {y0:.1f}..{y1:.1f} m: "
          f"{gx}x{gy} zones of {zones.area[0]:.1f} m^2")

    risk = RiskEstimator(zones.n, k_warn=a.k_warn, k_crit=a.k_crit,
                         stall_speed=a.stall_speed, min_people=a.min_people)
    if a.calib_from:
        rfps = a.ref_fps or a.fps
        ref = load(a.calib_from, a.ref_unit or a.unit, cols)
        rng = tuple(int(v) for v in a.calib_frames.split(",")) if a.calib_frames else None
        f0 = None
        for f, x, y, v in frames_of(ref, rfps, a.dt, rng):
            f0 = f if f0 is None else f0
            counts, rho, var, spd = zones.stats(x, y, v, a.min_samples)
            risk.update((f - f0) / rfps, rho, var, spd, counts)
            risk.add_baseline()
        risk.calibrate()
        risk.reset_smoothing()
        print(f"[calib] learned normal from {os.path.basename(a.calib_from)}"
              f"{' frames ' + a.calib_frames if a.calib_frames else ''}: normal speed "
              f"{np.median(risk.base_speed):.2f} m/s, {risk.borrowed} zone(s) too empty")

    out = a.out or os.path.splitext(a.traj)[0] + "_risk.csv"
    rend = Renderer(a.render, zones, a.fps, rotate=a.rotate) if a.render else None
    first, secs, f0 = {}, Counter(), None
    peak = defaultdict(float)
    with open(out, "w", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["frame", "t_s", "zone", "count", "rho", "mean_speed",
                    "var_speed", "pressure", "state"])
        for f, x, y, v in frames_of(data, a.fps, a.dt):
            f0 = f if f0 is None else f0
            t = (f - f0) / a.fps
            counts, rho, var, spd = zones.stats(x, y, v, a.min_samples)
            P = risk.update(t, rho, var, spd, counts)
            if a.calib_s is not None and t < a.calib_s:
                risk.add_baseline()
                states = ["CALIB"] * zones.n
            else:
                if not risk.calibrated:
                    risk.calibrate()
                states = risk.states()
                for s in ALARMS:
                    if s in states:
                        first.setdefault(s, t)
                        secs[s] += 1 / a.fps
            peak["rho"] = max(peak["rho"], rho.max())
            for k in range(zones.n):
                w.writerow([f, f"{t:.2f}", k, int(counts[k]), f"{rho[k]:.3f}",
                            f"{spd[k]:.3f}", f"{var[k]:.5f}", f"{P[k]:.5f}", states[k]])
            if rend:
                rend.frame(t, x, y, counts, risk.V, states, a.title)
    if rend:
        rend.close()

    print(f"[run] {len(np.unique(data[:, 1]))} frames, {len(np.unique(data[:, 0]))} "
          f"people, peak zone density {peak['rho']:.1f} /m^2")
    for s, t in sorted(first.items(), key=lambda kv: kv[1]):
        print(f"first {s:8s}: {t:.1f} s   (some zone in {s} for {secs[s]:.1f} s)")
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
