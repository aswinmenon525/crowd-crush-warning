"""
Is there a signal at all? Ask this BEFORE tuning any threshold.

For every seed, take the same 10 s window starting when the gate closes, in
the event clip and in its no-event twin. Score each window by the peak, over
zones, of (value / that zone's calibration median); for speed, by the peak
slowdown (normal speed / current speed) among zones holding enough people.
AUC is the probability that a random event window outscores a random calm
window:

    0.5  no signal: no threshold can separate them, stop tuning
    1.0  perfect separation

    python src/separability.py outputs/eval/dev_baseline

This is how the project found that pressure carried no signal (AUC 0.53)
until velocity was measured over 1/3 s instead of one frame (AUC 0.96).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

FPS = 15
COLS = ("count", "rho", "var_speed", "mean_speed")


def load(path):
    rows = list(csv.DictReader(open(path)))
    if rows and "density" in rows[0]:          # simulator ground truth
        for r in rows:
            r["rho"] = r["density"]
    F = max(int(r["frame"]) for r in rows) + 1
    Z = max(int(r["zone"]) for r in rows) + 1
    out = {c: np.zeros((F, Z)) for c in COLS}
    for r in rows:
        for c in COLS:
            out[c][int(r["frame"]), int(r["zone"])] = float(r[c])
    out["pressure"] = out["rho"] * out["var_speed"]
    return out


def smooth(X, tau_s):
    a = 1 - np.exp(-1 / (tau_s * FPS))
    Y = X.copy()
    for f in range(1, len(Y)):
        Y[f] = a * X[f] + (1 - a) * Y[f - 1]
    return Y


def score(A, col, a, b, start, calib, tau_s, min_people, absolute=False):
    X = smooth(A[col], tau_s)
    if absolute:
        # plain peak in the window. Fair between a clip and its twin (same
        # scene); used for ground truth, whose small zones are often empty
        # during calibration so a ratio to "normal" is meaningless
        if col == "mean_speed":
            N = smooth(A["count"], tau_s)
            v = np.where(N[a:b] >= min_people, X[a:b], np.inf)
            return 1.0 / max(v.min(), 1e-3)          # slowest occupied zone
        return X[a:b].max()
    if col == "mean_speed":
        N = smooth(A["count"], tau_s)
        ok = N[start:calib] >= min_people
        base = np.array([np.median(X[start:calib][ok[:, z], z])
                         if ok[:, z].any() else np.nan
                         for z in range(X.shape[1])])
        base = np.where(np.isnan(base), np.nanmedian(base), base)
        slow = base / np.maximum(X[a:b], 1e-6)
        return np.where(N[a:b] >= min_people, slow, 0).max()
    med = np.median(X[start:calib], 0)
    med = np.maximum(med, np.median(med) * 0.25)   # near-empty zones
    return (X[a:b] / med).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=None,
                    help="an outputs/eval/<split>_<tag> folder")
    ap.add_argument("--truth", action="store_true",
                    help="score the simulator's TRUE per-zone values "
                         "(<data-dir>/<split>/*_truth.csv from "
                         "make_crush_video.py) instead of a pipeline run: "
                         "is the signal there at all, before any camera?")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--data-dir", default="data/eval")
    ap.add_argument("--calib-frames", type=int, default=250)
    ap.add_argument("--start", type=int, default=60,
                    help="first calibration frame (after --auto-scale)")
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.5,
                    help="smoothing time constant, seconds")
    ap.add_argument("--min-people", type=int, default=4)
    ap.add_argument("--absolute", action="store_true",
                    help="score by the plain peak value in the window instead "
                         "of the ratio to each zone's calibration median "
                         "(default with --truth)")
    args = ap.parse_args()
    args.absolute = args.absolute or args.truth

    pairs = []
    if args.truth:
        clip_dir = os.path.join(args.data_dir, args.split)
        found = sorted(glob.glob(os.path.join(clip_dir, "pos_*_truth.csv")))
        pos_neg = [(p, p.replace("pos_", "neg_")) for p in found]
    elif args.run_dir:
        found = sorted(glob.glob(os.path.join(args.run_dir, "pos_*.csv")))
        pos_neg = [(p, os.path.join(args.run_dir, "neg_" + os.path.basename(p)[4:]))
                   for p in found]
    else:
        raise SystemExit("give a run folder, or --truth")
    for p, neg in pos_neg:
        seed = os.path.basename(p)[4:8]
        meta = os.path.join(args.data_dir, args.split, f"pos_{seed}.json")
        if os.path.exists(neg):
            pairs.append((load(p), load(neg), json.load(open(meta))["event_frame"]))
    if not pairs:
        raise SystemExit("no pos_/neg_ pairs found")

    w = int(args.window * FPS)
    print(f"{len(pairs)} pairs, window {args.window:.0f} s from the event, "
          f"smoothing {args.tau} s")
    for col in ("pressure", "rho", "var_speed", "mean_speed"):
        kw = dict(start=args.start, calib=args.calib_frames, tau_s=args.tau,
                  min_people=args.min_people, absolute=args.absolute)
        E = np.array([score(A, col, e, e + w, **kw) for A, _, e in pairs])
        C = np.array([score(B, col, e, e + w, **kw) for _, B, e in pairs])
        auc = np.mean(E[:, None] > C[None]) + 0.5 * np.mean(E[:, None] == C[None])
        name = "slowdown" if col == "mean_speed" else col
        print(f"  {name:10s} AUC {auc:.2f}   event median {np.median(E):6.2f}"
              f"   calm median {np.median(C):6.2f}")


if __name__ == "__main__":
    main()
