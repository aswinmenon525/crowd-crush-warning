"""
Check the social-force simulator against its own ground truth BEFORE any
pipeline result on it is trusted.

    python src/validate_crush_sim.py --pair data/eval_crush/dev/pos_0000 \\
        --clips data/eval_crush/dev --out outputs/sim_validation.png

Plots, over time, for one event clip and its no-event twin (true values,
peak over 1 m x 1 m zones):
    1. density            must reach 4-6 /m^2 after the gate narrows
    2. velocity variance  must rise sharply after the gate narrows
    3. pressure rho*Var(v)
    4. total contact force: ~0 before the event, large after

With --clips it also checks every pos_/neg_ clip in a folder and prints,
per clip: peak density (1 m^2 and 2 m x 2 m), deepest body compression and
contact force before and after the event. Exit code 1 if any event clip
fails to reach 4 /m^2 or any body overlaps by more than 15 % of r_i + r_j.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FPS = 15
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
EVENT_C, TWIN_C = "#2a78d6", "#9b9a94"


def load(base):
    meta = json.load(open(base + ".json"))
    gx, gy = meta["truth_grid"]
    rows = list(csv.DictReader(open(base + "_truth.csv")))
    F = max(int(r["frame"]) for r in rows) + 1
    out = {c: np.zeros((F, gx * gy)) for c in
           ("density", "var_speed", "pressure", "contact_force", "count")}
    for r in rows:
        f, z = int(r["frame"]), int(r["zone"])
        for c in out:
            out[c][f, z] = float(r[c])
    out["meta"], out["grid"] = meta, (gx, gy)
    return out


def peak_2m(D, grid):
    """Peak density over 2 m x 2 m blocks of 1 m cells."""
    gx, gy = grid
    F = len(D)
    bx, by = gx // 2, gy // 2
    blocks = D.reshape(F, gy, gx)[:, :2 * by, :2 * bx]
    return blocks.reshape(F, by, 2, bx, 2).mean(axis=(2, 4)).max(axis=(1, 2))


def smooth(y, s=1.0):
    """Centred 1 s moving average that does not sag at the clip's ends."""
    k = max(1, int(s * FPS))
    ones = np.ones(k)
    return (np.convolve(y, ones, mode="same") /
            np.convolve(np.ones_like(y), ones, mode="same"))


def summary(base):
    d = load(base)
    m, ev = d["meta"], d["meta"]["event_frame"]
    F = len(d["density"])
    pre = slice(30, ev if ev else F)
    post = slice(ev, F) if ev else slice(0, 0)
    peak1 = d["density"].max(1)
    peak2 = peak_2m(d["density"], d["grid"])
    cf = d["contact_force"].sum(1)
    return dict(
        clip=os.path.basename(base), event_s=None if ev is None else ev / FPS,
        pre_peak1=peak1[pre].max(), pre_contact=cf[pre].max(),
        post_peak1=peak1[post].max() if ev else None,
        post_peak2=peak2[post].max() if ev else None,
        post_contact=cf[post].max() if ev else None,
        max_comp_cm=100 * m["max_compression_m"], min_ratio=m["min_distance_ratio"])


def plot_pair(pos, neg, out):
    P, N = load(pos), load(neg)
    ev = P["meta"]["event_frame"] / FPS
    t = np.arange(len(P["density"])) / FPS
    panels = [
        ("density", "Peak zone density (people/m²)", None),
        ("var_speed", "Peak zone velocity variance (m²/s²)", None),
        ("pressure", "Peak zone pressure ρ·Var(v) (1/s²)", None),
        ("contact_force", "Total contact force in view (kN)", "sum"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "axes.grid": True,
                         "grid.color": GRID, "axes.axisbelow": True,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for ax, (col, title, how) in zip(axs, panels):
        for D, c, lab in ((N, TWIN_C, "twin (gate never narrows)"),
                          (P, EVENT_C, "event clip")):
            y = D[col].sum(1) / 1000 if how == "sum" else D[col].max(1)
            ax.plot(t, y, color=c, lw=0.6, alpha=0.35)
            ax.plot(t, smooth(y), color=c, lw=2, label=lab)
        ax.axvline(ev, color=INK2, ls="--", lw=1)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
        if col == "density":
            ax.axhspan(4, 6, color="#d03b3b", alpha=0.08, lw=0)
            ax.text(1, 5, "crush regime 4–6 /m²", ha="left", va="center",
                    fontsize=8, color=INK2)
        if how == "sum":
            ax.legend(loc="upper left", frameon=False)
    axs[0].text(ev + 0.3, axs[0].get_ylim()[1] * 0.92, "gate narrows", fontsize=8, color=INK2)
    axs[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", help="path of an event clip without extension "
                                   "(…/pos_0000); its twin neg_ is found next to it")
    ap.add_argument("--clips", help="folder of pos_/neg_ clips to check")
    ap.add_argument("--out", default="outputs/sim_validation.png")
    ap.add_argument("--json", default=None, help="write the per-clip summary here")
    args = ap.parse_args()

    if args.pair:
        neg = os.path.join(os.path.dirname(args.pair),
                           "neg_" + os.path.basename(args.pair)[4:])
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        plot_pair(args.pair, neg, args.out)

    if args.clips:
        rows = [summary(p[:-5]) for p in sorted(glob.glob(os.path.join(args.clips, "*_[0-9]*.json")))]
        pos = [r for r in rows if r["event_s"] is not None]
        neg = [r for r in rows if r["event_s"] is None]
        fail = [r["clip"] for r in pos if r["post_peak1"] < 4] + \
               [r["clip"] for r in rows if r["min_ratio"] < 0.85]
        print(f"{len(pos)} event clips, {len(neg)} twins")
        print(f"  event clips, peak density after event (1 m²): min {min(r['post_peak1'] for r in pos):.0f}"
              f"  median {np.median([r['post_peak1'] for r in pos]):.0f}  max {max(r['post_peak1'] for r in pos):.0f} /m²")
        print(f"  event clips, peak density after event (2x2 m): min {min(r['post_peak2'] for r in pos):.2f}"
              f"  median {np.median([r['post_peak2'] for r in pos]):.2f}  max {max(r['post_peak2'] for r in pos):.2f} /m²")
        print(f"  all clips, peak density before event (1 m²): max {max(r['pre_peak1'] for r in rows):.0f} /m²")
        print(f"  contact force before event: max {max(r['pre_contact'] for r in rows):.0f} N | "
              f"after event: median of clip maxima {np.median([r['post_contact'] for r in pos]) / 1000:.1f} kN")
        print(f"  twins, peak contact force: max {max(r['pre_contact'] for r in neg):.0f} N")
        print(f"  deepest body compression: {max(r['max_comp_cm'] for r in rows):.1f} cm, "
              f"closest centres {min(r['min_ratio'] for r in rows):.3f} x (r_i + r_j)")
        if args.json:
            json.dump(rows, open(args.json, "w"), indent=1, default=float)
        if fail:
            print("FAIL:", ", ".join(sorted(set(fail))))
            sys.exit(1)
        print("PASS: every event clip reaches >= 4 /m², no body overlaps > 15 %")


if __name__ == "__main__":
    main()
