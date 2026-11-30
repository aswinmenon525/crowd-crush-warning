"""Same measurements on simulator, real trajectories and real video.

    python docs/report/fig_sim_vs_real.py [extra.csv:"label":t_min ...]

Reads per-zone logs (crowd_risk.py / eval_trajectories.py CSV columns)
and plots, per input: highest zone density, median speed and median
velocity variance over zones holding >= 4 people, and the worst zone state.
Real video: frames before the scale is measured (first ~2 s, placeholder
40 px/m) are left out. Writes outputs/analysis_sim_vs_real/.
"""
import collections, csv, json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ORDER = ["CALIB", "SAFE", "WARNING", "STALLED", "CRITICAL"]
COL = {"CALIB": "#9a9a9a", "SAFE": "#1a9e3a", "WARNING": "#f2b01e", "STALLED": "#ec8a5a", "CRITICAL": "#d13b3b"}
OUT = "outputs/analysis_sim_vs_real"
INPUTS = [  # label, per-zone CSV, event time (s) or None, first usable time (s)
    ("SIMULATOR (Python): gate closes at 29.3 s", "outputs/before_after/physics_danger/after.csv", 29.33, 0),
    ("SIMULATOR: calm twin, gate never closes", "outputs/before_after/physics_calm/after.csv", None, 0),
    ("REAL PEOPLE (Juelich): exit narrowed to 0.7 m", "outputs/real_trajectories/self_uo-180-180-070.csv", None, 0),
    ("REAL PEOPLE (Juelich): wide exit, free flow", "outputs/real_trajectories/self_uo-180-180-180.csv", None, 0),
    ("REAL VIDEO (Pooram) shot B, person detector", "data/real/shot_B.csv", None, 1.6),
    ("REAL VIDEO (Pooram) shot C, person detector", "data/real/shot_C.csv", None, 2.4),
]
for extra in sys.argv[1:]:
    path, label, tmin = extra.split(":")
    INPUTS.append((label, path, None, float(tmin)))


def load(path, tmin):
    F = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if float(r["t_s"]) >= tmin:
            F[float(r["t_s"])].append(r)
    out = collections.defaultdict(list)
    for t in sorted(F):
        rs = F[t]; occ = [r for r in rs if int(r["count"]) >= 4]
        out["t"].append(t); out["people"].append(sum(int(r["count"]) for r in rs))
        out["rho"].append(max(float(r["rho"]) for r in rs))
        out["speed"].append(np.median([float(r["mean_speed"]) for r in occ]) if occ else np.nan)
        out["var"].append(np.median([float(r["var_speed"]) for r in occ]) if occ else np.nan)
        out["state"].append(max((r["state"] for r in rs), key=ORDER.index))
    return {k: np.array(v) for k, v in out.items()}


os.makedirs(OUT, exist_ok=True)
fig, axes = plt.subplots(len(INPUTS), 4, figsize=(14, 2.1 * len(INPUTS)))
table = []
for i, (title, path, ev, tmin) in enumerate(INPUTS):
    d = load(path, tmin)
    post = d["state"] != "CALIB"
    for j, (k, lab) in enumerate((("rho", "highest zone density (people/m²)"), ("speed", "median zone speed (m/s)"),
                                  ("var", "median Var(v) (m²/s²)"))):
        ax = axes[i, j]; ax.plot(d["t"], d[k], lw=1.1, color="#2a78d6")
        ax.set_title(lab if i == 0 else "", fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=.25)
        if ev: ax.axvline(ev, color="k", ls="--", lw=0.8)
    ax = axes[i, 3]
    dt = np.median(np.diff(d["t"]))
    s0 = 0
    for k in range(1, len(d["t"]) + 1):
        if k == len(d["t"]) or d["state"][k] != d["state"][s0] or d["t"][k] - d["t"][k - 1] > 3 * dt:
            ax.axvspan(d["t"][s0], d["t"][k - 1] + dt, color=COL[d["state"][s0]], lw=0); s0 = k
    ax.set_xlim(d["t"][0], d["t"][-1] + dt); ax.set_yticks([]); ax.tick_params(labelsize=7)
    ax.set_title("worst zone state (white = frame skipped)" if i == 0 else "", fontsize=8)
    if ev: ax.axvline(ev, color="k", ls="--", lw=0.8)
    axes[i, 0].set_ylabel(title.replace(": ", ":\n"), fontsize=7, rotation=0, ha="right", va="center", labelpad=8)
    st = collections.Counter(d["state"][post]); n = max(post.sum(), 1)
    table.append({"input": title, "seconds": round(float(d["t"][-1] - d["t"][0]), 1),
                  "people_per_frame": round(float(np.mean(d["people"])), 1),
                  "max_zone_density": round(float(np.nanmax(d["rho"])), 2),
                  "speed_median": round(float(np.nanmedian(d["speed"][post])), 2),
                  "speed_min": round(float(np.nanmin(d["speed"][post])), 2),
                  "var_median": round(float(np.nanmedian(d["var"][post])), 3),
                  **{f"pct_{s}": round(100 * st[s] / n, 1) for s in ("SAFE", "WARNING", "STALLED", "CRITICAL")}})
for ax in axes[-1]: ax.set_xlabel("time (s)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/signals_sim_vs_real.png", dpi=130)
json.dump(table, open(f"{OUT}/values.json", "w"), indent=1)
for r in table:
    print(f"{r['input'][:46]:46s} people {r['people_per_frame']:6.1f}  max dens {r['max_zone_density']:4.1f}  "
          f"speed {r['speed_median']:.2f} (min {r['speed_min']:.2f})  Var {r['var_median']:.3f}  "
          f"SAFE {r['pct_SAFE']:5.1f}%  STALL {r['pct_STALLED']:4.1f}%  CRIT {r['pct_CRITICAL']:4.1f}%")
