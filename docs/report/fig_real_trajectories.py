"""Timeline figure: worst zone state over time for the 9 Juelich corridor runs.
Needs outputs/real_trajectories/self_<run>.csv from src/eval_trajectories.py."""
import csv, collections, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
O = "outputs/real_trajectories"
col = {"CALIB": "#9a9a9a", "SAFE": "#1a9e3a", "WARNING": "#f2b01e", "STALLED": "#ec8a5a", "CRITICAL": "#d13b3b"}
order = ["CALIB", "SAFE", "WARNING", "STALLED", "CRITICAL"]
runs = [("uo-180-180-070", "exit 0.70 m"), ("uo-180-180-095", "exit 0.95 m"), ("uo-180-180-120", "exit 1.20 m"),
        ("uo-180-180-180", "exit 1.80 m"), ("uo-145-180-180", "entr. 1.45, exit 1.8"), ("uo-100-180-180", "entr. 1.00, exit 1.8"),
        ("uo-070-180-180", "entr. 0.70, exit 1.8"), ("uo-060-180-180", "entr. 0.60, exit 1.8"), ("uo-050-180-180", "entr. 0.50, exit 1.8")]
fig, ax = plt.subplots(figsize=(10, 4.6))
for k, (r, lab) in enumerate(runs):
    worst = {}
    for row in csv.DictReader(open(f"{O}/self_{r}.csv")):
        t, s = float(row["t_s"]), row["state"]
        worst[t] = max(worst.get(t, "CALIB"), s, key=order.index)
    ts = sorted(worst)
    segs, start = [], ts[0]
    for a, b in zip(ts, ts[1:] + [ts[-1] + 1 / 16]):
        if b == ts[-1] + 1 / 16 or worst[b] != worst[a]:
            segs.append((start, b, worst[a])); start = b
    for s0, s1, s in segs:
        ax.barh(k, s1 - s0, left=s0, color=col[s], height=0.7, linewidth=0)
ax.set_yticks(range(len(runs))); ax.set_yticklabels([f"{r}\n{l}" for r, l in runs], fontsize=7.5)
ax.invert_yaxis(); ax.set_xlabel("time since the first person entered (s)")
ax.axhline(2.5, color="k", lw=0.8, ls="--")
ax.text(101, 1, "exit narrowed\n(jam forms)", fontsize=8, va="center"); ax.text(101, 5.5, "free flow", fontsize=8, va="center")
ax.set_xlim(0, 112)
ax.set_title("Real people (Juelich corridor experiments): worst zone state over time", fontsize=10)
ax.legend(handles=[Patch(color=col[s], label=s) for s in order], ncol=5, fontsize=7.5, loc="lower center",
          bbox_to_anchor=(0.45, -0.32), frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig("docs/figs/real_trajectories_timeline.png", dpi=150)
