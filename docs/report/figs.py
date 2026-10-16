"""Figures for the report. Run from the repo root."""
import csv, json, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

S = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(S, "figs")
os.makedirs(OUT, exist_ok=True)
EV = "outputs/eval"

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BEFORE, AFTER, TRUTH = "#9b9a94", "#2a78d6", "#0b0b0b"
STATUS = {"SAFE": "#0ca30c", "WARNING": "#fab219", "STALLED": "#ec835a",
          "CRITICAL": "#d03b3b", "CALIB": "#969696"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)


def summary(tag, level="any"):
    return json.load(open(f"{EV}/dev_{tag}/summary.json"))["results"][level]


def bar_labels(ax, bars, fmt="{:.1f}%"):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, fmt.format(h),
                ha="center", va="bottom", fontsize=9, color=INK)


# ---------------------------------------------------------------- pipeline
def pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(-1, 103); ax.set_ylim(0, 32); ax.axis("off")
    def box(x, y, w, h, text, fc="#f3f2ef", ec="#c9c8c2", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9,
                fontweight="bold" if bold else "normal", color=INK)
    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=12, color=INK2, lw=1.2))
    box(0, 13, 11, 7, "Camera\nframe", bold=True)
    box(17, 22, 17, 7, "Detect people\n(count per zone)")
    box(17, 4, 17, 7, "Optical flow\n(motion, 1/3 s apart)")
    box(40, 22, 17, 7, "Density ρ\npeople / m²")
    box(40, 4, 17, 7, "Velocity of each\nperson (m/s)")
    box(63, 22, 17, 7, "PRESSURE\nρ × Var(v)", fc="#e7f0fb", ec=AFTER, bold=True)
    box(63, 4, 17, 7, "SLOWDOWN\nspeed vs normal", fc="#e7f0fb", ec=AFTER, bold=True)
    box(85, 9.5, 17, 14, "Per-zone state\n\nSAFE\nWARNING\nSTALLED\nCRITICAL", bold=False)
    arrow(11, 18, 17, 25); arrow(11, 15, 17, 8)
    arrow(34, 25.5, 40, 25.5); arrow(34, 7.5, 40, 7.5)
    arrow(57, 25.5, 63, 25.5); arrow(57, 7.5, 63, 7.5)
    arrow(57, 9, 63, 23)                      # velocity also feeds pressure
    arrow(80, 25.5, 85, 20); arrow(80, 7.5, 85, 13)
    ax.text(50, 0.3, "First ~17 s: each zone learns its own 'normal'. After that, every zone is compared with itself.",
            ha="center", fontsize=8.5, color=INK2, style="italic")
    save(fig, "pipeline.png")


# ---------------------------------------------------------------- scene
def scene():
    pos, neg = "data/eval/dev/pos_0005.mp4", "data/eval/dev/neg_0005.mp4"
    ev = json.load(open("data/eval/dev/pos_0005.json"))["event_frame"]
    fr = ev + 150
    imgs = []
    for p in (pos, neg):
        c = cv2.VideoCapture(p); c.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, im = c.read()
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.1))
    for ax, im, t in zip(axs, imgs, (f"Event clip: gate closed {150/15:.0f} s ago",
                                     "Its twin: same people, gate never closes")):
        ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis("off")
    save(fig, "scene.png")


# ---------------------------------------------------------------- detector
def detector():
    rows = json.load(open(os.path.join(S, "detector.json")))
    t = [r["t"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(t, [r["true_jam"] for r in rows], color=TRUTH, lw=2, label="true count")
    ax.plot(t, [r["new_jam"] for r in rows], color=AFTER, lw=2, label="new detector")
    ax.plot(t, [r["old_jam"] for r in rows], color=BEFORE, lw=2, label="old detector")
    ax.axvline(22, color=INK2, ls="--", lw=1)
    ax.text(22.4, 175, "gate closes", fontsize=8.5, color=INK2)
    ax.set_xlabel("time (s)"); ax.set_ylabel("people near the gate")
    ax.set_title("People near the gate: true vs detected")
    for key, col, lab in (("true_jam", TRUTH, "true"), ("new_jam", AFTER, "new"), ("old_jam", BEFORE, "old")):
        ax.text(t[-1] + 0.6, rows[-1][key], lab, color=col, va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 62)
    ax.legend(loc="upper left")
    save(fig, "detector.png")


# ---------------------------------------------------------------- rounding
def rounding():
    fps, v = 15, 2.23
    f = np.arange(0, 46)
    x_true = 100.37 + v * f
    x_draw = np.floor(x_true)                        # drawn at whole pixels
    per_frame = np.diff(x_draw) * fps
    k = 5                                            # 1/3 s at 15 fps
    per_third = (x_draw[k:] - x_draw[:-k]) / k * fps
    fig, axs = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for ax, y, xs, title in ((axs[0], per_frame, f[1:] / fps, "Measured over 1 frame (old)"),
                             (axs[1], per_third, f[k:] / fps, "Measured over 1/3 s (new)")):
        ax.axhline(v * fps, color=TRUTH, lw=1.5)
        ax.plot(xs, y, "o", ms=5, color=AFTER if "new" in title else BEFORE)
        ax.set_title(title); ax.set_xlabel("time (s)")
        ax.text(xs[-1], v * fps + 1.2, "true speed", ha="right", fontsize=8.5, color=INK)
    axs[0].set_ylabel("speed (px/s)")
    axs[0].set_ylim(20, 50)
    save(fig, "rounding.png")


# ---------------------------------------------------------------- AUC
def auc(before_tag, after_tag):
    import subprocess
    res = {}
    for tag in (before_tag, after_tag):
        out = subprocess.run([sys.executable, "src/separability.py", f"{EV}/dev_{tag}"],
                             capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > 2 and parts[1] == "AUC":
                res.setdefault(parts[0], {})[tag] = float(parts[2])
    json.dump(res, open(os.path.join(S, "auc.json"), "w"), indent=1)
    names = [("pressure", "Pressure ρ·Var(v)"), ("rho", "Density ρ"), ("slowdown", "Slowdown")]
    x = np.arange(len(names)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.2))
    b1 = ax.bar(x - w / 2 - 0.01, [res[n][before_tag] for n, _ in names], w, color=BEFORE, label="before")
    b2 = ax.bar(x + w / 2 + 0.01, [res[n][after_tag] for n, _ in names], w, color=AFTER, label="after")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}",
                    ha="center", fontsize=9)
    ax.axhline(0.5, color=INK2, ls="--", lw=1)
    ax.text(2.55, 0.52, "0.5 = no signal", fontsize=8.5, color=INK2, ha="right")
    ax.set_xticks(x, [l for _, l in names]); ax.set_ylim(0, 1.12); ax.set_ylabel("AUC")
    ax.set_title("Can each signal tell 'event' from 'calm'?", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    save(fig, "auc.png")
    return res


# ---------------------------------------------------------------- slowdown in action
def slowdown():
    def load(name):
        rows = list(csv.DictReader(open(f"{EV}/dev_2d_final/{name}.csv")))
        F = max(int(r["frame"]) for r in rows) + 1; Z = max(int(r["zone"]) for r in rows) + 1
        V = np.zeros((F, Z)); N = np.zeros((F, Z)); st = {}
        for r in rows:
            f, z = int(r["frame"]), int(r["zone"])
            V[f, z] = float(r["mean_speed"]); N[f, z] = float(r["count"]); st[(f, z)] = r["state"]
        return V, N, st
    a = 1 - np.exp(-1 / (2.0 * 15))
    def smooth(X):
        Y = X.copy(); Y[0] = X[1]
        for f in range(1, len(Y)): Y[f] = a * X[f] + (1 - a) * Y[f - 1]
        return Y
    ev = json.load(open("data/eval/dev/pos_0005.json"))["event_frame"]
    Vp, Np, stp = load("pos_0005"); Vn, Nn, _ = load("neg_0005")
    # the zone that alarmed first
    z = next(z for f in range(ev, len(Vp)) for z in range(Vp.shape[1])
             if stp.get((f, z)) in ("STALLED", "CRITICAL"))
    Sp, Sn = smooth(Vp[:, z]), smooth(Vn[:, z])
    Ns = smooth(Np[:, z])
    ok = Ns[60:250] >= 4
    normal = np.median(Sp[60:250][ok])
    t = np.arange(len(Sp)) / 15
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.axvspan(0, 250 / 15, color="#f1f0ed", lw=0)
    ax.text(8.3, 1.62, "learning 'normal'", ha="center", fontsize=8.5, color=INK2)
    ax.plot(t[1:], Sn[1:], color=BEFORE, lw=2, label="twin (no event)")
    ax.plot(t[1:], Sp[1:], color=AFTER, lw=2, label="event clip")
    ax.axhline(0.7 * normal, color=STATUS["STALLED"], lw=1.5, ls="--")
    ax.text(59.5, 0.7 * normal - 0.09, "alarm line = 0.7 × normal", ha="right", fontsize=8.5, color=INK)
    ax.axvline(ev / 15, color=INK2, ls="--", lw=1)
    ax.text(ev / 15 + 0.4, 1.62, "gate closes", fontsize=8.5, color=INK2)
    first = next(f for f in range(ev, len(Vp)) if stp.get((f, z)) in ("STALLED", "CRITICAL"))
    ax.plot([first / 15], [Sp[first]], "o", color=STATUS["STALLED"], ms=8, zorder=5)
    ax.annotate(f"STALLED raised\n{(first - ev) / 15:.1f} s after the event", (first / 15, Sp[first]),
                xytext=(first / 15 + 3, 0.35), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_ylim(0, 1.75); ax.set_xlim(0, 60)
    ax.set_xlabel("time (s)"); ax.set_ylabel("zone speed (m/s)")
    ax.set_title(f"Slowdown indicator in one zone (zone {z})")
    ax.legend(loc="lower left")
    save(fig, "slowdown.png")


# ---------------------------------------------------------------- before / after metrics
def before_after(before_tag, after_tag):
    b, a = summary(before_tag), summary(after_tag)
    keys = [("accuracy", "Accuracy"), ("sensitivity", "Events caught"), ("specificity", "Calm clips quiet")]
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.2))
    b1 = ax.bar(x - w / 2 - 0.01, [100 * b[k] for k, _ in keys], w, color=BEFORE, label="before")
    b2 = ax.bar(x + w / 2 + 0.01, [100 * a[k] for k, _ in keys], w, color=AFTER, label="after")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.axhline(85, color=INK2, ls="--", lw=1); ax.text(-0.62, 87, "target 85%", fontsize=8.5, color=INK2, ha="left")
    ax.set_xticks(x, [l for _, l in keys]); ax.set_ylim(0, 112); ax.set_ylabel("%"); ax.set_xlim(-0.65, 2.5)
    ax.set_title("Same 80 test clips, before vs after", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    save(fig, "before_after.png")


def steps():
    tags = [("baseline", "Original"), ("2a_detector", "+ detector\nfix"),
            ("2b_velocity", "+ velocity\nfix"), ("2c_decision", "+ new decision\nrules")]
    vals = [100 * summary(t)["accuracy"] for t, _ in tags]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    cols = [BEFORE, BEFORE, BEFORE, AFTER]
    bars = ax.bar(range(len(vals)), vals, 0.55, color=cols)
    bar_labels(ax, bars)
    ax.set_xticks(range(len(vals)), [l for _, l in tags]); ax.set_ylim(0, 112); ax.set_ylabel("accuracy (%)")
    ax.set_title("Accuracy after each step (40 tuning clips)")
    ax.text(2, 24, "measurements fixed,\nold thresholds\nstill tuned to noise",
            ha="center", fontsize=8.5, color=INK2)
    save(fig, "steps.png")


def ablation():
    rows = [("abl_pressure_only", "Pressure only"), ("abl_flowdt0", "Full, 1-frame velocity"),
            ("abl_stall_only", "Slowdown only"), ("2d_final", "Full system")]
    vals = [100 * summary(t)["accuracy"] for t, _ in rows]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bars = ax.barh(range(len(rows)), vals, 0.55, color=[BEFORE, BEFORE, BEFORE, AFTER])
    for b, v in zip(bars, vals):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [l for _, l in rows]); ax.set_xlim(0, 110)
    ax.set_xlabel("accuracy (%) on 80 clips"); ax.grid(axis="y", visible=False)
    ax.set_title("Which part does the work? (switch parts off)")
    save(fig, "ablation.png")


def latency(after_tag):
    lat = [float(r["latency_s"]) for r in csv.DictReader(open(f"{EV}/dev_{after_tag}/clips_any.csv"))
           if r["latency_s"] not in ("", "None")]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.hist(lat, bins=np.arange(0, 10.5, 0.5), color=AFTER, edgecolor="white", linewidth=2)
    m = np.median(lat)
    ax.axvline(m, color=INK, lw=1.5)
    ax.text(6.6, ax.get_ylim()[1] * 0.8, f"median {m:.1f} s\n(line)", fontsize=9)
    ax.set_xlim(0, 10); ax.set_xlabel("seconds from gate closing to first alarm (deadline 10 s)")
    ax.set_ylabel("clips"); ax.set_title("How fast is the warning?")
    save(fig, "latency.png")


def side_frame():
    c = cv2.VideoCapture("outputs/compare/pos_0005/side_by_side.mp4")
    c.set(cv2.CAP_PROP_POS_FRAMES, 500); ok, im = c.read()
    cv2.imwrite(os.path.join(OUT, "side_by_side.png"), im)


# ---------------------------------------------------------------- equations
def eq(name, tex, size=15):
    """Render one equation (matplotlib mathtext) to figs/eq_<name>.png."""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=size, color=INK)
    fig.savefig(os.path.join(OUT, f"eq_{name}.png"), dpi=220, bbox_inches="tight",
                pad_inches=0.04, facecolor="white")
    plt.close(fig)


EQUATIONS = {
    # pipeline
    "density": r"\rho_z = \frac{N_z}{A_z}\qquad \left[\frac{\mathrm{people}}{\mathrm{m}^2}\right]",
    "velocity": r"\mathbf{v}_i = \frac{\Delta \mathbf{x}_i}{\Delta t},\qquad \Delta t = \frac{1}{3}\,\mathrm{s},\qquad \Delta \mathbf{x}_i\,[\mathrm{m}] = \frac{\Delta \mathbf{x}_i\,[\mathrm{px}]}{s_{\mathrm{flow}}\cdot \mathrm{px\_per\_m}}",
    "variance": r"\mathrm{Var}_z(\mathbf{v}) = \frac{1}{N_z}\sum_{i \in z} \left|\mathbf{v}_i - \bar{\mathbf{v}}_z\right|^2 = \mathrm{Var}(v_x) + \mathrm{Var}(v_y)",
    "pressure": r"P_z = \rho_z \cdot \mathrm{Var}_z(\mathbf{v})\qquad \left[\frac{1}{\mathrm{s}^2}\right]",
    "ema": r"\hat{y}_t = \hat{y}_{t-1} + \alpha\,(y_t - \hat{y}_{t-1}),\qquad \alpha = 1 - e^{-\Delta t / \tau}",
    "zscore": r"z_z(t) = \frac{\ln(\hat{P}_z(t) + \varepsilon) - m_z}{s},\qquad m_z = \mathrm{median}\,\ln \hat{P}_z,\qquad s = 1.4826\cdot \mathrm{median}_z\,\mathrm{MAD}_z",
    "stall": r"\mathrm{STALLED}_z:\ \ \hat{v}_z < 0.7\,v_z^{\mathrm{normal}}\ \ \mathrm{and}\ \ \hat{N}_z \geq 4\ \ \mathrm{for} \geq 1\,\mathrm{s}",
    "states": r"\mathrm{WARNING}: z \geq 6\ (1\,\mathrm{s}) \qquad \mathrm{CRITICAL}: z \geq 8\ (1\,\mathrm{s})\ \ \mathrm{or\ STALLED\ for} \geq 3\,\mathrm{s}",
    "accuracy": r"\mathrm{Accuracy} = \frac{TP + TN}{N},\qquad \mathrm{Sens.} = \frac{TP}{TP + FN},\qquad \mathrm{Spec.} = \frac{TN}{TN + FP}",
    "wilson": r"\mathrm{CI}_{95} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}},\qquad z = 1.96",
    "auc": r"\mathrm{AUC} = \Pr\left(S_{\mathrm{event}} > S_{\mathrm{calm}}\right) + \frac{1}{2}\Pr\left(S_{\mathrm{event}} = S_{\mathrm{calm}}\right)",
    # social force
    "sf_main": r"m\,\frac{d\mathbf{v}_i}{dt} = m\,\frac{v^0_i(t)\,\mathbf{e}_i - \mathbf{v}_i}{\tau} + \sum_{j \neq i} \mathbf{f}_{ij} + \sum_{w} \mathbf{f}_{iw}",
    "sf_pair": r"\mathbf{f}_{ij} = \left[A\,e^{(r_{ij} - d_{ij})/B} + k\,g(r_{ij} - d_{ij})\right]\mathbf{n}_{ij} + \kappa\,g(r_{ij} - d_{ij})\,(\Delta\mathbf{v}_{ji}\cdot\mathbf{t}_{ij})\,\mathbf{t}_{ij}",
    "sf_wall": r"\mathbf{f}_{iw} = \left[A\,e^{(r_i - d_{iw})/B} + k\,g(r_i - d_{iw})\right]\mathbf{n}_{iw} - \kappa\,g(r_i - d_{iw})\,(\mathbf{v}_i\cdot\mathbf{t}_{iw})\,\mathbf{t}_{iw}",
    "sf_g": r"g(x) = \max(x, 0),\qquad r_{ij} = r_i + r_j,\qquad \mathbf{n}_{ij} = \frac{\mathbf{x}_i - \mathbf{x}_j}{d_{ij}}",
    "sf_impatience": r"v^0_i(t) = (1 - p_i)\,v^0_i(0) + p_i\,v_{\max},\qquad p_i = 1 - \frac{\bar{v}_i(t)}{v^0_i(0)}",
    "packing": r"\rho_{\max} = \frac{\pi / (2\sqrt{3})}{\pi r^2} = \frac{0.907}{\pi r^2}",
    "stability": r"T = 2\pi\sqrt{m/k} = 0.16\,\mathrm{s},\qquad \Delta t = \frac{1}{15 \times 14}\,\mathrm{s} = 4.8\,\mathrm{ms}",
    # homography
    "homography": r"(X,\,Y,\,1)^{\mathrm{T}} \propto H\,(u,\,v,\,1)^{\mathrm{T}},\qquad X = \frac{h_{11}u + h_{12}v + h_{13}}{h_{31}u + h_{32}v + h_{33}},\quad Y = \frac{h_{21}u + h_{22}v + h_{23}}{h_{31}u + h_{32}v + h_{33}}",
    "homography_v": r"\mathbf{v}_i = \frac{\mathcal{H}(\mathbf{p}_i) - \mathcal{H}(\mathbf{p}_i - \mathbf{d}_i)}{\Delta t},\qquad A_z = \mathrm{area}(\mathrm{cell}_z \cap \mathrm{camera\ footprint})",
}


def equations():
    for k, v in EQUATIONS.items():
        eq(k, v)


# ---------------------------------------------------------------- v2 figures
EC = "outputs/eval_crush"


def csumm(tag, level="any", base=EC):
    return json.load(open(f"{base}/dev_{tag}/summary.json"))["results"][level]


def sim_snapshots():
    """The new simulator: before the event, during the crush, and the twin."""
    ev = json.load(open("data/crush_demo.json"))["event_frame"]
    shots = [("data/crush_demo.mp4", ev - 60, "Before: gate open, people walk freely"),
             ("data/crush_demo.mp4", 750, "20 s after the gate narrows: crush behind it"),
             ("data/eval_crush/dev/neg_0000.mp4", 750, "Same moment in the twin: gate never narrows")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 2.6))
    for ax, (p, f, t) in zip(axs, shots):
        c = cv2.VideoCapture(p); c.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = c.read()
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=9); ax.axis("off")
    save(fig, "sim_snapshots.png")


def old_vs_new_sim():
    """Old blob scene vs new social-force scene, same moment after the event."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.9))
    c = cv2.VideoCapture("data/eval/dev/pos_0000.mp4")
    ev = json.load(open("data/eval/dev/pos_0000.json"))["event_frame"]
    c.set(cv2.CAP_PROP_POS_FRAMES, ev + 300); ok, a = c.read()
    c = cv2.VideoCapture("data/crush_demo.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, 750); ok, b = c.read()
    for ax, im, t in ((axs[0], a, "Old simulator: dots slow down, stop, overlap"),
                      (axs[1], b, "New simulator: bodies touch, compress, push")):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=10); ax.axis("off")
    save(fig, "old_vs_new_sim.png")


def packing():
    r = np.linspace(0.15, 0.36, 100)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(r, 0.907 / (np.pi * r ** 2), color=AFTER, lw=2)
    ax.axhspan(4, 6, color=STATUS["CRITICAL"], alpha=0.08, lw=0)
    ax.text(0.355, 5, "crush regime 4–6 /m²", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.axvspan(0.25, 0.35, color=BEFORE, alpha=0.18, lw=0)
    ax.text(0.30, 11.5, "Helbing 2000\nr = 0.25–0.35 m", ha="center", fontsize=8.5, color=INK2)
    ax.axvspan(0.20, 0.25, color=AFTER, alpha=0.12, lw=0)
    ax.text(0.225, 11.5, "ours\n0.20–0.25 m", ha="center", fontsize=8.5, color=INK)
    ax.set_xlabel("body radius r (m)"); ax.set_ylabel("max density (people/m²)")
    ax.set_ylim(0, 13); ax.set_xlim(0.15, 0.36)
    ax.set_title("Densest possible packing of bodies that cannot overlap")
    save(fig, "packing.png")


def pressure_question():
    """The Task 3 table as a chart: old vs new simulator."""
    rows = [("Pressure only:\naccuracy", 100 * summary("abl_pressure_only")["accuracy"], 100 * csumm("abl_pressure_only")["accuracy"]),
            ("Pressure only:\nevents caught", 100 * summary("abl_pressure_only")["sensitivity"], 100 * csumm("abl_pressure_only")["sensitivity"]),
            ("Slowdown only:\naccuracy", 100 * summary("abl_stall_only")["accuracy"], 100 * csumm("abl_stall_only")["accuracy"]),
            ("Full system:\naccuracy", 100 * summary("2d_final")["accuracy"], 100 * csumm("full")["accuracy"])]
    x = np.arange(len(rows)); w = 0.36
    fig, ax = plt.subplots(figsize=(8, 3.3))
    b1 = ax.bar(x - w / 2 - 0.01, [r[1] for r in rows], w, color=BEFORE, label="old simulator (people never push)")
    b2 = ax.bar(x + w / 2 + 0.01, [r[2] for r in rows], w, color=AFTER, label="new simulator (social force, pushing)")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.set_xticks(x, [r[0] for r in rows]); ax.set_ylim(0, 115); ax.set_ylabel("%")
    ax.set_title("Does pressure work when people push?", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    save(fig, "pressure_question.png")


def first_indicator():
    import collections, glob
    def first_state(path, ev):
        best = None
        for r in csv.DictReader(open(path)):
            if r["state"] in ("WARNING", "STALLED", "CRITICAL"):
                f = int(r["frame"])
                if best is None or f < best[0]:
                    best = (f, r["state"])
        if best is None:
            return "none"
        return "before event" if best[0] < ev else best[1]
    res = {}
    for name, run, data in (("Old simulator", "outputs/eval/dev_2d_final", "data/eval/dev"),
                            ("New simulator", f"{EC}/dev_full", "data/eval_crush/dev")):
        c = collections.Counter()
        for p in sorted(glob.glob(f"{run}/pos_*.csv")):
            ev = json.load(open(f"{data}/{os.path.basename(p)[:-4]}.json"))["event_frame"]
            c[first_state(p, ev)] += 1
        res[name] = c
    json.dump({k: dict(v) for k, v in res.items()}, open(os.path.join(S, "first_indicator.json"), "w"))
    cats = [("WARNING", "pressure (WARNING)", STATUS["WARNING"]), ("STALLED", "slowdown (STALLED)", STATUS["STALLED"]),
            ("CRITICAL", "CRITICAL", STATUS["CRITICAL"]), ("before event", "alarm before the event", BEFORE)]
    fig, ax = plt.subplots(figsize=(8, 2.2))
    for yi, name in enumerate(res):
        left = 0
        for key, lab, col in cats:
            v = res[name].get(key, 0)
            if v:
                ax.barh(yi, v, left=left, color=col, edgecolor="white", linewidth=2, label=lab if yi == 1 or key != "before event" else None)
                ax.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=9, color=INK)
                left += v
    ax.set_yticks([0, 1], list(res)); ax.invert_yaxis(); ax.set_xlim(0, 40)
    ax.set_xlabel("event clips (out of 40)"); ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, borderaxespad=0.2, fontsize=8.5)
    ax.set_title("Which signal raised the first alarm?", pad=24)
    save(fig, "first_indicator.png")


def latency_compare():
    def lat(run):
        return [float(r["latency_s"]) for r in csv.DictReader(open(f"{run}/clips_any.csv"))
                if r["latency_s"] not in ("", "None")]
    sets = [("Pressure only", lat(f"{EC}/dev_abl_pressure_only"), STATUS["WARNING"]),
            ("Slowdown only", lat(f"{EC}/dev_abl_stall_only"), STATUS["STALLED"]),
            ("Full system", lat(f"{EC}/dev_full"), AFTER)]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    rng = np.random.default_rng(0)
    for yi, (lab, v, col) in enumerate(sets):
        ax.plot(v, yi + rng.uniform(-0.15, 0.15, len(v)), "o", ms=5, color=col, alpha=0.8)
        m = np.median(v)
        ax.plot([m, m], [yi - 0.3, yi + 0.3], color=INK, lw=2)
        ax.text(m + 0.15, yi - 0.33, f"median {m:.1f} s", fontsize=8.5)
    ax.set_yticks(range(len(sets)), [s[0] for s in sets]); ax.invert_yaxis()
    ax.set_xlim(0, 10); ax.set_xlabel("seconds from gate narrowing to first alarm (new simulator)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Pressure warns earliest")
    save(fig, "latency_compare.png")


def v2_figs():
    sim_snapshots(); old_vs_new_sim(); packing(); pressure_question(); first_indicator(); latency_compare()
    import shutil
    shutil.copy("outputs/sim_validation.png", os.path.join(OUT, "sim_validation.png"))
    c = cv2.VideoCapture("outputs/crush_annotated.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, 700); ok, im = c.read()
    cv2.imwrite(os.path.join(OUT, "crush_annotated.png"), im)
    c = cv2.VideoCapture("outputs/crush_compare.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, 560); ok, im = c.read()
    cv2.imwrite(os.path.join(OUT, "crush_compare.png"), im)
    shutil.copy("outputs/compare/crush_demo/timeline.png", os.path.join(OUT, "timeline_crush.png"))


def auc_v2():
    """AUC: old simulator (measured), new simulator (truth and measured)."""
    import subprocess
    def run(args):
        out = subprocess.run([sys.executable, "src/separability.py"] + args,
                             capture_output=True, text=True, check=True).stdout
        return {l.split()[0]: float(l.split()[2]) for l in out.splitlines()
                if len(l.split()) > 2 and l.split()[1] == "AUC"}
    res = {"old_measured": run([f"{EV}/dev_2d_final"]),
           "new_truth": run(["--truth", "--data-dir", "data/eval_crush", "--min-people", "2"]),
           "new_measured": run([f"{EC}/dev_full", "--data-dir", "data/eval_crush"])}
    json.dump(res, open(os.path.join(S, "auc_v2.json"), "w"), indent=1)
    names = [("pressure", "Pressure"), ("rho", "Density"), ("var_speed", "Velocity\nvariance"), ("slowdown", "Slowdown")]
    x = np.arange(len(names)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k, (key, lab, col) in enumerate((("old_measured", "old simulator, measured", BEFORE),
                                         ("new_truth", "new simulator, ground truth", "#1baf7a"),
                                         ("new_measured", "new simulator, measured by camera pipeline", AFTER))):
        bars = ax.bar(x + (k - 1) * (w + 0.02), [res[key][n] for n, _ in names], w, color=col, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}",
                    ha="center", fontsize=8)
    ax.axhline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xticks(x, [l for _, l in names]); ax.set_ylim(0, 1.15); ax.set_ylabel("AUC")
    ax.set_title("Signal strength: can each signal tell event from calm?", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2, fontsize=8)
    save(fig, "auc_v2.png")
    return res


def speed_by_row():
    """Calm walking speed by distance from a tilted camera."""
    import glob
    def rows(run):
        acc = {}
        for p in sorted(glob.glob(f"{run}/neg_*.csv")):
            for r in csv.DictReader(open(p)):
                if int(r["frame"]) >= 60 and int(r["count"]) >= 3:
                    acc.setdefault(int(r["zone"]) // 6, []).append(float(r["mean_speed"]))
        return [float(np.median(acc[k])) for k in sorted(acc)]
    data = [("overhead camera (reference)", rows(f"{EC}/dev_full"), INK),
            ("tilted, single scale 45 px/m", rows(f"{EC}/dev_tilt_scalar"), BEFORE),
            ("tilted, homography", rows(f"{EC}/dev_tilt_homography"), AFTER)]
    json.dump({k: v for k, v, _ in data}, open(os.path.join(S, "speed_by_row.json"), "w"), indent=1)
    x = np.arange(4); w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 3.1))
    for k, (lab, v, col) in enumerate(data):
        bars = ax.bar(x + (k - 1) * (w + 0.02), v, w, color=col, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["row 1\n(far)", "row 2", "row 3", "row 4\n(near)"]); ax.set_ylim(0, 1.85)
    ax.set_ylabel("calm walking speed (m/s)")
    ax.set_title("Same people, same speed — measured by distance from the camera", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2, fontsize=8)
    save(fig, "speed_by_row.png")


def zone_size():
    runs = [("6×4 grid\n(6 m² zones)", "full"), ("12×8 grid\n(1.5 m² zones)", "grid12x8"),
            ("gate strips\n(1–9 m² zones)", "grid_gate")]
    S_ = [csumm(t) for _, t in runs]
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.9))
    b = axs[0].bar(range(3), [100 * s["accuracy"] for s in S_], 0.55, color=[BEFORE, AFTER, AFTER])
    bar_labels(axs[0], b)
    axs[0].set_xticks(range(3), [r[0] for r in runs], fontsize=8.5); axs[0].set_ylim(0, 112)
    axs[0].set_ylabel("accuracy (%)"); axs[0].set_title("Accuracy (all alarms)")
    med = [s["latency_median_s"] or 0 for s in S_]; p95 = [s["latency_p95_s"] or 0 for s in S_]
    xx = np.arange(3); w = 0.36
    b1 = axs[1].bar(xx - w / 2 - 0.01, med, w, color=AFTER, label="median")
    b2 = axs[1].bar(xx + w / 2 + 0.01, p95, w, color=BEFORE, label="95th percentile")
    for bars in (b1, b2):
        for bb in bars:
            axs[1].text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.1, f"{bb.get_height():.1f}", ha="center", fontsize=8)
    axs[1].set_xticks(xx, [r[0] for r in runs], fontsize=8.5); axs[1].set_ylabel("seconds")
    axs[1].set_title("Time from event to first alarm"); axs[1].legend(loc="upper right", fontsize=8)
    axs[1].set_ylim(0, max(p95) * 1.3 + 0.5)
    save(fig, "zone_size.png")


def tilt_pair():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.0))
    for ax, n, t in ((axs[0], "tilt_scalar.png", "Single scale: pixel rectangles, wrong floor sizes"),
                     (axs[1], "tilt_homography.png", "Homography: true 2.7 × 2.25 m floor squares")):
        im = cv2.imread(os.path.join(OUT, n))
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=10); ax.axis("off")
    save(fig, "tilt_pair.png")


def geometry_frames():
    """Frame 700 of three annotated runs: tilted single scale, tilted
    homography, and non-uniform gate zones."""
    import subprocess, tempfile
    tilt = "data/eval_crush_tilt/dev/pos_0000.mp4"
    base = ["--detector", "blob", "--calib-frames", "250"]
    runs = [("tilt_scalar.png", tilt, ["--grid", "6x4", "--px-per-m", "45"]),
            ("tilt_homography.png", tilt, ["--homography", "data/eval_crush_tilt/homography.json",
                                           "--grid-x", "0,2.6667,5.3333,8,10.6667,13.3333,16",
                                           "--grid-y", "0,2.25,4.5,6.75,9"]),
            ("grid_gate.png", "data/crush_demo.mp4", ["--px-per-m", "60", "--grid-x", "0,4,8,9,10,11,12,16",
                                                      "--grid-y", "0,2.25,3.5,4.5,5.5,6.75,9"])]
    with tempfile.TemporaryDirectory() as tmp:
        for name, src, extra in runs:
            vid = os.path.join(tmp, name + ".mp4")
            subprocess.run([sys.executable, "src/crowd_risk.py", "--source", src, "--csv",
                            os.path.join(tmp, name + ".csv"), "--annotate", vid] + base + extra,
                           check=True, capture_output=True)
            c = cv2.VideoCapture(vid); c.set(cv2.CAP_PROP_POS_FRAMES, 700); ok, im = c.read()
            cv2.imwrite(os.path.join(OUT, name), im)


def build_v2():
    """Everything version 2 of the report needs (run after the evaluations)."""
    equations(); v2_figs(); auc_v2(); speed_by_row(); zone_size(); geometry_frames(); tilt_pair()


if __name__ == "__main__":
    before = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    pipeline(); scene(); detector(); rounding(); slowdown(); steps(); ablation()
    latency("2d_final"); side_frame()
    before_after(before, "2d_final"); auc(before, "2d_final")
    for n in ("neg_0005", "pos_0005"):
        import shutil
        shutil.copy(f"outputs/compare/{n}/timeline.png", os.path.join(OUT, f"timeline_{n}.png"))
    if os.path.exists("outputs/eval_crush/dev_full"):
        build_v2()
    print(sorted(os.listdir(OUT)))
