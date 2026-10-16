"""
See what changed: run the ORIGINAL pipeline and THIS version on the same
video and put the results side by side.

    # your own footage (needs ultralytics + yolo11n.pt, like before)
    python src/compare_versions.py --source data/campus.mp4 --preset real

    # a social-force crush clip (scale known: 60 px/m)
    python src/compare_versions.py --source data/crush.mp4 --preset crush \\
        --event-frame 450

    # a synthetic clip with a known event (gate closes at frame 300)
    python src/compare_versions.py --source data/test_crowd.mp4 \\
        --preset synthetic --event-frame 300

Writes to outputs/compare/<video name>/:
    side_by_side.mp4   left: before, right: after, frame for frame
    timeline.png       overall state over time, before vs after
    summary.txt        first alarm, time spent in alarm, number of alarms
    before.csv / after.csv, before.log / after.log   the raw runs

"Before" is src/crowd_risk.py as it was at commit 56e67b2 (7 Oct 2026),
fetched with git, so this needs to run inside the repository.
"""
import argparse
import csv
import os
import shlex
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_REF = "56e67b2"

PRESETS = {
    # README settings; the old code also needs its old persistence flag
    "synthetic": ("--detector blob --grid 6x4 --calib-frames 250 "
                  "--auto-scale 0.45", "--persist 10"),
    "real": ("--detector yolo --weights yolo11n.pt --imgsz 1280 --conf 0.15 "
             "--grid 4x3 --calib-frames 200 --auto-scale 0.45", ""),
    # make_crush_video.py clips: overhead camera at a known 60 px/m
    "crush": ("--detector blob --grid 6x4 --calib-frames 250 --px-per-m 60",
              "--persist 10"),
}

ORDER = ["CALIB", "SAFE", "WARNING", "STALLED", "CRITICAL"]
# status colours (BGR), the same as the annotated video
COLOUR = {"CALIB": (150, 150, 150), "SAFE": (12, 163, 12),
          "WARNING": (25, 178, 250), "STALLED": (90, 131, 236),
          "CRITICAL": (59, 59, 208)}
ALARM = {"WARNING", "STALLED", "CRITICAL"}


def fetch_old_code(dest):
    try:
        code = subprocess.run(["git", "show", f"{OLD_REF}:src/crowd_risk.py"],
                              cwd=HERE, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"cannot fetch the original code with git ({e}). "
                         "Run this inside the cloned repository.")
    with open(dest, "w") as fh:
        fh.write(code)


def run(script, source, args, out_dir, name):
    csv_path = os.path.join(out_dir, f"{name}.csv")
    vid = os.path.join(out_dir, f"{name}_annotated.mp4")
    cmd = [sys.executable, script, "--source", source, "--csv", csv_path,
           "--annotate", vid] + args
    print(f"[{name}] running ...", flush=True)
    env = dict(os.environ, PYTHONPATH=HERE)       # old code finds aws_iot
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    with open(os.path.join(out_dir, f"{name}.log"), "w") as fh:
        fh.write(" ".join(cmd) + "\n\n" + p.stdout + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"[{name}] failed:\n{p.stderr[-2000:]}")
    return csv_path, vid


def read_states(csv_path):
    """Per frame: the worst zone's state, and the set of all zone states."""
    seen, t = {}, {}
    with open(csv_path, newline="") as fc:
        for r in csv.DictReader(fc):
            f = int(r["frame"])
            t[f] = float(r["t_s"])
            seen.setdefault(f, set()).add(r["state"])
    frames = sorted(seen)
    worst = [max(seen[f], key=ORDER.index) for f in frames]
    return frames, worst, [t[f] for f in frames], [seen[f] for f in frames]


def summarise(name, frames, states, times, zone_sets):
    live = [(s, t, z) for s, t, z in zip(states, times, zone_sets)
            if s != "CALIB"]
    lines = [f"{name}"]
    if not live:
        return lines + ["  still calibrating when the video ended"]
    for st in ("WARNING", "STALLED", "CRITICAL"):
        first = next((t for _, t, z in live if st in z), None)
        lines.append(f"  first {st:8s} (any zone): " +
                     ("never" if first is None else f"{first:.1f} s"))
    live = [(None, s, t) for s, t, _ in live]
    on = [s in ALARM for _, s, _ in live]
    episodes = sum(1 for i, x in enumerate(on) if x and (i == 0 or not on[i - 1]))
    dur = live[-1][2] - live[0][2] or 1e-6
    lines.append(f"  monitored                : {dur:.1f} s after calibration")
    lines.append(f"  time in alarm            : {100 * np.mean(on):.1f} %")
    lines.append(f"  separate alarms          : {episodes}  "
                 f"({60 * episodes / dur:.1f} per minute)")
    return lines


def timeline(rows, out_png, event_s=None, width=1200):
    """Two horizontal strips, before and after, coloured by overall state."""
    t_max = max(r[3][-1] for r in rows)
    left, right, strip, gap, top = 110, 20, 34, 18, 50
    h = top + len(rows) * (strip + gap) + 90
    img = np.full((h, width, 3), 255, np.uint8)
    ink, muted = (40, 40, 40), (120, 120, 120)
    sx = (width - left - right) / max(t_max, 1e-6)
    cv2.putText(img, "Overall state over time (worst zone)", (left, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, 1, cv2.LINE_AA)
    for i, (label, _, states, times) in enumerate(rows):
        y = top + i * (strip + gap)
        cv2.putText(img, label, (10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    ink, 1, cv2.LINE_AA)
        for j, s in enumerate(states):
            x0 = left + int(times[j] * sx)
            x1 = left + int((times[j + 1] if j + 1 < len(times) else t_max) * sx)
            cv2.rectangle(img, (x0, y), (max(x1, x0 + 1), y + strip),
                          COLOUR[s], -1)
    y_axis = top + len(rows) * (strip + gap) - gap + 6
    step = 5 if t_max <= 90 else 10 if t_max <= 240 else 30
    for t in np.arange(0, t_max + 1e-6, step):
        x = left + int(t * sx)
        cv2.line(img, (x, y_axis), (x, y_axis + 5), muted, 1)
        cv2.putText(img, f"{t:.0f}s", (x - 10, y_axis + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, muted, 1, cv2.LINE_AA)
    if event_s is not None:
        x = left + int(event_s * sx)
        for yy in range(top - 6, y_axis, 6):           # dashed marker
            cv2.line(img, (x, yy), (x, yy + 3), ink, 2)
        cv2.putText(img, "event", (x + 4, top - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, ink, 1, cv2.LINE_AA)
    x = left
    for s in ORDER:                                    # legend, with names
        cv2.rectangle(img, (x, h - 32), (x + 14, h - 18), COLOUR[s], -1)
        cv2.putText(img, s, (x + 20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    ink, 1, cv2.LINE_AA)
        x += 40 + 11 * len(s)
    cv2.imwrite(out_png, img)


def side_by_side(before, after, out_path, max_w=1920):
    a, b = cv2.VideoCapture(before), cv2.VideoCapture(after)
    fps = a.get(cv2.CAP_PROP_FPS) or 15
    w, h = int(a.get(cv2.CAP_PROP_FRAME_WIDTH)), int(a.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_w / (2 * w))
    cw, ch = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    bar = 36
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (2 * cw, ch + bar))
    n = 0
    while True:
        oa, fa = a.read()
        ob, fb = b.read()
        if not (oa and ob):
            break
        canvas = np.full((ch + bar, 2 * cw, 3), 255, np.uint8)
        canvas[bar:, :cw] = cv2.resize(fa, (cw, ch))
        canvas[bar:, cw:] = cv2.resize(fb, (cw, ch))
        for x, text in ((10, "BEFORE (original code)"),
                        (cw + 10, "AFTER (this version)")):
            cv2.putText(canvas, text, (x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (40, 40, 40), 2, cv2.LINE_AA)
        cv2.line(canvas, (cw, 0), (cw, ch + bar), (40, 40, 40), 2)
        vw.write(canvas)
        n += 1
    vw.release()
    # mp4v plays in VLC but not in browsers; re-encode if ffmpeg is around
    if shutil.which("ffmpeg"):
        tmp = out_path + ".h264.mp4"
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                            out_path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "26", tmp])
        if r.returncode == 0:
            os.replace(tmp, out_path)
    return n


def main():
    ap = argparse.ArgumentParser(
        description="Run the original and the current pipeline side by side.")
    ap.add_argument("--source", required=True, help="a video file")
    ap.add_argument("--preset", choices=list(PRESETS), default="real")
    ap.add_argument("--event-frame", type=int, default=None,
                    help="ground-truth event frame, if known (synthetic clips)")
    ap.add_argument("--extra", default="",
                    help="more arguments for BOTH runs, e.g. '--max-frames 300'")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    name = os.path.splitext(os.path.basename(args.source))[0]
    out = args.out_dir or os.path.join("outputs", "compare", name)
    os.makedirs(out, exist_ok=True)

    common, old_only = PRESETS[args.preset]
    common = shlex.split(common) + shlex.split(args.extra)
    if args.event_frame is not None:
        common += ["--event-frame", str(args.event_frame)]

    old_script = os.path.join(out, "crowd_risk_original.py")
    fetch_old_code(old_script)
    b_csv, b_vid = run(old_script, args.source, common + shlex.split(old_only),
                       out, "before")
    a_csv, a_vid = run(os.path.join(HERE, "crowd_risk.py"), args.source,
                       common, out, "after")

    rows, report = [], []
    for label, path in (("BEFORE", b_csv), ("AFTER", a_csv)):
        frames, states, times, sets = read_states(path)
        rows.append((label, frames, states, times))
        report += summarise(label, frames, states, times, sets) + [""]
    fps = cv2.VideoCapture(args.source).get(cv2.CAP_PROP_FPS) or 15
    event_s = None if args.event_frame is None else args.event_frame / fps
    if event_s is not None:
        report.insert(0, f"event at {event_s:.1f} s\n")
    timeline(rows, os.path.join(out, "timeline.png"), event_s)
    n = side_by_side(b_vid, a_vid, os.path.join(out, "side_by_side.mp4"))

    text = "\n".join(report)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print("\n" + text)
    print(f"side_by_side.mp4 ({n} frames), timeline.png, summary.txt -> {out}/")


if __name__ == "__main__":
    main()
