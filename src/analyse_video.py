"""
Analyse any video file with one command: prepares it, runs crowd_risk.py
with settings that suit the footage, and writes a playable annotated video
plus a plain-text summary.

    python src/analyse_video.py data/real/myclip.mp4
    python src/analyse_video.py clip.mp4 --camera moving --crowd packed
    python src/analyse_video.py unstable.mp4 --event-time 12      # AI demo pair
    python src/analyse_video.py tv.mp4 --start 8 --end 22 \\
        --crop 0,0,1918,985 --mask "1630,80,1840,195;0,155,290,215"

What it does
    1. prepare   cut --start/--end, --crop the useful picture (drops a TV
                 ticker or an ad frame), paint over --mask boxes (logos),
                 resample to 15 fps, the rate the system was tested at
    2. analyse   runs src/crowd_risk.py; the first --calib-s seconds are
                 used to learn what normal looks like, so they must be calm
    3. report    <out>/<name>_analysed.mp4, <name>.csv (per zone, per frame)
                 and <name>_summary.txt

Choosing the options
    --camera steady   fixed camera (default)
    --camera moving   panning / zooming / handheld: camera motion removed
    --crowd normal    people clearly visible (default)
    --crowd packed    shoulder to shoulder, mostly heads: tiled detection,
                      lower confidence. ~1 s per frame on a laptop CPU
    --detector head   head model (YOLO11n fine-tuned on Open Images heads,
                      data/heads/train_head.py); scale from 0.18 m head width
    --detector blob   only for the simulator's circle videos

A broadcast with camera cuts: analyse each shot separately with
--start / --end. Each shot then learns its own normal.

Never commit videos or the outputs; data/ and outputs/ are gitignored.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 15
# detector settings per (detector, crowd); tiled settings chosen on the
# Open Images val photos, never on the held-out test photos
DETECT = {
    ("yolo", "normal"): ["--imgsz", "1280", "--conf", "0.15"],
    ("yolo", "packed"): ["--tiles", "4x3", "--imgsz", "960", "--conf", "0.10"],
    ("head", "normal"): ["--imgsz", "1280", "--conf", "0.25"],
    ("head", "packed"): ["--tiles", "4x3", "--imgsz", "960", "--conf", "0.25"],
}
BODY_WIDTH_M = {"yolo": 0.45, "head": 0.18}     # shoulders; adult head incl. hair
ALARMS = ("WARNING", "STALLED", "CRITICAL")


def parse_box(s):
    x0, y0, x1, y1 = (int(float(v)) for v in s.split(","))
    return x0, y0, x1, y1


def prepare(src, dst, start=0.0, end=None, crop=None, masks=(), fps=FPS):
    """Cut, crop, mask and resample to fps. Returns (frames, width, height)."""
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    sfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = crop or (0, 0, W0, H0)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W0, x1), min(H0, y1)
    W, H = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2       # codecs want even sizes
    mask = np.zeros((H, W), np.uint8)
    for mx0, my0, mx1, my1 in masks:                    # in ORIGINAL pixels
        mask[max(0, my0 - y0):max(0, my1 - y0), max(0, mx0 - x0):max(0, mx1 - x0)] = 255
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i, n, next_t = 0, 0, start
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / sfps
        i += 1
        if end is not None and t > end:
            break
        if t + 0.5 / sfps < next_t:
            continue
        next_t += 1.0 / fps
        g = f[y0:y0 + H, x0:x0 + W]
        if mask.any():
            # inpaint on a half-size copy (fast), so a logo leaves a smooth
            # patch with no hard edges for the camera tracker to lock onto
            small = cv2.resize(g, None, fx=0.5, fy=0.5)
            ms = cv2.resize(mask, (small.shape[1], small.shape[0]))
            fill = cv2.resize(cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA), (W, H))
            g = np.where(mask[..., None] > 0, fill, g)
        out.write(g)
        n += 1
    out.release()
    return n, W, H


def pipeline_args(a, calib_frames, event_frame):
    args = ["--grid", a.grid, "--calib-frames", str(calib_frames)]
    if a.detector == "blob":
        args += ["--detector", "blob"]
    else:
        w = a.weights or ("models/yolo11n_head.pt" if a.detector == "head" else "yolo11n.pt")
        if a.detector == "head" and not os.path.exists(w):
            raise SystemExit(f"head model {w} not found: download it from the "
                             "project's GitHub Release, or train it with "
                             "data/heads/train_head.py (see docs/HEAD_DETECTION.md)")
        args += ["--detector", "yolo", "--weights", w] + DETECT[(a.detector, a.crowd)]
    if a.px_per_m:
        args += ["--px-per-m", str(a.px_per_m)]
    elif a.detector != "blob":
        args += ["--auto-scale", str(BODY_WIDTH_M[a.detector])]
    else:
        args += ["--auto-scale", "0.45"]
    if a.camera == "moving":
        args += ["--camera-motion", "compensate"]
    if event_frame is not None:
        args += ["--event-frame", str(event_frame)]
    return args


def summarise(csv_path, start, event_time, calib_s):
    per_frame = defaultdict(list)
    with open(csv_path, newline="") as fc:
        for r in csv.DictReader(fc):
            per_frame[int(r["frame"])].append(r)
    frames = sorted(per_frame)
    if not frames:
        return ["no frames were analysed"]
    people = [sum(int(r["count"]) for r in per_frame[f]) for f in frames]
    zone_t = Counter(r["state"] for f in frames for r in per_frame[f]
                     if r["state"] != "CALIB")
    total = sum(zone_t.values())
    first, secs = {}, Counter()
    for f in frames:
        st = {r["state"] for r in per_frame[f]}
        for s in ALARMS:
            if s in st:
                secs[s] += 1 / FPS
                first.setdefault(s, f / FPS + start)
    worst_any = min(first.values()) if first else None
    L = [f"analysed      : {start:.1f} - {start + frames[-1] / FPS:.1f} s of the "
         f"original video ({len(frames)} frames at {FPS} fps)",
         f"learning time : first {calib_s:.1f} s (assumed calm)",
         f"people found  : {np.mean(people):.0f} per frame on average "
         f"(min {min(people)}, max {max(people)})"]
    if total:
        L.append("zone-time     : " + ", ".join(
            f"{s} {100 * zone_t[s] / total:.0f} %"
            for s in ("SAFE",) + ALARMS if zone_t[s]))
    for s in ALARMS:
        if s in first:
            L.append(f"first {s:9s}: {first[s]:.1f} s  (at least one zone in "
                     f"{s} for {secs[s]:.1f} s in total)")
    if not first:
        L.append("alarms        : none - every zone stayed SAFE")
    if event_time is not None:
        if worst_any is None:
            L.append(f"vs event at {event_time:.1f} s: MISSED (no alarm)")
        elif worst_any < event_time:
            L.append(f"vs event at {event_time:.1f} s: alarm came "
                     f"{event_time - worst_any:.1f} s BEFORE the event (false alarm)")
        else:
            L.append(f"vs event at {event_time:.1f} s: first alarm "
                     f"{worst_any - event_time:.1f} s after it")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--camera", choices=["steady", "moving"], default="steady")
    ap.add_argument("--crowd", choices=["normal", "packed"], default="normal")
    ap.add_argument("--detector", choices=["yolo", "head", "blob"], default="yolo",
                    help="yolo: YOLO11n person boxes; head: head model; "
                         "blob: simulator circles")
    ap.add_argument("--weights", default=None,
                    help="default yolo11n.pt, or models/yolo11n_head.pt for --detector head")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--crop", type=parse_box, default=None, metavar="x0,y0,x1,y1",
                    help="keep only this rectangle (original pixels)")
    ap.add_argument("--mask", default="", metavar="BOXES",
                    help="boxes to paint over, 'x0,y0,x1,y1;x0,y0,x1,y1' "
                         "(original pixels): logos, clocks, captions")
    ap.add_argument("--calib-s", type=float, default=None,
                    help="seconds of calm footage to learn normal from "
                         "(default: a third of the clip, 3-20 s)")
    ap.add_argument("--event-time", type=float, default=None,
                    help="when the danger starts, seconds in the ORIGINAL "
                         "video, if known (AI demo, own recording)")
    ap.add_argument("--grid", default="4x3", help="zones, columns x rows")
    ap.add_argument("--px-per-m", type=float, default=None,
                    help="known scale; default: estimated from body width")
    ap.add_argument("--out", default="outputs/analysed")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.video))[0]
    prep = os.path.join(a.out, f"{name}_prepared.mp4")
    masks = [parse_box(b) for b in a.mask.split(";") if b.strip()]
    print(f"[1/3] preparing {a.video} ...")
    n, W, H = prepare(a.video, prep, a.start, a.end, a.crop, masks)
    dur = n / FPS
    if n < 3 * FPS:
        raise SystemExit(f"only {dur:.1f} s of video: too short to learn normal")

    calib_s = a.calib_s or float(np.clip(dur / 3, 3, 20))
    event_frame = None
    if a.event_time is not None:
        event_frame = int(round((a.event_time - a.start) * FPS))
        if calib_s * FPS >= event_frame:
            calib_s = 0.8 * event_frame / FPS
            print(f"[warn] learning time shortened to {calib_s:.1f} s so it "
                  "ends before the event")
    calib_frames = int(calib_s * FPS)

    csv_path = os.path.join(a.out, f"{name}.csv")
    raw = os.path.join(a.out, f"{name}_annotated_raw.mp4")
    cmd = [sys.executable, os.path.join(HERE, "crowd_risk.py"), "--source", prep,
           "--csv", csv_path, "--annotate", raw] + pipeline_args(a, calib_frames, event_frame)
    print(f"[2/3] analysing {n} frames ({dur:.1f} s); learning normal from the "
          f"first {calib_s:.1f} s ...")
    print("      " + " ".join(cmd[1:]))
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    with open(os.path.join(a.out, f"{name}_log.txt"), "w") as fl:
        fl.write(" ".join(cmd) + "\n\n" + log)
    if p.returncode != 0:
        raise SystemExit("crowd_risk.py failed:\n" + log[-2000:])

    final = os.path.join(a.out, f"{name}_analysed.mp4")
    if shutil.which("ffmpeg"):
        # mp4v plays in VLC but not in most browsers / phones; H.264 does
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
                        "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", final], check=True)
        os.remove(raw)
    else:
        os.replace(raw, final)
    os.remove(prep)

    lines = summarise(csv_path, a.start, a.event_time, calib_s)
    notes = [l for l in log.splitlines() if l.startswith(("[scale]", "[calib]", "[camera]"))]
    with open(os.path.join(a.out, f"{name}_summary.txt"), "w") as fs:
        fs.write(f"{a.video}\n  camera: {a.camera}, crowd: {a.crowd}, "
                 f"detector: {a.detector}\n\n")
        fs.write("\n".join(lines) + "\n\n" + "\n".join(notes) + "\n\n")
        fs.write("Read with care: thresholds are learned from this clip's first "
                 "seconds, density uses an estimated scale, and the detector "
                 "undercounts packed crowds. Accuracy numbers come from "
                 "src/evaluate.py, not from single videos.\n")
    print("[3/3] done")
    print("\n".join("      " + l for l in lines))
    print(f"      video   -> {final}\n      summary -> "
          f"{os.path.join(a.out, name + '_summary.txt')}\n      per-zone log -> {csv_path}")


if __name__ == "__main__":
    main()
