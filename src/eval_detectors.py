"""
How many people does each detector find? Scored on photos with hand-drawn
head boxes (YOLO label files, one 'class cx cy w h' line per head).

    python src/eval_detectors.py --images data/heads/yolo/images/test \\
        --stage "person_1pass:yolo11n.pt:0:1280:0.15:" \\
        --stage "person_tiled:yolo11n.pt:0:960:0.10:4x3" \\
        --stage "head_1pass:head.pt:0:1024:0.25:" \\
        --out docs/results_detectors

Each --stage is name:weights:class:imgsz:conf:tiles[:merge_ios]
(tiles empty = one pass; merge_ios e.g. 0.6 also merges part-boxes).

Scores, per stage
    count error     |found - true| / true, per photo (median and mean),
                    and total found / total true heads
    recall          labelled heads that were found
    precision       detections that matched a labelled head

Matching (one detection per head, greedy by confidence)
    head boxes      IoU >= 0.5 with the labelled head (the usual rule)
    person boxes    the labelled head's centre lies inside the top 40 % of
                    the person box: a whole-body box cannot overlap a head
                    box by 50 %, but it does contain that person's head

Labels are not exhaustive in big crowds (far rows are often unlabelled),
so precision is a lower bound for every stage alike.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowd_risk import YoloDetector  # noqa: E402


def read_labels(path, W, H):
    b = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) == 5:
                cx, cy, w, h = (float(v) for v in p[1:])
                b.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return np.array(b).reshape(-1, 4)


def iou(a, b):
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(det, conf, gt, kind):
    """Greedy one-to-one matching; returns number of matched heads."""
    if len(det) == 0 or len(gt) == 0:
        return 0
    if kind == "head":
        ok = iou(det, gt) >= 0.5
    else:
        cx = (gt[:, 0] + gt[:, 2]) / 2
        cy = (gt[:, 1] + gt[:, 3]) / 2
        top = det[:, 1] + 0.4 * (det[:, 3] - det[:, 1])
        ok = ((cx[None] >= det[:, 0:1]) & (cx[None] <= det[:, 2:3]) &
              (cy[None] >= det[:, 1:2]) & (cy[None] <= top[:, None]))
    used = np.zeros(len(gt), bool)
    n = 0
    for d in np.argsort(-conf):
        cand = np.flatnonzero(ok[d] & ~used)
        if len(cand):
            # among allowed heads, the one closest to the box's top centre
            bx = (det[d, 0] + det[d, 2]) / 2
            j = cand[np.argmin(np.abs((gt[cand, 0] + gt[cand, 2]) / 2 - bx))]
            used[j] = True
            n += 1
    return n


def run_stage(spec, images, label_dir):
    name, weights, cls, imgsz, conf, tiles, *rest = spec.split(":")
    ios = float(rest[0]) if rest and rest[0] else None
    det = YoloDetector(weights, float(conf), [int(cls)], int(imgsz),
                       tuple(int(v) for v in tiles.split("x")) if tiles else None, ios)
    kind = "head" if "head" in os.path.basename(weights).lower() else "person"
    rows, t0 = [], time.time()
    for p in images:
        im = cv2.imread(p)
        H, W = im.shape[:2]
        gt = read_labels(os.path.join(label_dir, os.path.basename(p)[:-4] + ".txt"), W, H)
        if det.tiles:
            boxes = det._tiled(im)
            conf_ = det.last_conf
        else:
            boxes, conf_ = det._predict(im)
        m = match(boxes, conf_, gt, kind)
        rows.append({"image": os.path.basename(p), "true": len(gt), "found": len(boxes),
                     "matched": m})
    dt = (time.time() - t0) / len(images)
    T = sum(r["true"] for r in rows); F = sum(r["found"] for r in rows)
    M = sum(r["matched"] for r in rows)
    err = [abs(r["found"] - r["true"]) / r["true"] for r in rows if r["true"]]
    summary = {"stage": name, "weights": weights, "kind": kind, "imgsz": int(imgsz),
               "conf": float(conf), "tiles": tiles or "none", "merge_ios": ios,
               "photos": len(rows),
               "true_heads": T, "found": F, "found_over_true": round(F / T, 3),
               "count_error_median": round(float(np.median(err)), 3),
               "count_error_mean": round(float(np.mean(err)), 3),
               "recall": round(M / T, 3), "precision": round(M / max(F, 1), 3),
               "seconds_per_photo": round(dt, 2)}
    return summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default=None, help="default: images/ -> labels/")
    ap.add_argument("--stage", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    images = sorted(glob.glob(os.path.join(a.images, "*.jpg")))
    label_dir = a.labels or a.images.replace("images", "labels")
    os.makedirs(a.out, exist_ok=True)
    allsum = []
    path = os.path.join(a.out, "summary.json")
    if os.path.exists(path):
        allsum = [s for s in json.load(open(path))
                  if s["stage"] not in [x.split(":")[0] for x in a.stage]]
    for spec in a.stage:
        s, rows = run_stage(spec, images, label_dir)
        allsum.append(s)
        with open(os.path.join(a.out, f"per_photo_{s['stage']}.csv"), "w", newline="") as fc:
            w = csv.DictWriter(fc, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{s['stage']:14s} found {s['found']:5d} / {s['true_heads']} true "
              f"({100 * s['found_over_true']:.0f} %)  count error median "
              f"{100 * s['count_error_median']:.0f} %  recall {100 * s['recall']:.1f} %  "
              f"precision {100 * s['precision']:.1f} %  {s['seconds_per_photo']} s/photo")
    json.dump(allsum, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
