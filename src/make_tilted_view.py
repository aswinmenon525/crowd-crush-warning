"""
Turn an overhead simulated clip into what a TILTED camera would see, to
test perspective correction against known ground truth.

    python src/make_tilted_view.py --source data/crush.mp4 --out data/crush_tilt.mp4

The far edge of the floor (top of the image) is squeezed to --far-width of
the frame width, as on a CCTV camera looking down at an angle. The script
also writes <out>_homography.json: the four image corners of the floor and
their ground positions in metres, exactly what an installer would measure
on site, for `crowd_risk.py --homography <out>_homography.json`.

The source must be a make_crush_video.py clip (60 px/m, 16 x 9 m floor).
"""
import argparse
import json

import cv2
import numpy as np

PX, W_M, H_M = 60.0, 16.0, 9.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--far-width", type=float, default=0.5,
                    help="width of the far edge as a fraction of the frame")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    m = (1 - args.far_width) / 2 * w
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[m, 0], [w - m, 0], [w, h], [0, h]])
    T = cv2.getPerspectiveTransform(src, dst)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(cv2.warpPerspective(fr, T, (w, h), flags=cv2.INTER_LINEAR,
                                     borderValue=(200, 200, 200)))
    vw.release()

    ground = [[0, 0], [W_M, 0], [W_M, H_M], [0, H_M]]
    pts = [[float(u), float(v), float(X), float(Y)] for (u, v), (X, Y) in zip(dst, ground)]
    base = args.out.rsplit(".", 1)[0]
    with open(base + "_homography.json", "w") as fh:
        json.dump(pts, fh, indent=1)
    # the transform, so ground truth can be mapped into this view
    np.save(base + "_warp.npy", T)
    print(f"wrote {args.out} and {base}_homography.json "
          f"(far edge {100 * args.far_width:.0f}% of frame width)")


if __name__ == "__main__":
    main()
