"""
Zone-wise crowd risk from a video file.

Pipeline per frame:
    detect heads  ->  count per zone   ->  density rho
    optical flow  ->  speed per zone   ->  variance Var(v)
    pressure  P = rho * Var(v)         ->  SAFE / WARNING / CRITICAL

Two detectors:
    --detector blob   simple threshold blobs. Works on the synthetic test
                      video, needs no torch. Use this to check the maths.
    --detector yolo   ultralytics YOLO. Use this on real footage.

Examples
    python crowd_risk.py --source test_crowd.mp4 --detector blob --annotate out.mp4
    python crowd_risk.py --source station.mp4 --detector yolo --weights yolo11n.pt
    python crowd_risk.py --source station.mp4 --detector yolo --mqtt localhost
"""
import argparse
import csv
import os
import signal
import sys
import json
import time
from collections import deque
import numpy as np
import cv2

# ----------------------------------------------------------------------
# detectors
# ----------------------------------------------------------------------

def detect_blob(frame):
    """Dark circles on a light background. Only for the synthetic video.

    In a jam the circles touch and merge into one blob. Throwing large
    blobs away (as the first version did) makes the measured density FALL
    exactly as the real density rises. Instead a merged blob is counted as
    area / area-of-one-person, and its pixels are split into that many
    centres with k-means so each person still gets a velocity sample.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # people are drawn at grey 40, the gate barriers at 90, the floor at
    # 235. A cut at 65 keeps the barriers out; at 120 each barrier became
    # one giant "blob" worth ~27 people.
    _, th = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    n, labels, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    area = stats[1:, cv2.CC_STAT_AREA]
    single = area[(area > 12) & (area < 150)]
    one = float(np.median(single)) if len(single) else 80.0
    pts, wid = [], []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a <= 12:
            continue                                  # speck of noise
        k = max(1, int(round(a / one)))
        if k == 1:
            pts.append((cent[i][0], cent[i][1]))
            wid.append(stats[i, cv2.CC_STAT_WIDTH])   # scale from singles only
            continue
        x0, y0, w, h = stats[i, :4]
        ys, xs = np.nonzero(labels[y0:y0 + h, x0:x0 + w] == i)
        xy = np.stack([xs + x0, ys + y0], 1).astype(np.float32)
        cv2.setRNGSeed(i)                             # repeatable runs
        _, _, centres = cv2.kmeans(
            xy, k, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
            1, cv2.KMEANS_PP_CENTERS)
        pts.extend(map(tuple, centres))
    return (np.array(pts, np.float32).reshape(-1, 2),
            np.array(wid, np.float32).reshape(-1))


class YoloDetector:
    """Ultralytics YOLO. Returns the centre of each detected box.

    IMPORTANT: a stock COCO model detects the 'person' class, i.e. whole
    bodies. In a packed crowd bodies are occluded and you will undercount
    badly. For the real thing use a head-detection model (CrowdHuman
    head weights, or fine-tune on head boxes) and set --classes to the
    head class id. See notes at the bottom of this file.
    """

    def __init__(self, weights, conf=0.25, classes=(0,), imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.classes, self.imgsz = conf, list(classes), imgsz

    def __call__(self, frame):
        r = self.model.predict(frame, conf=self.conf, classes=self.classes,
                               imgsz=self.imgsz, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy()
        if len(b) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0,), np.float32)
        cx = (b[:, 0] + b[:, 2]) / 2
        cy = (b[:, 1] + b[:, 3]) / 2
        w = b[:, 2] - b[:, 0]
        return (np.stack([cx, cy], 1).astype(np.float32),
                w.astype(np.float32))


# ----------------------------------------------------------------------
# zone maths
# ----------------------------------------------------------------------

class ZoneGrid:
    def __init__(self, w, h, gx, gy, px_per_m):
        self.gx, self.gy = gx, gy
        self.px_per_m = px_per_m
        self.cw, self.ch = w / gx, h / gy
        # ground area of one cell. px_per_m is a single scalar, which
        # assumes a roughly overhead camera. For a tilted view you need a
        # homography instead - see notes at the bottom.
        self.cell_area_m2 = (self.cw / px_per_m) * (self.ch / px_per_m)

    def index(self, pts):
        if len(pts) == 0:
            return np.zeros((0,), int)
        ix = np.clip((pts[:, 0] // self.cw).astype(int), 0, self.gx - 1)
        iy = np.clip((pts[:, 1] // self.ch).astype(int), 0, self.gy - 1)
        return iy * self.gx + ix

    @property
    def n(self):
        return self.gx * self.gy

    def bbox(self, k):
        iy, ix = divmod(k, self.gx)
        return (int(ix * self.cw), int(iy * self.ch),
                int((ix + 1) * self.cw), int((iy + 1) * self.ch))


def zone_stats(grid, pts, flow, dt, flow_scale, mode="detections",
               min_samples=3):
    """Returns rho, mean speed, velocity variance and pressure per zone.

    Units: rho in people/m^2, speeds in m/s, Var(v) in m^2/s^2, so
    pressure is in 1/s^2, the same unit as Helbing's (critical ~0.02 /s^2).
    The flow field is in pixels of the DOWNSCALED image, measured over dt
    seconds, so one flow pixel = 1 / (flow_scale * px_per_m) metres.

    Var(v) is the variance of the velocity VECTOR, Var(vx) + Var(vy), as in
    Helbing's definition. Variance of the speed alone scores two groups
    pushing into each other at the same speed as zero.

    mode="detections"  sample the flow field AT each detected person.
                       This is what crowd pressure actually means: the
                       variance of PEDESTRIAN velocities. Correct, and
                       immune to empty floor, shadows and reflections.

    mode="pixels"      use every pixel in the zone. Cheaper, but in a
                       half-empty zone the value is dominated by background
                       noise rather than by people. Kept only for
                       comparison in the report.
    """
    n = grid.n
    zi = grid.index(pts)
    counts = np.bincount(zi, minlength=n).astype(float)
    rho = counts / grid.cell_area_m2
    to_mps = 1.0 / (flow_scale * grid.px_per_m * dt)

    fh, fw = flow.shape[:2]
    mean = np.zeros(n)
    var = np.zeros(n)

    def moments(idx, v, c):
        spd = np.linalg.norm(v, axis=1)
        s_sp = np.bincount(idx, weights=spd, minlength=n)
        sx = np.bincount(idx, weights=v[:, 0], minlength=n)
        sy = np.bincount(idx, weights=v[:, 1], minlength=n)
        s2 = np.bincount(idx, weights=(v * v).sum(1), minlength=n)
        c = np.maximum(c, 1)
        # E|v|^2 - |E v|^2 = Var(vx) + Var(vy)
        vv = np.maximum(s2 / c - (sx / c) ** 2 - (sy / c) ** 2, 0.0)
        return s_sp / c, vv

    if mode == "detections":
        if len(pts):
            # map image coords -> flow-field coords (flow is downscaled)
            fx = np.clip((pts[:, 0] * fw / (grid.cw * grid.gx)).astype(int), 0, fw - 1)
            fy = np.clip((pts[:, 1] * fh / (grid.ch * grid.gy)).astype(int), 0, fh - 1)
            v = flow[fy, fx] * to_mps             # one velocity per person, m/s
            mean, vv = moments(zi, v, counts)
            ok = counts >= min_samples   # variance of 1-2 people is meaningless
            var = np.where(ok, vv, 0.0)
    else:
        ys, xs = np.mgrid[0:fh, 0:fw]
        sx, sy = fw / grid.gx, fh / grid.gy
        idx = (np.clip((ys // sy).astype(int), 0, grid.gy - 1) * grid.gx +
               np.clip((xs // sx).astype(int), 0, grid.gx - 1)).ravel()
        cnt = np.bincount(idx, minlength=n).astype(float)
        mean, var = moments(idx, flow.reshape(-1, 2) * to_mps, cnt)

    pressure = rho * var
    return rho, mean, var, pressure, counts


# ----------------------------------------------------------------------
# decision logic
# ----------------------------------------------------------------------

class RiskEstimator:
    """Turns per-zone measurements into SAFE / WARNING / STALLED / CRITICAL.

    Two indicators, each smoothed over its own time constant:

    PRESSURE (WARNING). Smoothed over tau_p seconds and compared in LOG
    space with the zone's own calibration median: z = (log P - median) / s.
    Each zone keeps its own normal level, because a gate always carries
    more pressure than open floor. The spread s is pooled over ALL zones:
    ~13 s of one zone is too little to estimate how much it fluctuates,
    all zones together are not. Log space, because pressure is a product
    of two noisy terms and its fluctuations are multiplicative.

    FLOW BREAKDOWN (STALLED). Zone speed, smoothed over tau_v seconds,
    below stall_speed x the zone's normal speed while at least min_people
    are in it. Normal speed is learned only from calibration frames where
    the zone held that many people; a zone that was empty during
    calibration borrows the scene's median instead of a meaningless 0.
    On the synthetic benchmark this indicator carries most of the
    detections, consistent with Helbing's finding that flow breakdown
    precedes the pressure rise.

    CRITICAL: very high pressure (z >= k_crit), or a breakdown that has
    lasted crit_stall_s seconds.

    Every condition must hold for persist_s seconds before the zone's
    state changes. All times are in seconds and use the measured time
    between frames, so a Pi at 6 fps and a laptop at 15 fps behave alike.
    """

    def __init__(self, n, tau_p=0.5, tau_v=2.0, k_warn=6.0, k_crit=8.0,
                 persist_s=1.0, stall_speed=0.7, min_people=4,
                 crit_stall_s=3.0, eps=1e-4):
        self.n = n
        self.tau_p, self.tau_v = tau_p, tau_v
        self.k_warn, self.k_crit = k_warn, k_crit
        self.persist_s, self.crit_stall_s = persist_s, crit_stall_s
        self.stall_speed, self.min_people, self.eps = stall_speed, min_people, eps
        self.calibrated = False
        self.reset_smoothing()
        self.base_L, self.base_V, self.base_N = [], [], []
        self.warn_s = np.zeros(n)
        self.crit_s = np.zeros(n)
        self.stall_s = np.zeros(n)

    def reset_smoothing(self):
        """Call when the scale changes: old smoothed values are in old units."""
        self.P = self.V = self.N = None
        self.t_prev = None

    def update(self, t, rho, var, mean, counts):
        """Feed one frame's raw per-zone values; returns smoothed pressure."""
        dt = 0.0 if self.t_prev is None else max(t - self.t_prev, 1e-6)
        self.t_prev, self.dt = t, dt
        P_raw = rho * var
        if self.P is None:
            self.P, self.V, self.N = P_raw.copy(), mean.copy(), counts.copy()
        else:
            ap = 1 - np.exp(-dt / self.tau_p)
            av = 1 - np.exp(-dt / self.tau_v)
            self.P += ap * (P_raw - self.P)
            self.V += av * (mean - self.V)
            self.N += av * (counts - self.N)
        return self.P

    def add_baseline(self):
        self.base_L.append(np.log(self.P + self.eps))
        self.base_V.append(self.V.copy())
        self.base_N.append(self.N.copy())

    def calibrate(self):
        L, V, N = (np.stack(x) for x in (self.base_L, self.base_V, self.base_N))
        # Learn each zone's normal level only from frames where it held
        # enough people to measure. A near-empty frame has no speed and
        # zero velocity variance; counting those as "normal" makes the
        # baseline far too low, and ordinary traffic later looks extreme.
        ok = N >= self.min_people
        need = max(3, int(0.15 * len(L)))
        enough = ok.sum(axis=0) >= need
        self.borrowed = int((~enough).sum())

        med = np.full(self.n, np.nan)
        dev = []
        vb = np.full(self.n, np.nan)
        for k in np.flatnonzero(enough):
            Lk = L[ok[:, k], k]
            med[k] = np.median(Lk)
            dev.append(np.median(np.abs(Lk - med[k])))
            vb[k] = np.median(V[ok[:, k], k])
        # zones too empty to calibrate borrow the scene's typical value
        self.med = np.where(enough, med, np.nanmedian(med) if dev else 0.0)
        self.s = max(1.4826 * float(np.median(dev)) if dev else 1.0, 1e-3)
        self.base_speed = np.where(enough, vb,
                                   np.nanmedian(vb) if dev else 1.0)
        self.calibrated = True

    def states(self):
        dt, tol = self.dt, 1e-6
        z = (np.log(self.P + self.eps) - self.med) / self.s
        stalled = ((self.V < self.stall_speed * self.base_speed) &
                   (self.N >= self.min_people))
        # seconds each condition has held without a break
        self.warn_s = np.where(z >= self.k_warn, self.warn_s + dt, 0.0)
        self.crit_s = np.where(z >= self.k_crit, self.crit_s + dt, 0.0)
        self.stall_s = np.where(stalled, self.stall_s + dt, 0.0)
        p = self.persist_s - tol
        out = []
        for k in range(self.n):
            if self.crit_s[k] >= p or self.stall_s[k] >= self.crit_stall_s - tol:
                out.append("CRITICAL")
            elif self.stall_s[k] >= p:
                out.append("STALLED")
            elif self.warn_s[k] >= p:
                out.append("WARNING")
            else:
                out.append("SAFE")
        self.z = z
        return out


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

# least to most severe; same precedence as the per-zone state logic below
RISK_ORDER = ["CALIB", "SAFE", "WARNING", "STALLED", "CRITICAL"]
# status colours (BGR): green / amber / orange / red, grey while calibrating.
# Always drawn with the state's name, so colour never carries meaning alone.
STATE_BGR = {"CALIB": (150, 150, 150), "SAFE": (12, 163, 12),
             "WARNING": (25, 178, 250), "STALLED": (90, 131, 236),
             "CRITICAL": (59, 59, 208)}


def _label(img, text, org, scale):
    """Dark text on a small white box: readable on any background."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + base), (255, 255, 255), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1,
                cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--detector", choices=["blob", "yolo"], default="blob")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--classes", type=int, nargs="+", default=[0])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="resolution YOLO sees. People smaller than about "
                         "20 px get missed, so an overhead view of a wide "
                         "frame needs 1280 or 1536, not the 640 default.")
    ap.add_argument("--grid", default="6x4", help="columns x rows")
    ap.add_argument("--px-per-m", type=float, default=40.0,
                    help="pixels per metre on the ground. CALIBRATE THIS, or "
                         "use --auto-scale when working from footage you did "
                         "not shoot yourself.")
    ap.add_argument("--auto-scale", type=float, default=None,
                    metavar="SHOULDER_M",
                    help="estimate px-per-m from the people themselves. Pass "
                         "the assumed shoulder width in metres; 0.45 is a "
                         "reasonable adult average. Uses the median detection "
                         "box width over the calibration frames. Approximate, "
                         "and only sensible for a roughly overhead view, but "
                         "far better than an invented number.")
    ap.add_argument("--flow-scale", type=float, default=0.35)
    ap.add_argument("--flow-dt", type=float, default=0.33,
                    help="seconds between the two images optical flow "
                         "compares. Frame-to-frame motion is a pixel or two, "
                         "the same size as pixel rounding, sensor noise and "
                         "compression artefacts, which then dominate the "
                         "velocity variance. Over a third of a second people "
                         "move ~10x further and the noise does not grow. "
                         "0 = consecutive frames (the old behaviour).")
    ap.add_argument("--flow-at", choices=["detections", "pixels"],
                    default="detections",
                    help="where to sample optical flow. 'detections' uses "
                         "pedestrian velocities only, which is what crowd "
                         "pressure is defined over. 'pixels' averages the "
                         "whole zone and is contaminated by empty floor.")
    ap.add_argument("--min-samples", type=int, default=3,
                    help="a zone needs at least this many people before its "
                         "speed variance means anything")
    ap.add_argument("--calib-frames", type=int, default=120,
                    help="frames of ordinary traffic used to set thresholds")
    # decision logic: see RiskEstimator. Defaults chosen on the dev split of
    # src/evaluate.py; see docs/ROADMAP.md before changing them.
    ap.add_argument("--tau-p", type=float, default=0.5,
                    help="seconds over which pressure is smoothed")
    ap.add_argument("--tau-v", type=float, default=2.0,
                    help="seconds over which zone speed and count are "
                         "smoothed for the flow-breakdown indicator")
    ap.add_argument("--k-warn", type=float, default=6.0,
                    help="WARNING when log pressure is this many robust "
                         "standard deviations above the zone's normal level")
    ap.add_argument("--k-crit", type=float, default=8.0,
                    help="CRITICAL at this many")
    ap.add_argument("--stall-speed", type=float, default=0.70,
                    help="STALLED when a zone's speed drops below this "
                         "fraction of its normal speed...")
    ap.add_argument("--min-people", type=int, default=4,
                    help="...with at least this many people in the zone")
    ap.add_argument("--crit-stall-s", type=float, default=3.0,
                    help="a breakdown lasting this many seconds is CRITICAL")
    ap.add_argument("--persist-s", type=float, default=1.0,
                    help="seconds a condition must hold before a zone's "
                         "state escalates")
    ap.add_argument("--event-frame", type=int, default=None,
                    help="ground-truth frame of the event, to report lead time")
    ap.add_argument("--csv", default=None,
                    help="output log path. Left unset, the file is "
                         "auto-numbered as run_001.csv, run_002.csv and so "
                         "on, so an earlier run is never overwritten.")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="stop after this many frames. Use it on a LIVE "
                         "stream (ESP32-CAM, webcam, RTSP), which otherwise "
                         "never ends.")
    ap.add_argument("--run-dir", default="runs_csv",
                    help="folder for the auto-numbered logs")
    ap.add_argument("--annotate", default=None)
    ap.add_argument("--mqtt", default=None, help="broker host")
    ap.add_argument("--topic", default="crowd/zone_risk")
    # AWS IoT Core (mutual-TLS MQTT). Off unless --aws-iot is given.
    ap.add_argument("--aws-iot", action="store_true",
                    help="publish risk results to AWS IoT Core")
    ap.add_argument("--aws-endpoint",
                    default="a264uoglal81p-ats.iot.ap-south-1.amazonaws.com")
    ap.add_argument("--aws-cert", default="/home/pi/aws-iot/device.pem.crt")
    ap.add_argument("--aws-key", default="/home/pi/aws-iot/private.pem.key")
    ap.add_argument("--aws-ca", default="/home/pi/aws-iot/AmazonRootCA1.pem")
    ap.add_argument("--aws-thing", default="crowd-edge-01",
                    help="Thing name, also used as the MQTT client ID")
    ap.add_argument("--camera-id", default="CAM01")
    ap.add_argument("--aws-topic", default=None,
                    help="defaults to crowd/<camera-id>/data")
    ap.add_argument("--aws-every", type=int, default=5,
                    help="publish once every N processed frames")
    args = ap.parse_args()

    gx, gy = (int(v) for v in args.grid.lower().split("x"))

    is_stream = str(args.source).startswith(("http://", "https://", "rtsp://")) \
        or str(args.source).isdigit()
    src = int(args.source) if str(args.source).isdigit() else args.source

    cap = cv2.VideoCapture(src)
    if is_stream:
        # keep only the newest frame: on a live feed a backlog means the
        # optical flow is comparing images seconds apart
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    if is_stream and (fps <= 1 or fps > 120):
        fps = 10.0          # MJPEG streams rarely report a usable value
        print(f"[warn] stream did not report a frame rate; assuming {fps} fps"
              " for timing. Velocities use the measured time between frames.")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    grid = ZoneGrid(W, H, gx, gy, args.px_per_m)

    detect = detect_blob if args.detector == "blob" else \
        YoloDetector(args.weights, args.conf, args.classes, args.imgsz)

    client = None
    if args.mqtt:
        import paho.mqtt.client as mqtt
        client = mqtt.Client()
        client.connect(args.mqtt, 1883, 60)
        client.loop_start()

    aws = None
    if args.aws_iot:
        from aws_iot import AwsIotPublisher
        aws = AwsIotPublisher(
            endpoint=args.aws_endpoint, cert=args.aws_cert, key=args.aws_key,
            ca=args.aws_ca, client_id=args.aws_thing,
            topic=args.aws_topic or f"crowd/{args.camera_id}/data")

    writer = None
    if args.annotate:
        writer = cv2.VideoWriter(args.annotate,
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # auto-numbered log so results from earlier runs survive
    if args.csv:
        csv_path = args.csv
    else:
        os.makedirs(args.run_dir, exist_ok=True)
        n_run = 1
        while os.path.exists(os.path.join(args.run_dir, f"run_{n_run:03d}.csv")):
            n_run += 1
        csv_path = os.path.join(args.run_dir, f"run_{n_run:03d}.csv")
        # a matching settings file, so a number in the report can always be
        # traced back to the exact command that produced it
        with open(csv_path.replace(".csv", "_settings.txt"), "w") as sf:
            sf.write("command:\n  " + " ".join(sys.argv) + "\n\n")
            for k, v in sorted(vars(args).items()):
                sf.write(f"{k:14s} = {v}\n")
    print(f"[run] logging to {csv_path}")

    fcsv = open(csv_path, "w", newline="")
    cw = csv.writer(fcsv)
    cw.writerow(["frame", "t_s", "zone", "count", "rho", "mean_speed",
                 "var_speed", "pressure", "state"])

    # recent (time, grey image) pairs; flow compares the newest with the one
    # about --flow-dt seconds older
    hist = deque()
    width_samples = []
    risk = RiskEstimator(grid.n, args.tau_p, args.tau_v, args.k_warn,
                         args.k_crit, args.persist_s, args.stall_speed,
                         args.min_people, args.crit_stall_s)
    first_stall = first_warn = first_crit = None
    f = 0
    t0 = time.time()

    stop = {"now": False}

    def _sigint(_sig, _frm):
        # A live stream never ends on its own. Ctrl+C must still close the
        # CSV and the annotated video, or the run is lost.
        print("\n[stop] Ctrl+C - finishing the current frame and saving...")
        stop["now"] = True

    signal.signal(signal.SIGINT, _sigint)

    misses = 0
    while not stop["now"]:
        if args.max_frames and f >= args.max_frames:
            print(f"[stop] reached --max-frames {args.max_frames}")
            break

        ok, frame = cap.read()
        if not ok:
            # A file has simply ended. A network stream may just have
            # dropped a frame, so retry a few times before giving up.
            if is_stream:
                misses += 1
                if misses > 50:
                    print("[warn] stream lost - reopening")
                    cap.release()
                    time.sleep(1.0)
                    cap = cv2.VideoCapture(args.source)
                    misses = 0
                    hist.clear()
                continue
            break
        misses = 0

        small = cv2.resize(frame, None, fx=args.flow_scale, fy=args.flow_scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # a file's clock is its frame number; a live stream drops frames
        # under load, so there the real arrival time is the only honest one
        t_now = time.monotonic() if is_stream else f / fps
        hist.append((t_now, gray))
        while len(hist) > 2 and t_now - hist[1][0] >= args.flow_dt:
            hist.popleft()
        if len(hist) < 2:
            f += 1
            continue
        t_old, old_gray = hist[0]
        dt = t_now - t_old

        flow = cv2.calcOpticalFlowFarneback(
            old_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

        pts, widths = detect(frame)
        if args.auto_scale and len(widths):
            width_samples.extend(widths.tolist())
        rho, mean, var, P_raw, counts = zone_stats(grid, pts, flow, dt,
                                                   args.flow_scale, args.flow_at,
                                                   args.min_samples)
        P = risk.update(t_now, rho, var, mean, counts)

        # threshold calibration from ordinary traffic at the start
        scale_end = min(60, max(10, args.calib_frames // 4))
        if args.auto_scale and f == scale_end and width_samples:
            # Set the scale FIRST, then collect the baseline against it.
            # Rebuilding the grid after calibration would leave the
            # thresholds on a different scale from the live values.
            med_w = float(np.median(width_samples))
            est = med_w / args.auto_scale
            print(f"[scale] median person width {med_w:.1f} px / "
                  f"{args.auto_scale} m  ->  {est:.1f} px per metre")
            grid = ZoneGrid(W, H, gx, gy, est)
            print(f"[geom]  frame {W}x{H} px  ->  {W/est:.1f} x {H/est:.1f} m"
                  f"   |  one zone = {grid.cw/est:.2f} x {grid.ch/est:.2f} m"
                  f" = {grid.cell_area_m2:.1f} m^2")
            print(f"[check] rho = count / {grid.cell_area_m2:.1f}   "
                  f"(so 6 people in a zone -> rho = "
                  f"{6/grid.cell_area_m2:.3f})")
            # smoothed values so far are in the old units: start again
            risk.reset_smoothing()
            P = risk.update(t_now, rho, var, mean, counts)

        if f < args.calib_frames:
            if not (args.auto_scale and f < scale_end):
                risk.add_baseline()
            states = ["CALIB"] * grid.n
        else:
            if not risk.calibrated:
                risk.calibrate()
                print(f"[calib] pressure: per-zone median "
                      f"{np.exp(np.median(risk.med)):.4f} /s^2, pooled log "
                      f"spread {risk.s:.3f}  |  normal speed: median "
                      f"{np.median(risk.base_speed):.2f} m/s, "
                      f"{risk.borrowed} zone(s) too empty to calibrate")
            states = risk.states()
            if first_stall is None and "STALLED" in states:
                first_stall = f
            if first_warn is None and "WARNING" in states:
                first_warn = f
            if first_crit is None and "CRITICAL" in states:
                first_crit = f

        t_s = f / fps
        for k in range(grid.n):
            cw.writerow([f, f"{t_s:.2f}", k, int(counts[k]), f"{rho[k]:.3f}",
                         f"{mean[k]:.3f}", f"{var[k]:.5f}",
                         f"{P[k]:.5f}", states[k]])

        if client and f % 5 == 0:      # metadata only, never video
            client.publish(args.topic, json.dumps({
                "t": round(t_s, 2),
                "rho": [round(x, 3) for x in rho],
                "var": [round(x, 5) for x in var],
                "P": [round(x, 5) for x in P],
                "state": states,
            }))

        if aws and f % args.aws_every == 0:   # queued, sent off-thread
            # the frame summary is the worst zone, not the average: an
            # average over the view hides the one zone being compressed
            worst = max(states, key=RISK_ORDER.index)
            hot = int(np.argmax(rho))
            aws.publish({
                "device": args.aws_thing,
                "camera": args.camera_id,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "frame": f,
                "t_s": round(t_s, 2),
                "people_count": int(counts.sum()),
                "density": round(float(rho[hot]), 3),
                "density_zone": hot,
                "risk": worst,
                "processing": "LOCAL",
                "zones": {
                    "count": [int(c) for c in counts],
                    "rho": [round(float(x), 3) for x in rho],
                    "var": [round(float(x), 5) for x in var],
                    "P": [round(float(x), 5) for x in P],
                    "state": states,
                },
            })

        if writer is not None:
            vis = frame.copy()
            for k in range(grid.n):
                x0, y0, x1, y1 = grid.bbox(k)
                col = STATE_BGR[states[k]]
                if states[k] in ("WARNING", "CRITICAL", "STALLED"):
                    ov = vis.copy()
                    cv2.rectangle(ov, (x0, y0), (x1, y1), col, -1)
                    vis = cv2.addWeighted(ov, 0.30, vis, 0.70, 0)
                    _label(vis, states[k], (x0 + 4, y0 + 34), 0.45)
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 1)
                # what the zone "sees": people, smoothed speed in m/s
                spd = risk.V[k] if risk.V is not None else mean[k]
                _label(vis, f"n={int(counts[k])} v={spd:.2f}", (x0 + 4, y0 + 16), 0.4)
            for (x, y) in pts:
                cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 0), -1)
            worst = max(states, key=RISK_ORDER.index)
            cv2.rectangle(vis, (0, H - 30), (W, H), STATE_BGR[worst], -1)
            _label(vis, f"t={t_s:5.1f}s  detected={len(pts)}  overall: {worst}",
                   (10, H - 9), 0.55)
            writer.write(vis)

        f += 1

    cap.release()
    fcsv.close()
    if writer is not None:
        writer.release()
    if client:
        client.loop_stop()
    if aws:
        aws.close()

    print(f"processed {f} frames in {time.time()-t0:.1f}s "
          f"({f/max(time.time()-t0,1e-6):.1f} fps)")
    if first_warn is not None:
        print(f"first WARNING  : frame {first_warn}  ({first_warn/fps:.1f} s)")
    if first_crit is not None:
        print(f"first CRITICAL : frame {first_crit}  ({first_crit/fps:.1f} s)")
    if first_stall is not None:
        print(f"first STALLED  : frame {first_stall}  ({first_stall/fps:.1f} s)")
    if args.event_frame is not None:
        # Two different things get confused here, so be precise.
        #   detection latency = time from the DISTURBANCE starting to the
        #                       alarm. Smaller is better.
        #   lead time         = time from the alarm to the CRUSH itself.
        #                       That is what matters for safety, and you can
        #                       only measure it on footage of a real
        #                       incident with a known collapse time.
        alarms = [x for x in (first_warn, first_stall, first_crit) if x is not None]
        first_any = min(alarms) if alarms else None
        for name, fr in (("first alarm", first_any), ("WARNING", first_warn),
                         ("STALLED", first_stall), ("CRITICAL", first_crit)):
            if fr is None:
                print(f"{name}: never raised")
            elif fr < args.event_frame:
                print(f"{name}: FALSE ALARM {(args.event_frame-fr)/fps:.1f} s "
                      f"before the disturbance")
            else:
                print(f"{name}: detected {(fr-args.event_frame)/fps:.1f} s "
                      f"after the disturbance began")
    print(f"per-zone log -> {csv_path}")


if __name__ == "__main__":
    main()

# ----------------------------------------------------------------------
# NOTES YOU WILL NEED
#
# 1. HEAD vs PERSON. yolo11n.pt is trained on COCO and gives you whole
#    'person' boxes. Above roughly 4 people per square metre it will miss
#    most of the crowd. Get a CrowdHuman head-detection model, or fine
#    tune one on head boxes, before you quote any density number.
#
# 2. px_per_m IS A LIE FOR A TILTED CAMERA. One scalar only works for a
#    roughly overhead view. For a normal CCTV angle, mark four points with
#    known ground coordinates, build a homography with
#    cv2.findHomography, map detection centres with
#    cv2.perspectiveTransform, and build the grid in metres instead of
#    pixels. Until you do that, your rho is in 'people per pixel-area'
#    and only comparable within one camera.
#
# 3. THRESHOLDS. Each zone's normal pressure and speed are learned from
#    the first --calib-frames of ordinary traffic. That is deliberate: a
#    fixed number copied from another venue means nothing. --k-warn,
#    --stall-speed etc. are multiples of that baseline, chosen on the dev
#    split of src/evaluate.py. Say both in the report.
#
# 4. FLOW COST. Farneback at full resolution will not hold 15 fps on a
#    Pi. --flow-scale 0.35 is why it is downscaled. Report the frame rate
#    you actually achieve.
# ----------------------------------------------------------------------
