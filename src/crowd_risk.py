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
import numpy as np
import cv2

# ----------------------------------------------------------------------
# detectors
# ----------------------------------------------------------------------

def detect_blob(frame):
    """Dark circles on a light background. Only for the synthetic video."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    n, _, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    pts, wid = [], []
    for i in range(1, n):
        if 12 < stats[i, cv2.CC_STAT_AREA] < 400:
            pts.append((cent[i][0], cent[i][1]))
            wid.append(stats[i, cv2.CC_STAT_WIDTH])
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


def zone_stats(grid, pts, flow, fps, mode="detections", min_samples=3):
    """Returns rho, mean speed, variance of speed and pressure per zone.

    mode="detections"  sample the flow field AT each detected person.
                       This is what crowd pressure actually means: the
                       variance of PEDESTRIAN speeds. Correct, and immune
                       to empty floor, shadows and reflections.

    mode="pixels"      average the flow over every pixel in the zone.
                       Cheaper, but in a half-empty zone the value is
                       dominated by background noise rather than by
                       people. Kept only for comparison in the report.
    """
    n = grid.n
    zi = grid.index(pts)
    counts = np.bincount(zi, minlength=n).astype(float)
    rho = counts / grid.cell_area_m2

    fh, fw = flow.shape[:2]
    mean = np.zeros(n)
    var = np.zeros(n)

    if mode == "detections":
        if len(pts):
            # map image coords -> flow-field coords (flow is downscaled)
            fx = np.clip((pts[:, 0] * fw / (grid.cw * grid.gx)).astype(int), 0, fw - 1)
            fy = np.clip((pts[:, 1] * fh / (grid.ch * grid.gy)).astype(int), 0, fh - 1)
            v = flow[fy, fx]                      # one vector per person
            spd = np.linalg.norm(v, axis=1) * fps  # px per second
            s1 = np.bincount(zi, weights=spd, minlength=n)
            s2 = np.bincount(zi, weights=spd * spd, minlength=n)
            c = counts.copy()
            ok = c >= min_samples        # variance of 1-2 people is meaningless
            c[c == 0] = 1
            mean = s1 / c
            var = np.where(ok, np.maximum(s2 / c - (s1 / c) ** 2, 0.0), 0.0)
    else:
        mag = np.linalg.norm(flow, axis=2) * fps
        ys, xs = np.mgrid[0:fh, 0:fw]
        sx, sy = fw / grid.gx, fh / grid.gy
        idx = (np.clip((ys // sy).astype(int), 0, grid.gy - 1) * grid.gx +
               np.clip((xs // sx).astype(int), 0, grid.gx - 1)).ravel()
        m = mag.ravel()
        s1 = np.bincount(idx, weights=m, minlength=n)
        s2 = np.bincount(idx, weights=m * m, minlength=n)
        cnt = np.bincount(idx, minlength=n).astype(float)
        cnt[cnt == 0] = 1
        mean = s1 / cnt
        var = np.maximum(s2 / cnt - mean ** 2, 0.0)

    pressure = rho * var
    return rho, mean, var, pressure, counts


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

# least to most severe; same precedence as the per-zone state logic below
RISK_ORDER = ["CALIB", "SAFE", "WARNING", "STALLED", "CRITICAL"]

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
    ap.add_argument("--warn-mult", type=float, default=1.6)
    ap.add_argument("--crit-mult", type=float, default=2.2)
    ap.add_argument("--ema", type=float, default=0.12,
                    help="smoothing factor for pressure. Crowd pressure "
                         "changes over seconds, so a raw per-frame value "
                         "is mostly noise.")
    ap.add_argument("--stall-speed", type=float, default=0.60,
                    help="a zone is 'stalled' when its mean speed drops "
                         "below this fraction of its own baseline speed")
    ap.add_argument("--stall-density", type=float, default=1.10,
                    help="...while density stays at least this fraction of "
                         "its baseline. Speed DOWN while density UP is the signature.")
    ap.add_argument("--persist", type=int, default=8,
                    help="consecutive frames a zone must stay above a "
                         "threshold before the state escalates")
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
        print(f"[warn] stream did not report a frame rate; assuming {fps} fps."
              " Speeds are in px/s, so this scales Var(v) - keep it the same "
              "across runs you compare.")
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

    prev_gray = None
    baseline = []
    width_samples = []
    warn_run = np.zeros(grid.n, int)
    crit_run = np.zeros(grid.n, int)
    stall_run = np.zeros(grid.n, int)
    P_s = None
    base_speed = base_rho = None
    speed_hist, rho_hist = [], []
    first_stall = None
    T_warn = T_crit = None
    first_warn = first_crit = None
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
                    prev_gray = None
                continue
            break
        misses = 0

        small = cv2.resize(frame, None, fx=args.flow_scale, fy=args.flow_scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
            f += 1
            continue

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        prev_gray = gray

        pts, widths = detect(frame)
        if args.auto_scale and len(widths):
            width_samples.extend(widths.tolist())
        rho, mean, var, P_raw, counts = zone_stats(grid, pts, flow, fps,
                                                   args.flow_at, args.min_samples)
        # exponential moving average per zone
        P_s = P_raw.copy() if P_s is None else \
            args.ema * P_raw + (1 - args.ema) * P_s
        P = P_s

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
            baseline.clear(); speed_hist.clear(); rho_hist.clear()

        if f < args.calib_frames:
            if not (args.auto_scale and f < scale_end):
                baseline.append(P.copy())   # keep every zone separately
                speed_hist.append(mean.copy())
                rho_hist.append(rho.copy())
            states = ["CALIB"] * grid.n
        else:
            if T_warn is None:
                # PER-ZONE thresholds. A gate or a stairwell always carries
                # more pressure than an open concourse, so one global number
                # either misses the gate or floods you with false alarms.
                B = np.stack(baseline)                    # frames x zones
                b = np.percentile(B, 90, axis=0)
                b = np.maximum(b, np.percentile(B, 90) * 0.25)  # floor
                T_warn, T_crit = args.warn_mult * b, args.crit_mult * b
                base_speed = np.median(np.stack(speed_hist), axis=0)
                base_rho = np.median(np.stack(rho_hist), axis=0)
                print(f"[calib] per-zone baseline P90: "
                      f"min={b.min():.2f} med={np.median(b):.2f} max={b.max():.2f}")
            # a single noisy frame must not raise an alarm: a zone has to
            # stay above the threshold for --persist frames in a row
            warn_run = np.where(P >= T_warn, warn_run + 1, 0)
            crit_run = np.where(P >= T_crit, crit_run + 1, 0)
            # SECOND INDICATOR: flow breakdown. A jam that has gone
            # completely still produces almost no optical flow, so Var(v)
            # collapses and pressure alone reads it as safe. That is the
            # most dangerous state there is. Helbing found the flow drop
            # appeared over 30 min before the 2006 crush, earlier than the
            # pressure rise. So we watch for speed falling while density
            # holds up.
            stalled = ((mean < args.stall_speed * np.maximum(base_speed, 1e-6)) &
                       (rho > args.stall_density * np.maximum(base_rho, 1e-6)) &
                       (rho > 0))
            stall_run = np.where(stalled, stall_run + 1, 0)

            states = []
            for k in range(grid.n):
                if crit_run[k] >= args.persist:
                    states.append("CRITICAL")
                elif stall_run[k] >= args.persist * 2:
                    states.append("STALLED")      # jam with no movement
                elif warn_run[k] >= args.persist:
                    states.append("WARNING")
                else:
                    states.append("SAFE")
            if first_stall is None and "STALLED" in states:
                first_stall = f
            if first_warn is None and "WARNING" in states:
                first_warn = f
            if first_crit is None and "CRITICAL" in states:
                first_crit = f

        t_s = f / fps
        for k in range(grid.n):
            cw.writerow([f, f"{t_s:.2f}", k, int(counts[k]), f"{rho[k]:.3f}",
                         f"{mean[k]:.2f}", f"{var[k]:.2f}",
                         f"{P[k]:.3f}", states[k]])

        if client and f % 5 == 0:      # metadata only, never video
            client.publish(args.topic, json.dumps({
                "t": round(t_s, 2),
                "rho": [round(x, 3) for x in rho],
                "var": [round(x, 2) for x in var],
                "P": [round(x, 3) for x in P],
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
                    "var": [round(float(x), 2) for x in var],
                    "P": [round(float(x), 3) for x in P],
                    "state": states,
                },
            })

        if writer is not None:
            vis = frame.copy()
            for k in range(grid.n):
                x0, y0, x1, y1 = grid.bbox(k)
                col = {"SAFE": (120, 170, 120), "WARNING": (60, 170, 235),
                       "CRITICAL": (50, 50, 220), "STALLED": (180, 60, 180),
                       "CALIB": (170, 170, 170)}[states[k]]
                if states[k] in ("WARNING", "CRITICAL", "STALLED"):
                    ov = vis.copy()
                    cv2.rectangle(ov, (x0, y0), (x1, y1), col, -1)
                    vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 1)
                cv2.putText(vis, f"P={P[k]:.1f}", (x0 + 4, y0 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
            for (x, y) in pts:
                cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 0), -1)
            cv2.putText(vis, f"t={t_s:5.1f}s   detected={len(pts)}", (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)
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
        for name, fr in (("WARNING", first_warn), ("CRITICAL", first_crit)):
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
# 3. THRESHOLDS. T_warn and T_crit are derived here from the first
#    --calib-frames of ordinary traffic. That is deliberate: a fixed
#    number copied from another venue means nothing. Say this in the
#    report.
#
# 4. FLOW COST. Farneback at full resolution will not hold 15 fps on a
#    Pi. --flow-scale 0.35 is why it is downscaled. Report the frame rate
#    you actually achieve.
# ----------------------------------------------------------------------
