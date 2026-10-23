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

    def __init__(self, weights, conf=0.25, classes=(0,), imgsz=640, tiles=None,
                 merge_ios=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.classes, self.imgsz = conf, list(classes), imgsz
        self.tiles, self.merge_ios = tiles, merge_ios

    def _predict(self, img):
        r = self.model.predict(img, conf=self.conf, classes=self.classes,
                               imgsz=self.imgsz, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def _tiled(self, frame):
        """Run on overlapping tiles, each enlarged to imgsz, then merge.

        Small, packed people are a few pixels tall once a whole HD frame is
        shrunk to the model's input size. On a packed festival crowd
        (1920x1076) one pass at 1920 found 21 people; 4x3 tiles at 960
        with conf 0.10 found 129 in the same frame. Still an undercount
        where only heads show; ~1.2 s per frame on a 4-core CPU.
        """
        H, W = frame.shape[:2]
        nx, ny = self.tiles
        tw, th = min(W, int(W / nx * 1.2)), min(H, int(H / ny * 1.2))
        B, S = [], []
        for i in range(nx):
            for j in range(ny):
                x0 = min(int(i * W / nx), W - tw)
                y0 = min(int(j * H / ny), H - th)
                b, c = self._predict(frame[y0:y0 + th, x0:x0 + tw])
                B.append(b + [x0, y0, x0, y0])
                S.append(c)
        B, S = np.concatenate(B), np.concatenate(S)
        self.last_conf = S
        if len(B) == 0:
            return B
        # people cut by a tile edge appear twice: keep the stronger box
        keep = cv2.dnn.NMSBoxes([[float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
                                 for x0, y0, x1, y1 in B], S.tolist(), self.conf, 0.5)
        keep = np.array(keep, dtype=int).ravel()
        B, S = B[keep], S[keep]
        if self.merge_ios:
            # A person cut by a tile edge also comes back as a PART box
            # inside the whole one; IoU is low, so NMS keeps both. Drop a
            # box when most of it (intersection / its own area) lies in a
            # stronger box, as SAHI's merging does.
            order = np.argsort(-S)
            B, S = B[order], S[order]
            area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
            drop = np.zeros(len(B), bool)
            for i in range(len(B)):
                if drop[i]:
                    continue
                ix = (np.clip(np.minimum(B[i, 2], B[i + 1:, 2]) - np.maximum(B[i, 0], B[i + 1:, 0]), 0, None) *
                      np.clip(np.minimum(B[i, 3], B[i + 1:, 3]) - np.maximum(B[i, 1], B[i + 1:, 1]), 0, None))
                drop[i + 1:] |= ix / (np.minimum(area[i], area[i + 1:]) + 1e-9) >= self.merge_ios
            B, S = B[~drop], S[~drop]
        self.last_conf = S
        return B

    def __call__(self, frame):
        if self.tiles:
            b = self._tiled(frame)
        else:
            b = self._predict(frame)[0]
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

def parse_homography(spec):
    """Four or more 'u,v,X,Y' points: image pixel (u, v) lies at ground
    position (X, Y) metres. Given as 'u,v,X,Y;u,v,X,Y;...' or a JSON file
    holding [[u, v, X, Y], ...]. Returns the 3x3 image->ground matrix."""
    if spec.endswith(".json"):
        with open(spec) as fh:
            pts = np.array(json.load(fh), np.float64)
    else:
        pts = np.array([[float(x) for x in p.split(",")]
                        for p in spec.split(";") if p.strip()], np.float64)
    if pts.ndim != 2 or pts.shape[1] != 4 or len(pts) < 4:
        raise SystemExit("--homography needs at least four u,v,X,Y points")
    Hm, _ = cv2.findHomography(pts[:, :2], pts[:, 2:], 0)
    if Hm is None:
        raise SystemExit("--homography: points are degenerate (three in a line?)")
    return Hm


def parse_edges(spec):
    e = np.array([float(x) for x in spec.split(",")], np.float64)
    if len(e) < 2 or np.any(np.diff(e) <= 0):
        raise SystemExit(f"grid edges must increase: {spec}")
    return e


class ZoneGrid:
    """Zones on the ground, and the mapping from image pixels to metres.

    Two ways to map pixels to the ground, most accurate first:

    HOMOGRAPHY (homography=H). A 3x3 matrix from four or more image points
    with known ground coordinates (cv2.findHomography). Detections and
    their motion are mapped to metres with cv2.perspectiveTransform, so a
    person far from a tilted camera counts the same as one close to it.
    Zones form a grid in METRES over the ground the camera sees, and each
    zone's area is only the part of it inside the camera's view.

    SINGLE SCALE (px_per_m, the fallback). Every pixel is assumed to cover
    the same ground area. Right only for a camera looking straight down;
    on a tilted view far zones are larger than assumed.

    Zone edges are uniform (gx x gy) unless x_edges / y_edges (metres, from
    the image's top-left in the single-scale case) are given, e.g. smaller
    zones near a gate where a crush would form.
    """

    def __init__(self, w, h, gx, gy, px_per_m, homography=None,
                 x_edges=None, y_edges=None):
        self.w, self.h = w, h
        self.px_per_m = px_per_m
        self.H = homography
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
        if self.H is not None:
            self.Hinv = np.linalg.inv(self.H)
            self.footprint = self.to_ground(corners)
            lo, hi = self.footprint.min(0), self.footprint.max(0)
        else:
            lo, hi = np.zeros(2), np.array([w, h]) / px_per_m
        self.xe = x_edges if x_edges is not None else np.linspace(lo[0], hi[0], gx + 1)
        self.ye = y_edges if y_edges is not None else np.linspace(lo[1], hi[1], gy + 1)
        self.gx, self.gy = len(self.xe) - 1, len(self.ye) - 1
        # the original pixel-grid path, kept exactly so earlier results
        # reproduce bit for bit
        self.uniform_px = (self.H is None and x_edges is None and y_edges is None)
        self.cw, self.ch = w / self.gx, h / self.gy
        dx, dy = np.diff(self.xe), np.diff(self.ye)
        if self.H is None:
            area = np.outer(dy, dx).ravel()
        else:
            area = np.zeros(self.n)
            fp = self.footprint.astype(np.float32)
            for iy in range(self.gy):
                for ix in range(self.gx):
                    cell = np.array([[self.xe[ix], self.ye[iy]], [self.xe[ix + 1], self.ye[iy]],
                                     [self.xe[ix + 1], self.ye[iy + 1]], [self.xe[ix], self.ye[iy + 1]]],
                                    np.float32)
                    a, _ = cv2.intersectConvexConvex(fp, cell)
                    area[iy * self.gx + ix] = a
        # a zone the camera cannot see has no area; inf makes its density 0
        self.area_m2 = np.where(area > 1e-6, area, np.inf)
        self.cell_area_m2 = (self.area_m2 if not self.uniform_px else
                             (self.cw / px_per_m) * (self.ch / px_per_m))

    def describe(self):
        a = self.area_m2[np.isfinite(self.area_m2)]
        how = "homography" if self.H is not None else f"single scale {self.px_per_m:.1f} px/m"
        return (f"{how}: ground {self.xe[0]:.1f}..{self.xe[-1]:.1f} x "
                f"{self.ye[0]:.1f}..{self.ye[-1]:.1f} m, {self.gx}x{self.gy} zones of "
                f"{a.min():.2f}-{a.max():.2f} m^2")

    def to_ground(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if self.H is None:
            return pts / self.px_per_m
        if len(pts) == 0:
            return pts
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def velocity(self, pts, disp_px, dt):
        """Ground velocity (m/s) of points that moved disp_px (full-res
        pixels) over the last dt seconds and are now at pts."""
        if self.H is None:
            return disp_px / (self.px_per_m * dt)
        return (self.to_ground(pts) - self.to_ground(pts - disp_px)) / dt

    def index(self, pts):
        if len(pts) == 0:
            return np.zeros((0,), int)
        if self.uniform_px:
            ix = np.clip((pts[:, 0] // self.cw).astype(int), 0, self.gx - 1)
            iy = np.clip((pts[:, 1] // self.ch).astype(int), 0, self.gy - 1)
        else:
            g = self.to_ground(pts)
            ix = np.clip(np.searchsorted(self.xe, g[:, 0], "right") - 1, 0, self.gx - 1)
            iy = np.clip(np.searchsorted(self.ye, g[:, 1], "right") - 1, 0, self.gy - 1)
        return iy * self.gx + ix

    @property
    def n(self):
        return self.gx * self.gy

    def polygon(self, k):
        """The zone's outline in image pixels, for drawing."""
        iy, ix = divmod(k, self.gx)
        if self.uniform_px:
            x0, y0 = int(ix * self.cw), int(iy * self.ch)
            x1, y1 = int((ix + 1) * self.cw), int((iy + 1) * self.ch)
            return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)
        g = np.array([[self.xe[ix], self.ye[iy]], [self.xe[ix + 1], self.ye[iy]],
                      [self.xe[ix + 1], self.ye[iy + 1]], [self.xe[ix], self.ye[iy + 1]]])
        if self.H is None:
            return np.round(g * self.px_per_m).astype(np.int32)
        im = cv2.perspectiveTransform(g.reshape(-1, 1, 2), self.Hinv).reshape(-1, 2)
        return np.round(np.clip(im, -10000, 10000)).astype(np.int32)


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
            # flow is in downscaled pixels; one velocity per person, m/s
            if grid.H is None:      # original arithmetic, bit for bit
                v = flow[fy, fx] * (1.0 / (flow_scale * grid.px_per_m * dt))
            else:
                v = grid.velocity(pts, flow[fy, fx] / flow_scale, dt)
            mean, vv = moments(zi, v, counts)
            ok = counts >= min_samples   # variance of 1-2 people is meaningless
            var = np.where(ok, vv, 0.0)
    else:
        if not grid.uniform_px:
            raise SystemExit("--flow-at pixels needs the plain pixel grid")
        to_mps = 1.0 / (flow_scale * grid.px_per_m * dt)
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
        if not dev:
            # Seen with 1.5 m^2 zones at 0.6 people/m^2: nothing to learn
            # from, so the defaults above switch the pressure alarm off and
            # make the slowdown rule a fixed 0.7 m/s. Say so loudly.
            print("[calib] WARNING: no zone held enough people to calibrate. "
                  "The pressure alarm is effectively off and the slowdown "
                  "rule uses 1.0 m/s as normal speed. Use larger zones, a "
                  "longer --calib-frames, or a lower --min-people.")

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


def camera_motion(prev, cur, pts=None, radius=0.0):
    """Estimate how the CAMERA moved between two frames (pan / tilt / zoom).

    A panning camera makes every pixel move, so optical flow reports the
    whole crowd as walking even when everyone stands still. This is the
    usual video-stabilisation method: track corner points (floor marks,
    edges of buildings) from one frame to the next and fit one similarity
    transform (shift, rotation, zoom) with RANSAC. Points on or near
    detected people (radius: a few body widths, to cover the whole body and
    how far it moves between the frames) are left out. If the crowd fills
    the view and too little background is left, the fit uses every point,
    so the camera is measured against the crowd's AVERAGE motion. Velocity
    variance, and so pressure, does not change when one common velocity is
    subtracted; mean speed (the slowdown rule) is then relative to the
    crowd, not the floor. Seen in the sim test: a fit dominated by people
    walking together takes their walk for camera motion.

    The caller warps the older frame by the returned transform BEFORE the
    optical flow, so the flow sees only the people's own motion. Measuring
    flow first and subtracting the camera's afterwards fails: with pan and
    walking added, the motion is too large for Farneback to follow (in the
    sim test, speeds of 2.9 m/s for a crowd walking at 1.1).

    Returns (2x3 transform taking prev onto cur, or None; fraction of
    tracked points that agree with the fit; histogram correlation between
    the frames; True if the fit used background only). Low values of the
    agreement or the correlation mean the two frames are probably not the
    same shot (a cut).
    """
    h1 = cv2.calcHist([prev], [0], None, [32], [0, 256])
    h2 = cv2.calcHist([cur], [0], None, [32], [0, 256])
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    p0 = cv2.goodFeaturesToTrack(prev, 400, 0.01, 5)
    if p0 is None or len(p0) < 12:
        return None, 0.0, corr, False
    p0 = p0.reshape(-1, 2)
    floor = False
    if pts is not None and len(pts) and radius > 0:
        d2 = ((p0[:, None, :] - pts[None, :, :]) ** 2).sum(-1).min(1)
        bg = d2 > radius ** 2
        if bg.sum() >= 12:
            p0, floor = p0[bg], True
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0.reshape(-1, 1, 2), None,
                                         winSize=(21, 21), maxLevel=4)
    good = st.ravel() == 1
    if good.sum() < 12:
        return None, 0.0, corr, floor
    M, inl = cv2.estimateAffinePartial2D(p0[good], p1.reshape(-1, 2)[good],
                                         method=cv2.RANSAC,
                                         ransacReprojThreshold=1.0)
    if M is None:
        return None, 0.0, corr, floor
    return M, float(inl.sum()) / len(p0), corr, floor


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

def _bar(writer, frame, W, H, text):
    """Write a frame with only a grey status bar (no measurement yet)."""
    vis = frame.copy()
    cv2.rectangle(vis, (0, H - 30), (W, H), STATE_BGR["CALIB"], -1)
    _label(vis, text, (10, H - 9), 0.55)
    writer.write(vis)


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
    ap.add_argument("--tiles", default=None, metavar="NxM",
                    help="YOLO only: detect on NxM overlapping tiles, each "
                         "enlarged to --imgsz (for wide shots of packed crowds)")
    ap.add_argument("--merge-ios", type=float, default=None, metavar="R",
                    help="with --tiles: also drop a box when this share of it "
                         "lies inside a stronger box (part-boxes cut by tile "
                         "edges); e.g. 0.6")
    ap.add_argument("--grid", default="6x4", help="columns x rows")
    ap.add_argument("--grid-x", default=None, metavar="EDGES_M",
                    help="zone edges across the view in metres, e.g. "
                         "'0,4,8,9,10,11,12,16' for narrow zones at a gate "
                         "near 11 m. Overrides the column count of --grid.")
    ap.add_argument("--grid-y", default=None, metavar="EDGES_M",
                    help="zone edges down the view in metres; overrides rows")
    ap.add_argument("--homography", default=None, metavar="POINTS",
                    help="perspective correction: 'u,v,X,Y;...' with four or "
                         "more image points (u,v px) of known ground position "
                         "(X,Y m), or a .json list of them. Zones are then a "
                         "grid in metres; --px-per-m / --auto-scale are ignored.")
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
    ap.add_argument("--camera-motion", choices=["none", "compensate"],
                    default="none",
                    help="'compensate' for a moving (panning / handheld) camera: "
                         "the camera's own motion is estimated each frame and "
                         "subtracted, so people are measured against the "
                         "ground, and scene cuts restart the measurement. "
                         "Zones stay fixed to the IMAGE, not the floor")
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
    Hg = parse_homography(args.homography) if args.homography else None
    xe = parse_edges(args.grid_x) if args.grid_x else None
    ye = parse_edges(args.grid_y) if args.grid_y else None
    if Hg is not None and args.auto_scale:
        print("[geom] --homography given: ignoring --auto-scale")
        args.auto_scale = None
    grid = ZoneGrid(W, H, gx, gy, args.px_per_m, Hg, xe, ye)
    print(f"[geom] {grid.describe()}")

    detect = detect_blob if args.detector == "blob" else \
        YoloDetector(args.weights, args.conf, args.classes, args.imgsz,
                     tuple(int(v) for v in args.tiles.lower().split("x"))
                     if args.tiles else None, args.merge_ios)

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
    n_cuts = n_crowd_ref = 0
    zoom = 1.0      # camera zoom relative to the first frame (moving camera)
    if args.camera_motion == "compensate" and (Hg is not None or xe is not None
                                               or ye is not None):
        print("[camera] zones in metres assume a fixed camera: zoom is not "
              "tracked with --homography / --grid-x / --grid-y")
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
        moving = args.camera_motion == "compensate"
        # with a moving camera, detect first: the camera fit must leave out
        # where people were in the OLDER frame, which is kept with it
        if moving:
            pts, widths = detect(frame)
        hist.append((t_now, gray, pts * args.flow_scale if moving else None,
                     zoom))
        while len(hist) > 2 and t_now - hist[1][0] >= args.flow_dt:
            hist.popleft()
        if len(hist) < 2:
            if moving and writer is not None:   # keep the video complete
                _bar(writer, frame, W, H, f"t={f / fps:5.1f}s  waiting for motion")
            f += 1
            continue
        t_old, old_gray, old_pts, old_zoom = hist[0]
        dt = t_now - t_old

        if not moving:
            pts, widths = detect(frame)
        else:
            # 3 body widths around where people were in the older frame:
            # on a panning copy of a sim clip, 1-2 widths let corners on
            # people into the fit (8 px error), 3 gave 0.01 px mean error
            r = 3 * (np.median(widths) if len(widths) else 20.0) * args.flow_scale
            M, inl, corr, floor = camera_motion(old_gray, gray, old_pts, r)
            if M is None or inl < 0.2 or corr < 0.5:
                # a cut: the two frames show different scenes, so the flow
                # between them means nothing. Start again from this frame.
                n_cuts += 1
                hist.clear()
                hist.append((t_now, gray, pts * args.flow_scale, zoom))
                if writer is not None:
                    _bar(writer, frame, W, H,
                         f"t={f / fps:5.1f}s  scene cut - restarting measurement")
                f += 1
                continue
            n_crowd_ref += not floor
            pan = M[0, 2] / (args.flow_scale * dt)   # px/s, x
            # Zoom since the start of the run. Zooming out makes people
            # smaller, so the same zone holds more of them: without this
            # the scale would read a zoom as a rise in density. Stored
            # with the frame, so the next pair continues from it.
            zoom = old_zoom * float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
            hist[-1] = hist[-1][:3] + (zoom,)
            # undo the camera's move, so the flow sees only the people's
            old_gray = cv2.warpAffine(old_gray, M, old_gray.shape[::-1],
                                      borderMode=cv2.BORDER_REPLICATE)

        flow = cv2.calcOpticalFlowFarneback(
            old_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        if args.auto_scale and len(widths):
            # widths at the first frame's zoom, so the scale stays valid
            width_samples.extend((widths / zoom).tolist())
        g_now = grid
        if moving and zoom != 1.0 and grid.uniform_px:
            # same pixel zones, metres per pixel follow the zoom
            g_now = ZoneGrid(W, H, gx, gy, grid.px_per_m * zoom)
        rho, mean, var, P_raw, counts = zone_stats(g_now, pts, flow, dt,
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
            grid = ZoneGrid(W, H, gx, gy, est, None, xe, ye)
            print(f"[geom]  frame {W}x{H} px  ->  {W/est:.1f} x {H/est:.1f} m"
                  f"   |  {grid.describe()}")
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
                poly = grid.polygon(k)
                x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
                col = STATE_BGR[states[k]]
                if states[k] in ("WARNING", "CRITICAL", "STALLED"):
                    ov = vis.copy()
                    cv2.fillPoly(ov, [poly], col)
                    vis = cv2.addWeighted(ov, 0.30, vis, 0.70, 0)
                    _label(vis, states[k], (x0 + 4, y0 + 34), 0.45)
                cv2.polylines(vis, [poly], True, col, 1)
                # what the zone "sees": people, smoothed speed in m/s
                spd = risk.V[k] if risk.V is not None else mean[k]
                _label(vis, f"n={int(counts[k])} v={spd:.2f}", (x0 + 4, y0 + 16), 0.4)
            for (x, y) in pts:
                cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 0), -1)
            # which way each zone is moving, as in count / speed / direction
            # monitoring (Kaka Khel et al., IEEE Access 2023): the mean
            # image-plane velocity of the people in the zone, arrow length
            # = distance covered in 1 s, capped at half a zone. Display
            # only; nothing here feeds the risk states.
            if len(pts):
                fh, fw = flow.shape[:2]
                fxi = np.clip((pts[:, 0] * args.flow_scale).astype(int), 0, fw - 1)
                fyi = np.clip((pts[:, 1] * args.flow_scale).astype(int), 0, fh - 1)
                vpx = flow[fyi, fxi] / (args.flow_scale * dt)        # px/s
                zi = g_now.index(pts)
                for k in range(grid.n):
                    sel = zi == k
                    if sel.sum() < args.min_samples:
                        continue
                    poly = grid.polygon(k)
                    c = poly.mean(0)
                    d = vpx[sel].mean(0)
                    lim = 0.5 * min(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))
                    n_d = np.linalg.norm(d)
                    if n_d < 1e-3:
                        continue
                    d = d * min(1.0, lim / n_d)
                    cv2.arrowedLine(vis, (int(c[0]), int(c[1])),
                                    (int(c[0] + d[0]), int(c[1] + d[1])),
                                    (255, 255, 255), 3, tipLength=0.3)
                    cv2.arrowedLine(vis, (int(c[0]), int(c[1])),
                                    (int(c[0] + d[0]), int(c[1] + d[1])),
                                    (0, 0, 0), 1, tipLength=0.3)
            worst = max(states, key=RISK_ORDER.index)
            cv2.rectangle(vis, (0, H - 30), (W, H), STATE_BGR[worst], -1)
            _label(vis, f"t={t_s:5.1f}s  detected={len(pts)}  overall: {worst}"
                   + (f"  camera: pan {pan:+.0f} px/s, zoom x{zoom:.2f} (removed)"
                      if moving else ""),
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

    if args.camera_motion == "compensate":
        print(f"[camera] {n_cuts} frame(s) skipped as scene cuts; camera measured "
              f"against the crowd (no floor visible) in {n_crowd_ref} frame(s)")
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
#    roughly overhead view. For a normal CCTV angle use --homography:
#    mark four points with known ground coordinates (floor tiles, a
#    measured doorway) and the zones become a grid in metres. Without it,
#    rho is in 'people per pixel-area' and only comparable within one
#    camera.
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
