"""
Social-force crowd simulator with real crush physics, rendered as an
overhead camera view. Same command line and ground-truth sidecar as
make_test_video.py, so src/evaluate.py can use either.

Why a second simulator: in make_test_video.py people slow down and stop
but never PUSH, and they can stand on top of each other. Crowd pressure
measures the turbulence that pushing creates, so that scene cannot test it
(report section 7). Here bodies cannot pass through each other, contact
produces compression and sideways friction, and people behind a blocked
gate keep pushing forward.

    python src/make_crush_video.py --out data/crush.mp4 --seed 3
    python src/make_crush_video.py --out data/crush_twin.mp4 --seed 3 --no-event

MODEL  (Helbing & Molnar 1995; Helbing, Farkas & Vicsek 2000)

For pedestrian i of mass m and radius r_i:

    m dv_i/dt = m (v0_i(t) e_i - v_i) / tau  +  sum_j f_ij  +  sum_w f_iw

    f_ij = [ A exp((r_ij - d_ij)/B) + k g(r_ij - d_ij) ] n_ij
           + kappa g(r_ij - d_ij) (dv_ji . t_ij) t_ij

    f_iw = [ A exp((r_i - d_iw)/B) + k g(r_i - d_iw) ] n_iw
           - kappa g(r_i - d_iw) (v_i . t_iw) t_iw

    g(x) = x if the bodies touch (x > 0), else 0
    r_ij = r_i + r_j, d_ij = centre distance, n_ij unit vector j -> i,
    t_ij = n_ij rotated 90 degrees, dv_ji = v_j - v_i.

The first term is each person's wish to walk at v0 towards the exit;
A exp(.) keeps strangers apart before they touch; k g(.) is the body
pushing back when compressed; kappa g(.) is sliding friction between
touching bodies, which is what turns forward pushing into sideways
displacement and turbulence.

PUSHING ("impatience", Helbing, Farkas & Vicsek 2000). People who cannot
make progress push harder:

    v0_i(t) = (1 - p_i) v0_i(0) + p_i v_max,    p_i = 1 - vbar_i / v0_i(0)

where vbar_i is person i's recent (1 s) speed towards the exit, clipped to
[0, v0]. A person walking freely has p = 0; a person stuck has p = 1 and
tries to walk at v_max.

PARAMETERS
    m       80 kg                      mass
    r_i     0.20 - 0.25 m (uniform)    body radius = half shoulder width
    tau     0.5 s                      relaxation time
    v0_i    1.0 - 1.5 m/s (uniform)    desired speed
    v_max   2.0 m/s                    desired speed when fully impatient
    A       2000 N                     social repulsion strength
    B       0.08 m                     social repulsion range
    k       1.2e5 kg/s^2               body compression
    kappa   2.4e5 kg/(m s)             sliding friction

    Radius: Helbing et al. use 0.25-0.35 m. Disks that cannot overlap
    pack at most 0.907 / (pi r^2) per m^2, which is 3.2 /m^2 for r = 0.3:
    the crush regime of 4-6 /m^2 is unreachable with those radii. 0.20-0.25
    m (shoulder width 0.40-0.50 m) allows 4.6-7.2 /m^2.

INTEGRATION  semi-implicit Euler, 14 sub-steps per video frame
(dt = 4.8 ms; the contact spring's period is 2 pi sqrt(m/k) = 160 ms).
Speeds are capped at 1.3 v_max as in Helbing et al. 2000.

SCENE  16 m x 9 m corridor seen from above at 60 px/m (960 x 540 px,
15 fps). People enter on the left (Poisson, 7 /s) and leave on the right.
A gate at x = 11 m is 7 m wide. At --event-frame it narrows to 1.0 m over
2 s and stays that way. With --no-event it never narrows: the twin clip.
Arrivals are drawn before the run starts, so a clip and its twin contain
the same people at the same times and are identical until the event.

RENDERING  overhead view: shoulders as grey disks, heads as dark disks of
0.10 m radius, drawn with sub-pixel accuracy. The blob detector finds the
heads (grey 40, below its 65 threshold); shoulders (grey 160) and the
gate (grey 90) are ignored.

GROUND TRUTH  next to <out>.mp4:
    <out>.json        event frame etc., same keys as make_test_video.py,
                      plus the largest body compression in the clip
    <out>_truth.csv   per frame, per 1 m x 1 m zone (--truth-grid): true
                      count, density, mean speed, velocity variance
                      Var(vx)+Var(vy), pressure = density x variance, and
                      the summed contact force on the people in the zone
"""
import argparse
import csv
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

FPS = 15
PX = 60.0                       # pixels per metre
W_M, H_M = 16.0, 9.0            # visible area, metres
W, H = int(W_M * PX), int(H_M * PX)
GATE_X = 11.0                   # gate plane, metres
GATE_CY = H_M / 2
OPEN_W, CLOSED_W, CLOSE_S = 7.0, 1.0, 2.0
INFLOW = 7.0                    # people per second
X_SPAWN, X_EXIT = -1.0, 17.5    # off-screen entry and exit
SUBSTEPS = 14

M, TAU = 80.0, 0.5
A, B = 2000.0, 0.08
K, KAPPA = 1.2e5, 2.4e5
R_MIN, R_MAX = 0.20, 0.25
V0_MIN, V0_MAX, V_MAX = 1.0, 1.5, 2.0
HEAD_R = 0.10
CUTOFF = 2 * R_MAX + 0.5        # social force < 4 N beyond this


class Crowd:
    def __init__(self, rng, duration):
        # everyone who will ever arrive, drawn up front so that the clip
        # and its twin receive identical people at identical times
        n_arr = int(INFLOW * (duration + 10)) + 50
        self.arr_t = np.cumsum(rng.exponential(1 / INFLOW, n_arr))
        self.arr_y = rng.uniform(R_MAX + 0.15, H_M - R_MAX - 0.15, n_arr)
        self.arr_r = rng.uniform(R_MIN, R_MAX, n_arr)
        self.arr_v0 = rng.uniform(V0_MIN, V0_MAX, n_arr)
        self.next_arr = 0

        # people already in the corridor at t = 0, not touching
        pos, rad = [], []
        n0 = int(0.45 * (X_EXIT - X_SPAWN) * H_M)
        tries = 0
        while len(pos) < n0 and tries < 20000:
            tries += 1
            p = np.array([rng.uniform(X_SPAWN, X_EXIT - 0.5),
                          rng.uniform(R_MAX + 0.15, H_M - R_MAX - 0.15)])
            r = rng.uniform(R_MIN, R_MAX)
            if abs(p[0] - GATE_X) < 0.4:
                continue
            if all(np.hypot(*(p - q)) > r + s + 0.15 for q, s in zip(pos, rad)):
                pos.append(p); rad.append(r)
        n = len(pos)
        self.x = np.array(pos, float).reshape(-1, 2)
        self.r = np.array(rad, float)
        self.v0 = rng.uniform(V0_MIN, V0_MAX, n)
        self.v = np.zeros((n, 2)); self.v[:, 0] = self.v0
        self.vbar = self.v0.copy()
        self.contact = np.zeros(n)            # contact force magnitude, N
        self.id = np.arange(n)                # stable person ids, for trajectories
        self.next_id = n
        self.max_comp = 0.0                   # deepest compression seen, m
        self.min_ratio = 1.0                  # min d_ij / r_ij seen

    # ------------------------------------------------------------- geometry
    @staticmethod
    def gate_half(t, t_event):
        if t_event is None or t < t_event:
            return OPEN_W / 2
        f = min(1.0, (t - t_event) / CLOSE_S)
        return (OPEN_W + f * (CLOSED_W - OPEN_W)) / 2

    def walls(self, t, t_event):
        h = self.gate_half(t, t_event)
        return [((-3.0, 0.0), (20.0, 0.0)), ((-3.0, H_M), (20.0, H_M)),
                ((GATE_X, 0.0), (GATE_X, GATE_CY - h)),
                ((GATE_X, GATE_CY + h), (GATE_X, H_M))]

    # ------------------------------------------------------------- forces
    def desired_direction(self, t, t_event):
        h = self.gate_half(t, t_event)
        e = np.zeros_like(self.x)
        before = self.x[:, 0] < GATE_X
        # aim at the nearest point of the opening, one metre past the gate
        ty = np.clip(self.x[:, 1], GATE_CY - h + 0.3, GATE_CY + h - 0.3)
        d = np.stack([GATE_X + 1.0 - self.x[:, 0], ty - self.x[:, 1]], 1)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        e[before] = d[before]
        e[~before] = (1.0, 0.0)
        return e

    def forces(self, t, t_event):
        n = len(self.x)
        F = np.zeros((n, 2))
        contact = np.zeros(n)
        e = self.desired_direction(t, t_event)

        # pushing: desired speed rises as progress stalls
        p = 1.0 - np.clip(self.vbar, 0, self.v0) / self.v0
        v_des = (1 - p) * self.v0 + p * V_MAX
        F += M * (v_des[:, None] * e - self.v) / TAU

        if n > 1:
            pairs = cKDTree(self.x).query_pairs(CUTOFF, output_type="ndarray")
            if len(pairs):
                i, j = pairs[:, 0], pairs[:, 1]
                dx = self.x[i] - self.x[j]
                d = np.linalg.norm(dx, axis=1) + 1e-9
                nij = dx / d[:, None]
                tij = np.stack([-nij[:, 1], nij[:, 0]], 1)
                rij = self.r[i] + self.r[j]
                over = rij - d
                g = np.maximum(over, 0.0)
                push = A * np.exp(over / B) + K * g
                slide = KAPPA * g * np.einsum("ij,ij->i", self.v[j] - self.v[i], tij)
                f = push[:, None] * nij + slide[:, None] * tij
                np.add.at(F, i, f)
                np.add.at(F, j, -f)
                c = K * g
                np.add.at(contact, i, c)
                np.add.at(contact, j, c)
                if g.any():
                    self.max_comp = max(self.max_comp, float(g.max()))
                self.min_ratio = min(self.min_ratio, float((d / rij).min()))

        for (ax, ay), (bx, by) in self.walls(t, t_event):
            a, b = np.array([ax, ay]), np.array([bx, by])
            ab = b - a
            L2 = ab @ ab
            if L2 < 1e-9:
                continue
            s = np.clip(((self.x - a) @ ab) / L2, 0, 1)
            c = a + s[:, None] * ab
            dx = self.x - c
            d = np.linalg.norm(dx, axis=1) + 1e-9
            near = d < CUTOFF
            if not near.any():
                continue
            nw = dx[near] / d[near, None]
            tw = np.stack([-nw[:, 1], nw[:, 0]], 1)
            over = self.r[near] - d[near]
            g = np.maximum(over, 0.0)
            push = A * np.exp(over / B) + K * g
            slide = -KAPPA * g * np.einsum("ij,ij->i", self.v[near], tw)
            F[near] += push[:, None] * nw + slide[:, None] * tw
            contact[near] += K * g
            if g.any():
                self.max_comp = max(self.max_comp, float(g.max()))
        self.contact = contact
        return F, e

    # ------------------------------------------------------------- stepping
    def spawn(self, t):
        while self.next_arr < len(self.arr_t) and self.arr_t[self.next_arr] <= t:
            k = self.next_arr
            p = np.array([X_SPAWN, self.arr_y[k]])
            r = self.arr_r[k]
            if len(self.x) and (np.linalg.norm(self.x - p, axis=1)
                                < self.r + r + 0.05).any():
                break                         # entrance blocked: wait
            self.x = np.vstack([self.x, p]); self.r = np.append(self.r, r)
            self.v0 = np.append(self.v0, self.arr_v0[k])
            self.v = np.vstack([self.v, (self.arr_v0[k], 0.0)])
            self.vbar = np.append(self.vbar, self.arr_v0[k])
            self.contact = np.append(self.contact, 0.0)
            self.id = np.append(self.id, self.next_id)
            self.next_id += 1
            self.next_arr += 1

    def step(self, t, dt, t_event):
        self.spawn(t)
        F, e = self.forces(t, t_event)
        self.v += F / M * dt
        sp = np.linalg.norm(self.v, axis=1)
        cap = 1.3 * V_MAX
        fast = sp > cap
        self.v[fast] *= (cap / sp[fast])[:, None]
        self.x += self.v * dt
        # recent progress towards the exit, 1 s memory
        a = dt / 1.0
        self.vbar += a * (np.einsum("ij,ij->i", self.v, e) - self.vbar)
        keep = self.x[:, 0] < X_EXIT
        if not keep.all():
            for name in ("x", "r", "v0", "v", "vbar", "contact", "id"):
                setattr(self, name, getattr(self, name)[keep])


def render(crowd, t, t_event):
    img = np.full((H, W, 3), 235, np.uint8)
    h = Crowd.gate_half(t, t_event)
    gx0, gx1 = int((GATE_X - 0.1) * PX), int((GATE_X + 0.1) * PX)
    cv2.rectangle(img, (gx0, 0), (gx1, int((GATE_CY - h) * PX)), (90, 90, 90), -1)
    cv2.rectangle(img, (gx0, int((GATE_CY + h) * PX)), (gx1, H), (90, 90, 90), -1)
    SH = 16                                   # sub-pixel drawing
    vis = ((crowd.x[:, 0] > -0.5) & (crowd.x[:, 0] < W_M + 0.5))
    for (x, y), r in zip(crowd.x[vis], crowd.r[vis]):
        cv2.circle(img, (int(x * PX * SH), int(y * PX * SH)), int(r * PX * SH),
                   (160, 160, 160), -1, cv2.LINE_AA, 4)
    for (x, y) in crowd.x[vis]:
        cv2.circle(img, (int(x * PX * SH), int(y * PX * SH)), int(HEAD_R * PX * SH),
                   (40, 40, 40), -1, cv2.LINE_AA, 4)
    return img


def truth_rows(crowd, f, gx, gy):
    """True per-zone values from the simulator state (visible people only)."""
    vis = ((crowd.x[:, 0] >= 0) & (crowd.x[:, 0] < W_M) &
           (crowd.x[:, 1] >= 0) & (crowd.x[:, 1] < H_M))
    x, v, c = crowd.x[vis], crowd.v[vis], crowd.contact[vis]
    cw, ch = W_M / gx, H_M / gy
    ix = np.clip((x[:, 0] // cw).astype(int), 0, gx - 1)
    iy = np.clip((x[:, 1] // ch).astype(int), 0, gy - 1)
    z = iy * gx + ix
    n = gx * gy
    cnt = np.bincount(z, minlength=n).astype(float)
    spd = np.linalg.norm(v, axis=1)
    s1 = np.bincount(z, spd, n)
    sx = np.bincount(z, v[:, 0], n); sy = np.bincount(z, v[:, 1], n)
    s2 = np.bincount(z, (v * v).sum(1), n)
    fc = np.bincount(z, c, n)
    cc = np.maximum(cnt, 1)
    var = np.where(cnt >= 2, np.maximum(s2 / cc - (sx / cc) ** 2 - (sy / cc) ** 2, 0), 0)
    rho = cnt / (cw * ch)
    t_s = f / FPS
    return [[f, f"{t_s:.3f}", k, int(cnt[k]), f"{rho[k]:.3f}", f"{s1[k] / cc[k]:.4f}",
             f"{var[k]:.5f}", f"{rho[k] * var[k]:.5f}", f"{fc[k]:.1f}"] for k in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="crush.mp4")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--event-frame", type=int, default=450,
                    help="frame at which the gate starts to narrow")
    ap.add_argument("--no-event", action="store_true",
                    help="twin clip: the gate never narrows")
    ap.add_argument("--truth-grid", default="16x9",
                    help="ground-truth zones, columns x rows over 16 x 9 m")
    ap.add_argument("--dump-positions", default=None, metavar="NPZ")
    ap.add_argument("--dump-trajectories", default=None, metavar="TXT",
                    help="every person's path as 'id frame x y' in metres, the "
                         "layout of the Juelich pedestrian-experiment files "
                         "(those are in cm), for src/eval_trajectories.py")
    ap.add_argument("--inflow", type=float, default=INFLOW,
                    help="arrivals per second (default %(default)s)")
    ap.add_argument("--v-max", type=float, default=V_MAX,
                    help="desired speed when fully impatient (default %(default)s)")
    args = ap.parse_args()
    globals().update(INFLOW=args.inflow, V_MAX=args.v_max)

    rng = np.random.default_rng(args.seed)
    n_frames = int(round(FPS * args.duration))
    event_frame = None if args.no_event else args.event_frame
    t_event = None if event_frame is None else event_frame / FPS
    gx, gy = (int(s) for s in args.truth_grid.lower().split("x"))

    crowd = Crowd(rng, args.duration)
    base = args.out.rsplit(".", 1)[0]
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    ft = open(base + "_truth.csv", "w", newline="")
    tw = csv.writer(ft)
    tw.writerow(["frame", "t_s", "zone", "count", "density", "mean_speed",
                 "var_speed", "pressure", "contact_force"])
    dump = [] if args.dump_positions else None
    traj = open(args.dump_trajectories, "w") if args.dump_trajectories else None
    if traj:
        traj.write(f"# id frame x/m y/m   fps {FPS}, scene {W_M} x {H_M} m\n")
    dt = 1.0 / (FPS * SUBSTEPS)
    t = 0.0
    for f in range(n_frames):
        vw.write(render(crowd, t, t_event))
        tw.writerows(truth_rows(crowd, f, gx, gy))
        if dump is not None:
            dump.append(np.hstack([crowd.x, crowd.v, crowd.r[:, None]]))
        if traj:
            vis = (crowd.x[:, 0] >= 0) & (crowd.x[:, 0] <= W_M)
            for i, (x, y) in zip(crowd.id[vis], crowd.x[vis]):
                traj.write(f"{i} {f} {x:.4f} {y:.4f}\n")
        for _ in range(SUBSTEPS):
            crowd.step(t, dt, t_event)
            t += dt
    vw.release()
    ft.close()
    if traj:
        traj.close()
    if dump is not None:
        np.savez_compressed(args.dump_positions, frames=np.array(dump, dtype=object),
                            fps=FPS, px_per_m=PX)

    truth = {"fps": FPS, "n_frames": n_frames, "seed": args.seed,
             "event": not args.no_event, "event_frame": event_frame,
             "stop_frame": None, "simulator": "social-force",
             "px_per_m": PX, "scene_m": [W_M, H_M], "truth_grid": [gx, gy],
             "max_compression_m": round(crowd.max_comp, 4),
             "min_distance_ratio": round(crowd.min_ratio, 4)}
    with open(base + ".json", "w") as fj:
        json.dump(truth, fj, indent=2)
    print(f"wrote {args.out} | {n_frames} frames @ {FPS} fps | "
          f"max body compression {100 * crowd.max_comp:.1f} cm, "
          f"closest centres {crowd.min_ratio:.2f} x (r_i + r_j)")
    print("GROUND TRUTH: " + ("no event (twin)" if args.no_event else
          f"gate narrows at frame {event_frame} ({event_frame / FPS:.1f} s)"))


if __name__ == "__main__":
    main()
