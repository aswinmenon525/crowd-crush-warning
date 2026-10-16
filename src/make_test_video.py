"""
Makes a synthetic crowd video with a KNOWN crush event.

Why bother: real pre-stampede footage is rare, and when you run your
pipeline on a random YouTube clip you have no ground truth, so you
cannot measure alert lead time. Here you know exactly which frame the
bottleneck starts, so you can measure how many seconds early your
system warned.

People walk left to right. At BOTTLENECK_FRAME a narrow gate appears in
the middle of the scene. People pile up behind it: local density rises
AND some are stopped while others still move, so speed variance rises
too. That is exactly the condition crowd pressure is meant to catch.

    python make_test_video.py --out test_crowd.mp4

For evaluation you also need clips where NOTHING happens, otherwise you
can measure how fast the system alarms but not whether it alarms when it
should not:

    python make_test_video.py --out calm.mp4 --no-event --seed 7

Every clip gets a sidecar <out>.json holding its ground truth, which
src/evaluate.py reads.
"""
import argparse
import json
import numpy as np
import cv2

W, H = 960, 540
FPS = 15
N_PEOPLE = 260
DURATION_S = 40
BOTTLENECK_FRAME = 300      # 20 s in: gate closes, jam builds
FULL_STOP_FRAME  = 450      # 30 s in: jam goes completely still
GATE_X = 560                # gate plane, pixels
GATE_HALF_HEIGHT = 45       # opening half-width in y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test_crowd.mp4")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--duration", type=float, default=DURATION_S,
                    help="clip length in seconds")
    ap.add_argument("--event-frame", type=int, default=BOTTLENECK_FRAME,
                    help="frame at which the gate closes")
    ap.add_argument("--stop-after", type=int,
                    default=FULL_STOP_FRAME - BOTTLENECK_FRAME,
                    help="frames from gate closing to full standstill")
    ap.add_argument("--no-event", action="store_true",
                    help="negative control: the gate never closes")
    ap.add_argument("--dump-positions", default=None, metavar="NPZ",
                    help="also save every person's true position per frame, "
                         "to measure the detector and the speed estimate "
                         "against ground truth")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n_frames = int(round(FPS * args.duration))
    # a negative control is the same scene with the event pushed past the end
    event_frame = n_frames + 1 if args.no_event else args.event_frame
    stop_frame = event_frame + args.stop_after

    # x, y, base speed
    pos = np.stack([rng.uniform(-200, W, N_PEOPLE),
                    rng.uniform(60, H - 60, N_PEOPLE)], axis=1)
    speed = rng.normal(2.2, 0.35, N_PEOPLE).clip(0.8, 3.5)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(args.out, fourcc, FPS, (W, H))
    track = [] if args.dump_positions else None

    for f in range(n_frames):
        gate_on = f >= event_frame

        step = speed.copy()
        if gate_on:
            # anyone approaching the gate off-axis is blocked and slows down
            near = (pos[:, 0] > GATE_X - 170) & (pos[:, 0] < GATE_X)
            off_axis = np.abs(pos[:, 1] - H / 2) > GATE_HALF_HEIGHT
            blocked = near & off_axis
            # the closer to the gate plane, the harder the stop
            closeness = np.clip((pos[:, 0] - (GATE_X - 170)) / 170.0, 0, 1)
            if f >= stop_frame:
                # total gridlock: nobody moves at all. Optical flow goes to
                # zero here, so speed variance collapses and pressure alone
                # would call this SAFE. It is the opposite of safe.
                step[blocked] = 0.0
            else:
                step[blocked] *= (1.0 - 0.95 * closeness[blocked])
                pos[blocked, 1] += np.sign(H / 2 - pos[blocked, 1]) * 0.55

        pos[:, 0] += step
        pos[:, 1] += rng.normal(0, 0.25, N_PEOPLE)      # lateral jitter
        pos[:, 1] = pos[:, 1].clip(30, H - 30)

        # recycle people who exit on the right
        out = pos[:, 0] > W + 30
        pos[out, 0] = rng.uniform(-260, -30, out.sum())
        pos[out, 1] = rng.uniform(60, H - 60, out.sum())

        frame = np.full((H, W, 3), 235, np.uint8)
        # barriers are drawn from frame 0 so their appearance does not
        # create a fake optical-flow spike. Only the BLOCKING starts later.
        if True:
            cv2.rectangle(frame, (GATE_X, 0),
                          (GATE_X + 12, H // 2 - GATE_HALF_HEIGHT), (90, 90, 90), -1)
            cv2.rectangle(frame, (GATE_X, H // 2 + GATE_HALF_HEIGHT),
                          (GATE_X + 12, H), (90, 90, 90), -1)

        for (x, y) in pos:
            if -20 < x < W + 20:
                cv2.circle(frame, (int(x), int(y)), 5, (40, 40, 40), -1)

        vw.write(frame)
        if track is not None:
            track.append(pos.copy())

    vw.release()
    if track is not None:
        np.savez_compressed(args.dump_positions, pos=np.stack(track),
                            fps=FPS, width=W, height=H)

    truth = {"fps": FPS, "n_frames": n_frames, "seed": args.seed,
             "event": not args.no_event,
             "event_frame": None if args.no_event else event_frame,
             "stop_frame": None if args.no_event else stop_frame}
    with open(args.out.rsplit(".", 1)[0] + ".json", "w") as fj:
        json.dump(truth, fj, indent=2)

    print(f"wrote {args.out}  |  {n_frames} frames @ {FPS} fps")
    if args.no_event:
        print("GROUND TRUTH: no event (negative control)")
    else:
        print(f"GROUND TRUTH: bottleneck at frame {event_frame} "
              f"({event_frame / FPS:.1f} s), "
              f"full standstill at frame {stop_frame} "
              f"({stop_frame / FPS:.1f} s)")


if __name__ == "__main__":
    main()
