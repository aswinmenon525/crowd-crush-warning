"""
Evaluation harness: turns "it alarmed at 24.1 s on one video" into numbers
that survive a viva.

What it does
    1. Generates a set of synthetic clips in PAIRS from the same seed:
         pos_<seed>.mp4   the gate closes at a random time (20-35 s)
         neg_<seed>.mp4   identical crowd, the gate never closes
       Pairing means the only difference between the two is the event, so
       an alarm on the negative is noise, not a property of that crowd.
    2. Runs src/crowd_risk.py on every clip with ONE fixed set of settings.
    3. Scores each clip against its ground truth and prints accuracy,
       sensitivity, specificity, false alarms per hour and latency.

How a clip is scored (an "alarm" is any zone at WARNING or worse, or
CRITICAL only with --level critical)
    positive clip
        first alarm before the event         -> FP  (false alarm, early)
        first alarm within --deadline s      -> TP  (latency recorded)
        later than that, or never            -> FN  (missed)
    negative clip
        any alarm after calibration          -> FP
        none                                 -> TN

    accuracy = (TP + TN) / clips

The deadline exists because an alarm that arrives after people are already
crushed is not a warning. The default 10 s is the time from the gate
closing to full standstill in the synthetic scene.

Splits
    --split dev    seeds 0..       use these while tuning, as often as you like
    --split test   seeds 1000..    run ONCE with the final settings, report that

If you tune on the test seeds, the number you report measures how well you
fitted those seeds, not how well the method works. That is the single most
common way a student project ends up claiming an accuracy it does not have.

Your own clips (a recorded doorway experiment, an AI demo pair)
    --own DIR scores real videos instead of generating them. Put in DIR:
        pos_01.mp4 + pos_01.json   {"event_s": 23.5}   danger starts here
        neg_01.mp4                 same place, nothing happens
    Matching numbers make twins. Each clip is resampled to 15 fps first;
    the first --calib-frames (default 150 = 10 s) must be calm.

Examples
    python src/evaluate.py --split dev --clips 20
    python src/evaluate.py --split dev --clips 20 \\
        --pipeline "--detector blob --grid 6x4 --calib-frames 250 --k-warn 5"
    python src/evaluate.py --split test --clips 50 --tag final
"""
import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 15                                   # make_test_video.py frame rate

# the synthetic-video settings; decision-logic defaults live in crowd_risk.py
DEFAULT_PIPELINE = ("--detector blob --grid 6x4 --calib-frames 250 "
                    "--auto-scale 0.45")

# Two simulators. "blob": make_test_video.py, people slow and stop but never
# push. "crush": make_crush_video.py, social-force physics with pushing and
# real body contact. The crush scene is a calibrated overhead camera at a
# known 60 px/m showing heads, so it is given the scale instead of guessing
# it from shoulder width.
SIMS = {
    "blob": dict(script="make_test_video.py", data_dir="data/eval",
                 out_dir="outputs/eval", pipeline=DEFAULT_PIPELINE),
    "crush": dict(script="make_crush_video.py", data_dir="data/eval_crush",
                  out_dir="outputs/eval_crush",
                  pipeline="--detector blob --grid 6x4 --calib-frames 250 "
                           "--px-per-m 60"),
}

# real footage: person detector, scale from body width
OWN_PIPELINE = ("--detector yolo --weights yolo11n.pt --imgsz 1280 --conf 0.15 "
                "--grid 4x3 --calib-frames 150 --auto-scale 0.45")

SPLIT_SEED0 = {"dev": 0, "test": 1000}
LEVELS = {"any": {"WARNING", "STALLED", "CRITICAL"},
          "critical": {"CRITICAL"}}


# ----------------------------------------------------------------------
# clip generation
# ----------------------------------------------------------------------

def clip_plan(split, n, ev_lo, ev_hi, offset=0):
    """(name, seed, event_frame or None) for every clip in the split.

    The event time is drawn from the seed, so the same seed always gives
    the same clip, and the gate does not always close at the same moment
    (a detector tuned to 'alarm at 20 s' would otherwise look perfect).
    """
    plan = []
    for i in range(n):
        seed = SPLIT_SEED0[split] + offset + i
        r = np.random.default_rng(seed + 7919)        # independent of the scene
        ev = int(round(r.uniform(ev_lo, ev_hi) * FPS))
        plan.append((f"pos_{seed:04d}", seed, ev))
        plan.append((f"neg_{seed:04d}", seed, None))
    return plan


def make_clip(clip_dir, name, seed, event_frame, duration,
              script="make_test_video.py"):
    mp4 = os.path.join(clip_dir, name + ".mp4")
    meta = os.path.join(clip_dir, name + ".json")
    if os.path.exists(mp4) and os.path.exists(meta):
        with open(meta) as fj:
            m = json.load(fj)
        if (m.get("event_frame") == event_frame and
                m.get("n_frames") == int(round(FPS * duration))):
            return mp4, m                              # cached
    cmd = [sys.executable, os.path.join(HERE, script),
           "--out", mp4, "--seed", str(seed), "--duration", str(duration)]
    cmd += ["--no-event"] if event_frame is None else \
           ["--event-frame", str(event_frame)]
    subprocess.run(cmd, check=True, capture_output=True)
    with open(meta) as fj:
        return mp4, json.load(fj)


def own_plan(clip_dir, prep_dir):
    """(name, prepared mp4, truth) for every pos_* / neg_* clip in clip_dir."""
    from analyse_video import prepare
    os.makedirs(prep_dir, exist_ok=True)
    plan = []
    for fn in sorted(os.listdir(clip_dir)):
        name, ext = os.path.splitext(fn)
        if ext.lower() not in (".mp4", ".mov", ".avi", ".mkv") or \
                not name.startswith(("pos_", "neg_")):
            continue
        is_pos = name.startswith("pos_")
        ev = None
        if is_pos:
            meta = os.path.join(clip_dir, name + ".json")
            if not os.path.exists(meta):
                raise SystemExit(f"{fn}: needs {name}.json with "
                                 '{"event_s": <seconds>}')
            with open(meta) as fj:
                ev = int(round(float(json.load(fj)["event_s"]) * FPS))
        out = os.path.join(prep_dir, name + ".mp4")
        if not os.path.exists(out):
            prepare(os.path.join(clip_dir, fn), out)
        plan.append((name, out, {"event": is_pos, "event_frame": ev}))
    if not plan:
        raise SystemExit(f"no pos_*/neg_* videos in {clip_dir}")
    return plan


# ----------------------------------------------------------------------
# running and scoring
# ----------------------------------------------------------------------

def run_pipeline(mp4, csv_path, pipeline_args):
    cmd = [sys.executable, os.path.join(HERE, "crowd_risk.py"),
           "--source", mp4, "--csv", csv_path] + pipeline_args
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"pipeline failed on {mp4}:\n{p.stderr[-2000:]}")


def frame_states(csv_path):
    """frame -> set of zone states, from a crowd_risk.py log."""
    states = {}
    with open(csv_path, newline="") as fc:
        for row in csv.DictReader(fc):
            states.setdefault(int(row["frame"]), set()).add(row["state"])
    return states


def score_clip(states, truth, alarm_set, deadline_s):
    frames = sorted(states)
    calib_end = next((f for f in frames if "CALIB" not in states[f]), None)
    alarm = [f for f in frames if states[f] & alarm_set]
    first = alarm[0] if alarm else None
    ev = truth["event_frame"]

    # alarm EPISODES in calm footage: each rising edge of the alarm flag.
    # Calm = all post-calibration frames of a negative, and the part of a
    # positive before the gate closes.
    calm_end = ev if ev is not None else frames[-1] + 1
    episodes, was_on, calm_frames = 0, False, 0
    if calib_end is not None:
        for f in frames:
            if f < calib_end or f >= calm_end:
                continue
            calm_frames += 1
            on = bool(states[f] & alarm_set)
            episodes += on and not was_on
            was_on = on

    out = {"first_alarm_s": None if first is None else round(first / FPS, 2),
           "calm_s": calm_frames / FPS, "calm_episodes": episodes,
           "latency_s": None}
    if ev is None:
        out["outcome"] = "FP" if first is not None else "TN"
    elif first is None:
        out["outcome"], out["why"] = "FN", "never"
    elif first < ev:
        out["outcome"], out["why"] = "FP", "early"
    elif first <= ev + deadline_s * FPS:
        out["outcome"], out["latency_s"] = "TP", round((first - ev) / FPS, 2)
    else:
        out["outcome"], out["why"] = "FN", "late"
    out["calm_s"] = round(out["calm_s"], 2)
    return out


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion. With 40 clips, 85% could
    honestly be anywhere from about 71% to 93%; say so in the report."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarise(rows):
    tp = sum(r["outcome"] == "TP" for r in rows)
    tn = sum(r["outcome"] == "TN" for r in rows)
    fp = sum(r["outcome"] == "FP" for r in rows)
    fn = sum(r["outcome"] == "FN" for r in rows)
    pos = sum(r["truth_event"] for r in rows)
    neg = len(rows) - pos
    lat = sorted(r["latency_s"] for r in rows if r["latency_s"] is not None)
    calm_h = sum(r["calm_s"] for r in rows) / 3600
    eps = sum(r["calm_episodes"] for r in rows)
    acc = (tp + tn) / len(rows)
    lo, hi = wilson(tp + tn, len(rows))
    return {
        "clips": len(rows), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": acc, "accuracy_ci95": [lo, hi],
        "sensitivity": tp / pos if pos else None,          # recall
        "specificity": tn / neg if neg else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_alarms_per_hour": eps / calm_h if calm_h else None,
        "calm_hours": calm_h,
        "latency_median_s": float(np.median(lat)) if lat else None,
        "latency_p95_s": float(np.percentile(lat, 95)) if lat else None,
        "lucky_hits": sum(bool(r.get("lucky")) for r in rows),
        "early_false_alarms": sum(r.get("why") == "early" for r in rows),
        "late": sum(r.get("why") == "late" for r in rows),
        "never": sum(r.get("why") == "never" for r in rows),
    }


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser(
        description="Score crowd_risk.py on paired synthetic clips.")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--clips", type=int, default=20,
                    help="seeds per split; each seed gives one positive and "
                         "one negative clip")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="start this many seeds into the split, e.g. to check "
                         "tuned settings on dev seeds that were not tuned on")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--event-window", type=float, nargs=2, default=[20, 35],
                    metavar=("LO_S", "HI_S"),
                    help="gate closes at a random time in this window; must "
                         "start after calibration ends")
    ap.add_argument("--deadline", type=float, default=10.0,
                    help="an alarm later than this after the event is a miss")
    ap.add_argument("--level", choices=list(LEVELS), default="any")
    ap.add_argument("--sim", choices=list(SIMS), default="blob",
                    help="which simulator makes the clips (see SIMS)")
    ap.add_argument("--pipeline", default=None,
                    help="arguments passed to crowd_risk.py, as one string; "
                         "defaults depend on --sim")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--own", default=None, metavar="DIR",
                    help="score your own pos_*/neg_* videos in DIR (see top)")
    ap.add_argument("--tag", default=None,
                    help="name for this run's results; defaults to a timestamp")
    args = ap.parse_args()
    sim = SIMS[args.sim]
    if args.own:
        args.split, args.sim = "own", "own"
        args.pipeline = args.pipeline or OWN_PIPELINE
        args.out_dir = args.out_dir or "outputs/eval_own"
        args.jobs = min(args.jobs, 2)     # YOLO already uses every core
    args.pipeline = args.pipeline or sim["pipeline"]
    args.data_dir = args.data_dir or sim["data_dir"]
    args.out_dir = args.out_dir or sim["out_dir"]

    pipeline_args = shlex.split(args.pipeline)
    if "--event-frame" in pipeline_args or "--source" in pipeline_args:
        raise SystemExit("--pipeline must not set --source or --event-frame")
    calib = int(pipeline_args[pipeline_args.index("--calib-frames") + 1]) \
        if "--calib-frames" in pipeline_args else 120
    if not args.own:
        if calib >= args.event_window[0] * FPS:
            raise SystemExit(f"calibration ({calib} frames) would overlap the "
                             f"event window starting at {args.event_window[0]} s")

    tag = args.tag or time.strftime("%Y%m%d_%H%M%S")
    clip_dir = os.path.join(args.data_dir, args.split)
    run_dir = os.path.join(args.out_dir, f"{args.split}_{tag}")
    if not args.own:
        os.makedirs(clip_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)

    if args.own:
        plan = own_plan(args.own, os.path.join(run_dir, "prepared"))
        for name, _, truth in plan:
            if truth["event_frame"] is not None and truth["event_frame"] <= calib:
                raise SystemExit(f"{name}: the event ({truth['event_frame'] / FPS:.1f} s)"
                                 f" falls inside the {calib / FPS:.0f} s learning time;"
                                 " lower --calib-frames in --pipeline")
    else:
        plan = clip_plan(args.split, args.clips, *args.event_window,
                         offset=args.seed_offset)
    t0 = time.time()

    def work(item):
        if args.own:
            name, mp4, truth = item
        else:
            name, seed, ev = item
            mp4, truth = make_clip(clip_dir, name, seed, ev, args.duration,
                                   sim["script"])
        log = os.path.join(run_dir, name + ".csv")
        run_pipeline(mp4, log, pipeline_args)
        return name, truth, frame_states(log)

    print(f"[eval] {len(plan)} clips ({args.split}, {args.sim} simulator), "
          f"{args.jobs} jobs")
    print(f"[eval] pipeline: {args.pipeline}")
    results = []
    with ThreadPoolExecutor(args.jobs) as ex:
        for i, res in enumerate(ex.map(work, plan), 1):
            results.append(res)
            print(f"\r[eval] {i}/{len(plan)} done", end="", flush=True)
    print(f"  ({time.time() - t0:.0f} s)")

    summaries = {}
    for level in LEVELS:
        rows = []
        for name, truth, states in results:
            r = score_clip(states, truth, LEVELS[level], args.deadline)
            r.update(clip=name, truth_event=truth["event"],
                     event_s=None if truth["event_frame"] is None
                     else round(truth["event_frame"] / FPS, 2))
            rows.append(r)
        # A "lucky hit": a TP whose no-event twin alarms within 1 s of the
        # same moment. The alarm came from that crowd's noise, not from the
        # gate, and only counts as a TP because it fell after the event.
        first_neg = {r["clip"][4:]: r["first_alarm_s"] for r in rows
                     if not r["truth_event"]}
        for r in rows:
            twin = first_neg.get(r["clip"][4:])
            r["lucky"] = (r["outcome"] == "TP" and twin is not None and
                          abs(twin - r["first_alarm_s"]) <= 1.0)
        summaries[level] = summarise(rows)
        with open(os.path.join(run_dir, f"clips_{level}.csv"), "w",
                  newline="") as fc:
            keys = ["clip", "truth_event", "event_s", "outcome", "why",
                    "first_alarm_s", "latency_s", "lucky", "calm_s",
                    "calm_episodes"]
            w = csv.DictWriter(fc, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    with open(os.path.join(run_dir, "summary.json"), "w") as fj:
        json.dump({"split": args.split, "sim": args.sim,
                   "clips_per_class": args.clips,
                   "seed_offset": args.seed_offset,
                   "deadline_s": args.deadline,
                   "event_window_s": args.event_window,
                   "pipeline": args.pipeline, "results": summaries},
                  fj, indent=2)

    print()
    print(f"{'':24s}{'any alarm':>14s}{'CRITICAL only':>16s}")
    a, c = summaries["any"], summaries["critical"]
    lines = [
        ("accuracy", "accuracy", True),
        ("sensitivity (recall)", "sensitivity", True),
        ("specificity", "specificity", True),
        ("precision", "precision", True),
        ("false alarms / hour", "false_alarms_per_hour", False),
        ("latency median (s)", "latency_median_s", False),
        ("latency P95 (s)", "latency_p95_s", False),
    ]
    for label, key, pct in lines:
        print(f"{label:24s}{fmt(a[key], pct):>14s}{fmt(c[key], pct):>16s}")
    for lv, s in (("any", a), ("critical", c)):
        lo, hi = s["accuracy_ci95"]
        print(f"[{lv}] TP={s['TP']} TN={s['TN']} FP={s['FP']} FN={s['FN']}  "
              f"(early {s['early_false_alarms']}, late {s['late']}, "
              f"never {s['never']}, lucky {s['lucky_hits']})  accuracy 95% CI {100*lo:.0f}-{100*hi:.0f}%")
    print(f"[eval] calm footage scored: {a['calm_hours'] * 60:.1f} min")
    print(f"[eval] per-clip results -> {run_dir}/")
    print(f"[eval] primary level is --level {args.level}: accuracy "
          f"{fmt(summaries[args.level]['accuracy'], True)}")


if __name__ == "__main__":
    main()
