# Roadmap to a defensible ≥ 85 % accuracy

This file breaks the remaining work into tasks, in order, and explains the
reasoning behind each one. Every task ends with the same check: run
`src/evaluate.py` on the dev split and compare against the previous row of
the results log at the bottom. A change that does not move the numbers does
not go in.

---

## 0. What "accuracy" means in this project

"Accuracy" on its own means nothing for an early-warning system. A system that
never alarms is 100 % accurate on calm footage; one that alarms all the time
catches every event. The number has to be defined before it is chased.

**Unit of evaluation: one clip.** Every clip is either a *positive* (a gate
closes at a known time) or a *negative* (the same crowd, gate never closes).

| Clip | First alarm | Outcome |
|---|---|---|
| positive | before the gate closes | **FP** — false alarm |
| positive | within 10 s after it closes | **TP** — latency recorded |
| positive | later than 10 s, or never | **FN** — missed |
| negative | any alarm after calibration | **FP** |
| negative | none | **TN** |

```
accuracy     = (TP + TN) / clips          ← the 85 % target
sensitivity  = TP / positives             (recall: did we catch it?)
specificity  = TN / negatives             (did we stay quiet when nothing happened?)
```

Why these rules:

- **10 s deadline.** In the synthetic scene the jam reaches full standstill
  10 s after the gate closes. An alarm after that is not a *warning*.
- **An early alarm on a positive is a false alarm, not a lucky catch.** It
  fired on noise that was there before the event.
- **Equal numbers of positives and negatives**, so accuracy cannot be gamed
  by always or never alarming: both of those score exactly 50 %.
- **Paired clips.** `pos_0007` and `neg_0007` share the same seed, so the same
  people walk the same way until the gate closes. If both alarm at the same
  moment, the alarm came from noise. The harness counts these as
  **lucky hits** and prints them.
- **"Alarm" = WARNING or worse** (primary). The harness also reports
  CRITICAL-only, because the two answer different questions: WARNING is the
  early heads-up, CRITICAL is "act now".

**Report alongside accuracy, never instead of it:** false alarms per hour,
median and P95 detection latency, and the 95 % confidence interval. With 100
test clips an observed 85 % has a CI of roughly 77–91 %; with 40 clips it is
71–93 %. The CI is what tells the examiner whether 85 % is real.

### Dev vs test — the rule that keeps the number honest

| Split | Seeds | Use |
|---|---|---|
| dev | 0, 1, 2 … | tune as often as you like |
| test | 1000, 1001 … | run **once**, with settings frozen, and report that |

Every time you change a setting because the dev number went up, you fit the
dev clips a little more. If you do that on the test clips, the reported
number measures how well you fitted those seeds, not how well the method
works. Do not run `--split test` until Task 5.

### What the 85 % will and will not mean

It will mean: *on synthetic bottleneck scenes with known ground truth, the
detector raises a timely alarm on ≥ 85 % of clips and stays quiet otherwise.*
It will **not** mean the system is 85 % accurate on real crowds. Task 7 is the
step towards that, and the report must keep the two separate.

---

## Task 1 — Measure first (done)

**Why first:** without a fixed yardstick, every later change is judged on one
video, and one video can flatter anything. The README's "WARNING at 21.0 s,
zero false alarms" is a single-seed result that does not reproduce.

**Built:**
- `src/make_test_video.py` gained `--event-frame`, `--no-event`,
  `--duration` and `--stop-after`, and writes a ground-truth `.json` next to
  every clip. Defaults are unchanged, so `data/test_crowd.mp4` is
  pixel-for-pixel the same video as before (checked).
- `src/evaluate.py` generates paired clips, runs the pipeline on each,
  scores them and writes per-clip results to `outputs/eval/<split>_<tag>/`.
  The gate closes at a random time between 20 and 35 s so a detector cannot
  look good by "learning" one moment.

```bash
python src/evaluate.py --split dev --clips 20 --tag baseline
python src/evaluate.py --split dev --clips 20 --tag persist15 \
    --pipeline "--detector blob --grid 6x4 --calib-frames 250 --persist 15 --auto-scale 0.45"
```

Baseline numbers: see the results log at the bottom.

---

## Task 2 — Fix the metric

The baseline's problem is false alarms. These sub-tasks each remove one
cause. Do them one at a time and re-run the harness after each, so you can
say in the report which change bought what (that is the ablation table).

**2.1 Speed in m/s, not px/s.** After `--auto-scale` the pipeline knows
pixels per metre but still reports speed in px/s. Divide by `px_per_m`.
Var(v) then has units m²/s², pressure has units 1/s² — the same as Helbing's
(critical ≈ 0.02 /s²). This changes no alarm by itself, but every later
absolute threshold depends on it.

**2.2 Variance of velocity, not speed.** Today `Var` is taken over the speed
*magnitude*. Helbing's pressure uses the velocity *vector*:
`Var(v) = Var(vx) + Var(vy)`. Two groups pushing into each other at the same
speed have identical speeds (variance 0) but opposite velocities (variance
large) — exactly the counter-flow situation that kills people.

**2.3 Thresholds that understand noise.** Now: alarm at 1.6 × the zone's
90th percentile during calibration. P90 of 250 noisy frames is itself noisy,
and a multiplier does not account for how much a zone fluctuates. Replace
with `median + k · MAD` (median absolute deviation) per zone: a quiet zone
gets a tight threshold, a jittery one a wide one. Add **hysteresis** — enter
WARNING at `k_on`, leave only below `k_off < k_on` — so one zone flickering
around the threshold counts as one episode, not ten.

**2.4 Time in seconds, not frames.** `--persist 10` means 0.67 s at 15 fps
and 1.7 s at 6 fps. The EMA has the same problem. Express both in seconds
and use the measured time between frames, so the Pi, the laptop and the
synthetic clips behave the same.

**2.5 STALLED in zones that were empty during calibration.** A zone whose
baseline speed is 0 can never satisfy "speed < 0.6 × baseline". Fall back to
an absolute slow speed (e.g. 0.2 m/s, possible once 2.1 is done) when the
baseline has too few samples.

**Target after Task 2:** specificity ≥ 90 % on dev, sensitivity not worse
than baseline.

---

## Task 3 — Make the test fair and harder

A detector tuned on an easy test is not a good detector. Once Task 2 looks
good, make the test tougher *before* tuning, or the tuning fits the easy
version.

**3.1 Fix the undercount in the jam.** The blob detector drops blobs larger
than 400 px², and touching circles merge into exactly such blobs. So as the
jam packs, measured density *falls*. Split merged blobs (distance transform
+ local maxima, or count = blob area ÷ single-person area).

**3.2 Realistic density.** The synthetic scene peaks around 0.5 people/m²;
crush risk starts at 4–5. Shrink the scene's metres-per-pixel or add people
so the jam reaches realistic values; otherwise an absolute density check
can never be tested.

**3.3 Hard negatives** — situations that *look* risky to a naive detector
but are not:
- a dense queue all moving at the same slow speed (high ρ, low Var)
- a surge of arrivals that then flows freely (ρ rises, nobody blocked)
- different crowd sizes (150–350 people)

**3.4 Varied positives:** different gate widths, gate positions, and a
gradual narrowing instead of a sudden closure.

**Expect the accuracy to drop here.** That is the point. Note the drop in
the results log; it is evidence the test got harder, not that you regressed.

---

## Task 4 — Tune on dev, systematically

Not by hand, one run at a time. Write a small sweep (e.g. `k_on` ∈ {3, 4, 5,
6}, persistence ∈ {1, 2, 3 s}, EMA time constant ∈ {1, 2, 4 s}), run the
harness for each, and pick by **accuracy subject to false alarms/hour ≤ a
cap you set in advance**. Plot sensitivity vs false alarms per hour across
the sweep: that curve (the operating characteristic) is a better figure for
the report than any single number.

---

## Task 5 — Freeze and run the test split once

Settings frozen, `--split test --clips 50`, one run. Report accuracy with its
95 % CI, sensitivity, specificity, false alarms/hour and P95 latency. If it
is below 85 %, report what you got and why; do **not** go back and tune on
test.

---

## Task 6 — The systems contribution (scheduler + packet loss)

Not part of the accuracy number, but it is the graded cloud part.
- Implement the offload rule from `CLAUDE.md` as a small, testable function.
- Make the plain MQTT path non-blocking like `aws_iot.py` (today an
  unreachable broker stops the run at start-up).
- Packet-loss experiment: same harness, broker reachable / 20 % / 50 % loss.
  Expected result: the local alert outcome per clip is identical across all
  three, only the cloud-side data disappears. The harness already gives you
  the per-clip outcomes to compare.

---

## Task 7 — Towards real crowds

- Manual ground-truth head count on the campus clip; detection rate per
  model and per input resolution (the resolution sweep).
- Homography calibration so density is in real people/m².
- Head-detection model for dense scenes.
- Validate the *metric* on real pedestrian trajectories (e.g. the Jülich
  bottleneck experiments, which publish per-person tracks), where pressure
  can be computed with no detector in the loop.

---

## Results log (dev split, 20 seeds = 40 clips, deadline 10 s)

Add a row every time you run the harness for a change you keep.

| Tag | Change | Accuracy | Sens. | Spec. | FA/h | Lat. med / P95 | Lucky |
|---|---|---|---|---|---|---|---|
| baseline | README settings, unchanged code | **37.5 %** (CI 24–53) | 65 % | 10 % | 291 | 1.7 / 7.7 s | 5 of 13 TP |
| baseline, CRITICAL only | same run | 47.5 % (CI 33–63) | 20 % | 75 % | 20 | 3.9 / 6.1 s | 0 |

Reading the baseline: 18 of 20 calm clips raised WARNING (specificity 10 %),
7 event clips alarmed before the gate closed, and 5 of the 13 "hits" were
lucky — the no-event twin alarmed at the same moment. CRITICAL is quieter
but fires too late on 15 of 20 events. The detector reacts to noise more
than to the bottleneck; Task 2 targets exactly that.
