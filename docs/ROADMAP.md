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

## Task 2 — Fix the measurement, then the decision (done)

The plan was to fix the metric first. Measuring showed that was the wrong
order: **the measurements themselves carried no signal**, so no threshold
could have worked. The tool that showed it, `src/separability.py`, asks
"is there a signal at all?" before any tuning: for each seed it compares the
10 s after the gate closes with the same 10 s in the no-event twin, and
reports AUC (0.5 = no signal, 1.0 = perfect separation).

| Signal (peak over zones, 10 s window) | AUC before | AUC after 2b |
|---|---|---|
| pressure ρ·Var(v) | 0.51 | **0.95** |
| density ρ | 0.47 | 0.62 |
| slowdown (normal speed ÷ current speed) | 1.00 | 0.97 |

Slowdown separated perfectly from the start; the old logic just never used
it properly (see 2c).

**2a. Detector: count people, not blobs.** `make_test_video.py
--dump-positions` now saves true positions so the detector can be checked
against ground truth. Two bugs:
- touching people merge into one blob, and blobs over 400 px² were thrown
  away, so in the jam region the true count rose 45 → 181 while the
  detected count stayed at ~40. Now a merged blob counts as
  area ÷ one person's area and is split with k-means.
- the gate barriers (grey 90) passed the 120 threshold; at 65 they don't.

Calm-scene detection went from ~89 % to 98–100 %. The jam count now rises
(44 → 85), but not to 181: 124 of those 181 people overlap another by more
than half a body, which no camera could count. That is a generator
problem, fixed in Task 3.

**2b. Velocity: over ⅓ s, in m/s, as a vector.** Velocity variance was
~60 % too high in calm footage. The generator draws people at whole-pixel
positions, so someone walking 2.2 px/frame appears to jump 2, 3, 2 px;
that rounding alone adds more variance than the real spread of walking
speeds. Real cameras have the same problem (sensor noise, compression).
`--flow-dt 0.33` compares images a third of a second apart, so people move
~10× further while the noise stays the same. Speeds are now in m/s (the
calm crowd reads 1.33 m/s vs 1.35 true), Var(v) is the vector variance
`Var(vx) + Var(vy)` as Helbing defines it, and pressure is in 1/s².
Pressure AUC: 0.53 → 0.95.

**2c. Decision logic rewritten as `RiskEstimator`.** Tried on logged runs
first (seconds per experiment instead of minutes), then moved into the
pipeline.
- Pressure → WARNING: smoothed over 0.5 s, compared in log space with the
  zone's own median, in units of a spread pooled over all zones (13 s of
  one zone is too little to estimate its spread). WARNING at 6 spreads.
- Slowdown → STALLED: zone speed smoothed over 2 s below 0.7 × the zone's
  normal speed, with at least 4 people present. No "density must rise"
  condition: it cost 12 points of accuracy.
- CRITICAL: pressure at 8 spreads, or a breakdown lasting 3 s.
- Every condition must hold for 1 s. All times are in seconds using the
  measured time between frames.

**2d. Learn "normal" only from frames where it can be measured.** Below
3 people a zone has no velocity variance and no meaningful speed. Counting
those frames as normal made a quiet zone's baseline far too low, so
ordinary traffic later looked extreme (seed 33). Both baselines now use
only frames with ≥ 4 people; zones that never had enough borrow the
scene's typical value. `tests/test_risk.py` reproduces the seed 33 case.

**Not done, and why.** Hysteresis: not needed at 1.7 false alarms/hour.
Absolute density floor: meaningless while the synthetic crowd peaks at
~0.5 people/m² (Task 3.2).

**Ablation (80 dev clips) — read this before writing the novelty section.**

| Variant | Accuracy | Sens. | Spec. | FA/h |
|---|---|---|---|---|
| full system | **97.5 %** | 97.5 % | 97.5 % | 1.7 |
| slowdown only (`--k-warn 99 --k-crit 99`) | 96.2 % | 95 % | 97.5 % | 1.7 |
| pressure only (`--stall-speed 0`) | 53.8 % | 7.5 % | 100 % | 0 |
| full, one-frame velocity (`--flow-dt 0`) | 96.2 % | 95 % | 97.5 % | 1.7 |

On this benchmark the accuracy comes from **flow breakdown**; pressure adds
one clip. Pressure never false-alarms, but at a threshold that keeps it
quiet on calm footage it catches 3 of 40 events. Measuring velocity over
⅓ s matters for pressure (AUC 0.53 → 0.95) but barely for accuracy,
because the slowdown indicator is robust to that noise.

Two readings, and the report should give both:
1. The synthetic scene cannot produce what pressure measures. Its people
   slow down and stop; they never push, so there are no stop-and-go waves
   or crowd turbulence — the regime in which Helbing found pressure
   marked the critical moment. Task 3 adds that.
2. Consistent with Helbing, flow breakdown is the earlier signal. The
   two-indicator design is justified by the data; the claim that pressure
   *alone* is the better alarm is not, yet.

**Lesson for the report.** Seeds 0–19 were tuned on and score 100 %;
seeds 20–39 were looked at once (which exposed 2d) and score 95 %. A
tuned number is optimistic. Only the test split counts.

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

## Version 2 — held-out test, physics simulator, geometry (16 Oct 2026)

Full write-up with figures and every equation: `docs/Improvement_Report_v2.pdf`.

**Held-out test, run once** (`docs/results_heldout.md`). Settings frozen at
`82bee63`, seeds 1000–1039, 80 clips: **96.2 %** (CI 90–99), sensitivity
95 %, specificity 97.5 %, 6.5 false alarms/h, median / P95 delay 4.0 / 7.7 s.
This is the number to quote; dev 97.5 % is optimistic by 1.3 points.

**Task 3.1–3.4 done differently: a new simulator.** Instead of patching
`make_test_video.py`, `src/make_crush_video.py` is a social-force simulator
(Helbing & Molnár 1995; Helbing, Farkas & Vicsek 2000) with pushing
(impatience), body compression and sliding friction. Radius 0.20–0.25 m,
because non-overlapping disks of 0.25–0.35 m cannot pack to 4 /m². Inflow
7 /s and v_max 2.0 m/s were chosen from the validation criteria alone,
before the pipeline saw a clip. `src/validate_crush_sim.py` checks every
clip: 160/160 reach 6–7 /m² (densest 1 m²), zero contact force before the
event, at most 5.5 cm compression. Heads are rendered separately, so the
detector counts within 1–2 of the truth.

**Does pressure work when people push?** Same frozen settings, 80 dev clips:

| Signal | Old simulator | New simulator |
|---|---|---|
| Pressure AUC (measured) | 0.94 | 0.96 |
| Pressure-only accuracy | 53.8 % | 70.0 % |
| Pressure-only events caught | 7.5 % | **80.0 %** |
| Slowdown-only accuracy | 96.2 % | 100 % |
| Full system accuracy | 97.5 % | **72.5 %** |

Pressure becomes the first signal to fire (32 of 40 event clips; median 2.4 s
vs 5.0 s for slowdown) but also fires on calm twins next to the gate post,
where people jostle without touching. Full system CRITICAL-only: 93.8 %.
Held-out on the new simulator, run once: 82.5 % any alarm, 98.8 % CRITICAL.
Ground truth shows every signal separates perfectly (AUC 1.00), so the
remaining gap is in the decision rule, not the physics. Not tuned away.

**Perspective (`--homography`).** Tilted-camera copies of the 80 dev clips
(`src/make_tilted_view.py`). Calm speed far / near: single scale 0.94 / 1.48
m/s, homography 1.24 / 1.23 m/s (truth ~1.23). Accuracy 56.2 % → 77.5 %.

**Zone size.** 12 × 8 (1.5 m²): 100 %, but no zone could calibrate, so pressure
was effectively off and slowdown fell back to a fixed rule; median delay
7.7 s vs 2.4 s. Non-uniform gate strips (1–9 m²): 28.7 %, all first false
alarms in small 2.25 m² zones. Lesson: the pooled spread s assumes zones
fluctuate alike; zones must be similar in floor area and hold several people
when calm. `RiskEstimator.calibrate` now warns when no zone can calibrate.

**Regression.** After all v2 code changes the old simulator's 80 dev clips
score 97.5 % and all 80 per-zone logs are byte-identical to before.

**Next, on dev first:** stop pressure false alarms at gate posts (require
density above normal with pressure; longer calibration; pressure counts as
CRITICAL only when slowdown agrees); estimate the spread per zone size.

## Results log (dev split, deadline 10 s)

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
| 2a_detector | merged blobs counted, barriers excluded | 35.0 % | 60 % | 10 % | 301 | 1.4 / 6.9 s | 6 |
| 2b_velocity | flow over ⅓ s, m/s, vector variance | 12.5 % | 25 % | 0 % | 375 | 1.4 / 3.0 s | 0 |
| 2c_decision | RiskEstimator (seeds 0–19, tuned on) | 100 % (CI 91–100) | 100 % | 100 % | 0 | 4.0 / 6.4 s | 0 |
| 2c on seeds 20–39 | first look at unseen seeds | 90.0 % (CI 77–96) | 90 % | 90 % | 23 | 3.8 / 6.2 s | 0 |
| baseline80 | original code on the same 80 clips as 2d_final | 36.2 % (CI 27–47) | 57.5 % | 15 % | 254 | 2.7 / 8.5 s | 7 |
| **2d_final** | baselines from occupied frames; **80 clips, seeds 0–39** | **97.5 %** (CI 91–99) | 97.5 % | 97.5 % | 1.7 | 4.0 / 6.3 s | 0 |
| 2d, CRITICAL only | same run | 85.0 % (CI 76–91) | 70 % | 100 % | 0 | 6.2 / 9.8 s | 0 |

2a and 2b look worse than the baseline because the old thresholds were
built for the old (noisy) numbers; their effect shows in the AUC table, and
becomes accuracy only once the decision logic is fixed in 2c.

### Version 2 rows

| Tag | Clips | Accuracy | Sens. | Spec. | FA/h | Lat. med / P95 |
|---|---|---|---|---|---|---|
| **heldout** (old sim, test seeds, run once) | 80 | **96.2 %** (CI 90–99) | 95 % | 97.5 % | 6.5 | 4.0 / 7.7 s |
| regress_task5 (old sim, after v2 code) | 80 | 97.5 % | 97.5 % | 97.5 % | 1.7 | 4.0 / 6.3 s |
| crush full (6×4) | 80 | 72.5 % | 85 % | 60 % | 98 | 2.4 / 3.5 s |
| crush full, CRITICAL only | 80 | 93.8 % | 95 % | 92.5 % | 13 | 2.9 / 7.3 s |
| crush slowdown only | 80 | 100 % | 100 % | 100 % | 0 | 5.0 / 5.6 s |
| crush pressure only | 80 | 70.0 % | 80 % | 60 % | 98 | 2.4 / 2.9 s |
| crush 12×8 grid | 80 | 100 % | 100 % | 100 % | 0 | 7.7 / 9.3 s |
| crush gate strips | 80 | 28.7 % | 37.5 % | 20 % | 274 | 4.4 / 7.9 s |
| crush tilted, single scale | 80 | 56.2 % | 72.5 % | 40 % | 90 | 4.4 / 5.6 s |
| crush tilted, homography | 80 | 77.5 % | 82.5 % | 72.5 % | 45 | 3.1 / 5.2 s |
| **crush heldout** (run once) | 80 | 82.5 % (CI 73–89) | 87.5 % | 77.5 % | 65 | 2.5 / 4.2 s |
