# Understand what we did

A plain-language walk through the changes made on 13 Oct 2026: what was
wrong, why it was wrong, what we changed, and how we knew the change worked.
Read it top to bottom once; after that, use the glossary and the viva
questions at the end.

---

## 1. The story in one paragraph

The system watches a crowd through a camera, splits the view into zones, and
raises an alarm when a zone looks like it is turning into a crush. The
original version had never been tested properly: its good numbers came from a
single video. When we tested it on 40 videos — half with a real bottleneck,
half where nothing happens — it was right only **37.5 %** of the time and
raised alarms on 18 of the 20 calm videos. We found out *why* (mostly the
measurements were noisy, not the idea), fixed it step by step, and it is now
right on **97.5 %** of 80 test videos with almost no false alarms. We also
found something important for the report: almost all of that comes from
detecting that people have **slowed down**, not from crowd pressure.

---

## 2. How the pipeline works

```
 video frame
     │
     ├──► detect people ───────────► count per zone ──► density ρ (people/m²)
     │
     └──► optical flow (motion) ──► velocity of each person (m/s)
                                         │
                                         ├──► zone speed           ──► SLOWDOWN indicator
                                         └──► spread of velocities ──► PRESSURE = ρ × Var(v)
                                                                           │
   first ~17 s: learn what "normal" looks like for each zone  ◄────────────┘
   after that : compare every zone with its own normal  ──►  SAFE / WARNING / STALLED / CRITICAL
```

| State | Meaning | Triggered by |
|---|---|---|
| SAFE | nothing unusual | — |
| WARNING | people in this zone disagree about speed/direction much more than usual | pressure |
| STALLED | this zone has slowed down to < 70 % of its normal speed, with people in it | slowdown |
| CRITICAL | very high pressure, or STALLED for 3 s without a break | either |

**Why two indicators?** Pressure = density × velocity spread. If a jam goes
completely still, every velocity is 0, the spread is 0, so pressure says
"safe" — exactly wrong. The slowdown indicator covers that case.

---

## 3. What "accuracy" means here

Accuracy is meaningless until you say what counts as right. A system that
never alarms is "100 % accurate" on calm video. So we score **whole clips**:

| Clip | System's first alarm | Counts as |
|---|---|---|
| gate closes at time T | before T | ✗ false alarm |
| gate closes at time T | between T and T + 10 s | ✓ caught |
| gate closes at time T | after T + 10 s, or never | ✗ missed |
| nothing happens | any alarm | ✗ false alarm |
| nothing happens | no alarm | ✓ correct |

**accuracy = correct clips ÷ all clips.** Half the clips have an event and
half don't, so "always alarm" and "never alarm" both score exactly 50 %.

Three ideas that make the number trustworthy:

- **10-second deadline.** In the synthetic scene people are fully stuck 10 s
  after the gate closes. An alarm after that is not a *warning*.
- **Paired clips.** Each event clip has a "twin" made from the same random
  seed: the same people walking the same way, but the gate never closes. If
  both alarm at the same moment, the alarm was noise, not the event (we call
  that a *lucky hit*).
- **Dev vs test seeds.** We tune on "dev" clips (seeds 0, 1, 2 …). The "test"
  clips (seeds 1000+) are run **once** at the very end. If you tune on the
  clips you report, you are measuring how well you memorised them.

Tool: `src/evaluate.py` makes the clips, runs the pipeline on each, and scores
them.

---

## 4. What we changed, step by step

Each step follows the same pattern: **symptom → cause → fix → evidence.**

### Step 1 — Build a fair test (the harness)

- **Symptom.** The README said "first WARNING 1.1 s after the event, zero
  false alarms". Re-running gave 4.1 s, and calm videos raised alarms.
- **Cause.** One video is not a result. Any method can look good on one clip.
- **Fix.** `src/evaluate.py`: 20 event clips + 20 twins, scored as above.
- **Evidence.** Baseline: **37.5 %**, 291 false alarms per hour of calm video.

### Step 2 — Ask "is there any signal?" before tuning

- **Symptom.** You could change thresholds forever and never fix it.
- **Cause.** If the event and the calm footage *look the same in the
  numbers*, no threshold can separate them.
- **Fix.** `src/separability.py` compares the 10 s after the gate closes with
  the same 10 s in the twin and gives an **AUC** score: 0.5 = they look the
  same, 1.0 = always distinguishable.
- **Evidence.** Pressure AUC was **0.51** — no signal at all. So the problem
  was the *measurements*, not the thresholds. That changed the plan.

### Step 3 — Fix the people detector (2a)

- **Symptom.** In the jam the real number of people went 45 → 181, but the
  detector kept reporting ~40. Density did not rise when it should.
- **Cause.** When people stand close, their dots merge into one big blob.
  Blobs bigger than 400 px² were thrown away as "not a person". Also the gate
  barriers are dark, so each barrier was counted as ~27 people.
- **Fix.** A big blob now counts as *(its area ÷ one person's area)* people,
  and is split into that many centres (k-means). The brightness cut-off was
  moved so the grey barriers are ignored.
- **Evidence.** Calm-scene detection 89 % → 98–100 % of people. The jam count
  now rises (44 → 85). It doesn't reach 181 because the generator lets people
  stand *on top of each other* (124 of 181 overlap), which no camera can count.

### Step 4 — Measure velocity properly (2b)

- **Symptom.** The spread of speeds in calm footage was ~60 % bigger than the
  truth.
- **Cause.** Between two consecutive frames a person moves only ~2 pixels.
  Positions are rounded to whole pixels, so someone moving 2.2 px looks like
  2, 3, 2, 3 … That rounding noise was *bigger than the real differences*
  between people. Real cameras have the same issue (sensor noise, video
  compression).
- **Fix.** Compare frames **⅓ second apart** instead of 1 frame apart. People
  move ~10× further, the rounding error stays the same size, so it becomes
  small. Also: speeds in metres per second (not pixels), and the spread
  uses the full velocity *vector* (direction too), as in Helbing's formula.
- **Evidence.** Measured walking speed 1.33 m/s vs 1.35 true. Pressure AUC
  0.51 → **0.95**: the signal now exists.

### Step 5 — Rewrite the decision rules (2c)

- **Symptom.** With good measurements, the old rule still alarmed everywhere.
- **Cause.** The old rule was "alarm at 1.6 × the zone's 90th percentile
  during the first ~13 s". That's estimated from too little data, and a
  zone's normal level naturally drifts 2–3× within a minute.
- **Fix (in `RiskEstimator` in `src/crowd_risk.py`).**
  - Pressure: compared on a **log scale** with the zone's own median, in
    units of a *typical fluctuation* measured across **all** zones together.
    WARNING only at 6 typical fluctuations above normal.
  - Slowdown: zone speed, smoothed over 2 s, below 0.7 × the zone's normal
    speed, with ≥ 4 people in the zone.
  - Everything in **seconds**, not frames, so a 6 fps Raspberry Pi and a
    15 fps laptop behave the same.
  - We tried ideas on saved logs first (seconds per try instead of minutes).
- **Evidence.** 100 % on the 40 clips we tuned on, but **90 %** on 40 new ones.
  That drop is normal and is exactly why we keep test clips aside.

### Step 6 — Only learn "normal" from frames you can measure (2d)

- **Symptom.** On a new seed, one zone alarmed the moment calibration ended,
  in both the event clip and its twin.
- **Cause.** That zone was nearly empty during calibration. With fewer than 3
  people you can't measure a spread, so it was recorded as 0, and the zone
  learned "normal pressure ≈ 0". Ordinary traffic later looked extreme.
- **Fix.** Learn each zone's normal values only from frames where it had ≥ 4
  people; zones that never did borrow the typical value of the scene.
- **Evidence.** **97.5 %** on 80 dev clips, 1.7 false alarms per hour.
  `tests/test_risk.py` reproduces this exact bug so it can't come back.

---

## 5. Results

| | Before | After |
|---|---|---|
| Accuracy (dev clips) | 37.5 % (40 clips) | **97.5 %** (80 clips, 95 % range 91–99 %) |
| Calm clips with no alarm | 10 % | 97.5 % |
| Events caught within 10 s | 65 % | 97.5 % |
| False alarms per hour of calm video | 291 | 1.7 |
| Median time from event to first alarm | 1.7 s* | 4.0 s |

\*The old number looks faster, but 5 of its 13 "catches" were lucky hits —
the twin with no event alarmed at the same moment.

### Which part does the work? (the ablation)

An *ablation* switches one part off to see what it contributed.

| Version | Accuracy | Events caught |
|---|---|---|
| everything | 97.5 % | 97.5 % |
| slowdown only | 96.2 % | 95 % |
| pressure only | 53.8 % | 7.5 % |

**Honest reading:** in this synthetic scene, the slowdown indicator does
almost everything. Pressure never false-alarms but catches very few events.
The likely reason is that the simulated people only slow down and stop —
they never *push* each other, so the turbulence that pressure measures never
happens. This agrees with Helbing's own finding that the flow breaking down
comes *before* the pressure rise. For the report: keep both indicators,
present slowdown as the early warning, and don't claim pressure alone is the
better alarm until a scene with pushing tests it.

---

## 6. See the change on a video

`src/compare_versions.py` runs the **original code** and **this version** on
the same video and puts them side by side.

```bash
# get this version
git fetch origin
git checkout claude/wizardly-maxwell-o9qs0u
pip install -r requirements.txt

# your own footage (needs yolo11n.pt in the folder, as before)
python src/compare_versions.py --source data/campus.mp4 --preset real

# synthetic clip with a known event at frame 300
python src/make_test_video.py --out data/test_crowd.mp4
python src/compare_versions.py --source data/test_crowd.mp4 --preset synthetic --event-frame 300
```

Results go to `outputs/compare/<video name>/`:

| File | What it shows |
|---|---|
| `side_by_side.mp4` | left = before, right = after, frame for frame |
| `timeline.png` | the overall state over time for both versions |
| `summary.txt` | first alarm, % of time in alarm, number of separate alarms |

**Reading the AFTER video.** Each zone shows `n=` (people detected) and `v=`
(smoothed speed, m/s). Normal walking is ~1.3 m/s. A coloured zone has a
named state; the bar at the bottom is the worst zone. Watch the zones next
to the gate: their `v` drops to 0.6–0.8 m/s while the rest stay at 1.3 —
that drop is what raises STALLED.

**What to expect on your campus footage.** Density there is ~0.15 people/m²,
far below crush level, so the right answer is "no alarms". Note: the first
200 frames are calibration (grey), so a short clip leaves little time to
watch. If the new version stays green where the old one flickered, that is
the improvement. If it alarms, look at that zone's `n` and `v` in the video —
it tells you why.

---

## 7. Glossary

| Term | Plain meaning |
|---|---|
| **Optical flow** | For each pixel, how far it moved between two images. We use OpenCV's Farneback method. |
| **Density ρ** | people in a zone ÷ the zone's floor area (m²). Crush risk starts around 4–5 /m². |
| **Variance, Var(v)** | how much people's velocities disagree. All walking alike → small; some stopped, some moving → large. |
| **Crowd pressure** | ρ × Var(v). High when it's crowded **and** people disagree about how to move. |
| **Smoothing (EMA, τ)** | a running average that forgets old values over τ seconds. Removes flicker. |
| **Median / MAD** | the middle value / the typical distance from it. Like mean and standard deviation, but not fooled by a few extreme values. |
| **Log scale** | compares by ratios (2× bigger) instead of differences. Suits pressure, which is a product of two noisy numbers. |
| **Persistence** | a condition must hold for 1 s before the state changes, so one noisy frame can't raise an alarm. |
| **Calibration** | the first ~17 s, where each zone learns its own "normal". |
| **AUC** | chance that a random event window scores higher than a random calm one. 0.5 = no signal, 1.0 = perfect. |
| **Sensitivity** | of the real events, how many we caught. |
| **Specificity** | of the calm clips, how many stayed quiet. |
| **Confidence interval (CI)** | the range the true accuracy probably lies in. With 80 clips, "97.5 %" really means "somewhere around 91–99 %". |
| **Ablation** | switch one part off and re-measure, to see what that part contributes. |
| **Overfitting / selection bias** | settings tuned on some clips look better on those clips than on new ones (100 % → 90 % here). |
| **Dev / test split** | tune on dev; run test once at the end; report test. |

---

## 8. Questions you may be asked in the viva

**Q: What is your accuracy?** On synthetic clips with a known bottleneck,
97.5 % of 80 development clips (95 % CI 91–99 %), defined as clip-level:
alarm within 10 s of the event, or no alarm when nothing happens. Not yet a
claim about real crowds.

**Q: Why not mAP?** mAP scores a detector's boxes. We are scoring *warnings*:
did the alarm come in time, and did it stay quiet otherwise.

**Q: Why synthetic video?** Real pre-crush footage with a known start time
barely exists. Synthetic video gives exact ground truth. The limitation is
realism, which we state.

**Q: Which indicator matters more?** On our benchmark, slowdown (96.2 % on
its own) — consistent with Helbing, who found flow breakdown before the
pressure rise. Pressure alone is precise but catches few events here,
because simulated people don't push.

**Q: How did you avoid fooling yourselves?** Paired no-event twins, a lucky-
hit check, dev/test separation, and checking for a signal (AUC) before
tuning. We also report that tuned clips scored 100 % and unseen ones 90 %.

**Q: Why per-zone thresholds?** A gate always looks busier than open floor.
One global number either misses the gate or alarms on it all day.

**Q: What happens when the network fails?** The alarm is computed on the
device; the network only carries the results out. (The packet-loss
experiment that demonstrates this is still to do.)

---

## 9. Limitations to state honestly

- Tested on synthetic scenes only; the crowd peaks around 0.5 people/m² and
  simulated people can overlap and never push.
- The 97.5 % is a development number; the held-out test split has not been run.
- Person detection on real footage is whole-body YOLO, not head detection;
  no perspective correction yet.
- Pressure contributes little on this benchmark (see the ablation).

---

## 10. Where things are

| File | What it does |
|---|---|
| `src/crowd_risk.py` | the pipeline; `RiskEstimator` holds the decision rules |
| `src/make_test_video.py` | synthetic crowd with a known event (`--no-event` for a twin) |
| `src/evaluate.py` | paired clips → accuracy, false alarms/hour, latency |
| `src/separability.py` | "is there a signal?" (AUC) before tuning |
| `src/compare_versions.py` | before vs after on any video |
| `tests/test_risk.py` | unit tests: `python -m pytest tests -q` |
| `docs/ROADMAP.md` | the detailed log of every step and number |
| `docs/Improvement_Report.pdf` | the illustrated report for the teacher |
| `src/make_crush_video.py` | social-force simulator with pushing (v2) |
| `src/validate_crush_sim.py` | checks the simulator against its own ground truth |
| `src/make_tilted_view.py` | tilted-camera copy of a clip, to test `--homography` |
| `docs/results_heldout.md` | the held-out number, run once |
| `docs/Improvement_Report_Combined.pdf` | the Stage 1 report unchanged, plus Stage 2 from page 17 |
| `docs/Improvement_Report_v2.pdf` | version 2 of the report, with every equation |

---

## 11. Version 2, in plain words

### The held-out number (the one to quote)

We ran 80 clips the system had **never seen** (seeds 1000–1039), **once**,
with every setting frozen: **96.2 %** (likely range 90–99 %). That is 1.3
points below the 97.5 % on the clips we tuned with, which is the normal
"tuned numbers are a bit optimistic" gap. Details: `docs/results_heldout.md`.

### A simulator where people really push

- **Symptom.** Pressure caught only 7.5 % of events.
- **Cause.** In the old simulator people stop and stand on top of each
  other. Nobody pushes, so there is no turbulence for pressure to measure.
- **Fix.** `src/make_crush_video.py` uses the **social-force model**: each
  person is a body pulled towards the exit, kept apart from strangers, and
  — when touching — pushed back (compression) and shoved sideways
  (friction). People who are stuck push harder ("impatience").
- **A physics surprise.** Bodies that cannot overlap can only pack to
  0.907 / (π r²) per m². With the textbook radius 0.3 m that is 3.2 /m², so
  a crush (4–6 /m²) is impossible. We use 0.20–0.25 m (shoulders 40–50 cm).
- **Evidence.** All 160 clips reach 6–7 /m² in the densest square metre,
  with zero contact before the gate narrows and at most 5.5 cm of body
  compression (`outputs/sim_validation.png`).

### So, does pressure work when people push?

| | Old simulator | New simulator |
|---|---|---|
| Pressure alone catches | 7.5 % of events | **80 %** of events |
| Fastest warning | slowdown | **pressure** (2.4 s vs 5.0 s) |
| Full system accuracy | 97.5 % | **72.5 %** |

**Yes, but.** Pressure becomes the earliest warning, as Helbing found. It
also fires on calm clips where people squeeze past the gate post without
touching — pressure alone cannot tell *jostling* from *crushing*. We did
not tune that away; it is the next thing to fix (on dev clips first).

### Perspective correction (homography)

A tilted camera makes far people look small and slow. With one
"pixels per metre" number, calm walkers read 0.94 m/s far away and 1.48 m/s
close up. With `--homography` (four floor points measured on site) both
read about 1.24 m/s, and accuracy on tilted clips rises from 56 % to 78 %.

### Smaller zones

Smaller zones did **not** make warnings faster. 1.5 m² zones were too
empty to learn "normal" from (the code now warns when that happens), and
mixing small and large zones caused false alarms, because small zones
naturally fluctuate more. Rule of thumb: every zone should hold several
people even when the crowd is calm.

