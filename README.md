# Early Warning of Crowd Crush from Video

Course project, **BECE 355L Advanced Cloud Computing**, VIT Vellore
(guide: Dr. Sujatha Rajkumar).

A crowd crush starts in a small area, a few square metres at a gate or exit,
where people are packed together and stop moving while others behind keep
pushing. A head count over the whole camera view hides that spot. This
system splits the view into **zones** and, for each zone, measures **how
tightly people are packed** and **how they move**, then raises a per-zone
warning. It runs on the computer next to the camera, so the warning does
not depend on the network.

Project report: [`docs/Early_Warning_Crowd_Crush.pdf`](docs/Early_Warning_Crowd_Crush.pdf)

---

## How it works

```
frame ─► detect people (YOLO11n) ─► people per zone ─► density ρ
      └► optical flow (Farneback, ⅓ s) ─► velocity of each person (m/s)
                                         ─► speed, velocity variance Var(v)
per zone:  pressure  P = ρ · Var(v)          (Helbing et al. 2007)
           slowdown  speed vs the zone's own normal speed
           ─► SAFE / WARNING / STALLED / CRITICAL
```

| Quantity | Formula | Unit |
|---|---|---|
| Density | ρ = people in zone / zone area | people/m² |
| Velocity of a person | displacement over ⅓ s, pixels → metres | m/s |
| Velocity variance | Var(v) = Var(vx) + Var(vy) over the people in the zone | m²/s² |
| Crowd pressure | P = ρ · Var(v) | 1/s² |

**Why two signals.** Dense and everyone moving at one speed is a queue
(safe); dense with some people stopped and others pushing is dangerous, and
that is what pressure measures. But a jam that freezes completely has zero
velocity variance, so pressure alone would call it safe. The second signal,
**flow breakdown (STALLED)**, catches a zone that suddenly moves much slower
than its own normal while it still holds people.

**Each zone is judged against itself.** A gate always has more pressure
than open floor, so a single threshold either misses the gate or floods with
false alarms. During the first calm seconds of a video each zone learns its
normal pressure and speed; afterwards:

| State | Rule (must hold for 1 s) |
|---|---|
| WARNING | pressure far above the zone's normal (robust z-score ≥ 6, log scale) |
| STALLED | speed < 0.7 × the zone's normal speed, with ≥ 4 people |
| CRITICAL | pressure z-score ≥ 8, or STALLED for 3 s |

Values are smoothed (exponential moving averages, 0.5 s for pressure, 2 s
for speed) before the rules are applied.

---

## Results

All accuracy numbers are on **simulated** crowds, where the true moment of
danger is known. Every test uses pairs: a clip where a gate narrows at a
random time, and its **calm twin** with the same crowd where nothing happens.
A clip is correct if the alarm comes within 10 s of the gate narrowing, or
if the calm twin stays silent. Settings were tuned on development clips and
checked **once** on unseen clips.

| Test | Result |
|---|---|
| Simple simulator, 80 development clips | 36.2 % → **97.5 %** after the improvements; false alarms 254 → 1.7 per hour |
| Simple simulator, 80 unseen clips (run once) | **96.2 %** (95 % CI 90–99 %), median alarm 4.0 s after the event — [`docs/results_heldout.md`](docs/results_heldout.md) |
| Physics simulator with pushing (social force) | 93.8 % development / 98.8 % unseen, using the CRITICAL level |
| Tilted camera | 56.2 % → 77.5 % with ground-plane correction (homography) |
| Panning camera, 20 clips | 0 % → 45 % with camera-motion correction (same clips, steady camera: 40 %) |

**On real data** (no accuracy claimed for real crowds):

| Data | Result |
|---|---|
| Real people: 9 Jülich corridor experiments (measured trajectories) | 3 of 3 runs with a narrowed exit (real jams) raised an alarm; 0 of 6 free-flowing runs did — [`docs/results_real_trajectories.md`](docs/results_real_trajectories.md) |
| Real crowd photos: 88 Open Images photos, 1780 labelled heads | YOLO11n finds 78.8 % of people in one pass — [`docs/results_detectors/`](docs/results_detectors/) |
| Simulator vs real people vs real video, same measurements | [`docs/analysis_sim_vs_real.md`](docs/analysis_sim_vs_real.md) |

---

## Quick start

```bash
pip install -r requirements.txt

# any video, one command (writes outputs/analysed/<name>_analysed.mp4, a summary and a CSV)
python src/analyse_video.py data/real/myvideo.mp4
python src/analyse_video.py data/real/myvideo.mp4 --camera moving --crowd packed

# simulated test video with a known event, analysed directly
python src/make_crush_video.py --out data/crush.mp4 --seed 3 --event-frame 450
python src/crowd_risk.py --source data/crush.mp4 --detector blob --grid 6x4 \
    --calib-frames 250 --px-per-m 60 --event-frame 450 --annotate outputs/crush.mp4

# fair paired evaluation (development seeds; unseen seeds are run once)
python src/evaluate.py --split dev --clips 40 --tag mytest
python src/evaluate.py --sim crush --split dev --clips 40 --tag mytest

# unit tests
python -m pytest tests -q
```

Step-by-step guide for real videos (options, overlays, recording your own
test): [`docs/HOW_TO_USE_REAL_VIDEO.md`](docs/HOW_TO_USE_REAL_VIDEO.md).
Live camera: [`docs/ESP32_CAM_SETUP.md`](docs/ESP32_CAM_SETUP.md).

Each run writes a CSV with one row per zone per frame:
`frame, t_s, zone, count, rho, mean_speed, var_speed, pressure, state`.

---

## Repository layout

```
src/
  crowd_risk.py          the system: detection, optical flow, zones, pressure, states, annotated video, CSV, MQTT
  analyse_video.py       any video in one command: cut, crop, mask logos, resample, analyse, summary
  make_test_video.py     simple crowd simulator with a known event
  make_crush_video.py    physics (social-force) crowd simulator with pushing
  validate_crush_sim.py  checks the physics simulator against its own ground truth
  make_tilted_view.py    tilted-camera copy of a clip, to test the homography
  evaluate.py            paired danger / calm evaluation -> accuracy, false alarms/h, latency
  separability.py        is there a usable signal at all? (AUC)
  compare_versions.py    original vs current pipeline on the same video
  eval_trajectories.py   the decision logic on measured trajectories (Jülich format)
  eval_detectors.py      detector count / recall / precision on photos with labelled heads
scripts/                 figure scripts for the analysis pages
tests/                   unit tests
docs/                    project report, results pages, guides, references, figures
data/, outputs/          videos and results (not in git)
```

---

## Limitations

- Accuracy is measured on simulated crowds only; nothing is claimed for
  real crowds.
- Person detection uses the stock YOLO11n model (whole bodies). It
  undercounts very dense crowds and works poorly on cameras looking
  straight down.
- Each zone learns "normal" from the start of the video, so a video that
  starts already crowded cannot be judged correctly.
- The scale comes from an assumed 0.45 m shoulder width, or from a
  4-point homography (tested on a synthetic tilt only).
- On real broadcast video the measurements are much noisier than in the
  simulator.

## Future work

- Head detection for very dense crowds and top-down cameras.
- Learning "normal" from a separate calm recording of the same camera.
- Cloud side: sending zone results to AWS IoT Core, storage and a dashboard.
- Risk-aware edge–cloud offloading of the heavy computation.
- A CNN-LSTM forecaster trained on the logged zone data.
- Tests on recorded real videos with known event times.

## References

Main: Helbing, Johansson and Al-Abideen (2007), crowd pressure; Helbing and
Molnár (1995) and Helbing, Farkas and Vicsek (2000), social-force model.
Full list: [`docs/REFERENCES.md`](docs/REFERENCES.md).
