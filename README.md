# Risk-Aware Edge–Cloud Framework for Crowd Crush Early Warning

> New here? Start with [`UNDERSTAND.md`](UNDERSTAND.md) — a plain-language
> walk through how the system works and what changed.

Course project, **BECE 355L Advanced Cloud Computing**, VIT Vellore.

Most crowd monitoring systems alarm on a head count. That is a weak signal: an
average over a whole camera view hides the small region where people are
actually being compressed, and a crowd of a given size can be safe or close to
failure depending on how it is moving.

This project computes **crowd pressure per zone** instead — local density
multiplied by the variance of pedestrian speed — and decides *where the
computation runs* based on the current risk level, not just on network latency.

---

## Why crowd pressure

Analysis of the 2006 Jamarat Bridge disaster found that neither density nor
velocity alone identified the critical moment; their product did. Stop-and-go
waves appeared well before the crush, so there is usable warning time if the
right quantity is measured.

```
rho[z]     = heads in zone z / ground area of zone z
Var(v)[z]  = variance of pedestrian speed in zone z
P[z]       = rho[z] * Var(v)[z]
```

- Dense, everyone moving at one speed = a queue. Safe.
- Sparse and chaotic = safe.
- Dense, some stopped while others move = being compressed. Dangerous.

A **second indicator** catches what pressure misses. If a jam goes completely
still, optical flow goes to zero, `Var(v)` collapses, and pressure alone reads
the crowd as SAFE — the most dangerous state there is. A zone is therefore
flagged `STALLED` when its speed drops below 0.7x its own normal speed while
it holds at least 4 people; a stall that lasts 3 s becomes `CRITICAL`.

---

## Quick start

```bash
pip install -r requirements.txt

# 1. synthetic video with a KNOWN bottleneck (frame 300) and standstill (frame 450)
python src/make_test_video.py --out data/test_crowd.mp4

# 2. run the pipeline on it
python src/crowd_risk.py --source data/test_crowd.mp4 --detector blob \
    --grid 6x4 --calib-frames 250 --auto-scale 0.45 \
    --event-frame 300 --annotate outputs/annotated.mp4
```

On that one video the first alarm (STALLED) comes 3.6 s after the gate
closes. **One video is not a result.** Measure on many paired clips, each
event clip matched with a no-event twin from the same seed:

```bash
python src/evaluate.py --split dev --clips 40 --tag mytest
```

| Version | Clips | Accuracy | False alarms / h | Median warning |
|---|---|---|---|---|
| original logic, dev | 80 | 36.2 % | 254 | 2.7 s |
| current, dev (tuned on) | 80 | 97.5 % (CI 91–99) | 1.7 | 4.0 s |
| **current, held-out, run once** | 80 | **96.2 %** (CI 90–99) | 6.5 | 4.0 s |
| current, physics simulator (pushing), dev | 80 | 72.5 % (CRITICAL only: 93.8 %) | 98 | 2.4 s |

All synthetic. On the physics simulator, where people push, crowd pressure
becomes the earliest warning but also false-alarms on harmless jostling at
the gate. Details: `docs/results_heldout.md`, `docs/ROADMAP.md` and the
illustrated report `docs/Improvement_Report_v2.pdf`.

```bash
# physics-based crush simulator (social force) and its own validation
python src/make_crush_video.py --out data/crush.mp4 --seed 3 --event-frame 450
python src/evaluate.py --sim crush --split dev --clips 40 --tag mytest
```

### On real video

```bash
python src/crowd_risk.py --source data/campus.mp4 --detector yolo \
    --weights yolo11n.pt --imgsz 1280 --conf 0.15 \
    --grid 4x3 --calib-frames 200 --auto-scale 0.45 \
    --annotate outputs/campus_out.mp4
```

`--imgsz 1280` matters. At the 640 default, people in an overhead view shrink to
~13 px and YOLO misses most of them (17 of ~55 detected in our footage).

### On a live ESP32-CAM stream

```bash
python src/crowd_risk.py --source http://<CAM-IP>:81/stream --detector yolo \
    --weights yolo11n.pt --imgsz 1280 --conf 0.15 \
    --grid 4x3 --calib-frames 400 --auto-scale 0.45 \
    --max-frames 600 --annotate outputs/live.mp4
```

See `docs/ESP32_CAM_SETUP.md`.

### Your own video, in one command

```bash
python src/analyse_video.py data/real/myclip.mp4                       # fixed camera
python src/analyse_video.py tv.mp4 --camera moving --crowd packed      # panning, packed
python src/evaluate.py --own data/own                                  # your recorded pos_/neg_ pairs
python src/eval_trajectories.py run.txt --fps 16 --unit cm --calib-s 10   # experiment trajectories
```

`--camera moving` removes pan and zoom before measuring motion;
`--crowd packed` detects on enlarged tiles. Step-by-step guide, AI-video
prompts and a safe recording protocol: `docs/HOW_TO_USE_REAL_VIDEO.md`.
Which paper each part follows: `docs/PAPER_MAPPING.md`.

---

## Repository layout

```
src/
  crowd_risk.py        detection + optical flow + per-zone pressure + MQTT
  analyse_video.py     any video in one command: trim, crop, mask, 15 fps, report
  eval_trajectories.py the risk logic on measured trajectories (id frame x y)
  aws_iot.py           AWS IoT Core publisher (--aws-iot)
  make_test_video.py   synthetic crowd with known ground-truth events
  make_crush_video.py  social-force crowd with pushing and body contact
  validate_crush_sim.py checks the simulator against its own ground truth
  make_tilted_view.py  tilted-camera copy of a clip, to test --homography
  evaluate.py          paired event / no-event clips, scored -> accuracy
  separability.py      is there a signal at all? (AUC, before tuning)
  compare_versions.py  original vs current pipeline, side by side, on any video
tests/                 unit tests:  python -m pytest tests -q
docs/
  HOW_TO_USE_REAL_VIDEO.md   real / AI / recorded video, trajectories, what to claim
  PAPER_MAPPING.md     which reference each part follows, claims to correct
  ESP32_CAM_SETUP.md   camera node setup (hardware task)
  TEAM_GUIDE_Pi_and_AWS.pdf   who does what: Raspberry Pi, IoT Core, DynamoDB, S3, EC2
  AWS_IOT_SETUP.md     AWS IoT Core setup + first test (cloud task)
  PROGRESS_NOTE.md     what has been done, for the report
  ROADMAP.md           what accuracy means, and the tasks to raise it
  results_heldout.md   the held-out number, run once
  Improvement_Report_Combined.pdf   Stage 1 report (unchanged) + Stage 2, 32 pages
  Improvement_Report_v2.pdf   the same material as one integrated 30-page edition
  report/              scripts that build the report
data/                  input videos (gitignored)
outputs/               annotated videos (gitignored)
runs_csv/              auto-numbered per-run logs (gitignored)
```

Every run writes `runs_csv/run_001.csv`, `run_002.csv`, ... plus a matching
`run_00N_settings.txt` recording the exact command, so any number in the report
can be traced back to the run that produced it.

---

## Design decisions worth knowing

**Per-zone thresholds.** A single global threshold was tried first and failed —
it either missed the bottleneck or flooded on noise, because a gate always
carries more pressure than open concourse. Each zone is now calibrated against
its own baseline from the first `--calib-frames` of ordinary traffic.

**Smoothing and persistence, in seconds.** Raw per-frame values are mostly
noise. Pressure is smoothed over `--tau-p` seconds, zone speed over `--tau-v`,
and a condition must hold for `--persist-s` seconds before a zone escalates.
Seconds, not frames, so the Pi at 6 fps and a laptop at 15 fps behave alike.

**Velocity over a third of a second, not one frame.** Frame-to-frame motion is
a pixel or two — the same size as pixel rounding and compression noise, which
then dominated the velocity variance. Measuring over `--flow-dt 0.33` s raised
the pressure signal's separability (AUC, event vs calm) from 0.53 to 0.96.

**Flow is sampled at detected people, not over all pixels.** Crowd pressure is
defined over *pedestrian* velocities. Averaging every pixel in a zone lets empty
floor, shadows and reflections dominate. Switching to per-detection sampling cut
detection latency from 7.0 s to 1.1 s on the same video. Use `--flow-at pixels`
to reproduce the old behaviour for the ablation table.

**Alerting sits outside the offload branch.** Whatever the scheduler decides,
the alert is computed on the device. Losing the network reduces prediction
quality but never removes the warning — which matters because in a dense crowd
the network is loaded by the crowd itself.

---

## Known limitations

- `--px-per-m` / `--auto-scale` is a single scalar and does not correct for
  perspective. For a tilted camera use `--homography` with four floor points
  measured on site (tested on synthetic tilt only).
- `--auto-scale` assumes 0.45 m shoulder width.
- Stock COCO YOLO detects whole bodies, which are occluded above roughly
  4 people/m². A head-detection model is needed for genuinely packed crowds.
- Accuracy is measured on synthetic scenes only, and the synthetic crowd
  peaks around 0.5 people/m² with people allowed to overlap. Not yet a
  claim about real crowds. See `docs/ROADMAP.md`.
- On the synthetic benchmark the accuracy comes from the flow-breakdown
  indicator (96.2 % on its own); pressure alone catches 3 of 40 events.
  The synthetic crowd never pushes, so it cannot test pressure fairly yet.

---

## Roadmap

- [x] Per-zone crowd pressure pipeline
- [x] Synthetic test video with ground truth
- [x] Flow-breakdown (STALLED) second indicator
- [x] YOLO on real footage, resolution issue diagnosed
- [x] Auto scale estimation
- [x] MQTT publishing to a local broker
- [ ] **ESP32-CAM live stream** ← camera task
- [ ] AWS IoT Core instead of the local broker
- [x] Homography calibration (`--homography`)
- [x] Evaluation harness, held-out test run once (96.2 %)
- [x] Physics-based crush simulator (social force) with validation
- [x] Zone-size study (finer and non-uniform grids)
- [ ] CNN-LSTM risk forecaster
- [ ] Operator dashboard
- [ ] **Evaluation under injected packet loss** ← the key experiment

---

## Team

Aswin Menon · Dev A · Febin A S · Sooryanarayanan V P
Guide: Dr. Sujatha Rajkumar, School of Electronics Engineering, VIT Vellore
