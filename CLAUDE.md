# CLAUDE.md — project context

Read this first. It is the full state of the project as of 7 Oct 2026.

---

## What this is

**A Risk-Aware Edge–Cloud Framework for Early Warning of Crowd Crush**
Course project, BECE 355L Advanced Cloud Computing, VIT Vellore.
Guide: Dr. Sujatha Rajkumar.

Originally an adaptive edge–cloud offloading scheduler. Retargeted to
stampede early warning on the teacher's instruction; the scheduler was kept
as the systems contribution rather than discarded.

**My role (Aswin):** detection, risk-estimation pipeline, MQTT, AWS IoT Core.
Other teammates: ESP32-CAM camera node, the IEEE report, hardware.

---

## The two novelty claims

**1. Measure the physics, not the population.**

```
rho[z]     = heads in zone / ground area of zone (m^2)
Var(v)[z]  = variance of pedestrian speed in that zone
P[z]       = rho[z] * Var(v)[z]
```

Dense + all moving at one speed = queue, safe. Dense + some stopped while
others move = being compressed, dangerous. Variance measures *disagreement*
in speed, not speed. From Helbing's 2006 Jamarat Bridge analysis: neither
density nor velocity alone marked the critical moment, their product did.

**2. Risk-aware offloading.**

```
offload only if:  R = SAFE  and  u < U_max  and  theta < theta_max  and  B > B_min
```

Inverts the usual rule. Conventional schedulers offload when the device is
loaded; this one offloads while the crowd is calm and pulls work back as
risk rises, because rising risk shrinks the alert deadline. Alert generation
sits OUTSIDE the offload branch, so losing the network degrades prediction
but never removes the warning.

---

## What is built and working

`src/crowd_risk.py` — the whole pipeline. Per frame:
detect people → dense optical flow → per-zone density, speed variance,
pressure → SAFE / WARNING / CRITICAL / STALLED → publish metadata over MQTT.

`src/make_test_video.py` — synthetic crowd with known ground truth:
gate closes at frame 300 (20.0 s), full standstill at frame 450 (30.0 s).

Working: pipeline, synthetic test video, STALLED indicator, YOLO on real
footage, auto scale estimation, MQTT to a local Mosquitto broker,
auto-numbered run logs, GitHub repo with the team onboarded.

---

## Measured results so far

**Synthetic video** (ground truth: disturbance at 20.0 s):

| Alarm | Time | Detection latency |
|---|---|---|
| WARNING | 21.0 s | 1.1 s |
| CRITICAL | 27.1 s | 7.1 s |
| STALLED | 23.5 s | — |

False alarms before the event: **0**

**Superseded (13 Oct 2026).** The single-video numbers above do not
reproduce, and one video is not a result. `src/evaluate.py` scores paired
event / no-event clips; see `docs/ROADMAP.md` for definitions and history.

| Version | Dev clips | Accuracy | FA/h | Median / P95 warning |
|---|---|---|---|---|
| original logic | 40 | 37.5 % | 291 | 1.7 / 7.7 s |
| after Task 2 | 80 | **97.5 %** (CI 91–99) | 1.7 | 4.0 / 6.3 s |

Task 2 changed: blob detector counts merged blobs; velocity over 1/3 s in
m/s as a vector; `RiskEstimator` (log-space per-zone pressure z, slowdown
indicator, times in seconds, baselines only from frames with >= 4 people).
Ablation: slowdown alone 96.2 %, pressure alone 53.8 % (catches 3 of 40
events). The synthetic crowd never pushes, so it cannot test pressure fairly;
Task 3 adds that. Do not claim pressure is the better alarm until then.
Test split (seeds 1000+) not yet run: do not run it before Task 3.

**Real footage** (overhead concourse, 341 frames, 1280x720):
- Scale: median person 35.9 px / 0.45 m = **79.9 px/m**
- Frame covers **16.0 x 9.0 m**; one zone = **12.0 m^2**
- Alarms raised: **zero** — correct, density ~0.15 people/m^2 vs crush at 4–5
- Speed: **6.2 fps** at 1280 px on laptop CPU (3.8 fps in an earlier run)

**Detection vs input resolution:**
- 640 px input (person ~18 px) → 17 of ~55 detected, ~30%
- 1280 px input (person ~36 px) → near-complete

---

## Design decisions, and why

**Per-zone thresholds.** A global threshold was tried first and failed — it
either missed the bottleneck or flooded on noise, because a gate always
carries more pressure than open concourse. Each zone now calibrates against
its own baseline from the first `--calib-frames` of ordinary traffic.

**EMA smoothing + persistence filter.** Raw per-frame pressure is mostly
optical-flow noise. Without these the first test raised a false alarm at
13.5 s, before the disturbance began.

**Flow sampled at detections, not over all pixels.** Crowd pressure is
defined over *pedestrian* velocities. Averaging every pixel lets empty floor
and reflections dominate. The switch cut detection latency from 7.0 s to
1.1 s on the same video. `--flow-at pixels` reproduces the old behaviour for
the ablation table.

**Two indicators, not one.** Found a flaw in the metric: if a jam goes
completely still, optical flow → 0, so Var(v) → 0, so P → 0, and pressure
alone calls it SAFE — the most dangerous state possible. Added flow
breakdown (STALLED): speed below 0.6x its own baseline while density rises
above 1.1x. Helbing found flow breakdown appeared 30+ min before the 2006
crush, earlier than the pressure rise at ~10 min.

---

## Known limitations — state these honestly, do not paper over them

- **Not head detection.** Using stock `yolo11n.pt`, COCO class 0 = person,
  whole-body boxes. The block diagram says "YOLO Head Detection" — that is
  the plan, not what runs. Head detection is needed only above ~4 people/m^2.
- **No perspective correction.** `--px-per-m` / `--auto-scale` is a single
  scalar. Far zones cover more ground than the uniform grid assumes. Needs a
  homography from four known ground points.
- **`--auto-scale` assumes 0.45 m shoulder width.**
- **Pixels-per-person threshold is not measured.** Two data points only:
  ~18 px → 30%, ~36 px → near-complete. The threshold is somewhere between.
  A resolution sweep (480/640/800/960/1120/1280) would establish it.
- **No manual ground-truth count recorded yet.** The "~55" is an estimate.
- **No accuracy claimed.** What exists: detection rate vs manual count, zero
  false alarms on ordinary footage, 1.1 s detection latency on synthetic
  ground truth.

---

## Key commands

```bash
# synthetic test
python src/crowd_risk.py --source data/test_crowd.mp4 --detector blob \
    --grid 6x4 --calib-frames 250 --auto-scale 0.45 \
    --event-frame 300 --annotate outputs/annotated.mp4

# real video
python src/crowd_risk.py --source data/campus.mp4 --detector yolo \
    --weights yolo11n.pt --imgsz 1280 --conf 0.15 --grid 4x3 \
    --calib-frames 200 --auto-scale 0.45 --annotate outputs/campus.mp4

# live ESP32-CAM stream
python src/crowd_risk.py --source http://<CAM-IP>:81/stream --detector yolo \
    --weights yolo11n.pt --imgsz 1280 --conf 0.15 --grid 4x3 \
    --calib-frames 400 --auto-scale 0.45 --max-frames 600

# with MQTT
... --mqtt localhost

# with AWS IoT Core (Thing crowd-edge-01, topic crowd/CAM01/data, certs in /home/pi/aws-iot/)
... --aws-iot
```

Every run writes `runs_csv/run_00N.csv` plus `run_00N_settings.txt` holding
the exact command. Both are gitignored.

CSV columns: `frame, t_s, zone, count, rho, mean_speed, var_speed, pressure, state`

Zone numbering is left-to-right then top-to-bottom. For a 4x3 grid:
```
 0  1  2  3
 4  5  6  7
 8  9 10 11
```

---

## Remaining work, in priority order

Accuracy work is now tracked task by task in `docs/ROADMAP.md`
(target: >= 85 % clip accuracy on the held-out test seeds).

1. **AWS IoT Core** — replace the local broker. This is the graded cloud part.
2. **Packet-loss experiment** — the key result. Run the same video with the
   broker reachable, then throttled to 20% and 50% loss. Show the alert
   output is identical and only the forecast disappears. No reviewed system
   reports this.
3. Resolution sweep to establish the pixels-per-person threshold
4. Homography calibration
5. CNN-LSTM risk forecaster (training data already in the CSVs)
6. Head-detection model
7. Operator dashboard

## Metrics to report (not mAP, not "accuracy")

Detection latency · false alarms per hour · P95 alert latency ·
missed-alert rate at 0/20/50% packet loss · fps and core temperature on the
Pi · detection rate vs manual count per model and resolution

---

## Working notes

- Never commit: videos, CSVs, `.pt` weights, Wi-Fi credentials, AWS certs.
  All gitignored already.
- The ESP32-CAM gives VGA 640x480 at usable frame rates. It must therefore
  cover a single bottleneck zone of 6–8 m, not a wide concourse — at that
  field of view a person spans ~50 px. This is correct placement anyway:
  crushes form at doorways and gates, not in open space.
- Python 3.14 on the dev machine; torch 2.14.0 cp314 wheels work, CPU-only
  on Windows.
