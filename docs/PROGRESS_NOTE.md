# Project Progress Note

**A Risk-Aware Edge–Cloud Framework for Early Warning of Crowd Crush**
BECE 355L Advanced Cloud Computing · Software and cloud component

---

## 1. Why the topic changed

Originally an adaptive edge–cloud offloading scheduler. Retargeted to stampede early warning on the teacher's instruction. The scheduler was kept as the systems contribution rather than discarded.

Crowd counting with YOLO plus a density threshold is already a crowded research area, so that could not be the novelty. Two genuine gaps from the literature survey:

- Nearly every published system alarms on **head count or average density**. An average over a whole view hides the small region where people are being compressed.
- No reviewed system reports what happens to the alert **when the network degrades** — though in a dense crowd the network is loaded by the crowd itself, so the uplink is worst exactly when it matters.

---

## 2. Novelty 1 — measure the physics, not the population

```
rho[z]     = heads in zone / ground area of zone
Var(v)[z]  = variance of pedestrian speed in that zone
P[z]       = rho[z] × Var(v)[z]
```

- Dense, all moving at one speed = a queue. Safe.
- Sparse and chaotic = safe.
- Dense, with some stopped and some still moving = being compressed. Dangerous.

Variance measures *disagreement in speed*, not speed. Only the product is dangerous. Analysis of the 2006 Jamarat Bridge disaster found neither density nor velocity alone marked the critical moment; their product did, and stop-and-go waves appeared well before the crush.

## 3. Novelty 2 — risk-aware offloading

```
offload only if:  R = SAFE  and  u < U_max  and  theta < theta_max  and  B > B_min
```

This inverts the usual rule. Conventional schedulers offload when the device is loaded. This one offloads while the crowd is calm and **pulls work back to the device as risk rises**, because rising risk shrinks the alert deadline.

Alert generation sits **outside** the offload branch. Losing the network reduces prediction quality but never removes the warning. This is what makes it a cloud computing project rather than a computer vision one.

---

## 4. What is built

Python pipeline (OpenCV + Ultralytics), running on video files. Per frame: detect people → dense optical flow → per-zone density, speed variance, pressure → SAFE / WARNING / CRITICAL / STALLED → publish metadata over MQTT, numbers only, never video.

**Three decisions worth defending:**

**Per-zone thresholds.** A global threshold was tried first and failed — it either missed the bottleneck or flooded on noise. A gate carries more pressure than open concourse. Each zone is now calibrated against its own baseline from ordinary traffic.

**Smoothing and persistence.** Raw per-frame pressure is mostly optical-flow noise. Without an EMA and a consecutive-frame requirement, the first test raised a **false alarm at 13.5 s**, before the disturbance began.

**Two indicators, not one.** A flaw was found and fixed: if a jam goes completely still, flow goes to zero, Var(v) collapses, and pressure alone reads the crowd as SAFE — the most dangerous state there is. A **flow breakdown** indicator was added, firing when a zone's speed drops below 0.6× its baseline while density rises above 1.1×. The Jamarat study found flow breakdown appeared over 30 minutes before the crush, earlier than the pressure rise at around 10 minutes.

---

## 5. Validation

Real pre-stampede footage is scarce, and arbitrary footage has no ground truth, so detection latency cannot be measured on it. A synthetic crowd video was written with two known events: gate closes at frame 300 (20.0 s), full standstill at frame 450 (30.0 s).

| Alarm | Time | Detection latency |
|---|---|---|
| WARNING | 27.0 s | 7.0 s after disturbance |
| CRITICAL | 31.5 s | 11.5 s after disturbance |
| STALLED | 32.1 s | 2.1 s after standstill |

False alarms before the disturbance: **zero**.

At the bottleneck, pressure rose from ~8 to ~26. Downstream it fell almost to zero as flow stopped reaching that region. A whole-frame head count would have seen the same total throughout and reported nothing.

Keep two terms distinct: **detection latency** (disturbance → alarm, measurable now) and **lead time** (alarm → crush, only measurable on real incident footage).

---

## 6. First result on real footage

Overhead concourse video:

| Setting | Detected | Manual count | Rate |
|---|---|---|---|
| YOLOv11-n, 640 px, conf 0.25 | 17 | ___ | ___ |
| YOLOv11-n, 1280 px, conf 0.15 | ___ | ___ | ___ |

Likely cause: frame is ~1920 px wide, people ~40 px tall; downscaled to the 640 px default they become ~13 px, below what YOLO reliably detects.

This justifies the methodology. Stock COCO models detect **whole bodies**, which are occluded in packed crowds while heads stay visible — exactly what reference [6] (Sutrisno et al., 2026) addresses. No density figure should be quoted until a head-detection model is in place.

---

## 7. Limitations

- **Calibration.** One pixels-per-metre scalar only holds for a roughly overhead camera. A tilted view needs a homography from four known ground points. Until then density is "people per pixel area", comparable within one camera only.
- **Detection.** Body detection undercounts in exactly the dense regime that matters.
- **No results claimed yet** on real footage: latency, false-alarm rate and packet-loss behaviour are all still to be measured.

---

## 8. Remaining work

Done: pressure pipeline, synthetic test video, flow-breakdown indicator, YOLO on real footage.

Pending: head-detection model → homography calibration → MQTT to AWS IoT Core → CNN-LSTM forecaster → dashboard → **packet-loss evaluation**.

**The experiment that makes it a paper:** run the same video with the broker reachable, then throttled to 20% and 50% packet loss. Show the alert output is identical and only the forecast disappears. One table, and the novelty claim becomes concrete.

**Metrics to report** (not mAP): detection latency, false alarms per hour, P95 alert latency, missed-alert rate under packet loss, fps and core temperature on the Pi, detection rate vs manual count per model and resolution.

---

## 9. One-line summary

> Existing systems count people and alarm when the count is high. Ours measures the physical precursors of a crush — density, speed variance and crowd pressure, per zone — and guarantees the alert path survives the network congestion that mass gatherings themselves create.
