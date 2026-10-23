# Which paper each part of the project follows

Reference numbers are those of the IEEE draft (`REFERENCES`, 17 entries).
Status: **built** = in the code and measured, **partial** = in the code but
not fully tested, **planned** = in the design only.

I matched papers to the project from their titles and the summaries we
were given; the papers themselves were not read here. Before writing
"we followed X from [n]", open the paper and check that it says X.

## Mapping

| Ref | Paper (short) | What we take from it | Where in the project | Status |
|---|---|---|---|---|
| [1] | Helbing, Johansson, Al-Abideen 2007, *Dynamics of crowd disasters* | Crowd pressure P = rho x Var(v); stop-and-go / flow breakdown before a crush | `zone_stats`, `RiskEstimator` in `src/crowd_risk.py`; STALLED rule | built |
| [4] | Bhola et al. 2026, *CNN-LSTM and Farneback optical flow* | Farneback dense optical flow for crowd motion; CNN-LSTM for prediction | Farneback flow, sampled at each detected person (`--flow-at detections`); forecaster | flow **built**, CNN-LSTM **planned** |
| [13] | Cob-Parro et al. 2025, *Stampede detector ... dense optical flow* | Dense optical flow as the stampede signal | same flow block; our addition: flow at detections, not all pixels (latency 7.0 s -> 1.1 s on the early test video) | built |
| [16] | Bhuiyan et al. 2023, *Hajj ... optical flow and FCNN* | Optical flow for abnormal crowd movement at Hajj | same flow block | built |
| [15] | Kaka Khel et al. 2023, *count, speed and direction ... YOLOv4* | Report count, speed **and direction** per region | n=, v= per zone; **direction arrow per zone** in the output video (added Oct 2026) | built (display only) |
| [6] | Sutrisno et al. 2026, *YOLO11 dense crowd counting ... head-detection fine-tuning* | Head detection for counting under occlusion | we run stock `yolo11n.pt` (person boxes); tiled detection `--tiles 4x3` as a stop-gap (21 -> 129 people in one festival frame). A head model was started (YOLO11n fine-tuned on 2246 Open Images photos, `src/head_model/`) and stopped after 6 of ~10 rounds at val mAP50 0.58-0.60; not tested or used | **future work** (head model), tiling built |
| [12] | *Real-time individual counting in crowds using YOLO11* 2025 | YOLO11 for counting | `YoloDetector`, `--detector yolo --weights yolo11n.pt` | built |
| [10], [11] | YOLOv8 dense abnormal behaviour 2025; YOLOv9 Hajj 2025 | YOLO-family detection in dense / pilgrimage crowds | same detector; we use YOLO only to locate people, risk comes from motion | built |
| [2], [9], [3] | Bendigeri 2026; *Smart Crowd* 2025; *Drishti* 2026 | Density monitoring + alerts for mass gatherings (the conventional count-based approach) | the baseline we argue against: count alone hides where a crush starts | comparison only |
| [5] | Altowairqi et al. 2026, *C3D-LSTM ... attention* | Learned spatio-temporal anomaly model | contrast: our risk rule is physics-based and explainable; learned model is future work | comparison only |
| [7], [17] | Mohapatra 2026; Wang et al. 2019, *Edge cloud offloading* | Offloading policies, edge-cloud split | risk-aware scheduler (offload only while SAFE) | **not in this repository** (handled separately) |
| [8] | Gor, Sakre, Rajkumar 2026, *secure MQTT publishing ... edge IoT* | Secure MQTT publishing from the edge | `src/aws_iot.py`: MQTT 3.1.1 over TLS 1.2, port 8883, mutual X.509 certificates, metadata only (no video) | code written; **AWS setup not yet tested end to end** |
| [14] | Sathappan et al. 2025, *smart lock for vehicle rentals* | ESP32 / IoT hardware practice | ESP32-CAM node | weak link; consider dropping |

## Claims to correct before they go to the teacher

The pasted summary says several things the project does not do. Say
instead:

| Do not say | Say |
|---|---|
| "fine-tuned YOLO11n" | stock YOLO11n (COCO person class), not fine-tuned |
| "head counting" | whole-body person detection; head detection is future work |
| "local sirens function during internet failure" | the alert is computed on the device, so it does not need the network; sirens are not built |
| "secure MQTT over TLS to AWS IoT Core" (as done) | sending code with mutual TLS is written; the AWS connection is being set up |
| "Raspberry Pi resource monitor / offloading logic" (as part of this code) | the scheduler is designed and handled separately |
| "96.2 % accuracy" (alone) | 96.2 % on 80 held-out **synthetic** clips; nothing is claimed for real crowds |
| "77.5 % with homography" (as a general gain) | 56.2 % -> 77.5 % on a **synthetic tilted** camera, dev clips |
| "overcomes the paper's limitations" | addresses them in simulation; real-crowd validation is the next step |
| reference numbers [1]-[15] from the summary | the draft's list has 17 entries with different numbers; re-number against it |

## Getting usable real video

Real crush footage that is steady, overhead and has a calm part before
the danger almost does not exist, and what exists cannot be staged
ethically. Use these instead, best first.

1. **Controlled bottleneck experiments (real people, real congestion).**
   The Jülich pedestrian-dynamics data archive (Forschungszentrum
   Jülich, search "ped.fz-juelich.de data archive") publishes lab
   experiments where hundreds of volunteers pass through narrow
   entrances, filmed from overhead with fixed cameras, with every
   person's trajectory. Some vary motivation so that people push.
   These are not crushes, but they hold real high-density congestion with a
   known start time. The trajectories give true density and speed,
   so the risk rule can be checked without detection error.
   (Pushing-detection work on these videos: Alia, Maree and Chraibi,
   *Sensors* 2022. Check the exact titles before citing.)
2. **Dense-crowd datasets with fixed cameras.** CroHD (*Tracking
   pedestrian heads in dense crowds*, Sundararaman et al., CVPR 2021):
   elevated static cameras, up to several hundred people per frame,
   head boxes. Use it to test detection, and to train the head model of [6].
   Also FDST (video crowd counting, static cameras).
3. **Abnormal-event datasets with a known onset.** UMN unusual crowd
   activity (calm walking, then sudden escape, fixed camera; used in
   Mehran et al. 2009, social-force anomaly detection) and PETS 2009
   S3. They are short and not crushes, but they give a defined "event starts here".
4. **Record our own (safe, about one afternoon).** 15–30 classmates, with
   consent and a marshal, walk through a doorway or gate. Film from a
   balcony or stairwell with the ESP32-CAM or a phone fixed on a tripod,
   looking down. Run 1: free walking for 2 min. Run 2: same, then
   narrow the opening to about 0.6 m at a noted time (congestion; no pushing).
   Run 3: the front row stops on a signal (tests STALLED). Five to ten
   repeats give paired event / no-event clips, as in `src/evaluate.py`.
   Note the exact time of each change: that is the ground truth.
5. **Real incident footage, qualitative only.** Public videos of
   the Love Parade 2010 (timeline reconstructed in Helbing and Mukerji,
   *EPJ Data Science* 2012) or Itaewon 2022. Use them to show the system's
   output against the known timeline. Do not report an accuracy number from them.

**Shaky or panning video:** `--camera-motion compensate` removes pan and
zoom (on a panning test clip: no false alarm, warning 4.1 s after the
event; without it, false alarms on both clips). For new recordings a
tripod or wall mount is still better than any correction.

**Getting files to the analysis:** GitHub Release asset (Releases ->
Draft a new release -> attach the file). Never commit videos.
