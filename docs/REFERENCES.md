# References and how the project uses them

## Main papers the method follows

1. **D. Helbing, A. Johansson and H. Z. Al-Abideen, "Dynamics of crowd
   disasters: An empirical study," *Physical Review E*, 75, 046109, 2007.**
   The risk measure. From video of the 2006 Hajj disaster they showed that
   neither density nor speed alone marked the critical moment, but
   **crowd pressure** P = ρ · Var(v) did, and that **flow breakdown**
   (stop-and-go) came before the crush. This project computes both per
   zone: pressure (WARNING / CRITICAL) and flow breakdown (STALLED).
   Code: `zone_stats`, `RiskEstimator` in `src/crowd_risk.py`.

2. **D. Helbing and P. Molnár, "Social force model for pedestrian
   dynamics," *Physical Review E*, 51, 4282, 1995;** and **D. Helbing,
   I. Farkas and T. Vicsek, "Simulating dynamical features of escape
   panic," *Nature*, 407, 487–490, 2000.**
   The physics crowd simulator used for testing (`src/make_crush_video.py`):
   each person walks to the exit at a preferred speed, is repelled by others
   and walls, feels body contact and friction, and pushes harder when
   blocked. Real crush video cannot be collected, so this gives crushes with
   a known start time.

3. **G. Farnebäck, "Two-frame motion estimation based on polynomial
   expansion," SCIA 2003.** The dense optical flow (OpenCV) used to measure
   how people move, read at each detected person over ⅓ s.

## Related work

| Paper | Relation to this project |
|---|---|
| Bhola et al. 2026, CNN-LSTM and Farneback optical flow for stampede detection | same motion measurement; a CNN-LSTM forecaster is future work here |
| Cob-Parro et al. 2025, stampede detector using dense optical flow | dense optical flow as the crowd-motion signal |
| Bhuiyan et al. 2023, Hajj abnormal crowd movement, optical flow + FCNN | optical flow for abnormal crowd movement |
| Kaka Khel et al. 2023, count, speed and direction with YOLOv4 | count, speed and direction per zone (arrows in the output video) |
| Real-time individual counting in crowds using YOLO11, 2025 | YOLO11n as the person detector |
| Sutrisno et al. 2026, YOLO11 head detection under occlusion | head detection for very dense crowds: future work |
| Bendigeri 2026; Smart Crowd 2025; Drishti 2026 | count / density-threshold monitoring, the approach this project moves beyond |
| Mohapatra 2026; Wang et al. 2019, edge–cloud offloading | background for the risk-aware offloading design (future work) |

## Data

- **Jülich pedestrian experiments**, corridor and bottleneck trajectories,
  Forschungszentrum Jülich, distributed with the PedPy package (MIT licence).
  Used in `docs/results_real_trajectories.md`.
- **Open Images** (Google), "Human head" boxes on real photos. Used to
  score the person detector (`docs/results_detectors/`).
