# Simulator vs real people vs real video: what the system measures

The same per-zone measurements, from the same code, on three kinds of
input. Figure: `figs/signals_sim_vs_real.png` (made by
`docs/report/fig_sim_vs_real.py`; numbers in `figs/signals_sim_vs_real_values.json`).

![signals](figs/signals_sim_vs_real.png)

| Input | People per frame | Highest zone density | Median speed (min) | Median Var(v) | Time SAFE / STALLED / CRITICAL |
|---|---|---|---|---|---|
| Simulator, gate closes at 29.3 s | 96 | 4.0 /m² | 1.08 (0.38) m/s | 0.032 | 34 / 0 / 65 % |
| Simulator, calm twin | 79 | 1.7 /m² | 1.22 (1.15) m/s | 0.011 | 97 / 0 / 0 % (3 % WARNING) |
| Real people, exit narrowed to 0.7 m | 31 | 4.2 /m² | 0.36 (0.22) m/s | 0.036 | 7 / 2 / 90 % |
| Real people, wide exit | 20 | 2.8 /m² | 0.98 (0.78) m/s | 0.029 | 100 / 0 / 0 % |
| Real video, Pooram shot B (14 s) | 137 | 4.2 /m² | 0.54 (0.24) m/s | 0.140 | 50 / 23 / 27 % |
| Real video, Pooram shot C (27 s) | 97 | 6.6 /m² | 0.73 (0.27) m/s | 0.090 | 97 / 3 / 0 % |

Percentages are of the frames after the learning time; "time" counts a
frame by its worst zone.

## What it shows

1. **The simulator and real people behave alike.** When the way out
   narrows, density climbs to about 4 people/m² and speed falls from
   ~1.2 to ~0.4 m/s within 10-20 s, in the Python simulator and in the
   real Juelich experiment. The system turns red in both. In free flow
   (simulator twin, wide-exit experiment) speed stays near 1 m/s and the
   system stays green. The simulator's crowd physics is in the right range.

2. **Density alone is not the danger.** The free-flowing real run reached
   2.8 /m² and stayed SAFE; what separated the jam was the collapse in
   speed while density held.

3. **Real video is much noisier than either.** On the Pooram footage the
   zone speed jumps between 0.3 and 1.0 m/s from one frame to the next,
   and Var(v) is 3-10 times the simulator's (0.09-0.14 against 0.01-0.04).
   Causes: a moving, zooming TV camera (corrected, but not perfectly),
   compressed broadcast video, and people detected in one frame and
   missed in the next. Pressure, which multiplies density by Var(v),
   inherits that noise.

4. **The learning time matters most on real video.** The system learns
   "normal" from the first seconds of each shot: 3.4 s usable in shot B,
   5.6 s in shot C. In shot C those seconds happened to be the slowest
   (0.2-0.4 m/s), so later movement looked normal and the shot stayed
   green. In shot B the learning seconds were noisy, and the later
   STALLED / CRITICAL period (9.5-14 s) cannot be told apart from
   noise. No crush happened at this event, so those alarms are best read as
   false. A fixed camera that learns from a whole ordinary day (as in the
   real-trajectory test) avoids both problems.

5. **Detection shapes the density number.** In shot C the measured density
   falls from ~5 to ~2.5 /m² while the camera zooms out. The crowd did not
   thin out; smaller people were missed by the whole-body detector. That is
   what head detection is meant to fix (next section, when trained).

## Bottom line

On simulated and on real measured movement, the method separates jams
from free flow (simulator: 96.2 % held-out accuracy; real people: 3 of 3
jams, 0 of 6 free runs). On real broadcast video the measurement is the
weak link, not the decision rule: the camera, the video quality and the
detector add noise that the simulator and trajectories do not have.
