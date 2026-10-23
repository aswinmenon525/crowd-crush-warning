# Real people: the risk logic on Juelich corridor experiments

**What this tests.** The decision logic (per-zone density, speed, velocity
variance, pressure, STALLED, persistence), the same code as the video
pipeline, run on the measured positions of **real people** in controlled
crowd experiments. No camera and no detector are involved, so detection
error plays no part. A real crowd crush is not in the data; a real jam is.

**Data.** Juelich (Forschungszentrum Juelich) unidirectional corridor
experiments, as shipped with the PedPy analysis package (MIT licence,
`notebooks/demo-data/uni-directional/uo-*.txt`): `id frame x y z` in cm,
16 fps. Run name `uo-<entrance>-<corridor>-<exit>` in cm. The same
corridor (1.8 m wide) is used throughout; only the entrance or exit width
changes. To fetch:

```bash
git clone --depth 1 https://github.com/PedestrianDynamics/PedPy /tmp/pedpy
mkdir -p data/juelich && cp /tmp/pedpy/notebooks/demo-data/uni-directional/uo-*.txt data/juelich/
```

**Protocol, fixed before any result was seen.** Zones: 4 zones of
1.8 x 2 m along the corridor (`--area 0,-4,1.8,4 --grid 1x4`; the exit is
at y = -4 m, found from the data: in the 0.7 m-exit run the walkers'
spread narrows there). Default thresholds, nothing tuned on these runs.
Two ways of learning "normal":

- **self**: the first 10 s of each run (`--calib-s 10`), as a camera
  switched on at the start would.
- **site**: the steady phase of the free-flowing 1.8 m-exit run
  (frames 400-1284, the steady state PedPy lists), as an installed camera
  would learn from an ordinary busy day at its venue.

```bash
python src/eval_trajectories.py data/juelich/uo-180-180-070.txt --fps 16 --unit cm \
    --area 0,-4,1.8,4 --grid 1x4 --calib-s 10
python src/eval_trajectories.py data/juelich/uo-180-180-070.txt --fps 16 --unit cm \
    --area 0,-4,1.8,4 --grid 1x4 \
    --calib-from data/juelich/uo-180-180-180.txt --calib-frames 400,1284
```

## Result

![timeline](figs/real_trajectories_timeline.png)

| Run | Condition | Peak zone density | self-calibrated | site-calibrated |
|---|---|---|---|---|
| uo-180-180-070 | exit narrowed to 0.70 m | 4.2 /m² | alarm 13.3 s, CRITICAL 81 s | alarm 15.1 s, CRITICAL 80 s |
| uo-180-180-095 | exit 0.95 m | 4.2 /m² | alarm 14.7 s, CRITICAL 80 s | alarm 16.8 s, CRITICAL 78 s |
| uo-180-180-120 | exit 1.20 m | 3.1 /m² | alarm 20.4 s, CRITICAL 57 s | alarm 27.3 s, CRITICAL 50 s |
| uo-180-180-180 | exit 1.80 m (free) | 2.8 /m² | SAFE | SAFE (learned from this run) |
| uo-145-180-180 | entrance 1.45 m (free) | 2.8 /m² | SAFE | SAFE |
| uo-100-180-180 | entrance 1.00 m (free) | 1.9 /m² | SAFE | SAFE |
| uo-070-180-180 | entrance 0.70 m (free) | 1.7 /m² | SAFE | SAFE |
| uo-060-180-180 | entrance 0.60 m (free) | 1.4 /m² | SAFE | SAFE |
| uo-050-180-180 | entrance 0.50 m (free) | 1.4 /m² | SAFE | SAFE |

**3 of 3 jammed runs alarmed, 0 of 6 free-flowing runs did**, with
either way of learning normal. The narrower the exit, the earlier and
longer the alarm. The free run with the 1.45 m entrance reached the same
peak density (2.8 /m²) as the jam-free 1.8 m run and also stayed SAFE:
density alone does not mark the danger, the change in motion does.

**Which signal did it.** Every alarm came from the slowdown rule
(STALLED, then CRITICAL after 3 s of standstill). Median values in
occupied zones after 15 s:

| Run | speed (m/s) | Var(v) (m²/s²) | pressure P (1/s²) | density (/m²) |
|---|---|---|---|---|
| exit 0.70 | 0.36 | 0.035 | 0.105 | 2.78 |
| exit 0.95 | 0.45 | 0.035 | 0.087 | 2.22 |
| exit 1.20 | 0.65 | 0.034 | 0.071 | 1.94 |
| exit 1.80 | 0.97 | 0.028 | 0.050 | 1.67 |
| entrance 1.45 | 0.91 | 0.025 | 0.045 | 1.67 |
| entrance 1.00 | 1.16 | 0.028 | 0.036 | 1.39 |

Pressure doubles from free flow to the narrowest exit, mostly through
density: the participants queued politely, so velocity variance hardly
changed. It stayed inside its normal spread and raised no alarm. This
matches the simulator: in an orderly jam the slowdown is the signal; the
pressure term is for crowds that push, which these experiments did not
contain.

## Limits

- Congestion, not a crush: nobody was in danger in these experiments.
- One corridor, one group of participants, nine runs. Small numbers.
- Positions are measured, so this says nothing about detection; the
  detector is scored separately (`docs/results_detectors/`).
- `video`: `outputs/real_trajectories/real_corridor_narrow_vs_wide.mp4`
  (gitignored) shows the 0.7 m and 1.8 m runs with the zone states.
