# Using real, AI-made and recorded video

Everything here runs on a laptop. Videos and results stay out of git
(`data/` and `outputs/` are ignored). Never commit a video.

## 1. One command for any video

```bash
python src/analyse_video.py data/real/myclip.mp4
```

You get, in `outputs/analysed/`:

| File | What it is |
|---|---|
| `myclip_analysed.mp4` | the video with zones, people (n=), speed (v=), direction arrows and colours |
| `myclip_summary.txt` | people per frame, time in each state, first alarm, the settings used |
| `myclip.csv` | every zone, every frame (opens in Excel) |

Pick options to match the footage:

| Footage | Add |
|---|---|
| fixed camera, people clearly visible | nothing |
| camera pans, zooms or shakes | `--camera moving` |
| packed crowd, mostly heads visible | `--crowd packed` (slow: about 1 s per frame) |
| only part of the video is useful | `--start 8 --end 22` (seconds) |
| ticker, ad frame or black borders | `--crop x0,y0,x1,y1` (the pixels to keep) |
| channel logo, clock, caption | `--mask "x0,y0,x1,y1;x0,y0,x1,y1"` (painted over) |
| you know when the danger starts | `--event-time 25` (seconds) |

**The first part of the clip must be calm.** The system learns what
"normal" looks like from the first third of the clip (3–20 s; change it with
`--calib-s`). With only 3 s to learn from it raises short false alarms, so
use clips with at least 10 s of calm footage first.

**Finding pixel numbers for `--crop` / `--mask`:** pause the video, take a
screenshot, open it in Paint. The bottom bar shows the pixel under the
mouse. Use the full-size frame.

**TV footage with cuts:** run each camera shot on its own with
`--start/--end`. Example: the Thrissur Pooram clip, close shot from 8 s to 22 s:

```bash
python src/analyse_video.py data/real/realcrowd.mp4 --start 8 --end 22 \
    --crop 0,0,1918,985 \
    --mask "1630,80,1840,195;0,155,290,215;175,700,580,835;1465,740,1815,950" \
    --camera moving --crowd packed
```

## 2. AI-generated demo clips (stable vs unstable)

Same scene and camera in both, so the only difference is the crowd.
Use them **only as a demonstration**: AI video does not follow real crowd
physics. Label them "AI-generated demonstration clip; not used for
evaluation".

**Stable (safe):**

```
Fixed security-camera view looking almost straight down (about 70 degrees) from 12 metres
high onto a plain concrete plaza in front of a wide open gate in a long wall.
Static camera on a tripod: no pan, no zoom, no shake, no cuts, one continuous shot.
Even overcast daylight, soft shadows, no lighting change.
0-10 seconds: a few people (10-15) walk calmly from the bottom of the frame toward the
gate and pass through it, well spaced, lots of empty floor visible.
10-20 seconds: more people arrive and the plaza becomes busy, but everyone keeps walking
at the same steady pace in the same direction, like an orderly queue; the gate stays
fully open, nobody stops, gaps remain between people, the flow never slows down.
Ordinary adults in varied everyday clothing in different colours, each person clearly
separate and visible from above (heads and shoulders), realistic walking speed about
1.2 metres per second, realistic human proportions. Photorealistic CCTV footage, 1080p,
30 fps, sharp focus across the whole frame.
```

**Unstable (dangerous build-up):**

```
Fixed security-camera view looking almost straight down (about 70 degrees) from 12 metres
high onto a plain concrete plaza in front of a wide open gate in a long wall.
Static camera on a tripod: no pan, no zoom, no shake, no cuts, one continuous shot.
Even overcast daylight, soft shadows, no lighting change.
0-10 seconds: a few people (10-15) walk calmly from the bottom of the frame toward the
gate and pass through it, well spaced, lots of empty floor visible.
10-14 seconds: the gate is pulled almost shut, leaving an opening only one person wide;
people near the gate slow down and bunch up.
14-25 seconds: people keep pouring in from the bottom edge at the same rate; the area in
front of the gate fills until people stand shoulder to shoulder; the front of the crowd
stands almost still while the back keeps pushing forward, so the crowd compresses toward
the gate; uneven sideways surges and swaying ripple through the packed crowd, some people
pushed one way while their neighbours move the other way.
Ordinary adults in varied everyday clothing in different colours, each person clearly
separate and visible from above (heads and shoulders), realistic human proportions.
Photorealistic CCTV footage, 1080p, 30 fps, sharp focus across the whole frame.
```

**Negative prompt (both):** `camera movement, panning, zooming, handheld
shake, scene cuts, slow motion, fast motion, blur, people merging or
morphing, extra limbs, floating people, people appearing out of nowhere,
text, logos, watermark, injuries, falling, blood, screaming`

Tools that make 5–10 s clips: generate 0–10 s, then "extend" with the next
time block, keeping the first paragraph identical. Then:

```bash
python src/analyse_video.py data/ai/stable.mp4
python src/analyse_video.py data/ai/unstable.mp4 --event-time 10
```

Expected: stable stays green; unstable turns amber/orange, then red, after 10 s.

## 3. Recording your own experiment (the best real evidence)

A safe doorway experiment with classmates gives real people, a steady
camera and a known moment when the danger starts.

- **People:** 15–30 volunteers who have agreed to take part, and one marshal
  who can stop the run. Walking only, no pushing, nobody runs.
- **Place:** a doorway or gate seen from a balcony, stairwell or first-floor
  window. Camera (ESP32-CAM or phone) **fixed** on a tripod or taped down,
  looking down, covering about 6–8 m of floor in front of the door.
- **Runs** (2–3 minutes each, at least 10 s of free walking first):
  - **calm:** everyone walks through the open door in a loop
  - **bottleneck:** same, then at a noted moment narrow the opening to
    about 0.6 m (half-close the door, or two people stand in it)
  - **stop:** same, then on a signal the front row stops for 20 s (tests
    the STALLED alarm)
- **Write down the time** of each change (start a stopwatch together with
  the recording, or clap on camera at the change).
- Repeat each run 5–10 times. More pairs give a tighter accuracy range.

Name the files and score them like the simulator clips:

```
data/own/pos_01.mp4   + pos_01.json  {"event_s": 41.0}    bottleneck or stop run
data/own/neg_01.mp4                                       calm run, same place
```

```bash
python src/evaluate.py --own data/own --tag doorway1
```

This prints accuracy, false alarms per hour and warning time, as for the
simulator. Note in the report that the recordings show congestion and
standstill, not a crush.

## 4. Real experiment data: trajectories (Juelich archive)

The Juelich pedestrian-dynamics data archive publishes bottleneck
experiments with every person's position in every frame (text files,
usually `id frame x y z` in cm; the frame rate is in each experiment's
description). This tests the risk logic on real people with no detection
error:

```bash
python src/eval_trajectories.py data/juelich/run01.txt --fps 16 --unit cm \
    --grid 3x3 --calib-s 10 --event-s 30
```

- `--area x0,y0,x1,y1` (metres) limits the zones to the region in front of
  the bottleneck. Zones should each hold several people.
- `--event-s` only if the run has a known change (for example the moment
  the door opens). Many runs are congested throughout, so then compare runs
  instead: low-motivation vs high-motivation (pushing) runs.
- Check how many header lines and columns the file has; `--cols` picks the
  id, frame, x, y columns.

Checked on simulated trajectories, where the true answer is known: walking
then a full standstill is caught by STALLED (unit test). On one simulated
gate pair, slowdown alone warned 4.8 s after the event with no false
alarm. With pressure on, a small entry-edge zone (3–4 people) gave a
false alarm on both clips. Same lesson as before: zones must hold
several people.

## 5. What you can and cannot claim

| From | You may say | Do not say |
|---|---|---|
| simulator (`evaluate.py`) | accuracy, false alarms/h, warning time | that it works on real crowds |
| own recordings (`--own`) | measured on N real staged pairs, congestion/standstill | that it detects crushes |
| Juelich trajectories | the risk logic separates calm and congested real runs (if it does) | detection accuracy (no video used) |
| TV / web footage | it runs on real footage; qualitative behaviour | accuracy numbers |
| AI clips | demonstration only | anything measured |
