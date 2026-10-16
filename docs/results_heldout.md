# Held-out result (the number to quote)

Run **once**, on 16 Oct 2026, with the settings frozen after the dev work
(code at commit `82bee63`). Nothing was tuned before or after this run on
these clips.

```bash
python src/evaluate.py --split test --clips 40 --tag heldout
# pipeline: --detector blob --grid 6x4 --calib-frames 250 --auto-scale 0.45
#           (decision-logic defaults in src/crowd_risk.py)
```

- Clips: 40 event + 40 no-event twins, seeds **1000–1039**. No dev seed
  (0–39) is among them.
- Simulator: `make_test_video.py`, the same one used for development.
- Scoring: an alarm counts when it comes within 10 s of the gate closing,
  or when there is none on a calm clip. Full definition in `docs/ROADMAP.md`.

| Metric | Held-out (seeds 1000–1039) | Dev (seeds 0–39), for comparison |
|---|---|---|
| **Accuracy** | **96.2 %** | 97.5 % |
| 95 % confidence interval | 90–99 % | 91–99 % |
| Sensitivity (events caught within 10 s) | 95.0 % | 97.5 % |
| Specificity (calm clips with no alarm) | 97.5 % | 97.5 % |
| Precision | 95.0 % | 97.5 % |
| False alarms per hour of calm video | 6.5 (36.8 min scored) | 1.7 |
| Median time to first alarm | 4.0 s | 4.0 s |
| 95th-percentile time to first alarm | 7.7 s | 6.3 s |
| CRITICAL-only accuracy | 83.8 % | 85.0 % |

The held-out accuracy is 1.3 points below dev. That gap is the normal
optimism of tuned numbers, and the confidence intervals overlap almost
completely.

## The three failures

| Clip | Outcome | What happened |
|---|---|---|
| pos_1011 | false alarm (early) | alarm at 19.9 s, 0.4 s before the gate closed at 20.3 s |
| neg_1011 | false alarm | same moment, 19.9 s: its twin alarmed too, so this was noise in that crowd, not the event |
| pos_1036 | missed (late) | first alarm at 40.0 s, 11.1 s after the gate closed (deadline 10 s) |

## What this number means, and does not

- **It means:** on synthetic bottleneck scenes the system never saw, it
  raised a timely alarm, or correctly stayed quiet, on 77 of 80 clips.
- **It does not mean:** 96 % on real crowds. The scenes are synthetic, and
  in this simulator people never push (see the social-force results in
  `docs/Improvement_Report_v2.pdf`, section 14).

Raw per-clip results: `outputs/eval/test_heldout/` (gitignored).
