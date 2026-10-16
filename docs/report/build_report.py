"""Build the improvement report PDF. Run from the repo root."""
import csv, json, os, sys
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, BaseDocTemplate, Frame, Image, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

S = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(S, "figs")
EV = "outputs/eval"
EC = "outputs/eval_crush"
# --part2: build only what Stage 2 added, numbered to follow the 16-page
# Stage 1 report (docs/Improvement_Report.pdf); combine.py joins the two.
PART2 = "--part2" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--part2"]
OUT = ARGS[0] if ARGS else ("docs/report/part2.pdf" if PART2 else "docs/Improvement_Report_v2.pdf")
BEFORE_TAG = ARGS[1] if len(ARGS) > 1 else "baseline80"
PAGE_OFFSET = 16 if PART2 else 0
SEC_IMPROVE, SEC_LIMITS = ("17", "18") if PART2 else ("11", "12")

pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVI", "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("DVM", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

INK = colors.HexColor("#0b0b0b"); INK2 = colors.HexColor("#52514e")
LINE = colors.HexColor("#dcdbd6"); FILL = colors.HexColor("#f3f2ef")
BLUE = colors.HexColor("#2a78d6"); BLUE_BG = colors.HexColor("#e7f0fb")
GREY = colors.HexColor("#9b9a94")
GOOD = colors.HexColor("#0ca30c"); WARN = colors.HexColor("#fab219")
SER = colors.HexColor("#ec835a"); CRIT = colors.HexColor("#d03b3b")
GOOD_BG = colors.HexColor("#e6f5e6"); BAD_BG = colors.HexColor("#fbe9e9"); AMB_BG = colors.HexColor("#fdf3dc")

W, H = A4
M = 16 * mm
CW = W - 2 * M

st = {
    "title": ParagraphStyle("title", fontName="DVB", fontSize=24, leading=29, textColor=INK),
    "sub": ParagraphStyle("sub", fontName="DV", fontSize=12.5, leading=17, textColor=INK2),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=16, leading=20, textColor=INK, spaceBefore=2, spaceAfter=6,
                         keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=11.5, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=3,
                         keepWithNext=1),
    "p": ParagraphStyle("p", fontName="DV", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=4),
    "small": ParagraphStyle("small", fontName="DV", fontSize=8.2, leading=11, textColor=INK2),
    "cap": ParagraphStyle("cap", fontName="DVI", fontSize=8.2, leading=11, textColor=INK2, spaceBefore=2, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.6, leading=11.2, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DVB", fontSize=8.6, leading=11.2, textColor=INK),
    "cellw": ParagraphStyle("cellw", fontName="DVB", fontSize=8.6, leading=11.2, textColor=colors.white),
    "mono": ParagraphStyle("mono", fontName="DVM", fontSize=7.4, leading=9.6, textColor=INK),
    "big": ParagraphStyle("big", fontName="DVB", fontSize=21, leading=25, textColor=BLUE, alignment=TA_CENTER),
    "bigl": ParagraphStyle("bigl", fontName="DV", fontSize=8.4, leading=11, textColor=INK2, alignment=TA_CENTER),
    "callout": ParagraphStyle("callout", fontName="DV", fontSize=9.6, leading=13.6, textColor=INK),
}


def P(t, s="p"): return Paragraph(t, st[s])
def C(t, s="cell"): return Paragraph(t, st[s])


def summ(tag, level="any"):
    return json.load(open(f"{EV}/dev_{tag}/summary.json"))["results"][level]


def table(rows, widths, header=True, zebra=True, extra=None, head_bg=INK):
    data = [[c if not isinstance(c, str) else C(c, "cellw" if header and i == 0 else "cell")
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), head_bg)]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), FILL))
    style += extra or []
    t.setStyle(TableStyle(style))
    return t


def fig(name, width=CW, caption=None):
    from reportlab.lib.utils import ImageReader
    path = os.path.join(FIG, name)
    iw, ih = ImageReader(path).getSize()
    out = [Image(path, width=width, height=width * ih / iw)]
    if caption:
        out.append(P(caption, "cap"))
    return KeepTogether(out)


def callout(text, bg=BLUE_BG, bar=BLUE):
    t = Table([[P(text, "callout")]], colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, bar),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


def tiles(items, ncol=3):
    cells = [[P(v, "big"), P(l, "bigl")] for v, l in items]
    row = [Table([[c[0]], [c[1]]], colWidths=[CW / ncol - 6]) for c in cells]
    t = Table([row], colWidths=[CW / ncol] * ncol)
    t.setStyle(TableStyle([("BOX", (i, 0), (i, 0), 0.8, LINE) for i in range(ncol)] +
                          [("BACKGROUND", (0, 0), (-1, -1), FILL),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def step_card(n, title, problem, why, fix, proof):
    head = Table([[C(f"STEP {n}", "cellw"), C(title, "cellb")]], colWidths=[18 * mm, CW - 18 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), BLUE), ("BACKGROUND", (1, 0), (1, 0), BLUE_BG),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    body = table([["Problem", problem], ["Why", why], ["Fix", fix], ["Proof", proof]],
                 [22 * mm, CW - 22 * mm], header=False, zebra=False,
                 extra=[("FONTNAME", (0, 0), (0, -1), "DVB"),
                        ("BACKGROUND", (0, 3), (-1, 3), GOOD_BG)])
    for r in range(4):
        body._cellvalues[r][0] = C(["Problem", "Why", "Fix", "Proof"][r], "cellb")
    return KeepTogether([head, body, Spacer(1, 6)])


def on_page(c, doc):
    if doc.page == 1 and not PART2:
        return
    c.saveState()
    c.setFont("DV", 7.5); c.setFillColor(INK2)
    c.drawString(M, 9 * mm, "Crowd Crush Early Warning · Improvement report · " +
                 ("Part 2: Stage 2 · " if PART2 else "v2 · ") + "BECE 355L, VIT Vellore")
    c.drawRightString(W - M, 9 * mm, f"{doc.page + PAGE_OFFSET}")
    c.setStrokeColor(LINE); c.line(M, 12 * mm, W - M, 12 * mm)
    c.restoreState()


# ------------------------------------------------------------------ numbers
B, A = summ(BEFORE_TAG), summ("2d_final")
Bc, Ac = summ(BEFORE_TAG, "critical"), summ("2d_final", "critical")
pct = lambda x: f"{100 * x:.1f}%"
auc = json.load(open(os.path.join(S, "auc.json")))
abl = {t: summ(t) for t in ("2d_final", "abl_stall_only", "abl_pressure_only", "abl_flowdt0")}
steps40 = {t: summ(t) for t in ("baseline", "2a_detector", "2b_velocity", "2c_decision")}
unseen = summ("2c_unseen20-39")


def jsum(path, level="any"):
    return json.load(open(path))["results"][level]


def cs(tag, level="any"):
    return jsum(f"{EC}/dev_{tag}/summary.json", level)


HO = jsum(f"{EV}/test_heldout/summary.json")              # held-out, old simulator
HOc = jsum(f"{EV}/test_heldout/summary.json", "critical")
HC = jsum(f"{EC}/test_heldout/summary.json")              # held-out, new simulator
HCc = jsum(f"{EC}/test_heldout/summary.json", "critical")
REG = summ("regress_task5")                               # old sim, new code
NF, NFc = cs("full"), cs("full", "critical")
NS, NP = cs("abl_stall_only"), cs("abl_pressure_only")
auc2 = json.load(open(os.path.join(S, "auc_v2.json")))
first_ind = json.load(open(os.path.join(S, "first_indicator.json")))
rowspeed = json.load(open(os.path.join(S, "speed_by_row.json")))
VAL = {k: json.load(open(f"outputs/sim_validation_{k}.json")) for k in ("dev", "test")}

story = []

ci = lambda s: f"{100 * s['accuracy_ci95'][0]:.0f}–{100 * s['accuracy_ci95'][1]:.0f}%"

# ------------------------------------------------------------------ cover
story += [Spacer(1, 30 * mm),
          P("Crowd Crush Early Warning", "title"), Spacer(1, 3),
          P("How we made the system reliable — the logic, the numbers, and what comes next", "sub"),
          Spacer(1, 2),
          P("<b>Version 2</b> · adds the held-out result, a physics-based crush simulator, the pressure test, "
            "perspective correction and zone size (sections 13–16) and every equation (Appendix A)", "small"),
          Spacer(1, 10 * mm),
          tiles([(f"{pct(B['accuracy'])} → {pct(A['accuracy'])}", "accuracy on the same 80 test clips"),
                 (f"{B['false_alarms_per_hour']:.0f} → {A['false_alarms_per_hour']:.1f}", "false alarms per hour of calm video"),
                 (pct(HO["accuracy"]), "held-out accuracy (80 unseen clips, run once)")]),
          Spacer(1, 4),
          P("Measured on synthetic videos with a known event (development set). Not yet a claim about real crowds — see Limitations.", "small"),
          Spacer(1, 18 * mm),
          table([["Course", "BECE 355L Advanced Cloud Computing, VIT Vellore"],
                 ["Project", "A Risk-Aware Edge–Cloud Framework for Early Warning of Crowd Crush"],
                 ["Guide", "Dr. Sujatha Rajkumar"],
                 ["Team", "Aswin Menon · Dev A · Febin A S · Sooryanarayanan V P"],
                 ["Date", "16 October 2026"]],
                [28 * mm, CW - 28 * mm], header=False, zebra=False,
                extra=[("FONTNAME", (0, 0), (0, -1), "DVB")]),
          Spacer(1, 10 * mm),
          P("<b>Contents</b>  1 Summary · 2 How it works · 3 How we measured · 4 The six steps · "
            "5 Results · 6 Before vs after on video · 7 Which part does the work · 8 Data sheet · "
            "9 Is it new? · 10 Is it patentable? · 11 How to improve · 12 Limitations & viva cheat sheet · "
            "<b>13 Realistic crowd simulator · 14 Does pressure work when people push? · 15 Perspective correction "
            "and zone size · 16 Held-out results · A Every equation · B What we did, in order</b>", "small"),
          PageBreak()]

# ------------------------------------------------------------------ 1 summary
story += [P("1. Summary in one page", "h1"),
          callout("<b>In one line:</b> the idea was right, but the <b>measurements were noisy</b> and the "
                  "<b>alarm rules were tuned to noise</b>. We built a fair test first, found each cause with data, "
                  "and fixed them one by one."),
          Spacer(1, 6),
          table([["#", "What was wrong", "What we did", "Effect"],
                 ["0", "Results came from one video", "Built a fair test: 40 event + 40 no-event clips", "Real baseline: " + pct(B["accuracy"])],
                 ["1", "Nobody checked if a signal existed", "Signal check (AUC) before tuning", "Pressure AUC was 0.51 = no signal"],
                 ["2", "Detector lost people in the jam", "Count merged blobs; ignore barriers", "Detection 89% → 98–100%"],
                 ["3", "Speed measured over 1 frame = noise", "Measure over 1/3 s, in m/s", f"Pressure AUC → {auc['pressure']['2d_final']:.2f}"],
                 ["4", "Alarm rules fired on noise", "New per-zone rules (RiskEstimator)", "Tuning clips: 100%"],
                 ["5", "Empty zones learned a wrong 'normal'", "Learn only from measurable frames", f"80 clips: {pct(A['accuracy'])}"]],
                [8 * mm, 50 * mm, 62 * mm, CW - 120 * mm]),
          Spacer(1, 8),
          tiles([(pct(A["sensitivity"]), "events caught within 10 s"),
                 (f"{A['latency_median_s']:.1f} s", "median time to first alarm"),
                 (f"{A['false_alarms_per_hour']:.1f}", "false alarms per hour")]),
          Spacer(1, 8),
          callout("<b>Honest finding:</b> on these videos almost all the accuracy comes from the "
                  "<b>slowdown</b> signal, not from crowd pressure (Section 7). This matches Helbing's finding "
                  "that flow breaks down before pressure peaks.", AMB_BG, WARN),
          P("What version 2 adds", "h2"),
          table([["Task", "What we did", "Result"],
                 ["Held-out test (§16)", "Ran 80 never-seen clips once, settings frozen", f"<b>{pct(HO['accuracy'])}</b> (CI {ci(HO)}) — the number to quote"],
                 ["Realistic simulator (§13)", "Social-force physics: bodies touch, compress and push", "4–6+ people/m², zero overlap, zero contact before the event"],
                 ["Pressure test (§14)", "Same evaluation on the new clips", f"Pressure now catches {pct(NP['sensitivity'])} of events (was 7.5%), earliest of all — but false-alarms"],
                 ["Perspective (§15)", "Homography: zones in metres for a tilted camera",
                  f"Near/far speed error removed; tilted-camera accuracy {pct(cs('tilt_scalar')['accuracy'])} → {pct(cs('tilt_homography')['accuracy'])}"],
                 ["Zone size (§15)", "Finer and non-uniform grids near the gate",
                  "Not faster: 1.5 m² zones could not calibrate; mixed sizes caused false alarms"]],
                [36 * mm, 62 * mm, CW - 98 * mm]),
          PageBreak()]

# ------------------------------------------------------------------ 2 how it works
story += [P("2. How the system works", "h1"),
          fig("pipeline.png", caption="Figure 1. Pipeline. Two signals per zone: pressure (top) and slowdown (bottom)."),
          table([["State", "Meaning", "Raised by"],
                 ["SAFE", "Nothing unusual in this zone", "—"],
                 ["WARNING", "People disagree about speed/direction far more than usual", "Pressure"],
                 ["STALLED", "Zone speed below 70% of its normal, with ≥ 4 people in it", "Slowdown"],
                 ["CRITICAL", "Very high pressure, or STALLED for 3 s without a break", "Either"]],
                [24 * mm, CW - 52 * mm, 28 * mm],
                extra=[("BACKGROUND", (0, 1), (0, 1), GOOD), ("BACKGROUND", (0, 2), (0, 2), WARN),
                       ("BACKGROUND", (0, 3), (0, 3), SER), ("BACKGROUND", (0, 4), (0, 4), CRIT),
                       ("TEXTCOLOR", (0, 1), (0, 4), colors.white)]),
          Spacer(1, 8),
          P("Why two signals?", "h2"),
          table([["Crowd situation", "Density ρ", "Var(v)", "Pressure ρ·Var(v)", "Slowdown", "Danger"],
                 ["Sparse, people wander", "low", "high", "low", "no", "safe"],
                 ["Dense queue, all same speed", "high", "low", "low", "no", "safe"],
                 ["Dense, some stopped, some pushing", "high", "high", "<b>HIGH</b>", "yes", "<b>danger</b>"],
                 ["Dense, totally stuck", "high", "≈ 0", "≈ 0 (misses it!)", "<b>YES</b>", "<b>danger</b>"]],
                [52 * mm, 20 * mm, 18 * mm, 32 * mm, 22 * mm, CW - 144 * mm]),
          P("Pressure alone calls a fully stuck jam “safe” (no motion → no variance). The slowdown signal covers that case.", "cap"),
          PageBreak()]

# ------------------------------------------------------------------ 3 measured
story += [P("3. How we measured (Step 0: a fair test)", "h1"),
          P("“Accuracy” means nothing until you say what counts as right. A system that never alarms is "
            "“100% accurate” on calm video. So every <b>clip</b> is scored:"),
          table([["Clip", "System's first alarm", "Counts as"],
                 ["Gate closes at time T", "before T", "✗ false alarm"],
                 ["Gate closes at time T", "between T and T + 10 s", "✓ caught"],
                 ["Gate closes at time T", "later than T + 10 s, or never", "✗ missed"],
                 ["Nothing happens", "any alarm", "✗ false alarm"],
                 ["Nothing happens", "no alarm", "✓ correct"]],
                [50 * mm, 70 * mm, CW - 120 * mm],
                extra=[("BACKGROUND", (2, 2), (2, 2), GOOD_BG), ("BACKGROUND", (2, 5), (2, 5), GOOD_BG),
                       ("BACKGROUND", (2, 1), (2, 1), BAD_BG), ("BACKGROUND", (2, 3), (2, 4), BAD_BG)]),
          Spacer(1, 4),
          P("<b>Accuracy = correct clips ÷ all clips.</b> Half the clips have an event, half don't, so "
            "“always alarm” and “never alarm” both score exactly 50%."),
          fig("scene.png", caption="Figure 2. Paired clips from the same random seed. Left: gate closed, people pile up. "
              "Right: the twin — same people, no gate. If both alarm at the same moment, the alarm was noise."),
          table([["Idea", "Why it matters"],
                 ["10-second deadline", "People are fully stuck 10 s after the gate closes; a later alarm is not a warning"],
                 ["Paired twin clips", "Separates real detections from noise (“lucky hits”)"],
                 ["Random event time (20–35 s)", "The system cannot learn “alarm at 20 s”"],
                 ["Dev clips vs test clips", "Tune on dev (seeds 0–39); run test (seeds 1000+) once at the end"]],
                [50 * mm, CW - 50 * mm]),
          PageBreak()]

# ------------------------------------------------------------------ 4 steps
story += [P("4. The six steps, one by one", "h1"),
          P("Each step: <b>problem → why → fix → proof</b>. Steps 1–3 fix the <i>measurements</i>; steps 4–5 fix the <i>decision</i>.", "p"),
          step_card(1, "Check that a signal exists before tuning",
                    "Thresholds were being tuned without knowing whether event and calm video even look different.",
                    "If the numbers look the same, no threshold can separate them.",
                    "Compare the 10 s after the gate closes with the same 10 s of the twin. Score with AUC "
                    "(0.5 = no difference, 1.0 = always different).",
                    f"Before: pressure AUC {auc['pressure'][BEFORE_TAG]:.2f}, density {auc['rho'][BEFORE_TAG]:.2f} — no signal. "
                    "So the problem was the measurement, not the threshold."),
          fig("auc.png", width=CW * 0.78, caption="Figure 3. Signal strength before and after. Slowdown was already strong; pressure only became useful after Step 3."),
          step_card(2, "Count people correctly in a jam",
                    "In the jam the true count rose 45 → 180+, but the detector stayed at ~40.",
                    "Touching people merge into one big blob; blobs over 400 px² were thrown away. "
                    "Grey gate barriers were also counted as ~27 people each.",
                    "A big blob now counts as (its area ÷ one person's area) and is split into that many centres. "
                    "Brightness cut-off moved so barriers are ignored.",
                    "Calm scene: 89% → 98–100% of people found. In the jam the count now rises with the truth."),
          fig("detector.png", width=CW * 0.82, caption="Figure 4. The old detector (grey) stays flat while people pile up. The rest of the gap is the "
              "simulator letting people overlap — no camera could count those."),
          step_card(3, "Measure speed over 1/3 second, in metres per second",
                    "Speed spread in calm video was ~60% higher than the truth.",
                    "Between two frames a person moves ~2 pixels. Positions are whole pixels, so 2.2 px looks like 2, 2, 3 … "
                    "That rounding noise was bigger than the real speed differences.",
                    "Compare frames 1/3 s apart: people move 10× further, the rounding error stays the same. "
                    "Speeds now in m/s; spread uses the full velocity vector (as in Helbing's formula).",
                    f"Walking speed 1.33 m/s measured vs 1.35 true. Pressure AUC {auc['pressure'][BEFORE_TAG]:.2f} → {auc['pressure']['2d_final']:.2f}."),
          fig("rounding.png", width=CW * 0.9, caption="Figure 5. Same person, same true speed (black line). Over one frame the "
              "measurement jumps between 30 and 45 px/s; over 1/3 s it stays within a few px/s."),
          step_card(4, "New alarm rules: compare each zone with its own normal",
                    "Even with clean measurements, the old rule alarmed on 18 of 20 calm clips.",
                    "Old rule: alarm at 1.6 × a zone's 90th percentile from 13 s of data — too little data, "
                    "and a zone's normal level drifts 2–3× within a minute.",
                    "<b>Pressure:</b> on a log scale vs the zone's median, alarm at 6 “typical wobbles”, the wobble measured "
                    "across all zones together. <b>Slowdown:</b> 2-s smoothed speed below 0.7 × normal with ≥ 4 people. "
                    "Everything timed in seconds, not frames.",
                    f"40 tuning clips: {pct(steps40['2c_decision']['accuracy'])}. 40 new clips: {pct(unseen['accuracy'])} "
                    "(the drop is normal: tuned numbers are optimistic)."),
          fig("slowdown.png", width=CW * 0.82, caption="Figure 6. The slowdown signal in one zone. Event clip (blue) falls below the "
              "alarm line after the gate closes; the twin (grey) never does."),
          step_card(5, "Learn “normal” only from frames you can measure",
                    "On a new clip, one zone alarmed the instant calibration ended — in the event clip and its twin.",
                    "That zone was nearly empty while learning. With < 3 people there is no speed spread, so it was recorded as 0; "
                    "the zone learned “normal pressure ≈ 0” and later ordinary traffic looked extreme.",
                    "Learn each zone's normal only from frames with ≥ 4 people; empty zones borrow the scene's typical value.",
                    f"All 80 dev clips: <b>{pct(A['accuracy'])}</b>, {A['false_alarms_per_hour']:.1f} false alarms/hour. "
                    "A unit test now reproduces this bug so it cannot come back."),
          Spacer(1, 10)]

# ------------------------------------------------------------------ 5 results
def cm(tag, title):
    rows = list(csv.DictReader(open(f"{EV}/dev_{tag}/clips_any.csv")))
    ev = [r for r in rows if r["truth_event"] == "True"]; calm = [r for r in rows if r["truth_event"] != "True"]
    n = lambda rs, o, w=None: sum(r["outcome"] == o and (w is None or r["why"] == w) for r in rs)
    t = Table([[C(title, "cellb"), C("<b>alarm in time</b>"), C("<b>alarm too early</b>"), C("<b>no / late alarm</b>")],
               [C(f"<b>40 event clips</b>"), C(f"<b>{n(ev, 'TP')}</b> caught"), C(f"<b>{n(ev, 'FP', 'early')}</b> false alarm"),
                C(f"<b>{n(ev, 'FN')}</b> missed")],
               [C(f"<b>40 calm clips</b>"), C(f"<b>{n(calm, 'FP')}</b> false alarm"), C("—"), C(f"<b>{n(calm, 'TN')}</b> correct")]],
              colWidths=[26 * mm, 20 * mm, 22 * mm, 20 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, LINE),
                           ("BACKGROUND", (1, 1), (1, 1), GOOD_BG), ("BACKGROUND", (3, 2), (3, 2), GOOD_BG),
                           ("BACKGROUND", (2, 1), (3, 1), BAD_BG), ("BACKGROUND", (1, 2), (1, 2), BAD_BG),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


ci = lambda s: f"{100 * s['accuracy_ci95'][0]:.0f}–{100 * s['accuracy_ci95'][1]:.0f}%"
story += [P("5. Results: the numbers that changed", "h1"),
          fig("before_after.png", width=CW * 0.8, caption="Figure 7. Same 80 clips (40 events + 40 twins), original code vs final code."),
          table([["Metric (80 clips)", "Before", "After", "Better is"],
                 ["Accuracy", pct(B["accuracy"]), f"<b>{pct(A['accuracy'])}</b>", "higher"],
                 ["95% confidence range of accuracy", ci(B), ci(A), "narrow & high"],
                 ["Events caught within 10 s (sensitivity)", pct(B["sensitivity"]), pct(A["sensitivity"]), "higher"],
                 ["Calm clips with no alarm (specificity)", pct(B["specificity"]), pct(A["specificity"]), "higher"],
                 ["Alarms that were real (precision)", pct(B["precision"]), pct(A["precision"]), "higher"],
                 ["False alarms per hour of calm video", f"{B['false_alarms_per_hour']:.0f}", f"{A['false_alarms_per_hour']:.1f}", "lower"],
                 ["Alarms before the event even started", str(B["early_false_alarms"]), str(A["early_false_alarms"]), "lower"],
                 ["“Lucky hits” (twin alarmed at same moment)", str(B["lucky_hits"]), str(A["lucky_hits"]), "lower"],
                 ["Median / 95th-percentile time to first alarm", f"{B['latency_median_s']:.1f} / {B['latency_p95_s']:.1f} s",
                  f"{A['latency_median_s']:.1f} / {A['latency_p95_s']:.1f} s", "lower, within 10 s"],
                 ["CRITICAL-level accuracy", pct(Bc["accuracy"]), pct(Ac["accuracy"]), "higher"]],
                [78 * mm, 30 * mm, 30 * mm, CW - 138 * mm],
                extra=[("BACKGROUND", (2, 1), (2, -1), BLUE_BG)]),
          P("The old system looks faster because many of its “catches” were noise that happened to land after the event. "
            "(On the first 40 clips alone the old code scored 37.5%; on all 80, 36.2%.)", "cap"),
          Table([[cm(BEFORE_TAG, "BEFORE"), cm("2d_final", "AFTER")]], colWidths=[CW / 2, CW / 2]),
          P("Figure 8. What happened on each of the 80 clips. Each row adds up to 40.", "cap"),
          callout(f"<b>Held-out check (§16):</b> on 80 clips with seeds the system never saw, run once with frozen settings, "
                  f"accuracy is <b>{pct(HO['accuracy'])}</b> (CI {ci(HO)}). The 97.5% above is a development number; "
                  f"{pct(HO['accuracy'])} is the one to quote."),
          Spacer(1, 6),
          fig("steps.png", width=CW * 0.78, caption="Figure 9. Accuracy after each step on the 40 tuning clips. Steps 2–3 alone don't raise accuracy: "
              "they make the signal real; Step 4's rules turn it into correct alarms."),
          fig("latency.png", width=CW * 0.78, caption="Figure 10. Time from gate closing to the first alarm, for every caught event."),
          PageBreak()]

# ------------------------------------------------------------------ 6 video
story += [P("6. Before vs after on video", "h1"),
          P("Tool: <font name='DVM'>src/compare_versions.py</font> runs the original and the new code on the same video."),
          fig("timeline_neg_0005.png", caption="Figure 11. Calm clip (nothing happens). Before: 5 false WARNINGs (amber). After: green all the way."),
          fig("timeline_pos_0005.png", caption="Figure 12. Same crowd, gate closes at 27.3 s. Before: alarm flickers on and off. "
              "After: one alarm that escalates (STALLED → CRITICAL) and stays."),
          fig("side_by_side.png", caption="Figure 13. One frame of the side-by-side video. Right panel: each zone shows n = people and "
              "v = speed (m/s). Zones next to the gate drop to 0.6–0.8 m/s while others stay at ~1.3 → STALLED."),
          PageBreak()]

# ------------------------------------------------------------------ 7 ablation
a = lambda t: pct(abl[t]["accuracy"])
story += [P("7. Which part does the work? (ablation)", "h1"),
          P("An <b>ablation</b> switches one part off and re-measures, to see what that part contributes."),
          fig("ablation.png", width=CW * 0.8),
          table([["Version", "Accuracy", "Events caught", "Calm clips quiet"],
                 ["Full system", a("2d_final"), pct(abl["2d_final"]["sensitivity"]), pct(abl["2d_final"]["specificity"])],
                 ["Slowdown only", a("abl_stall_only"), pct(abl["abl_stall_only"]["sensitivity"]), pct(abl["abl_stall_only"]["specificity"])],
                 ["Pressure only", a("abl_pressure_only"), pct(abl["abl_pressure_only"]["sensitivity"]), pct(abl["abl_pressure_only"]["specificity"])],
                 ["Full, speed over 1 frame", a("abl_flowdt0"), pct(abl["abl_flowdt0"]["sensitivity"]), pct(abl["abl_flowdt0"]["specificity"])]],
                [60 * mm, 35 * mm, 40 * mm, CW - 135 * mm]),
          Spacer(1, 8),
          callout("<b>What this means.</b> In these videos the <b>slowdown</b> signal does almost everything. Pressure never "
                  "false-alarms but catches few events. Likely reason: simulated people slow down and stop, but never "
                  "<i>push</i> — so the turbulence that pressure measures never happens. "
                  "<br/><b>For the teacher:</b> keep both signals; present slowdown as the early warning (agrees with Helbing); "
                  "don't claim pressure alone is better until a scene with pushing tests it. "
                  "<b>Section 14 runs that test.</b>", AMB_BG, WARN),
          PageBreak()]

# ------------------------------------------------------------------ 8 data sheet
rows = list(csv.DictReader(open("outputs/compare/pos_0005/after.csv")))
first = next(int(r["frame"]) for r in rows if r["state"] in ("STALLED", "CRITICAL"))
snap = [r for r in rows if int(r["frame"]) == first + 15 and int(r["zone"]) in range(18, 24)]
clips = list(csv.DictReader(open(f"{EV}/dev_2d_final/clips_any.csv")))
clip_rows = [r for r in clips if r["clip"] in ("pos_0000", "neg_0000", "pos_0005", "neg_0005", "pos_0023", "neg_0032", "pos_0033", "neg_0033")]

def stc(s):
    return {"SAFE": GOOD_BG, "WARNING": AMB_BG, "STALLED": colors.HexColor("#fde5da"), "CRITICAL": BAD_BG}.get(s, colors.white)

story += [P("8. Data sheet", "h1"),
          P("System datasheet", "h2"),
          table([["Item", "Value"],
                 ["Input", "Video file, ESP32-CAM MJPEG stream (VGA 640×480), RTSP or webcam"],
                 ["People detector", "YOLO11n (person class) on real video · blob detector on synthetic video"],
                 ["Motion", "Farneback dense optical flow, frames 1/3 s apart, image scaled to 35%"],
                 ["Zones", "Grid, e.g. 6×4 (synthetic, 36 m² each) or 4×3 (campus video, 12 m² each)"],
                 ["Outputs per zone", "count, density ρ (people/m²), speed (m/s), Var(v) (m²/s²), pressure (1/s²), state"],
                 ["Where outputs go", "CSV log per run · MQTT JSON · AWS IoT Core (topic crowd/CAM01/data)"],
                 ["Calibration", "First 200–250 frames (~13–17 s) of ordinary traffic"],
                 ["Alarm delay (synthetic)", f"median {A['latency_median_s']:.1f} s, 95th percentile {A['latency_p95_s']:.1f} s"],
                 ["False alarms (synthetic)", f"{A['false_alarms_per_hour']:.1f} per hour of calm video"],
                 ["Speed", "~46 frames/s on synthetic video (cloud CPU) · ~6 frames/s with YOLO at 1280 px on a laptop CPU (earlier version)"]],
                [38 * mm, CW - 38 * mm]),
          P("Parameter sheet (default settings)", "h2"),
          table([["Setting", "Value", "Meaning"],
                 ["--flow-dt", "0.33 s", "time between the two images compared for motion"],
                 ["--tau-p / --tau-v", "0.5 s / 2.0 s", "smoothing time for pressure / for speed and count"],
                 ["--k-warn / --k-crit", "6 / 8", "WARNING / CRITICAL at this many typical wobbles above normal"],
                 ["--stall-speed", "0.70", "STALLED below this fraction of the zone's normal speed"],
                 ["--min-people", "4", "fewest people in a zone for the slowdown test (and for learning normal)"],
                 ["--crit-stall-s", "3 s", "STALLED this long becomes CRITICAL"],
                 ["--persist-s", "1 s", "a condition must hold this long before the state changes"],
                 ["--calib-frames", "250 / 200", "learning period, synthetic / real video"]],
                [36 * mm, 26 * mm, CW - 62 * mm]),
          P("Raw data: per-zone log one second after the first alarm (clip pos_0005, bottom row of zones)", "h2"),
          table([["frame", "t (s)", "zone", "count", "ρ (/m²)", "speed (m/s)", "Var(v)", "pressure", "state"]] +
                [[r["frame"], r["t_s"], r["zone"], r["count"], r["rho"], r["mean_speed"], r["var_speed"], r["pressure"], r["state"]]
                 for r in snap],
                [16 * mm, 16 * mm, 14 * mm, 15 * mm, 18 * mm, 22 * mm, 22 * mm, 22 * mm, CW - 145 * mm],
                zebra=False, head_bg=INK2,
                extra=[("BACKGROUND", (8, i + 1), (8, i + 1), stc(r["state"])) for i, r in enumerate(snap)] +
                      [("FONTNAME", (0, 1), (-1, -1), "DVM"), ("FONTSIZE", (0, 1), (-1, -1), 7.4)]),
          CondPageBreak(75 * mm),
          P("Raw data: per-clip results from the evaluation (sample; includes both remaining failures)", "h2"),
          table([["clip", "event at (s)", "first alarm (s)", "delay (s)", "outcome"]] +
                [[r["clip"], r["event_s"] or "—", r["first_alarm_s"] or "—", r["latency_s"] or "—",
                  {"TP": "✓ caught", "TN": "✓ correct", "FP": "✗ false alarm", "FN": "✗ missed (late)"}[r["outcome"]]]
                 for r in clip_rows],
                [30 * mm, 30 * mm, 32 * mm, 26 * mm, CW - 118 * mm], zebra=False, head_bg=INK2,
                extra=[("BACKGROUND", (4, i + 1), (4, i + 1), GOOD_BG if r["outcome"] in ("TP", "TN") else BAD_BG)
                       for i, r in enumerate(clip_rows)]),
          PageBreak()]

# ------------------------------------------------------------------ 9 new?
story += [P("9. Is it a new technology?", "h1"),
          callout("<b>Short answer:</b> the <b>pieces</b> are known; what is new is <b>how they are combined and where they run</b>. "
                  "It is a new <i>system</i>, not a new law of physics."),
          Spacer(1, 6),
          table([["Part", "Already known (prior work)", "What we add"],
                 ["Crowd pressure ρ·Var(v)", "Helbing et al., Physical Review E 75, 046109 (2007), from Jamarat Bridge video", "Computed live, per zone, on an edge device, self-calibrating per site"],
                 ["Crowd counting with CNN / YOLO", "Very common (many papers, products)", "Not our claim — counting is only an input"],
                 ["Motion-based crowd anomaly detection", "Common (e.g. social-force anomaly detection, 2009)", "Two physical signals (pressure + flow breakdown) with interpretable states"],
                 ["Edge–cloud offloading", "Large literature: offload when the device is busy", "<b>Inverted rule:</b> offload only while SAFE; pull work back as risk rises"],
                 ["Alert during network loss", "Rarely measured in reviewed systems", "Alarm computed on the device, outside the offload branch (experiment still to do)"],
                 ["Evaluation", "Usually one video or mAP", "Paired event / no-event twin clips, “lucky hit” check, dev/test split"]],
                [40 * mm, 62 * mm, CW - 102 * mm]),
          P("Novelty claims, rated honestly", "h2"),
          table([["Claim", "Status today", "Strength"],
                 ["Per-zone, self-calibrating pressure + slowdown alarm on the edge", f"Built and measured ({pct(HO['accuracy'])} held-out, synthetic)", "Medium — combination of known parts"],
                 ["Risk-aware inverted offloading with on-device alert", "Designed, <b>not yet in code</b>", "Strongest — if built and shown under packet loss"],
                 ["Paired-twin evaluation protocol", "Built and used", "Useful method, small novelty"]],
                [70 * mm, 55 * mm, CW - 125 * mm],
                extra=[("BACKGROUND", (2, 1), (2, 1), AMB_BG), ("BACKGROUND", (2, 2), (2, 2), GOOD_BG),
                       ("BACKGROUND", (2, 3), (2, 3), FILL)]),
          P("“Not found in our survey” is not proof that nobody has done it. A formal prior-art search (Google Patents, IEEE Xplore, Scopus) is needed before claiming “first”.", "cap"),
          PageBreak()]

# ------------------------------------------------------------------ 10 patent
story += [P("10. Is it patentable?", "h1"),
          callout("<b>Short answer:</b> the formula and the software on their own — <b>very unlikely</b>. "
                  "A complete <b>system</b> with a clear technical effect (e.g. the alarm keeps working when the network fails, "
                  "only numbers leave the camera) — <b>possibly</b>, after a prior-art search. Not legal advice: ask VIT's IPR / patent cell.",
                  AMB_BG, WARN),
          Spacer(1, 6),
          table([["Test (Indian Patents Act, 1970)", "Our project", "Verdict"],
                 ["Novelty — not published anywhere before", "Pressure formula published in 2007; our combination not found in our survey", "Formula: no · System: maybe"],
                 ["Inventive step — not obvious to an expert", "Inverted offloading + on-device alert is not the usual design", "Arguable"],
                 ["Industrial application — can be used in practice", "Stations, stadiums, pilgrim sites, festivals", "Yes"],
                 ["Section 3(k) — no patents on maths, algorithms or “computer programme per se”", "Software alone falls here", "Must claim a system with a technical effect"]],
                [56 * mm, 72 * mm, CW - 128 * mm],
                extra=[("BACKGROUND", (2, 1), (2, 1), AMB_BG), ("BACKGROUND", (2, 2), (2, 2), AMB_BG),
                       ("BACKGROUND", (2, 3), (2, 3), GOOD_BG), ("BACKGROUND", (2, 4), (2, 4), BAD_BG)]),
          P("What a claim could look like (plain words)", "h2"),
          P("“A crowd-monitoring system in which a camera-side device computes, per zone, density, velocity spread and slowdown "
            "against baselines learned on site; raises alerts locally; sends only numeric metadata to the cloud; and moves "
            "computation to the cloud only while all zones are safe, pulling it back as risk rises, so that alerting continues "
            "when the network fails.”"),
          P("If you want to try", "h2"),
          table([["Step", "What to do"],
                 ["1. Don't publish yet", "Keep the repo private. Publishing a paper or open code before filing can destroy novelty."],
                 ["2. Prior-art search", "Google Patents, IEEE Xplore: “crowd pressure edge”, “crowd crush early warning”, “risk-aware offloading”."],
                 ["3. Build the strongest part", "Implement the offloading rule and run the packet-loss experiment — that is the technical effect."],
                 ["4. Provisional application", "India allows a provisional specification to fix the date; full specification within 12 months."],
                 ["5. Talk to VIT's IPR cell", "They advise on claims, costs (reduced fees for students/institutions) and ownership."]],
                [42 * mm, CW - 42 * mm]),
          Spacer(1, 6),
          P("Alternatives that are easier and still count: a <b>conference / IEEE paper</b> (after filing, if filing), or registering the software's <b>copyright</b>.", "p"),
          PageBreak()]

# ------------------------------------------------------------------ 11 improve
i11 = len(story)
story += [P(f"{SEC_IMPROVE}. How to improve it" + (" — updated after Stage 2" if PART2 else ""), "h1"),
          table([["#", "Improvement", "Why", "Effort", "Status (v2)"],
                 ["1", "Run the held-out test clips once", "Gives the number you can officially report", "Low", f"<b>Done</b> — {pct(HO['accuracy'])} (§16)"],
                 ["2", "Build the offloading scheduler + packet-loss test", "Second novelty claim; graded cloud part", "Medium", "Handled separately"],
                 ["3", "Realistic simulator (people can't overlap, they push)", "Tests pressure fairly; realistic density 4–6 /m²", "Medium", "<b>Done</b> (§13–14)"],
                 ["4", "Test on real pedestrian data (e.g. Jülich bottleneck experiments)", "Real people, known tracks", "Medium", "Open"],
                 ["5", "Head detection instead of whole body", "Bodies hide each other above ~4 /m²", "Medium", "Open (new sim renders heads)"],
                 ["6", "Perspective correction (homography)", "Far zones are bigger than they look", "Low", "<b>Done</b> (§15)"],
                 ["7", "Smaller zones near gates", "Crushes form in ~1 m², a 36 m² zone dilutes them", "Low", "<b>Done</b> — measured (§15)"],
                 ["8", "Benchmark on the Raspberry Pi", "Report frames/s and temperature", "Low", "Handled separately"],
                 ["9", "Forecast risk seconds ahead (CNN-LSTM)", "Earlier warning; CSV logs are training data", "High", "Open"],
                 ["10", "Operator dashboard", "Makes it usable by staff", "Medium", "Open"],
                 ["11", "Stop pressure false alarms at gate posts (new)", "§14: pressure alarms on harmless jostling", "Low–Medium", "Open — test on dev first"]],
                [8 * mm, 62 * mm, 58 * mm, 18 * mm, CW - 146 * mm],
                extra=[("BACKGROUND", (4, r), (4, r), GOOD_BG) for r in (1, 3, 6, 7)]),
          PageBreak()]

# ------------------------------------------------------------------ 12 limits + viva
story += [P(f"{SEC_LIMITS}. Limitations (say these yourself)" + (" — updated" if PART2 else ""), "h1"),
          table([["Limitation", "Why it matters"],
                 ["Tested on synthetic video only", f"{pct(HO['accuracy'])} held-out is about simulated bottlenecks, not real crowds"],
                 ["The realistic simulator lowers the full system to " + pct(NF["accuracy"]), "Pressure false-alarms on jostling at gate posts (§14); not tuned away"],
                 ["Simulator is a model", "Social-force pedestrians are disks with set parameters; real bodies, panic and falls differ"],
                 ["Whole-body YOLO on real footage", "Counts are approximate in dense real crowds; head detection still open"],
                 ["Homography tested on a synthetic tilt", "Real lenses add distortion; four floor points must be measured on site"],
                 ["Offloading scheduler not built here", "Second novelty claim is handled separately"]],
                [72 * mm, CW - 72 * mm]),
          P("Viva cheat sheet", "h1"),
          table([["If asked …", "Say …"],
                 ["What is your accuracy?", f"{pct(HO['accuracy'])} on 80 held-out synthetic clips run once (CI {ci(HO)}); 97.5% on the dev clips used for tuning."],
                 ["What did you change?", "Fixed the measurements (detector, speed over 1/3 s) and the alarm rules (each zone vs its own normal)."],
                 ["How do you know it's not luck?", "Each event clip has a twin with no event; tuning seeds and test seeds are separate; test was run once."],
                 ["Does crowd pressure work?", f"Only when people push. Old simulator: pressure caught 7.5% of events. Physics simulator: {pct(NP['sensitivity'])}, "
                  f"and it warns first (median {NP['latency_median_s']:.1f} s vs {NS['latency_median_s']:.1f} s) — but it also false-alarms on harmless jostling."],
                 ["Why did the full system drop on the new simulator?", f"Pressure WARNINGs on calm twins near the gate post: specificity {pct(NF['specificity'])}. "
                  f"CRITICAL-level accuracy stays {pct(NFc['accuracy'])}. We reported it rather than tune it away."],
                 ["What is the social-force model?", "Each person is pushed by a wish to reach the exit, kept from strangers by a repulsion, "
                  "and — when touching — by body compression and sliding friction (Helbing 1995, 2000)."],
                 ["Why radius 0.20–0.25 m, not 0.25–0.35?", "Disks that can't overlap pack at most 0.907/(πr²): 3.2 /m² at r = 0.3. Crush densities need ≤ 0.25 m."],
                 ["What does the homography do?", "Maps image pixels to floor metres with four measured points, so far and near people count the same."],
                 ["Why not mAP?", "mAP scores boxes. We score warnings: on time, and quiet when nothing happens."],
                 ["Is it new? Patentable?", "Known parts, new combination on the edge; software alone not patentable (Sec. 3(k)); a system with a technical effect maybe."]],
                [52 * mm, CW - 52 * mm]),
          Spacer(1, 8),
          P("Files: <font name='DVM'>UNDERSTAND.md</font> (plain-language guide) · <font name='DVM'>docs/ROADMAP.md</font> (full log) · "
            "<font name='DVM'>docs/results_heldout.md</font> (the number to quote) · <font name='DVM'>src/evaluate.py</font> (the fair test) · "
            "<font name='DVM'>src/make_crush_video.py</font> (physics simulator).", "small"),
          PageBreak()]

# ================================================================== v2 sections
from reportlab.lib.utils import ImageReader


def eqimg(name, scale=0.85, maxw=CW):
    path = os.path.join(FIG, f"eq_{name}.png")
    iw, ih = ImageReader(path).getSize()
    w = iw * 72 / 220 * scale
    h = ih * 72 / 220 * scale
    if w > maxw:
        h, w = h * maxw / w, maxw
    return Image(path, width=w, height=h)


def eqrow(name, text):
    """An equation with its plain-language meaning beside it."""
    t = Table([[eqimg(name, maxw=CW * 0.6), P(text, "cell")]], colWidths=[CW * 0.62, CW * 0.38])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def eqblock(name, text):
    """A long equation on its own line, explanation underneath."""
    return KeepTogether([eqimg(name), P(text, "cap")])


def vstat(rows, key, fn):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return fn(vals)


import numpy as _np
vd, vt = VAL["dev"], VAL["test"]
vpos = lambda v: [r for r in v if r["event_s"] is not None]
vneg = lambda v: [r for r in v if r["event_s"] is None]

# ------------------------------------------------------------------ 13 simulator
i13 = len(story)
story += [P("13. A realistic crowd simulator (with crush physics)", "h1"),
          callout("<b>Why:</b> in the old simulator people slow down and stop but <b>never push</b>, and they can stand "
                  "<b>on top of each other</b> (124 of 181 people overlapped in one jam). Crowd pressure measures the "
                  "turbulence that pushing creates, so the old scene could not test it. The new simulator, "
                  "<font name='DVM'>src/make_crush_video.py</font>, uses the <b>social-force model</b> (Helbing &amp; Molnár 1995; "
                  "Helbing, Farkas &amp; Vicsek 2000): bodies cannot pass through each other, contact compresses them, "
                  "and people behind a blocked gate keep pushing."),
          Spacer(1, 6),
          fig("old_vs_new_sim.png", caption="Figure 14. The same moment after the event. Left: old simulator — dots stop and pile "
              "on top of each other. Right: new simulator — shoulders (grey) touch and compress; heads (dark) stay apart, "
              "as an overhead camera would see them."),
          P("13.1 The physics, term by term", "h2"),
          P("Every person <i>i</i> is moved by Newton's second law. Four forces act on them:"),
          eqblock("sf_main", "Mass × acceleration = drive towards the exit + forces from every other person j + forces from every wall w."),
          eqblock("sf_pair", "Force between two people. n points from j to i (pushes them apart); t is sideways."),
          eqblock("sf_wall", "The same for a wall or the gate."),
          eqblock("sf_g", "g(x) is only non-zero when bodies actually touch (x = how deep they are pressed together)."),
          table([["Term", "What it means", "Everyday picture"],
                 ["m (v⁰e − v) / τ", "Each person wants to walk at speed v⁰ towards the exit; τ is how quickly they adjust", "Walking to the exit"],
                 ["A exp((r<sub>ij</sub> − d<sub>ij</sub>)/B)", "Keeps strangers apart before they touch; grows fast as the gap closes", "Personal space"],
                 ["k g(r<sub>ij</sub> − d<sub>ij</sub>)", "Body pushed back when compressed, like a stiff spring", "Being squeezed"],
                 ["κ g(·) (Δv·t) t", "Sliding friction between touching bodies — turns forward pushing into sideways shoving", "Rubbing shoulders, being shoved aside"]],
                [42 * mm, 92 * mm, CW - 134 * mm]),
          P("Pushing (impatience).", "h2"),
          eqblock("sf_impatience", "p = how stuck a person is (0 = walking freely, 1 = not moving). A stuck person tries to walk at "
                  "v<sub>max</sub>, so they push harder — this is what builds crush pressure behind the gate."),
          P("13.2 Parameters", "h2"),
          table([["Symbol", "Meaning", "Value", "Why"],
                 ["m", "mass", "80 kg", "adult"],
                 ["r", "body radius (half shoulder width)", "0.20–0.25 m (random)", "see 13.3 — needed to reach 4–6 /m²"],
                 ["τ", "relaxation time", "0.5 s", "Helbing et al. 2000"],
                 ["v⁰", "desired speed", "1.0–1.5 m/s (random)", "normal walking"],
                 ["v<sub>max</sub>", "desired speed when fully stuck", "2.0 m/s", "chosen by validation (13.5)"],
                 ["A, B", "social repulsion strength, range", "2000 N, 0.08 m", "Helbing et al. 2000"],
                 ["k", "body compression", "1.2 × 10⁵ kg/s²", "Helbing et al. 2000"],
                 ["κ", "sliding friction", "2.4 × 10⁵ kg/(m·s)", "Helbing et al. 2000"],
                 ["inflow", "arrivals per second", "7 /s (Poisson)", "chosen by validation (13.5)"]],
                [18 * mm, 58 * mm, 40 * mm, CW - 116 * mm]),
          P("13.3 Why the radius is 0.20–0.25 m (not 0.25–0.35)", "h2"),
          P("Disks that cannot overlap can only be packed so tightly. The densest packing (hexagonal) covers 90.7% of the floor:"),
          eqrow("packing", "With r = 0.30 m the maximum is 3.2 /m² — a crush (4–6 /m²) is physically impossible. "
                "With r = 0.20–0.25 m (shoulders 0.40–0.50 m wide) the maximum is 4.6–7.2 /m²."),
          fig("packing.png", width=CW * 0.75, caption="Figure 15. Maximum density vs body radius. Only radii up to ~0.25 m can reach the crush regime."),
          P("13.4 The scene and how it is run", "h2"),
          table([["Item", "Value"],
                 ["Area seen", "16 m × 9 m corridor, overhead camera, 60 px/m → 960 × 540 px, 15 frames/s, 60 s clips"],
                 ["People", "Enter on the left (Poisson, 7 /s), leave on the right; ~65 visible when calm"],
                 ["Gate", "At x = 11 m, 7 m wide. At a random time 20–35 s it narrows to 1.0 m over 2 s and stays narrow"],
                 ["Twin clip", "Same seed, same arrivals (drawn before the run), gate never narrows — identical until the event"],
                 ["Rendering", "Grey shoulders, dark heads (r = 0.10 m), drawn with sub-pixel accuracy"],
                 ["Integration", "Semi-implicit Euler, 14 steps per frame; neighbours found with a k-d tree (scipy)"],
                 ["Ground truth", "<font name='DVM'>&lt;clip&gt;_truth.csv</font>: per frame, per 1 m × 1 m zone — count, density, mean speed, "
                  "velocity variance, pressure, contact force"]],
                [30 * mm, CW - 30 * mm]),
          fig("sim_snapshots.png", caption="Figure 16. Left: before the event. Middle: 20 s after the gate narrows — a funnel-shaped crush. "
              "Right: the twin at the same moment."),
          eqrow("stability", "The time step is 30× shorter than the period of the body 'spring', so contacts stay stable."),
          P("13.5 Validation — before trusting any result", "h2"),
          P("Two scenario settings decide how hard people push: the arrival rate and v<sub>max</sub>. They were chosen "
            "<b>only</b> from the validation criteria (density 4–6 /m², no overlap, calm before the event), on one test seed, "
            "<b>before the warning pipeline saw any clip</b>:"),
          table([["Inflow, v<sub>max</sub>", "Peak density (2 m × 2 m) after event", "Deepest compression", "Decision"],
                 ["5.5 /s, 2.0 m/s", "3.75 /m²", "3.0 cm", "too low"],
                 ["<b>7.0 /s, 2.0 m/s</b>", "<b>4.25 /m²</b>", "<b>4.3 cm</b>", "<b>chosen: crush regime, gentlest compression</b>"],
                 ["7.0 /s, 3.0 m/s", "4.25 /m²", "5.5 cm", "harder pushing, not needed"],
                 ["8.5 /s, 3.0 m/s", "5.00 /m²", "5.2 cm", "more than needed"]],
                [36 * mm, 56 * mm, 34 * mm, CW - 126 * mm],
                extra=[("BACKGROUND", (0, 2), (-1, 2), GOOD_BG)]),
          Spacer(1, 6),
          fig("sim_validation.png", width=CW * 0.86, caption="Figure 17. Ground truth for one event clip (blue) and its twin (grey). "
              "Density enters the crush regime after the gate narrows; velocity variance and pressure rise sharply; "
              "contact force is exactly zero before the event and in the twin, and kilonewtons after."),
          table([["Check (all clips)", "Dev (80 clips)", "Held-out (80 clips)", "Required"],
                 ["Peak density after event, densest 1 m²", f"{vstat(vpos(vd), 'post_peak1', min):.0f}–{vstat(vpos(vd), 'post_peak1', max):.0f} /m²",
                  f"{vstat(vpos(vt), 'post_peak1', min):.0f}–{vstat(vpos(vt), 'post_peak1', max):.0f} /m²", "≥ 4"],
                 ["Peak density after event, 2 m × 2 m", f"{vstat(vpos(vd), 'post_peak2', min):.2f}–{vstat(vpos(vd), 'post_peak2', max):.2f} /m²",
                  f"{vstat(vpos(vt), 'post_peak2', min):.2f}–{vstat(vpos(vt), 'post_peak2', max):.2f} /m²", "4–6"],
                 ["Contact force before the event", f"{vstat(vd, 'pre_contact', max):.0f} N", f"{vstat(vt, 'pre_contact', max):.0f} N", "≈ 0"],
                 ["Contact force after the event (median of peaks)", f"{vstat(vpos(vd), 'post_contact', _np.median) / 1000:.1f} kN",
                  f"{vstat(vpos(vt), 'post_contact', _np.median) / 1000:.1f} kN", "large"],
                 ["Deepest body compression", f"{vstat(vd, 'max_comp_cm', max):.1f} cm", f"{vstat(vt, 'max_comp_cm', max):.1f} cm", "a few cm"],
                 ["Closest centres, × (r<sub>i</sub> + r<sub>j</sub>)", f"{vstat(vd, 'min_ratio', min):.3f}", f"{vstat(vt, 'min_ratio', min):.3f}", "> 0.85 (no overlap)"]],
                [62 * mm, 36 * mm, 36 * mm, CW - 134 * mm]),
          P("All checks pass on every clip (<font name='DVM'>python src/validate_crush_sim.py --clips data/eval_crush/dev</font>).", "cap"),
          CondPageBreak(120 * mm)]

# ------------------------------------------------------------------ 14 pressure
fi_new = first_ind["New simulator"]; fi_old = first_ind["Old simulator"]
story += [P("14. Does crowd pressure work when people push?", "h1"),
          callout(f"<b>Answer: yes — but it brings false alarms.</b> When people push, pressure goes from catching "
                  f"<b>7.5%</b> of events to <b>{pct(NP['sensitivity'])}</b>, and it warns <b>first</b> "
                  f"(median {NP['latency_median_s']:.1f} s after the gate narrows, vs {NS['latency_median_s']:.1f} s for slowdown). "
                  f"But it also fires on harmless jostling at the gate post in calm clips, so the full system's accuracy "
                  f"<b>falls</b> to {pct(NF['accuracy'])}. Nothing was re-tuned: these are the frozen settings.", AMB_BG, WARN),
          Spacer(1, 6),
          P("The comparison asked for", "h2"),
          table([["Signal", "Old simulator", "New simulator", "Change"],
                 ["Pressure AUC (measured)", f"{auc2['old_measured']['pressure']:.2f}", f"{auc2['new_measured']['pressure']:.2f}", "about the same"],
                 ["Pressure-only accuracy", pct(abl['abl_pressure_only']['accuracy']), pct(NP['accuracy']), "better"],
                 ["Pressure-only events caught", pct(abl['abl_pressure_only']['sensitivity']), f"<b>{pct(NP['sensitivity'])}</b>", "<b>10× more</b>"],
                 ["Slowdown-only accuracy", pct(abl['abl_stall_only']['accuracy']), pct(NS['accuracy']), "better"],
                 ["Full system accuracy", pct(abl['2d_final']['accuracy']), f"<b>{pct(NF['accuracy'])}</b>", "<b>worse</b> (pressure false alarms)"]],
                [56 * mm, 32 * mm, 32 * mm, CW - 120 * mm],
                extra=[("BACKGROUND", (2, 3), (3, 3), GOOD_BG), ("BACKGROUND", (2, 5), (3, 5), BAD_BG)]),
          Spacer(1, 6),
          fig("pressure_question.png", width=CW * 0.85, caption="Figure 18. Old vs new simulator, same evaluation, same frozen settings."),
          fig("first_indicator.png", width=CW * 0.85, caption=f"Figure 19. Which signal raised the first alarm on the 40 event clips. "
              f"Old simulator: slowdown {fi_old.get('STALLED', 0)}, pressure {fi_old.get('WARNING', 0)}. New simulator: pressure "
              f"{fi_new.get('WARNING', 0)}, slowdown {fi_new.get('STALLED', 0)}, and {fi_new.get('before event', 0)} clips that alarmed before the event."),
          fig("latency_compare.png", width=CW * 0.8, caption="Figure 20. Each dot is one event clip. Pressure warns about 2.6 s before slowdown."),
          P("Is the signal there at all? (AUC, from §4 Step 1)", "h2"),
          fig("auc_v2.png", width=CW * 0.85, caption="Figure 21. Ground truth (green) shows every signal separates event from calm perfectly in the "
              "new simulator. The camera pipeline (blue) recovers density and slowdown perfectly and pressure at 0.96."),
          P("Full results on the new simulator (80 dev clips, frozen settings)", "h2"),
          table([["Metric", "Full system (any alarm)", "Full system (CRITICAL only)", "Slowdown only", "Pressure only"],
                 ["Accuracy", f"<b>{pct(NF['accuracy'])}</b>", pct(NFc['accuracy']), pct(NS['accuracy']), pct(NP['accuracy'])],
                 ["95% CI", ci(NF), ci(NFc), ci(NS), ci(NP)],
                 ["Events caught", pct(NF['sensitivity']), pct(NFc['sensitivity']), pct(NS['sensitivity']), pct(NP['sensitivity'])],
                 ["Calm clips quiet", pct(NF['specificity']), pct(NFc['specificity']), pct(NS['specificity']), pct(NP['specificity'])],
                 ["False alarms / hour", f"{NF['false_alarms_per_hour']:.0f}", f"{NFc['false_alarms_per_hour']:.0f}",
                  f"{NS['false_alarms_per_hour']:.0f}", f"{NP['false_alarms_per_hour']:.0f}"],
                 ["Median / P95 delay", f"{NF['latency_median_s']:.1f} / {NF['latency_p95_s']:.1f} s", f"{NFc['latency_median_s']:.1f} / {NFc['latency_p95_s']:.1f} s",
                  f"{NS['latency_median_s']:.1f} / {NS['latency_p95_s']:.1f} s", f"{NP['latency_median_s']:.1f} / {NP['latency_p95_s']:.1f} s"]],
                [32 * mm, 38 * mm, 40 * mm, 34 * mm, CW - 144 * mm]),
          P("Why the full system drops", "h2"),
          P(f"All {NF['FP'] - NF['early_false_alarms']} false alarms on calm twins are pressure WARNINGs, and most are in the zone next to "
            "the lower gate post. Even with the gate wide open, people squeeze past its edge and their velocities disagree — "
            "real velocity variance with <b>zero contact force</b>. Thirteen seconds of calibration does not see enough of this "
            "to learn it is normal. Pressure cannot tell <i>jostling</i> from <i>crushing</i> on its own; slowdown and density can."),
          P("What we did <b>not</b> do: tune thresholds on these clips to make the number look better. Ideas to try on the dev "
            "clips next (then confirm on held-out): require density above normal together with pressure; a longer calibration; "
            "count pressure only as CRITICAL when slowdown agrees.", "p"),
          P(f"Held-out (run once, 80 new clips): full system <b>{pct(HC['accuracy'])}</b> (CI {ci(HC)}), "
            f"CRITICAL-only {pct(HCc['accuracy'])}, events caught {pct(HC['sensitivity'])}, calm clips quiet {pct(HC['specificity'])}.", "p"),
          callout("<b>For the report:</b> the physics claim survives in a sharper form. Pressure is the <b>earliest</b> warning "
                  "when a crowd is pushed, as Helbing found — but on its own it is not <b>specific</b>. The two-indicator design "
                  "is needed in both regimes: slowdown carries the quiet-but-stuck case, pressure the pushing case."),
          CondPageBreak(110 * mm)]

# ------------------------------------------------------------------ 15 geometry
TS, TH = cs("tilt_scalar"), cs("tilt_homography")
G12, GG = cs("grid12x8"), cs("grid_gate")
rs = rowspeed
story += [P("15. Perspective correction and zone size", "h1"),
          P("15.1 Perspective correction (homography)", "h2"),
          P("A CCTV camera looks down at an angle, so far people look small and far floor looks short. One "
            "'pixels per metre' number is right only for a camera looking straight down. A <b>homography</b> maps every "
            "image pixel to its true floor position, using four floor points whose positions are measured on site "
            "(tile corners, a doorway)."),
          eqblock("homography", "H is a 3 × 3 matrix found from the four point pairs (cv2.findHomography). The division makes far pixels "
                  "cover more floor than near ones."),
          eqblock("homography_v", "Speed: map where a person is now and where they were 1/3 s ago, then subtract — in metres. "
                  "Each zone is a square in metres; its area is the part the camera actually sees."),
          P("Use: <font name='DVM'>--homography \"u,v,X,Y;u,v,X,Y;…\"</font> (or a .json file) and zone edges in metres with "
            "<font name='DVM'>--grid-x / --grid-y</font>. Without it, the single-scale <font name='DVM'>--px-per-m</font> / "
            "<font name='DVM'>--auto-scale</font> path is used, unchanged (logs are byte-identical to before)."),
          fig("tilt_pair.png", caption="Figure 22. The same tilted clip (made with <font name='DVM'>src/make_tilted_view.py</font>: "
              "far edge at 50% of the frame width), zones drawn by the pipeline."),
          fig("speed_by_row.png", width=CW * 0.82, caption="Figure 23. Calm walking speed by distance from the camera, 40 twin clips."),
          KeepTogether(table([["Tilted camera (80 dev clips)", "Far-row speed", "Near-row speed", "Accuracy", "Events caught", "Calm quiet", "Median delay"],
                 ["Overhead reference", f"{rs['overhead camera (reference)'][0]:.2f} m/s", f"{rs['overhead camera (reference)'][-1]:.2f} m/s",
                  pct(NF['accuracy']), pct(NF['sensitivity']), pct(NF['specificity']), f"{NF['latency_median_s']:.1f} s"],
                 ["Single scale (45 px/m)", f"{rs['tilted, single scale 45 px/m'][0]:.2f} m/s", f"{rs['tilted, single scale 45 px/m'][-1]:.2f} m/s",
                  pct(TS['accuracy']), pct(TS['sensitivity']), pct(TS['specificity']), f"{TS['latency_median_s']:.1f} s"],
                 ["Homography", f"{rs['tilted, homography'][0]:.2f} m/s", f"{rs['tilted, homography'][-1]:.2f} m/s",
                  pct(TH['accuracy']), pct(TH['sensitivity']), pct(TH['specificity']), f"{TH['latency_median_s']:.1f} s"]],
                [40 * mm, 22 * mm, 22 * mm, 22 * mm, 24 * mm, 22 * mm, CW - 152 * mm])),
          callout(f"<b>The homography fixes speed and raises accuracy by {100 * (TH['accuracy'] - TS['accuracy']):.0f} points</b> "
                  f"({pct(TS['accuracy'])} → {pct(TH['accuracy'])}; calm clips quiet {pct(TS['specificity'])} → {pct(TH['specificity'])}). "
                  "We expected per-zone comparison to cancel a scale error, so that accuracy would barely move. It does not cancel: with one "
                  "scale, far pixel-zones cover much more floor than near ones, hold more people and fluctuate differently, which "
                  "breaks the 'all zones wobble alike' assumption behind the pooled spread s — the same lesson as zone size below. "
                  "Equal floor-area zones restore it."),
          P("15.2 Zone size", "h2"),
          P("A crush forms in about 1 m², but a 6 m² zone averages it with calmer floor. We compared three layouts on the "
            "80 dev clips of the new simulator, same frozen settings:"),
          fig("zone_size.png", caption="Figure 24. Accuracy and warning time for three zone layouts."),
          KeepTogether(table([["Layout", "Zone size", "Accuracy", "Events caught", "Calm quiet", "False alarms/h", "Median / P95 delay"],
                 ["6 × 4 grid (default)", "6 m²", pct(NF['accuracy']), pct(NF['sensitivity']), pct(NF['specificity']),
                  f"{NF['false_alarms_per_hour']:.0f}", f"{NF['latency_median_s']:.1f} / {NF['latency_p95_s']:.1f} s"],
                 ["12 × 8 grid", "1.5 m²", pct(G12['accuracy']), pct(G12['sensitivity']), pct(G12['specificity']),
                  f"{G12['false_alarms_per_hour']:.0f}", f"{G12['latency_median_s']:.1f} / {G12['latency_p95_s']:.1f} s"],
                 ["Gate strips (non-uniform)", "1–9 m²", pct(GG['accuracy']), pct(GG['sensitivity']), pct(GG['specificity']),
                  f"{GG['false_alarms_per_hour']:.0f}", f"{GG['latency_median_s']:.1f} / {GG['latency_p95_s']:.1f} s"]],
                [36 * mm, 18 * mm, 20 * mm, 24 * mm, 20 * mm, 24 * mm, CW - 142 * mm])),
          fig("grid_gate.png", width=CW * 0.7, caption="Figure 25. Non-uniform zones: 1 m strips at the gate (x = 8–12 m), large zones elsewhere "
              "(<font name='DVM'>--grid-x 0,4,8,9,10,11,12,16 --grid-y 0,2.25,3.5,4.5,5.5,6.75,9</font>)."),
          callout("<b>Smaller zones did not make warnings faster — and the reasons matter.</b><br/>"
                  f"<b>12 × 8 (1.5 m²): {pct(G12['accuracy'])}, but for the wrong reason.</b> At 0.6 people/m² a 1.5 m² zone "
                  "almost never holds 4 people, so <b>no zone could calibrate</b> (0% of zone-frames had ≥ 4 people). "
                  "The system fell back to defaults: the pressure alarm was effectively off, and slowdown became a fixed "
                  f"'below 0.7 m/s with ≥ 4 people' rule. Quiet and correct, but slow (median {G12['latency_median_s']:.1f} s vs "
                  f"{NF['latency_median_s']:.1f} s). The code now prints a loud warning when this happens.<br/>"
                  f"<b>Gate strips (1–9 m²): {pct(GG['accuracy'])}.</b> All 32 first false alarms on calm clips came from small "
                  "2.25 m² zones at the gate posts. The 'typical wobble' s is pooled over all zones, which assumes they "
                  "fluctuate alike; a zone averaging fewer people swings more (variance of a mean ∝ 1/N), so its normal "
                  "swings look extreme. Mixed zone sizes break that assumption.<br/>"
                  "<b>Lesson:</b> zone size must match the crowd's density so each zone holds several people in calm "
                  "conditions; with mixed sizes, the spread must be estimated per zone size.", AMB_BG, WARN),
          P("15.3 No regression", "h2"),
          P(f"After all code changes, the original 80 dev clips (old simulator, default settings) score "
            f"<b>{pct(REG['accuracy'])}</b> — unchanged from 97.5%. Spot checks showed the per-zone logs are byte-identical "
            f"to the frozen version. Unit tests: 9 pass, including three new ones for the homography and uneven zones."),
          PageBreak()]

# ------------------------------------------------------------------ 16 held-out
ho_rows = [r for r in csv.DictReader(open(f"{EV}/test_heldout/clips_any.csv")) if r["outcome"] in ("FP", "FN")]
story += [P("16. Held-out results — the number to quote", "h1"),
          callout(f"<b>{pct(HO['accuracy'])}</b> (95% CI {ci(HO)}) on 80 clips with seeds 1000–1039 that were never used for "
                  "tuning, run <b>once</b> with the settings frozen at commit 82bee63. Details: "
                  "<font name='DVM'>docs/results_heldout.md</font>."),
          Spacer(1, 6),
          P("<font name='DVM'>python src/evaluate.py --split test --clips 40 --tag heldout</font>", "small"),
          Spacer(1, 4),
          table([["Metric", "Held-out (seeds 1000–1039)", "Dev (seeds 0–39)"],
                 ["Accuracy", f"<b>{pct(HO['accuracy'])}</b>", pct(A['accuracy'])],
                 ["95% confidence interval", ci(HO), ci(A)],
                 ["Events caught within 10 s", pct(HO['sensitivity']), pct(A['sensitivity'])],
                 ["Calm clips with no alarm", pct(HO['specificity']), pct(A['specificity'])],
                 ["Precision", pct(HO['precision']), pct(A['precision'])],
                 ["False alarms per hour", f"{HO['false_alarms_per_hour']:.1f}", f"{A['false_alarms_per_hour']:.1f}"],
                 ["Median / P95 time to first alarm", f"{HO['latency_median_s']:.1f} / {HO['latency_p95_s']:.1f} s",
                  f"{A['latency_median_s']:.1f} / {A['latency_p95_s']:.1f} s"],
                 ["CRITICAL-only accuracy", pct(HOc['accuracy']), pct(Ac['accuracy'])]],
                [70 * mm, 50 * mm, CW - 120 * mm],
                extra=[("BACKGROUND", (1, 1), (1, -1), BLUE_BG)]),
          P("Held-out is 1.3 points below dev — the normal optimism of tuned numbers; the intervals overlap almost completely.", "cap"),
          P("The three failures", "h2"),
          table([["Clip", "Outcome", "Event at", "First alarm"]] +
                [[r["clip"], {"FP": "false alarm" + (" (early)" if r["why"] == "early" else ""), "FN": "missed (late)"}[r["outcome"]],
                  (r["event_s"] + " s") if r["event_s"] else "—", r["first_alarm_s"] + " s"] for r in ho_rows],
                [36 * mm, 50 * mm, 40 * mm, CW - 126 * mm], zebra=False,
                extra=[("BACKGROUND", (1, i + 1), (1, i + 1), BAD_BG) for i in range(len(ho_rows))]),
          P("pos_1011 and its twin neg_1011 alarmed at the same moment — noise in that crowd, not the event.", "cap"),
          P("Held-out on the new physics simulator (also run once)", "h2"),
          table([["Metric", "Full system (any alarm)", "Full system (CRITICAL only)"],
                 ["Accuracy", f"<b>{pct(HC['accuracy'])}</b>", pct(HCc['accuracy'])],
                 ["95% CI", ci(HC), ci(HCc)],
                 ["Events caught", pct(HC['sensitivity']), pct(HCc['sensitivity'])],
                 ["Calm clips quiet", pct(HC['specificity']), pct(HCc['specificity'])],
                 ["Median / P95 delay", f"{HC['latency_median_s']:.1f} / {HC['latency_p95_s']:.1f} s",
                  f"{HCc['latency_median_s']:.1f} / {HCc['latency_p95_s']:.1f} s"]],
                [60 * mm, 55 * mm, CW - 115 * mm]),
          P("Same pattern as the dev clips (§14): every alarm level catches events, but pressure false alarms on calm clips "
            "lower the any-alarm accuracy.", "cap"),
          PageBreak()]

# ------------------------------------------------------------------ Appendix A equations
iA = len(story)
story += [P("Appendix A. Every equation, step by step", "h1"),
          P("In the order the system uses them. Symbols: z = zone, i = person, t = time, N = number of people."),
          P("A.1 Measuring (each frame)", "h2"),
          eqrow("density", "<b>Density.</b> People counted in zone z, divided by the zone's floor area."),
          eqrow("velocity", "<b>Velocity.</b> Optical flow gives each person's movement over 1/3 s, converted from pixels to "
                "metres (the flow image is scaled by s<sub>flow</sub> = 0.35)."),
          eqrow("variance", "<b>Velocity spread.</b> How much people in the zone disagree about speed <i>and</i> direction."),
          eqrow("pressure", "<b>Crowd pressure</b> (Helbing 2007): dense <i>and</i> disagreeing."),
          P("A.2 Deciding (each zone, each frame)", "h2"),
          eqrow("ema", "<b>Smoothing.</b> A running average that forgets over τ seconds (0.5 s for pressure, 2 s for speed). "
                "α uses the real time between frames, so 6 fps and 15 fps behave the same."),
          eqblock("zscore", "<b>How unusual is the pressure?</b> Compared on a log scale with the zone's own normal level m<sub>z</sub> "
                  "(learned in calibration from frames with ≥ 4 people). s is the typical wobble, pooled over all zones; "
                  "MAD = median absolute deviation; 1.4826 makes it comparable to a standard deviation."),
          eqrow("stall", "<b>Slowdown.</b> Smoothed speed below 70% of the zone's normal, with people present, for 1 second."),
          eqrow("states", "<b>States.</b> Every condition must hold for its time before the zone escalates."),
          P("A.3 Scoring (the fair test)", "h2"),
          eqrow("accuracy", "TP = event caught within 10 s; TN = calm clip with no alarm; FP = alarm before the event or on a calm "
                "clip; FN = event missed or caught late."),
          eqblock("wilson", "<b>95% confidence interval</b> (Wilson) for a proportion p̂ from n clips: the range the true accuracy "
                  "probably lies in."),
          eqrow("auc", "<b>AUC</b>: chance that a random event window scores higher than a random calm window."),
          P("A.4 Simulating (social force)", "h2"),
          eqblock("sf_main", "Newton's law for each person: drive + people + walls."),
          eqblock("sf_pair", "Repulsion, compression and sliding friction between two people."),
          eqblock("sf_wall", "The same for walls and the gate."),
          eqblock("sf_g", "Contact only when bodies touch."),
          eqblock("sf_impatience", "Pushing: stuck people try harder."),
          eqrow("packing", "Densest packing of non-overlapping bodies."),
          eqrow("stability", "Time step vs the contact spring's period."),
          P("A.5 Geometry", "h2"),
          eqblock("homography", "Image pixel (u, v) → floor position (X, Y) in metres."),
          eqblock("homography_v", "Velocity and zone area on the floor."),
          PageBreak()]

# ------------------------------------------------------------------ Appendix B log
story += [P("Appendix B. What we did, in order", "h1"),
          table([["#", "Step", "Command / file", "Result"],
                 ["1", "Built a fair test (paired clips, scoring)", "src/evaluate.py", f"Original code: {pct(B['accuracy'])}"],
                 ["2", "Checked for a signal before tuning", "src/separability.py", "Pressure AUC 0.51: no signal"],
                 ["3", "Fixed the detector (merged blobs, barriers)", "src/crowd_risk.py detect_blob", "Detection 89% → 98–100%"],
                 ["4", "Velocity over 1/3 s, m/s, vector variance", "--flow-dt 0.33", "Pressure AUC → 0.94"],
                 ["5", "New decision rules (RiskEstimator)", "src/crowd_risk.py", "Tuning clips 100%, unseen 90%"],
                 ["6", "Baselines from measurable frames only", "RiskEstimator.calibrate", f"Dev 80 clips: {pct(A['accuracy'])}"],
                 ["7", "Ablation", "--stall-speed 0 / --k-warn 99", "Slowdown carries the accuracy"],
                 ["8", "Before/after video tool", "src/compare_versions.py", "Side-by-side videos"],
                 ["9", "Held-out test, once", "evaluate.py --split test", f"<b>{pct(HO['accuracy'])}</b>"],
                 ["10", "Social-force simulator", "src/make_crush_video.py", "4–6+ /m², no overlap"],
                 ["11", "Simulator validation", "src/validate_crush_sim.py", "All 160 clips pass"],
                 ["12", "Evaluation on the new simulator + ablation", "evaluate.py --sim crush", f"Pressure catches {pct(NP['sensitivity'])}; full {pct(NF['accuracy'])}"],
                 ["13", "Ground-truth signal check", "separability.py --truth", "All signals AUC 1.00"],
                 ["14", "Homography option", "crowd_risk.py --homography", "Near/far speed error removed"],
                 ["15", "Tilted-camera test clips", "src/make_tilted_view.py", f"Accuracy {pct(TS['accuracy'])} → {pct(TH['accuracy'])}"],
                 ["16", "Finer and non-uniform zones", "--grid 12x8, --grid-x/--grid-y", f"{pct(G12['accuracy'])} / {pct(GG['accuracy'])}"],
                 ["17", "Regression check", "evaluate.py (old simulator)", f"{pct(REG['accuracy'])} — unchanged"],
                 ["18", "Held-out on the new simulator, once", "evaluate.py --sim crush --split test", pct(HC['accuracy'])],
                 ["19", "Output videos", "outputs/crush_raw / _annotated / _compare.mp4", "Generated, H.264"]],
                [8 * mm, 62 * mm, 58 * mm, CW - 128 * mm]),
          Spacer(1, 6),
          P("Rules kept throughout: measure before and after every change; tune only on dev seeds (0–39); run test seeds "
            "(1000+) once; report negative results; no claim about real crowds.", "small")]




class Doc(BaseDocTemplate):
    """Records the page of every section heading, for the contents list
    and the PDF bookmarks."""
    headings = []

    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name == "h1":
            self.headings.append((fl.getPlainText(), self.page + PAGE_OFFSET))


def build(flowables):
    Doc.headings = []
    doc = Doc(OUT, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=14 * mm, bottomMargin=16 * mm,
              title="Crowd Crush Early Warning — Improvement Report" + (" (Part 2: Stage 2)" if PART2 else ""),
              author="Aswin Menon et al.", subject="BECE 355L project")
    doc.addPageTemplates([PageTemplate("p", [Frame(M, 16 * mm, CW, H - 30 * mm, id="f")], onPage=on_page)])
    doc.build(flowables)
    return list(Doc.headings)


if PART2:
    import copy
    body = story[i13:iA] + story[i11:i13] + story[iA:]

    def intro(pages):
        """Part 2's opening page. pages: heading -> page (empty on pass 1)."""
        def pg(prefix):
            return next((str(v) for k, v in pages.items() if k.startswith(prefix)), "—")
        return [
            P("Part 2 — Stage 2: what we did next", "title"), Spacer(1, 3),
            P("Pages 1–16 are the Stage 1 report, unchanged. This part adds everything done after it: the held-out "
              "test, a physics-based crush simulator, the test of whether crowd pressure works when people push, "
              "perspective correction and zone size — and every equation used.", "sub"),
            Spacer(1, 8),
            tiles([(pct(HO["accuracy"]), "held-out accuracy — 80 unseen clips, run once"),
                   (f"7.5% → {pct(NP['sensitivity'])}", "events caught by pressure alone, once people push"),
                   (f"{pct(TS['accuracy'])} → {pct(TH['accuracy'])}", "tilted camera: single scale → homography")]),
            Spacer(1, 8),
            P("Stage 2 at a glance", "h2"),
            table([["Task", "What we did", "Result", "Page"],
                   ["Held-out test", "Ran 80 never-seen clips once, settings frozen",
                    f"<b>{pct(HO['accuracy'])}</b> (CI {ci(HO)}) — the number to quote", pg("16.")],
                   ["Realistic simulator", "Social-force physics: bodies touch, compress and push",
                    "6–7 people/m² peaks, no overlap, zero contact before the event", pg("13.")],
                   ["Pressure test", "Same evaluation on the physics clips",
                    f"Pressure catches {pct(NP['sensitivity'])} of events and warns first — but false-alarms; "
                    f"full system {pct(NF['accuracy'])}", pg("14.")],
                   ["Perspective", "Homography: zones in metres for a tilted camera",
                    f"Speed error removed; accuracy {pct(TS['accuracy'])} → {pct(TH['accuracy'])}", pg("15.")],
                   ["Zone size", "Finer and non-uniform grids near the gate",
                    "Not faster: small zones could not calibrate; mixed sizes caused false alarms", pg("15.")],
                   ["No regression", "Old clips re-run after all changes", f"{pct(REG['accuracy'])}; all 80 logs byte-identical", pg("15.")]],
                  [30 * mm, 52 * mm, CW - 96 * mm, 14 * mm]),
            P("What this updates in Part 1", "h2"),
            table([["Part 1 said", "Now", "Page"],
                   ["“Test clips not yet run” (§12)", f"Run once: <b>{pct(HO['accuracy'])}</b> held-out", pg("16.")],
                   ["Pressure alone catches 7.5% of events (§7)", f"Because simulated people never pushed. With pushing: {pct(NP['sensitivity'])}", pg("14.")],
                   ["Improvements 1, 3, 6, 7 open (§11)", "Done — see the updated plan", pg(SEC_IMPROVE + ".")],
                   ["Limitations and viva cheat sheet (§12)", "Updated with the Stage 2 results", pg(SEC_LIMITS + ".")]],
                  [70 * mm, CW - 84 * mm, 14 * mm]),
            Spacer(1, 6),
            P("Section numbers, figure numbers and page numbers continue from Part 1. The full contents of both "
              "parts are on the cover; the PDF also has clickable bookmarks.", "small"),
            PageBreak()]

    # build until the page numbers quoted on the intro page stop moving
    pages = {}
    for _ in range(4):
        heads = build(intro(pages) + copy.deepcopy(body))
        if dict(heads) == pages:
            break
        pages = dict(heads)
    json.dump(heads, open(os.path.join(S, "part2_headings.json"), "w"), indent=1)
else:
    build(story)
print("wrote", OUT)
