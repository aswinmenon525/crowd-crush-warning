"""
Join the Stage 1 report (unchanged) and Part 2 into one PDF.

    python docs/report/build_report.py --part2      # makes docs/report/part2.pdf
    python docs/report/combine.py                   # makes the combined report

Pages 1-16 are docs/Improvement_Report.pdf exactly as it was. The only
addition to them is a contents box drawn into the empty lower third of
the cover, listing both parts with page numbers. Part 2 follows from
page 17. Every section gets a clickable PDF bookmark.
"""
import io
import json
import os
import sys

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

S = os.path.dirname(os.path.abspath(__file__))
PART1 = "docs/Improvement_Report.pdf"
PART2 = os.path.join(S, "part2.pdf")
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/Improvement_Report_Combined.pdf"

PART1_SECTIONS = ["1. Summary in one page", "2. How the system works",
                  "3. How we measured", "4. The six steps", "5. Results",
                  "6. Before vs after on video", "7. Which part does the work",
                  "8. Data sheet", "9. Is it a new technology", "10. Is it patentable",
                  "11. How to improve it", "12. Limitations"]

INK = colors.HexColor("#0b0b0b"); INK2 = colors.HexColor("#52514e")
BLUE = colors.HexColor("#2a78d6"); FILL = colors.HexColor("#f3f2ef")
LINE = colors.HexColor("#dcdbd6")


def find_pages(reader, titles):
    """First page (1-based) whose text has a line starting with the title."""
    out = []
    for t in titles:
        for i, page in enumerate(reader.pages):
            lines = [l.strip() for l in page.extract_text().splitlines()]
            if i > 0 and any(l.startswith(t) for l in lines):
                out.append((t, i + 1))
                break
        else:
            raise SystemExit(f"section not found in Part 1: {t}")
    return out


def short(title):
    return (title.replace(" — updated after Stage 2", " (updated)")
                 .replace(" (say these yourself) — updated", " (updated)")
                 .replace(" (with crush physics)", "")
                 .replace(" — the number to quote", "")
                 .replace(", step by step", "").replace(", in order", ""))


def cover_overlay(p1, p2, n_total):
    pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
    W, H = A4
    M = 16 * mm
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    x0, y0, w, h = M, 20 * mm, W - 2 * M, 74 * mm
    c.setFillColor(FILL); c.setStrokeColor(LINE)
    c.rect(x0, y0, w, h, fill=1, stroke=1)
    c.setFillColor(BLUE); c.rect(x0, y0, 1.1 * mm, h, fill=1, stroke=0)
    c.setFillColor(INK); c.setFont("DVB", 10.5)
    c.drawString(x0 + 6 * mm, y0 + h - 8 * mm, f"Combined edition · {n_total} pages")
    c.setFont("DV", 8); c.setFillColor(INK2)
    c.drawString(x0 + 6 * mm, y0 + h - 13 * mm,
                 "Part 1 (pages 1–16) is the Stage 1 report, unchanged. Part 2 (from page 17) adds Stage 2.")
    colw = (w - 12 * mm) / 2
    for k, (head, items) in enumerate((("PART 1 · STAGE 1", p1), ("PART 2 · STAGE 2", p2))):
        x = x0 + 6 * mm + k * colw
        y = y0 + h - 21 * mm
        c.setFont("DVB", 8); c.setFillColor(BLUE); c.drawString(x, y, head)
        y -= 5 * mm
        for title, page in items:
            c.setFont("DV", 7.6); c.setFillColor(INK)
            c.drawString(x, y, short(title)[:58])
            c.setFillColor(INK2)
            c.drawRightString(x + colw - 6 * mm, y, str(page))
            y -= 4.3 * mm
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def main():
    r1, r2 = PdfReader(PART1), PdfReader(PART2)
    if len(r1.pages) != 16:
        raise SystemExit(f"expected the 16-page Stage 1 report, got {len(r1.pages)} pages")
    p1 = find_pages(r1, PART1_SECTIONS)
    p2 = [(t, p) for t, p in json.load(open(os.path.join(S, "part2_headings.json")))
          if t != "Viva cheat sheet"]
    n_total = len(r1.pages) + len(r2.pages)

    w = PdfWriter()
    for page in r1.pages:
        w.add_page(page)
    for page in r2.pages:
        w.add_page(page)
    w.pages[0].merge_page(cover_overlay(p1, p2, n_total))

    top1 = w.add_outline_item("Part 1 — Stage 1 (original report)", 0)
    w.add_outline_item("Cover", 0, parent=top1)
    for t, p in p1:
        w.add_outline_item(t, p - 1, parent=top1)
    top2 = w.add_outline_item("Part 2 — Stage 2 (what we did next)", 16)
    w.add_outline_item("Stage 2 at a glance", 16, parent=top2)
    for t, p in json.load(open(os.path.join(S, "part2_headings.json"))):
        w.add_outline_item(t, p - 1, parent=top2)
    w.add_metadata({"/Title": "Crowd Crush Early Warning — Improvement Report (Stage 1 + Stage 2)",
                    "/Author": "Aswin Menon et al.", "/Subject": "BECE 355L project"})
    with open(OUT, "wb") as fh:
        w.write(fh)
    print(f"wrote {OUT}: {n_total} pages (Part 1: 16, Part 2: {len(r2.pages)})")


if __name__ == "__main__":
    main()
