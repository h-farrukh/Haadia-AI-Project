"""
slide2.py - CS877 Deliverable 2 deck (6 slides, 5 min) built directly onto template.pptx.
Order fixed by the brief:
 1 paper+status | 2 method | 3 reproduction results | 4 mismatches | 5 novelty | 6 next plan
Run:
  python Scripts/slide2.py  ->  Graphs/slides.pptx   (export to PDF, name it RegNo_Name.pdf)
Needs in Graphs/: template.pptx (or in CWD/ROOT), log_screenshot.png (YOUR run log, date+time visible).
"""
import os
import time
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---- EDIT ME
NAME_LINE = "[Your name]  ·  [RegNo]  ·  CS877  ·  25 Nov 2026"
STATUS = "PARTIALLY REPRODUCED"     # Fully reproduced / Partially reproduced / Not yet reproduced
RES = [
    ("M0 (3-modal ResNet)", 2.83, 1.40),
    ("RFR (15 HI pts)", 3.10, 1.66),
    ("2-modal", 3.81, 1.98),
    ("1-modal", 4.66, 2.25),
    ("CNN (no shortcuts)", 3.76, 1.40),
    ("FNN", 3.21, 1.40),
    ("LSTM", 3.29, 1.39),
    ("Fixed LR", 6.28, 1.40),
]

T0 = time.time()
ROOT = Path(os.environ.get("PROJ", r"C:\Haadia AI Project"))
G = ROOT / "Graphs"
OUT = G / "slides2.pptx"

# Locate template.pptx in Graphs/, ROOT, or current working directory
TEMPLATE_CANDIDATES = [G / "template.pptx", ROOT / "template.pptx", Path("template.pptx")]
TEMPLATE = next((p for p in TEMPLATE_CANDIDATES if p.exists()), TEMPLATE_CANDIDATES[0])

# Canva minimalist palette accents for any supplemental boxes/tables
PLUM = RGBColor.from_string("1B0912")
TAUPE = RGBColor.from_string("6E6568")
CREAM = RGBColor.from_string("FAF8F3")
SOFT = RGBColor.from_string("F2EDE4")
BORDER = RGBColor.from_string("D8D2C7")
CORAL = RGBColor.from_string("9E2A2B")
WHITE = RGBColor.from_string("FFFFFF")


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def set_text_preserve_style(shape, lines, size_pt=None, bold=None, color=None):
    """Replaces text in a Canva shape while preserving its original font family, color, and alignment."""
    if not shape.has_text_frame:
        return
    if isinstance(lines, str):
        lines = [lines]
    tf = shape.text_frame
    tf.word_wrap = True

    # Snapshot style from first run
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0] if p0.runs else None
    font_name = r0.font.name if (r0 and r0.font.name) else "Calibri"
    font_size = Pt(size_pt) if size_pt else (r0.font.size if (r0 and r0.font.size) else Pt(16))
    font_bold = bold if bold is not None else (r0.font.bold if r0 else False)
    font_color = color
    if font_color is None and r0 and r0.font.color and r0.font.color.type is not None:
        try:
            font_color = r0.font.color.rgb
        except AttributeError:
            font_color = PLUM

    # Clear existing text cleanly
    for p in tf.paragraphs:
        for r in p.runs:
            r.text = ""

    for idx, line in enumerate(lines):
        item = {"t": line} if isinstance(line, str) else line
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = p0.alignment
        if idx > 0:
            p.space_before = Pt(4)
        run = p.runs[0] if (idx == 0 and p.runs) else p.add_run()
        run.text = item["t"]
        run.font.name = font_name
        run.font.size = Pt(item["size"]) if "size" in item else font_size
        run.font.bold = item.get("bold", font_bold)
        c = item.get("color", font_color)
        if c is not None:
            run.font.color.rgb = c


def find_shapes_by_text(slide, needle, exact=False):
    matches = []
    n_low = needle.lower()
    for sh in slide.shapes:
        if sh.has_text_frame:
            txt = sh.text_frame.text.strip()
            if (exact and txt.lower() == n_low) or (not exact and n_low in txt.lower()):
                matches.append(sh)
    # Sort top-to-bottom, left-to-right for deterministic ordering
    matches.sort(key=lambda s: (round(s.top / 100000), round(s.left / 100000)))
    return matches


def delete_slide(prs, idx):
    rId = prs.slides._sldIdLst[idx].rId
    prs.part.drop_rel(rId)
    del prs.slides._sldIdLst[idx]


def add_pic_or_placeholder(slide, name, x, y, w, h):
    p = G / name
    if not p.exists():
        box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        box.fill.solid()
        box.fill.fore_color.rgb = SOFT
        box.line.color.rgb = BORDER
        box.line.width = Pt(1)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para = tf.paragraphs[0]
        para.alignment = PP_ALIGN.CENTER
        r = para.add_run()
        r.text = f"[missing] {name}\n(screenshot of YOUR run log,\ndate + time visible)"
        r.font.size = Pt(13)
        r.font.color.rgb = TAUPE
        log(f"  MISSING {name}")
        return
    iw, ih = Image.open(p).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    slide.shapes.add_picture(str(p), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def build():
    if not TEMPLATE.exists():
        raise FileNotFoundError(f"Could not find template.pptx in {TEMPLATE_CANDIDATES}")

    prs = Presentation(str(TEMPLATE))
    log(f"Loaded {TEMPLATE} ({len(prs.slides)} slides)")

    # Remove trailing "THANK YOU" slide (slide index 6) so the deck is strictly 6 slides
    if len(prs.slides) > 6:
        for idx in range(len(prs.slides) - 1, 5, -1):
            delete_slide(prs, idx)

    # ================================================================
    # SLIDE 1: Paper + Status (Template Slide 1 - Title Cover)
    # ================================================================
    s1 = prs.slides[0]
    for sh in find_shapes_by_text(s1, "MULTI-MODAL FRAMEWORK"):
        set_text_preserve_style(
            sh,
            "MULTI-MODAL FRAMEWORK FOR BATTERY STATE OF HEALTH EVALUATION USING OPEN-SOURCE EV DATA",
            size_pt=32,
        )
    for sh in find_shapes_by_text(s1, "By Me"):
        set_text_preserve_style(
            sh,
            [
                {"t": f"STATUS: {STATUS}   ·   Target Table 2: 2.83 ± 0.093% MAPE", "bold": True, "size": 16},
                {"t": "Liu et al. · Nature Communications 16, 1137 (2025)   |   " + NAME_LINE, "size": 14},
            ],
        )
    for sh in find_shapes_by_text(s1, "AI/ML Project"):
        set_text_preserve_style(
            sh,
            "296 vehicles · 48,235 samples · M0 & ablations on random (A) & by-vehicle (B) splits",
            size_pt=13,
        )

    # ================================================================
    # SLIDE 2: Method (Template Slide 2 - WHY / 01..04 Grid)
    # ================================================================
    s2 = prs.slides[1]
    for sh in find_shapes_by_text(s2, "WHY", exact=True):
        set_text_preserve_style(sh, "METHOD", size_pt=32)

    step_headers = [
        ("01. Work", "01. 2D Voltage Map"),
        ("02. Timeline", "02. 1D Sequences"),
        ("03. Time", "03. 15 HI Points"),
        ("04. Results", "04. Fusion & SOH"),
    ]
    for old_h, new_h in step_headers:
        for sh in find_shapes_by_text(s2, old_h):
            set_text_preserve_style(sh, new_h, size_pt=18)

    lorems_s2 = find_shapes_by_text(s2, "Lorem ipsum")
    method_bodies = [
        "V_c (1 × 96 × 96) across 3.90–4.05 V charging window → 2D ResNet (k=5) → 64-d embedding.",
        "Q_HI (cumulative charge) & T_HI (pack temp), 2 × 151 → 1D ResNet (k=30) → 64-d embedding.",
        "15 engineered health-indicator points → Multi-Layer Perceptron (MLP) → 64-d embedding.",
        "Concat 192-d → FC 64 → SOH = Ca / 155 Ah (2.9M params). Warm-up 2e-5→1.1e-4, then × e^-0.05/ep.",
    ]
    for sh, body in zip(lorems_s2, method_bodies):
        set_text_preserve_style(sh, body, size_pt=14)

    # ================================================================
    # SLIDE 3: Reproduction Results (Template Slide 3 - DATA TABLE)
    # ================================================================
    s3 = prs.slides[2]
    for sh in find_shapes_by_text(s3, "DATA TABLE"):
        set_text_preserve_style(sh, "REPRODUCTION RESULTS (MAPE %)", size_pt=26)

    # Replace template's small 5x4 table with full 9x4 reproduction table in the exact same position
    old_tables = [sh for sh in s3.shapes if sh.has_table]
    if old_tables:
        t_shape = old_tables[0]
        tx, ty, tw, th = t_shape.left, t_shape.top, t_shape.width, t_shape.height
        s3.shapes._spTree.remove(t_shape._element)
    else:
        tx, ty, tw, th = Inches(0.8), Inches(1.5), Inches(6.8), Inches(4.2)

    tbl_shape = s3.shapes.add_table(len(RES) + 1, 4, tx, ty, Inches(6.9), Inches(4.1))
    tbl = tbl_shape.table
    col_widths = [Inches(2.8), Inches(1.3), Inches(1.3), Inches(1.5)]
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = w

    headers = ["Model (Split A)", "Paper %", "Ours %", "Gap"]
    table_rows = [headers] + [
        [name, f"{p:.2f}", f"{o:.2f}", f"{o - p:+.2f} ({(o - p) / p * 100:+.0f}%)"]
        for name, p, o in RES
    ]
    for r_idx, row_vals in enumerate(table_rows):
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = PLUM if r_idx == 0 else (CREAM if r_idx % 2 == 1 else WHITE)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name = "Calibri"
            run.font.size = Pt(13)
            run.font.bold = (r_idx == 0 or c_idx == 0)
            run.font.color.rgb = WHITE if r_idx == 0 else PLUM

    # Place run-log screenshot on the right side of Slide 3
    add_pic_or_placeholder(s3, "log_screenshot.png", 8.0, 1.5, 4.6, 3.8)

    # Populate bottom text boxes with ordering conclusion & setup differences
    lorems_s3 = find_shapes_by_text(s3, "Lorem ipsum")
    caveat_texts = [
        "Ordering M0 < 2-modal < 1-modal reproduces; absolute values differ due to BMS SOC labels (5 seeds M0, 1–3 ablations).",
        "Differs from paper: BMS SOC vs OEM OCV–SOC table · 296/300 vehicles · Adam, MSE, batch 64, min-max [ASSUMPTION] · bottom-10% low-SOH.",
    ]
    for sh, txt in zip(lorems_s3, caveat_texts):
        set_text_preserve_style(sh, txt, size_pt=12)

    # ================================================================
    # SLIDE 4: Mismatches (Template Slide 4 - METHODOLOGY)
    # ================================================================
    s4 = prs.slides[3]
    for sh in find_shapes_by_text(s4, "METHODOLOGY"):
        set_text_preserve_style(sh, "MISMATCHES & ROOT CAUSES", size_pt=28)

    for sh in find_shapes_by_text(s4, "Method 1"):
        set_text_preserve_style(sh, "01. Absolute MAPE Gap & Leakage", size_pt=17)
    for sh in find_shapes_by_text(s4, "Method 2"):
        set_text_preserve_style(sh, "02. By-Vehicle Split (B) & Unstated Details", size_pt=17)

    lorems_s4 = find_shapes_by_text(s4, "Lorem ipsum")
    mismatch_texts = [
        [
            {"t": "• Absolute numbers: RFR 1.66% vs paper 3.10%. OEM OCV–SOC table is private, so BMS SOC is used for Ca labels (unresolved).", "size": 13},
            {"t": "• Backbone & LR gaps vanish: ResNet ≈ CNN ≈ FNN ≈ LSTM (1.39–1.40%). Random 80/20 split (A) leaks vehicles across train/test.", "size": 13},
        ],
        [
            {"t": "• Split B diagnosis: M0 jumps 1.40 → 3.63% (58% of squared error is per-vehicle bias vs 4% in A); RFR beats neural models (2.04%).", "size": 13},
            {"t": "• Unstated details: Optimizer, loss, batch size & scaling omitted → chose Adam, MSE, batch 64, min-max [ASSUMPTION].", "size": 13},
        ],
    ]
    for sh, lines in zip(lorems_s4, mismatch_texts):
        set_text_preserve_style(sh, lines)

    # ================================================================
    # SLIDE 5: Novelty (Template Slide 5 - DATA ANALYSIS + Bar Chart)
    # ================================================================
    s5 = prs.slides[4]
    for sh in find_shapes_by_text(s5, "DATA ANALYSIS"):
        set_text_preserve_style(sh, "NOVELTY: SORT 96 CELLS PER STEP", size_pt=26)
    for sh in find_shapes_by_text(s5, "Project Contents"):
        set_text_preserve_style(sh, "Protocol B (By-Vehicle Split) MAPE %", size_pt=15)

    # Update the native Canva Bar Chart with Protocol B results
    charts_s5 = [sh.chart for sh in s5.shapes if sh.has_chart]
    if charts_s5:
        ch = charts_s5[0]
        cd = CategoryChartData()
        cd.categories = ["M0", "2D-sorted", "1-modal", "2-modal", "RFR"]
        cd.add_series("MAPE %", (3.63, 2.47, 2.30, 2.12, 2.04))
        ch.replace_data(cd)

    # Map the 4 horizontal blocks (ANALYSIS / IDEAS / RESEARCH / VALUES) + bottom caption
    card_updates = [
        ("ANALYSIS", "HYPOTHESIS", "M0 memorizes vehicle cell indices in the 96×96 map; sorting cells per step strips identity."),
        ("IDEAS", "EXPERIMENT", "Identical M0 architecture & params; sorted 2D voltage map evaluated under unseen-vehicle split B."),
        ("RESEARCH", "RESULT", "MAPE drops 3.63 → 2.47%; per-vehicle bias share drops 58% → 36% (Split A cost: 1.40 → 1.72%)."),
        ("VALUES", "LIMITATION", "Still trails 2-modal (2.12%) & RFR (2.04%): 2D map adds no net gain yet on unseen vehicles."),
    ]
    lorems_s5 = find_shapes_by_text(s5, "Lorem ipsum")
    for idx, (old_title, new_title, body_txt) in enumerate(card_updates):
        for sh in find_shapes_by_text(s5, old_title, exact=True):
            set_text_preserve_style(sh, new_title, size_pt=15)
        if idx < len(lorems_s5):
            set_text_preserve_style(lorems_s5[idx], body_txt, size_pt=12)

    # Remaining bottom Lorem ipsum on Slide 5 -> 2024+ Related Work comparison
    if len(lorems_s5) > 4:
        set_text_preserve_style(
            lorems_s5[4],
            "2024+ Literature: Ma et al. (Energies, Mar 2026) propose Vehicles-Out splits; Zhang et al. (155 Ah fleet, 1.31% ensemble) use label confidence. Ours isolates & fixes 2D cell-index leakage.",
            size_pt=12,
        )

    # ================================================================
    # SLIDE 6: Next Plan (Template Slide 6 - WORK SCHEDULE)
    # ================================================================
    s6 = prs.slides[5]
    for sh in find_shapes_by_text(s6, "WORK SCHEDULE"):
        set_text_preserve_style(sh, "NEXT PLAN (DEADLINE 5 DEC 2026)", size_pt=28)

    schedule = [
        ("Week 1", "by 24 Nov", "CHECKPOINT", "Upload PDF, repo link, logs & dated run screenshot."),
        ("Week 2", "26 – 28 Nov", "GROUP VAL", "Group-validation runs (M0, 2D-sorted); raise Split B to 10 seeds."),
        ("Week 3", "29 Nov – 1 Dec", "INVARIANCE", "Test cell-permutation aug, per-vehicle norm & NN+RFR ensemble."),
        ("Week 4", "2 – 3 Dec", "ABLATIONS", "Sweep LR/batch; run RNN & exp-only LR; verify OCV label anchors."),
        ("Week 5", "4 – 5 Dec", "FINALIZE", "Complete Table 2 reproduction, final report & submission."),
        ("Week 6", "Contingency", "GPU BUFFER", "Dates tentative depending on cluster queue & GPU runtime."),
    ]
    milestone_keys = ["RESEARCH", "START", "TRAINING", "DATA", "RESULTS", "PRESENTATION"]
    for (wk_old, date_new, tag_new, desc_new), m_old in zip(schedule, milestone_keys):
        for sh in find_shapes_by_text(s6, wk_old, exact=True):
            set_text_preserve_style(sh, date_new, size_pt=14)
        for sh in find_shapes_by_text(s6, m_old, exact=True):
            set_text_preserve_style(
                sh,
                [
                    {"t": tag_new, "bold": True, "size": 13},
                    {"t": desc_new, "size": 11},
                ],
            )

    G.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    log(f"saved {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()