"""
slide.py - CS877 Deliverable 2 deck (6 slides, 5 min). Order fixed by the brief:
 1 paper+status | 2 method | 3 reproduction results | 4 mismatches | 5 novelty | 6 next plan
  python Scripts/slide.py  ->  Graphs/slides.pptx   (export to PDF, name it RegNo_Name.pdf)
Needs in Graphs/: log_screenshot.png (YOUR run log, date+time visible). Missing figures become placeholders.
"""
import os, time
from pathlib import Path
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image

try:
    from palette import TEAL, CORAL, NAVY, PURPLE, GOLD, NAVY2, GREY, BG
except ImportError:
    TEAL, CORAL, NAVY, PURPLE, GOLD, NAVY2, GREY, BG = "2A9D8F", "E76F51", "264653", "8E7DBE", "E9C46A", "5B7580", "6B7B83", "FAF8F3"
TEAL, CORAL, NAVY, PURPLE, GOLD, NAVY2, GREY, BG = [c.lstrip("#") for c in (TEAL, CORAL, NAVY, PURPLE, GOLD, NAVY2, GREY, BG)]
WHITE, LINE, SOFT = "FFFFFF", "E3DED3", "FBF1D2"

# ---- EDIT ME
NAME_LINE = "[Your name]  ·  [RegNo]  ·  CS877  ·  25 Nov 2026"
STATUS = "PARTIALLY REPRODUCED"     # Fully reproduced / Partially reproduced / Not yet reproduced
# (label, paper MAPE %, ours MAPE %) - protocol A = paper's random 80/20 sample split
RES = [("M0 (3-modal ResNet)", 2.83, 1.40), ("RFR (15 HI pts)", 3.10, 1.66), ("2-modal", 3.81, 1.98),
       ("1-modal", 4.66, 2.25), ("CNN (no shortcuts)", 3.76, 1.40), ("FNN", 3.21, 1.40),
       ("LSTM", 3.29, 1.39), ("Fixed LR", 6.28, 1.40)]

T0 = time.time()
ROOT = Path(os.environ.get("PROJ", r"C:\Haadia AI Project"))
G = ROOT / "Graphs"
OUT = G / "slides.pptx"
FONT = "Calibri"
L, C = PP_ALIGN.LEFT, PP_ALIGN.CENTER


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
n_slide = [0]


def tb(s, x, y, w, h, paras, size=18, color=NAVY, bold=False, align=L, anchor=MSO_ANCHOR.TOP, space=6):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    if isinstance(paras, (str, dict)):
        paras = [paras]
    for i, p in enumerate(paras):
        p = {"t": p} if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment, para.space_after = align, Pt(p.get("space", space))
        r = para.add_run()
        r.text = p["t"]
        f = r.font
        f.size, f.bold, f.name = Pt(p.get("size", size)), p.get("bold", bold), FONT
        f.color.rgb = rgb(p.get("color", color))
    return box


def rect(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        r.adjustments[0] = radius
    r.fill.solid()
    r.fill.fore_color.rgb = rgb(fill)
    if line:
        r.line.color.rgb, r.line.width = rgb(line), Pt(1)
    else:
        r.line.fill.background()
    r.shadow.inherit = False
    return r


def new(title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    n_slide[0] += 1
    if title:
        rect(s, 0.6, 0.4, 0.12, 0.65, GOLD, shape=MSO_SHAPE.RECTANGLE)
        tb(s, 0.85, 0.3, 11.9, 0.85, title, size=28, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        tb(s, 12.2, 7.1, 0.8, 0.3, str(n_slide[0]), size=11, color=GREY, align=PP_ALIGN.RIGHT)
    return s


def pic(s, name, x, y, w, h):
    p = G / name
    if not p.exists():
        rect(s, x, y, w, h, "EEEAE0", "B8B2A3")
        tb(s, x, y, w, h, f"[missing]\n{name}\n(screenshot of YOUR run log,\ndate + time visible)", size=14,
           color=GREY, align=C, anchor=MSO_ANCHOR.MIDDLE)
        log(f"  MISSING {name}")
        return
    iw, ih = Image.open(p).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    s.shapes.add_picture(str(p), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def bullets(s, x, y, w, h, lines, size=18, color=NAVY, space=8):
    tb(s, x, y, w, h, [{"t": "•  " + t} if isinstance(t, str) else t for t in lines], size=size, color=color, space=space)


def grid(s, x, y, widths, rowh, rows, size=14, hrow=0.45):
    cy = y
    for r, row in enumerate(rows):
        h = hrow if r == 0 else rowh
        cx = x
        for c, (w, t) in enumerate(zip(widths, row)):
            rect(s, cx, cy, w, h, NAVY if r == 0 else WHITE, LINE, shape=MSO_SHAPE.RECTANGLE)
            tb(s, cx + 0.03, cy, w - 0.06, h, t, size=size, bold=(r == 0 or c == 0),
               color=WHITE if r == 0 else NAVY, anchor=MSO_ANCHOR.MIDDLE)
            cx += w
        cy += h


# ================================================================ 1 paper + status
s = new(None)
rect(s, 0, 0, 13.333, 7.5, NAVY, shape=MSO_SHAPE.RECTANGLE)
rect(s, 0.9, 1.3, 0.15, 1.7, GOLD, shape=MSO_SHAPE.RECTANGLE)
tb(s, 1.25, 1.1, 11.3, 1.2, "Multi-modal framework for battery state-of-health evaluation using open-source EV data",
   size=34, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
tb(s, 1.25, 2.4, 11, 0.6, "Liu et al.  ·  Nature Communications 16, 1137  ·  2025", size=22, color="C9D6DA")
tb(s, 1.25, 3.35, 11, 0.5, "Main result being reproduced (Table 2)", size=16, color=GOLD, bold=True)
tb(s, 1.25, 3.8, 11, 0.7, "3-modal ResNet: MAPE 2.83 ± 0.093 %, beating SVR / RFR / GPR (3.10 – 3.34 %)", size=22, color=WHITE)
rect(s, 1.25, 4.8, 5.6, 0.8, GOLD)
tb(s, 1.25, 4.8, 5.6, 0.8, "STATUS: " + STATUS, size=22, bold=True, color=NAVY, align=C, anchor=MSO_ANCHOR.MIDDLE)
tb(s, 1.25, 5.8, 11.3, 0.9,
   "Since Deliverable 1: full fleet extracted (296 vehicles, 48,235 samples), M0 and ablations trained under the "
   "paper's split and a by-vehicle split, and a fix for what that split exposed.", size=17, color="C9D6DA")
tb(s, 1.25, 6.8, 11, 0.4, NAME_LINE, size=13, color="C9D6DA")

# ================================================================ 2 method
s = new("The method: three inputs, three branches, one SOH")
rows = [("2D cell-voltage map  V_c", "1 × 96 × 96  →  ResNet (k=5)", TEAL),
        ("1D sequences  Q_HI, T_HI", "2 × 151  →  ResNet (k=30)", CORAL),
        ("15 HI points", "15  →  MLP", NAVY)]
for i, (a, b, c) in enumerate(rows):
    y = 1.5 + i * 1.15
    rect(s, 0.6, y, 4.7, 0.98, WHITE, c)
    tb(s, 0.8, y + 0.04, 4.4, 0.45, a, size=18, bold=True, color=c)
    tb(s, 0.8, y + 0.5, 4.4, 0.45, b, size=15, color=GREY)
    rect(s, 5.4, y + 0.3, 0.55, 0.4, c, shape=MSO_SHAPE.RIGHT_ARROW)
    tb(s, 5.95, y + 0.27, 0.9, 0.45, "64-d", size=13, color=GREY)
rect(s, 7.0, 2.05, 2.6, 1.5, NAVY)
tb(s, 7.0, 2.05, 2.6, 1.5, ["concat 192", "FC 64 → 1"], size=18, bold=True, color=WHITE, align=C, anchor=MSO_ANCHOR.MIDDLE, space=2)
rect(s, 9.75, 2.6, 0.6, 0.4, GOLD, shape=MSO_SHAPE.RIGHT_ARROW)
rect(s, 10.5, 2.2, 2.2, 1.2, GOLD)
tb(s, 10.5, 2.2, 2.2, 1.2, "SOH", size=30, bold=True, color=NAVY, align=C, anchor=MSO_ANCHOR.MIDDLE)
tb(s, 7.0, 3.75, 5.7, 0.5, "Config M0: 2.9 M parameters, residual shortcuts in both branches", size=15, color=GREY)
tb(s, 0.6, 5.1, 12.2, 0.5, "Label:   SOH = Ca / 155 Ah,   Ca = ∫ I dt / (SOC_e − SOC_s)   (charge from SOC_s to 100%)", size=19, bold=True)
tb(s, 0.6, 5.7, 12.2, 0.5, "Inputs: all 96 cell voltages across the 3.90 – 4.05 V charging window; Q_HI = cumulative charge, T_HI = pack temperature", size=15, color=GREY)
tb(s, 0.6, 6.2, 12.2, 0.5, "Metric: MAPE = mean(|y − ŷ| / y) × 100.   LR: warm-up 2e-5 → 1.1e-4 (10 epochs), then × e^-0.05 per epoch", size=15, color=GREY)

# ================================================================ 3 reproduction results
s = new("Reproduction: paper vs ours (MAPE %, paper's random 80/20 split)")
rows = [("Model", "Paper", "Ours", "Gap", "Gap %")]
for n, p, o in RES:
    rows.append((n, f"{p:.2f}", f"{o:.2f}", f"{o - p:+.2f}", f"{(o - p) / p * 100:+.0f}%"))
grid(s, 0.6, 1.4, [2.9, 1.0, 1.0, 1.0, 1.1], 0.43, rows, size=15)
tb(s, 0.6, 5.3, 7.0, 0.7, "Ordering M0 < 2-modal < 1-modal reproduces. Absolute values do not (labels differ). "
                          "Ours: M0 5 seeds, ablations 1–3 seeds.", size=14, color=GREY)
pic(s, "log_screenshot.png", 8.0, 1.4, 4.8, 3.9)
rect(s, 0.6, 5.95, 12.15, 1.1, SOFT, GOLD)
tb(s, 0.8, 5.97, 11.8, 1.05, [
    {"t": "Setup differs from the paper:", "bold": True, "size": 14},
    {"t": "BMS SOC instead of OEM OCV–SOC table  ·  296/300 vehicles  ·  5 seeds (M0), 1–3 (ablations), not 10  ·  "
          "Adam, MSE, batch 64, min-max, best-val checkpoint [ASSUMPTION]  ·  low-SOH = bottom 10%  ·  RNN, exp-only LR not run",
     "size": 13, "color": GREY}], anchor=MSO_ANCHOR.MIDDLE, space=2)

# ================================================================ 4 mismatches
s = new("Mismatches: what, why, what I tried, what happened")
rows = [("Gap", "What happened", "Likely cause", "Tried → result"),
        ("Absolute numbers", "RFR 1.66% vs paper 3.10%. SOH does not decline with mileage.",
         "OEM OCV–SOC table is not public, so start SOC (and Ca labels) come from BMS SOC. Not isolated.",
         "Filtered start SOC 10–50%, V_max ≥ 4.22 V; label-noise and OCV-anchor diagnostics. Unresolved: values not comparable."),
        ("Backbone and LR gaps vanish", "ResNet ≈ CNN ≈ FNN ≈ LSTM (1.39–1.40). Fixed LR 1.40 = warm-up 1.40 (paper 6.28).",
         "Random sample split puts the same vehicle in train and test, so any model can memorize vehicles.",
         "By-vehicle split (B): M0 1.40 → 3.63, RFR 1.66 → 2.04. RFR now beats every neural variant."),
        ("Unstated details", "Optimizer, loss, batch size, normalization, SVR/RFR/GPR settings not given.",
         "Omitted by the paper.", "Chose Adam, MSE, batch 64, min-max; flagged [ASSUMPTION]. Sensitivity not swept yet.")]
grid(s, 0.6, 1.45, [2.0, 3.3, 3.5, 3.35], 1.55, rows, size=14, hrow=0.5)
tb(s, 0.6, 6.35, 12.1, 0.6, "Under B, 58% of M0's squared error is a per-vehicle offset (4% under A): M0 memorizes vehicles.",
   size=18, bold=True, color=CORAL)

# ================================================================ 5 novelty (implemented)
s = new("Novelty (implemented): sort the 96 cells per time step")
cd = CategoryChartData()
cd.categories = ["M0", "2D-sorted", "1-modal", "2-modal", "RFR"]
cd.add_series("MAPE % (protocol B)", [3.63, 2.47, 2.30, 2.12, 2.04])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(5.6), Inches(3.9), cd).chart
ch.has_legend, ch.has_title = False, True
ch.chart_title.text_frame.text = "MAPE %, by-vehicle split (B)"
r0 = ch.chart_title.text_frame.paragraphs[0].runs[0]
r0.font.size, r0.font.color.rgb = Pt(13), rgb(GREY)
pl = ch.plots[0]
pl.gap_width, pl.has_data_labels = 60, True
dl = pl.data_labels
dl.number_format, dl.number_format_is_linked, dl.position = "0.00", False, XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold, dl.font.color.rgb = Pt(14), True, rgb(NAVY)
for i, c in enumerate([CORAL, PURPLE, NAVY, NAVY2, GOLD]):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(c)
ch.category_axis.tick_labels.font.size = Pt(13)
ch.category_axis.tick_labels.font.color.rgb = rgb(NAVY)
ch.value_axis.visible = False
ch.value_axis.has_major_gridlines = False
ch.value_axis.minimum_scale = 0
tb(s, 6.5, 1.35, 6.3, 4.1, [
    {"t": "Hypothesis: M0 identifies vehicles by cell index in the 96×96 map. Sorting cells removes that identity.", "bold": True, "size": 16},
    {"t": "Test: same M0, same parameters, 2D map sorted per time step; protocol B; baseline = reproduced M0.", "size": 15},
    {"t": "Result: 3.63 → 2.47 MAPE; per-vehicle bias share 58% → 36%. Cost under A: 1.40 → 1.72 (n = 2).", "size": 15},
    {"t": "Honest remainder: still above 2-modal (2.12) and RFR (2.04); no net gain from the map on unseen vehicles.",
     "size": 15, "color": CORAL, "bold": True}], space=9)
rect(s, 0.6, 5.5, 12.15, 1.5, SOFT, GOLD)
tb(s, 0.8, 5.52, 11.8, 1.45, [
    {"t": "Closest 2024+ work (abstracts read; verify before citing):", "bold": True, "size": 14},
    {"t": "Ma et al., Energies, Mar 2026: review proposing Vehicles-Out / Time-Rolling / Domain-Stratified evaluation. "
          "Ours: measures and fixes one model's per-vehicle memorization.", "size": 13, "color": GREY},
    {"t": "\"Integrated Framework for SOH Estimation Under Capacity Heterogeneity in Real-World Fleets\" (same 300-vehicle, 155 Ah "
          "data; ensemble MAPE 1.31%). Ours: tests cell-identity leakage in the 2D map, not label confidence or ensembling.",
     "size": 13, "color": GREY}], anchor=MSO_ANCHOR.MIDDLE, space=2)

# ================================================================ 6 next plan
s = new("Next plan (deadline 5 Dec 2026)")
plan = [("by 24 Nov", "Upload PDF, repo link, logs. Log screenshot with date/time", TEAL),
        ("26 – 28 Nov", "Group-validation runs (M0, 2D-sorted). Raise protocol B to 10 seeds", CORAL),
        ("29 Nov – 1 Dec", "Test cell-permutation augmentation, per-vehicle normalization, NN + RFR ensemble", PURPLE),
        ("2 – 3 Dec", "Sensitivity sweep (LR, batch). Run RNN and exp-only LR. Check labels with OCV anchors", NAVY),
        ("4 – 5 Dec", "Final Table 2 reproduction, report, final submission", GOLD)]
for i, (d, t, c) in enumerate(plan):
    y = 1.5 + i * 1.05
    rect(s, 0.6, y, 12.15, 0.9, WHITE, LINE)
    rect(s, 0.6, y, 2.4, 0.9, c, shape=MSO_SHAPE.RECTANGLE)
    tb(s, 0.6, y, 2.4, 0.9, d, size=18, bold=True, color=NAVY if c == GOLD else WHITE, align=C, anchor=MSO_ANCHOR.MIDDLE)
    tb(s, 3.2, y, 9.4, 0.9, t, size=17, anchor=MSO_ANCHOR.MIDDLE)
tb(s, 0.6, 6.8, 12, 0.4, "Dates tentative: depends on GPU time per run.", size=13, color=GREY)

G.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
log(f"saved {OUT} ({n_slide[0]} slides)")