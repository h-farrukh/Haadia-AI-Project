"""slide2_method.py - Slide 2: the method in my own words (single slide). Run: python slide2_method.py"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BG_BLUSH, CARD_WHITE, BORDER_PALE = RGBColor(246,236,239), RGBColor(255,252,253), RGBColor(228,202,210)
PLUM, ROSE, MAUVE = RGBColor(68,34,48), RGBColor(168,74,104), RGBColor(196,114,134)
BLUSH_ACC, GOLD_ROSE, GREY, WHITE = RGBColor(235,210,218), RGBColor(214,158,168), RGBColor(115,92,102), RGBColor(255,255,255)

prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

def text(s, x, y, w, h, lines, size=13, bold=False, color=PLUM, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
    for i, l in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.alignment = l, align
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color

def box(s, x, y, w, h, fill=CARD_WHITE, line=BORDER_PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, lw=1.25):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0] = 0.12
    b.fill.solid(); b.fill.fore_color.rgb = fill
    if line: b.line.color.rgb, b.line.width = line, Pt(lw)
    else: b.line.fill.background()
    return b

def labeled(s, x, y, w, h, t, fill, fg=WHITE, size=12, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    box(s, x, y, w, h, fill, line, shape)
    text(s, x, y, w, h, t, size=size, bold=True, color=fg, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

def line(s, x, y, w, h, c=PLUM): box(s, x, y, w, h, c, None, MSO_SHAPE.RECTANGLE)
def arrow(s, x, y, w, h, c, kind=MSO_SHAPE.RIGHT_ARROW): box(s, x, y, w, h, c, None, kind)

s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid(); s.background.fill.fore_color.rgb = BG_BLUSH
f = box(s, 0.28, 0.25, 12.77, 7.0, BG_BLUSH, PLUM, MSO_SHAPE.RECTANGLE); f.fill.background()
labeled(s, 0.6, 0.45, 0.65, 0.48, "02", PLUM, size=16)
text(s, 1.38, 0.40, 11.3, 0.5, "THE METHOD: FUSE THREE VIEWS OF ONE CHARGE, LET RESIDUAL BLOCKS LEARN THE FADE", 22, True)
text(s, 1.38, 0.88, 11.3, 0.35, "Left: full network (M0, 2.9M params). Right: the residual Basic Block used inside both ResNet branches.", 13, color=GREY)

# ---------------- LEFT: pipeline ----------------
box(s, 0.6, 1.35, 6.3, 4.1)
text(s, 0.75, 1.38, 6.0, 0.3, "ONE CHARGING WINDOW (3.90-4.05 V)  →  ONE SOH", 12, True, ROSE)
rows = [("Vc: voltage map", "1×96×96", "2D ResNet, k=5", ROSE),
        ("Q_HI, T_HI: sequences", "2×151", "1D ResNet, k=30", MAUVE),
        ("p: 15 HI points", "15", "MLP 15→64→64", PLUM)]
for i, (a, b, net, c) in enumerate(rows):
    y = 1.75 + i * 0.95
    box(s, 0.75, y, 1.95, 0.8, CARD_WHITE, c, lw=1.5); line(s, 0.75, y, 0.1, 0.8, c)
    text(s, 0.9, y + 0.05, 1.8, 0.4, a, 12, True, c); text(s, 0.9, y + 0.42, 1.8, 0.3, b, 11, color=GREY)
    arrow(s, 2.75, y + 0.28, 0.3, 0.24, c)
    box(s, 3.1, y, 2.2, 0.8, CARD_WHITE, c, lw=1.5)
    text(s, 3.15, y + 0.04, 2.1, 0.32, net, 12, True)
    text(s, 3.15, y + 0.36, 2.1, 0.42, "stem → 4 res. blocks → GAP → FC" if i < 2 else "ReLU after each layer", 10, color=GREY)
    arrow(s, 5.35, y + 0.28, 0.25, 0.24, c)
    labeled(s, 5.65, y + 0.18, 0.95, 0.44, "z 64-d", BLUSH_ACC, c, 11, c)
line(s, 6.62, 2.15, 0.04, 1.9)                                     # bus
arrow(s, 6.55, 4.05, 0.18, 0.2, PLUM, MSO_SHAPE.DOWN_ARROW)
labeled(s, 0.75, 4.68, 4.4, 0.6, "Concat [z2D, z1D, zp] = 192-d → FC 64 → ReLU → FC 1", PLUM, size=12)
arrow(s, 5.2, 4.85, 0.3, 0.26, ROSE)
labeled(s, 5.55, 4.68, 1.2, 0.6, "SOH ŷ", GOLD_ROSE, PLUM, 14, PLUM)

# ---------------- RIGHT: Basic Block zoom ----------------
box(s, 7.1, 1.35, 5.65, 4.1)
text(s, 7.25, 1.38, 5.4, 0.3, "ZOOM: BASIC BLOCK (8 per branch)", 12, True, ROSE)
bx, bw, bh, pitch, y0 = 8.4, 2.3, 0.32, 0.46, 1.72
labeled(s, bx + 0.95, y0 - 0.02, 0.4, 0.36, "x", PLUM, size=13, shape=MSO_SHAPE.OVAL)
for i, t in enumerate(["Conv k (stride 1 or 2)", "BatchNorm", "ReLU", "Conv k", "BatchNorm"]):
    y = y0 + (i + 1) * pitch
    labeled(s, bx, y, bw, bh, t, CARD_WHITE, PLUM, 11, ROSE)
    arrow(s, bx + bw / 2 - 0.08, y - 0.13, 0.16, 0.12, ROSE, MSO_SHAPE.DOWN_ARROW)
ya = y0 + 6 * pitch                                                # add node
arrow(s, bx + bw / 2 - 0.08, ya - 0.13, 0.16, 0.12, ROSE, MSO_SHAPE.DOWN_ARROW)
labeled(s, bx + 0.95, ya - 0.02, 0.4, 0.36, "+", ROSE, size=15, shape=MSO_SHAPE.OVAL)
labeled(s, bx, ya + pitch, bw, bh, "ReLU  →  H(x)", PLUM, size=11)
arrow(s, bx + bw / 2 - 0.08, ya + pitch - 0.13, 0.16, 0.12, ROSE, MSO_SHAPE.DOWN_ARROW)
# shortcut path: x -> right -> down -> add
xs = 11.05
line(s, bx + 1.35, y0 + 0.15, xs - bx - 1.35, 0.03, MAUVE); line(s, xs, y0 + 0.15, 0.03, ya + 0.16 - y0 - 0.15 + 0.03, MAUVE)
line(s, bx + 1.35, ya + 0.16, xs - bx - 1.35 + 0.03, 0.03, MAUVE)
arrow(s, bx + 1.35, ya + 0.08, 0.14, 0.18, MAUVE, MSO_SHAPE.LEFT_ARROW)
text(s, 11.15, 2.3, 1.55, 1.6, ["shortcut:", "identity, or 1×1 conv + BN when channels / stride change"], 10.5, color=MAUVE)
text(s, 7.2, y0 + 4 * pitch + 0.05, 1.2, 0.5, "F(x)", 14, True, ROSE, PP_ALIGN.RIGHT)
text(s, 7.2, ya - 0.05, 1.2, 0.6, ["H(x) =", "ReLU(F(x)+x)"], 11, True, PLUM, PP_ALIGN.RIGHT)

# ---------------- BOTTOM: symbol legend ----------------
box(s, 0.6, 5.62, 12.15, 1.45)
for xd in (4.7, 8.75): line(s, xd, 5.75, 0.02, 1.2, BORDER_PALE)
cols = [(0.8, "INPUT SYMBOLS", ROSE, ["Vc: 96 cell voltages × 96 time steps (rows = rising voltage)",
                                       "Q_HI: ∫I dt (Ah) at each mV 3900…4050; T_HI: avg temp",
                                       "p: 15 scalar HIs (mileage, T_ave, Q_std, dV_ave, C_max…)"]),
        (4.85, "RESIDUAL BLOCK", MAUVE, ["x: block input;  F(x): two Conv-BN stages",
                                          "H(x) = F(x) + x: identity path keeps gradients alive",
                                          "k = 5 (2D), 30 (1D); stride 2 at blocks 3, 5, 7"]),
        (8.9, "TARGET & METRIC", PLUM, ["SOH = Ca / 155 Ah,  Ca = ∫I dt / (SOC_e − SOC_s)",
                                         "Loss: MSE [ASSUMPTION], Adam, batch 64 [ASSUMPTION]",
                                         "MAPE = mean(|y − ŷ| / y) × 100%"])]
for x, h, c, ls in cols:
    text(s, x, 5.66, 3.8, 0.3, h, 12, True, c); text(s, x, 5.96, 3.85, 1.1, ["• " + l for l in ls], 11)

prs.save("slide2_method_pink.pptx"); print("Saved slide2_method_pink.pptx")