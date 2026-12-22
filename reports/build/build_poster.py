"""Build the MS Thesis Seminar poster (ICONICS 2026): 24 x 60 in (2 x 5 ft), portrait (pptx at 50% size, see below).

Usage: python build_poster.py <out.pptx> [norefs]   (norefs: no citations, no reference list, larger text)
Reads the pilot results (results/cycle1_pilot_abc.json) and the training logs for the loss chart.
Layout is computed from measured text heights (Calibri metrics), so sections stack without overlap.
"""
import json, os, re, sys
from PIL import ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches as _Inches, Pt as _Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from refs import Refs, ALL
from docmeta import set_core

OUT = sys.argv[1]
NOREFS = len(sys.argv) > 2 and sys.argv[2] == "norefs"
PILOT = json.load(open(os.path.join(ROOT, "results", "cycle1_pilot_abc.json"), encoding="utf-8"))["variants"]
LOGS = {"A": "results/cycle1_12/pilot/A/train_log.jsonl", "B": "results/cycle1_14/pilot/B/train_log.jsonl",
        "C": "results/cycle1_12/pilot/C/train_log.jsonl"}
ASSETS = os.path.join(HERE, "poster_assets")
R = Refs()

NAVY, ACCENT, LIGHT = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x55, 0x97), RGBColor(0xDC, 0xE6, 0xF1)
DARK, GREY, WHITE = RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59), RGBColor(0xFF, 0xFF, 0xFF)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
FONT = "Calibri"
FONT_REG, FONT_BOLD = r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\calibrib.ttf"
LINE = 1.22  # Calibri line height / font size

# Layout is computed in design units (18 in wide). The real sheet is 24 x 60 in (2 x 5 ft), i.e. design x 4/3, but PowerPoint
# limits slides to 56 in, so the .pptx is built at exactly half size (12 x 30 in, same proportions) and the PDF is scaled to 24 x 60 in.
K = 12.0 / 18.0
W_IN, H_IN, MARGIN, GAP = 18.0, 45.0, 0.6, 0.5


def Inches(v):
    return _Inches(v * K)


def Pt(v):
    return _Pt(v * K)


COLW = (W_IN - 2 * MARGIN - GAP) / 2
BODY, SMALL, TAB = (28, 24, 24) if NOREFS else (28, 24, 24)

_fonts = {}


def _font(bold, size):
    k = (bold, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size * 4)
    return _fonts[k]


def n_lines(text, size, width_in, bold=False):
    """Number of wrapped lines for text in a box width_in wide (points: 72 per inch)."""
    f, maxw = _font(bold, size), width_in * 72 * 4
    plain = text.replace("**", "")
    lines = 0
    for para in plain.split("\n"):
        words, cur, cnt = para.split(" "), "", 1
        for w in words:
            t = (cur + " " + w).strip()
            if f.getlength(t) * (1.035 if "**" in text else 1.0) <= maxw:
                cur = t
            else:
                cnt, cur = cnt + 1, w
        lines += cnt
    return lines


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
slide = prs.slides.add_slide(prs.slide_layouts[6])


def rect(x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(1.5)
    s.shadow.inherit = False
    return s


def add_runs(p, text, size, color, bold=False):
    for i, t in enumerate(text.split("**")):
        if not t:
            continue
        r = p.add_run(); r.text = t
        r.font.size, r.font.name, r.font.color.rgb = Pt(size), FONT, color
        r.font.bold = True if (i % 2 == 1 or bold) else None


def text(x, y, w, paras, size=BODY, color=DARK, bold=False, align=PP_ALIGN.LEFT, bullet=False, after=6, anchor=MSO_ANCHOR.TOP,
         h=None):
    """paras: list of strings. Returns the height used (inches)."""
    if NOREFS:
        paras = [re.sub(r"\s*\[\d+(?:\],\s*\[\d+)*\]", "", t) for t in paras]
    indent = 0.38 if bullet else 0
    height = 0.0
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h or 1))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(after); p.line_spacing = 1.0
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(indent)))); pPr.set("indent", str(-int(Inches(indent))))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
        add_runs(p, t, size, color, bold)
        height += n_lines(t, size, w - indent, bold) * size * LINE / 72 + after / 72
    tb.height = Inches(height)
    return height


class Column:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def heading(self, title):
        rect(self.x, self.y, COLW, 0.95, ACCENT)
        text(self.x + 0.25, self.y + 0.1, COLW - 0.5, [title], size=38, color=WHITE, bold=True, after=0, anchor=MSO_ANCHOR.MIDDLE,
             h=0.75)
        self.y += 1.12

    def para(self, paras, **kw):
        self.y += text(self.x, self.y, COLW, paras, **kw)

    def gap(self, g=0.25):
        self.y += g

    def table(self, rows, widths, size=TAB, header=True, bold_first=False, align_center=(), title=None):
        if title:
            self.para([title], size=SMALL + 1, bold=True, color=NAVY, after=4)
        tw = sum(widths)
        cw = [COLW * w / tw for w in widths]
        pad = 0.1
        heights = []
        for ri, row in enumerate(rows):
            heights.append(max(n_lines(c, size, cw[ci] - 2 * pad, bold=(ri == 0 and header)) for ci, c in enumerate(row))
                           * size * LINE / 72 + 0.2)
        shp = slide.shapes.add_table(len(rows), len(widths), Inches(self.x), Inches(self.y), Inches(COLW), Inches(sum(heights)))
        tbl = shp.table
        tblPr = tbl._tbl.tblPr
        for a in ("bandRow", "firstRow"):
            tblPr.set(a, "0")
        sid = tblPr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid
        for ci, w in enumerate(cw):
            tbl.columns[ci].width = Inches(w)
        for ri, row in enumerate(rows):
            tbl.rows[ri].height = Inches(heights[ri])
            for ci, val in enumerate(row):
                c = tbl.cell(ri, ci)
                c.margin_left = c.margin_right = Inches(pad); c.margin_top = c.margin_bottom = Inches(0.07)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                is_h = header and ri == 0
                c.fill.solid(); c.fill.fore_color.rgb = NAVY if is_h else (LIGHT if ri % 2 == 0 else WHITE)
                tf = c.text_frame; tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if (ci in align_center) else PP_ALIGN.LEFT
                add_runs(p, val, size, WHITE if is_h else DARK, bold=is_h or (bold_first and ci == 0))
                tcPr = c._tc.get_or_add_tcPr()
                for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                    ln = tcPr.makeelement(qn(tag), {"w": "9525"})
                    sf = ln.makeelement(qn("a:solidFill"), {}); clr = sf.makeelement(qn("a:srgbClr"), {"val": "A6A6A6"})
                    sf.append(clr); ln.append(sf); tcPr.insert(0, ln) if False else tcPr.append(ln)
                # fill must follow the borders in schema order: move solidFill to the end
                for fill in tcPr.findall(qn("a:solidFill")):
                    tcPr.remove(fill); tcPr.append(fill)
        self.y += sum(heights) + 0.15


# ------------------------------------------------------------------ header
HEADER_H = 7.8
rect(0, 0, W_IN, HEADER_H, NAVY)
rect(0, HEADER_H, W_IN, 0.14, ORANGE)
# logos
rect(MARGIN, 0.4, 4.2, 1.75, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
slide.shapes.add_picture(os.path.join(ASSETS, "ned_logo.png"), Inches(MARGIN + 0.2), Inches(0.4 + 0.2), width=Inches(3.8))
rect(W_IN - MARGIN - 5.6, 0.4, 5.6, 1.75, RGBColor(21, 42, 48), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
slide.shapes.add_picture(os.path.join(ASSETS, "iconics26.png"), Inches(W_IN - MARGIN - 5.6 + 0.3), Inches(0.4 + 0.22), width=Inches(5.0))
text(MARGIN + 4.2 + 0.2, 0.62, W_IN - 2 * MARGIN - 4.2 - 5.6 - 0.4,
     ["MS Thesis Seminar", "Poster P-IV-04  ·  Session IV"], size=27, color=WHITE, bold=True, align=PP_ALIGN.CENTER, after=2)
# title
TITLE = "Multimodal Small Language Models: Benchmark-Driven Modality Grafting for Resource-Constrained Vision–Language Deployment"
TP = 56
t_lines = 3  # PowerPoint also breaks after the hyphen in 'Benchmark-Driven', which the space-only estimator cannot see
text(MARGIN, 2.45, W_IN - 2 * MARGIN, [TITLE], size=TP, color=WHITE, bold=True, align=PP_ALIGN.CENTER, after=0)
y = 2.45 + t_lines * TP * LINE / 72 + 0.3
y += text(MARGIN, y, W_IN - 2 * MARGIN, ["Muhammad Haris Saeed  ·  CT-056/2025  ·  MS CSIT"], size=36, color=WHITE, bold=True,
          align=PP_ALIGN.CENTER, after=4)
y += text(MARGIN, y, W_IN - 2 * MARGIN, ["Supervisor: Prof. Dr. Raheela Asif   |   Co-supervisor: Mr. Rohail Qamar"], size=30,
          color=LIGHT, align=PP_ALIGN.CENTER, after=4)
y += text(MARGIN, y, W_IN - 2 * MARGIN, ["NED University of Engineering & Technology, Karachi"], size=28, color=LIGHT,
          align=PP_ALIGN.CENTER, after=0)
assert y < HEADER_H - 0.1, f"header overflow: {y:.2f} > {HEADER_H}"

TOP = HEADER_H + 0.5
L, Rt = Column(MARGIN, TOP), Column(MARGIN + COLW + GAP, TOP)

# ------------------------------------------------------------------ left column
L.heading("Problem Statement")
L.para([
    f"Vision–language models (VLMs) are costly to train and run, which keeps them out of reach of many labs "
    f"{R.cite('wang_slm')}. A team with a strong small language model, or a domain no released VLM covers, must add vision "
    f"itself, usually with a vision encoder, a small projector and the language model {R.cite('jin2025')}.",
    f"Which encoder and which language model to combine, and whether benchmarks of the separate models can decide this "
    f"before costly training, is not settled. Grafted models may also describe objects that are not in the image "
    f"{R.cite('kehkashan2026')}.",
], after=6)
L.gap(0.2)

L.heading("Questions and Objectives")
L.para(["**RQ1.** Can POPE and MMLU scores of the separate models predict which pairing grafts best?",
        "**RQ2.** At an identical budget, how much do the vision encoder and the language backbone each matter?",
        "**RQ3.** Does grafting raise object hallucination, and at what memory and speed cost?"], after=6)
L.para(["**Objectives**"], color=NAVY, after=4)
L.para(["Validate an evaluation harness against published scores.",
        "Screen candidates, then graft the selected pairs through a new projector.",
        "Train and compare three controlled variants on free 16 GB T4 GPUs.",
        "Report accuracy, hallucination, memory and speed together."], bullet=True, after=4)
L.gap(0.2)

L.heading("Methodology")
# pipeline diagram
bw, bh, ag = 2.35, 1.65, 0.55
bx = L.x
boxes = [("Vision encoder", "frozen", NAVY, WHITE), ("MLP projector", "trained", ORANGE, WHITE), ("Language model", "frozen", NAVY, WHITE)]
for i, (t1, t2, fc, tc) in enumerate(boxes):
    x0 = bx + i * (bw + ag)
    rect(x0, L.y, bw, bh, fc, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(x0 + 0.08, L.y + 0.22, bw - 0.16, [t1], size=23, color=tc, bold=True, align=PP_ALIGN.CENTER, after=0)
    text(x0 + 0.08, L.y + 1.0, bw - 0.16, [t2], size=21, color=tc, align=PP_ALIGN.CENTER, after=0)
    if i < 2:
        a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x0 + bw + 0.08), Inches(L.y + bh / 2 - 0.2), Inches(ag - 0.16), Inches(0.4))
        a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background(); a.shadow.inherit = False
L.y += bh + 0.2
L.para(["Each image becomes 256 tokens; a new two-layer MLP projector maps them into the language model's input space."],
       size=SMALL, color=GREY, after=4)
L.para([
    f"**Stage 1: screening.** MMLU for language models, POPE for the VLMs containing each encoder {R.cite('mmlu', 'pope')}.",
    f"**Stage 2: projector alignment.** Only the projector is trained, on image–caption pairs {R.cite('llava15')}.",
    f"**Stage 3: instruction tuning.** LoRA on the language model {R.cite('lora')}.",
    "**Stage 4: quantization** (conditional), with the quality cost measured.",
], bullet=True, after=5)
L.para([f"Built in TinyLLaVA Factory {R.cite('tinyllava')}, extended for Gemma 4, Ministral 3 and PaliGemma 2 "
        f"{R.cite('paligemma')}; the design follows recent compact VLMs {R.cite('gkalelis2026')}."], after=4)
L.table([["Variant", "Vision encoder", "Language model", "Isolates"],
         ["A", "SigLIP (PaliGemma 2)", "Ministral 3 3B", "Top-ranked pair"],
         ["B", "Gemma 4 E2B vision", "Ministral 3 3B", "Vision encoder"],
         ["C", "SigLIP (PaliGemma 2)", "Qwen2.5-3B", "Language model"]],
        [1.1, 2.6, 1.85, 2.0], size=TAB - 4, bold_first=True, title="Ablation variants (same projector, data, settings)")
if NOREFS:
    L.gap(0.25)
    L.heading("Evaluation Plan")
    L.para([
        "**Language:** MMLU, 5-shot, also on each graft to check text ability is kept.",
        "**Hallucination:** POPE (random, popular, adversarial) and CHAIR captions.",
        "**Visual QA:** VQAv2, GQA, TextVQA and ScienceQA, after Stage 3.",
        "**Efficiency:** peak GPU memory, time to first token, tokens per second.",
    ], bullet=True, after=5)

# ------------------------------------------------------------------ right column
Rt.heading("Progress: Cycles 0 and 1 Complete")
Rt.para([
    "Toolchain verified on free T4 GPUs; all nine encoder–backbone grafts assemble, train and generate.",
    "Harness reproduces published scores: MMLU **65.65** (published 65.6), POPE F1 **86.25** (published 87.2).",
    "TinyLLaVA Factory loading fault (fp32 weights) fixed: peak GPU memory **14.21 → 7.15 GB**; fix submitted upstream (PR #214).",
], bullet=True, after=5)
Rt.gap(0.15)
Rt.table([["Language model", "MMLU", "Vision model (POPE)", "F1"],
          ["Ministral 3 3B", "69.63", "Qwen2.5-VL-3B (baseline)", "86.16"],
          ["Qwen2.5-3B-Instruct", "66.37", "PaliGemma 2 mix (SigLIP)", "85.92"],
          ["Mistral 7B (4-bit)", "61.22", "Gemma 4 E2B", "84.50"],
          ["Gemma 4 E2B", "48.42", "Ministral 3 (Pixtral)", "80.19"]], [2.0, 0.95, 2.7, 0.85], size=TAB - 5, align_center=(1, 3),
         title="Stage 1 screening: MMLU (5-shot) and POPE (8,910 questions)")
Rt.gap(0.15)
Rt.heading("Pilot: Stage 2 Alignment")

# native line chart from the training logs (100-step means)
cd = CategoryChartData()
series = {}
for k, f in LOGS.items():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, f), encoding="utf-8")]
    series[k] = [sum(r["loss"] for r in rows[i:i + 10]) / 10 for i in range(0, len(rows), 10)]
n = min(len(v) for v in series.values())
cd.categories = [str(100 * (i + 1)) for i in range(n)]
names = {"A": "A: SigLIP + Ministral 3", "B": "B: Gemma 4 vision + Ministral 3", "C": "C: SigLIP + Qwen2.5-3B"}
for k in "ABC":
    cd.add_series(names[k], [round(v, 3) for v in series[k][:n]])
ch_h = 7.6 if NOREFS else 8.0
gf = slide.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(Rt.x), Inches(Rt.y), Inches(COLW), Inches(ch_h), cd)
ch = gf.chart
ch.font.size, ch.font.name = Pt(19), FONT
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(19)
ch.has_title = False
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 2.5, 4.5, 0.5
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
va.has_title = True; va.axis_title.text_frame.text = "training loss (100-step mean)"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(19); va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
ca.has_title = True; ca.axis_title.text_frame.text = "training step"
ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(19); ca.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
ca.tick_labels.font.size = Pt(18); va.tick_labels.font.size = Pt(18)
cax = ca._element
for tag, val in (("c:tickLblSkip", "10"), ("c:tickMarkSkip", "10")):
    e = cax.makeelement(qn(tag), {"val": val}); cax.append(e)
for s, col in zip(ch.plots[0].series, (RGBColor(0x2E, 0x55, 0x97), ORANGE, RGBColor(0x54, 0x82, 0x35))):
    s.smooth = False; s.format.line.color.rgb = col; s.format.line.width = Pt(3.5); s.marker.style = XL_MARKER_STYLE.NONE
Rt.y += ch_h + 0.2

d = PILOT


def row(k, ptxt):
    v = d[k]
    return [k, f"{v['loss_first']:.2f} → {v['loss_last']:.2f}", f"{v['s_per_step']:.2f}", f"{v['peak_vram_gb']:.1f}", ptxt]


Rt.table([["Variant", "Loss", "s / step", "GPU GB", "POPE F1*"], row("A", f"{d['A']['pope_subset']['avg_f1']:.1f}"),
          row("B", f"{d['B']['pope_subset']['avg_f1']:.1f}"), row("C", f"{d['C']['pope_subset']['avg_f1']:.1f}†")],
         [0.9, 1.6, 1.0, 1.0, 1.2], size=TAB, bold_first=True, align_center=(1, 2, 3, 4))
Rt.para(["*300-question POPE subset after Stage 2 only, before instruction tuning.  †C answers “yes” to every question, as the "
         "base Qwen model does before instruction tuning."], size=17, color=GREY, after=5)
Rt.para(["Projector alignment on 20,000 caption pairs, batch 4. All three variants train stably and write captions that match the image. A live demo of variant A answered 6 of 8 "
         "yes/no questions correctly at about 2 s per image."], after=4)
Rt.gap(0.15)
if NOREFS:
    Rt.heading("Key Findings So Far")
    Rt.para([
        "Screening ranks the parts: **Ministral 3** leads the language models (MMLU 69.63) and **SigLIP** leads the vision "
        "donors (POPE F1 85.92, ahead of Gemma 4 vision at 84.50).",
        f"All variants train within a 16 GB T4 ({min(d[k]['peak_vram_gb'] for k in 'ABC'):.1f}–{max(d[k]['peak_vram_gb'] for k in 'ABC'):.1f} GB peak); the Gemma 4 "
        "encoder makes training about 40% slower than SigLIP.",
        f"One full Stage 2 run costs {d['A']['projected_hours_full_558k']:.0f}–{d['B']['projected_hours_full_558k']:.0f} GPU-hours, "
        "which is why corpus size is a planned trade-off.",
    ], bullet=True, after=5)
    Rt.gap(0.2)
Rt.heading("Next Steps")
Rt.para([
    f"Stage 2 on a larger caption corpus from **5 Jan 2027** (full 558k pairs ≈ {d['A']['projected_hours_full_558k']:.0f} "
    "GPU-hours per run for A; half the corpus if needed).",
    "Stage 3 LoRA instruction tuning, Feb–Mar 2027.",
    *([] if NOREFS else ["Evaluation: POPE, CHAIR, VQAv2, GQA, TextVQA, ScienceQA, memory and speed."]),
    "Analysis and thesis submission by **28 May 2027**.",
], bullet=True, after=4)

# ------------------------------------------------------------------ references (full width, two columns) or footer
body_end = max(L.y, Rt.y)
if NOREFS:
    ref_top = H_IN - 1.1
    print(f"left ends {L.y:.2f}, right ends {Rt.y:.2f}, footer starts {ref_top:.2f}, header {HEADER_H}")
    if body_end > ref_top - 0.2:
        print("WARNING: body overflows into footer by", round(body_end - (ref_top - 0.2), 2), "in")
    rect(0, ref_top, W_IN, H_IN - ref_top, NAVY)
    text(MARGIN, ref_top + 0.28, W_IN - 2 * MARGIN,
         ["Muhammad Haris Saeed  ·  CT-056/2025  ·  MS CSIT  ·  NED University of Engineering & Technology  ·  ICONICS 2026"],
         size=26, color=WHITE, align=PP_ALIGN.CENTER, after=0)
else:
    refs = R.listing()
    REF_SIZE = 18
    half = (len(refs) + 1) // 2
    col_w = (W_IN - 2 * MARGIN - GAP) / 2

    def ref_h(rs):
        return sum(n_lines(r, REF_SIZE, col_w) * REF_SIZE * LINE / 72 + 4 / 72 for r in rs)

    refs_h = max(ref_h(refs[:half]), ref_h(refs[half:]))
    ref_top = H_IN - 0.45 - refs_h - 1.0
    print(f"left ends {L.y:.2f}, right ends {Rt.y:.2f}, refs start {ref_top:.2f}, header {HEADER_H}")
    if body_end > ref_top - 0.2:
        print("WARNING: body overflows into references by", round(body_end - (ref_top - 0.2), 2), "in")
    rect(0, ref_top, W_IN, H_IN - ref_top, LIGHT)
    text(MARGIN, ref_top + 0.2, 6, ["References"], size=30, color=NAVY, bold=True, after=0)
    text(MARGIN, ref_top + 0.95, col_w, refs[:half], size=REF_SIZE, color=DARK, after=4)
    text(MARGIN + col_w + GAP, ref_top + 0.95, col_w, refs[half:], size=REF_SIZE, color=DARK, after=4)

set_core(prs.core_properties, "MS Thesis Seminar Poster, ICONICS 2026", subject="MS Thesis (CT-5002), NED University")
prs.save(OUT)
print("saved", OUT)
