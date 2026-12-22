"""Build the poster-talk slide deck (16:9) with the speaker script in the notes.

Usage: python build_talk_deck.py <out.pptx>
"""
import json, os, sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from docmeta import set_core

OUT = sys.argv[1]
NAVY, ACCENT, ORANGE = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x55, 0x97), RGBColor(0xC5, 0x5A, 0x11)
GREEN, WHITE, DARK, LIGHT = RGBColor(0x54, 0x82, 0x35), RGBColor(255, 255, 255), RGBColor(0x26, 0x26, 0x26), RGBColor(0xDC, 0xE6, 0xF1)
PILOT = json.load(open(os.path.join(ROOT, "results", "cycle1_pilot_abc.json"), encoding="utf-8"))["variants"]
LOGS = {"A": "results/cycle1_12/pilot/A/train_log.jsonl", "B": "results/cycle1_14/pilot/B/train_log.jsonl",
        "C": "results/cycle1_12/pilot/C/train_log.jsonl"}
ASSETS = os.path.join(HERE, "poster_assets")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BL = prs.slide_layouts[6]
total = 11


def rect(s, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = fill; r.line.fill.background(); r.shadow.inherit = False
    return r


def text(s, x, y, w, h, paras, size=24, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullet=False, after=10):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(after)
        parts = t.split("**")
        if bullet:
            parts[0] = "•  " + parts[0]
        for j, seg in enumerate(parts):
            if not seg: continue
            r = p.add_run(); r.text = seg; r.font.size = Pt(size); r.font.name = "Calibri"
            r.font.bold = bold or (j % 2 == 1); r.font.color.rgb = color
    return tb


n = [0]


def slide(title, notes):
    s = prs.slides.add_slide(BL); n[0] += 1
    rect(s, 0, 0, 13.333, 1.15, NAVY)
    text(s, 0.6, 0.17, 12.1, 0.8, [title], size=36, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, 11.9, 7.05, 1.3, 0.35, [f"{n[0]} / {total}"], size=12, color=RGBColor(0x7F, 0x7F, 0x7F), align=PP_ALIGN.RIGHT, after=0)
    s.notes_slide.notes_text_frame.text = notes
    return s


def table(s, rows, x, y, widths, size=20, rh=0.55):
    gt = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(rh * len(rows)))
    t = gt.table
    for j, w in enumerate(widths): t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 == 0 else WHITE)
            p = c.text_frame.paragraphs[0]; r = p.add_run(); r.text = v
            r.font.size = Pt(size); r.font.name = "Calibri"; r.font.bold = i == 0
            r.font.color.rgb = WHITE if i == 0 else DARK
    return t


# 1 title ------------------------------------------------------------
s = prs.slides.add_slide(BL); n[0] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0, 5.55, 13.333, 0.07, ORANGE)
for f, x, w, bg in (("ned_seal.png", 0.6, 1.5, WHITE),):
    pass
pic_bg = rect(s, 0.6, 0.5, 2.9, 1.2, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE)
s.shapes.add_picture(os.path.join(ASSETS, "ned_logo.png"), Inches(0.75), Inches(0.58), height=Inches(1.04))
rect(s, 9.8, 0.5, 2.95, 1.2, RGBColor(0x0F, 0x2A, 0x33), MSO_SHAPE.ROUNDED_RECTANGLE)
s.shapes.add_picture(os.path.join(ASSETS, "iconics26.png"), Inches(10.0), Inches(0.7), height=Inches(0.8))
text(s, 0.8, 2.0, 11.7, 2.4, ["Multimodal Small Language Models: Benchmark-Driven Modality Grafting for Resource-Constrained Vision–Language Deployment"],
     size=40, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0)
text(s, 0.8, 4.5, 11.7, 1.0, ["Muhammad Haris Saeed  ·  CT-056/2025  ·  MS CSIT",
                              "Supervisor: Prof. Dr. Raheela Asif   |   Co-supervisor: Mr. Rohail Qamar"], size=24, color=WHITE, after=4)
text(s, 0.8, 5.85, 11.7, 1.0, ["MS Thesis Seminar, ICONICS 2026  ·  Poster P-IV-04, Session IV",
                               "NED University of Engineering & Technology, Karachi"], size=20, color=LIGHT, after=2)
s.notes_slide.notes_text_frame.text = (
    "BRIEF (15 s): Good afternoon. I am Muhammad Haris Saeed, an MS CSIT student, supervised by Prof. Dr. Raheela Asif with Mr. Rohail Qamar "
    "as co-supervisor. My thesis is about adding vision to small language models using only free GPUs.\n\n"
    "DETAILED (15 s): Same, but add: it asks how to give a small language model the ability to see, using only free hardware.")

# 2 problem ----------------------------------------------------------
s = slide("The Problem", 
    "BRIEF (30 s): Vision-language models are expensive to train and run. Many teams already have a good small language model, or work in a "
    "language or domain with no vision-language model, so they must add vision themselves. What is not settled is which encoder and which "
    "language model to combine, and whether benchmark scores of the separate models can tell us before we spend GPU time. Grafted models may "
    "also describe objects that are not in the image.\n\n"
    "DETAILED (40 s): Same points, adding that the usual recipe is a vision encoder, a small projector and the language model.")
text(s, 0.8, 1.6, 11.7, 5.2, [
    "Vision–language models are **costly to train and run**, which keeps them out of reach of many labs.",
    "A team with a strong small language model, or a domain no released model covers, must **add vision itself**: encoder, small projector, language model.",
    "**Open question:** which encoder and which language model to combine, and can benchmarks of the separate models decide this before costly training?",
    "Grafted models may also **describe objects that are not in the image**."], size=28, bullet=True, after=18)

# 3 RQs --------------------------------------------------------------
s = slide("Research Questions and Objectives",
    "DETAILED (25 s): I ask three questions. Can POPE and MMLU scores of the separate models predict which pairing grafts best? At an identical "
    "budget, how much do the vision encoder and the language backbone each matter? And does grafting raise object hallucination, and at what "
    "memory and speed cost? My objectives follow: validate an evaluation harness, screen candidates, train three controlled variants on free "
    "GPUs, and report accuracy, hallucination, memory and speed together.\n\nBRIEF: skip this slide, or read only the three questions.")
text(s, 0.8, 1.45, 11.7, 3.1, [
    "**RQ1.** Can POPE and MMLU scores of the separate models predict which pairing grafts best?",
    "**RQ2.** At an identical budget, how much do the vision encoder and the language backbone each matter?",
    "**RQ3.** Does grafting raise object hallucination, and at what memory and speed cost?"], size=26, after=14)
text(s, 0.8, 4.55, 11.7, 0.5, ["Objectives"], size=26, color=ACCENT, bold=True)
text(s, 0.8, 5.1, 11.7, 2.0, [
    "Validate an evaluation harness against published scores; screen candidates and graft the selected pairs through a new projector.",
    "Train and compare three controlled variants on free 16 GB T4 GPUs; report accuracy, hallucination, memory and speed together."],
    size=24, bullet=True, after=10)

# 4 method -----------------------------------------------------------
s = slide("Method: Modality Grafting",
    "BRIEF (55 s): I take a vision encoder from a donor model and keep it frozen. I take a small language model and keep it frozen too. Between "
    "them I place a new two-layer MLP projector, the only part I train. There are four stages. Stage 1 screens candidates, MMLU for language "
    "models, POPE for vision models. Stage 2 trains the projector on image and caption pairs. Stage 3 fine-tunes with LoRA. Stage 4, optional, "
    "quantizes the result.\n\nDETAILED (60 s): Same, noting 256 image tokens go into the language model's input space and that the projector "
    "being the only trained part is why it fits on a free T4.")
for i, (a, b, col) in enumerate((("Vision encoder", "frozen", NAVY), ("MLP projector", "trained", ORANGE), ("Language model", "frozen", NAVY))):
    x = 0.9 + i * 4.2
    rect(s, x, 1.7, 3.3, 1.6, col, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x, 1.85, 3.3, 0.7, [a], size=26, color=WHITE, bold=True, align=PP_ALIGN.CENTER, after=0)
    text(s, x, 2.55, 3.3, 0.6, [b], size=22, color=WHITE, align=PP_ALIGN.CENTER, after=0)
    if i < 2:
        rect(s, x + 3.4, 2.3, 0.6, 0.4, RGBColor(0x7F, 0x7F, 0x7F), MSO_SHAPE.RIGHT_ARROW)
text(s, 0.9, 3.45, 11.5, 0.5, ["Each image becomes 256 tokens; only the new two-layer projector is trained."], size=22, color=RGBColor(0x59, 0x59, 0x59))
text(s, 0.9, 4.1, 11.6, 3.0, [
    "**Stage 1: screening.** MMLU for language models, POPE for the vision models containing each encoder.",
    "**Stage 2: projector alignment** on image–caption pairs.",
    "**Stage 3: instruction tuning** with LoRA on the language model.",
    "**Stage 4: quantization** (conditional), with the quality cost measured."], size=26, bullet=True, after=10)

# 5 variants ---------------------------------------------------------
s = slide("Three Controlled Variants",
    "To keep the comparison fair I train three variants that differ by one part. A pairs SigLIP from PaliGemma 2 with Ministral 3. B swaps in the "
    "Gemma 4 vision encoder, which isolates the encoder. C swaps in Qwen2.5-3B, which isolates the language model. The projector, data and "
    "settings are identical.")
table(s, [["Variant", "Vision encoder", "Language model", "Isolates"],
          ["A", "SigLIP (PaliGemma 2)", "Ministral 3 3B", "Top-ranked pair"],
          ["B", "Gemma 4 E2B vision", "Ministral 3 3B", "Vision encoder"],
          ["C", "SigLIP (PaliGemma 2)", "Qwen2.5-3B", "Language model"]], 0.9, 1.9, [1.5, 4.0, 3.5, 3.0], size=26, rh=0.85)
text(s, 0.9, 5.6, 11.5, 1.2, ["Same projector, same data, same settings. Built in TinyLLaVA Factory, extended for Gemma 4, Ministral 3 and PaliGemma 2."],
     size=22, color=RGBColor(0x59, 0x59, 0x59))

# 6 harness ----------------------------------------------------------
s = slide("Progress: Cycles 0 and 1 Complete",
    "BRIEF (part of 60 s): My evaluation harness reproduces published scores, MMLU 65.65 against 65.6 and POPE F1 86.25 against 87.2. All nine "
    "encoder and backbone combinations assemble and train on a free 16 GB T4. I also found and fixed a loading fault in TinyLLaVA Factory that "
    "halved memory, from 14.2 to 7.2 GB, and submitted the fix upstream.\n\nDETAILED: add that the Factory loaded models in 32-bit instead of "
    "16-bit and a one-line fix gave identical output. Check the status of pull request 214 before you present.")
text(s, 0.8, 1.6, 11.7, 5.3, [
    "Toolchain verified on free T4 GPUs: **all nine** encoder–backbone grafts assemble, train and generate.",
    "Harness reproduces published scores: MMLU **65.65** (published 65.6), POPE F1 **86.25** (published 87.2).",
    "TinyLLaVA Factory loading fault (fp32 weights) fixed: peak GPU memory **14.21 → 7.15 GB**; fix submitted upstream (PR #214)."],
    size=28, bullet=True, after=22)

# 7 screening --------------------------------------------------------
s = slide("Stage 1 Screening: MMLU (5-shot) and POPE",
    "Screening gave a clear ranking. Ministral 3 scored 69.63 on MMLU, ahead of Qwen2.5-3B-Instruct at 66.37. SigLIP led the vision donors with a "
    "POPE F1 of 85.92, ahead of Gemma 4 at 84.50. Those rankings define the three variants.")
table(s, [["Language model", "MMLU"], ["Ministral 3 3B", "69.63"], ["Qwen2.5-3B-Instruct", "66.37"], ["Mistral 7B (4-bit)", "61.22"], ["Gemma 4 E2B", "48.42"]],
      0.6, 1.9, [3.6, 1.7], size=22, rh=0.7)
table(s, [["Vision model (POPE, 8,910 questions)", "F1"], ["Qwen2.5-VL-3B (baseline)", "86.16"], ["PaliGemma 2 mix (SigLIP)", "85.92"],
          ["Gemma 4 E2B", "84.50"], ["Ministral 3 (Pixtral)", "80.19"]], 6.5, 1.9, [4.9, 1.4], size=22, rh=0.7)
text(s, 0.6, 5.7, 12, 1.0, ["Ministral 3 leads the language models; SigLIP leads the vision donors."], size=24, color=ACCENT, bold=True)

# 8 pilot ------------------------------------------------------------
s = slide("Pilot: Stage 2 on 20,000 Caption Pairs",
    "In the pilot I aligned the projector on 20,000 caption pairs for each variant. The loss falls steadily in all three and the captions match the "
    "images. On a 300-question POPE subset A scores 74.1 and B 74.3. C scores 67.8 only because it answers yes to everything, as the base Qwen model "
    "does before instruction tuning, so it is not a real score. A live demo of variant A answered six of eight yes/no questions correctly, about 2 s "
    "per image.")
cd = CategoryChartData()
series = {}
for k, f in LOGS.items():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, f), encoding="utf-8")]
    series[k] = [sum(r["loss"] for r in rows[i:i + 10]) / 10 for i in range(0, len(rows), 10)]
m = min(len(v) for v in series.values())
cd.categories = [str(100 * (i + 1)) for i in range(m)]
names = {"A": "A: SigLIP + Ministral 3", "B": "B: Gemma 4 vision + Ministral 3", "C": "C: SigLIP + Qwen2.5-3B"}
for k in "ABC": cd.add_series(names[k], [round(v, 3) for v in series[k][:m]])
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.4), Inches(1.4), Inches(6.7), Inches(5.5), cd).chart
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(13)
ch.has_title = False
ch.value_axis.tick_labels.font.size = Pt(13); ch.category_axis.tick_labels.font.size = Pt(13)
ch.category_axis.tick_label_position  # keep default
ch.value_axis.has_major_gridlines = True
ch.value_axis.minimum_scale = 2.5; ch.value_axis.maximum_scale = 4.5
ch.value_axis.has_title = True; ch.value_axis.axis_title.text_frame.text = "training loss (100-step mean)"
ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.category_axis.tick_label_position = ch.category_axis.tick_label_position
from pptx.enum.chart import XL_TICK_LABEL_POSITION
for sr, col in zip(ch.plots[0].series, (ACCENT, ORANGE, GREEN)):
    sr.smooth = False; sr.format.line.color.rgb = col; sr.format.line.width = Pt(3); sr.marker.style = XL_MARKER_STYLE.NONE
from lxml import etree
cax = ch.category_axis._element
for tag, val in (("tickLblSkip", "10"), ("tickMarkSkip", "10")):
    e = etree.SubElement(cax, "{http://schemas.openxmlformats.org/drawingml/2006/chart}" + tag); e.set("val", val)
rows = [["Variant", "Loss", "s/step", "GPU GB", "POPE F1*"]]
for k in "ABC":
    v = PILOT[k]
    rows.append([k, f"{v['loss_first']:.2f} → {v['loss_last']:.2f}", f"{v['s_per_step']:.2f}", f"{v['peak_vram_gb']:.1f}",
                 f"{v['pope_subset']['avg_f1']:.1f}" + ("†" if k == "C" else "")])
table(s, rows, 7.3, 1.7, [1.2, 1.7, 1.0, 1.0, 1.2], size=18, rh=0.6)
text(s, 7.3, 4.4, 5.6, 2.6, ["*300-question POPE subset after Stage 2 only, before instruction tuning.",
                             "†C answers “yes” to every question, as the base Qwen model does.",
                             "Live demo of A: 6 of 8 yes/no correct, about 2 s per image."], size=17, color=RGBColor(0x59, 0x59, 0x59), after=8)

# 9 findings ---------------------------------------------------------
lo, hi = min(PILOT[k]["peak_vram_gb"] for k in "ABC"), max(PILOT[k]["peak_vram_gb"] for k in "ABC")
s = slide("Key Findings So Far",
    "DETAILED (limits, 45 s together with next steps): To be clear about limits, these models are only aligned so far and grafted models will be "
    "weaker than their donors. A full alignment run costs 46 to 65 GPU-hours, so corpus size is a planned trade-off. The contribution is a "
    "controlled, low-cost comparison and a way to choose components before spending compute.\n\nBRIEF: one sentence, that a full run costs 46 to 65 GPU-hours.")
text(s, 0.8, 1.6, 11.7, 5.3, [
    "Screening ranks the parts: **Ministral 3** leads the language models, **SigLIP** leads the vision donors.",
    f"All variants train inside a 16 GB T4 (**{lo:.1f}–{hi:.1f} GB** peak); the Gemma 4 encoder makes training about **40% slower** than SigLIP.",
    f"One full Stage 2 run costs **{PILOT['A']['projected_hours_full_558k']:.0f}–{PILOT['B']['projected_hours_full_558k']:.0f} GPU-hours**, so corpus size is a planned trade-off.",
    "The aim is not a better model, but a **controlled, low-cost comparison** and a way to choose parts before spending compute."],
    size=26, bullet=True, after=18)

# 10 next steps ------------------------------------------------------
s = slide("Next Steps",
    "Stage 2 starts on 5 January on a larger corpus, Stage 3 follows in February and March, then evaluation on POPE, CHAIR and four question-answering "
    "benchmarks, plus memory and speed. I plan to submit on 28 May.")
text(s, 0.8, 1.6, 11.7, 5.3, [
    "**5 Jan 2027:** Stage 2 on a larger caption corpus (full 558k pairs ≈ 46 GPU-hours per run for A; half the corpus if needed).",
    "**Feb–Mar 2027:** Stage 3 LoRA instruction tuning.",
    "**Evaluation:** POPE, CHAIR, VQAv2, GQA, TextVQA, ScienceQA, memory and speed.",
    "**28 May 2027:** analysis and thesis submission."], size=28, bullet=True, after=18)

# 11 thanks ----------------------------------------------------------
s = prs.slides.add_slide(BL); n[0] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY)
text(s, 0.8, 2.6, 11.7, 1.2, ["Thank you"], size=60, color=WHITE, bold=True, align=PP_ALIGN.CENTER, after=0)
text(s, 0.8, 4.0, 11.7, 1.0, ["Questions are welcome"], size=30, color=LIGHT, align=PP_ALIGN.CENTER, after=0)
text(s, 0.8, 5.6, 11.7, 0.8, ["Muhammad Haris Saeed  ·  CT-056/2025  ·  MS CSIT  ·  NED University"], size=20, color=LIGHT, align=PP_ALIGN.CENTER)
s.notes_slide.notes_text_frame.text = "Thank you. I would be glad to answer questions. See the Q&A sheet in Poster_Talk_ICONICS2026.docx."

set_core(prs.core_properties, "Poster Talk, MS Thesis Seminar, ICONICS 2026")
prs.save(OUT)
print("saved", OUT, n[0], "slides")
