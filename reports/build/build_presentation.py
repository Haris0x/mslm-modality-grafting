"""Build the semester progress presentation on the department's sample deck (logo, slide size, section order).

Usage: python build_presentation.py <sample.pptx> <out.pptx> [pilot_results.json] [pilot_loss.png]
"""
import copy, json, os, sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import Refs, JOURNAL, FOUNDATIONAL
from docmeta import set_core
R = Refs()

SAMPLE, OUT = sys.argv[1], sys.argv[2]
PILOT = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None
LOSS_PNG = sys.argv[4] if len(sys.argv) > 4 and os.path.exists(sys.argv[4]) else None
if PILOT and not (PILOT.get("variants") and all("error" not in v for v in PILOT["variants"].values())):
    PILOT = None

prs = Presentation(SAMPLE)
NAVY, GREY, DARK, LIGHT, ACCENT = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x40, 0x40, 0x40), RGBColor(0x26, 0x26, 0x26), RGBColor(0xDC, 0xE6, 0xF1), RGBColor(0x2E, 0x55, 0x97)
TITLE_FONT, BODY_FONT = "Arial Rounded MT Bold", "Calibri"
SW, SH = prs.slide_width, prs.slide_height

# logo image and geometry from the sample
first = prs.slides[0]
logo = next(s for s in first.shapes if s.shape_type == 13)
LOGO_BLOB, LOGO_POS = logo.image.blob, (logo.left, logo.top, logo.width, logo.height)
open(os.path.join(os.path.dirname(OUT), "_logo.png"), "wb").write(LOGO_BLOB)
LOGO_FILE = os.path.join(os.path.dirname(OUT), "_logo.png")

# keep only the title slide of the sample
ids = prs.slides._sldIdLst
for sld in list(ids)[1:]:
    prs.part.drop_rel(sld.get(qn("r:id")))
    ids.remove(sld)
BLANK = prs.slide_layouts[6]
counter = [1]


def runs(p, text, size, color=DARK, bold=None, font=BODY_FONT):
    for i, t in enumerate(text.split("**")):
        if not t:
            continue
        r = p.add_run()
        r.text = t
        r.font.size, r.font.name, r.font.color.rgb = Pt(size), font, color
        r.font.bold = True if (i % 2 == 1 or bold) else None


def bullet(p, level=0, char="•"):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.3 + 0.3 * level)))); pPr.set("indent", str(-int(Inches(0.25))))
    for tag in ("a:buNone", "a:buChar"):
        for old in pPr.findall(qn(tag)):
            pPr.remove(old)
    bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", char)


def textbox(slide, x, y, w, h, items, size=18, gap=6, color=DARK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        level, text = (it if isinstance(it, tuple) else (0, it))
        plain = text.startswith("~")
        runs(p, text[1:] if plain else text, size - 2 * level if level else size, color)
        if not plain:
            bullet(p, level, "•" if level == 0 else "–")
        p.space_after = Pt(gap)
    return tb


def new_slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    s.shapes.add_picture(LOGO_FILE, *LOGO_POS)
    tb = s.shapes.add_textbox(Inches(3.75), Inches(0.42), Inches(9.1), Inches(0.9))
    tb.text_frame.word_wrap = True
    tb.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    runs(tb.text_frame.paragraphs[0], title, 30, GREY, font=TITLE_FONT)
    if subtitle:
        p = tb.text_frame.add_paragraph(); runs(p, subtitle, 14, ACCENT)
    line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.6), Inches(1.5), SW - Inches(0.6), Inches(1.5))
    line.line.color.rgb, line.line.width = NAVY, Pt(1.5)
    counter[0] += 1
    n = s.shapes.add_textbox(SW - Inches(1.2), SH - Inches(0.5), Inches(0.8), Inches(0.35))
    n.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    runs(n.text_frame.paragraphs[0], str(counter[0]), 12, GREY)
    return s


def table(slide, x, y, w, rows, col_w, size=13, header=True, row_h=0.38, first_col_bold=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    t = shape.table
    for ci, cw in enumerate(col_w):
        t.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = t.cell(ri, ci)
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03)
            tf = c.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            head = header and ri == 0
            lines = str(val).split("\n")
            runs(p, lines[0], size, RGBColor(0xFF, 0xFF, 0xFF) if head else DARK, bold=head or (first_col_bold and ci == 0))
            for extra in lines[1:]:
                runs(tf.add_paragraph(), extra, size - 1, ACCENT)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if head else (LIGHT if (first_col_bold and ci == 0) else RGBColor(0xFF, 0xFF, 0xFF) if ri % 2 else RGBColor(0xF4, 0xF7, 0xFB))
    return t


def bar_chart(slide, x, y, w, h, cats, vals, title, ymin, ymax, highlight=()):
    cd = CategoryChartData(); cd.categories = cats; cd.add_series(title, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend, ch.has_title = False, True
    ch.chart_title.text_frame.text = title
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    va = ch.value_axis; va.minimum_scale, va.maximum_scale = ymin, ymax
    va.tick_labels.font.size = Pt(11); va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
    ch.category_axis.tick_labels.font.size = Pt(11)
    plot = ch.plots[0]; plot.gap_width = 60; plot.has_data_labels = True
    plot.data_labels.font.size, plot.data_labels.number_format, plot.data_labels.number_format_is_linked = Pt(12), "0.00", False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, pt_val in enumerate(vals):
        pt = plot.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = NAVY if i in highlight else RGBColor(0x8F, 0xAA, 0xDC)
    return ch


def box(slide, x, y, w, h, text, fill, color=RGBColor(0xFF, 0xFF, 0xFF), size=13, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.color.rgb = NAVY; b.line.width = Pt(1)
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        runs(p, line, size if i == 0 else size - 2, color, bold=(i == 0))
    return b


def arrow(slide, x1, y1, x2, y2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = GREY, Pt(2)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd")); tail.set("type", "triangle")
    return c


# ------------------------------------------------------------------ 1. title slide (sample slide kept)
for sh in first.shapes:
    if not sh.has_text_frame:
        continue
    t = sh.text_frame.text
    if t.strip() == "1":
        pass   # slide-number field of the sample
    elif t.startswith("Title of research"):
        tf = sh.text_frame
        r0 = tf.paragraphs[0].runs[0]
        for r in tf.paragraphs[0].runs[1:]:
            r._r.getparent().remove(r._r)
        r0.text = "Multimodal Small Language Models: Benchmark-Driven Modality Grafting for Resource-Constrained Vision-Language Deployment"
        r0.font.size = Pt(28)
        tf.word_wrap = True
    elif t.startswith("Name of Scholar"):
        tf = sh.text_frame
        lines = ["MS Thesis (CT-5002) – Semester Progress Presentation, Fall 2026",
                 "Name of Scholar: Muhammad Haris Saeed (CT-056/2025), MS-CSIT",
                 "Name of Supervisor: Prof. Dr. Raheela Asif",
                 "Co-Supervisor: Rohail Qamar"]
        base = tf.paragraphs[0].runs[0]
        for p in list(tf.paragraphs)[1:]:
            p._p.getparent().remove(p._p)
        for r in tf.paragraphs[0].runs[1:]:
            r._r.getparent().remove(r._r)
        base.text = lines[0]; base.font.size = Pt(18); base.font.bold = False
        for line in lines[1:]:
            p = tf.add_paragraph(); r = p.add_run(); r.text = line
            r.font.size, r.font.name, r.font.bold = Pt(18), base.font.name, True
        sh.top = Inches(4.45); sh.height = Inches(1.9)
for sh in first.shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("Multimodal Small"):
        sh.top = Inches(2.0); sh.height = Inches(2.3)

# ------------------------------------------------------------------ 2. introduction
s = new_slide("Introduction and Background")
textbox(s, 0.7, 1.75, 11.9, 5.0, [
    f"**Small Language Models (SLMs)**, from a few hundred million to a few billion parameters, are a practical alternative to cloud-hosted large models where compute, privacy or connectivity is limited {R.cite('wang_slm')}.",
    f"A **vision-language model (VLM)** has three separable parts {R.cite('llava', 'tinyllava')}:",
    (1, "a **vision tower** that encodes the image,"),
    (1, "a **projector** that maps visual features into the language model's embedding space,"),
    (1, "a **language backbone** that generates the text."),
    f"The LLaVA recipe trains this in two stages: projector alignment on image-caption pairs, then visual instruction tuning {R.cite('llava15')}. TinyLLaVA showed it works at the 3B scale {R.cite('tinyllava')}.",
    f"Extending SLMs to multiple modalities is identified as an open problem in the base survey [{R.num('wang_slm')}, Sec. 9.7].",
], size=19, gap=8)

# ------------------------------------------------------------------ 3. motivation and scope
s = new_slide("Motivation and Scope of Research")
textbox(s, 0.7, 1.75, 5.9, 5.0, [
    "~**Motivation**",
    "Released VLMs pair a vision tower and a backbone by **design convention**, not by measurement.",
    "A practitioner assembling a small VLM has no evidence-based way to choose the components.",
    "Accuracy, hallucination and efficiency are rarely reported together for models under 4B parameters.",
], size=18, gap=8)
textbox(s, 6.9, 1.75, 5.8, 5.0, [
    "~**Scope**",
    "Open-weight models only; three vision donors and three language backbones.",
    "Free-tier compute: Kaggle 2 x T4 (16 GB), 30 GPU-hours per week.",
    "Subsampled training corpora; a core benchmark set (MMLU, POPE, VQA, CHAIR).",
    "Three grafted variants trained under identical settings; quantization is conditional on schedule.",
], size=18, gap=8)

# ------------------------------------------------------------------ 4-5. related work
RW_HEAD = ["Reference", "Year", "Proposed Methodology", "Model / Technique", "Dataset", "Key Findings", "Limitations"]
RW_COLS = [1.45, 0.55, 2.2, 1.6, 1.7, 2.35, 2.25]
s = new_slide("Related Work: Base Paper", f"Wang et al., survey of small language models, ACM TIST 2025 {R.cite('wang_slm')}")
textbox(s, 0.7, 1.75, 5.9, 5.2, [
    "~**What the survey establishes**",
    "Large models are costly to run: Llama 3.1 405B needs ~202.5 GB even at 4-bit; Llama 2 7B takes ~84 s per 100 tokens on a phone.",
    "An SLM is defined by **task and resources**: up to the largest model that runs within the resource limit.",
    "Covers architectures, pruning, distillation, quantization, on-device deployment and trustworthiness (incl. hallucination).",
], size=18, gap=10)
textbox(s, 6.9, 1.75, 5.8, 5.2, [
    "~**What it leaves open, taken up here**",
    "**Multimodal SLMs** (Sec. 9.7): research is limited; integrating further modalities is an open direction.",
    "**SLM benchmarking** (Sec. 9.4): evaluation reports mainly accuracy; on-device use also needs latency, memory and power.",
    "**This thesis:** builds multimodal SLMs within one 16 GB T4 (about 3B parameters) and measures accuracy, hallucination and cost together.",
], size=18, gap=10)
RW_ITEMS = [("Foundational work", [p for p in FOUNDATIONAL if p["key"] != "wang_slm"])]
for group in ("Small and efficient vision-language models", "Hallucination and evaluation of vision-language models",
              "Efficient adaptation and deployment"):
    RW_ITEMS.append((group, [p for p in JOURNAL if p["group"] == group]))
RW_SLIDES = []
for group, papers in RW_ITEMS:
    for k in range(0, len(papers), 3):
        RW_SLIDES.append((group, papers[k:k + 3]))
for i, (group, papers) in enumerate(RW_SLIDES):
    s = new_slide(f"Related Work ({i + 1}/{len(RW_SLIDES)})", group + (" – journal articles" if group != "Foundational work" else ""))
    rows = [RW_HEAD] + [[f"{p['short']} {R.cite(p['key'])}\n{p['venue']}", str(p["year"]), p["methodology"], p["model_technique"],
                         p["dataset"], p["key_findings"], p["limitations"]] for p in papers]
    table(s, 0.45, 1.65, 12.4, rows, RW_COLS, size=12, row_h=0.4)
    if any(p["limitations"].endswith("*") for p in papers):
        textbox(s, 0.45, 6.85, 12.0, 0.35, ["~* Limitation assessed by the author; others are stated in the paper."], size=10, color=GREY)
PUBS = sorted({p["publisher"] for p in JOURNAL})
s = new_slide("Related Work: Summary")
textbox(s, 0.7, 1.75, 11.9, 5.0, [
    f"**{len(JOURNAL)} recent journal articles** ({min(p['year'] for p in JOURNAL)}–{max(p['year'] for p in JOURNAL)}; {', '.join(PUBS)}) added to the foundational work of the proposal.",
    "**Efficient VLM designs** compress visual tokens, add lightweight modules or shrink the model, but each fixes its vision encoder and language model by design.",
    "**Hallucination work** is dominated by surveys and training-free fixes evaluated on 7B models; evidence below 4B parameters is scarce.",
    "**Efficient adaptation** (QLoRA, distillation, quantization) is reported mainly as accuracy and memory; hallucination is rarely measured alongside cost.",
    "~",
    "~**Gap carried into this thesis:** no study selects the vision tower and backbone of a small VLM by benchmark and measures accuracy, hallucination and cost together.",
], size=18, gap=9)

# ------------------------------------------------------------------ 6. research gap
s = new_slide("Research Gap")
textbox(s, 0.7, 1.75, 11.9, 5.0, [
    "**Pairing by convention:** the vision tower and backbone inside released small VLMs are chosen by their developers' design, not by measured evidence.",
    "**No selection procedure:** recombining components across released models (a tower from one, a backbone from another) is unexplored.",
    "**Small-scale evidence is missing:** hallucination and quantization studies concentrate on models of 7B parameters and above.",
    "**Metrics are reported in isolation:** accuracy, hallucination and deployment cost (memory, latency) are almost never measured in one controlled study.",
    "~",
    "~This thesis addresses the gap with a **benchmark-driven selection and grafting procedure** and a reusable evaluation harness.",
], size=19, gap=9)

# ------------------------------------------------------------------ 7. problem statement
s = new_slide("Problem Statement")
textbox(s, 0.7, 1.7, 11.9, 1.6, [
    "~Can a small vision-language model built by **modality grafting** – attaching the vision tower of the strongest small VLM to the strongest text-only SLM through a newly trained projector – be selected by single-modality benchmarks, and how does it compare with its donors and with existing small VLMs?",
], size=18)
table(s, 0.7, 3.45, 11.9, [
    ["", "Research question"],
    ["RQ1", "Can single-modality benchmarking identify which vision tower and which language backbone should be combined?"],
    ["RQ2", "At a fixed alignment budget, does the choice of vision tower and language backbone change the quality of the grafted model?"],
    ["RQ3", "Does the grafted model hallucinate more than the models it is built from?"],
    ["RQ4", "What does post-training quantization cost for the grafted model? (conditional)"],
], [0.9, 11.0], size=15, row_h=0.58)

# ------------------------------------------------------------------ 8. methodology
s = new_slide("Methodology", "Spiral model with a four-stage construction pipeline")
table(s, 0.6, 1.75, 6.0, [
    ["Spiral cycle", "Purpose", "Status"],
    ["Cycle 0", "Feasibility and toolchain check on the T4", "Done"],
    ["Cycle 1", "Evaluation harness validated; pilot alignment run", "Harness done; pilot running" if not PILOT else "Done"],
    ["Cycle 2", "Stage 1 screening; Stage 2 and 3 training", "Screening done"],
    ["Cycle 3", "Evaluation, quantization, analysis", "Next semester"],
], [1.2, 3.1, 1.7], size=13, row_h=0.62)
table(s, 6.9, 1.75, 5.8, [
    ["Stage", "What happens"],
    ["1. Screening", "Benchmark candidates: MMLU for backbones, POPE for VLMs; profile memory and speed"],
    ["2. Projector alignment", "Train only a new 2-layer MLP projector on image-caption pairs (tower and backbone frozen)"],
    ["3. Instruction tuning", "Projector + LoRA adapters in the backbone on visual instruction data"],
    ["4. Quantization", "Post-training quantization and re-measurement (conditional)"],
], [1.9, 3.9], size=13, row_h=0.62)
textbox(s, 0.6, 5.35, 12.1, 1.3, [
    f"Tools: TinyLLaVA Factory {R.cite('tinyllava')}, Hugging Face Transformers, PEFT (LoRA {R.cite('lora')} / QLoRA {R.cite('qlora')}), lm-evaluation-harness; all runs on Kaggle T4 GPUs in fp16.",
    "Reproducibility: fixed seeds, pinned software versions recorded in every result, version-controlled notebooks and results.",
], size=15, gap=4)

# ------------------------------------------------------------------ 9. proposed solution
s = new_slide("Proposed Solution: Modality Grafting")
y = 2.1
box(s, 0.6, y, 1.5, 1.0, "Image", RGBColor(0xF2, 0xF2, 0xF2), DARK)
box(s, 2.6, y, 2.6, 1.0, "Vision tower\nharvested from donor VLM (frozen)", ACCENT)
box(s, 5.7, y, 2.3, 1.0, "MLP projector\nnew, trained", RGBColor(0xC5, 0x5A, 0x11))
box(s, 8.5, y, 2.7, 1.0, "Language backbone\nfrozen in Stage 2; LoRA in Stage 3", NAVY)
box(s, 11.6, y, 1.2, 1.0, "Answer", RGBColor(0xF2, 0xF2, 0xF2), DARK)
for x1, x2 in ((2.1, 2.6), (5.2, 5.7), (8.0, 8.5), (11.2, 11.6)):
    arrow(s, x1, y + 0.5, x2, y + 0.5)
box(s, 8.5, y + 1.35, 2.7, 0.55, "Text prompt", RGBColor(0xF2, 0xF2, 0xF2), DARK, 12)
arrow(s, 9.85, y + 1.35, 9.85, y + 1.0)
table(s, 0.6, 4.25, 12.1, [
    ["Variant", "Vision tower", "Language backbone", "Purpose"],
    ["A", "Top-ranked (V1)", "Top-ranked (L1)", "Pair selected by screening – tests RQ1"],
    ["B", "Runner-up (V2)", "Top-ranked (L1)", "A vs B isolates the vision tower (RQ2)"],
    ["C", "Top-ranked (V1)", "Runner-up (L2)", "A vs C isolates the language backbone (RQ2)"],
    ["S", "A donor's own tower", "That donor's own backbone", "Conditional control: separates selection from the training recipe"],
], [1.0, 2.6, 3.0, 5.5], size=13.5, row_h=0.42)
textbox(s, 0.6, 6.45, 12.1, 0.5, ["~Identical projector, corpus subset, budget, seeds (3) and prompts for every variant, so one component differs per comparison."], size=13, color=GREY)

# ------------------------------------------------------------------ 10. evaluation
s = new_slide("Evaluation", "Benchmarks, metrics and harness validation")
table(s, 0.6, 1.75, 6.4, [
    ["Dimension", "Benchmark / metric"],
    ["Language capability", f"MMLU 5-shot {R.cite('mmlu')} (also applied to the grafted model to detect regression)"],
    ["Object hallucination", f"POPE {R.cite('pope')} (random / popular / adversarial), CHAIR {R.cite('chair')}"],
    ["Visual question answering", "VQAv2, GQA, TextVQA, ScienceQA (core set)"],
    ["Efficiency", "Peak GPU memory, model footprint, time to first token, decoding speed"],
], [2.2, 4.2], size=13, row_h=0.62)
textbox(s, 7.3, 1.7, 5.4, 0.5, ["~**Harness validated by reproducing published scores**"], size=16)
table(s, 7.3, 2.3, 5.4, [
    ["Check", "Ours", "Published"],
    ["MMLU, Qwen2.5-3B", "65.65", "65.6"],
    ["POPE avg. F1, TinyLLaVA-3.1B", "86.25", "87.2"],
], [2.9, 1.2, 1.3], size=14, row_h=0.5)
textbox(s, 7.3, 4.0, 5.4, 2.5, [
    "Both within the 2-point tolerance fixed before the runs.",
    "Same harness is used for screening, for the donors and for the grafted models.",
    "Donor and off-the-shelf models are reference points, not targets: they were aligned on far larger corpora.",
], size=15, gap=6)

# ------------------------------------------------------------------ 11. results: toolchain
s = new_slide("Results (1/5): Feasibility and Grafting Toolchain")
textbox(s, 0.6, 1.7, 6.2, 5.0, [
    "**Cycle 0:** twelve candidate models profiled on the T4; fp16 training and 4-bit QLoRA verified stable.",
    "**Candidate pool** widened to recent releases on the co-supervisor's advice (Gemma 4, Ministral 3, Mistral 7B).",
    "**Loading fault fixed** in TinyLLaVA Factory (fp32 instead of fp16): peak memory 14.21 GB → **7.15 GB**.",
    "**Factory extended** to transformers 5.x, Gemma 4, Ministral 3 and PaliGemma 2; components harvested from released checkpoints.",
    "Every donor delivers **256 visual tokens** per image.",
], size=16, gap=7)
table(s, 7.1, 1.75, 5.6, [
    ["Backbone \\ vision donor", "Pixtral", "Gemma 4", "SigLIP"],
    ["Ministral 3 3B", "10.73", "10.26", "10.73"],
    ["Qwen2.5-3B", "10.68", "10.22", "10.68"],
    ["Gemma 4 E2B", "15.19", "14.74", "15.21"],
], [2.4, 1.05, 1.05, 1.1], size=14, row_h=0.5)
textbox(s, 7.1, 3.95, 5.6, 2.5, [
    "~Peak GPU memory (GB) for all **9 grafts** on a 16 GB T4: each assembles, trains the projector only and generates.",
    "~Gemma 4 E2B as a backbone leaves almost no headroom: it needs QLoRA to train.",
], size=14, gap=6, color=GREY)

# ------------------------------------------------------------------ 12-13. results: screening
s = new_slide("Results (2/5): Stage 1 Screening – Language Backbones")
bar_chart(s, 0.6, 1.7, 7.4, 4.9, ["Ministral 3 3B", "Qwen2.5-3B Instruct", "Qwen2.5-3B base", "Mistral 7B (4-bit)", "Gemma 4 E2B"],
          [69.63, 66.37, 65.65, 61.22, 48.42], "MMLU accuracy, 5-shot (%)", 40, 75, highlight=(0,))
textbox(s, 8.3, 1.9, 4.4, 4.6, [
    "**Ministral 3 3B** is the strongest backbone (L1).",
    "**Qwen2.5-3B** is the runner-up (L2); instruction tuning changes its score by under one point.",
    "Mistral 7B is larger and slower yet scores lower: not grafted.",
    "Gemma 4 E2B is lowest; a precision check (fp16 46.84 vs bf16 47.54 on a subset) rules out fp16 as the cause.",
], size=15, gap=8)

s = new_slide("Results (3/5): Stage 1 Screening – Vision Models")
bar_chart(s, 0.6, 1.7, 7.4, 4.9, ["TinyLLaVA 3.1B (ref.)", "Qwen2.5-VL-3B (baseline)", "PaliGemma 2 (SigLIP)", "Gemma 4 E2B", "Ministral 3 (Pixtral)"],
          [86.25, 86.16, 85.92, 84.50, 80.19], "POPE average F1 (%), 8,910 questions", 70, 90, highlight=(2,))
textbox(s, 8.3, 1.9, 4.4, 4.6, [
    f"Among the donors, the **SigLIP** family (PaliGemma 2 {R.cite('paligemma')}) ranks first (V1), close to both baselines (Qwen2.5-VL {R.cite('qwen25vl')}, TinyLLaVA).",
    "**Gemma 4** vision is the runner-up (V2), with the smallest encoder (167M parameters).",
    "Ministral 3 answers 'no' more often (yes-ratio 37%), which lowers its recall.",
    "POPE scores a whole VLM, so it is indirect evidence about the encoder – the reason for variants B and S.",
], size=15, gap=8)

# ------------------------------------------------------------------ 14. results: selected variants
s = new_slide("Results (4/5): Variants Selected by Screening")
table(s, 0.6, 1.8, 12.1, [
    ["Variant", "Vision tower (POPE of donor)", "Language backbone (MMLU)", "Role"],
    ["A", "SigLIP from PaliGemma 2 (85.92)", "Ministral 3 3B (69.63)", "Screening-selected pair"],
    ["B", "Gemma 4 vision encoder (84.50)", "Ministral 3 3B (69.63)", "Runner-up vision tower"],
    ["C", "SigLIP from PaliGemma 2 (85.92)", "Qwen2.5-3B (65.65 / 66.37)", "Runner-up backbone"],
    ["S (conditional)", "Pixtral (Ministral 3's own)", "Ministral 3 3B", "Donor's own pairing, same recipe"],
], [1.9, 3.7, 3.3, 3.2], size=15, row_h=0.55)
textbox(s, 0.6, 4.75, 12.1, 2.0, [
    "Stage 1 finished on 26 October, about five weeks ahead of the planned window, using about 10.5 GPU-hours.",
    "All three variants fit on a T4 in fp16 with headroom (about 10.3–10.7 GB before training).",
    "Baselines for the final comparison: Qwen2.5-VL-3B (off-the-shelf) and TinyLLaVA-3.1B (reference graft).",
], size=16, gap=7)

# ------------------------------------------------------------------ 15. results: pilot
s = new_slide("Results (5/5): Pilot – Stage 2 Projector Alignment")
if PILOT:
    v = PILOT["variants"]
    names = {"A": "A: SigLIP + Ministral 3", "B": "B: Gemma 4 vision + Ministral 3", "C": "C: SigLIP + Qwen2.5-3B"}
    rows = [["Variant", "Loss start → end", "s / step", "Peak GPU", "Time", "POPE F1*"]]
    for tag in ("A", "B", "C"):
        if tag in v:
            r = v[tag]
            rows.append([names[tag], f"{r['loss_first']:.2f} → {r['loss_last']:.2f}", f"{r['s_per_step']:.2f}", f"{r['peak_vram_gb']} GB",
                         f"{r['train_min']:.0f} min", str(r.get("pope_subset", {}).get("avg_f1", "–"))])
    if LOSS_PNG:
        s.shapes.add_picture(LOSS_PNG, Inches(0.6), Inches(1.7), width=Inches(6.2))
    table(s, 7.0, 1.75, 5.7, rows, [1.9, 1.25, 0.6, 0.75, 0.6, 0.6], size=11, row_h=0.45)
    ra = v.get("A", next(iter(v.values())))
    per100k = ra["projected_hours_full_558k"] * 100000 / 558128
    textbox(s, 7.0, 3.95, 5.7, 3.0, [
        f"Projector trained on a fixed {PILOT['n_train']:,}-pair subset of LLaVA-Pretrain, batch {PILOT['batch_size']}, fp16; tower and backbone frozen.",
        "Loss falls steadily with no non-finite values: **the grafting pipeline converges on the T4**." if all(x.get("converged") for x in v.values())
        else "Convergence result per variant is shown in the table.",
        "All three variants write relevant captions for held-out images. On POPE, A and B answer yes/no in balance; C says \"yes\" to everything (base-model bias, expected to go with Stage 3).",
        f"Budget: **{per100k:.1f} GPU-hours per 100k pairs**, about {ra['projected_hours_full_558k']:.0f} h for the full corpus per run (A; B is slower): half corpus likely for the nine runs. Gradient checkpointing saves ~3.5 GB but is 22-30% slower, so batch 4 is kept.",
        "~*300-question POPE subset after Stage 2 only (before instruction tuning).",
    ], size=12.5, gap=5)
else:
    textbox(s, 0.7, 1.9, 11.9, 4.5, [
        "Training script for Stage 2 written and tested: projector-only training, fp16 mixed precision, resumable within Kaggle session limits.",
        "Pilot run in progress for variants A (SigLIP + Ministral 3) and C (SigLIP + Qwen2.5-3B) on a fixed 20,000-pair subset of the LLaVA-Pretrain caption corpus.",
        "Outputs: loss curve, seconds per step, peak GPU memory, held-out captions and a POPE subset – used to set the Stage 2 corpus size.",
    ], size=18, gap=10)

# ------------------------------------------------------------------ 16. progress against plan
s = new_slide("Progress Against the Approved Plan")
table(s, 0.6, 1.75, 12.1, [
    ["Activity", "Planned", "Actual", "Status"],
    ["Literature review", "17 Aug – 31 Oct", "Ongoing into Chapter 2", "In progress"],
    ["Cycle 0: feasibility and toolchain", "24 Aug – 30 Sep", "Completed 24 Oct", "Done (3 weeks late: pool widened)"],
    ["Evaluation harness build and validation", "20 Sep – 31 Oct", "Completed 25 Oct", "Done"],
    ["Stage 1 screening", "15 Oct – 30 Nov", "Completed 26 Oct", "Done (5 weeks early)"],
    ["Cycle 1 pilot alignment run", "15 Nov – 15 Dec", "Completed 14 Nov" if PILOT else "Started 14 Nov", "Done (early)" if PILOT else "Running"],
    ["Stage 2 and Stage 3 training", "5 Jan – 20 Mar 2027", "–", "Next semester"],
    ["Evaluation, quantization, analysis, write-up", "Mar – May 2027", "–", "Submission 28 May 2027"],
], [4.3, 2.3, 2.5, 3.0], size=14, row_h=0.5)
textbox(s, 0.6, 6.0, 12.1, 0.8, ["~The delay in Cycle 0 was recovered by finishing screening early; the pilot was completed ahead of schedule."], size=15, color=GREY)

# ------------------------------------------------------------------ 17. conclusion
s = new_slide("Conclusion")
textbox(s, 0.7, 1.75, 11.9, 5.0, [
    "The work planned for the first thesis semester is complete" + (", including the pilot." if PILOT else "; the pilot is running on schedule."),
    "A **validated, reusable harness** exists for language, hallucination and efficiency measurement on free-tier GPUs.",
    "**Any of the nine donor-backbone grafts** can now be assembled and trained on a T4 with the extended TinyLLaVA Factory.",
    "Screening gives a clear ranking: **SigLIP (PaliGemma 2)** and **Ministral 3 3B** form the selected pair; Gemma 4 vision and Qwen2.5-3B are the runners-up.",
    "The ablation variants A, B and C for next semester are therefore fixed by measurement, as the proposal requires.",
], size=19, gap=10)

# ------------------------------------------------------------------ 18. limitations
s = new_slide("Limitations")
textbox(s, 0.7, 1.75, 11.9, 5.0, [
    "**Compute:** two 16 GB T4 GPUs, 30 GPU-hours per week and 12-hour sessions limit corpus size and the number of seeds.",
    "**Screening is indirect for encoders:** POPE scores a complete VLM, so a good score may come from the backbone or alignment data, not the encoder.",
    "**Equal token budget:** every donor is fixed at 256 visual tokens, which lowers Pixtral's resolution (448 px against a native maximum of 1540 px).",
    "**One prompt format** for all backbones; instruction-tuned backbones lose their native chat templates.",
    "**Gemma 4 E2B** uses about 15 GB as a backbone before training, so it is kept as a vision donor only unless QLoRA proves sufficient.",
    "**Model churn:** new releases may date specific numbers; the harness and procedure are model-agnostic.",
], size=17, gap=8)

# ------------------------------------------------------------------ 19. future work
s = new_slide("Future Work: Spring Semester 2027")
table(s, 0.6, 1.75, 12.1, [
    ["Goal", "Planned period", "Deliverable"],
    ["Stage 2: projector alignment of variants A, B, C (3 seeds each)", "5 Jan – 20 Feb", "Nine aligned projectors"],
    ["Stage 3: visual instruction tuning with LoRA", "10 Feb – 20 Mar", "Three grafted models (+ control S if compute allows)"],
    ["Multimodal and hallucination evaluation vs donors and baselines", "20 Mar – 20 Apr", "Answers to RQ1–RQ3"],
    ["Stage 4: post-training quantization (conditional)", "10 Apr – 5 May", "Answer to RQ4"],
    ["Trade-off and error analysis; thesis write-up", "Mar – May", "Thesis chapters 5–7"],
    ["Thesis submission", "28 May 2027", "Milestone"],
], [6.0, 2.3, 3.8], size=14, row_h=0.52)
textbox(s, 0.6, 5.7, 12.1, 1.0, ["~De-scoping order if the schedule slips (from the proposal): halve the Stage 2 corpus → drop variant C → drop Stage 4. Variants A and B and the hallucination measurement are never cut."], size=14, color=GREY)

# ------------------------------------------------------------------ 20. references
REF_LINES = R.listing()
PER = 10
for k in range(0, len(REF_LINES), PER):
    n = (len(REF_LINES) + PER - 1) // PER
    s = new_slide("References" + (f" ({k // PER + 1}/{n})" if n > 1 else ""))
    textbox(s, 0.6, 1.65, 12.1, 5.4, ["~" + line for line in REF_LINES[k:k + PER]], size=11.5, gap=3)

set_core(prs.core_properties, "Semester Progress Presentation, Fall 2026")
prs.save(OUT)
os.remove(LOGO_FILE)
print("written", OUT, "slides:", len(prs.slides))
