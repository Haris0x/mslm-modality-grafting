"""Fill the university form 'Semester Progress Report - MS Thesis CT-5002' from the repository results.

Usage: python fill_semester_report.py <template.docx> <out.docx> [pilot_results.json]
The template's own headings, legend, supervisor and chairman sections are kept; the Gantt table is rebuilt
in the template's style (planned / actual rows, half-month columns, August 2026 to May 2027).
"""
import copy, json, os, sys
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_BREAK, WD_ALIGN_PARAGRAPH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import Refs, JOURNAL
from docmeta import set_core, fix_core_rel
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

TEMPLATE, OUT = sys.argv[1], sys.argv[2]
PILOT = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None
doc = Document(TEMPLATE)
OLD_GANTT, LEGEND = doc.tables[0]._tbl, doc.tables[1]   # captured before any table is inserted
P = doc.paragraphs
FONT = "Times New Roman"
R = Refs()


def find(text):
    return next(p for p in doc.paragraphs if p.text.strip().startswith(text))


def set_field(label, value):
    p = find(label)
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    p.runs[0].text = label + " "
    v = p.add_run(value)
    v.font.underline = True
    v.font.bold = True
    if p.runs[0].font.size:
        v.font.size = p.runs[0].font.size


def delete(p):
    p._p.getparent().remove(p._p)


def remove_empty_between(start_p, end_p):
    el = start_p._p.getnext()
    while el is not None and el is not end_p._p:
        nxt = el.getnext()
        if el.tag == qn("w:p") and not "".join(t.text or "" for t in el.iter(qn("w:t"))).strip():
            el.getparent().remove(el)
        el = nxt


def add_runs(p, text, size=11, bold=None):
    # **bold** markup
    parts = text.split("**")
    for i, t in enumerate(parts):
        if not t:
            continue
        r = p.add_run(t)
        r.font.size, r.font.name = Pt(size), FONT
        r._r.rPr.rFonts.set(qn("w:cs"), FONT)
        r.font.bold = True if (i % 2 == 1 or bold) else None
    return p


def para_before(anchor, text="", size=11, bold=None, after=4, indent=None, hanging=None, keep=False, justify=None):
    p = anchor.insert_paragraph_before()
    add_runs(p, text, size, bold)
    f = p.paragraph_format
    f.space_after, f.space_before = Pt(after), Pt(0)
    f.line_spacing = 1.05
    if justify if justify is not None else not bold:
        f.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent is not None:
        f.left_indent = Inches(indent)
    if hanging is not None:
        f.first_line_indent = Inches(-hanging)
    f.keep_with_next = keep
    return p


def bullet_before(anchor, text, size=11):
    return para_before(anchor, "•  " + text, size, after=3, indent=0.28, hanging=0.2)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def borders(table):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)


def cell_text(cell, text, size=8, bold=False, center=False, font="Book Antiqua"):
    p = cell.paragraphs[0]
    for r in p.runs:
        r._r.getparent().remove(r._r)
    r = p.add_run(text)
    r.font.size, r.font.bold, r.font.name = Pt(size), bold, font
    p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(0)
    if center:
        p.alignment = 1


def cell_margins(table, top=40, side=80):
    tblPr = table._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for edge, v in (("top", top), ("left", side), ("bottom", top), ("right", side)):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblPr.append(m)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)


TABLE_NO = [0]


def caption_before(anchor, text):
    TABLE_NO[0] += 1
    para_before(anchor, f"**Table {TABLE_NO[0]}:** {text}", 10, after=3, keep=True, justify=False)
    return TABLE_NO[0]


def simple_table(anchor, header, rows, widths, size=9.5, caption=None, center_cols=(), markup=False):
    if caption:
        caption_before(anchor, caption)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    borders(t)
    cell_margins(t)
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    repeat_header(t.rows[0])
    for ri, row in enumerate([header] + rows):
        for ci, val in enumerate(row):
            c = t.cell(ri, ci)
            c.width = Inches(widths[ci])
            if markup and ri:
                p = c.paragraphs[0]
                add_runs(p, str(val), size)
                p.paragraph_format.space_after = Pt(0)
            else:
                cell_text(c, str(val), size, bold=(ri == 0), font=FONT, center=(ri == 0 or ci in center_cols))
            if ri == 0:
                shade(c, "D9D9D9")
    anchor._p.addprevious(t._tbl)
    return t


def section_break_before(anchor, landscape):
    """End the current section just before `anchor`; the section that ends here gets the given orientation."""
    p = anchor.insert_paragraph_before()
    p.paragraph_format.space_after = Pt(0)
    body_sect = doc.sections[-1]._sectPr
    sp = copy.deepcopy(body_sect)
    pgSz = sp.find(qn("w:pgSz"))
    w, h = int(pgSz.get(qn("w:w"))), int(pgSz.get(qn("w:h")))
    if landscape:
        pgSz.set(qn("w:w"), str(max(w, h))); pgSz.set(qn("w:h"), str(min(w, h))); pgSz.set(qn("w:orient"), "landscape")
    else:
        pgSz.set(qn("w:w"), str(min(w, h))); pgSz.set(qn("w:h"), str(max(w, h)))
        pgSz.attrib.pop(qn("w:orient"), None)
    for t in sp.findall(qn("w:type")):
        sp.remove(t)
    ty = OxmlElement("w:type"); ty.set(qn("w:val"), "nextPage"); sp.insert(0, ty)
    p._p.get_or_add_pPr().append(sp)
    return p


# ---------------------------------------------------------------- cover fields
p1 = find("For Registration in")
for r in p1.runs[1:]:
    r._r.getparent().remove(r._r)
p1.runs[0].text = "For Registration in Spring Semester 2027"
set_field("Name of Student:", "Muhammad Haris Saeed")
p = find("Roll No:")
for r in p.runs[1:]:
    r._r.getparent().remove(r._r)
p.runs[0].text = "Roll No: "
for label, value in (("", "CT-056/2025"), ("     Batch: ", "2025"), ("     Programme: ", "MS-CSIT")):
    if label:
        p.add_run(label)
    v = p.add_run(value); v.font.underline = True; v.font.bold = True
set_field("Thesis title:", "Multimodal Small Language Models: Benchmark-Driven Modality Grafting for "
          "Resource-Constrained Vision-Language Deployment")
set_field("Supervisor:", "Prof. Dr. Raheela Asif")
set_field("Co-Supervisor:", "Rohail Qamar")
set_field("Date/Semester of commencement:", "17 August 2026 / Fall Semester 2026")

h_details = find("Details of research work completed")
h_gantt = find("Gantt Chart for MS Thesis Progress Report")
h_goals = find("Goals/milestones set for the next semester")
h_super = find("Supervisor’s Comments")
portal = find("(*attach your portal profile)")
remove_empty_between(portal, h_details)
delete(portal)      # template instruction to the student; the profile is attached to the submission
for h in (h_details, h_gantt, h_goals, h_super):
    h.paragraph_format.page_break_before = True

# ---------------------------------------------------------------- research work completed
note = find("Student to give brief account")
remove_empty_between(note, h_gantt)
delete(note)        # template instruction
A = h_gantt   # insert everything before the Gantt heading
para_before(A, "", after=2)
para_before(A, "**Reporting period:** 17 August 2026 to 15 December 2026 (Fall Semester 2026, first thesis semester). The "
            "thesis builds a small vision-language model by modality grafting: the vision encoder of one small "
            "vision-language model (donor) is attached to a separate small language model (backbone) through a newly "
            f"trained two-layer MLP projector {R.cite('llava', 'llava15')}, with donors and backbones chosen by benchmark "
            f"screening. Small language models are the setting of the base survey {R.cite('wang_slm')}. All experiments "
            "run on free-tier Kaggle T4 GPUs (2 x 16 GB). Work followed the spiral cycles of the approved proposal.", after=6)

para_before(A, "1. Cycle 0: feasibility and toolchain check (completed)", 11.5, bold=True, keep=True)
bullet_before(A, f"TinyLLaVA Factory {R.cite('tinyllava')}, Transformers, PEFT (LoRA {R.cite('lora')}) and bitsandbytes "
              f"(4-bit, QLoRA {R.cite('qlora')}) verified on the T4; fp16 "
              "mixed-precision training shown stable (the T4 has no native bf16).")
bullet_before(A, "Twelve candidate models profiled for memory, time-to-first-token and decoding speed. On the "
              "co-supervisor's advice the pool was widened to recent releases (Gemma 4, Ministral 3, Mistral 7B), which "
              "moved the end of Cycle 0 from 30 September to 24 October.")
bullet_before(A, "Candidates selected: vision donors Gemma 4 E2B, Ministral 3 3B (Pixtral encoder) and PaliGemma 2 3B "
              "(SigLIP encoder); language backbones Qwen2.5-3B, Gemma 4 E2B and Ministral 3 3B; baselines Qwen2.5-VL-3B "
              "and TinyLLaVA-3.1B.")

para_before(A, "2. Evaluation harness built and validated (completed)", 11.5, bold=True, keep=True)
bullet_before(A, f"Text side (lm-evaluation-harness, 5-shot MMLU {R.cite('mmlu')}): Qwen2.5-3B reproduced at **65.65** against the published "
              f"65.6. Vision side (POPE object-hallucination benchmark {R.cite('pope')}, 8,910 questions): TinyLLaVA-3.1B reproduced at "
              "average F1 **86.25** against the published 87.2. Both are within the 2-point tolerance set in advance.")
bullet_before(A, "A version-controlled repository holds all notebooks, harness scripts, model configurations and results; "
              "notebooks are pushed to Kaggle and results retrieved automatically, with software versions recorded in "
              "every result.")

para_before(A, "3. Grafting toolchain extended to the selected models (completed)", 11.5, bold=True, keep=True)
bullet_before(A, "A loading fault in TinyLLaVA Factory was found and fixed (model loaded in fp32 instead of fp16): peak GPU "
              "memory fell from 14.21 GB to 7.15 GB.")
bullet_before(A, "The Factory was extended to transformers 5.x and to Gemma 4, Ministral 3 and PaliGemma 2, whose language "
              "models and vision encoders are harvested from the released checkpoints. All **9 backbone x donor grafts** "
              "assemble, train the projector only and generate on a T4 (10.2-10.7 GB for Ministral 3 and Qwen2.5 "
              "backbones; about 15.2 GB for Gemma 4 E2B). Every donor supplies 256 visual tokens per image.")

para_before(A, "4. Stage 1 screening (completed 26 October, ahead of the planned 15 October - 30 November window)", 11.5,
            bold=True, keep=True)
simple_table(A, ["Rank", "Language backbone", "MMLU, 5-shot (%)", "Vision-language model", "POPE avg. F1 (%)"], [
    ["1", "Ministral 3 3B", "69.63", f"Qwen2.5-VL-3B {R.cite('qwen25vl')} (baseline)", "86.16"],
    ["2", "Qwen2.5-3B Instruct / base", "66.37 / 65.65", f"PaliGemma 2 3B {R.cite('paligemma')} (SigLIP)", "85.92"],
    ["3", "Mistral 7B v0.3 (4-bit)", "61.22", "Gemma 4 E2B", "84.50"],
    ["4", "Gemma 4 E2B", "48.42", "Ministral 3 3B (Pixtral)", "80.19"],
], [0.5, 1.9, 1.15, 2.25, 1.1], caption="Stage 1 screening results (language backbones ranked by MMLU; vision-language "
   "models ranked by POPE).", center_cols=(0, 2, 4))
para_before(A, "", after=2)
bullet_before(A, "Following the ablation design of the proposal (Table 5), the screening fixes the variants to be trained: "
              "**A** = SigLIP + Ministral 3 (top-ranked pair), **B** = Gemma 4 vision encoder + Ministral 3 (runner-up "
              "encoder), **C** = SigLIP + Qwen2.5-3B (runner-up backbone).")
bullet_before(A, "The low Gemma 4 E2B score was investigated: fp16 against bf16 on a 570-question subset gave 46.84 and "
              "47.54, so numerical precision is not the cause. Mistral 7B scored below both 3B backbones and is not grafted.")

para_before(A, "5. Cycle 1 pilot: Stage 2 projector alignment", 11.5, bold=True, keep=True)
if PILOT and PILOT.get("variants") and all("error" not in v for v in PILOT["variants"].values()):
    v = PILOT["variants"]
    desc = {"A": "variant A (SigLIP + Ministral 3)", "B": "variant B (Gemma 4 vision + Ministral 3)",
            "C": "variant C (SigLIP + Qwen2.5-3B)"}
    bullet_before(A, f"The projector was trained for one epoch on a fixed {PILOT['n_train']:,}-pair subset of the "
                  f"LLaVA-Pretrain caption corpus (batch size {PILOT['batch_size']}, fp16 mixed precision), with the "
                  "encoder and backbone frozen, for all three ablation variants under identical settings.")
    rows = []
    for tag in ("A", "B", "C"):
        if tag in v:
            r = v[tag]
            pope = r.get("pope_subset", {}).get("avg_f1")
            rows.append([desc[tag].replace("variant ", ""), f"{r['loss_first']:.2f} → {r['loss_last']:.2f}",
                         str(r["non_finite_losses"]), f"{r['s_per_step']:.2f} ({r['samples_per_s']:.1f})",
                         f"{r['peak_vram_gb']}", f"{r['train_min']:.0f}", f"{pope}" if pope is not None else "–"])
    para_before(A, "", after=2)
    simple_table(A, ["Variant", "Training loss (start → end)", "Non-finite losses", "s / step (pairs / s)",
                     "Peak GPU memory (GB)", "Time (min)", "POPE subset F1 (%)"], rows,
                 [1.9, 1.0, 0.7, 0.9, 0.8, 0.6, 0.8], caption="Pilot Stage 2 alignment on 20,000 pairs (POPE subset: 300 "
                 "questions, before Stage 3 instruction tuning).", center_cols=(1, 2, 3, 4, 5, 6))
    para_before(A, "", after=2)
    ra = v.get("A", next(iter(v.values())))
    bullet_before(A, "Generation check after alignment: all three variants produce relevant captions for held-out images "
                  "(for a striped pillow, variant C wrote \"a navy and white striped throw pillow\"). On the POPE subset "
                  "variants A and B give balanced yes/no answers, while variant C answers \"yes\" to every question, a bias of "
                  "the base (non-instruction-tuned) Qwen model that Stage 3 instruction tuning is intended to remove.")
    bullet_before(A, "The first caption test of variant C returned one repeated word. This was a fault in the test script "
                  "rather than in training: its one-token prompt made TinyLLaVA Factory skip the image. The test was corrected and "
                  "repeated with the trained projector.")
    bullet_before(A, f"Budget calibration: batch size 8 exceeded the 16 GB of the T4, so batch size {PILOT['batch_size']} is "
                  f"used. At the measured speed the full 558k-pair corpus needs about {ra['projected_hours_full_558k']:.0f} "
                  f"GPU-hours per run ({ra['projected_hours_full_558k'] * 100000 / 558128:.1f} per 100k pairs) for variant A and "
                  + (f"about {v['B']['projected_hours_full_558k']:.0f} for variant B, whose encoder is slower. " if "B" in v else "") +
                  "For the nine "
                  "planned runs (three variants x three seeds) this is too much for the 30 GPU-hours per week quota, so the "
                  "first de-scoping step of the proposal (half of the Stage 2 corpus) is expected to be applied.")
    bullet_before(A, "Gradient checkpointing was tested as a way to fit a larger batch (30 training steps per setting, all "
                  "three variants). It lowers peak memory at batch size 4 from 12.7-13.4 GB to 9.5-9.9 GB, but the "
                  "recomputation reduces throughput by 22-30%, and batch size 8 with checkpointing is still slower per "
                  "image-caption pair than batch size 4 without it (variant B: 1.98 against 2.54 pairs/s; variant C: 3.11 "
                  "against 4.79 pairs/s). Batch size 16 ran out of memory. Stage 2 therefore keeps batch size 4 without "
                  "checkpointing, and the budget estimate above stands.")
else:
    bullet_before(A, "A training script for Stage 2 (projector-only alignment, fp16 mixed precision, resumable) was written "
                  "and tested. The pilot run on a 20,000-pair subset of the LLaVA-Pretrain caption corpus is in progress for "
                  "variants A and C; results will be added before the progress presentation.")

para_before(A, "6. Literature review", 11.5, bold=True, keep=True)
bullet_before(A, "The review of the proposal (Section 3: small language models, vision-language architectures, efficient "
              "adaptation, hallucination evaluation) is being extended into thesis Chapter 2 following a written review "
              "protocol: search strings for eight databases, inclusion criteria for 2021-2027, and backward and forward "
              "snowballing from the closest related work.")
bullet_before(A, "The reading list has been extended since the proposal, including the journal articles below. Key "
              "additions are four controlled design-space studies of vision-language models (Prismatic VLMs, Idefics2, MM1, "
              "Cambrian-1), which measure how much the vision encoder and the language backbone each contribute and are the "
              "closest related work to research questions 1 and 2, and the technical reports of the screened candidates.")
pubs = sorted({p["publisher"] for p in JOURNAL})
bullet_before(A, f"On the co-supervisor's advice, {len(JOURNAL)} recent journal articles ({min(p['year'] for p in JOURNAL)}-"
              f"{max(p['year'] for p in JOURNAL)}; {', '.join(pubs[:-1])} and {pubs[-1]}) were reviewed below, covering each "
              "study's methodology, model or technique, datasets, key findings and limitations.")
c = R.cite
SUB = lambda t: para_before(A, t, 11, bold=True, keep=True, after=3)
LIT = lambda t: para_before(A, t, 11, after=6)
SUB("6.1 Base paper: a survey of small language models")
LIT(f"The base paper of this thesis is the survey of small language models by Wang et al. {c('wang_slm')}, published in ACM "
    "Transactions on Intelligent Systems and Technology (2025). It motivates small models by the cost of large ones: "
    "Llama 3.1 with 405B parameters needs about 202.5 GB of GPU memory even at 4-bit precision, and Llama 2 7B takes about "
    "84 s to process 100 tokens on a smartphone with a Snapdragon 685 processor, while cloud hosting raises privacy "
    "concerns. Rather than a fixed parameter count, the survey defines a small language model relative to the task and "
    "the available resources: the lower bound is the smallest size at which the model shows the ability the task needs, "
    "and the upper bound is the largest size that can be run within the resource limits. This thesis adopts that "
    "definition, with one 16 GB T4 GPU as the resource limit, which places the candidates at about 3B parameters.")
LIT("The survey organises the field into architectures (Transformer, Mamba and hybrid designs), training from scratch, "
    "obtaining small models from large ones by pruning, knowledge distillation, quantization and low-rank approximation, "
    "enhancement through supervised fine-tuning and post-training or quantization-aware training, on-device deployment "
    "with memory and runtime optimisation, collaboration between small and large models, and trustworthiness "
    "(robustness, privacy, reliability including hallucination, safety and fairness). Its coverage is almost entirely "
    "text-only, and this leaves two open problems that this thesis takes up. First, its future-directions section notes "
    "that research on multimodal small models is limited, citing only a few compact models such as SmolVLM, and calls for "
    "the integration of further modalities. Second, it argues that small models need dedicated benchmarks, because "
    "current evaluation reports mainly accuracy while on-device use must balance capability with response time, memory, "
    "storage and power. The thesis responds to both: it builds multimodal small models from released components and "
    "evaluates them on accuracy, hallucination and resource cost together.")
SUB("6.2 Small and efficient vision-language models")
LIT(f"Jin et al. {c('jin2025')} survey efficient multimodal LLMs and show that most are built from the same three parts as "
    "the models in this thesis: a lightweight vision encoder, a projector (MLP, attention or Mamba based) and a compact "
    "language model, made deployable through pruning, distillation, quantization and parameter-efficient fine-tuning. "
    "They note, however, that few studies report real deployment latency or energy. Zhang et al. "
    f"{c('zhang2024')} review the pre-training of vision-language models and show that web-scale contrastive image–text "
    "training (CLIP-style encoders such as SigLIP) gives one model zero-shot ability across many recognition tasks; their "
    "scope is recognition, and generative LLaVA-style models and hallucination are not covered. Sun et al. "
    f"{c('sun2026')} organise multimodal perception into a five-stage taxonomy that traces the move from simple structural "
    "connectors towards perception–reasoning synergy, but their analysis centres on large frontier models rather than "
    "models below 4B parameters.")
LIT(f"Two recent works modify the small LLaVA-style design directly. Seg-LLaVA {c('guo2026')} feeds instance-segmentation "
    "output to a small model as a lightweight visual prompt through a multi-layer linear projector, improving fine-grained "
    "region perception without significantly more trainable parameters, at the price of running an external segmenter at "
    f"inference. DiViCo {c('wang2026')} keeps only the most-attended visual tokens of LLaVA-1.5-7B and models the discarded "
    "information with a learned variational term, cutting FLOPs by 67.7% and inference time by 51.7% while keeping 95.6% of "
    "the uncompressed accuracy; its effect on 3B-scale models and on hallucination was not reported. Closest in spirit to "
    f"this thesis, Qolda {c('arystanbekov2026')} assembles a 4.3B model from an InternVL3.5 vision encoder and the Qwen3-4B "
    "language model, trained in four stages (language fine-tuning, projector alignment, chain-of-thought tuning and "
    "preference optimisation against hallucination) on 13.8 million trilingual samples. It outperforms larger baselines on "
    "Kazakh tasks and runs on consumer hardware, but training used 16 H100 GPUs and relied on synthetic and "
    "machine-translated data.")
SUB("6.3 Hallucination and evaluation of vision-language models")
LIT(f"Kehkashan et al. {c('kehkashan2026')} review 261 studies from 2018 to 2026 and propose a six-category taxonomy. They "
    "conclude that multimodal hallucination arises from the interaction of the vision encoder, projector and language "
    "decoder, the three components that a graft recombines, and that evaluation and mitigation still have major gaps; small "
    "models and the cost of mitigation are not treated separately. Two training-free methods reduce hallucination at "
    f"inference time on 7B models. CLVA {c('yang2026')} reinforces mid-layer visual anchor features when deep-layer "
    "attention drifts to visual noise, raising POPE accuracy by 0.6 to 7.1 points over other training-free methods and "
    "lowering CHAIRs from 15.2 to 12.7 with almost no overhead, although it was tested on only three 7B models with "
    f"hyperparameters tuned on COCO. Li and Liu {c('li2026')} rescale visual-token attention and reweight attention heads, "
    "reducing CHAIR by 15.5% at sentence level and 5.7% at instance level on average, but the method needs manual tuning "
    f"and counting and relation errors remain. Qu et al. {c('qu2026')} show that hallucination is worse for non-English "
    "questions and reduce it with multilingual fine-tuning followed by direct preference optimisation on cross-lingual, "
    "hallucination-aware preference pairs, evaluated on POPE in 13 languages; the sampling and preference training it "
    "requires are costly on low-memory GPUs.")
LIT(f"On evaluation, LVLM-eHub {c('xu2025')} tests 13 models on 42 benchmarks, including object hallucination, together with "
    "an online arena, and finds that model configuration, alignment mechanism and training data all strongly affect "
    "multimodal ability; it covers 2023-era models and does not focus on small models or compute cost. TinyLVLM-eHub "
    f"{c('shao2025')} shows that a compact benchmark of 2.1K samples can still rank models reliably and that even GPT-4V "
    "hallucinates objects, but its judge is an ensemble of a paid proprietary model, which limits low-budget "
    "reproducibility. Together these studies support the choice of POPE and CHAIR in this thesis: both are established, "
    "automatic and inexpensive to run on a T4 GPU.")
SUB("6.4 Efficient adaptation and deployment")
LIT(f"QuantFT-VL {c('jin2026')} initialises the LoRA factors of 4-bit QLoRA from a singular value decomposition of the "
    "quantization residual instead of zero. On MobileVLM-1.7B it gains 3.27 points on average over standard QLoRA across "
    "GQA, ScienceQA, TextVQA, POPE, MME and MMBench and converges in about 4.7k instead of 29k steps on two RTX 3090 GPUs; "
    f"it was shown on a single backbone and needs an offline decomposition step. LLaVA-CKD {c('gkalelis2026')} uses the same "
    "architecture as this thesis (SigLIP, a two-layer MLP projector and Qwen2.5), trained on LLaVA-558K and LLaVA-665K, and "
    "distils knowledge through intermediate-size teachers: its 0.5B student exceeds TinyLLaVA-0.5B by 2.3 points, although "
    f"the benefit shrinks when the teacher–student gap is large and several teachers raise the training cost. EdgeV-SE "
    f"{c('jeon2026')} fine-tunes BLIP-Large with QLoRA (rank 16) and uncertainty-aware self-reflection losses, raising "
    "macro-F1 on hurricane-damage images from 0.911 to 0.985 and cutting hallucination from 11% to 6%, at 1.8 s per image "
    "and 0.92 GB on a Jetson Orin Nano; it was evaluated in one domain on one device.")
LIT(f"Baran {c('baran2026')} replaces the vision encoder of MobileVLM with an efficient CNN and then applies structured "
    "pruning and INT4/INT8 quantization, shrinking the model by 85% (3,450 to 510 MB) while keeping 98.7% of its VQA "
    "accuracy in real time on smartphones. This encoder swap is close to grafting, but it was tested only on thermal images "
    f"and without general or hallucination benchmarks. Kim et al. {c('kim2026')} combine distillation with INT8 weight-only "
    "post-training quantization, losing 1.5 F1 points on MELD while reducing the encoder from 1.32 GB to 409 MB and latency "
    f"4.7-fold on a Jetson AGX Orin. Dritsas and Trigka {c('dritsas2026')} link quantization, pruning and distillation to "
    "compiler toolchains (TVM, Core ML, TensorRT-LLM) and observe that benchmarks rarely test hallucination and robustness "
    "at low precision; their survey covers text-only language models, not the vision encoder or the projector.")
bullet_before(A, "Synthesis: efficient designs compress visual tokens or shrink the model but fix the vision encoder and "
              "language model by design; hallucination studies mostly evaluate 7B models with training-free fixes; efficient "
              "adaptation work (QLoRA, distillation, quantization) reports accuracy and memory but rarely hallucination. No "
              "study selects the components of a small VLM by benchmark and measures accuracy, hallucination and cost "
              "together, which is the gap this thesis addresses.")
bullet_before(A, "Planned: reading in December and January, section drafts from mid-January, and the full chapter draft "
              "to the supervisors by 21 February 2027.")

# reference list
para_before(A, "References", 11.5, bold=True, keep=True, after=4)
for line in R.listing():
    para_before(A, line, 9.5, after=2, indent=0.4, hanging=0.4, justify=False)

# ---------------------------------------------------------------- Gantt chart
legend_tbl, old = LEGEND, OLD_GANTT
remove_empty_between(h_gantt, type("X", (), {"_p": old})())
ACTIVITIES = [   # (name, planned (start, end), actual (start, end) or None); half-month index, 0 = 1-15 Aug 2026
    ("Literature review", (1, 5), (1, 7)),
    ("Cycle 0: feasibility and toolchain", (1, 3), (1, 5)),
    ("Evaluation harness build and validation", (3, 5), (4, 5)),
    ("Stage 1: screening (3 + 3 candidates)", (5, 7), (5, 5)),
    ("Cycle 1: pilot alignment run", (7, 8), (6, 6)),
    ("Stage 2: projector alignment (3 variants)", (10, 13), None),
    ("Stage 3: instruction tuning (3 variants)", (12, 15), None),
    ("Multimodal and hallucination benchmarks", (15, 17), None),
    ("Stage 4: quantization (conditional)", (16, 18), None),
    ("Trade-off and error analysis", (17, 18), None),
    ("Thesis write-up", (14, 19), None),
]
MONTHS = ["Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
g = doc.add_table(rows=2 + 2 * len(ACTIVITIES), cols=21)
borders(g)
g.autofit = False
W0, W = 2.25, 0.222
for row in g.rows:
    row.height = Pt(13)
    row.cells[0].width = Inches(W0)
    for c in row.cells[1:]:
        c.width = Inches(W)
cell_text(g.cell(0, 0), "Years", 9, True)
a = g.cell(0, 1).merge(g.cell(0, 10)); cell_text(a, "2026", 9, True, True)
b = g.cell(0, 11).merge(g.cell(0, 20)); cell_text(b, "2027", 9, True, True)
cell_text(g.cell(1, 0), "Months", 9, True)
for m, name in enumerate(MONTHS):
    c = g.cell(1, 1 + 2 * m).merge(g.cell(1, 2 + 2 * m))
    cell_text(c, name, 8.5, True, True); shade(c, "D9D9D9")
shade(g.cell(1, 0), "D9D9D9")
for i, (name, planned, actual) in enumerate(ACTIVITIES):
    r = 2 + 2 * i
    lab = g.cell(r, 0).merge(g.cell(r + 1, 0))
    cell_text(lab, name, 8.5)
    for h in range(planned[0], planned[1] + 1):
        shade(g.cell(r, 1 + h), "606060")
    if actual:
        for h in range(actual[0], actual[1] + 1):
            shade(g.cell(r + 1, 1 + h), "939393")
old.addprevious(g._tbl)
old.getparent().remove(old)
# note under the legend
after_legend = legend_tbl._tbl.getnext()
remove_empty_between(type("X", (), {"_p": legend_tbl._tbl})(), h_goals)
para_before(h_goals, "", after=2)
para_before(h_goals, "Each activity has two rows: planned (dark) above, actual (light) below; each month is divided into two "
            "halves. Planned dates are those of the approved proposal (Table 1). Actual progress is shown up to the date of "
            "this report. Milestones: proposal submission 21 August 2026 (met); end-of-semester progress review 15 December "
            "2026; thesis submission 28 May 2027.", 10)
para_before(h_goals, "Deviations: Cycle 0 ended about three weeks late because the candidate pool was widened; the time was "
            "recovered by completing Stage 1 screening about five weeks early, so the pilot was completed ahead of schedule (14 November).", 10)

# ---------------------------------------------------------------- goals for next semester
note2 = find("Should be mentioned in consultation")
remove_empty_between(note2, h_super)
delete(note2)       # template instruction
G = h_super
para_before(G, "", after=2)
para_before(G, "Spring Semester 2027 covers the Development, Testing and Write-up phases of the approved proposal:", after=6)
simple_table(G, ["Goal / milestone", "Planned period", "Deliverable"], [
    ["Stage 2: projector alignment of variants A, B and C under identical settings (same corpus subset, budget and three seeds each)",
     "5 Jan - 20 Feb 2027", "Nine aligned projectors; training logs"],
    ["Stage 3: visual instruction tuning with LoRA adapters in the backbone (QLoRA where memory requires)",
     "10 Feb - 20 Mar 2027", "Three grafted models (A, B, C); conditional control S if compute allows"],
    ["Multimodal and hallucination evaluation of the grafts against their donors and the baselines (VQA benchmarks, POPE, CHAIR; "
     "MMLU to measure language regression; memory and speed)", "20 Mar - 20 Apr 2027", "Results for RQ1-RQ3 (thesis Ch. 5)"],
    ["Stage 4: post-training quantization and re-measurement (conditional on schedule)", "10 Apr - 5 May 2027", "Results for RQ4"],
    ["Trade-off and error analysis", "20 Apr - 10 May 2027", "Thesis Ch. 6"],
    ["Thesis write-up, revision and formatting", "1 Mar - 25 May 2027", "Complete thesis draft"],
    ["Thesis report submission", "28 May 2027", "Milestone"],
], [3.55, 1.35, 1.75], size=10, caption="Goals and milestones for Spring Semester 2027.")
para_before(G, "", after=4)
para_before(G, "If the schedule slips, scope is reduced in the order fixed in the proposal: halve the Stage 2 corpus, drop "
            "variant C, drop Stage 4, reduce the candidate pools to two models. Variants A and B and the hallucination "
            "measurement are not reduced.", 10.5)

# trailing empty paragraphs after each inserted block were removed; keep supervisor page as in the template
CGPA = "_________3.46___________"       # as entered by the student
for p in doc.paragraphs:
    if p.text.startswith("Current CGPA"):
        runs = [r for r in p.runs if "_" in r.text]
        runs[0].text = runs[0].text[:runs[0].text.index("_")] + CGPA
        for r in runs[1:]:
            r.text = ""
fix_core_rel(doc)
set_core(doc.core_properties, "Semester Progress Report, Fall 2026")
doc.save(OUT)
print("written", OUT)
