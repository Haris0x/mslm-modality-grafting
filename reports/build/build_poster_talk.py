"""Build the 3-minute poster talk, key numbers and likely questions as a Word document.

Usage: python build_poster_talk.py <out.docx>
"""
import os, sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor, Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docmeta import set_core

OUT = sys.argv[1]
NAVY, ACCENT = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x55, 0x97)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.54)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6)


def heading(text, level=1):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(16 if level == 1 else 13)
    r.font.color.rgb = NAVY if level == 1 else ACCENT
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    return p


def para(text, bold_lead=None, italic=False, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
        if size: r.font.size = Pt(size)
    r = p.add_run(text); r.italic = italic
    if size: r.font.size = Pt(size)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_)
    tcPr.append(shd)


def table(rows, widths, header=True):
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            c.text = ""
            r = c.paragraphs[0].add_run(val)
            r.font.size = Pt(10.5)
            c.paragraphs[0].paragraph_format.space_after = Pt(2)
            if header and i == 0:
                r.bold = True; shade(c, "DCE6F1")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ---------------------------------------------------------------- title
p = doc.add_paragraph()
r = p.add_run("Poster Talk: MS Thesis Seminar, ICONICS 2026")
r.bold = True; r.font.size = Pt(20); r.font.color.rgb = NAVY
para("Poster P-IV-04, Session IV, Wednesday 23 December 2026, 14:00–17:00, STEM Center. "
     "Session Chair: Dr. Sadiq Khan. Session Co-Chair: Dr. Muhammad Umer Farooq.", size=10.5)
para("Two versions: a brief talk of about 3 minutes (the time the notice allows) and a detailed talk of about 5 minutes, for when "
     "the Session Chair or Co-Chair lets you continue or asks for more. About 145 words a minute at a calm pace. Stand beside the poster "
     "and point to each section as you reach it. Say it in your own words; the scripts are a guide, not something to recite.", italic=True, size=10.5)

# ---------------------------------------------------------------- script
heading("1. Brief talk (about 3 minutes)")
SCRIPT = [
    ("Introduction (about 15 s). Point to the title.",
     "Good afternoon. I am Muhammad Haris Saeed, an MS CSIT student, supervised by Prof. Dr. Raheela Asif with Mr. Rohail Qamar "
     "as co-supervisor. My thesis is about adding vision to small language models using only free GPUs."),
    ("Problem (about 30 s). Point to Problem Statement.",
     "Vision-language models are expensive to train and run. Many teams already have a good small language model, or work in a "
     "language or domain where no vision-language model exists, so they have to add vision themselves. What is not settled is "
     "which vision encoder and which language model to combine, and whether benchmark scores of the separate models can tell "
     "us that before we spend GPU time. Grafted models may also describe objects that are not in the image."),
    ("Method (about 55 s). Point to the diagram, then the variants table.",
     "My method is modality grafting. I take a vision encoder from a donor model and keep it frozen. I take a small language "
     "model and keep it frozen too. Between them I place a new two-layer MLP projector, and that is the only part I train. "
     "There are four stages. Stage 1 screens candidates, using MMLU for the language models and POPE for the vision models. "
     "Stage 2 trains the projector on image and caption pairs. Stage 3 fine-tunes with LoRA so the model follows instructions. "
     "Stage 4, optional, quantizes the result. To answer my questions cleanly I train three variants that differ by one part "
     "each: A uses SigLIP with Ministral 3, B swaps the vision encoder for Gemma 4's, and C swaps the language model for Qwen2.5."),
    ("Progress (about 60 s). Point to Progress, the screening table, the loss chart.",
     "So far I have validated my evaluation harness: it reproduces published scores, MMLU 65.65 against 65.6 and POPE F1 86.25 "
     "against 87.2. All nine encoder and backbone combinations assemble and train on a free 16 GB T4. I also found and fixed a "
     "loading fault in TinyLLaVA Factory that halved memory, from 14.2 to 7.2 GB, and submitted the fix to the maintainers. "
     "Screening ranked Ministral 3 first among the language models and SigLIP first among the vision donors. In the pilot I "
     "trained all three variants on 20,000 caption pairs. The loss falls in each one and the captions match the images. "
     "Variants A and B reach about 74 POPE F1 on a small subset; C answers yes to everything, which is expected for a base "
     "model before instruction tuning. A full alignment run takes 46 to 65 GPU-hours, so corpus size is a planned trade-off."),
    ("Next steps (about 20 s). Point to Next Steps.",
     "Stage 2 starts on 5 January on a larger corpus, Stage 3 follows in February and March, then evaluation on POPE, CHAIR and "
     "four question-answering benchmarks, plus memory and speed. I plan to submit on 28 May. Thank you. I am happy to take questions."),
]
DETAILED = [
    ("Introduction (about 15 s). Point to the title and the logos.",
     "Good afternoon. I am Muhammad Haris Saeed, an MS CSIT student at NED University, supervised by Prof. Dr. Raheela Asif with "
     "Mr. Rohail Qamar as co-supervisor. My thesis asks how to give a small language model the ability to see, using only free hardware."),
    ("Problem (about 40 s). Point to Problem Statement.",
     "Vision-language models are expensive to train and run, which keeps them out of reach of many labs. A team may already have a "
     "strong small language model, or work in a language or domain where no released vision-language model exists, so it has to add "
     "vision itself. The usual recipe is a vision encoder, a small projector and the language model. What is not settled is which "
     "encoder and which language model to combine, and whether benchmark scores of the separate models can make that choice before "
     "expensive training. A grafted model may also describe objects that are not in the image."),
    ("Research questions (about 25 s). Point to Questions and Objectives.",
     "I ask three questions. Can POPE and MMLU scores of the separate models predict which pairing grafts best? At an identical "
     "budget, how much do the vision encoder and the language backbone each matter? And does grafting raise object hallucination, "
     "and at what memory and speed cost? My objectives follow: validate an evaluation harness, screen candidates, train three "
     "controlled variants on free GPUs, and report accuracy, hallucination, memory and speed together."),
    ("Method (about 60 s). Point to the diagram, the stages and the variants table.",
     "The method is modality grafting. A vision encoder from a donor model is frozen, and so is a small language model. Between them "
     "sits a new two-layer MLP projector that maps 256 image tokens into the language model's input space. That projector is the only "
     "part I train, which is why it fits on a free T4. Stage 1 screens candidates, MMLU for language models and POPE for the vision "
     "models that contain each encoder. Stage 2 trains the projector on image and caption pairs. Stage 3 fine-tunes with LoRA so "
     "the model follows instructions. Stage 4, if time allows, quantizes the result. To keep the comparison fair I train three "
     "variants that differ by one part. A pairs SigLIP with Ministral 3. B swaps in the Gemma 4 vision encoder, which isolates the "
     "encoder. C swaps in Qwen2.5-3B, which isolates the language model."),
    ("Progress: harness and toolchain (about 40 s). Point to the first Progress bullets.",
     "This semester covered Cycle 0, feasibility, and Cycle 1, the harness and a pilot. My evaluation harness reproduces published "
     "scores: MMLU 65.65 against 65.6, and POPE F1 86.25 against 87.2. I extended TinyLLaVA Factory for the newer models, and all "
     "nine encoder and backbone combinations assemble and train on a T4. I also found that the Factory loaded models in 32-bit "
     "instead of 16-bit. A one-line fix cut peak memory from 14.2 to 7.2 GB, and I submitted it upstream as pull request 214."),
    ("Progress: screening and pilot (about 65 s). Point to the screening table, the loss chart and the pilot table.",
     "Screening gave a clear ranking. Ministral 3 scored 69.63 on MMLU, ahead of Qwen2.5-3B-Instruct at 66.37, and SigLIP led the "
     "vision donors with a POPE F1 of 85.92, ahead of Gemma 4 at 84.50. Those rankings define the three variants. In the pilot I "
     "aligned the projector on 20,000 caption pairs for each one. The loss falls steadily in all three and the captions match the "
     "images. On a 300-question POPE subset, A scores 74.1 and B 74.3. C scores 67.8 only because it answers yes to everything, as "
     "the base Qwen model does before instruction tuning, so I do not read that as a real score. In a live demo, variant A answered "
     "six of eight yes/no questions correctly."),
    ("Limits and next steps (about 45 s). Look up, then point to Next Steps.",
     "To be clear about limits: these models are only aligned so far, and grafted models will be weaker than their donors. A full "
     "alignment run costs 46 to 65 GPU-hours, so corpus size is a planned trade-off. The contribution is a controlled, low-cost "
     "comparison and a way to choose components before spending compute. Stage 2 starts on 5 January on a larger corpus, Stage 3 "
     "runs in February and March, then I evaluate on POPE, CHAIR and four question-answering benchmarks, with memory and speed, and "
     "submit on 28 May. Thank you. I would be glad to answer questions."),
]


def script(items):
    for lead, body in items:
        p = doc.add_paragraph()
        r = p.add_run(lead); r.bold = True; r.font.color.rgb = ACCENT; r.font.size = Pt(10.5)
        p.paragraph_format.space_after = Pt(1); p.paragraph_format.keep_with_next = True
        para(body)


script(SCRIPT)
heading("2. Detailed talk (about 5 minutes)")
script(DETAILED)

# ---------------------------------------------------------------- numbers
heading("3. Numbers to know")
table([
    ["Item", "Value"],
    ["Harness check, MMLU 5-shot (Qwen2.5-3B)", "65.65 (published 65.6)"],
    ["Harness check, POPE F1 (TinyLLaVA-3.1B)", "86.25 (published 87.2)"],
    ["Loading fault fix (TinyLLaVA Factory)", "Peak GPU memory 14.21 GB → 7.15 GB; issue #213, pull request #214"],
    ["Language models, MMLU 5-shot", "Ministral 3 3B 69.63; Qwen2.5-3B-Instruct 66.37; Mistral 7B 4-bit 61.22; Gemma 4 E2B 48.42"],
    ["Vision models, POPE average F1", "Qwen2.5-VL-3B 86.16; PaliGemma 2 mix 85.92; Gemma 4 E2B 84.50; Ministral 3 80.19"],
    ["Pilot (20,000 pairs, batch 4)", "A: loss 5.08 → 2.85, 1.18 s/step, 14.1 GB, POPE subset F1 74.1\n"
                                      "B: 5.05 → 3.20, 1.68 s/step, 13.7 GB, 74.3\n"
                                      "C: 4.91 → 2.64, 0.99 s/step, 14.0 GB, 67.8 (answers yes to all)"],
    ["Full Stage 2 corpus (558k pairs)", "About 46 GPU-hours (A), 65 (B), 38 (C) per run"],
    ["Image tokens per donor", "256 for every encoder"],
    ["Demo, variant A", "6 of 8 yes/no questions correct, about 2 s per image"],
    ["Key dates", "Stage 2 from 5 Jan 2027; Stage 3 Feb–Mar; submission 28 May 2027"],
], [5.6, 10.8])

# ---------------------------------------------------------------- Q&A
heading("4. Likely questions")
QA = [
    ("Why not just use Qwen2.5-VL or another released model?",
     "The goal is not to beat released models, which used far more compute. It is a controlled comparison: under the same small "
     "budget, which vision encoder and which language model matter, and can cheap benchmarks choose them. That is the decision "
     "anyone building a small vision-language model on limited hardware has to make."),
    ("Why train only the projector?",
     "The vision encoder and the language model are already trained and were never trained together. The projector is the new "
     "translator between them. It is small, about 7 to 13 million parameters against billions in the frozen parts, which is why it fits on a free GPU."),
    ("Why can't you just connect the two models without training?",
     "Each model has its own internal representation, and the sizes do not even match. An untrained projector gives the "
     "language model noise. Training on captions teaches it to translate."),
    ("What is an MLP projector, and why not a Q-Former or cross-attention?",
     "It is a two-layer network that maps each image feature into the language model's word-embedding space. It is the standard "
     "connector in open models since LLaVA-1.5 and is cheap to train. Q-Former and cross-attention need much more data and compute, "
     "and cross-attention unfreezes the language model, which breaks the grafting design. Studies such as TinyLLaVA and Prismatic "
     "found the connector matters less than the encoder and the language model, so I keep it fixed."),
    ("Why TinyLLaVA Factory?",
     "It is built for assembling small vision-language models from interchangeable parts, and it implements the two-stage recipe. "
     "I validated it by reproducing TinyLLaVA's published POPE score, and extended it for the newer models."),
    ("What does POPE measure?",
     "Whether a model says an object is in an image when it is not. It asks 8,910 yes/no questions on COCO photos at three "
     "difficulty levels (random, popular, adversarial) and reports F1. CHAIR complements it by counting invented objects in free captions."),
    ("Why does variant C answer yes to everything?",
     "Those questions did use the image, so this is not a bug in the test. It is the behaviour of the base Qwen model before "
     "instruction tuning. Stage 3 is meant to correct it, so I do not read 67.8 as a real score yet."),
    ("Why is Gemma 4 E2B's MMLU so low?",
     "I checked precision first: fp16 and bf16 scored within one point of each other, so it is not a precision problem. "
     "\"E2B\" means about 2B effective parameters, so a lower score is plausible for its size. It stays in the study as a vision donor."),
    ("A 20,000-pair pilot is small. How will you scale?",
     "The pilot was to confirm that training works and to measure cost. Full Stage 2 on 558k pairs takes 46 to 65 GPU-hours per "
     "run, so I plan half the corpus if time requires. That choice, and the number of seeds, is one I will agree with my supervisor."),
    ("How is this different from Prismatic VLMs, MM1 or Cambrian-1?",
     "They also study encoder and backbone choices, but at larger scale and with their own training. I work at small scale, combine "
     "parts from different released models, use free hardware, and measure hallucination, memory and speed together."),
    ("Can three variants really answer RQ1?",
     "Not conclusively. Three variants can suggest whether screening predicts graft quality, but not prove it. POPE also scores a "
     "whole model, so it is indirect evidence about the encoder. I say this in the thesis and treat \"screening did not predict "
     "quality\" as a valid finding too."),
    ("What if the variants come out very close?",
     "That is the main risk, because seed noise could hide real differences. It is why the design uses three seeds and identical settings."),
    ("What was the TinyLLaVA bug?",
     "The loader computed the half-precision setting but did not pass it on, so models loaded in 32-bit and used twice the memory. "
     "A one-line fix brought peak memory from 14.21 to 7.15 GB with identical output. I reported it as issue #213 and opened pull request #214."),
    ("Why 256 image tokens for every encoder?",
     "It keeps sequence length and compute equal, so differences come from the encoder itself. The limitation is that resolution is "
     "reduced unevenly, which may disadvantage encoders built for high resolution."),
    ("Why free T4 GPUs?",
     "The thesis asks what is possible on resource-constrained hardware, and efficiency numbers must come from that class of GPU. "
     "Memory, time to first token and tokens per second are measured on the T4."),
    ("What is the difference between a stage and a cycle?",
     "Stages are the steps of building the model: screening, alignment, instruction tuning, quantization. Cycles are rounds of the spiral "
     "project plan. This semester covered Cycle 0 and Cycle 1, which completed Stage 1 and piloted Stage 2."),
    ("What are the limitations?",
     "At this point the models only caption and answer simple yes/no questions. The demo missed objects rather than inventing them, "
     "which fits a model with only Stage 2 training. The grafted models will be weaker than their donors; the contribution is the "
     "controlled comparison and the selection method."),
]
for i, (q, a) in enumerate(QA, 1):
    p = doc.add_paragraph()
    r = p.add_run(f"Q{i}. {q}"); r.bold = True; r.font.color.rgb = NAVY
    p.paragraph_format.space_after = Pt(1); p.paragraph_format.keep_with_next = True
    para(a)

heading("5. Before you go", 2)
for t in [
    "Reach the venue before 14:00 and put the poster at P-IV-04 before the first paper starts. Stay for the whole session.",
    "Practise both talks aloud with a timer. If you run over in the brief talk, cut the last two sentences of Progress.",
    "Remove the poster when the session ends.",
]:
    p = doc.add_paragraph(t, style="List Bullet")

set_core(doc.core_properties, "Poster Talk, MS Thesis Seminar, ICONICS 2026")
doc.save(OUT)
print("saved", OUT)
