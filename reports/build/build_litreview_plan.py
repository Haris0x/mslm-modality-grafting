"""Literature review plan (thesis Chapter 2): Word document and reading tracker spreadsheet.

Usage: python build_litreview_plan.py <out.docx> <out.xlsx>
"""
import sys
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

OUT_DOCX, OUT_XLSX = sys.argv[1], sys.argv[2]
NAVY, BLUE, HEAD_FILL = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x55, 0x97), "DCE6F1"

# ------------------------------------------------------------------ reading list
# (id, section, priority, short citation, year, venue / status, proposal ref, why it matters)
# priority: 1 = closest related work, read in full first; 2 = core background; 3 = context, skim
P = []
def add(sec, pri, cite, year, venue, ref, why):
    P.append((sec, pri, cite, year, venue, ref, why))

S2, S3, S4, S5, SM = "2.2 Backbones", "2.3 Architecture", "2.4 Adaptation", "2.5 Evaluation", "2.1 Method"
add("Survey", 1, "Wang et al., A comprehensive survey of small language models", 2024, "arXiv (base survey)", "1", "Frames the review; open problems Sec. 9.4, 9.5, 9.7")
add(S2, 2, "Kaplan et al., Scaling laws for neural language models", 2020, "arXiv", "4", "Why size alone does not set quality")
add(S2, 2, "Hoffmann et al., Training compute-optimal LLMs (Chinchilla)", 2022, "NeurIPS", "5", "Small models trained on more data")
add(S2, 3, "Abdin et al., Phi-3 technical report", 2024, "arXiv", "6", "Data-quality route to strong small models")
add(S2, 2, "Qwen Team, Qwen2.5 technical report", 2024, "arXiv", "7", "Candidate backbone (variant C)")
add(S2, 3, "Qwen Team, Qwen3 technical report", 2025, "arXiv", "8", "Context: newer family")
add(S2, 3, "Meta AI, Llama 3.2 model card", 2024, "Blog / model card", "9", "Context: small open backbones")
add(S2, 3, "Gemma Team, Gemma 3 technical report", 2025, "arXiv", "10", "Predecessor of the Gemma 4 candidate")
add(S2, 3, "Ben Allal et al., SmolLM2", 2025, "arXiv", "11", "Context: data-centric small models")
add(S2, 3, "Zhang et al., TinyLlama", 2024, "arXiv", "45", "Over-trained tiny models")
add(S2, 1, "Google DeepMind, Gemma 4 technical report or model card", 2026, "official source to locate", "new", "Screened candidate; vision donor of variant B")
add(S2, 1, "Mistral AI, Ministral 3 model card or release notes", 2025, "official source to locate", "new", "Selected backbone (variants A and B)")
add(S2, 2, "Jiang et al., Mistral 7B", 2023, "arXiv", "new", "Screened candidate (4-bit)")
add(S3, 2, "Radford et al., CLIP", 2021, "ICML", "29", "Contrastive vision encoders")
add(S3, 1, "Zhai et al., SigLIP: Sigmoid loss for language image pre-training", 2023, "ICCV", "30", "Encoder of variants A and C")
add(S3, 2, "Tschannen et al., SigLIP 2", 2025, "arXiv", "new", "Current SigLIP generation; encoder context")
add(S3, 2, "Li et al., BLIP-2 (Q-Former)", 2023, "ICML", "31", "Alternative connector")
add(S3, 3, "Alayrac et al., Flamingo", 2022, "NeurIPS", "32", "Alternative connector (resampler)")
add(S3, 3, "Xiao et al., Florence-2", 2024, "CVPR", "33", "Non-separable design (donor eligibility)")
add(S3, 1, "Liu et al., Visual instruction tuning (LLaVA)", 2023, "NeurIPS", "2", "Two-stage recipe used in Stages 2-3")
add(S3, 1, "Liu et al., Improved baselines with visual instruction tuning (LLaVA-1.5)", 2024, "CVPR", "12", "MLP projector; data mixture")
add(S3, 3, "Zhu et al., MiniGPT-4", 2024, "ICLR", "46", "Single projection layer suffices with strong backbone")
add(S3, 1, "Zhou et al., TinyLLaVA", 2024, "arXiv", "3", "Encoder x backbone ablation at small scale (closest)")
add(S3, 1, "Jia et al., TinyLLaVA Factory", 2024, "arXiv", "47", "Implementation vehicle")
add(S3, 1, "Karamcheti et al., Prismatic VLMs: Investigating the design space of visually-conditioned LMs", 2024, "ICML", "new", "Controlled design-space study: encoder and backbone choice (RQ1, RQ2)")
add(S3, 1, "Laurencon et al., What matters when building vision-language models? (Idefics2)", 2024, "NeurIPS", "new", "Ablates backbone vs encoder contribution (RQ1, RQ2)")
add(S3, 1, "McKinzie et al., MM1: Methods, analysis and insights from multimodal LLM pre-training", 2024, "ECCV", "new", "Encoder and resolution matter more than connector")
add(S3, 1, "Tong et al., Cambrian-1: A fully open, vision-centric exploration of multimodal LLMs", 2024, "NeurIPS", "new", "Compares many vision encoders in one recipe")
add(S3, 2, "Lin et al., VILA: On pre-training for visual language models", 2024, "CVPR", "new", "Frozen vs trained LLM during alignment")
add(S3, 2, "Beyer et al., PaliGemma", 2024, "arXiv", "14", "Vision donor family")
add(S3, 1, "Steiner et al., PaliGemma 2", 2024, "arXiv", "new", "Actual vision donor (SigLIP) of variants A and C")
add(S3, 2, "Agrawal et al., Pixtral 12B", 2024, "arXiv", "new", "Encoder inside Ministral 3 (screened donor)")
add(S3, 2, "Bai et al., Qwen2.5-VL technical report", 2025, "arXiv", "15", "Baseline; ineligible donor (entangled encoder)")
add(S3, 2, "Marafioti et al., SmolVLM", 2025, "arXiv", "13", "Small VLM baseline")
add(S3, 3, "Chu et al., MobileVLM", 2023, "arXiv", "new", "Small VLM for devices")
add(S3, 3, "Yao et al., MiniCPM-V", 2024, "arXiv", "new", "Small VLM for devices")
add(S3, 3, "He et al., Efficient multimodal learning from data-centric perspective (Bunny)", 2024, "arXiv", "new", "Small VLM; data over size")
add(S4, 1, "Hu et al., LoRA", 2022, "ICLR", "34", "Stage 3 adaptation")
add(S4, 2, "Dettmers et al., QLoRA", 2023, "NeurIPS", "35", "4-bit fine-tuning")
add(S4, 2, "Frantar et al., GPTQ", 2023, "ICLR", "16", "Stage 4 candidate method")
add(S4, 2, "Lin et al., AWQ", 2024, "MLSys", "17", "Stage 4 candidate method")
add(S4, 1, "Li et al., MBQ: Modality-balanced quantization for VLMs", 2025, "CVPR", "36", "Quantizing multimodal models (RQ4)")
add(S4, 2, "Jin et al., Efficient multimodal LLMs: A survey", 2024, "arXiv", "51", "Efficiency landscape for MLLMs")
add(S4, 3, "Sanh et al., DistilBERT", 2019, "NeurIPS workshop", "48", "Distillation (out of scope, background)")
add(S4, 3, "Gu et al., MiniLLM", 2024, "ICLR", "49", "Distillation (background)")
add(S4, 3, "Xu et al., Survey on knowledge distillation of LLMs", 2024, "arXiv", "50", "Distillation (background)")
add(S4, 2, "Micikevicius et al., Mixed precision training", 2018, "ICLR", "new", "fp16 + loss scaling used on the T4")
add(S4, 2, "Chen et al., Training deep nets with sublinear memory cost (gradient checkpointing)", 2016, "arXiv", "new", "Memory-saving method tested in the pilot; too slow on the T4")
add(S5, 2, "Hendrycks et al., MMLU", 2021, "ICLR", "41", "Stage 1 language screening")
add(S5, 3, "Cobbe et al., GSM8K", 2021, "arXiv", "42", "Language benchmark")
add(S5, 3, "Zellers et al., HellaSwag", 2019, "ACL", "43", "Language benchmark")
add(S5, 3, "Lin et al., TruthfulQA", 2022, "ACL", "52", "Language benchmark")
add(S5, 3, "Zhou et al., IFEval", 2023, "arXiv", "44", "Language benchmark")
add(S5, 2, "Goyal et al., VQAv2", 2017, "CVPR", "37", "Multimodal benchmark")
add(S5, 2, "Hudson and Manning, GQA", 2019, "CVPR", "38", "Multimodal benchmark")
add(S5, 2, "Singh et al., TextVQA", 2019, "CVPR", "39", "Multimodal benchmark")
add(S5, 2, "Liu et al., MMBench", 2024, "ECCV", "40", "Multimodal benchmark")
add(S5, 3, "Lu et al., ScienceQA", 2022, "NeurIPS", "53", "Optional benchmark")
add(S5, 3, "Fu et al., MME", 2023, "arXiv", "54", "Optional benchmark")
add(S5, 3, "Yue et al., MMMU", 2024, "CVPR", "55", "Optional benchmark")
add(S5, 1, "Rohrbach et al., Object hallucination in image captioning (CHAIR)", 2018, "EMNLP", "18", "Hallucination metric (RQ3)")
add(S5, 1, "Li et al., Evaluating object hallucination in LVLMs (POPE)", 2023, "EMNLP", "19", "Hallucination metric used throughout (RQ3)")
add(S5, 2, "Guan et al., HallusionBench", 2024, "CVPR", "56", "Hallucination beyond objects")
add(S5, 1, "Bai et al., Hallucination of multimodal LLMs: A survey", 2024, "arXiv", "new", "Organises causes, incl. language priors (RQ3)")
add(S5, 2, "Wang et al., AMBER: LLM-free hallucination benchmark", 2023, "arXiv", "new", "Alternative to CHAIR for generative hallucination")
add(S5, 2, "Zhang et al., LMMs-Eval: Reality check on the evaluation of LMMs", 2024, "arXiv", "new", "Evaluation framework and reproducibility")
add(S5, 2, "Duan et al., VLMEvalKit", 2024, "ACM MM", "new", "Evaluation framework")
add(S5, 2, "Biderman et al., Lessons from the trenches on reproducible evaluation of LMs", 2024, "arXiv", "new", "lm-evaluation-harness; reproducibility")
add(S5, 3, "Huang et al., TrustLLM", 2024, "ICML", "57", "Trustworthiness context")
add(S5, 3, "Chen et al., FrugalGPT", 2023, "arXiv", "58", "SLM-LLM collaboration (consider trimming)")
add(S5, 3, "Ong et al., RouteLLM", 2024, "arXiv", "59", "SLM-LLM collaboration (consider trimming)")
add(SM, 2, "Kitchenham and Charters, Guidelines for SLRs in software engineering", 2007, "Tech. report", "25", "Review protocol")
add(SM, 2, "Page et al., The PRISMA 2020 statement", 2021, "BMJ", "new", "Flow diagram of the review")
add(SM, 2, "Wohlin, Guidelines for snowballing in systematic literature studies", 2014, "EASE", "new", "Backward and forward snowballing")
add(SM, 3, "Keshav, How to read a paper", 2007, "ACM SIGCOMM CCR", "new", "Three-pass reading method")
add(SM, 3, "Weihrich, The TOWS matrix; Helms and Nixon, SWOT review", 1982, "LRP; JSM", "26, 27", "SWOT synthesis")

# recent journal articles requested by the co-supervisor (verified against Crossref; see reports/build/journal_papers.json)
import json, os
JOURNAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "journal_papers.json"), encoding="utf-8"))
JSEC = {"Small and efficient vision-language models": S3, "Hallucination and evaluation of vision-language models": S5,
        "Efficient adaptation and deployment": S4}
for j in JOURNAL:
    title = j["citation"].split("“")[1].split("”")[0].rstrip(",")
    add(JSEC[j["group"]], 2, f"{j['short']}, {title}", j["year"], j["venue"], "journal", j["key_findings"])

# ------------------------------------------------------------------ document helpers
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)


def heading(text, level):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.font.size = True, Pt({0: 18, 1: 14, 2: 12}[level])
    r.font.color.rgb = NAVY if level < 2 else BLUE
    p.paragraph_format.space_before = Pt(12 if level else 0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    return p


def para(text, bold_prefix=None, italic=False, size=11):
    p = doc.add_paragraph()
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    r = p.add_run(text)
    r.italic, r.font.size = italic, Pt(size)
    p.paragraph_format.space_after = Pt(4)
    return p


def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(text)
    p.paragraph_format.space_after = Pt(2)
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(rows, widths, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            c.text = ""
            r = c.paragraphs[0].add_run(str(val))
            r.font.size = Pt(size)
            if i == 0:
                r.bold = True
                shade(c, HEAD_FILL)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ------------------------------------------------------------------ content
heading("Literature Review Plan — Thesis Chapter 2", 0)
para("MS Thesis: Multimodal Small Language Models — Benchmark-Driven Modality Grafting for Resource-Constrained "
     "Vision-Language Deployment", italic=True)
para("Plan date: 28 November 2026. Companion file: Literature_Review_Tracker.xlsx (reading list and search log).", italic=True, size=10)

heading("1. Purpose and Output", 1)
para("This plan turns Section 3 of the approved proposal into Chapter 2 of the thesis. The proposal scheduled the "
     "review for 17 August to 31 October 2026; it is behind that schedule and is now planned to finish as a full "
     "draft by 21 February 2027, before the thesis write-up starts in March. Most of the reading falls in "
     "December and January, while Stage 2 training runs unattended on Kaggle.")
bullet("Chapter 2 of the thesis, about 7,000–9,000 words (confirm the expected length with the supervisor).", "Output: ")
bullet("the review-flow figure (proposal Figure 2), the comparison table of related work (proposal Table 6) and "
       "the SWOT table (proposal Table 7), all updated.", "Also: ")
bullet("the proposal's four themes and its 59 references, re-read and extended.", "Starting point: ")
para("What has changed since the proposal and must now be covered:", bold_prefix="")
bullet("The screened candidates are Gemma 4 E2B, Ministral 3 3B, Qwen2.5-3B and Mistral 7B (backbones) and PaliGemma 2, "
       "Gemma 4 and Ministral 3 / Pixtral (vision donors). Their own technical reports or model cards are not yet cited.")
bullet("Four controlled design-space studies (Prismatic VLMs, Idefics2, MM1, Cambrian-1) ask how much the vision "
       "encoder and the backbone each contribute. They are the closest related work to RQ1 and RQ2 and are missing "
       "from the proposal; the review must state clearly how this thesis differs from them.")
bullet("The training setup now depends on fp16 mixed precision on the T4; gradient checkpointing was tested "
       "and rejected (22-30% slower). Both are cited briefly where the method is described.")
bullet("Pilot findings that link to the literature: the base Qwen model answering \"yes\" to every POPE question "
       "(language prior, POPE paper) and the slower Gemma 4 encoder (efficiency literature).")

heading("2. Schedule", 1)
para("The schedule leaves the exam (7 December) and the progress presentation (around 15 December) clear.")
table([
    ["Dates", "Work", "Effort", "Done when"],
    ["28 Nov – 4 Dec", "Set up Zotero (with Better BibTeX) and import the 59 proposal references; open the tracker; "
     "write the search strings (Section 3) and test each once.", "3–4 h", "Library and tracker ready; strings saved"],
    ["5 – 7 Dec", "Exam. No review work.", "–", "–"],
    ["8 – 14 Dec", "Presentation preparation. Run the database searches only and log the counts.", "2–3 h",
     "Search log filled; counts ready for one presentation line"],
    ["16 – 31 Dec", "Title and abstract screening; full reading of all Priority 1 papers (about 20).", "12–15 h",
     "Priority 1 rows marked 'extracted' in the tracker"],
    ["1 – 17 Jan", "Snowballing from Priority 1 papers; full reading of Priority 2 papers (about 30); "
     "skim Priority 3.", "15–18 h", "All included papers extracted; flow counts final"],
    ["18 Jan – 7 Feb", "Write Sections 2.2–2.5, one per week-half (about 1,800 words each).", "15–20 h",
     "Four section drafts"],
    ["8 – 21 Feb", "Write 2.1 (method, flow figure) and 2.6 (comparison table, SWOT, gaps to RQs); edit; send to "
     "Ma'am and Sir Rohail.", "10–12 h", "Full chapter draft sent (21 Feb)"],
    ["Mar – Apr", "Revise after feedback; repeat the searches on 1 April for new papers; freeze the chapter.", "6–8 h",
     "Chapter frozen by 30 April"],
], [2.6, 8.2, 1.6, 4.2])

heading("3. Review Protocol", 1)
para("The protocol follows the proposal (Section 2.1, Kitchenham and Charters guidelines) with two additions: "
     "the year range is extended to 2027, and backward and forward snowballing (Wohlin) is used from the "
     "Priority 1 papers, because the closest related work was found that way rather than by keyword search.")
heading("3.1 Review questions", 2)
table([
    ["Review question", "Chapter section", "Serves"],
    ["LRQ1. What makes a sub-4B language model a strong backbone, and is text-only strength known to predict "
     "multimodal quality?", "2.2", "RQ1"],
    ["LRQ2. How do vision encoder, connector and backbone each affect VLM quality, and what do controlled "
     "design-space studies show?", "2.3", "RQ1, RQ2"],
    ["LRQ3. Which adaptation and compression methods fit a 16 GB GPU, and how does quantization affect "
     "multimodal models?", "2.4", "RQ4"],
    ["LRQ4. How are multimodal quality and object hallucination measured, and what drives hallucination?",
     "2.5", "RQ3"],
], [10.5, 2.4, 3.0])
heading("3.2 Sources and search strings", 2)
para("Sources: IEEE Xplore, ACM Digital Library, Springer, ScienceDirect, arXiv, OpenReview, CVF Open Access, "
     "Google Scholar (as in the proposal), plus Semantic Scholar for snowballing. Adapt the syntax per database "
     "and log every run in the tracker (date, database, string, filters, number of hits).")
table([
    ["Theme", "Search string"],
    ["Backbones", "(\"small language model\" OR \"SLM\" OR \"compact language model\") AND (\"technical report\" OR "
     "\"scaling\" OR \"backbone\")"],
    ["Architecture", "(\"vision-language model\" OR \"multimodal large language model\" OR \"LVLM\") AND (\"vision encoder\" "
     "OR \"connector\" OR \"projector\" OR \"design space\" OR \"ablation\")"],
    ["Small VLMs", "(\"small\" OR \"efficient\" OR \"mobile\" OR \"tiny\") AND (\"vision-language model\" OR \"multimodal "
     "language model\")"],
    ["Adaptation", "(\"LoRA\" OR \"parameter-efficient\" OR \"quantization\") AND (\"vision-language\" OR \"multimodal\")"],
    ["Hallucination", "(\"object hallucination\" OR \"hallucination\") AND (\"vision-language\" OR \"multimodal\" OR \"LVLM\")"],
    ["Evaluation", "(\"benchmark\" OR \"evaluation framework\") AND (\"multimodal\" OR \"vision-language\") AND "
     "(\"reproducib*\" OR \"harness\")"],
], [2.8, 13.1])
heading("3.3 Inclusion and exclusion", 2)
bullet("Include: 2021–2027; English; peer-reviewed, or arXiv preprints from established groups (status noted); "
       "model technical reports and official model cards for the candidate models; studies of models up to "
       "about 8B parameters, or larger only when the method is the point (e.g. LoRA, POPE).")
bullet("Exclude: no empirical evaluation; video, audio or robotics focus; closed models without technical detail; "
       "duplicates and superseded versions (cite the latest).")
bullet("Load-bearing claims (the gap, the contribution) are supported by peer-reviewed sources where possible.")

heading("4. Chapter Structure", 1)
para("Each section is written as an argument towards the research gap, not as a list of paper summaries. "
     "Every section ends with one paragraph stating what is missing and which research question takes it up.")
table([
    ["Section", "Must answer", "Key papers (P1 = read first)"],
    ["2.1 Review method", "How the literature was found and selected; flow counts.",
     "Kitchenham; PRISMA 2020; Wohlin; SWOT sources"],
    ["2.2 Small language models as backbones", "Why small models are now strong (data, training length); the "
     "candidate families; that no work tests text-only strength as a predictor of multimodal quality.",
     "Kaplan; Chinchilla; Phi-3; Qwen2.5; Gemma 4 (P1); Ministral 3 (P1); Mistral 7B"],
    ["2.3 Vision-language architecture and design space", "Encoder, connector, backbone; the two-stage recipe; "
     "small VLMs; what controlled studies found about encoder vs backbone; how grafting differs from them.",
     "LLaVA, LLaVA-1.5, TinyLLaVA, SigLIP, PaliGemma 2 (P1); Prismatic, Idefics2, MM1, Cambrian-1 (P1); "
     "BLIP-2, Pixtral, SmolVLM, Qwen2.5-VL"],
    ["2.4 Efficient adaptation and compression", "LoRA/QLoRA for Stage 3; GPTQ/AWQ for Stage 4; why multimodal "
     "quantization differs; memory-saving training on small GPUs.",
     "LoRA, MBQ (P1); QLoRA; GPTQ; AWQ; mixed precision; gradient checkpointing; MLLM efficiency survey"],
    ["2.5 Evaluation, hallucination and benchmarking", "Benchmarks per modality; CHAIR and POPE; language priors "
     "as a cause; that accuracy, hallucination and efficiency are rarely reported together.",
     "POPE, CHAIR, hallucination survey (P1); HallusionBench; AMBER; lmms-eval; VLMEvalKit; lm-eval-harness"],
    ["2.6 Synthesis and research gap", "Comparison table; SWOT; gaps mapped to RQ1–RQ4.",
     "All Priority 1 papers"],
], [3.6, 6.4, 5.9])

heading("5. Reading and Note-Taking", 1)
bullet("Three passes (Keshav): abstract, figures and conclusion first; then the method and results; a full "
       "third pass only for Priority 1 papers.", "Reading: ")
bullet("for every included paper, fill one tracker row: problem, method, models and scale, data, main result "
       "(with numbers), limitation, relevance to RQ1–RQ4.", "Extraction: ")
bullet("before writing a section, sort its tracker rows by the claim they support, not by paper; each "
       "paragraph then makes one claim backed by several sources.", "Synthesis: ")
bullet("IEEE style as in the proposal. Check every reference against the publisher or arXiv page before it "
       "goes into the thesis; the venues in the tracker for new papers are from memory and must be verified.", "Citations: ")

heading("6. Reading List Summary", 1)
counts = {}
for sec, pri, *_ in P:
    counts.setdefault(sec, [0, 0, 0])[pri - 1] += 1
rows = [["Section", "Priority 1", "Priority 2", "Priority 3", "Of which new"]]
for sec in ["Survey", SM, S2, S3, S4, S5]:
    c = counts.get(sec, [0, 0, 0])
    rows.append([sec, c[0], c[1], c[2], sum(1 for p in P if p[0] == sec and p[5] == "new")])
rows.append(["Total", *[sum(counts[s][i] for s in counts) for i in range(3)], sum(1 for p in P if p[5] == "new")])
table(rows, [4.5, 2.4, 2.4, 2.4, 2.4], size=10)
para(f"{len(P)} papers are listed in the tracker: the proposal's references (except the project-management sources) "
     f"and {sum(1 for p in P if p[5] == 'new')} new ones. Searching and snowballing will add more; expect "
     "60–80 included papers, of which about 40–50 are cited in the chapter.")
heading("Priority 1 papers", 2)
for sec, pri, cite, year, venue, ref, why in P:
    if pri == 1:
        bullet(f"{cite} ({venue}, {year}) — {why}.")

heading("7. Checklist", 1)
for t in ["Zotero library holds all tracker papers; BibTeX export works",
          "Search log complete; flow counts recorded (identified, screened, full text, included)",
          "All Priority 1 and 2 papers extracted in the tracker",
          "Gemma 4 and Ministral 3 official sources found and cited",
          "Each of 2.2–2.5 ends with a gap paragraph linked to an RQ",
          "Comparison table and SWOT updated with the design-space studies",
          "Every reference verified against its source page",
          "Draft sent to the supervisor and co-supervisor (21 Feb 2027)"]:
    bullet("☐ " + t)

doc.save(OUT_DOCX)

# ------------------------------------------------------------------ tracker spreadsheet
wb = Workbook()
hdr_font, hdr_fill = Font(bold=True), PatternFill("solid", fgColor=HEAD_FILL)
ws = wb.active
ws.title = "Reading list"
cols = ["ID", "Section", "Priority", "Citation", "Year", "Venue / status", "Proposal ref", "Why it matters",
        "Status", "Problem", "Method", "Models and scale", "Main result", "Limitation", "Relevance (RQ)", "Notes"]
ws.append(cols)
for i, (sec, pri, cite, year, venue, ref, why) in enumerate(sorted(P, key=lambda p: (p[0], p[1])), 1):
    ws.append([i, sec, pri, cite, year, venue, ref, why, "to read"])
widths = [5, 16, 8, 60, 6, 16, 10, 45, 11, 30, 30, 22, 30, 30, 12, 30]
for j, w in enumerate(widths):
    ws.column_dimensions[chr(65 + j)].width = w
dv = DataValidation(type="list", formula1='"to read,skimmed,read,extracted,cited,excluded"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"I2:I{len(P) + 200}")
ws.freeze_panes = "E2"
ws.auto_filter.ref = f"A1:P{len(P) + 1}"

sl = wb.create_sheet("Search log")
sl.append(["Date", "Database", "Theme", "Search string", "Filters", "Hits", "After title/abstract", "After full text", "Notes"])
strings = {"Backbones": '("small language model" OR "SLM" OR "compact language model") AND ("technical report" OR "scaling" OR "backbone")',
           "Architecture": '("vision-language model" OR "multimodal large language model" OR "LVLM") AND ("vision encoder" OR "connector" OR "projector" OR "design space" OR "ablation")',
           "Small VLMs": '("small" OR "efficient" OR "mobile" OR "tiny") AND ("vision-language model" OR "multimodal language model")',
           "Adaptation": '("LoRA" OR "parameter-efficient" OR "quantization") AND ("vision-language" OR "multimodal")',
           "Hallucination": '("object hallucination" OR "hallucination") AND ("vision-language" OR "multimodal" OR "LVLM")',
           "Evaluation": '("benchmark" OR "evaluation framework") AND ("multimodal" OR "vision-language") AND ("reproducib*" OR "harness")'}
for db in ["IEEE Xplore", "ACM DL", "arXiv", "Google Scholar"]:
    for theme, s in strings.items():
        sl.append(["", db, theme, s, "2021-2027", "", "", "", ""])
for j, w in enumerate([11, 14, 14, 80, 11, 8, 12, 12, 30]):
    sl.column_dimensions[chr(65 + j)].width = w
sl.freeze_panes = "A2"

jt = wb.create_sheet("Journal table")
jt.append(["Reference", "Year", "Proposed methodology", "Model / technique", "Dataset", "Key findings", "Limitations",
           "Publisher", "Theme", "Full citation"])
for j in JOURNAL:
    jt.append([f"{j['short']} – {j['venue']}", j["year"], j["methodology"], j["model_technique"], j["dataset"],
               j["key_findings"], j["limitations"], j["publisher"], j["group"], j["citation"]])
jt.append([])
jt.append(["* Limitation assessed by the author; others are stated in the papers. Every entry was verified against its Crossref DOI record."])
for j, w in enumerate([28, 6, 40, 28, 28, 40, 34, 10, 22, 70]):
    jt.column_dimensions[chr(65 + j)].width = w
jt.freeze_panes = "B2"

fl = wb.create_sheet("Flow counts")
for row in [["Stage", "Count", "Note"], ["Records identified (databases)", "", "sum of Hits in Search log"],
            ["Records from snowballing", "", ""], ["Duplicates removed", "", ""], ["Screened (title/abstract)", "", ""],
            ["Excluded at screening", "", ""], ["Full text assessed", "", ""], ["Excluded at full text (with reasons)", "", ""],
            ["Included in the review", "", ""]]:
    fl.append(row)
fl.column_dimensions["A"].width, fl.column_dimensions["B"].width, fl.column_dimensions["C"].width = 38, 10, 40
for sheet in (ws, sl, jt, fl):
    for c in sheet[1]:
        c.font, c.fill = hdr_font, hdr_fill
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)
wb.save(OUT_XLSX)
print("written", OUT_DOCX, OUT_XLSX, len(P), "papers")
