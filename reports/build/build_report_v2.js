// Cycle 1 Progress Report v2: Factory integration (NB07, NB08) and recommendations
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, Footer, PageNumber, LevelFormat,
} = require("docx");

const OUT = process.argv[2];
const W = 9026; // A4 width minus two 1-inch margins (DXA)
const GREY = "A6A6A6";
const border = { style: BorderStyle.SINGLE, size: 4, color: GREY };
const borders = { top: border, bottom: border, left: border, right: border };

// **bold** markup inside a string -> runs
function runs(text, opts = {}) {
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), bold: true, ...opts }) : new TextRun({ text: t, ...opts }));
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120 }, ...opts });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const B = (text, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(text), spacing: { after: 60 } });
const N = (text) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(text), spacing: { after: 60 } });

function table(headers, rows, widths) {
  const withWidths = (row) => new TableRow({
    tableHeader: row === headers,
    children: row.map((c, i) => new TableCell({
      borders, width: { size: widths[i], type: WidthType.DXA },
      shading: row === headers ? { fill: "DCE6F1", type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ children: runs(String(c), { size: 19, bold: row === headers ? true : undefined }) })],
    })),
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [withWidths(headers), ...rows.map(withWidths)],
  });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 60 } });

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Cycle 1 Progress Report (v2)")] }),
  P("**Multimodal Small Language Models: Benchmark-Driven Modality Grafting for Resource-Constrained Vision-Language Deployment**"),
  table(["Item", "Detail"], [
    ["Student", "Muhammad Haris Saeed (CT-056/2025), MS-CSIT, NED University of Engineering & Technology"],
    ["Supervisor / Co-supervisor", "Prof. Dr. Raheela Asif / Rohail Qamar"],
    ["Date", "26 October 2026"],
    ["Covers", "Work after the Cycle 1 Progress Report of 24 October 2026: Notebooks 07–08, project repository, recommendations for Stage 1 and the pilot"],
  ], [2400, 6626]),
  gap(),

  H1("1. Summary"),
  B("**TinyLLaVA Factory fp16 loading fixed (Notebook 07).** Peak GPU memory on the Factory path fell from 14.21 GB to 7.15 GB, equal to the Hugging Face path, with identical output."),
  B("**All selected models now work inside TinyLLaVA Factory (Notebook 08).** All 9 backbone x vision-donor grafts (Gemma 4 E2B, Ministral 3 3B, Qwen2.5-3B x Gemma 4, Pixtral, SigLIP) assemble and pass every check on a Kaggle T4 in fp16."),
  B("**Gemma 4 E2B is memory-tight as a backbone:** about 15.2 GB of the 15.6 GB T4 even with the language model frozen, so its training will need QLoRA or other memory savings. Ministral 3 and Qwen2.5 backbones peak at about 10.2–10.7 GB."),
  B("**Project repository and Kaggle automation** are in place: notebooks are pushed and their outputs fetched from a version-controlled repository."),
  B("**Recommendations** on five open points are given in Section 5; Section 7 lists the decisions requested."),

  H1("2. Project Repository and Kaggle Automation"),
  P("A version-controlled repository now holds all notebooks with their Kaggle settings, the evaluation harness (profiling, POPE, MMLU wrapper), one configuration file per candidate model, all results downloaded from Kaggle, the reports and the Factory patches and extensions. Notebooks are pushed to Kaggle and their outputs retrieved with the Kaggle command-line interface, so every result in the repository comes from a saved Kaggle version."),
  P("One platform limitation was found: runs started from the command line do not receive Kaggle Secrets. Notebooks that need a gated model (PaliGemma 2, which requires the HF_TOKEN secret) are therefore started from the Kaggle editor."),

  H1("3. Notebook 07: TinyLLaVA Factory fp16 Loading"),
  P("**Cause.** In the Factory's load_pretrained_model, the fp16 data type is prepared but never passed to from_pretrained in the non-LoRA branch, so the model was loaded in fp32 on the CPU. **Fix:** a one-line source patch that passes the data type through (Factory commit 6c57c26)."),
  table(["Loader (same environment)", "Weights after load", "Peak GPU memory", "CPU RAM peak", "Output (greedy)"], [
    ["Factory, original", "fp32", "14.21 GB", "16.12 GB", "Two cats are sleeping on a pink blanket on a couch."],
    ["Factory, patched", "fp16", "**7.15 GB**", "1.53 GB", "identical"],
    ["Hugging Face remote code (reference)", "fp16", "7.15 GB", "11.17 GB", "identical"],
  ], [2300, 1250, 1350, 1250, 2876]),
  P("Acceptance criterion (all parameters fp16, peak memory within 0.5 GB of the Hugging Face path, coherent output) met.", { spacing: { before: 120, after: 120 } }),

  H1("4. Notebook 08: Gemma 4, Ministral 3 and PaliGemma 2 in TinyLLaVA Factory"),
  H2("4.1 Approach"),
  P("Gemma 4 and Ministral 3 require transformers 5.x, while TinyLLaVA Factory targets transformers 4.40. Rather than forking the Factory, an extension package registers the new components with the Factory's own registries and applies small compatibility patches at import time. Components are harvested from the full VLM checkpoints: the decoder for backbones, the vision encoder for donors. The Gemma 4 audio encoder and every donor's original projector are discarded; the connector between encoder and decoder is always a fresh two-layer MLP (mlp2x_gelu)."),
  H2("4.2 Issues Found and Resolved"),
  table(["Issue", "Cause", "Resolution"], [
    ["Factory fails to import or construct models on transformers 5.x", "Moved Q-Former import; changed tie_weights() and SDPA checks; composite VLM configs", "One source patch plus runtime patches in the extension package"],
    ["Gemma 4 E2B and Ministral 3 are released only as VLM checkpoints", "No text-only checkpoint to load as a backbone", "Decoder harvested from the loaded VLM; built on the meta device to avoid 12–18 GB of throw-away CPU memory"],
    ["Gemma 4 per-layer embeddings need token ids", "The Factory passes image + text embeddings without ids", "Token ids aligned with the multimodal sequence are supplied by the Factory's input builder; logits match the normal path exactly (difference 0.0)"],
    ["Degenerate Gemma 4 text ('Yes, I, I, I') and fp16 overflow", "Gemma 4 tokenizer does not prepend <bos>", "Tokenizer set to prepend <bos>"],
    ["NaN loss in the Gemma 4 self-graft", "Gemma 4 vision features carry a sqrt(768) scale", "Same parameter-free RMS normalisation that Gemma 4 applies before its own projector"],
    ["PaliGemma 2 grafts skipped in command-line runs", "Kaggle Secrets not passed to command-line runs", "Full run started from the Kaggle editor"],
  ], [2600, 2900, 3526]),
  H2("4.3 Results (Kaggle T4, fp16, version 6)"),
  P("Checks per graft: assembly with no missing weights; only the answer and end-of-sequence token supervised; finite loss on a padded batch of two; gradients reach the connector only; generation with an image runs; the harvested decoder still answers \"What is the capital of France?\" with \"Paris\"; for Gemma 4 backbones, the per-layer-embedding path equals the token-id path."),
  table(["Backbone", "Vision donor (feature width)", "Image tokens", "Peak GPU memory", "Result"], [
    ["Ministral 3 3B", "Ministral 3 / Pixtral (4096)", "256", "10.73 GB", "Pass"],
    ["Ministral 3 3B", "Gemma 4 (768)", "256", "10.26 GB", "Pass"],
    ["Ministral 3 3B", "PaliGemma 2 / SigLIP (1152)", "256", "10.73 GB", "Pass"],
    ["Qwen2.5-3B", "Ministral 3 / Pixtral (4096)", "256", "10.68 GB", "Pass"],
    ["Qwen2.5-3B", "Gemma 4 (768)", "256", "10.22 GB", "Pass"],
    ["Qwen2.5-3B", "PaliGemma 2 / SigLIP (1152)", "256", "10.68 GB", "Pass"],
    ["Gemma 4 E2B", "Ministral 3 / Pixtral (4096)", "256", "15.19 GB", "Pass"],
    ["Gemma 4 E2B", "Gemma 4 (768)", "256", "14.74 GB", "Pass"],
    ["Gemma 4 E2B", "PaliGemma 2 / SigLIP (1152)", "256", "15.21 GB", "Pass"],
  ], [1800, 2800, 1200, 1626, 1600]),
  P("Peak memory is measured with the language model and encoder frozen, an untrained connector and a batch of two. Environment: Python 3.13.15, torch 2.11.0+cu128, transformers 5.20.1, TinyLLaVA Factory 6c57c26.", { spacing: { before: 120, after: 120 } }),
  H2("4.4 Design Choices in the Graft Pipeline"),
  table(["Vision donor", "Encoder", "Input size", "Tokens", "Feature width", "Feature passed to the connector"], [
    ["Gemma 4 E2B", "Gemma4VisionModel, 167M", "768 x 768", "256", "768", "Pooled output after Gemma 4's parameter-free RMS norm"],
    ["Ministral 3 3B", "Pixtral, 403M", "448 x 448 (native up to 1540)", "256", "4096", "Last hidden state; 2x2 neighbouring patches concatenated (as Ministral 3's own spatial merge)"],
    ["PaliGemma 2 3B", "SigLIP, 412M", "224 x 224 (native)", "256", "1152", "Last hidden state (post layer-norm), all tokens"],
  ], [1350, 1450, 1400, 750, 950, 3126]),
  P("All grafts use the Factory's LLaVA-style prompt (\"USER: <image> question ASSISTANT: answer<eos>\") and square images padded with the processor's mean colour.", { spacing: { before: 120, after: 120 } }),

  H1("5. Open Questions and Recommendations"),
  H2("5.1 Order of Stage 1 Screening and the Pilot"),
  P("**Recommendation: run Stage 1 screening first (2–9 November) and keep the pilot window (mid-November to 10 December), following the Gantt order.**"),
  B("Screening is inexpensive (estimate in Section 6: roughly 13–17 GPU hours, within one week's 30-hour quota)."),
  B("The pilot's purpose of de-risking the pipeline is largely met: the harness is validated (Cycle 1 report) and every graft assembles and trains its connector on a T4 (Notebook 08)."),
  B("The pilot can then use a screened donor–backbone pair instead of the fallback pair (SigLIP + Qwen2.5-3B), making it part of the method rather than a separate experiment."),
  H2("5.2 Full MMLU or a Subset First"),
  P("**Recommendation: full 5-shot MMLU on every backbone.**"),
  B("With 3–4 backbones a subset pass saves at most 2–3 GPU hours, and full runs give numbers directly comparable with published results, as already done for Qwen2.5-3B (65.65 vs 65.6)."),
  B("Gemma 4 E2B and Ministral 3 are instruction-tuned while Qwen2.5-3B is the base model. Qwen2.5-3B-Instruct will also be evaluated so that the comparison is not confounded by tuning type."),
  B("For Gemma 4 E2B and Ministral 3, MMLU is run on the harvested decoder, i.e. exactly the component used as the backbone."),
  H2("5.3 Mistral 7B v0.3 (4-bit) as an Optional Larger Backbone"),
  P("**Recommendation: include it in Stage 1 screening; decide on grafting it after the pilot.**"),
  B("MMLU costs about 2–3 GPU hours and gives an upper reference point within the 0.6B–7B range suggested by the co-supervisor; it fits comfortably in 4-bit (4.17 GB)."),
  B("Grafting it adds a fourth backbone to every comparison and trains more slowly (about 14.5 tokens/s decode), so it is kept for the case that Stages 2–3 run on schedule."),
  H2("5.4 Replacing Qwen2.5-3B with a Small Qwen 3.5 Model"),
  P("**Recommendation: keep Qwen2.5-3B as the anchor backbone.**"),
  B("It is the only backbone natively supported by TinyLLaVA Factory, has QLoRA training and MMLU reproduction already verified, and its sibling Qwen2.5-VL-3B is the off-the-shelf baseline, giving a direct same-family comparison (graft vs. jointly trained VLM)."),
  B("Exact Qwen 3.5 small-model releases have not yet been verified; if a model of about 3B parameters is available it can be screened as an additional candidate rather than a replacement."),
  H2("5.5 Design Choices in the Graft Pipeline"),
  P("**Recommendation: keep the three choices in Section 4.4 and state their limitations in the thesis.**"),
  B("**Equal token budget (256 per image):** keeps sequence length and compute equal, so differences are attributable to the encoder. Limitation: resolution is reduced unevenly (Pixtral 448 px against a native maximum of 1540 px), which may disadvantage Pixtral on fine detail."),
  B("**Each donor passes the features its own language model consumed:** the most defensible definition of harvesting, since only the projector is new."),
  B("**One shared prompt format:** a fair comparison across backbones; instruction-tuned backbones lose their native chat templates, which may slightly understate them. A small native-template check can be added later as an ablation."),

  H1("6. Stage 1 Screening Plan and GPU Budget"),
  table(["Run", "Models", "GPU hours"], [
    ["MMLU, 5-shot, fp16 (Qwen2.5-3B base already done)", "Qwen2.5-3B-Instruct, Gemma 4 E2B, Ministral 3 3B", "about 5–6 (estimate; 1.75 h measured for Qwen2.5-3B)"],
    ["MMLU, 5-shot, 4-bit", "Mistral 7B v0.3", "about 2–3 (estimate)"],
    ["POPE (8,910 questions)", "Gemma 4 E2B, Ministral 3 3B, PaliGemma 2 3B (mix variant), Qwen2.5-VL-3B (TinyLLaVA already done)", "about 5–7 (estimate; 1.2 h measured for TinyLLaVA)"],
    ["Joint re-profiling", "All selected models in one environment", "about 1"],
    ["**Total**", "", "**about 13–17, within one week's 30-hour quota**"],
  ], [3000, 3626, 2400]),
  P("PaliGemma 2 'pt' gives degenerate free-text answers (Cycle 0), so the 'mix' variant of the same family is proposed for POPE; the encoder harvested for grafting remains the 'pt' checkpoint.", { spacing: { before: 120, after: 120 } }),

  H1("7. Next Steps and Decisions Requested"),
  table(["Period", "Work"], [
    ["26–31 October", "Literature review (due 31 October); Stage 1 screening notebooks prepared and quick-checked"],
    ["2–9 November", "Stage 1 screening runs (Section 6)"],
    ["10–15 November", "Screening analysis; selection of the pilot pair"],
    ["Mid-November – 10 December", "Pilot: projector alignment on a small caption set with fp16 mixed precision (QLoRA for Gemma 4 backbones)"],
    ["15 December", "Progress review"],
  ], [2600, 6426]),
  gap(),
  P("**Decisions requested from the supervisors:**"),
  N("Approval to run Stage 1 screening before the pilot (Section 5.1)."),
  N("Approval of full MMLU on all backbones, including Qwen2.5-3B-Instruct (Section 5.2)."),
  N("Mistral 7B (4-bit): screen now, graft later only if time allows (Section 5.3)."),
  N("Keep Qwen2.5-3B as the anchor backbone (Section 5.4)."),
  N("Acceptance of the graft design choices and their stated limitations (Sections 4.4 and 5.5)."),
  N("Confirmation of the literature-review deadline (31 October), or an extension to mid-November."),
];

const doc = new Document({
  creator: "Muhammad Haris Saeed",
  title: "Cycle 1 Progress Report (v2)",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { size: 36, bold: true, color: "1F3864", font: "Calibri" }, paragraph: { spacing: { after: 120 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, color: "1F3864", font: "Calibri" }, paragraph: { spacing: { before: 280, after: 120 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, color: "2E5597", font: "Calibri" }, paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Page ", size: 18, color: "595959" }), new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "595959" }),
                 new TextRun({ text: " of ", size: 18, color: "595959" }), new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 18, color: "595959" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("written", OUT); });
