---
name: mslm-thesis-project
description: MSLM MS thesis (NED Univ) — vision-encoder grafting onto small LMs on Kaggle T4; full context lives in mslm_session_handover.json
metadata:
  node_type: memory
  type: project
  originSessionId: a25c06b1-4d23-4804-8c33-a9220a2d8566
  modified: 2026-12-07T15:51:07.506Z
---

Muhammad Haris Saeed's MS-CSIT thesis: "Multimodal Small Language Models: Benchmark-Driven Modality Grafting". Harvest a vision encoder from a small VLM (donor), graft onto a separate small LM (backbone) via fresh MLP projector, LLaVA two-stage training, all on free Kaggle T4 x2.

Full handover (results, env recipes, known issues, next tasks) is in `mslm_session_handover.json` in the project folder — read it rather than re-deriving. Handed over from a claude.ai chat on 2026-10-25.

Project repo (git, created 2026-10-25): `mslm-thesis/` — configs/candidates, harness/, notebooks/<name>/ with kernel-metadata.json, results/, reports/, scripts/kaggle/kg.py, docs/ handover JSON. Work there from now on. Local only: on 2026-10-25 the user declined a GitHub remote "for now" — don't push or create one unless asked.

Original handover files: `MSLM_Thesis_Handover/` (notebooks/ 01–06, reports/ + superseded/, results/). The loose copies in the folder root are older (notebooks 02 and 03 there are pre-fix Sep versions) — use the handover folder.

State at handover: Cycle 0 complete; Cycle 1 harness validated (MMLU Qwen2.5-3B 65.65 vs 65.6; POPE TinyLLaVA avg F1 86.25 vs 87.2). Next: project repo (due 2026-10-31), Kaggle CLI automation, Factory fp16 load fix, Factory templates for Gemma 4 / Ministral 3, Stage 1 screening 2–22 Nov, pilot mid-Nov–10 Dec, progress review 2026-12-15.

Progress after handover (2026-10-25, commits in mslm-thesis): NB07 Factory fp16 loading fixed (14.21 -> 7.15 GB); NB08 all 9 backbone x donor grafts pass via harness/factory_ext (mslm_factory_ext on transformers 5.20.1). Gemma 4 E2B backbone peaks ~15.2 GB frozen -> needs QLoRA for training. Stage 1 screening done 2026-10-26 (NB09 MMLU, NB10 POPE, NB11 Gemma diagnostic): MMLU Ministral3 69.63 / Qwen2.5-Inst 66.37 / Mistral7B-4bit 61.22 / Gemma4 E2B 48.42; POPE Qwen2.5-VL 86.16 / PaliGemma2-mix 85.92 / Gemma4 84.50 / Ministral3 80.19. Recommended pilot pair: Qwen2.5-3B + SigLIP (PaliGemma 2). Current report: reports/Cycle1_Progress_Report_v3.docx (not yet confirmed sent to supervisors). Next: pilot preparation (1–14 Nov).

Final candidates — donors: Gemma 4 E2B, Ministral 3 3B (-BF16 repo), PaliGemma 2 3B; backbones: Qwen2.5-3B, Gemma 4 E2B, Ministral 3 3B (+ optional Mistral 7B 4-bit); baselines: Qwen2.5-VL-3B, TinyLLaVA-3.1B.

Supervisors: Prof. Dr. Raheela Asif ("Ma'am"), co-supervisor Rohail Qamar ("Sir Rohail", via WhatsApp).

**Why:** Long-running thesis; this is the anchor context for every session in this folder.
**How to apply:** Check the handover JSON for exact numbers/recipes; see [[mslm-conventions]] for style rules.

Pilot done 2026-11-14 (NB12 v2, results/cycle1_12): Stage 2 alignment on 20k pairs, batch 4 (bs 8 OOM on T4), fp16. A (SigLIP + Ministral 3) loss 5.08->2.85, 1.18 s/step, 14.1 GB, good captions, POPE subset F1 74.1. C (SigLIP + Qwen2.5-3B) loss 4.91->2.64 good captions too; all-yes on POPE is real base-Qwen bias before Stage 3. (C's 'Human' captions in NB12 were a test bug: no-BOS one-token prompt makes the Factory skip the image; fixed in pilot_align.py generate(), confirmed by NB13 eval-only run via --connector, results/cycle1_13.) Full 558k = ~46 GPU-h per run -> half-corpus de-scope likely; gradient checkpointing untested. Semester report + presentation (reports/Semester_Progress_*_Fall2026) regenerated with pilot results.

Variant B pilot done 2026-11-16 (NB14, results/cycle1_14): Gemma 4 vision + Ministral 3, same 20k subset/bs 4: loss 5.05->3.20, 1.68 s/step (~40% slower than A, ~65 GPU-h full corpus), 13.7 GB, good captions, POPE subset F1 74.3. All three variants A/B/C now train-checked; merged in results/cycle1_pilot_abc.json (reports/build/merge_pilot.py) which feeds the semester report and slides. Open before Stage 2 (5 Jan 2027): gradient checkpointing test for larger batch; Stage 2 corpus size decision (half corpus likely).

2026-11-28: pilot_align.py has --grad-ckpt (verified locally: identical losses, engages per layer). NB15 (mslm-cycle1-15-batch-size-test: bs4 no-ckpt vs bs4/8/16 ckpt for A,B,C) ran 2026-11-29 (results/cycle1_15): checkpointing saves ~3.5 GB but costs 22-30% pairs/s; bs8+ckpt slower than bs4 (B 1.98 vs 2.54, C 3.11 vs 4.79); bs16 OOM. DECISION: Stage 2 = batch 4, no checkpointing, all variants. Report/slides/README updated and pushed. 2026-12-07 user subscribed to Google AI Plus (400 GB Google Drive, personal account): usable for checkpoints/datasets and Colab Drive mounts; checked 2026-12-07: AI Plus includes NO Colab compute (0 compute units, no Colab in Google One benefits); only free-tier Colab T4. Colab Pro is $9.99/month (100 units). 2026-12-07 Sir Rohail's feedback (WhatsApp) applied: references numbered sequentially by first citation (shared reports/build/refs.py), 18 verified journal articles (Crossref-checked; reports/build/journal_papers.json; IEEE/ACM/Springer/Elsevier/MDPI, 2024-26) in a 7-column table (Reference, Year, Methodology, Model/Technique, Dataset, Key Findings, Limitations) in report (landscape pages) and slides (8 related-work slides, deck now 29); report formatting tidied (captions, justified text). He prefers JOURNAL papers from well-known publishers. Co-supervisor invited as repo collaborator 2026-11-29 (GitHub user muhammadrohailqamar, invite pending acceptance). Literature review plan: docs/Literature_Review_Plan.docx + docs/Literature_Review_Tracker.xlsx (76 papers, 24 new incl. Prismatic, Idefics2, MM1, Cambrian-1; generator reports/build/build_litreview_plan.py); chapter draft due to supervisors 21 Feb 2027, frozen 30 Apr.

2026-12-12: Base paper = Wang et al. SLM survey (ACM TIST 16(6) Art. 145, 2025; docs/3768165-1.pdf; ref key wang_slm) — now report section 6.1 + slide "Related Work: Base Paper" (deck 30 slides); report lit review is paragraphs (slides keep 7-col tables, user's choice). Doc metadata set to the user via reports/build/docmeta.py (fix_core_rel needed: the LibreOffice template's nonstandard core-properties rel made python-docx write a duplicate core.xml -> Word "corrupted"). TinyLLaVA Factory fp32 bug is a regression from upstream commit 472811e (Dec 2024), not an oversight; reported by the user (Haris0x) as https://github.com/TinyLLaVA/TinyLLaVA_Factory/issues/213 and fixed in PR https://github.com/TinyLLaVA/TinyLLaVA_Factory/pull/214 (fork Haris0x/TinyLLaVA_Factory, branch fix-load-dtype, one-line torch_dtype passthrough, committed as Haris <chhipaharis@gmail.com>) — check both for maintainer replies. NB16 demo (results/cycle1_16): variant A captions good, 6/8 POPE yes/no correct, ~2 s/image.

2026-12-14: user filled CGPA 3.46 and deleted the "Points for consultation" paragraph in the report by hand; mirrored in fill_semester_report.py (check for hand edits with a text diff before regenerating). Chats committed at user's request to mslm-thesis/chats/ (redacted Markdown transcript; work-setup session 1dda8b70 excluded). Export: scripts/export_chats.py; private redaction words live in ~/.mslm_redact.txt (never put the employer name in the repo).
2026-12-14: user's CV (docs/Muhammad_Haris_Saeed_SQA_CV.docx) committed at their explicit request, unchanged, as a deliberate exception to the no-work-details rule (it names the employer in work history); the rule still applies to everything else.
