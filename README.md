# MSLM — Multimodal Small Language Models

**Benchmark-Driven Modality Grafting for Resource-Constrained Vision-Language Deployment**
MS-CSIT thesis, NED University of Engineering & Technology — Muhammad Haris Saeed (CT-056/2025).
Supervisor: Prof. Dr. Raheela Asif · Co-supervisor: Rohail Qamar.

A vision encoder is harvested from a small VLM (donor) and grafted onto a separate small language model (backbone) through a fresh MLP projector, trained LLaVA-style (projector alignment, then visual instruction tuning with LoRA/QLoRA) on free-tier Kaggle T4 GPUs.

## Layout

| Path | Contents |
|---|---|
| `configs/candidates/` | One YAML per selected model: repo, role, precision, loader, module structure, measured profile |
| `harness/` | `profile_one.py` (efficiency profiling, from NB04), `pope_eval.py` (POPE run/score, from NB06), `run_mmlu.py` (lm-eval MMLU wrapper, setup from NB05), `toolchain_check.py` (LoRA/QLoRA checks, from NB03), `factory_fp16_check.py` (Factory loading check, from NB07) |
| `harness/patches/` | Source patches applied to TinyLLaVA Factory (pinned commit `6c57c26`): `tinyllava_factory_fp16_load.patch` (non-LoRA loader honours `torch_dtype=float16`), `tinyllava_factory_transformers5.patch` (Q-Former import fix for transformers 5.x) |
| `harness/factory_ext/` | `mslm_factory_ext` package (import after `tinyllava`): transformers 5.x runtime patches, Gemma 4 / Ministral 3 / Mistral 7B backbones, Gemma 4 / Pixtral / SigLIP vision towers harvested from the donor VLMs, templates `gemma4`, `ministral3`, `mistral`; `test_grafts.py` checks every backbone x donor graft (NB08) |
| `notebooks/<cycleN_NN_slug>/` | Notebook + `kernel-metadata.json` pulled from Kaggle (push-ready) |
| `results/<cycleN_NN>/` | Output files downloaded from each notebook's saved Kaggle version |
| `reports/` | Word reports sent to supervisors (`superseded/` for older versions) |
| `scripts/kaggle/kg.py` | push / status / output / pull helper around the Kaggle CLI |
| `docs/MS_Thesis_Proposal_Multimodal_SLM_Formatted_2.docx` | Approved thesis proposal: schedule (Table 1), spiral cycles, ablation matrix A/B/C/S (Table 5), benchmarks |
| `docs/mslm_session_handover.json` | Full Cycle 0 + early Cycle 1 context: environment recipes, results, known issues, next tasks |

## Status (25 Oct 2026)

- **Cycle 0** (feasibility and toolchain) — complete.
- **Cycle 1** harness validation — complete:
  - MMLU 5-shot, Qwen2.5-3B fp16: **65.65** vs published 65.6 (±2.0 tolerance)
  - POPE, TinyLLaVA-Phi-2-SigLIP-3.1B fp16: average F1 **86.25** vs published 87.2 (re-scored locally from `results/cycle1_06/pope_answers.jsonl`)
- **TinyLLaVA Factory fp16 loading** — fixed (Notebook 07): peak VRAM 14.21 → 7.15 GB, equal to the HF path, identical greedy output.
- **Factory support for the selected models** — done (Notebook 08, version 6): all 9 backbone x donor grafts (Gemma 4 E2B, Ministral 3 3B, Qwen2.5-3B x Gemma 4, Pixtral, SigLIP) assemble, mask labels correctly, train the connector only and generate in fp16 on a T4. Peak VRAM with a frozen LM: ~10.2–10.7 GB for Ministral 3 / Qwen2.5 backbones, ~14.7–15.2 GB for Gemma 4 E2B (QLoRA or other savings needed to train it).
- **Stage 1 screening** — done 26 Oct (Notebooks 09–11). MMLU 5-shot: Ministral 3 3B 69.63, Qwen2.5-3B-Instruct 66.37, Mistral 7B 4-bit 61.22, Gemma 4 E2B 48.42 (fp16 ruled out as cause: 46.84 fp16 vs 47.54 bf16 on a subset). POPE avg F1: Qwen2.5-VL-3B 86.16, PaliGemma 2 mix 85.92, Gemma 4 E2B 84.50, Ministral 3 80.19 (TinyLLaVA 86.25). Recommended pilot pair: Qwen2.5-3B + SigLIP (PaliGemma 2).
- **Cycle 1 pilot (Stage 2 projector alignment)** — done 14 Nov (Notebook 12, `harness/pilot_align.py`, results in `results/cycle1_12/`). 20,000 LLaVA-Pretrain pairs, batch 4 (batch 8 runs out of memory on the T4), fp16. Variant A (SigLIP + Ministral 3): loss 5.08 → 2.85, 1.18 s/step, 14.1 GB, relevant captions, POPE subset avg F1 74.1. Variant C (SigLIP + Qwen2.5-3B): loss 4.91 → 2.64, 0.99 s/step, relevant captions, but "yes" to every POPE question (base-model bias before Stage 3). The repeated-word captions first reported for C were a test artefact (one-token prompt skips the image in the Factory); fixed in `pilot_align.py` and confirmed in Notebook 13 (`results/cycle1_13/`). Full 558k corpus ≈ 46 GPU-hours per run, so the half-corpus de-scope is likely for the nine Stage 2 runs.
- **Variant B pilot** — done 16 Nov (Notebook 14, `results/cycle1_14/`), same subset and settings as A. Gemma 4 vision + Ministral 3: loss 5.05 → 3.20, 1.68 s/step (about 40% slower than A), 13.7 GB, relevant captions, POPE subset avg F1 74.3 (A: 74.1). Full corpus ≈ 65 GPU-hours per run. Merged A/B/C results: `results/cycle1_pilot_abc.json` (`reports/build/merge_pilot.py`).
- **Next:** progress review 15 Dec (`reports/Semester_Progress_Report_Fall2026.docx`, `reports/Semester_Progress_Presentation_Fall2026.pptx`); Stage 2 starts 5 Jan 2027 at batch size 4 without checkpointing.
- **Batch-size test** — done 29 Nov (Notebook 15, `results/cycle1_15/`). Gradient checkpointing cuts peak memory at batch 4 from 12.7–13.4 GB to 9.5–9.9 GB but costs 22–30% throughput (pairs/s at batch 4: A 4.02 → 2.82, B 2.54 → 1.99, C 4.79 → 3.52). Batch 8 with checkpointing is no better (B 1.98, C 3.11 pairs/s); batch 16 is out of memory; A at batch 8 died while loading (host memory, two models loading at once). Decision: batch 4, no checkpointing, for all variants.

## Selected candidates

| Role | Models |
|---|---|
| Vision donors | Gemma 4 E2B (Gemma 4 vision, 167M) · Ministral 3 3B (Pixtral, 403M) · PaliGemma 2 3B (SigLIP, 412M) |
| Language backbones | Qwen2.5-3B (anchor) · Gemma 4 E2B · Ministral 3 3B · Mistral 7B v0.3 4-bit (optional) |
| Baselines | Qwen2.5-VL-3B · TinyLLaVA-Phi-2-SigLIP-3.1B |

Dropped after Cycle 0: Llama 3.2 3B, SmolLM2-1.7B, SmolVLM2-2.2B, Gemma 4 E4B, Florence-2 (reasons in the handover JSON).

## Running on Kaggle

Requires the Kaggle CLI (`pip install kaggle`) and a token in `~/.kaggle/access_token`.

```bash
python scripts/kaggle/kg.py push notebooks/cycle1_06_harness_pope_validation
python scripts/kaggle/kg.py status notebooks/cycle1_06_harness_pope_validation
python scripts/kaggle/kg.py output notebooks/cycle1_06_harness_pope_validation "\.json$"
```

- `push` creates a new notebook version on Kaggle and runs it as a background commit (equivalent to Save & Run All). The notebook remains viewable and editable on kaggle.com.
- `kernel-metadata.json` pins the Docker image of the last saved run (`docker_image`). Remove that field to run on Kaggle's current image instead.
- `HF_TOKEN` is a Kaggle Secret; attach it once per notebook in the editor (Add-ons → Secrets). It is never stored in this repository. Runs started with `kg.py push` do not receive secrets: notebooks that need gated models (PaliGemma 2) must be run from the editor (Save Version → Save & Run All).
- Run a quick check (small `--limit`) before any long run; stop GPU sessions when done.

## Notebook notes

- `cycle0_01`: the main `.ipynb` is the cleaned version from the handover. `kaggle_v1_as_run.ipynb` is the version that actually ran on Kaggle (Version 1). Pushing the main file replaces it on Kaggle with a new version.
- `cycle0_02`: the local copy adds two explanatory markdown paragraphs not present on Kaggle; code is identical.
- `cycle0_03`, `cycle0_04`, `cycle1_06`: identical to Kaggle. `cycle1_05`: differs only by one blank comment line.
- `cycle1_08`: generated from the repository by embedding `harness/patches/*` and `harness/factory_ext/*` as `%%writefile` cells. Runs pushed with the CLI do not receive Kaggle Secrets, so the full run (version 6, PaliGemma 2 gated) was started from the editor with `HF_TOKEN` attached.

## Environment

Kaggle T4 x2 (sm_75: no native bf16, no FlashAttention-2; fp16 AMP + GradScaler for training). Every result JSON records Python / torch / transformers versions because the Kaggle image drifts between runs. TinyLLaVA needs an isolated transformers 4.40.1 (`/kaggle/tmp/tf440`) run in a subprocess. Full recipes in `docs/mslm_session_handover.json` → `environment_recipes`.
