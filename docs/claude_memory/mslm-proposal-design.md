---
name: mslm-proposal-design
description: "Approved proposal's schedule and A/B/C/S ablation design — recommendations must follow it"
metadata:
  node_type: memory
  type: project
  originSessionId: a25c06b1-4d23-4804-8c33-a9220a2d8566
  modified: 2026-11-09T14:24:52.242Z
---

Proposal: `mslm-thesis/docs/MS_Thesis_Proposal_Multimodal_SLM_Formatted_2.docx` (added 2026-11-09).

Schedule (Table 1): lit review 17 Aug–31 Oct 2026; Cycle 0 24 Aug–30 Sep; harness 20 Sep–31 Oct; Stage 1 screening 15 Oct–30 Nov; **Cycle 1 pilot 15 Nov–15 Dec**; progress review 15 Dec; Stage 2 alignment 5 Jan–20 Feb 2027; Stage 3 instruction tuning (LoRA) 10 Feb–20 Mar; benchmarks 20 Mar–20 Apr; Stage 4 quantization (conditional) 10 Apr–5 May; analysis 20 Apr–10 May; write-up Mar–May; **submission 28 May 2027**.

Ablation (Table 5), all with same fresh 2-layer MLP projector, same corpus/subsample, LoRA, budget F, 3 seeds:
- A = top vision donor V1 + top backbone L1 (Stage 1 pick, RQ1)
- B = runner-up vision V2 + L1 (isolates vision tower, RQ2)
- C = V1 + runner-up backbone L2 (isolates backbone, RQ2)
- S = a donor's own tower + its own backbone (conditional control)
Ranking: vision by POPE of containing VLM, language by text-only (MMLU). With Stage 1 results: V1 SigLIP (PaliGemma 2, 85.92), V2 Gemma 4 vision (84.50); L1 Ministral 3 (69.63), L2 Qwen2.5-3B (66.37/65.65). So A = SigLIP+Ministral 3, B = Gemma4-vision+Ministral 3, C = SigLIP+Qwen2.5-3B.
De-scoping order if slipping: halve Stage 2 corpus → drop C → drop Stage 4 → pools to two models. A, B and hallucination measurement are never cut.

User constraints (told 2026-11-09): semester ends ~15 Dec 2026 with the progress-report presentation then; an exam for an unrelated course on 7 Dec 2026 — keep the week before it light (pilot results needed by ~30 Nov, presentation prep 1–4 Dec and 8–14 Dec).

**Why:** Report v3 recommended a pilot pair (Qwen+SigLIP = variant C) without checking this design.
**How to apply:** Derive pairings/pilot from the A/B/C/S matrix; see [[mslm-thesis-project]].
