"""Generate Notebook 14 (pilot for variant B) from Notebook 12 and the repository files."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_14_pilot_variant_b"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
nb12 = json.load(open(os.path.join(repo, "notebooks", "cycle1_12_pilot_alignment", "cycle1_12_pilot_alignment.ipynb"), encoding="utf-8"))
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 14 — Pilot: Variant B (Gemma 4 Vision + Ministral 3)

**Objective:** training check for ablation variant B before Stage 2: the same Stage 2 projector alignment pilot as Notebook 12, with the runner-up vision encoder.

**Graft (proposal Table 5):**
| Variant | Vision tower | Language backbone | GPU |
|---|---|---|---|
| B (runner-up encoder) | Gemma 4 vision encoder from Gemma 4 E2B (POPE 84.50) | Ministral 3 3B (MMLU 69.63) | 0 |

**Setup:** identical to Notebook 12 (variant A): TinyLLaVA Factory (commit `6c57c26`) + `mslm_factory_ext` on transformers 5.20.1; only the two-layer MLP projector is trained; fp16 autocast + GradScaler, AdamW, learning rate 1e-3, 3% warm-up then cosine decay, gradient clipping 1.0, one epoch, batch size 4, 256 visual tokens per image.

**Data:** the same fixed-seed 20,000-pair subset of LLaVA-Pretrain (subset seed 1234) and the same held-out pairs and POPE subset as Notebook 12, so that variants A and B differ only in the vision encoder.

**Acceptance criterion:** loss finite throughout and clearly lower at the end than at the start; held-out captions refer to image content.

**Procedure:** quick check (30 steps), then the pilot run; captions for held-out pairs and the POPE subset (100 questions per split) after training.

**Runtime configuration:** Accelerator GPU T4 x2 (one GPU used) · Internet On · Secret `HF_TOKEN` attached (Gemma 4 is gated).

**Persistence:** `/kaggle/working/cycle1_pilot_variant_b.json`, `pilot_loss.png`, `/kaggle/working/pilot/B/`.
""")

REPL = [
    ('VARIANTS = {"A": {"backbone": "ministral-3", "donor": "paligemma", "gpu": 0},\n            "C": {"backbone": "qwen2", "donor": "paligemma", "gpu": 1}}',
     'VARIANTS = {"B": {"backbone": "ministral-3", "donor": "gemma-4", "gpu": 0}}'),
    ("cycle1_pilot_alignment.json", "cycle1_pilot_variant_b.json"),
    ("for bs in (8, 4):", "for bs in (4, 2):"),
    ('label=f"Variant {tag}: SigLIP + {v[\'backbone\']}"', 'label=f"Variant {tag}: Gemma 4 vision + {v[\'backbone\']}"'),
    ("(PaliGemma 2 is gated)", "(Gemma 4 is gated)"),
    ("Batch size 8 is tried first, then 4; the pilot uses the largest batch size that fits both variants.",
     "Batch size 4 as for variant A (2 as fallback)."),
    ("## 7. Quick Check: 30 Steps per Variant", "## 7. Quick Check: 30 Steps"),
    ("One process per variant and GPU. The second variant starts once the first has finished loading, to stay within CPU memory.",
     "The runner of Notebook 12, here with one variant on GPU 0."),
]
hits = [0] * len(REPL)
for c in nb12["cells"][1:]:
    s = src(c)
    if s.startswith("## Observations"):
        break
    if s.startswith("%%writefile /kaggle/working/harness/"):
        rel = s.split("\n", 1)[0].split("/kaggle/working/harness/")[1].strip()
        s = f"%%writefile /kaggle/working/harness/{rel}\n" + read(os.path.join(repo, "harness", rel))
    else:
        for i, (a, b) in enumerate(REPL):
            if a in s:
                s, hits[i] = s.replace(a, b), hits[i] + 1
    (md if c["cell_type"] == "markdown" else code)(s)
assert all(hits), hits

md("""
## Observations

Convergence (loss start and end, stability in fp16):

Throughput and peak VRAM compared with variant A (Notebook 12):

Held-out captions (do they describe the images?):

POPE subset after Stage 2 only, compared with variant A:
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-14-pilot-variant-b", "title": "MSLM Cycle1 14 - Pilot Variant B",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
