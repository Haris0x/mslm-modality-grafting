"""Generate Notebook 12 (Cycle 1 pilot: Stage 2 projector alignment) from the repository files."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_12_pilot_alignment"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 12 — Pilot: Stage 2 Projector Alignment

**Objective:** the Cycle 1 pilot of the proposal: confirm that the grafting pipeline converges on real image–caption data on a T4 and calibrate the Stage 2 training budget.

**Grafts (proposal Table 5, ranked by Stage 1 screening):**
| Variant | Vision tower | Language backbone | GPU |
|---|---|---|---|
| A (screening-selected pair) | SigLIP from PaliGemma 2 3B (POPE 85.92) | Ministral 3 3B (MMLU 69.63) | 0 |
| C (runner-up backbone; pilot fallback) | SigLIP from PaliGemma 2 3B | Qwen2.5-3B (MMLU 65.65) | 1 |

**Setup:** TinyLLaVA Factory (commit `6c57c26`) + `mslm_factory_ext` on transformers 5.20.1. Only the fresh two-layer MLP projector is trained; vision tower and backbone are frozen in fp16. fp16 autocast + GradScaler, AdamW, learning rate 1e-3, 3% warm-up then cosine decay, gradient clipping 1.0, one epoch. 256 visual tokens per image; Factory `pretrain` template (image followed by caption).

**Data:** fixed-seed subset (seed 1234, identical indices for both variants) of LLaVA-Pretrain (558k LAION/CC/SBU image–caption pairs; no COCO images, so no overlap with POPE).

**Acceptance criterion:** loss finite throughout and clearly lower at the end than at the start for both variants; seconds per step and peak VRAM recorded; held-out caption samples refer to image content.

**Procedure:** quick check (30 steps per variant, also selects the batch size that fits), then the pilot run for both variants in parallel, one per GPU. After training: captions for held-out pairs and a POPE subset (100 questions per split) as a first reading before Stage 3.

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On · Secret `HF_TOKEN` attached (PaliGemma 2 is gated; the notebook stops early without it).

**Persistence:** `/kaggle/working/cycle1_pilot_alignment.json`, loss curves `pilot_loss.png`, per-variant folders under `/kaggle/working/pilot/` (logs, trained projector, subset indices).
""")

md("## 1. Hugging Face Token")
code(r"""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secrets.")
except Exception as e:
    print("HF_TOKEN not available.", repr(e))
assert os.environ.get("HF_TOKEN"), "HF_TOKEN is required (PaliGemma 2 is gated): start this run from the Kaggle editor with the secret attached."
""")

md("## 2. Environment Setup")
code(r"""
!mkdir -p /kaggle/tmp
!pip install -q "transformers==5.20.1" accelerate peft
# Remaining TinyLLaVA Factory imports (connectors, vision towers, training utilities)
!pip install -q einops einops-exts timm shortuuid
# peft rejects older preinstalled torchao builds; torchao is not needed here
!pip uninstall -q -y torchao
# The Factory imports deepspeed at load time (tinyllava/utils/train_utils.py)
!pip install -q deepspeed
import torch, transformers, sys
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU{i}: {p.name}, {p.total_memory/1e9:.1f} GB, sm_{p.major}{p.minor}")
!free -g | head -2
""")

md("## 3. TinyLLaVA Factory with Repository Patches")
code("%%writefile /kaggle/tmp/tinyllava_factory_fp16_load.patch\n" + read(os.path.join(repo, "harness", "patches", "tinyllava_factory_fp16_load.patch")))
code("%%writefile /kaggle/tmp/tinyllava_factory_transformers5.patch\n" + read(os.path.join(repo, "harness", "patches", "tinyllava_factory_transformers5.patch")))
code(r"""
FACTORY = "/kaggle/tmp/TinyLLaVA_Factory"
!rm -rf {FACTORY}
!git clone -q https://github.com/TinyLLaVA/TinyLLaVA_Factory.git {FACTORY} && git -C {FACTORY} checkout -q 6c57c267383837d5fdbf1f8b943f2c00b680cefc
# Python 3.11+ rejects the unhashable dataclass defaults used in the Factory template module
!sed -i 's/^@dataclass$/@dataclass(eq=False)/' {FACTORY}/tinyllava/data/template/formatter.py
# %%writefile drops the final newline of a cell; git apply needs it
!for f in /kaggle/tmp/*.patch; do echo >> $f; done
!git -C {FACTORY} apply /kaggle/tmp/tinyllava_factory_fp16_load.patch /kaggle/tmp/tinyllava_factory_transformers5.patch
!git -C {FACTORY} diff --stat
""")

md("## 4. Extension Package and Training Script\nWritten from the repository (`harness/factory_ext/`, `harness/pilot_align.py`, `harness/pope_eval.py`).")
code("!mkdir -p /kaggle/working/harness/factory_ext/mslm_factory_ext")
pkg = os.path.join(repo, "harness", "factory_ext", "mslm_factory_ext")
for f in ["__init__.py", "patches.py", "harvest.py", "llm.py", "vision.py", "templates.py"]:
    code(f"%%writefile /kaggle/working/harness/factory_ext/mslm_factory_ext/{f}\n" + read(os.path.join(pkg, f)))
code("%%writefile /kaggle/working/harness/pope_eval.py\n" + read(os.path.join(repo, "harness", "pope_eval.py")))
code("%%writefile /kaggle/working/harness/pilot_align.py\n" + read(os.path.join(repo, "harness", "pilot_align.py")))

md("## 5. Data\nLLaVA-Pretrain captions and image archive (read directly from the zip), and the POPE subset used after training.")
code(r"""
import json, time, urllib.request, concurrent.futures as cf
from huggingface_hub import hf_hub_download
t0 = time.time()
DATA_JSON = hf_hub_download("liuhaotian/LLaVA-Pretrain", "blip_laion_cc_sbu_558k.json", repo_type="dataset", local_dir="/kaggle/tmp/llava_pretrain")
IMAGES_ZIP = hf_hub_download("liuhaotian/LLaVA-Pretrain", "images.zip", repo_type="dataset", local_dir="/kaggle/tmp/llava_pretrain")
print(f"LLaVA-Pretrain downloaded in {round((time.time() - t0) / 60, 1)} min:", round(os.path.getsize(IMAGES_ZIP) / 1e9, 1), "GB")

POPE_PER_SPLIT = 100
BASE = "https://github.com/AoiDragon/POPE/raw/e3e39262c85a6a83f26cf5094022a782cb0df58d/output/coco/"
SPLITS = ["random", "popular", "adversarial"]
os.makedirs("/kaggle/working/pope", exist_ok=True); os.makedirs("/kaggle/tmp/val2014", exist_ok=True)
_ = [urllib.request.urlretrieve(BASE + f"coco_pope_{s}.json", f"/kaggle/working/pope/coco_pope_{s}.json") for s in SPLITS]
images = sorted({json.loads(l)["image"] for s in SPLITS for l in open(f"/kaggle/working/pope/coco_pope_{s}.json").readlines()[:POPE_PER_SPLIT]})
fetch = lambda f: os.path.exists(f"/kaggle/tmp/val2014/{f}") or urllib.request.urlretrieve(f"http://images.cocodataset.org/val2014/{f}", f"/kaggle/tmp/val2014/{f}")
_ = list(cf.ThreadPoolExecutor(16).map(fetch, images))
print("POPE subset images:", len(images))
""")

md("## 6. Runner\nOne process per variant and GPU. The second variant starts once the first has finished loading, to stay within CPU memory.")
code(r"""
import subprocess, threading

VARIANTS = {"A": {"backbone": "ministral-3", "donor": "paligemma", "gpu": 0},
            "C": {"backbone": "qwen2", "donor": "paligemma", "gpu": 1}}
N_TRAIN, LR, SEED = 20000, 1e-3, 1234
RESULTS_JSON = "/kaggle/working/cycle1_pilot_alignment.json"

def launch(tag, out, batch_size, extra):
    v = VARIANTS[tag]
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "/kaggle/working/harness/pilot_align.py", FACTORY, "--backbone", v["backbone"], "--donor", v["donor"],
           "--data-json", DATA_JSON, "--images-zip", IMAGES_ZIP, "--out", out, "--batch-size", str(batch_size),
           "--lr", str(LR), "--seed", str(SEED)] + extra
    log = open(f"{out}/run.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(v["gpu"]))), log

def wait_for(path, text, proc, timeout=1800):
    t = time.time()
    while time.time() - t < timeout and proc.poll() is None:
        if os.path.exists(path) and text in open(path).read(): return True
        time.sleep(5)
    return False

def result(out):
    line = [l for l in open(f"{out}/run.log").read().splitlines() if l.startswith("RESULT_JSON:")]
    return json.loads(line[-1][len("RESULT_JSON:"):]) if line else {"error": open(f"{out}/run.log").read()[-2500:]}

def run_both(root, batch, extra):
    procs = {}
    for tag in VARIANTS:
        procs[tag] = launch(tag, f"{root}/{tag}", batch[tag], extra)
        wait_for(f"{root}/{tag}/run.log", "loaded ", procs[tag][0])
    for tag, (p, log) in procs.items():
        p.wait(); log.close()
    return {tag: result(f"{root}/{tag}") for tag in VARIANTS}
""")

md("## 7. Quick Check: 30 Steps per Variant\nBatch size 8 is tried first, then 4; the pilot uses the largest batch size that fits both variants.")
code(r"""
quick, BATCH = {}, None
for bs in (8, 4):
    quick = run_both(f"/kaggle/tmp/quick_bs{bs}", {t: bs for t in VARIANTS}, ["--n-train", "2000", "--max-steps", "30", "--n-heldout", "2"])
    for tag, r in quick.items():
        print(f"[bs={bs}] {tag}: loss {r.get('loss_first')} -> {r.get('loss_last')} | {r.get('s_per_step')} s/step | peak VRAM {r.get('peak_vram_gb')} GB | error: {(r.get('error') or '')[-600:]}")
    if all("error" not in r for r in quick.values()):
        BATCH = bs
        break
assert BATCH, "quick check failed for both batch sizes"
est = {t: round(quick[t]["s_per_step"] * (N_TRAIN // BATCH) / 60) for t in VARIANTS}
print("batch size:", BATCH, "| estimated pilot minutes per variant:", est)
json.dump({"quick_check": quick, "batch_size": BATCH}, open(RESULTS_JSON, "w"), indent=2)
""")

md("## 8. Pilot Run")
code(r"""
t_all = time.time()
results = run_both("/kaggle/working/pilot", {t: BATCH for t in VARIANTS},
                   ["--n-train", str(N_TRAIN), "--pope-data", "/kaggle/working/pope", "--pope-images", "/kaggle/tmp/val2014",
                    "--pope-per-split", str(POPE_PER_SPLIT)])
print(f"total wall time {round((time.time() - t_all) / 60, 1)} min")
# resume checkpoints are not needed once a run has finished
!rm -f /kaggle/working/pilot/*/ckpt.pt
""")

md("## 9. Results")
code(r"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4))
for tag, v in VARIANTS.items():
    log = [json.loads(l) for l in open(f"/kaggle/working/pilot/{tag}/train_log.jsonl")]
    ax.plot([r["step"] for r in log], [r["loss"] for r in log], label=f"Variant {tag}: SigLIP + {v['backbone']}")
ax.set_xlabel("step"); ax.set_ylabel("training loss (mean of 10 steps)"); ax.set_title(f"Stage 2 projector alignment, {N_TRAIN} pairs, batch {BATCH}")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig("/kaggle/working/pilot_loss.png", dpi=150)

summary = {"n_train": N_TRAIN, "batch_size": BATCH, "lr": LR, "seed": SEED, "corpus": "liuhaotian/LLaVA-Pretrain (558k)", "variants": {}}
for tag, r in results.items():
    if "error" in r:
        print(tag, "FAILED:", r["error"][-1500:]); summary["variants"][tag] = r; continue
    full_558k_h = round(r["s_per_step"] * (558128 // BATCH) / 3600, 1)
    r["converged"] = r["non_finite_losses"] == 0 and r["loss_last"] < 0.8 * r["loss_first"]
    r["projected_hours_full_558k"] = full_558k_h
    summary["variants"][tag] = r
    print(f"\nVariant {tag}: {r['backbone']} + {r['donor']}")
    print(f"  loss {r['loss_first']} -> {r['loss_last']} | converged: {r['converged']} | non-finite: {r['non_finite_losses']}")
    print(f"  {r['steps']} steps in {r['train_min']} min | {r['s_per_step']} s/step | {r['samples_per_s']} samples/s | peak VRAM {r['peak_vram_gb']} GB")
    print(f"  projected: {full_558k_h} h for the full 558k corpus, {round(full_558k_h * 100000 / 558128, 1)} h per 100k pairs")
    print(f"  POPE subset avg F1 (Stage 2 only): {r.get('pope_subset', {}).get('avg_f1')} | answers: {r.get('pope_subset', {}).get('sample_answers')}")
    for s in r["caption_samples"][:4]:
        print(f"    ref: {s['reference'][:90]}\n    gen: {s['generated'][:90]}")
summary["quick_check"] = quick
summary["passed"] = all(v.get("converged") for v in summary["variants"].values())
json.dump(summary, open(RESULTS_JSON, "w"), indent=2)
print("\npilot passed:", summary["passed"])
""")

md("""
## Observations

Convergence (loss start and end, stability in fp16) per variant:

Throughput and peak VRAM; projected Stage 2 budget for the chosen corpus size:

Held-out captions (do they describe the images?):

POPE subset after Stage 2 only:

Decision for Stage 2 (corpus size, batch size, variant order):
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-12-pilot-alignment", "title": "MSLM Cycle1 12 - Pilot Alignment",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
