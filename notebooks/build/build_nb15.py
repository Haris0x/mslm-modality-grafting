"""Generate Notebook 15 (gradient checkpointing and batch size test) from Notebook 12 and the repository files."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_15_batch_size_test"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
nb12 = json.load(open(os.path.join(repo, "notebooks", "cycle1_12_pilot_alignment", "cycle1_12_pilot_alignment.ipynb"), encoding="utf-8"))
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 15 — Gradient Checkpointing and Batch Size Test

**Objective:** decide the Stage 2 batch size. In the pilot (Notebooks 12 and 14) batch size 8 ran out of memory on the T4 and batch size 4 peaked at 13.7–14.1 GB. Gradient checkpointing in the frozen language model recomputes decoder activations in the backward pass instead of storing them; this test measures whether the memory it frees buys more throughput (image–caption pairs per second) than the recomputation costs.

**Configurations per variant:** batch 4 without checkpointing (pilot baseline), batch 4, 8 and 16 with checkpointing. 30 training steps each; steady-state speed from steps 10–30 (model loading and the first steps excluded).

**Variants:** A (SigLIP + Ministral 3) and B (Gemma 4 vision + Ministral 3) on GPU 0, C (SigLIP + Qwen2.5-3B) on GPU 1. Same data subset and settings as the pilot.

**Acceptance criterion:** for each variant, the configuration with the highest pairs per second that stays below 15 GB peak; checkpointing is adopted for Stage 2 only if it is faster than the baseline.

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On · Secret `HF_TOKEN` attached (PaliGemma 2 and Gemma 4 are gated).

**Persistence:** `/kaggle/working/cycle1_batch_size_test.json`.
""")

for c in nb12["cells"][1:]:
    s = src(c)
    if s.startswith("## 6."):
        break
    if s.startswith("%%writefile /kaggle/working/harness/"):
        rel = s.split("\n", 1)[0].split("/kaggle/working/harness/")[1].strip()
        s = f"%%writefile /kaggle/working/harness/{rel}\n" + read(os.path.join(repo, "harness", rel))
    (md if c["cell_type"] == "markdown" else code)(s)

md("## 6. Test Runs\nOne queue per GPU; each run loads the graft, trains 30 steps and exits (no evaluation).")
code(r"""
import subprocess, threading
CONFIGS = [(4, False), (4, True), (8, True), (16, True)]
QUEUES = {0: [("A", "ministral-3", "paligemma"), ("B", "ministral-3", "gemma-4")], 1: [("C", "qwen2", "paligemma")]}
STEPS = 30

def run(tag, backbone, donor, gpu, bs, ckpt):
    out = f"/kaggle/working/bstest/{tag}_bs{bs}" + ("_ckpt" if ckpt else "")
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "/kaggle/working/harness/pilot_align.py", FACTORY, "--backbone", backbone, "--donor", donor,
           "--data-json", DATA_JSON, "--images-zip", IMAGES_ZIP, "--out", out, "--batch-size", str(bs), "--n-train", "2000",
           "--max-steps", str(STEPS), "--n-heldout", "0", "--log-every", "5", "--save-every", "100000"] + (["--grad-ckpt"] if ckpt else [])
    with open(f"{out}/run.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
    text = open(f"{out}/run.log").read()
    rec = {"variant": tag, "batch_size": bs, "grad_ckpt": ckpt}
    line = [l for l in text.splitlines() if l.startswith("RESULT_JSON:")]
    if not line:
        rec["error"] = "out of memory" if "OutOfMemoryError" in text else text[-1500:]
        return rec
    r = json.loads(line[-1][len("RESULT_JSON:"):])
    log = {x["step"]: x for x in map(json.loads, open(f"{out}/train_log.jsonl"))}
    steady = (log[STEPS]["elapsed_s"] - log[10]["elapsed_s"]) / (STEPS - 10)
    rec.update({"s_per_step": round(steady, 3), "pairs_per_s": round(bs / steady, 2), "peak_vram_gb": r["peak_vram_gb"],
                "loss_first": r["loss_first"], "loss_last": r["loss_last"], "non_finite": r["non_finite_losses"]})
    return rec

results = []
def worker(gpu):
    for tag, bb, dn in QUEUES[gpu]:
        for bs, ckpt in CONFIGS:
            rec = run(tag, bb, dn, gpu, bs, ckpt)
            results.append(rec)
            print(rec, flush=True)

threads = [threading.Thread(target=worker, args=(g,)) for g in QUEUES]
for t in threads:
    t.start()
    time.sleep(240)     # stagger model loading to stay within CPU memory
for t in threads:
    t.join()
""")

md("## 7. Results")
code(r"""
best = {}
for tag in "ABC":
    rows = sorted([r for r in results if r["variant"] == tag], key=lambda r: (r["batch_size"], r["grad_ckpt"]))
    print(f"\nVariant {tag}")
    for r in rows:
        print(f"  batch {r['batch_size']:>2} ckpt {str(r['grad_ckpt']):5} | " + (r["error"][:80] if "error" in r else
              f"{r['s_per_step']:.3f} s/step | {r['pairs_per_s']:.2f} pairs/s | peak {r['peak_vram_gb']} GB"))
    ok = [r for r in rows if "error" not in r and r["peak_vram_gb"] < 15]
    base = next((r for r in ok if r["batch_size"] == 4 and not r["grad_ckpt"]), None)
    if ok:
        b = max(ok, key=lambda r: r["pairs_per_s"])
        best[tag] = {**b, "speedup_vs_baseline": round(b["pairs_per_s"] / base["pairs_per_s"], 2) if base else None}
        print(f"  best: batch {b['batch_size']} ckpt {b['grad_ckpt']} ({best[tag]['speedup_vs_baseline']}x baseline)")
json.dump({"steps": STEPS, "configs": CONFIGS, "runs": results, "best": best}, open("/kaggle/working/cycle1_batch_size_test.json", "w"), indent=2)
!rm -f /kaggle/working/bstest/*/connector.pt /kaggle/working/bstest/*/ckpt.pt /kaggle/working/bstest/*/subset_indices.json
""")

md("""
## Observations

Memory freed by gradient checkpointing (peak at batch 4 with and without):

Throughput by batch size, and the recomputation cost:

Decision for Stage 2 (batch size, checkpointing on or off) per variant:
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-15-batch-size-test", "title": "MSLM Cycle1 15 - Batch Size Test",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
