"""Generate Notebook 11 (Gemma 4 E2B MMLU precision diagnostic) from harness/mmlu_screen.py."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_11_gemma4_mmlu_diagnostic"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 11 — Gemma 4 E2B MMLU Diagnostic (Precision and Harvesting)

**Objective:** explain the low Stage 1 MMLU score of Gemma 4 E2B (48.42 in Notebook 09, against 66–70 for the other 3B-class backbones and a reported MMLU-Pro of about 60 for this model). Two causes are tested: fp16 inference (Gemma 4 is released in bf16; the T4 has no native bf16, so bf16 is emulated and slower) and the harvesting of the decoder from the VLM checkpoint.

**Configurations (5-shot MMLU, 10 questions per subject = 570 questions, seed 1234):**
| Tag | Loading | Precision |
|---|---|---|
| `_fp16_harvest` | decoder harvested from the VLM (as in Notebook 09) | fp16 |
| `_bf16_harvest` | decoder harvested from the VLM | bf16 |
| `_bf16_vlm` | full VLM checkpoint, text only | bf16 |

**Reading:** a large gain from fp16 to bf16 points to fp16 numerics; a difference between harvested and full-VLM bf16 points to harvesting.

**Acceptance criterion:** all three configurations complete; the subset scores identify which factor explains the gap (or neither).

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On.

**Persistence:** `/kaggle/working/cycle1_gemma4_mmlu_diagnostic.json`.
""")

md("## 1. Environment Setup")
code(r"""
!pip install -q "lm_eval[hf]==0.4.13"
!pip install -q "transformers==5.20.1" accelerate
import torch, transformers, sys, importlib.metadata as md_
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__, "| lm_eval", md_.version("lm_eval"))
""")

md("## 2. Screening Script\nWritten from the repository (`harness/mmlu_screen.py`).")
code("%%writefile /kaggle/working/mmlu_screen.py\n" + read(os.path.join(repo, "harness", "mmlu_screen.py")))

md("## 3. Run the Three Configurations\nOne queue per GPU.")
code(r"""
import subprocess, json, time, os, threading

CONFIGS = {
    "_fp16_harvest": ["--dtype", "float16", "--loader", "harvest"],
    "_bf16_harvest": ["--dtype", "bfloat16", "--loader", "harvest"],
    "_bf16_vlm": ["--dtype", "bfloat16", "--loader", "vlm"],
}
QUEUES = {0: ["_fp16_harvest", "_bf16_vlm"], 1: ["_bf16_harvest"]}
OUT, RESULTS_JSON, LIMIT = "/kaggle/working/mmlu_diag", "/kaggle/working/cycle1_gemma4_mmlu_diagnostic.json", 10
results, lock = {}, threading.Lock()
os.makedirs(OUT, exist_ok=True)

def worker(gpu, tags):
    for tag in tags:
        cmd = [sys.executable, "/kaggle/working/mmlu_screen.py", "gemma4_e2b", OUT, "--limit", str(LIMIT), "--tag", tag] + CONFIGS[tag]
        t0 = time.time()
        with open(f"{OUT}/{tag}.log", "w") as log:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON:")]
        r = json.loads(line[-1][len("RESULT_JSON:"):]) if line else {"error": f"exit {p.returncode}", "log_tail": open(f"{OUT}/{tag}.log").read()[-3000:]}
        r["wall_min"] = round((time.time() - t0) / 60, 1)
        with lock:
            results[tag] = r
            json.dump({"limit_per_subject": LIMIT, "results": results}, open(RESULTS_JSON, "w"), indent=2)
            print(f"[GPU{gpu}] {tag}: acc={r.get('acc')} categories={r.get('categories')} wall={r['wall_min']} min error={r.get('error')}", flush=True)
            if r.get("error"): print(r["log_tail"])

threads = [threading.Thread(target=worker, args=(g, t)) for g, t in QUEUES.items()]
for t in threads: t.start()
for t in threads: t.join()
""")

md("## 4. Results")
code(r"""
for tag in CONFIGS:
    r = results.get(tag, {})
    print(f"{tag:16s} acc={r.get('acc')!s:7s} peak VRAM={r.get('peak_vram_gb')!s:6s} run={r.get('run_min')} min")
""")

md("""
## Observations

fp16 vs bf16 (harvested decoder):

Harvested decoder vs full VLM (bf16):

Conclusion for Stage 1 (which number to report for Gemma 4 E2B, and the precision to use in training):
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-11-gemma4-mmlu-diagnostic", "title": "MSLM Cycle1 11 - Gemma4 MMLU Diagnostic",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
