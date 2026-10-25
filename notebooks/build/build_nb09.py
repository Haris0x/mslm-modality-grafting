"""Generate Notebook 09 (Stage 1 MMLU screening) from harness/mmlu_screen.py."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_09_stage1_mmlu_screening"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 09 — Stage 1 Screening: MMLU on Candidate Backbones

**Objective:** text-side Stage 1 screening of the candidate language backbones with the harness validated in Notebook 05 (5-shot MMLU, fp16, seed 1234).

**Candidates:**
| Key | Model | Loading |
|---|---|---|
| `qwen25_3b_instruct` | Qwen/Qwen2.5-3B-Instruct | standard causal LM (the base model was measured in Notebook 05: 65.65) |
| `gemma4_e2b` | google/gemma-4-E2B-it | decoder harvested from the VLM checkpoint, as used in grafts |
| `ministral3_3b` | mistralai/Ministral-3-3B-Instruct-2512-BF16 | decoder harvested from the VLM checkpoint, as used in grafts |
| `mistral7b_v03_4bit` | mistralai/Mistral-7B-Instruct-v0.3 | 4-bit NF4 (fp16 compute, double quantisation) |

**Method:** lm-evaluation-harness 0.4.13 through its Python API (`harness/mmlu_screen.py`), so that harvested decoders are evaluated directly. BOS is prepended for every tokenizer that defines one (Gemma 4 does not add it on its own). Each model runs in its own process; the two T4s run one queue each.

**Acceptance criterion:** quick check (5 questions per subject) completes for all four models; full runs complete with results and environment versions recorded. Scores are screening inputs, compared against each other and against Qwen2.5-3B base (65.65, Notebook 05).

**Procedure:** quick check on all four models, then the full evaluation (about 1.75 h per 3B model on a T4, more for Mistral 7B in 4-bit).

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On · Secret `HF_TOKEN` attached (not required: all four models are public).

**Persistence:** `/kaggle/working/cycle1_stage1_mmlu.json` plus per-model folders under `/kaggle/working/mmlu/`.
""")

md("## 1. Environment Setup")
code(r"""
!pip install -q "lm_eval[hf]==0.4.13"
# Same transformers release as Notebook 08 (Gemma 4 / Ministral 3 support)
!pip install -q "transformers==5.20.1" accelerate bitsandbytes
import torch, transformers, sys, importlib.metadata as md_
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__, "| lm_eval", md_.version("lm_eval"))
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU{i}: {p.name}, {p.total_memory/1e9:.1f} GB, sm_{p.major}{p.minor}")
""")

md("## 2. Hugging Face Token")
code(r"""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secrets.")
except Exception as e:
    print("HF_TOKEN not available (not required for these public models).", repr(e))
""")

md("## 3. Screening Script\nWritten from the repository (`harness/mmlu_screen.py`).")
code("%%writefile /kaggle/working/mmlu_screen.py\n" + read(os.path.join(repo, "harness", "mmlu_screen.py")))

md("## 4. Runner\nTwo queues, one per GPU; each model runs in a fresh process and its summary is collected as it finishes.")
code(r"""
import subprocess, json, time, os, sys, threading

QUEUES = {0: ["qwen25_3b_instruct", "ministral3_3b"], 1: ["gemma4_e2b", "mistral7b_v03_4bit"]}
RESULTS_JSON = "/kaggle/working/cycle1_stage1_mmlu.json"
results, lock = {}, threading.Lock()

def run_model(key, gpu, out_dir, limit=None):
    cmd = [sys.executable, "/kaggle/working/mmlu_screen.py", key, out_dir]
    if limit: cmd += ["--limit", str(limit)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t0 = time.time()
    with open(f"{out_dir}/{key}.log", "w") as log:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON:")]
    r = json.loads(line[-1][len("RESULT_JSON:"):]) if line else {"model_key": key, "error": f"exit {p.returncode}", "log": f"{out_dir}/{key}.log"}
    r["wall_min"], r["gpu"] = round((time.time() - t0) / 60, 1), gpu
    return r

def run_all(out_dir, limit=None, store=None):
    os.makedirs(out_dir, exist_ok=True)
    def worker(gpu, keys):
        for key in keys:
            r = run_model(key, gpu, out_dir, limit)
            with lock:
                print(f"[GPU{gpu}] {key}: acc={r.get('acc')} run={r.get('run_min')} min error={r.get('error')}", flush=True)
                if store is not None:
                    store[key] = r
                    json.dump({"results": store}, open(RESULTS_JSON, "w"), indent=2)
    threads = [threading.Thread(target=worker, args=(g, k)) for g, k in QUEUES.items()]
    for t in threads: t.start()
    for t in threads: t.join()
""")

md("## 5. Quick Check: 5 Questions per Subject")
code(r"""
quick = {}
run_all("/kaggle/working/mmlu_quick", limit=5, store=quick)
failed = [k for k, r in quick.items() if r.get("error")]
for k in failed:
    print(f"--- {k} log tail ---"); print(open(quick[k]["log"]).read()[-3000:])
assert not failed, f"quick check failed: {failed}"
""")

md("## 6. Full MMLU Evaluation")
code(r"""
t_all = time.time()
run_all("/kaggle/working/mmlu", store=results)
print(f"total wall time {round((time.time() - t_all) / 60, 1)} min")
""")

md("## 7. Results")
code(r"""
rows = [("qwen25_3b (base, Notebook 05)", 65.65, None, "-", "-")]
for k in ("qwen25_3b_instruct", "gemma4_e2b", "ministral3_3b", "mistral7b_v03_4bit"):
    r = results.get(k, {})
    rows.append((k, r.get("acc"), r.get("stderr"), r.get("run_min"), r.get("peak_vram_gb")))
print(f"{'model':32s} {'MMLU':>7s} {'stderr':>7s} {'run min':>8s} {'VRAM GB':>8s}")
for m, acc, se, rm, v in rows:
    print(f"{m:32s} {acc!s:>7s} {se!s:>7s} {rm!s:>8s} {v!s:>8s}")
for k, r in results.items():
    print(k, r.get("categories"))
summary = {"stage": "Stage 1 text screening", "task": "mmlu 5-shot", "seed": 1234, "reference_qwen25_3b_base": 65.65,
           "complete": all(results.get(k, {}).get("acc") is not None for k in ("qwen25_3b_instruct", "gemma4_e2b", "ministral3_3b", "mistral7b_v03_4bit")),
           "quick_check": {k: r.get("acc") for k, r in quick.items()}, "results": results}
json.dump(summary, open(RESULTS_JSON, "w"), indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
""")

md("""
## Observations

MMLU accuracy per backbone (vs Qwen2.5-3B base 65.65):

Instruct vs base difference for Qwen2.5-3B:

Harvested decoders (Gemma 4 E2B, Ministral 3) behave as expected:

Run time and peak VRAM per model (input to Stage 2 budgeting):
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-09-stage1-mmlu-screening", "title": "MSLM Cycle1 09 - Stage1 MMLU Screening",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
