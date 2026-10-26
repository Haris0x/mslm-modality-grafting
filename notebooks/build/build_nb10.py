"""Generate Notebook 10 (Stage 1 POPE screening) from harness/pope_eval.py and harness/pope_screen.py."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_10_stage1_pope_screening"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 10 — Stage 1 Screening: POPE on Candidate VLMs

**Objective:** vision-side Stage 1 screening with the POPE pipeline validated in Notebook 06 (TinyLLaVA 86.25 vs 87.2): object-hallucination F1 of the donor VLMs and the off-the-shelf baseline.

**Candidates:**
| Key | Model | Role |
|---|---|---|
| `gemma4_e2b` | google/gemma-4-E2B-it | vision donor (Gemma 4 vision encoder) |
| `ministral3_3b` | mistralai/Ministral-3-3B-Instruct-2512-BF16 | vision donor (Pixtral) |
| `paligemma2_3b_mix` | google/paligemma2-3b-mix-224 | vision donor family (SigLIP); the 'pt' checkpoint gives degenerate free text, so the 'mix' variant is evaluated |
| `qwen25_vl_3b` | Qwen/Qwen2.5-VL-3B-Instruct | off-the-shelf baseline |

TinyLLaVA-Phi-2-SigLIP-3.1B (reference graft) was measured in Notebook 06: average F1 86.25.

**Method:** POPE COCO random / popular / adversarial (8,910 questions, 500 images, official repository at commit e3e3926), fp16, greedy, 8 new tokens, LLaVA suffix "Answer the question using a single word or phrase." through each model's own chat template (PaliGemma 2 mix: "answer en" task prefix). Official POPE scoring rule (`pope_eval.norm`). One queue per T4.

**Acceptance criterion:** quick check (20 questions per split) produces yes/no answers for every model; full runs complete with per-split metrics and environment versions.

**Procedure:** quick check, then the full evaluation (about 1–1.5 h per model). PaliGemma 2 is gated: without the `HF_TOKEN` secret (e.g. a command-line run) the notebook stops after the quick check of the three public models.

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On · Secret `HF_TOKEN` attached.

**Persistence:** `/kaggle/working/cycle1_stage1_pope.json` plus per-model folders under `/kaggle/working/pope_screen/` (answers are resumable).
""")

md("## 1. Environment Setup")
code(r"""
!mkdir -p /kaggle/tmp
# Same transformers release as Notebooks 08-09
!pip install -q "transformers==5.20.1" accelerate num2words
import torch, transformers, sys
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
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
    print("HF_TOKEN not available: PaliGemma 2 skipped and no full run.", repr(e))
HAVE_TOKEN = bool(os.environ.get("HF_TOKEN"))
""")

md("## 3. POPE Data\nSame questions and images as Notebook 06.")
code(r"""
import json, os, urllib.request, concurrent.futures as cf
BASE = "https://github.com/AoiDragon/POPE/raw/e3e39262c85a6a83f26cf5094022a782cb0df58d/output/coco/"
SPLITS = ["random", "popular", "adversarial"]
os.makedirs("/kaggle/working/pope", exist_ok=True); os.makedirs("/kaggle/tmp/val2014", exist_ok=True)
_ = [urllib.request.urlretrieve(BASE + f"coco_pope_{s}.json", f"/kaggle/working/pope/coco_pope_{s}.json") for s in SPLITS]
rows = {s: [json.loads(l) for l in open(f"/kaggle/working/pope/coco_pope_{s}.json")] for s in SPLITS}
images = sorted({r["image"] for s in SPLITS for r in rows[s]})
fetch = lambda f: os.path.exists(f"/kaggle/tmp/val2014/{f}") or urllib.request.urlretrieve(f"http://images.cocodataset.org/val2014/{f}", f"/kaggle/tmp/val2014/{f}")
_ = list(cf.ThreadPoolExecutor(16).map(fetch, images))
print({s: len(rows[s]) for s in SPLITS}, "| images:", len(images), "| on disk:", len(os.listdir("/kaggle/tmp/val2014")))
""")

md("## 4. Evaluation Scripts\nWritten from the repository (`harness/pope_eval.py` for the scoring rule, `harness/pope_screen.py`).")
code("%%writefile /kaggle/working/pope_eval.py\n" + read(os.path.join(repo, "harness", "pope_eval.py")))
code("%%writefile /kaggle/working/pope_screen.py\n" + read(os.path.join(repo, "harness", "pope_screen.py")))

md("## 5. Runner\nTwo queues, one per GPU; each model runs in a fresh process.")
code(r"""
import subprocess, json, time, os, sys, threading

QUEUES = {0: ["gemma4_e2b", "paligemma2_3b_mix"], 1: ["ministral3_3b", "qwen25_vl_3b"]}
if not HAVE_TOKEN:
    QUEUES = {g: [k for k in ks if not k.startswith("paligemma")] for g, ks in QUEUES.items()}
RESULTS_JSON = "/kaggle/working/cycle1_stage1_pope.json"
lock = threading.Lock()

def run_model(key, gpu, out_dir, limit=0):
    cmd = [sys.executable, "/kaggle/working/pope_screen.py", "run", key, out_dir, "--limit", str(limit)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{key}.log", "w") as log:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON:")]
    r = json.loads(line[-1][len("RESULT_JSON:"):]) if line else {"model_key": key, "error": f"exit {p.returncode}", "log": f"{out_dir}/{key}.log"}
    r["wall_min"], r["gpu"] = round((time.time() - t0) / 60, 1), gpu
    return r

def run_all(out_dir, limit=0, store=None):
    def worker(gpu, keys):
        for key in keys:
            r = run_model(key, gpu, out_dir, limit)
            with lock:
                print(f"[GPU{gpu}] {key}: avg_f1={r.get('avg_f1')} n={r.get('n_total')} run={r.get('run_min')} min "
                      f"answers={r.get('sample_answers')} error={r.get('error')}", flush=True)
                store[key] = r
                json.dump({"have_token": HAVE_TOKEN, "results": store}, open(RESULTS_JSON, "w"), indent=2)
    threads = [threading.Thread(target=worker, args=(g, k)) for g, k in QUEUES.items()]
    for t in threads: t.start()
    for t in threads: t.join()
""")

md("## 6. Quick Check: 20 Questions per Split")
code(r"""
quick = {}
run_all("/kaggle/working/pope_quick", limit=20, store=quick)
failed = [k for k, r in quick.items() if r.get("error")]
for k in failed:
    print(f"--- {k} log tail ---"); print(open(quick[k]["log"]).read()[-3000:])
assert not failed, f"quick check failed: {failed}"
""")

md("## 7. Full POPE Evaluation\nRuns only with `HF_TOKEN` available, so that all four models are covered in one run.")
code(r"""
results = {}
if HAVE_TOKEN:
    t_all = time.time()
    run_all("/kaggle/working/pope_screen", store=results)
    print(f"total wall time {round((time.time() - t_all) / 60, 1)} min")
else:
    print("Skipped: HF_TOKEN not attached. Start the run from the Kaggle editor (Save Version) with the secret attached.")
""")

md("## 8. Results")
code(r"""
src = results if results else quick
rows = [("tinyllava_3.1b (Notebook 06)", 86.25, "-", "-", "-", "-")]
for k in ("gemma4_e2b", "ministral3_3b", "paligemma2_3b_mix", "qwen25_vl_3b"):
    r = src.get(k, {})
    sp = r.get("splits", {})
    rows.append((k, r.get("avg_f1"), *(sp.get(s, {}).get("f1") for s in ("random", "popular", "adversarial")), r.get("peak_vram_gb")))
print(f"{'model':30s} {'avg F1':>7s} {'random':>7s} {'popular':>8s} {'advers.':>8s} {'VRAM':>6s}")
for m, *v in rows:
    print(f"{m:30s} " + " ".join(f"{x!s:>7s}" for x in v))
summary = {"stage": "Stage 1 vision screening", "benchmark": "POPE COCO", "full_run": bool(results), "have_token": HAVE_TOKEN,
           "reference_tinyllava_avg_f1": 86.25, "quick_check": quick, "results": results}
json.dump(summary, open(RESULTS_JSON, "w"), indent=2)
print({k: (r.get("avg_f1"), r.get("n_total")) for k, r in src.items()})
""")

md("""
## Observations

Average F1 per VLM (vs TinyLLaVA 86.25) and yes-ratio bias:

Answer format issues (non yes/no answers) per model:

Run time and peak VRAM per model:
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-10-stage1-pope-screening", "title": "MSLM Cycle1 10 - Stage1 POPE Screening",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
