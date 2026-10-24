"""MMLU via lm-evaluation-harness, using the setup validated in Notebook 05.

Usage:
    python run_mmlu.py <hf_repo> <out_dir> [--limit N] [--reference ACC] [--quant 4bit]

Writes <out_dir>/mmlu_summary.json with accuracy, category scores and environment versions.
The fp16 path matches Notebook 05; the --quant 4bit path has not yet been run on Kaggle.
"""
import argparse, glob, json, os, subprocess, sys, time
import importlib.metadata as md

NUM_FEWSHOT = 5
SEED = 1234
TOLERANCE = 2.0
CATEGORIES = {"humanities": "mmlu_humanities", "social_sciences": "mmlu_social_sciences",
              "stem": "mmlu_stem", "other": "mmlu_other"}

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("out_dir")
p.add_argument("--limit", type=int, default=None, help="questions per subject (quick check: 5)")
p.add_argument("--reference", type=float, default=None, help="published MMLU accuracy for comparison")
p.add_argument("--quant", choices=["fp16", "4bit"], default="fp16")
a = p.parse_args()

model_args = f"pretrained={a.model},dtype=float16"
if a.quant == "4bit":
    model_args += ",load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_compute_dtype=float16"
# lm_eval 0.4.13: device must be passed as --device, not inside --model_args
cmd = ["lm_eval", "--model", "hf", "--model_args", model_args, "--tasks", "mmlu",
       "--num_fewshot", str(NUM_FEWSHOT), "--batch_size", "auto", "--seed", str(SEED),
       "--device", "cuda:0", "--output_path", a.out_dir]
if a.limit:
    cmd += ["--limit", str(a.limit)]
print(" ".join(cmd), flush=True)
t0 = time.time()
subprocess.run(cmd, check=True)
run_min = round((time.time() - t0) / 60, 1)

files = sorted(glob.glob(os.path.join(a.out_dir, "**", "results_*.json"), recursive=True), key=os.path.getmtime)
assert files, "No results file found; check the lm_eval output."
res = json.load(open(files[-1]))["results"]
acc = lambda t: round(100 * res[t]["acc,none"], 2) if t in res else None

import torch, transformers
summary = {"model": a.model, "task": "mmlu", "num_fewshot": NUM_FEWSHOT, "dtype": "float16", "quant": a.quant,
           "seed": SEED, "limit": a.limit, "acc": acc("mmlu"),
           "stderr": round(100 * res["mmlu"]["acc_stderr,none"], 2),
           "categories": {k: acc(t) for k, t in CATEGORIES.items()},
           "run_min": run_min, "results_file": files[-1],
           "python": sys.version.split()[0], "torch": torch.__version__,
           "transformers": transformers.__version__, "lm_eval": md.version("lm_eval")}
if a.reference is not None:
    diff = round(summary["acc"] - a.reference, 2)
    summary.update(reference_acc=a.reference, difference=diff, tolerance=TOLERANCE,
                   within_tolerance=abs(diff) <= TOLERANCE)
json.dump(summary, open(os.path.join(a.out_dir, "mmlu_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
