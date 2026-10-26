"""Stage 1 text screening: 5-shot MMLU via lm-evaluation-harness on one candidate backbone.

Same setup as the validated Notebook 05 run (fp16, 5-shot, seed 1234), driven through the Python API so
that Gemma 4 E2B and Ministral 3 can be evaluated as the decoders harvested from their VLM checkpoints,
i.e. exactly the component used as a graft backbone.

Usage:
    python mmlu_screen.py <model_key> <out_dir> [--limit N] [--device cuda|cpu] [--repo REPO]
Writes <out_dir>/<model_key>/mmlu_summary.json and results.json.
"""
import argparse, gc, json, os, sys, time
import importlib.metadata as md

import torch

MODELS = {
    "qwen25_3b_instruct": {"repo": "Qwen/Qwen2.5-3B-Instruct", "loader": "causal"},
    "gemma4_e2b": {"repo": "google/gemma-4-E2B-it", "loader": "harvest"},
    "ministral3_3b": {"repo": "mistralai/Ministral-3-3B-Instruct-2512-BF16", "loader": "harvest"},
    "mistral7b_v03_4bit": {"repo": "mistralai/Mistral-7B-Instruct-v0.3", "loader": "causal", "quant": "4bit"},
}
NUM_FEWSHOT = 5
SEED = 1234
CATEGORIES = {"humanities": "mmlu_humanities", "social_sciences": "mmlu_social_sciences",
              "stem": "mmlu_stem", "other": "mmlu_other"}

p = argparse.ArgumentParser()
p.add_argument("model_key", choices=sorted(MODELS))
p.add_argument("out_dir")
p.add_argument("--limit", type=int, default=None, help="questions per subject (quick check: 5)")
p.add_argument("--device", default="cuda")
p.add_argument("--repo", default=None, help="override the repository (local test checkpoints)")
p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None, help="default: float16 on cuda")
p.add_argument("--loader", choices=["causal", "harvest", "vlm"], default=None,
               help="override; vlm evaluates the full VLM checkpoint on text (diagnostic)")
p.add_argument("--tag", default="", help="suffix for the output folder")
a = p.parse_args()
spec = dict(MODELS[a.model_key], **({"repo": a.repo} if a.repo else {}), **({"loader": a.loader} if a.loader else {}))
token = os.environ.get("HF_TOKEN")
dtype = getattr(torch, a.dtype) if a.dtype else (torch.float16 if a.device == "cuda" else torch.float32)

import transformers
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          BitsAndBytesConfig)

t0 = time.time()
if spec["loader"] == "vlm":
    model = AutoModelForImageTextToText.from_pretrained(spec["repo"], dtype=dtype, token=token).to(a.device)
elif spec["loader"] == "harvest":
    # decoder taken from the loaded VLM; vision/audio towers and the donor projector are freed
    vlm = AutoModelForImageTextToText.from_pretrained(spec["repo"], dtype=dtype, token=token)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(vlm.config.get_text_config())
    model.model, model.lm_head = vlm.model.language_model, vlm.lm_head
    model.generation_config = vlm.generation_config
    del vlm
    gc.collect()
    model.to(a.device)
else:
    kw = {"dtype": dtype, "token": token}
    if spec.get("quant") == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(spec["repo"], device_map={"": 0} if a.device == "cuda" else None, **kw)
model.eval()
tok = AutoTokenizer.from_pretrained(spec["repo"], token=token)
load_s = round(time.time() - t0, 1)
# BOS is prepended for every tokenizer that defines one (Gemma 4 does not add it on its own)
add_bos = tok.bos_token is not None

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

lm = HFLM(pretrained=model, tokenizer=tok, batch_size="auto" if a.device == "cuda" else 4, add_bos_token=add_bos,
          device=a.device)
t1 = time.time()
res = simple_evaluate(model=lm, tasks=["mmlu"], num_fewshot=NUM_FEWSHOT, limit=a.limit, random_seed=SEED,
                      numpy_random_seed=SEED, torch_random_seed=SEED, fewshot_random_seed=SEED)
run_min = round((time.time() - t1) / 60, 1)

r = res["results"]
acc = lambda t: round(100 * r[t]["acc,none"], 2) if t in r else None
out = os.path.join(a.out_dir, a.model_key + a.tag)
os.makedirs(out, exist_ok=True)
summary = {"model_key": a.model_key + a.tag, "repo": spec["repo"], "loader": spec["loader"], "dtype": str(dtype).replace("torch.", ""),
           "quant": spec.get("quant", "none"),
           "task": "mmlu", "num_fewshot": NUM_FEWSHOT, "seed": SEED, "limit": a.limit, "add_bos_token": add_bos,
           "acc": acc("mmlu"),
           # lm_eval reports "N/A" instead of a number when --limit is used
           "stderr": round(100 * se, 2) if isinstance(se := r["mmlu"].get("acc_stderr,none"), (int, float)) else None,
           "categories": {k: acc(t) for k, t in CATEGORIES.items()}, "load_s": load_s, "run_min": run_min,
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device == "cuda" else None,
           "batch_size": str(getattr(lm, "batch_size", None)),
           "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
           "lm_eval": md.version("lm_eval")}
json.dump(summary, open(os.path.join(out, "mmlu_summary.json"), "w"), indent=2)
json.dump({"results": r, "versions": res.get("versions"), "n-shot": res.get("n-shot")},
          open(os.path.join(out, "results.json"), "w"), indent=2, default=str)
print("RESULT_JSON:" + json.dumps(summary), flush=True)
