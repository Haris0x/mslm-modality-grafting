import json, sys, os

out_dir = sys.argv[1]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 07 — TinyLLaVA Factory fp16 Loading Fix

**Objective:** remove the fp32 loading of the TinyLLaVA Factory inference path before the pilot. Notebook 01 measured a 14.24 GB GPU peak on the Factory path against 7.15 GB on the Hugging Face path; Notebook 03 showed that the Factory loader returns all 3,217M parameters in fp32 on the CPU (507 s load).

**Cause:** `tinyllava/model/load_model.py::load_pretrained_model` builds `kwargs['torch_dtype'] = torch.float16` but the non-LoRA branch calls `TinyLlavaForConditionalGeneration.from_pretrained(model_name_or_path, low_cpu_mem_usage=True)` without passing it, so the default dtype (fp32) is used.

**Fix:** pass `torch_dtype=kwargs.get('torch_dtype')` in that call (one line; stored in the repository as `harness/patches/tinyllava_factory_fp16_load.patch`). 4-bit/8-bit loading paths are unchanged.

**Reference:** TinyLLaVA-Phi-2-SigLIP-3.1B. Factory pinned to commit `6c57c26`.

**Method:** three variants, each in a fresh subprocess with the isolated transformers 4.40.1 stack, GPU 0 only, same image (COCO val2017 000000039769, two cats) and prompt, greedy decoding, 64 new tokens:
1. `factory_fp16` — patched Factory loader, then `model.cuda()` and generation as in `tinyllava/eval/run_tiny_llava.py`
2. `hf_reference` — Hugging Face remote code in fp16 (the path used in Notebooks 02 and 06)
3. `factory_original` — unpatched Factory loader (before/after comparison in the same environment)

**Acceptance criterion:** with the patch, all parameters are fp16 after loading, peak VRAM is within 0.5 GB of the Hugging Face path, and the generated description is coherent.

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On. `HF_TOKEN` is optional (public model).

**Persistence:** results are written to `/kaggle/working/cycle1_factory_fp16_check.json` after every variant.
""")

md("## 1. Environment Setup")
code(r"""
!pip install -q --no-deps --target /kaggle/tmp/tf440 "transformers==4.40.1" "tokenizers==0.20.3" "accelerate==0.27.2" "huggingface-hub==0.24.6" "peft==0.10.0" "einops==0.6.1" "einops-exts==0.0.4" "timm==0.6.13" "shortuuid"
# tokenizers 0.19.1 has no Python 3.13 wheel; 0.20.3 is used and the transformers 4.40.1 version pin on tokenizers is relaxed (TinyLLaVA uses the slow tokenizer)
!sed -i 's/"tokenizers": "tokenizers>=0.19,<0.20"/"tokenizers": "tokenizers>=0.19"/' /kaggle/tmp/tf440/transformers/dependency_versions_table.py
# The Factory imports deepspeed at load time (tinyllava/utils/train_utils.py), also for inference
!pip install -q deepspeed
import torch, sys
print("Python", sys.version.split()[0], "| torch", torch.__version__)
p = torch.cuda.get_device_properties(0)
print(f"GPU0: {p.name}, {p.total_memory/1e9:.1f} GB, sm_{p.major}{p.minor}")
""")

md("## 2. TinyLLaVA Factory: Original and Patched Copies")
code(r"""
FACTORY_COMMIT = "6c57c267383837d5fdbf1f8b943f2c00b680cefc"
ORIG, FIXED = "/kaggle/tmp/factory_original", "/kaggle/tmp/factory_fp16"
!rm -rf {ORIG} {FIXED}
!git clone -q https://github.com/TinyLLaVA/TinyLLaVA_Factory.git {ORIG} && git -C {ORIG} checkout -q {FACTORY_COMMIT}
# Python 3.11+ rejects the unhashable dataclass defaults used in the Factory template module
!sed -i 's/^@dataclass$/@dataclass(eq=False)/' {ORIG}/tinyllava/data/template/formatter.py
!cp -r {ORIG} {FIXED}
# fp16 loading fix: pass the torch_dtype that load_pretrained_model already prepares
!sed -i "s/TinyLlavaForConditionalGeneration.from_pretrained(model_name_or_path,low_cpu_mem_usage=True)/TinyLlavaForConditionalGeneration.from_pretrained(model_name_or_path, low_cpu_mem_usage=True, torch_dtype=kwargs.get('torch_dtype'))/" {FIXED}/tinyllava/model/load_model.py
!diff {ORIG}/tinyllava/model/load_model.py {FIXED}/tinyllava/model/load_model.py
assert "torch_dtype=kwargs.get('torch_dtype')" in open(f"{FIXED}/tinyllava/model/load_model.py").read(), "patch not applied"
!git -C {ORIG} log -1 --format="Factory commit %h (%cd)"
!wget -q -O /kaggle/tmp/test_image.jpg http://images.cocodataset.org/val2017/000000039769.jpg && ls -l /kaggle/tmp/test_image.jpg
""")

md("## 3. Hugging Face Token")
code(r"""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secrets.")
except Exception as e:
    print("HF_TOKEN not available (not required for this public model).", repr(e))
""")

md("## 4. Check Script\nWritten to disk and executed once per variant in a fresh process. Prints a single `RESULT_JSON:` line.")
code(r"""
%%writefile /kaggle/working/factory_fp16_check.py
import sys, os, json, time, traceback, resource
cfg = json.loads(sys.argv[1])
sys.path.insert(0, "/kaggle/tmp/tf440")
if cfg.get("factory_dir"):
    sys.path.insert(0, cfg["factory_dir"])
import torch
import transformers

MODEL = "tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
IMAGE = "/kaggle/tmp/test_image.jpg"
QUERY = "Describe this image in one sentence."
MAX_NEW = 64
out = {"variant": cfg["variant"], "ok": False, "transformers": transformers.__version__, "torch": torch.__version__,
       "python": sys.version.split()[0]}

def gb(x): return round(x / 1e9, 2)
def dtypes(m):
    counts = {}
    for p in m.parameters():
        counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + p.numel()
    return {k: round(v / 1e6, 1) for k, v in counts.items()}   # million parameters per dtype
def devices(m): return sorted({str(p.device) for p in m.parameters()})
def cpu_peak_gb(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)   # ru_maxrss is KB on Linux

try:
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if cfg["variant"] == "hf_reference":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float16).to("cuda:0").eval()
        c = model.config
        tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False, model_max_length=c.tokenizer_model_max_length,
                                            padding_side=c.tokenizer_padding_side)
        torch.cuda.synchronize()
        out["load_s"] = round(time.time() - t0, 1)
        out["cpu_peak_rss_gb"] = cpu_peak_gb()
        out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated(0))
        out["param_dtypes_M"] = dtypes(model)
        out["devices"] = devices(model)
        t1 = time.time()
        text, _ = model.chat(prompt=QUERY, image=IMAGE, tokenizer=tok, max_new_tokens=MAX_NEW)
    else:
        # Same steps as tinyllava/eval/run_tiny_llava.py::eval_model, with timing between them
        import tinyllava.eval.run_tiny_llava as R
        out["factory_dir"] = cfg["factory_dir"]
        R.disable_torch_init()
        model, tok, image_processor, context_len = R.load_pretrained_model(MODEL)
        out["load_s"] = round(time.time() - t0, 1)
        out["cpu_peak_rss_gb"] = cpu_peak_gb()
        out["param_dtypes_M_after_load"] = dtypes(model)
        out["devices_after_load"] = devices(model)
        t1 = time.time()
        model.cuda()
        torch.cuda.synchronize()
        out["to_cuda_s"] = round(time.time() - t1, 1)
        out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated(0))
        out["param_dtypes_M"] = dtypes(model)
        out["devices"] = devices(model)
        model.eval()
        text_processor = R.TextPreprocess(tok, "phi")
        image_processor = R.ImagePreprocess(image_processor, model.config)
        msg = R.Message()
        msg.add_message(R.DEFAULT_IMAGE_TOKEN + "\n" + QUERY)
        input_ids = text_processor(msg.messages, mode="eval")["input_ids"].unsqueeze(0).cuda()
        images = image_processor(R.load_image(IMAGE)).unsqueeze(0).half().cuda()
        stop_str = text_processor.template.separator.apply()[1]
        stopping = R.KeywordsStoppingCriteria([stop_str], tok, input_ids)
        t1 = time.time()
        with torch.inference_mode():
            ids = model.generate(input_ids, images=images, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                                 max_new_tokens=MAX_NEW, use_cache=True, stopping_criteria=[stopping])
        text = tok.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if text.endswith(stop_str):
            text = text[:-len(stop_str)].strip()
    torch.cuda.synchronize()
    out["gen_s"] = round(time.time() - t1, 2)
    out["peak_vram_gb"] = gb(torch.cuda.max_memory_allocated(0))
    out["output"] = text
    out["ok"] = True
except Exception as e:
    out["error"] = repr(e)[:500]
    out["traceback_tail"] = traceback.format_exc()[-1500:]
print("RESULT_JSON:" + json.dumps(out))
""")

md("## 5. Run All Variants")
code(r"""
import subprocess, json, time, os, sys

VARIANTS = [
    {"variant": "factory_fp16",     "factory_dir": "/kaggle/tmp/factory_fp16"},
    {"variant": "hf_reference"},
    {"variant": "factory_original", "factory_dir": "/kaggle/tmp/factory_original"},
]
RESULTS_JSON = "/kaggle/working/cycle1_factory_fp16_check.json"
results = []

for cfg in VARIANTS:
    print(f"=== {cfg['variant']} ===", flush=True)
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "/kaggle/working/factory_fp16_check.py", json.dumps(cfg)],
                           capture_output=True, text=True, timeout=2400, env=os.environ.copy())
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON:")]
        r = json.loads(line[-1][len("RESULT_JSON:"):]) if line else \
            {**cfg, "ok": False, "error": "no result line", "traceback_tail": p.stderr[-1500:]}
    except subprocess.TimeoutExpired:
        r = {**cfg, "ok": False, "error": "timeout"}
    r["total_s"] = round(time.time() - t0, 1)
    results.append(r)
    with open(RESULTS_JSON, "w") as f: json.dump(results, f, indent=2)
    print("  ok" if r["ok"] else f"  FAILED: {r.get('error')}", flush=True)
""")

md("## 6. Results: Acceptance Check")
code(r"""
for r in results:
    print(f"\n[{r['variant']}] ok={r['ok']}  transformers={r.get('transformers')}  torch={r.get('torch')}")
    for k in ("load_s", "to_cuda_s", "cpu_peak_rss_gb", "param_dtypes_M_after_load", "devices_after_load",
              "param_dtypes_M", "devices", "vram_after_load_gb", "peak_vram_gb", "gen_s", "output"):
        if k in r: print(f"  {k}: {r[k]}")
    if not r["ok"]:
        print("  error:", r.get("error")); print("  trace:", (r.get("traceback_tail") or "")[-600:])

R = {r["variant"]: r for r in results}
fix, ref = R.get("factory_fp16", {}), R.get("hf_reference", {})
summary = {"criterion": "patched Factory: all params fp16 after load; peak VRAM within 0.5 GB of HF path; coherent output"}
if fix.get("ok") and ref.get("ok"):
    summary["all_fp16_after_load"] = set(fix["param_dtypes_M_after_load"]) == {"torch.float16"}
    summary["peak_vram_factory_fp16_gb"] = fix["peak_vram_gb"]
    summary["peak_vram_hf_reference_gb"] = ref["peak_vram_gb"]
    summary["peak_vram_diff_gb"] = round(fix["peak_vram_gb"] - ref["peak_vram_gb"], 2)
    summary["vram_within_tolerance"] = summary["peak_vram_diff_gb"] <= 0.5
    summary["same_output_as_hf"] = fix["output"].strip() == ref["output"].strip()
    summary["passed"] = summary["all_fp16_after_load"] and summary["vram_within_tolerance"] and len(fix["output"]) > 0
if R.get("factory_original", {}).get("ok"):
    summary["peak_vram_factory_original_gb"] = R["factory_original"]["peak_vram_gb"]
    summary["load_s_original_vs_fp16"] = [R["factory_original"]["load_s"], fix.get("load_s")]
json.dump({"variants": results, "summary": summary}, open(RESULTS_JSON, "w"), indent=2)
print("\n" + json.dumps(summary, indent=2))
""")

md("""
## Observations

Patched Factory loader: parameter dtype after loading, load time, peak VRAM:

Comparison with the Hugging Face path (VRAM difference, same output text?):

Original Factory loader in the same environment (peak VRAM, load time, CPU RAM):

Acceptance criterion met:
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
name = "cycle1_07_factory_fp16_loading"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-07-factory-fp16-loading", "title": "MSLM Cycle1 07 - Factory fp16 Loading",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir)
