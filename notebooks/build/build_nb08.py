"""Generate Notebook 08 from the repository files (extension package, test script, patches)."""
import json, os, sys

repo = sys.argv[1]
out_dir = os.path.join(repo, "notebooks", "cycle1_08_factory_graft_check")
ext_dir = os.path.join(repo, "harness", "factory_ext")
read = lambda p: open(p, encoding="utf-8").read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 08 — TinyLLaVA Factory Graft Check (Gemma 4, Ministral 3, PaliGemma 2)

**Objective:** verify, with real weights on a T4, that TinyLLaVA Factory can assemble every selected backbone x vision donor graft before the pilot: 3 backbones (Gemma 4 E2B, Ministral 3 3B, Qwen2.5-3B) x 3 donors (Gemma 4 E2B, Ministral 3 3B, PaliGemma 2 3B) = 9 grafts, including the two self-grafts.

**Setup:** TinyLLaVA Factory (commit `6c57c26`) on transformers 5.20.1 with three repository patches: fp16 loading (Notebook 07), a transformers 5.x import fix, and the `mslm_factory_ext` package (runtime patches, harvested Gemma 4 / Ministral 3 decoders, harvested Gemma 4 / Pixtral / SigLIP vision towers, LLaVA-style templates). Donor components are harvested from the full VLM checkpoints; the Gemma 4 audio tower and all donor projectors are discarded. Every donor delivers 256 visual tokens per image; the connector is a fresh, untrained `mlp2x_gelu`.

**Checks per graft (fp16, GPU 0):**
1. Harvest and assembly with no parameters left on the meta device
2. Label masking: only the answer and EOS of a training conversation are supervised
3. Forward loss on a padded batch of two is finite; backward reaches the connector only (frozen encoder and LM)
4. Greedy generation with an image runs (text is meaningless with an untrained connector)
5. Text-only answer to "What is the capital of France?" contains "Paris" (harvested decoder is the pretrained LM)
6. Gemma 4 backbone: per-layer-embedding path from inputs_embeds equals the input_ids path

**Acceptance criterion:** all 9 grafts pass all checks; peak VRAM recorded per graft.

**Procedure:** quick check on one graft (Ministral 3 self-graft), then all 9 grafts, each in a fresh subprocess. PaliGemma 2 is gated: grafts using it require the `HF_TOKEN` secret and are reported as skipped without it.

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On · Secret `HF_TOKEN` attached.

**Persistence:** `/kaggle/working/cycle1_factory_graft_check.json`, updated after every graft.
""")

md("## 1. Environment Setup")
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
p = torch.cuda.get_device_properties(0)
print(f"GPU0: {p.name}, {p.total_memory/1e9:.1f} GB, sm_{p.major}{p.minor}")
!free -g | head -2
!df -h /root | tail -1
""")

md("## 2. TinyLLaVA Factory with Repository Patches")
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

md("## 3. Hugging Face Token")
code(r"""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secrets.")
except Exception as e:
    print("HF_TOKEN not available; PaliGemma 2 grafts will be skipped.", repr(e))
""")

md("## 4. Extension Package and Test Script\nWritten from the repository (`harness/factory_ext/`).")
os.makedirs(out_dir, exist_ok=True)
pkg = os.path.join(ext_dir, "mslm_factory_ext")
code("!mkdir -p /kaggle/working/factory_ext/mslm_factory_ext")
for f in ["__init__.py", "patches.py", "harvest.py", "llm.py", "vision.py", "templates.py"]:
    code(f"%%writefile /kaggle/working/factory_ext/mslm_factory_ext/{f}\n" + read(os.path.join(pkg, f)))
code("%%writefile /kaggle/working/factory_ext/test_grafts.py\n" + read(os.path.join(ext_dir, "test_grafts.py")))

md("## 5. Graft Runner\nEach graft runs in a fresh process for a clean peak-VRAM measurement.")
code(r"""
import subprocess, json, time, os, sys

RESULTS_JSON = "/kaggle/working/cycle1_factory_graft_check.json"
results = []

def run_pair(pair, timeout=3600):
    out = f"/kaggle/tmp/graft_{pair.replace(':', '_')}.json"
    if "paligemma" in pair and not os.environ.get("HF_TOKEN"):
        return {"pair": pair, "ok": False, "skipped": "HF_TOKEN not attached (PaliGemma 2 is gated)"}
    t0 = time.time()
    p = subprocess.run([sys.executable, "/kaggle/working/factory_ext/test_grafts.py", FACTORY, "--dtype", "float16",
                        "--device", "cuda", "--pairs", pair, "--out", out],
                       capture_output=True, text=True, timeout=timeout, env=os.environ.copy())
    if os.path.exists(out):
        r = json.load(open(out))["results"][0]
    else:
        r = {"ok": False, "error": "no result file", "stderr_tail": p.stderr[-2000:]}
    r["pair"], r["wall_s"] = pair, round(time.time() - t0, 1)
    return r

def report(r):
    keys = ("llm", "vision_tower", "vision_hidden_size", "image_tokens", "params_M", "supervised_text", "loss",
            "grad_modules", "text_answer", "ple_max_abs_diff", "peak_vram_gb", "wall_s", "skipped", "error")
    print(f"[{r['pair']}] ok={r['ok']}")
    for k in keys:
        if k in r: print(f"  {k}: {r[k]}")
    if not r["ok"] and r.get("traceback_tail"): print(r["traceback_tail"][-1500:])
    if not r["ok"] and r.get("stderr_tail"): print(r["stderr_tail"][-1500:])
""")

md("## 6. Quick Check: Ministral 3 Self-Graft")
code(r"""
r = run_pair("ministral-3:ministral-3")
report(r)
""")

md("## 7. All Nine Grafts")
code(r"""
PAIRS = [f"{b}:{d}" for b in ("ministral-3", "qwen2", "gemma-4") for d in ("ministral-3", "gemma-4", "paligemma")]
t_all = time.time()
for pair in PAIRS:
    r = run_pair(pair)
    results.append(r)
    json.dump({"transformers": transformers.__version__, "torch": torch.__version__, "results": results},
              open(RESULTS_JSON, "w"), indent=2)
    report(r)
print(f"total {round((time.time() - t_all) / 60, 1)} min")
""")

md("## 8. Results")
code(r"""
rows = []
for r in results:
    b, d = r["pair"].split(":")
    rows.append(f"{b:12s} {d:12s} {'PASS' if r['ok'] else ('SKIP' if r.get('skipped') else 'FAIL'):5s} "
                f"vram={r.get('peak_vram_gb', '-')!s:6s} tokens={r.get('image_tokens', '-')!s:4s} "
                f"loss={r.get('loss', '-')!s:8s} answer={r.get('text_answer', '')[:40]!r}")
print("\n".join(rows))
summary = {"passed": sum(r["ok"] for r in results), "skipped": sum(bool(r.get("skipped")) for r in results),
           "total": len(results), "factory_commit": "6c57c26", "transformers": transformers.__version__,
           "torch": torch.__version__, "python": sys.version.split()[0]}
summary["all_passed"] = summary["passed"] == summary["total"]
json.dump({**summary, "results": results}, open(RESULTS_JSON, "w"), indent=2)
print(json.dumps(summary, indent=2))
""")

md("""
## Observations

Grafts passing all checks (out of 9):

Peak VRAM per backbone (fp16, untrained connector) and headroom for Stage 2 training on 15.6 GB:

Harvested decoders answer the text check correctly:

Issues found:
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
name = "cycle1_08_factory_graft_check"
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-08-factory-graft-check", "title": "MSLM Cycle1 08 - Factory Graft Check",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
