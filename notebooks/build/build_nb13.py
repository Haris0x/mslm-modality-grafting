"""Generate Notebook 13 (pilot generation check, evaluation only) from Notebook 12 and the repository files."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_13_pilot_generation_check"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
nb12 = json.load(open(os.path.join(repo, "notebooks", "cycle1_12_pilot_alignment", "cycle1_12_pilot_alignment.ipynb"), encoding="utf-8"))
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 13 — Pilot Generation Check

**Objective:** repeat the post-training evaluation of the pilot (Notebook 12) with the trained projectors, after a correction to the caption test.

**Background:** in Notebook 12 variant C (SigLIP + Qwen2.5-3B) returned the same word for every held-out caption. Cause: the caption prompt is the image placeholder alone; the Qwen tokenizer adds no BOS token, so the prompt is one token long, and TinyLLaVA Factory skips image processing for one-token inputs (its cached-decoding shortcut). The captions of variant C were therefore generated without the image. Training and the POPE subset were not affected (longer inputs). `harness/pilot_align.py` now embeds the image directly in this case.

**Setup:** as Notebook 12; no training. The projectors `pilot/A/connector.pt` and `pilot/C/connector.pt` are read from the output of Notebook 12 (attached as input). Same held-out pairs (subset seed 1234) and the same POPE subset (100 questions per split).

**Acceptance criterion:** held-out captions of variant C refer to image content; results of variant A are unchanged from Notebook 12.

**Runtime configuration:** Accelerator GPU T4 x2 · Internet On · Secret `HF_TOKEN` attached · Input: notebook `mslm-cycle1-12-pilot-alignment`.

**Persistence:** `/kaggle/working/cycle1_pilot_generation_check.json`.
""")

# sections 1-5 of Notebook 12 (token, environment, Factory, repository files, data), with current repository files
for c in nb12["cells"][1:]:
    s = src(c)
    if s.startswith("## 6."):
        break
    if c["cell_type"] == "markdown":
        md(s)
    elif s.startswith("%%writefile /kaggle/working/harness/"):
        rel = s.split("\n", 1)[0].split("/kaggle/working/harness/")[1].strip()
        code(f"%%writefile /kaggle/working/harness/{rel}\n" + read(os.path.join(repo, "harness", rel)))
    else:
        code(s)

md("## 6. Evaluation with the Trained Projectors\nOne process per variant and GPU; training is skipped (`--connector`).")
code(r"""
import glob, subprocess
VARIANTS = {"A": {"backbone": "ministral-3", "donor": "paligemma", "gpu": 0},
            "C": {"backbone": "qwen2", "donor": "paligemma", "gpu": 1}}
found = {t: glob.glob(f"/kaggle/input/**/pilot/{t}/connector.pt", recursive=True) for t in VARIANTS}
print(found)
assert all(found.values()), "attach the output of notebook mslm-cycle1-12-pilot-alignment as input"

procs = {}
for tag, v in VARIANTS.items():
    out = f"/kaggle/working/check/{tag}"; os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "/kaggle/working/harness/pilot_align.py", FACTORY, "--backbone", v["backbone"], "--donor", v["donor"],
           "--data-json", DATA_JSON, "--images-zip", IMAGES_ZIP, "--out", out, "--batch-size", "4", "--n-train", "20000",
           "--connector", found[tag][0], "--pope-data", "/kaggle/working/pope", "--pope-images", "/kaggle/tmp/val2014",
           "--pope-per-split", str(POPE_PER_SPLIT)]
    log = open(f"{out}/run.log", "w")
    procs[tag] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(v["gpu"]))), log)
    t = time.time()
    while time.time() - t < 1800 and procs[tag][0].poll() is None and "loaded " not in open(f"{out}/run.log").read():
        time.sleep(5)
results = {}
for tag, (p, log) in procs.items():
    p.wait(); log.close()
    text = open(f"/kaggle/working/check/{tag}/run.log").read()
    line = [l for l in text.splitlines() if l.startswith("RESULT_JSON:")]
    results[tag] = json.loads(line[-1][len("RESULT_JSON:"):]) if line else {"error": text[-2500:]}
!rm -f /kaggle/working/check/*/connector.pt /kaggle/working/check/*/subset_indices.json
""")

md("## 7. Results")
code(r"""
for tag, r in results.items():
    if "error" in r:
        print(tag, "FAILED:", r["error"][-2000:]); continue
    print(f"\nVariant {tag}: {r['backbone']} + {r['donor']} | image tokens {r['image_tokens']}")
    p = r.get("pope_subset", {})
    print(f"  POPE subset avg F1 {p.get('avg_f1')} | yes ratio {[p['splits'][s]['yes_ratio'] for s in p.get('splits', {})]} | answers {p.get('sample_answers')}")
    for s in r["caption_samples"]:
        print(f"    ref: {s['reference'][:90]}\n    gen: {s['generated'][:90]}")
json.dump({"source": "connectors trained in Notebook 12", "variants": results}, open("/kaggle/working/cycle1_pilot_generation_check.json", "w"), indent=2)
assert all("error" not in r for r in results.values())
distinct = len({s["generated"] for s in results["C"]["caption_samples"]})
print("\ndistinct captions for variant C:", distinct, "of", len(results["C"]["caption_samples"]))
assert distinct > 1, "variant C still returns one caption for every image"
""")

md("""
## Observations

Held-out captions of variant C after the correction:

Variant A compared with Notebook 12 (expected unchanged):

POPE subset for variant C (answer balance before Stage 3):
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-13-pilot-generation-check", "title": "MSLM Cycle1 13 - Pilot Generation Check",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": ["muhammadharissaeed/mslm-cycle1-12-pilot-alignment"],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
