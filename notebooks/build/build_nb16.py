"""Generate Notebook 16 (live demonstration of the grafted model) from Notebook 12 and the repository files."""
import json, os, sys

repo = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
name = "cycle1_16_demo"
out_dir = os.path.join(repo, "notebooks", name)
read = lambda p: open(p, encoding="utf-8").read()
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
nb12 = json.load(open(os.path.join(repo, "notebooks", "cycle1_12_pilot_alignment", "cycle1_12_pilot_alignment.ipynb"), encoding="utf-8"))
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Cycle 1 · Notebook 16 — Demonstration of the Grafted Model

**Objective:** show the grafted model working: the **vision tower of PaliGemma 2 (SigLIP)** and the **language model Ministral 3 3B**, two separately released models, joined by the MLP projector trained in the Cycle 1 pilot (variant A, Notebook 12). Nothing is trained here.

**What to expect:** after Stage 2 only the projector has been trained, on 20,000 image–caption pairs. The model can **describe an image** and answer **short questions** (e.g. "Is there a dog in the image?"). It has not yet had visual instruction tuning (Stage 3), so long free-form answers are not expected yet.

**Using it during the presentation**
1. Open this notebook in the Kaggle editor; Accelerator GPU T4 x2, Internet On, Secret `HF_TOKEN` attached.
2. About 10 minutes before presenting: **Run All** (setup and model loading take about 5–8 minutes).
3. Section 7 shows prepared examples; in Section 8 change the image link and question and run the cell (about 1 s per answer). Section 9 has an upload box for your own photo.

**Inputs:** the trained projectors from Notebook 12 (variants A and C) and Notebook 14 (variant B), attached as notebook inputs.
""")

for c in nb12["cells"][1:]:
    s = src(c)
    if s.startswith("## 5."):
        break
    if s.startswith("%%writefile /kaggle/working/harness/"):
        rel = s.split("\n", 1)[0].split("/kaggle/working/harness/")[1].strip()
        if rel in ("pilot_align.py", "pope_eval.py"):
            continue
        s = f"%%writefile /kaggle/working/harness/{rel}\n" + read(os.path.join(repo, "harness", rel))
    if s.startswith("## 4."):
        s = "## 4. Extension Package and Demo Module\nWritten from the repository (`harness/factory_ext/`, `harness/demo.py`)."
    (md if c["cell_type"] == "markdown" else code)(s)
code("%%writefile /kaggle/working/harness/demo.py\n" + read(os.path.join(repo, "harness", "demo.py")))

md("## 5. Load the Grafted Model\nVariant A by default. Add `\"C\"` to `LOAD` to compare the runner-up backbone (Qwen2.5-3B) on the second GPU.")
code(r"""
import glob, sys, time
sys.path.insert(0, "/kaggle/working/harness")
from demo import Graft, VARIANTS
LOAD = ["A"]                     # e.g. ["A", "C"]: one variant per GPU
NAMES = {"A": "SigLIP (PaliGemma 2) + Ministral 3 3B", "B": "Gemma 4 vision + Ministral 3 3B", "C": "SigLIP (PaliGemma 2) + Qwen2.5-3B"}
G = {}
for i, tag in enumerate(LOAD):
    found = glob.glob(f"/kaggle/input/**/pilot/{tag}/connector.pt", recursive=True)
    assert found, f"projector of variant {tag} not found: attach the outputs of Notebooks 12 and 14 as inputs"
    backbone, donor = VARIANTS[tag]
    G[tag] = Graft(FACTORY, backbone, donor, found[0], device=f"cuda:{i % torch.cuda.device_count()}")
    print(f"variant {tag} ({NAMES[tag]}) loaded in {G[tag].load_s} s from {found[0]}")
print(f"GPU memory in use: {torch.cuda.memory_allocated(0) / 1e9:.1f} GB on GPU0")
""")

md("## 6. Display Helper")
code(r"""
from IPython.display import display, HTML
def show(image, question=None, variants=None):
    img = Graft.load_image(image)
    thumb = img.copy(); thumb.thumbnail((448, 448))
    display(thumb)
    rows = []
    for tag in variants or LOAD:
        g = G[tag]
        rows.append(f"<tr><td><b>{tag}</b></td><td>Caption</td><td>{g.caption(img)}</td><td>{g.last_s} s</td></tr>")
        if question:
            rows.append(f"<tr><td><b>{tag}</b></td><td>{question}</td><td><b>{g.ask(img, question)}</b></td><td>{g.last_s} s</td></tr>")
    display(HTML("<table><tr><th>Variant</th><th>Prompt</th><th>Model output</th><th>Time</th></tr>" + "".join(rows) + "</table>"))
""")

md("## 7. Prepared Examples\nCOCO val2014 images with POPE questions (ground truth shown): one object that is present and one that is not.")
code(r"""
import json, urllib.request, random
urllib.request.urlretrieve("https://github.com/AoiDragon/POPE/raw/e3e39262c85a6a83f26cf5094022a782cb0df58d/output/coco/coco_pope_adversarial.json",
                           "/kaggle/tmp/pope_adv.json")
rows = [json.loads(l) for l in open("/kaggle/tmp/pope_adv.json")]
by_img = {}
for r in rows:
    by_img.setdefault(r["image"], {}).setdefault(r["label"], r["text"])
picked = [k for k, v in by_img.items() if "yes" in v and "no" in v][:4]
for f in picked:
    url = f"http://images.cocodataset.org/val2014/{f}"
    img = Graft.load_image(url)
    print("=" * 100); print(f)
    show(img)
    for label in ("yes", "no"):
        q = by_img[f][label]
        print(f"  Q: {q}  | ground truth: {label} | " + " | ".join(f"{t}: {G[t].ask(img, q)}" for t in LOAD))
""")

md("## 8. Live: Any Image Link and Question\nPaste an image URL (or a file path) and a question, then run the cell.")
code(r"""
IMAGE = f"http://images.cocodataset.org/val2014/{picked[-1]}"      # replace with any image link
QUESTION = "Is there a dog in the image?"
show(IMAGE, QUESTION)
""")

md("## 9. Live: Upload a Photo\nInteractive session only: choose a photo, type a question, press **Ask**.")
code(r"""
import io, ipywidgets as W
from PIL import Image
up = W.FileUpload(accept="image/*", multiple=False)
qbox = W.Text(value="Is there a person in the image?", description="Question", layout=W.Layout(width="60%"))
btn, out = W.Button(description="Ask", button_style="primary"), W.Output()
def on_ask(_):
    out.clear_output()
    val = up.value
    if not val:
        with out: print("Choose a photo first."); return
    item = val[0] if isinstance(val, (list, tuple)) else next(iter(val.values()))     # ipywidgets 8 / 7
    img = Image.open(io.BytesIO(bytes(item["content"]))).convert("RGB")
    with out: show(img, qbox.value.strip() or None)
btn.on_click(on_ask)
display(W.VBox([up, qbox, btn, out]))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
os.makedirs(out_dir, exist_ok=True)
json.dump(nb, open(os.path.join(out_dir, name + ".ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "muhammadharissaeed/mslm-cycle1-16-demo", "title": "MSLM Cycle1 16 - Demo",
        "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
        "dataset_sources": [], "kernel_sources": ["muhammadharissaeed/mslm-cycle1-12-pilot-alignment",
                                                  "muhammadharissaeed/mslm-cycle1-14-pilot-variant-b"],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
print("written", out_dir, len(cells), "cells")
