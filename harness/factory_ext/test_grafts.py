"""Graft smoke test: every backbone x donor pair through the TinyLLaVA Factory with mslm_factory_ext.

Checks per pair: harvest + assembly, label masking of a training conversation (only the answer and EOS
are supervised), forward loss on a padded batch of two, backward reaches the connector only, greedy
generation with an image, and (Gemma 4 backbone) per-layer-embedding path equivalence.

Usage:
    python test_grafts.py <factory_dir> [--models tiny_dir] [--dtype float32|float16] [--device cpu|cuda]
           [--pairs backbone:donor,...] [--out results.json]
With --models, backbone/donor names are resolved inside that directory (tiny local checkpoints);
otherwise the Hugging Face repo ids from mslm_factory_ext are used.
"""
import argparse, json, os, sys, time, traceback

p = argparse.ArgumentParser()
p.add_argument("factory_dir")
p.add_argument("--models", default=None)
p.add_argument("--dtype", default="float32")
p.add_argument("--device", default="cpu")
p.add_argument("--pairs", default=None)
p.add_argument("--out", default=None)
a = p.parse_args()
sys.path.insert(0, a.factory_dir)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image
import transformers
from tinyllava.model import TinyLlavaConfig, TinyLlavaForConditionalGeneration
from tinyllava.data import TextPreprocess, ImagePreprocess
from tinyllava.utils.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
import mslm_factory_ext as ext

DTYPE = getattr(torch, a.dtype)
TINY = {"google/gemma-4-E2B-it": "tiny-gemma-4-e2b", "mistralai/Ministral-3-3B-Instruct-2512-BF16": "tiny-ministral-3-3b",
        "google/paligemma2-3b-pt-224": "tiny-paligemma2-224", "Qwen/Qwen2.5-3B": "tiny-qwen2.5-3b"}
BACKBONES = ["google/gemma-4-E2B-it", "mistralai/Ministral-3-3B-Instruct-2512-BF16", "Qwen/Qwen2.5-3B"]
path = lambda repo: os.path.join(a.models, TINY[repo]) if a.models else repo
ANSWER = "Two cats are sleeping on a pink blanket."
CONV = [{"from": "human", "value": "<image>\nWhat is in the picture?"}, {"from": "gpt", "value": ANSWER}]
CONV2 = [{"from": "human", "value": "<image>\nDescribe the image briefly, please."}, {"from": "gpt", "value": "Cats."}]

if a.pairs:
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",")]
    find = lambda k: next(r for r in TINY if k.lower() in r.lower())
    pairs = [(find(b), find(d)) for b, d in pairs]
else:
    pairs = [(b, d) for b in BACKBONES for d in ext.DONORS]

image = Image.new("RGB", (640, 480), (200, 120, 160))
results = []
for backbone, donor in pairs:
    r = {"backbone": backbone, "donor": donor, "ok": False}
    model = None
    t0 = time.time()
    try:
        if DTYPE == torch.float16 and a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cfg = TinyLlavaConfig(llm_model_name_or_path=path(backbone), vision_model_name_or_path=path(donor),
                              connector_type="mlp2x_gelu", image_aspect_ratio="pad", tokenizer_use_fast=True)
        model = TinyLlavaForConditionalGeneration(cfg)
        model.load_llm(model_name_or_path=path(backbone), torch_dtype=DTYPE)
        model.load_vision_tower(model_name_or_path=path(donor))
        model.load_connector()
        ext.release()
        model.to(device=a.device, dtype=DTYPE)
        model.eval()
        r["load_s"] = round(time.time() - t0, 1)
        r["llm"] = type(model.language_model).__name__
        r["vision_tower"] = type(model.vision_tower._vision_tower).__name__
        r["vision_hidden_size"] = cfg.vision_hidden_size
        r["params_M"] = {k: round(sum(x.numel() for x in getattr(model, k).parameters()) / 1e6, 1)
                         for k in ("language_model", "vision_tower", "connector")}
        meta = [n for n, x in model.named_parameters() if x.is_meta]
        assert not meta, f"parameters left on meta device: {meta[:3]}"
        tok = model.tokenizer

        # label masking: only the answer + EOS are supervised
        tp = TextPreprocess(tok, ext.BACKBONES[backbone])
        enc = tp(CONV, mode="train")
        ids, labels = enc["input_ids"], enc["labels"]
        sup = labels[labels != IGNORE_INDEX]
        r["supervised_text"] = tok.decode(sup)
        r["labels_ok"] = r["supervised_text"].replace(" ", "").startswith(ANSWER.replace(" ", "")) and len(sup) > 0
        r["image_token_count"] = int((ids == IMAGE_TOKEN_INDEX).sum())

        ip = ImagePreprocess(model.vision_tower._image_processor, cfg)
        img = ip(image)
        r["pixel_values_shape"] = list(img.shape)
        with torch.no_grad():
            feats = model.encode_images(img[None].to(a.device))
        r["image_tokens"] = feats.shape[1]

        # padded batch of two -> loss, gradients only on the connector
        enc2 = tp(CONV2, mode="train")
        L = max(len(ids), len(enc2["input_ids"]))
        pad = lambda t, v: torch.cat([t, torch.full((L - len(t),), v, dtype=t.dtype)])
        batch_ids = torch.stack([pad(ids, tok.pad_token_id), pad(enc2["input_ids"], tok.pad_token_id)]).to(a.device)
        batch_labels = torch.stack([pad(labels, IGNORE_INDEX), pad(enc2["labels"], IGNORE_INDEX)]).to(a.device)
        mask = batch_ids.ne(tok.pad_token_id)
        mask[0, :len(ids)] = True
        mask[1, :len(enc2["input_ids"])] = True
        images = torch.stack([img, img]).to(a.device)
        model.requires_grad_(False)
        model.connector.requires_grad_(True)
        out = model(input_ids=batch_ids, attention_mask=mask, labels=batch_labels, images=images)
        out.loss.backward()
        r["loss"] = round(out.loss.item(), 4)
        r["loss_finite"] = bool(torch.isfinite(out.loss))
        grads = {n.split(".")[0] for n, x in model.named_parameters() if x.grad is not None}
        r["grad_modules"] = sorted(grads)
        model.zero_grad(set_to_none=True)

        # greedy generation with an image (untrained connector: text content is meaningless)
        q = tp([{"from": "human", "value": "<image>\nWhat is in the picture?"}, {"from": "gpt", "value": None}], mode="eval")
        with torch.no_grad():
            gen = model.generate(q["input_ids"][None].to(a.device), images=img[None].to(a.device), do_sample=False,
                                 max_new_tokens=8, pad_token_id=tok.pad_token_id)
        r["generated_tokens"] = int(gen.shape[1])

        if getattr(model.language_model, "wants_ple_ids", False):
            # Gemma 4 PLE: inputs_embeds + stored ids must equal the input_ids path
            t_ids = tok("The cat sat on the mat.", return_tensors="pt").input_ids.to(a.device)
            with torch.no_grad():
                ref = model.language_model(input_ids=t_ids).logits
                model.language_model._ple_input_ids = t_ids
                emb = model.language_model.get_input_embeddings()(t_ids)
                alt = model.language_model(inputs_embeds=emb).logits
            r["ple_max_abs_diff"] = float((ref - alt).abs().max())
            r["ple_ok"] = r["ple_max_abs_diff"] < 1e-3 if DTYPE == torch.float32 else r["ple_max_abs_diff"] < 5e-2

        if not a.models:
            # harvested decoder must still be the pretrained LM: text-only answer through the Factory path
            t_ids = tok("Question: What is the capital of France?\nAnswer:", return_tensors="pt").input_ids.to(a.device)
            with torch.no_grad():
                gen = model.generate(t_ids, do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id)
            r["text_answer"] = tok.decode(gen[0], skip_special_tokens=True).strip()
            r["text_ok"] = "paris" in r["text_answer"].lower()

        if a.device == "cuda":
            r["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        r["ok"] = (r["labels_ok"] and r["loss_finite"] and r["grad_modules"] == ["connector"]
                   and r.get("ple_ok", True) and r.get("text_ok", True))
    except Exception as e:
        r["error"] = repr(e)[:400]
        r["traceback_tail"] = traceback.format_exc()[-2000:]
    r["total_s"] = round(time.time() - t0, 1)
    results.append(r)
    print(json.dumps({k: v for k, v in r.items() if k != "traceback_tail"}), flush=True)
    if not r["ok"] and "traceback_tail" in r:
        print(r["traceback_tail"], flush=True)
    del model
    ext.release()

summary = {"transformers": transformers.__version__, "torch": torch.__version__, "dtype": a.dtype,
           "passed": sum(r["ok"] for r in results), "total": len(results), "results": results}
if a.out:
    json.dump(summary, open(a.out, "w"), indent=2)
print(f"PASSED {summary['passed']}/{summary['total']}")
