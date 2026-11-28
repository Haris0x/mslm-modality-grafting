"""Stage 2 projector alignment for one graft (pilot and full runs).

Trains only the fresh two-layer MLP connector on image-caption pairs with the vision tower and language
backbone frozen in fp16 (fp16 autocast + GradScaler; the connector is kept in fp32). Model assembly, the
'pretrain' prompt template and image preprocessing come from TinyLLaVA Factory + mslm_factory_ext; the
training loop is a plain PyTorch loop so that runs are resumable within Kaggle session limits.

Usage:
    python pilot_align.py <factory_dir> --backbone KEY --donor KEY --data-json J --images-zip Z --out DIR
        [--n-train N] [--batch-size B] [--lr LR] [--max-steps S] [--seed S] [--pope-data DIR --pope-images DIR]
Keys are substrings of the model ids in mslm_factory_ext (e.g. ministral-3, qwen2, paligemma, gemma-4).
Outputs in DIR: train_log.jsonl, ckpt.pt (resume), connector.pt, subset_indices.json, summary.json.
"""
import argparse, io, json, math, os, random, sys, time, zipfile

p = argparse.ArgumentParser()
p.add_argument("factory_dir")
p.add_argument("--backbone", required=True)
p.add_argument("--donor", required=True)
p.add_argument("--data-json", required=True)
p.add_argument("--images-zip", required=True)
p.add_argument("--out", required=True)
p.add_argument("--models", default=None, help="directory of tiny local checkpoints (tests)")
p.add_argument("--n-train", type=int, default=20000)
p.add_argument("--n-heldout", type=int, default=8, help="held-out pairs for caption samples")
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup-ratio", type=float, default=0.03)
p.add_argument("--max-steps", type=int, default=0, help="stop early (trial run); 0 = one epoch")
p.add_argument("--max-text-tokens", type=int, default=96)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--subset-seed", type=int, default=1234, help="same subset for every variant and seed")
p.add_argument("--device", default="cuda")
p.add_argument("--workers", type=int, default=2)
p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing in the language model (larger batch)")
p.add_argument("--log-every", type=int, default=10)
p.add_argument("--save-every", type=int, default=250)
p.add_argument("--connector", default=None, help="trained connector.pt: skip training, run the evaluation only")
p.add_argument("--pope-data", default=None)
p.add_argument("--pope-images", default=None)
p.add_argument("--pope-per-split", type=int, default=100)
a = p.parse_args()
sys.path.insert(0, a.factory_dir)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_ext"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import transformers
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tinyllava.model import TinyLlavaConfig, TinyLlavaForConditionalGeneration
from tinyllava.data import TextPreprocess, ImagePreprocess
from tinyllava.utils.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
import mslm_factory_ext as ext

TINY = {"google/gemma-4-E2B-it": "tiny-gemma-4-e2b", "mistralai/Ministral-3-3B-Instruct-2512-BF16": "tiny-ministral-3-3b",
        "google/paligemma2-3b-pt-224": "tiny-paligemma2-224", "Qwen/Qwen2.5-3B": "tiny-qwen2.5-3b"}
find = lambda key: next(r for r in TINY if key.lower() in r.lower())
path = lambda repo: os.path.join(a.models, TINY[repo]) if a.models else repo
backbone, donor = find(a.backbone), find(a.donor)
CUDA = a.device.startswith("cuda")
DTYPE = torch.float16 if CUDA else torch.float32
os.makedirs(a.out, exist_ok=True)
log_path, ckpt_path = os.path.join(a.out, "train_log.jsonl"), os.path.join(a.out, "ckpt.pt")


def seed_all(s):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---- data: fixed-seed subset of the caption corpus (identical for every variant) ----
records = json.load(open(a.data_json, encoding="utf-8"))
order = list(range(len(records)))
random.Random(a.subset_seed).shuffle(order)
train_idx, held_idx = sorted(order[:a.n_train]), sorted(order[a.n_train:a.n_train + a.n_heldout])
json.dump({"subset_seed": a.subset_seed, "n_corpus": len(records), "train": train_idx, "heldout": held_idx},
          open(os.path.join(a.out, "subset_indices.json"), "w"))

# ---- model: frozen fp16 donors, trainable fp32 connector ----
seed_all(a.seed)
t0 = time.time()
cfg = TinyLlavaConfig(llm_model_name_or_path=path(backbone), vision_model_name_or_path=path(donor),
                      connector_type="mlp2x_gelu", image_aspect_ratio="pad", tokenizer_use_fast=True)
model = TinyLlavaForConditionalGeneration(cfg)
model.load_llm(model_name_or_path=path(backbone), torch_dtype=DTYPE)
model.load_vision_tower(model_name_or_path=path(donor))
model.load_connector()
ext.release()
model.to(device=a.device, dtype=DTYPE)
model.connector.float()
model.requires_grad_(False)
model.connector.requires_grad_(True)
model.eval()   # frozen parts stay in eval mode; the connector has no dropout or normalisation
if a.grad_ckpt:
    # Recompute decoder activations in the backward pass instead of storing them. transformers only checkpoints
    # in training mode; the decoders have no dropout (attention_dropout 0), so train mode changes nothing else
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.language_model.train()
load_s = round(time.time() - t0, 1)
tok = model.tokenizer
params = [x for x in model.connector.parameters() if x.requires_grad]
n_params = {k: round(sum(x.numel() for x in getattr(model, k).parameters()) / 1e6, 1)
            for k in ("language_model", "vision_tower", "connector")}
print(f"loaded {backbone} + {donor} in {load_s}s | params M {n_params}", flush=True)


class Captions(Dataset):
    def __init__(self, idx):
        self.idx, self.zip = idx, None
        self.text = TextPreprocess(tok, "pretrain")
        self.image = ImagePreprocess(model.vision_tower._image_processor, cfg)

    def __len__(self):
        return len(self.idx)

    def load_image(self, name):
        if self.zip is None:            # one handle per DataLoader worker
            self.zip = zipfile.ZipFile(a.images_zip)
        return Image.open(io.BytesIO(self.zip.read(name))).convert("RGB")

    def __getitem__(self, i):
        r = records[self.idx[i]]
        enc = self.text(r["conversations"], mode="train")
        ids, labels = enc["input_ids"][:a.max_text_tokens], enc["labels"][:a.max_text_tokens]
        return ids, labels, self.image(self.load_image(r["image"]))


def collate(batch):
    L = max(len(b[0]) for b in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), L), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.bool)
    for i, (x, y, _) in enumerate(batch):
        ids[i, :len(x)], labels[i, :len(y)], mask[i, :len(x)] = x, y, True
    return ids, labels, mask, torch.stack([b[2] for b in batch])


train = Captions(train_idx)
g = torch.Generator(); g.manual_seed(a.seed)
loader = DataLoader(train, batch_size=a.batch_size, shuffle=True, generator=g, collate_fn=collate,
                    num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
total = len(loader) if not a.max_steps else min(a.max_steps, len(loader))
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
warm = max(1, int(a.warmup_ratio * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
scaler = torch.amp.GradScaler("cuda", enabled=CUDA)

step, elapsed_before, losses = 0, 0.0, []
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu")
    model.connector.load_state_dict(ck["connector"]); opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    step, elapsed_before, losses = ck["step"], ck["elapsed_s"], ck["losses"]
    print(f"resumed from step {step}", flush=True)
if a.connector:
    model.connector.load_state_dict(torch.load(a.connector, map_location="cpu"))
    total = 0
    print(f"evaluation only, connector from {a.connector}", flush=True)


def save_ckpt(elapsed):
    torch.save({"connector": model.connector.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "step": step, "elapsed_s": elapsed, "losses": losses}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)


# ---- training ----
if CUDA:
    torch.cuda.reset_peak_memory_stats()
t_start, non_finite, skip = time.time(), 0, step      # a resumed epoch skips the batches already seen
it = iter(loader)
for _ in range(skip):
    next(it)
while step < total:
    ids, labels, mask, images = next(it)
    ids, labels, mask, images = ids.to(a.device), labels.to(a.device), mask.to(a.device), images.to(a.device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
        loss = model(input_ids=ids, attention_mask=mask, labels=labels, images=images, use_cache=False).loss
    if not torch.isfinite(loss):
        non_finite += 1
        opt.zero_grad(set_to_none=True)
        assert non_finite <= 20, "too many non-finite losses"
        continue
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
    step += 1
    losses.append(round(loss.item(), 4))
    elapsed = elapsed_before + time.time() - t_start
    if step % a.log_every == 0 or step == total:
        rec = {"step": step, "total": total, "loss": round(sum(losses[-a.log_every:]) / len(losses[-a.log_every:]), 4),
               "lr": sched.get_last_lr()[0], "elapsed_s": round(elapsed, 1),
               "s_per_step": round((time.time() - t_start) / (step - skip), 3),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if CUDA else None}
        open(log_path, "a").write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    if step % a.save_every == 0 or step == total:
        save_ckpt(elapsed)
train_s = elapsed_before + time.time() - t_start
torch.save(model.connector.state_dict(), os.path.join(a.out, "connector.pt"))
k = max(1, min(50, len(losses) // 4))
summary = {"backbone": backbone, "donor": donor, "stage": "2 (projector alignment)", "n_train": len(train_idx),
           "batch_size": a.batch_size, "lr": a.lr, "steps": step, "seed": a.seed, "subset_seed": a.subset_seed,
           "loss_first": round(sum(losses[:k]) / k, 4) if losses else None,
           "loss_last": round(sum(losses[-k:]) / k, 4) if losses else None, "loss_window": k, "eval_only": bool(a.connector),
           "non_finite_losses": non_finite, "train_min": round(train_s / 60, 1),
           "s_per_step": round(train_s / max(1, step), 3), "samples_per_s": round(step * a.batch_size / max(train_s, 1e-9), 2),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if CUDA else None,
           "load_s": load_s, "params_M": n_params, "image_tokens": None,
           "precision": "fp16 autocast + GradScaler, connector fp32", "grad_ckpt": a.grad_ckpt,
           "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__}


# ---- evaluation: caption samples on held-out pairs, small POPE subset ----
model.eval()
def generate(input_ids, image, n):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
        if len(input_ids) == 1:
            # The Factory skips image processing for one-token inputs (its cached-decoding shortcut). A
            # tokenizer without BOS (Qwen) gives exactly that for the caption prompt, so embed directly
            emb = model.encode_images(image[None].to(a.device)).to(model.language_model.dtype)
            out = model.language_model.generate(inputs_embeds=emb, do_sample=False, max_new_tokens=n,
                                                pad_token_id=tok.pad_token_id)
        else:
            out = model.generate(input_ids[None].to(a.device), images=image[None].to(a.device), do_sample=False,
                                 max_new_tokens=n, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0], skip_special_tokens=True).strip()


held = Captions(held_idx)
prompt_ids = held.text([{"from": "human", "value": "<image>"}, {"from": "gpt", "value": ""}], mode="eval")["input_ids"]
prompt_ids = prompt_ids[:int((prompt_ids == IMAGE_TOKEN_INDEX).nonzero()[0]) + 1]    # up to and including <image>
samples = []
for i, ri in enumerate(held_idx):
    r = records[ri]
    img = held.image(held.load_image(r["image"]))
    if i == 0:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
            summary["image_tokens"] = int(model.encode_images(img[None].to(a.device)).shape[1])
    samples.append({"image": r["image"], "reference": r["conversations"][-1]["value"],
                    "generated": generate(prompt_ids, img, 32).split("\n")[0]})
summary["caption_samples"] = samples

if a.pope_data:
    from pope_eval import SPLITS, SUFFIX, norm
    tp = TextPreprocess(tok, ext.BACKBONES[backbone])
    ip = ImagePreprocess(model.vision_tower._image_processor, cfg)
    res, answers = {}, []
    for s in SPLITS:
        rows = [json.loads(l) for l in open(os.path.join(a.pope_data, f"coco_pope_{s}.json"))][:a.pope_per_split]
        pairs = []
        for r in rows:
            q = tp([{"from": "human", "value": "<image>\n" + r["text"] + SUFFIX}, {"from": "gpt", "value": None}], mode="eval")
            ans = generate(q["input_ids"], ip(Image.open(os.path.join(a.pope_images, r["image"])).convert("RGB")), 8)
            pairs.append((norm(ans), r["label"])); answers.append(ans)
        tp_ = sum(x == "yes" and l == "yes" for x, l in pairs); fp = sum(x == "yes" and l == "no" for x, l in pairs)
        fn = sum(x == "no" and l == "yes" for x, l in pairs); tn = sum(x == "no" and l == "no" for x, l in pairs)
        pr, rc = (tp_ / (tp_ + fp) if tp_ + fp else 0.0), (tp_ / (tp_ + fn) if tp_ + fn else 0.0)
        res[s] = {"n": len(pairs), "accuracy": round(100 * (tp_ + tn) / len(pairs), 2),
                  "f1": round(100 * 2 * pr * rc / (pr + rc), 2) if pr + rc else 0.0,
                  "yes_ratio": round(100 * (tp_ + fp) / len(pairs), 2)}
    summary["pope_subset"] = {"per_split": a.pope_per_split, "splits": res, "sample_answers": answers[:6],
                              "avg_f1": round(sum(res[s]["f1"] for s in SPLITS) / len(SPLITS), 2),
                              "note": "after Stage 2 only (no visual instruction tuning)"}

json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
print("RESULT_JSON:" + json.dumps(summary), flush=True)
