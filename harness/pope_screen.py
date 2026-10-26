"""Stage 1 vision screening: POPE on an off-the-shelf VLM (Hugging Face transformers 5.x).

Same data, prompt suffix, greedy decoding and official scoring rule as the validated Notebook 06 run
(pope_eval.py, imported for `norm`); the question is asked through each model's own chat template,
except PaliGemma 2 mix, which uses its task prefix ("answer en").

Usage:
    python pope_screen.py run <model_key> <out_dir> [--limit N] [--data DIR] [--images DIR] [--repo REPO] [--device D]
    python pope_screen.py score <model_key> <out_dir>
Answers go to <out_dir>/<model_key>/answers.jsonl (resumable); scores to pope_summary.json.
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pope_eval import SPLITS, SUFFIX, norm  # identical prompt suffix and scoring rule to Notebook 06

MODELS = {
    "gemma4_e2b": {"repo": "google/gemma-4-E2B-it", "prompt": "chat"},
    "ministral3_3b": {"repo": "mistralai/Ministral-3-3B-Instruct-2512-BF16", "prompt": "chat"},
    "qwen25_vl_3b": {"repo": "Qwen/Qwen2.5-VL-3B-Instruct", "prompt": "chat"},
    "paligemma2_3b_mix": {"repo": "google/paligemma2-3b-mix-224", "prompt": "answer_en"},
}
MAX_NEW_TOKENS = 8


def run(a, spec):
    import torch, transformers
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.float16 if a.device == "cuda" else torch.float32
    token = os.environ.get("HF_TOKEN")
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(spec["repo"], dtype=dtype, token=token).to(a.device).eval()
    proc = AutoProcessor.from_pretrained(spec["repo"], token=token)
    meta = {"model_key": a.model_key, "repo": spec["repo"], "prompt": spec["prompt"], "load_s": round(time.time() - t0, 1),
            "transformers": transformers.__version__, "torch": torch.__version__, "python": sys.version.split()[0]}
    out_dir = os.path.join(a.out_dir, a.model_key)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "answers.jsonl")
    done = {(r["split"], r["question_id"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()

    def inputs_for(question, image):
        if spec["prompt"] == "answer_en":
            enc = proc(text="answer en " + question, images=image, return_tensors="pt")
        else:
            msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question + SUFFIX}]}]
            enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
        return {k: (v.to(a.device, dtype) if v.is_floating_point() else v.to(a.device)) for k, v in enc.items()}

    t1 = time.time()
    n = 0
    with open(out, "a") as f:
        for s in SPLITS:
            rows = [json.loads(l) for l in open(os.path.join(a.data, f"coco_pope_{s}.json"))]
            rows = rows[:a.limit] if a.limit else rows
            for i, r in enumerate(rows):
                if (s, r["question_id"]) in done:
                    continue
                image = Image.open(os.path.join(a.images, r["image"])).convert("RGB")
                enc = inputs_for(r["text"], image)
                with torch.inference_mode():
                    ids = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
                ans = proc.decode(ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({"split": s, "question_id": r["question_id"], "answer": ans, "label": r["label"]}) + "\n")
                n += 1
                if i % 500 == 0:
                    print(a.model_key, s, i, "/", len(rows), round(time.time() - t1), "s", flush=True)
    meta.update(run_min=round((time.time() - t1) / 60, 1), new_answers=n,
                peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device == "cuda" else None)
    json.dump(meta, open(os.path.join(out_dir, "run_meta.json"), "w"), indent=2)
    return meta


def score(a, spec):
    out_dir = os.path.join(a.out_dir, a.model_key)
    recs = [json.loads(l) for l in open(os.path.join(out_dir, "answers.jsonl"))]
    res = {}
    for s in SPLITS:
        p = [(norm(r["answer"]), r["label"]) for r in recs if r["split"] == s]
        tp = sum(x == "yes" and l == "yes" for x, l in p)
        fp = sum(x == "yes" and l == "no" for x, l in p)
        tn = sum(x == "no" and l == "no" for x, l in p)
        fn = sum(x == "no" and l == "yes" for x, l in p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        res[s] = {"n": len(p), "accuracy": round(100 * (tp + tn) / len(p), 2) if p else None,
                  "precision": round(100 * prec, 2), "recall": round(100 * rec, 2), "f1": round(100 * f1, 2),
                  "yes_ratio": round(100 * (tp + fp) / len(p), 2) if p else None}
    meta_path = os.path.join(out_dir, "run_meta.json")
    summary = {"model_key": a.model_key, "repo": spec["repo"], "benchmark": "POPE (COCO, random/popular/adversarial)",
               "dtype": "float16", "splits": res, "avg_f1": round(sum(res[s]["f1"] for s in SPLITS) / len(SPLITS), 2),
               "n_total": len(recs), "sample_answers": [r["answer"] for r in recs[:5]],
               **(json.load(open(meta_path)) if os.path.exists(meta_path) else {})}
    json.dump(summary, open(os.path.join(out_dir, "pope_summary.json"), "w"), indent=2)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "score"])
    p.add_argument("model_key", choices=sorted(MODELS))
    p.add_argument("out_dir")
    p.add_argument("--limit", type=int, default=0, help="questions per split (quick check: 20)")
    p.add_argument("--data", default="/kaggle/working/pope")
    p.add_argument("--images", default="/kaggle/tmp/val2014")
    p.add_argument("--repo", default=None)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    spec = dict(MODELS[a.model_key], **({"repo": a.repo} if a.repo else {}))
    if a.mode == "run":
        run(a, spec)
    print("RESULT_JSON:" + json.dumps(score(a, spec)), flush=True)
