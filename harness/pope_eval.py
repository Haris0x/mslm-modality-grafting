import os, sys, json, time

DATA = "/kaggle/working/pope"
IMG = "/kaggle/tmp/val2014"
MODEL = "tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
REFERENCE_F1 = 87.2
TOLERANCE = 2.0
SPLITS = ["random", "popular", "adversarial"]
SUFFIX = "\nAnswer the question using a single word or phrase."


def run(limit, out):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("transformers", transformers.__version__, flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float16).to("cuda:0").eval()
    cfg = model.config
    tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False, model_max_length=cfg.tokenizer_model_max_length, padding_side=cfg.tokenizer_padding_side)
    done = set()
    if os.path.exists(out):
        done = {(r["split"], r["question_id"]) for r in map(json.loads, open(out))}
    t0 = time.time()
    with open(out, "a") as f:
        for s in SPLITS:
            rows = [json.loads(l) for l in open(f"{DATA}/coco_pope_{s}.json")]
            rows = rows[:limit] if limit else rows
            for i, r in enumerate(rows):
                if (s, r["question_id"]) in done:
                    continue
                ans, _ = model.chat(prompt=r["text"] + SUFFIX, image=f"{IMG}/{r['image']}", tokenizer=tok, max_new_tokens=8)
                f.write(json.dumps({"split": s, "question_id": r["question_id"], "answer": ans, "label": r["label"]}) + "\n")
                if i % 500 == 0:
                    print(s, i, "/", len(rows), round(time.time() - t0), "s", flush=True)
    print("inference done in", round((time.time() - t0) / 60, 1), "min", flush=True)


def norm(text):
    # Official POPE rule: first sentence only; the word No, not or no means a no answer
    if "." in text:
        text = text.split(".")[0]
    words = text.replace(",", "").split(" ")
    return "no" if ("No" in words or "not" in words or "no" in words) else "yes"


def score(out, summary_path):
    recs = [json.loads(l) for l in open(out)]
    res = {}
    for s in SPLITS:
        p = [(norm(r["answer"]), r["label"]) for r in recs if r["split"] == s]
        tp = sum(a == "yes" and l == "yes" for a, l in p)
        fp = sum(a == "yes" and l == "no" for a, l in p)
        tn = sum(a == "no" and l == "no" for a, l in p)
        fn = sum(a == "no" and l == "yes" for a, l in p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        res[s] = {"n": len(p), "accuracy": round(100 * (tp + tn) / len(p), 2), "precision": round(100 * prec, 2), "recall": round(100 * rec, 2), "f1": round(100 * f1, 2), "yes_ratio": round(100 * (tp + fp) / len(p), 2)}
    avg_f1 = round(sum(res[s]["f1"] for s in SPLITS) / len(SPLITS), 2)
    diff = round(avg_f1 - REFERENCE_F1, 2)
    summary = {"model": MODEL, "benchmark": "POPE (COCO, random/popular/adversarial)", "dtype": "float16", "splits": res, "avg_f1": avg_f1, "reference_f1": REFERENCE_F1, "difference": diff, "tolerance": TOLERANCE, "within_tolerance": abs(diff) <= TOLERANCE}
    if summary_path:
        json.dump(summary, open(summary_path, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
