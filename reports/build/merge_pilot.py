"""Merge the pilot results of Notebooks 12 (A, C), 13 (corrected captions) and 14 (B); draw one loss figure."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "results")
ac = json.load(open(os.path.join(res, "cycle1_12", "cycle1_pilot_alignment.json")))
b = json.load(open(os.path.join(res, "cycle1_14", "cycle1_pilot_variant_b.json")))
chk = json.load(open(os.path.join(res, "cycle1_13", "cycle1_pilot_generation_check.json")))
out = {k: ac[k] for k in ("n_train", "batch_size", "lr", "seed", "corpus")}
out["variants"] = {"A": ac["variants"]["A"], "B": b["variants"]["B"], "C": ac["variants"]["C"]}
out["variants"]["C"]["caption_samples"] = chk["variants"]["C"]["caption_samples"]     # corrected caption test
out["passed"] = all(v.get("converged") for v in out["variants"].values())
json.dump(out, open(os.path.join(res, "cycle1_pilot_abc.json"), "w"), indent=2)

names = {"A": "A: SigLIP + Ministral 3", "B": "B: Gemma 4 vision + Ministral 3", "C": "C: SigLIP + Qwen2.5-3B"}
logs = {"A": "cycle1_12/pilot/A", "B": "cycle1_14/pilot/B", "C": "cycle1_12/pilot/C"}
fig, ax = plt.subplots(figsize=(7, 4))
for t in "ABC":
    rows = [json.loads(l) for l in open(os.path.join(res, logs[t], "train_log.jsonl"))]
    w = 10      # mean of 100 steps for readability
    xs = [rows[i]["step"] for i in range(w - 1, len(rows), w)]
    ys = [sum(r["loss"] for r in rows[i - w + 1:i + 1]) / w for i in range(w - 1, len(rows), w)]
    ax.plot(xs, ys, label=names[t])
ax.set_xlabel("step"); ax.set_ylabel("training loss (mean of 100 steps)")
ax.set_title(f"Stage 2 projector alignment, {out['n_train']:,} pairs, batch {out['batch_size']}")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(res, "cycle1_pilot_abc_loss.png"), dpi=150)
print("written", {t: (v["loss_first"], v["loss_last"]) for t, v in out["variants"].items()})
