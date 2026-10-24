import sys, os, json, time, pathlib, shutil, statistics, traceback, io
import torch
from packaging import version
if json.loads(sys.argv[1]).get("kind") == "tinyllava":
    sys.path.insert(0, "/kaggle/tmp/tf440")   # TinyLLaVA remote code requires transformers 4.40.x
import transformers

cfg = json.loads(sys.argv[1])
out = {k: cfg[k] for k in ("name", "repo", "kind", "role")}
out["ok"] = False
out["transformers"] = transformers.__version__
DT = torch.float16
DEV = "cuda:0"
NEW_API = version.parse(transformers.__version__) >= version.parse("4.56")
dtype_kw = {"dtype": DT} if NEW_API else {"torch_dtype": DT}
out["quant"] = cfg.get("quant", "fp16")
if cfg.get("quant") == "4bit":
    from transformers import BitsAndBytesConfig
    dtype_kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                          bnb_4bit_compute_dtype=DT, bnb_4bit_use_double_quant=True)}

def gb(x): return round(x / 1e9, 2)
def mparams(m): return round(sum(p.numel() for p in m.parameters()) / 1e6, 1)

def module_tree(model):
    tree = []
    for n, c in model.named_children():
        entry = {"name": n, "type": type(c).__name__, "params_M": mparams(c), "children": []}
        for n2, c2 in c.named_children():
            p = mparams(c2)
            if p > 0.5:
                entry["children"].append({"name": n2, "type": type(c2).__name__, "params_M": p})
        tree.append(entry)
    return tree

repo_dir = None
try:
    from huggingface_hub import snapshot_download
    t0 = time.time()
    path = snapshot_download(cfg["repo"], token=os.environ.get("HF_TOKEN"))
    repo_dir = pathlib.Path(path).parents[1]
    out["download_s"] = round(time.time() - t0, 1)
    out["footprint_gb"] = gb(sum(p.stat().st_size for p in pathlib.Path(path).rglob("*.safetensors")))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    kind = cfg["kind"]
    gen_kw = {"do_sample": False}

    if kind == "text":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, device_map={"": 0}, **dtype_kw).eval()
        msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs = {k: v.to(DEV) for k, v in enc.items()}
        n_in = inputs["input_ids"].shape[1]
        decode = lambda o: tok.decode(o[0, n_in:], skip_special_tokens=True)
        gen_kw["pad_token_id"] = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    elif kind == "vlm":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from PIL import Image
        import requests
        img = Image.open(io.BytesIO(requests.get(cfg["image_url"], timeout=30).content)).convert("RGB")
        proc = AutoProcessor.from_pretrained(path)
        model = AutoModelForImageTextToText.from_pretrained(path, device_map={"": 0}, **dtype_kw).eval()
        if cfg.get("raw_prompt"):
            enc = proc(text=cfg["raw_prompt"], images=img, return_tensors="pt")
        else:
            msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                                 {"type": "text", "text": "Describe this image in one sentence."}]}]
            enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
        inputs = {k: (v.to(DEV, DT) if v.is_floating_point() else v.to(DEV)) for k, v in enc.items()}
        n_in = inputs["input_ids"].shape[1]
        decode = lambda o: proc.decode(o[0, n_in:], skip_special_tokens=True)

    elif kind == "tinyllava":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, **dtype_kw).to(DEV).eval()
        c = model.config
        tok = AutoTokenizer.from_pretrained(path, use_fast=False, model_max_length=c.tokenizer_model_max_length,
                                            padding_side=c.tokenizer_padding_side)
    else:
        raise ValueError(f"unknown kind {kind}")

    torch.cuda.synchronize()
    out["load_s"] = round(time.time() - t0, 1)
    out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated())
    out["params_M"] = mparams(model)
    out["footprint_fp16_gb"] = round(out["params_M"] * 2 / 1000, 2)   # normalised: 2 bytes per parameter
    out["modules"] = module_tree(model)

    if kind == "tinyllava":
        # Timing through the remote-code chat() API; image stored locally to exclude network latency
        import requests
        img_path = "/kaggle/tmp/profile_image.jpg"
        with open(img_path, "wb") as f:
            f.write(requests.get(cfg["image_url"], timeout=30).content)
        prompt = "Describe this image in one sentence."
        def chat_t(n):
            torch.cuda.synchronize(); t = time.perf_counter()
            text, _ = model.chat(prompt=prompt, image=img_path, tokenizer=tok, max_new_tokens=n)
            torch.cuda.synchronize()
            return time.perf_counter() - t, text
        chat_t(8)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        ttft = statistics.median([chat_t(1)[0] for _ in range(3)])
        runs = [chat_t(64) for _ in range(3)]
        t64m = statistics.median([r[0] for r in runs])
        text = runs[-1][1]
        n_gen = len(tok(text, add_special_tokens=False).input_ids)
        out["ttft_ms"] = round(ttft * 1000, 1)
        out["decode_tok_s"] = round((n_gen - 1) / (t64m - ttft), 1) if n_gen > 1 else None
        out["gen64_s_median"] = round(t64m, 2)
        out["gen64_s_all"] = [round(r[0], 2) for r in runs]
        out["n_generated_tokens"] = n_gen   # chat() stops at EOS; throughput uses actual token count
        out["sample_output"] = text[:300]
    else:
        def run(n):
            torch.cuda.synchronize(); t = time.perf_counter()
            o = model.generate(**inputs, max_new_tokens=n, min_new_tokens=n, **gen_kw)
            torch.cuda.synchronize()
            return time.perf_counter() - t, o
        run(8)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        ttft = statistics.median([run(1)[0] for _ in range(3)])
        t64 = []
        for _ in range(3):
            t, o = run(64); t64.append(t)
        t64m = statistics.median(t64)
        out["ttft_ms"] = round(ttft * 1000, 1)
        out["decode_tok_s"] = round(63 / (t64m - ttft), 1)
        out["gen64_s_median"] = round(t64m, 2)
        out["gen64_s_all"] = [round(x, 2) for x in t64]
        out["sample_output"] = decode(o)[:300]
        out["n_input_tokens"] = int(n_in)

    out["peak_vram_gen_gb"] = gb(torch.cuda.max_memory_allocated())
    out["ok"] = True
except Exception as e:
    out["error"] = repr(e)[:500]
    out["traceback_tail"] = traceback.format_exc()[-1500:]
finally:
    if repo_dir is not None and repo_dir.exists() and not cfg.get("keep_cache"):
        shutil.rmtree(repo_dir, ignore_errors=True)
print("RESULT_JSON:" + json.dumps(out))
