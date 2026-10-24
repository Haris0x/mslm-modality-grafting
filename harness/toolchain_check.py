import sys, os, json, time, math, traceback
cfg = json.loads(sys.argv[1])
if cfg["check"] == "factory_precision":
    sys.path.insert(0, "/kaggle/tmp/tf440")
    sys.path.insert(0, "/kaggle/tmp/TinyLLaVA_Factory")
import torch
import transformers

out = {"check": cfg["check"], "model": cfg.get("model"), "ok": False, "transformers": transformers.__version__}
DEV = "cuda:0"
def gb(x): return round(x / 1e9, 2)
def dtypes(m):
    counts = {}
    for p in m.parameters():
        counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + p.numel()
    return {k: round(v / 1e6, 1) for k, v in counts.items()}   # million parameters per dtype

TRAIN_TEXT = ("The vision tower encodes an image into patch embeddings. A projector maps these embeddings "
              "into the language model's input space, where they are processed together with text tokens. ") * 8

def train_loop(model, tok, steps, lr):
    enc = tok(TRAIN_TEXT, return_tensors="pt", truncation=True, max_length=256).to(DEV)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    model.train()
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**enc, labels=enc["input_ids"]).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        losses.append(round(loss.item(), 4))
    return losses

try:
    token = os.environ.get("HF_TOKEN")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    if cfg["check"] == "bnb_4bit_inference":
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        tok = AutoTokenizer.from_pretrained(cfg["model"], token=token)
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], quantization_config=q, device_map={"": 0}, token=token)
        out["load_s"] = round(time.time() - t0, 1)
        out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated())
        out["memory_footprint_gb"] = gb(model.get_memory_footprint())
        msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(DEV)
        o = model.generate(**enc, max_new_tokens=48, do_sample=False)
        out["sample_output"] = tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)[:300]

    elif cfg["check"] in ("lora_fp16_train", "qlora_train"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        tok = AutoTokenizer.from_pretrained(cfg["model"], token=token)
        if cfg["check"] == "qlora_train":
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            model = AutoModelForCausalLM.from_pretrained(cfg["model"], quantization_config=q, device_map={"": 0}, token=token)
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float16, device_map={"": 0}, token=token)
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        model = get_peft_model(model, lcfg)
        for p in model.parameters():          # trainable adapter weights kept in fp32 for stable fp16 mixed precision
            if p.requires_grad:
                p.data = p.data.float()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        out["trainable_params_M"] = round(trainable / 1e6, 2)
        out["trainable_pct"] = round(100 * trainable / total, 3)
        out["load_s"] = round(time.time() - t0, 1)
        out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated())
        t1 = time.time()
        losses = train_loop(model, tok, steps=cfg.get("steps", 30), lr=2e-4)
        out["train_s"] = round(time.time() - t1, 1)
        out["losses"] = losses
        out["loss_first"], out["loss_last"] = losses[0], losses[-1]
        out["all_finite"] = all(math.isfinite(x) for x in losses)
        out["loss_decreased"] = losses[-1] < losses[0]

    elif cfg["check"] == "factory_precision":
        from tinyllava.model.load_model import load_pretrained_model
        import inspect
        out["load_signature"] = str(inspect.signature(load_pretrained_model))
        loaded = load_pretrained_model(cfg["model"])
        model = loaded[0]
        out["load_s"] = round(time.time() - t0, 1)
        out["param_dtypes_M"] = dtypes(model)
        out["devices"] = sorted({str(p.device) for p in model.parameters()})
        out["vram_after_load_gb_gpu0"] = gb(torch.cuda.max_memory_allocated(0))
        if torch.cuda.device_count() > 1:
            out["vram_after_load_gb_gpu1"] = gb(torch.cuda.max_memory_allocated(1))
    else:
        raise ValueError(cfg["check"])

    out["peak_vram_gb"] = gb(torch.cuda.max_memory_allocated())
    out["ok"] = True
except Exception as e:
    out["error"] = repr(e)[:500]
    out["traceback_tail"] = traceback.format_exc()[-1500:]
print("RESULT_JSON:" + json.dumps(out))
