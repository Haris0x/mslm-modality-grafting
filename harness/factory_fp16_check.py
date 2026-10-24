import sys, os, json, time, traceback, resource
cfg = json.loads(sys.argv[1])
sys.path.insert(0, "/kaggle/tmp/tf440")
if cfg.get("factory_dir"):
    sys.path.insert(0, cfg["factory_dir"])
import torch
import transformers

MODEL = "tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
IMAGE = "/kaggle/tmp/test_image.jpg"
QUERY = "Describe this image in one sentence."
MAX_NEW = 64
out = {"variant": cfg["variant"], "ok": False, "transformers": transformers.__version__, "torch": torch.__version__,
       "python": sys.version.split()[0]}

def gb(x): return round(x / 1e9, 2)
def dtypes(m):
    counts = {}
    for p in m.parameters():
        counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + p.numel()
    return {k: round(v / 1e6, 1) for k, v in counts.items()}   # million parameters per dtype
def devices(m): return sorted({str(p.device) for p in m.parameters()})
def cpu_peak_gb(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)   # ru_maxrss is KB on Linux

try:
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if cfg["variant"] == "hf_reference":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float16).to("cuda:0").eval()
        c = model.config
        tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False, model_max_length=c.tokenizer_model_max_length,
                                            padding_side=c.tokenizer_padding_side)
        torch.cuda.synchronize()
        out["load_s"] = round(time.time() - t0, 1)
        out["cpu_peak_rss_gb"] = cpu_peak_gb()
        out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated(0))
        out["param_dtypes_M"] = dtypes(model)
        out["devices"] = devices(model)
        t1 = time.time()
        text, _ = model.chat(prompt=QUERY, image=IMAGE, tokenizer=tok, max_new_tokens=MAX_NEW)
    else:
        # Same steps as tinyllava/eval/run_tiny_llava.py::eval_model, with timing between them
        import tinyllava.eval.run_tiny_llava as R
        out["factory_dir"] = cfg["factory_dir"]
        R.disable_torch_init()
        model, tok, image_processor, context_len = R.load_pretrained_model(MODEL)
        out["load_s"] = round(time.time() - t0, 1)
        out["cpu_peak_rss_gb"] = cpu_peak_gb()
        out["param_dtypes_M_after_load"] = dtypes(model)
        out["devices_after_load"] = devices(model)
        t1 = time.time()
        model.cuda()
        torch.cuda.synchronize()
        out["to_cuda_s"] = round(time.time() - t1, 1)
        out["vram_after_load_gb"] = gb(torch.cuda.max_memory_allocated(0))
        out["param_dtypes_M"] = dtypes(model)
        out["devices"] = devices(model)
        model.eval()
        text_processor = R.TextPreprocess(tok, "phi")
        image_processor = R.ImagePreprocess(image_processor, model.config)
        msg = R.Message()
        msg.add_message(R.DEFAULT_IMAGE_TOKEN + "\n" + QUERY)
        input_ids = text_processor(msg.messages, mode="eval")["input_ids"].unsqueeze(0).cuda()
        images = image_processor(R.load_image(IMAGE)).unsqueeze(0).half().cuda()
        stop_str = text_processor.template.separator.apply()[1]
        stopping = R.KeywordsStoppingCriteria([stop_str], tok, input_ids)
        t1 = time.time()
        with torch.inference_mode():
            ids = model.generate(input_ids, images=images, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                                 max_new_tokens=MAX_NEW, use_cache=True, stopping_criteria=[stopping])
        text = tok.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if text.endswith(stop_str):
            text = text[:-len(stop_str)].strip()
    torch.cuda.synchronize()
    out["gen_s"] = round(time.time() - t1, 2)
    out["peak_vram_gb"] = gb(torch.cuda.max_memory_allocated(0))
    out["output"] = text
    out["ok"] = True
except Exception as e:
    out["error"] = repr(e)[:500]
    out["traceback_tail"] = traceback.format_exc()[-1500:]
print("RESULT_JSON:" + json.dumps(out))
