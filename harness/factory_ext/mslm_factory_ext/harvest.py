"""Load a donor VLM once and hand out its language model or vision encoder.

The Gemma 4, Ministral 3 and PaliGemma 2 checkpoints are full VLMs whose key layout differs between
releases; loading them through AutoModelForImageTextToText lets transformers handle the key mapping,
after which the needed submodule is taken from the loaded model. Components not taken (e.g. the
Gemma 4 audio tower, the donor projector) are freed by release().
"""
import gc
import os

import torch

_CACHE = {}


def _key(repo, quantization_config):
    return (repo, None if quantization_config is None else repr(quantization_config.to_dict()))


def load_vlm(repo, dtype=torch.float16, quantization_config=None, **kwargs):
    from transformers import AutoModelForImageTextToText

    key = _key(repo, quantization_config)
    if key not in _CACHE:
        extra = {"quantization_config": quantization_config} if quantization_config is not None else {}
        for k in ("cache_dir", "attn_implementation", "device_map"):
            if kwargs.get(k) is not None:
                extra[k] = kwargs[k]
        print(f"Loading donor VLM {repo} ({dtype}{', quantized' if quantization_config else ''})")
        _CACHE[key] = AutoModelForImageTextToText.from_pretrained(
            repo, dtype=dtype, token=os.environ.get("HF_TOKEN"), **extra).eval()
    return _CACHE[key]


def release():
    """Drop cached VLMs; harvested submodules stay alive through the models that hold them."""
    _CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_vlm_repo(name_or_path, text_model_type):
    """True when the path is a donor VLM checkpoint, False for a saved text-only checkpoint."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(name_or_path, token=os.environ.get("HF_TOKEN"))
    return cfg.model_type != text_model_type
