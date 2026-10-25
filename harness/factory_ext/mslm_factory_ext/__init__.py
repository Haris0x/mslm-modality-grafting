"""MSLM extensions to TinyLLaVA Factory: transformers 5.x patches, Gemma 4 / Ministral 3 / Mistral 7B
backbones, and vision encoders harvested from Gemma 4, Ministral 3 (Pixtral) and PaliGemma 2 (SigLIP).

Usage (after `tinyllava` is importable, transformers 5.x):
    import mslm_factory_ext
    model = TinyLlavaForConditionalGeneration(config); model.load_llm(...); model.load_vision_tower(...)
    mslm_factory_ext.release()   # free the donor VLMs once components are harvested
"""
from . import patches

patches.apply()

from . import llm, templates, vision  # noqa: E402  (registrations)
from .harvest import release  # noqa: E402

# Factory registry keys and template names for each selected model
BACKBONES = {
    "google/gemma-4-E2B-it": "gemma4",
    "mistralai/Ministral-3-3B-Instruct-2512-BF16": "ministral3",
    "Qwen/Qwen2.5-3B": "qwen2_base",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistral",
}
DONORS = ["google/gemma-4-E2B-it", "mistralai/Ministral-3-3B-Instruct-2512-BF16", "google/paligemma2-3b-pt-224"]
