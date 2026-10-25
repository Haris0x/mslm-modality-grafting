"""Runtime patches to TinyLLaVA Factory (commit 6c57c26) for transformers 5.x and the new backbones.

1. Text config: donor VLM checkpoints have composite configs; the Factory needs the text sub-config.
2. Vision hidden size: towers that concatenate patches report their real feature width.
3. tie_weights() and _supports_sdpa: transformers 5.x passes extra keyword arguments to the former and
   reads the latter before submodules exist.
4. Gemma 4 per-layer embeddings: token ids aligned with the multimodal inputs_embeds are stored on
   the language model before each forward (see llm.FactoryGemma4ForCausalLM).

The fp16 loading fix (patches/tinyllava_factory_fp16_load.patch) is a source patch, applied separately.
"""
import torch
from transformers import AutoConfig

import tinyllava.model.configuration_tinyllava as configuration
import tinyllava.model.modeling_tinyllava as modeling
from tinyllava.model.vision_tower import VISION_TOWER_FACTORY
from tinyllava.utils.constants import IGNORE_INDEX

_APPLIED = False


def _load_text_config(self, text_config=None):
    if not self.llm_model_name_or_path:
        return _orig_load_text_config(self, text_config)
    cfg = AutoConfig.from_pretrained(self.llm_model_name_or_path, trust_remote_code=True).get_text_config()
    if text_config is not None:
        cfg = cfg.from_dict(text_config)
    self.text_config = cfg
    self.hidden_size = getattr(cfg, "hidden_size", getattr(cfg, "model_dim", None))
    self.vocab_size = getattr(cfg, "vocab_size", None)


def _load_vision_config(self, vision_config=None):
    _orig_load_vision_config(self, vision_config)
    name = self.vision_model_name_or_path.split(":")[0].lower()
    towers = [cls for key, cls in VISION_TOWER_FACTORY.items() if key.lower() in name]
    if towers and hasattr(towers[-1], "output_hidden_size"):
        self.vision_hidden_size = towers[-1].output_hidden_size(self.vision_config)


def _tie_weights(self, *args, **kwargs):
    return self.language_model.tie_weights(*args, **kwargs)


def _ple_target(language_model):
    for module in language_model.modules():
        if getattr(module, "wants_ple_ids", False):
            return module
    return None


def _prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values,
                                          labels, images, image_sizes=None):
    target = _ple_target(self.language_model)
    if target is None:
        return _orig_prepare(self, input_ids, position_ids, attention_mask, past_key_values,
                             labels, images, image_sizes)
    cache = {}
    encode = self.encode_images

    def capture(imgs):
        cache["features"] = encode(imgs)
        return cache["features"]

    self.encode_images = capture
    try:
        out = _orig_prepare(self, input_ids, position_ids, attention_mask, past_key_values,
                            labels, images, image_sizes)
    finally:
        del self.encode_images
    if out[4] is None:
        return out
    # Second pass with the token ids in place of labels and the image features reused: text positions
    # then carry their token id, image and padding positions IGNORE_INDEX, aligned with inputs_embeds
    self.encode_images = lambda imgs: cache["features"]
    try:
        ids = _orig_prepare(self, input_ids, position_ids, attention_mask, None,
                            input_ids.clone(), images, image_sizes)[5]
    finally:
        del self.encode_images
    target._ple_input_ids = torch.where(ids == IGNORE_INDEX, target.config.pad_token_id, ids)
    return out


def _generate(self, inputs=None, images=None, image_sizes=None, **kwargs):
    target = _ple_target(self.language_model)
    if target is not None and images is None and inputs is not None:
        target._ple_input_ids = inputs
    return _orig_generate(self, inputs, images, image_sizes, **kwargs)


def apply():
    global _APPLIED, _orig_load_text_config, _orig_load_vision_config, _orig_prepare, _orig_generate
    if _APPLIED:
        return
    cfg_cls, model_cls = configuration.TinyLlavaConfig, modeling.TinyLlavaForConditionalGeneration
    _orig_load_text_config, cfg_cls._load_text_config = cfg_cls._load_text_config, _load_text_config
    _orig_load_vision_config, cfg_cls._load_vision_config = cfg_cls._load_vision_config, _load_vision_config
    model_cls.tie_weights = _tie_weights
    # The Factory defines _supports_sdpa as a property reading self.language_model, which transformers
    # 5.x evaluates in PreTrainedModel.__init__ before the submodules exist
    modeling.TinyLlavaPreTrainedModel._supports_sdpa = True
    _orig_prepare = model_cls.prepare_inputs_labels_for_multimodal
    model_cls.prepare_inputs_labels_for_multimodal = _prepare_inputs_labels_for_multimodal
    _orig_generate = model_cls.generate
    model_cls.generate = _generate
    _APPLIED = True
