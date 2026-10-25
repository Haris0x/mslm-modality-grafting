"""Language backbones registered with the TinyLLaVA Factory LLM registry.

Gemma 4 E2B and Ministral 3 3B are only released as VLM checkpoints, so their decoders are harvested
from the loaded VLM (harvest.py). A path holding a saved text-only checkpoint (e.g. a Factory
`language_model/` folder after Stage 2) is loaded the standard way.

Registry keys are matched as substrings of the model path; these modules are imported after the
Factory's own, so 'gemma-4' takes precedence over the native 'gemma' entry.
"""
import torch
from transformers import AutoTokenizer, Gemma4ForCausalLM, Ministral3ForCausalLM, MistralForCausalLM

from tinyllava.model.llm import register_llm

from . import harvest


class _HarvestedCausalLM:
    """Mixin: build on the meta device (weights always come from a checkpoint) and harvest from VLMs."""
    text_model_type = None

    def __init__(self, config):
        # The Factory builds the full graft before loading weights; a 3-5B decoder in fp32 would
        # otherwise allocate 12-18 GB of throw-away CPU memory
        with torch.device("meta"):
            super().__init__(config)

    @classmethod
    def from_pretrained(cls, name_or_path, *args, **kwargs):
        if not harvest.is_vlm_repo(name_or_path, cls.text_model_type):
            return super().from_pretrained(name_or_path, *args, **kwargs)
        dtype = kwargs.pop("torch_dtype", None) or kwargs.pop("dtype", None) or torch.float16
        vlm = harvest.load_vlm(name_or_path, dtype=dtype, **kwargs)
        model = cls(vlm.config.get_text_config())
        model.model = vlm.model.language_model
        model.lm_head = vlm.lm_head
        model.generation_config = vlm.generation_config
        print(f"Harvested language model {type(model.model).__name__} from {name_or_path}")
        return model


class FactoryGemma4ForCausalLM(_HarvestedCausalLM, Gemma4ForCausalLM):
    """Gemma 4 decoder. Per-layer embeddings (PLE) are looked up from token ids; for multimodal
    inputs the Factory passes inputs_embeds only, so patches.py stores the matching token ids
    (image positions -> pad id, as in Gemma4Model) in `_ple_input_ids` for the next forward."""
    text_model_type = "gemma4_text"
    wants_ple_ids = True

    def forward(self, input_ids=None, inputs_embeds=None, per_layer_inputs=None, **kwargs):
        ple_ids = self.__dict__.pop("_ple_input_ids", None)
        if (input_ids is None and inputs_embeds is not None and per_layer_inputs is None
                and ple_ids is not None and tuple(ple_ids.shape) == tuple(inputs_embeds.shape[:2])):
            per_layer_inputs = self.model.get_per_layer_inputs(ple_ids.to(inputs_embeds.device), None)
        return super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds,
                               per_layer_inputs=per_layer_inputs, **kwargs)


class FactoryMinistral3ForCausalLM(_HarvestedCausalLM, Ministral3ForCausalLM):
    text_model_type = "ministral3"


for _cls, _base in ((FactoryGemma4ForCausalLM, Gemma4ForCausalLM), (FactoryMinistral3ForCausalLM, Ministral3ForCausalLM)):
    # transformers decides these by scanning the source of the module defining the class; this module
    # only subclasses, so the base model's answer is used
    _cls._can_set_attn_implementation_cached_value = _base._can_set_attn_implementation()
    _cls._can_set_experts_implementation_cached_value = _base._can_set_experts_implementation()


def _keep_pad(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    return tokenizer


def _gemma4_post_load(tokenizer):
    # The Gemma 4 tokenizer does not prepend <bos> (its chat template does); without it the decoder
    # produces degenerate text and fp16 overflows. The BOS-aware template masking also expects it.
    tokenizer.add_bos_token = True
    return _keep_pad(tokenizer)


@register_llm("gemma-4")
def return_gemma4class():
    return FactoryGemma4ForCausalLM, (AutoTokenizer, _gemma4_post_load)


@register_llm("ministral-3")
def return_ministral3class():
    return FactoryMinistral3ForCausalLM, (AutoTokenizer, _keep_pad)


@register_llm("mistral-7b")
def return_mistral7bclass():
    return MistralForCausalLM, (AutoTokenizer, _keep_pad)
