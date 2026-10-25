"""Conversation templates for the new backbones.

All backbones use the Factory's LLaVA-style format ("<system> USER: <image>\\n{q} ASSISTANT: {a}<eos>"),
so grafts differ only in their components, not in prompt format. Gemma 4 and Ministral 3 tokenizers
prepend BOS, so label masking follows the Factory's BOS-aware Gemma template.
"""
from dataclasses import dataclass

from tinyllava.data.template import register_template
from tinyllava.data.template.base import Template
from tinyllava.data.template.formatter import EmptyFormatter, Formatter, StringFormatter
from tinyllava.data.template.gemma_template import GemmaTemplate

SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the user's questions.")


def _bos_eos_template(eos):
    @dataclass
    class BosEosTemplate(Template):
        format_image_token: "Formatter" = StringFormatter(slot="<image>\n{{content}}")
        format_user: "Formatter" = StringFormatter(slot="USER" + ": " + "{{content}}" + " ")
        format_assistant: "Formatter" = StringFormatter(slot="ASSISTANT" + ": " + "{{content}}" + eos)
        system: "Formatter" = EmptyFormatter(slot=SYSTEM + " ")
        separator: "Formatter" = EmptyFormatter(slot=[" ASSISTANT: ", eos])

        _make_masks = GemmaTemplate._make_masks

    return BosEosTemplate


Gemma4Template = register_template("gemma4")(_bos_eos_template("<eos>"))
Ministral3Template = register_template("ministral3")(_bos_eos_template("</s>"))
MistralTemplate = register_template("mistral")(_bos_eos_template("</s>"))
