"""Vision encoders harvested from donor VLMs, registered with the Factory vision tower registry.

Each tower returns the features the donor's own language model consumed, at 256 tokens per image
for every donor (square input, see image_aspect_ratio='pad'):
  gemma-4      Gemma4VisionModel pooled output after Gemma 4's parameter-free pre-projection RMS norm,
               768x768 input -> 16x16 tokens x 768
  ministral-3  Pixtral last hidden state, 448x448 input, 2x2 neighbour concat -> 16x16 tokens x 4096
  paligemma    SigLIP last hidden state (post-LN), 224x224 input -> 16x16 tokens x 1152
"""
import torch
from transformers import (AutoImageProcessor, Gemma4VisionModel, PixtralVisionModel, SiglipImageProcessor,
                          SiglipVisionModel)

from tinyllava.model.vision_tower import register_vision_tower
from tinyllava.model.vision_tower.base import VisionTower

from . import harvest


class HarvestedVisionTower(VisionTower):
    """Loads the encoder from the donor VLM unless a saved Factory vision_tower/ folder is given."""
    feature_multiplier = 1

    @classmethod
    def output_hidden_size(cls, vision_config):
        return vision_config.hidden_size * cls.feature_multiplier

    def _load_model(self, vision_tower_name, **kwargs):
        if kwargs.get("pretrained_vision_tower_path") is not None:
            return super()._load_model(vision_tower_name, **kwargs)
        vlm = harvest.load_vlm(vision_tower_name, dtype=kwargs.get("torch_dtype", torch.float16))
        self._vision_tower = vlm.model.vision_tower
        print(f"Harvested vision tower {type(self._vision_tower).__name__} from {vision_tower_name}")


class Gemma4ImageProcessorForFactory:
    """Gemma 4 image processor whose pixel_values also carry the patch positions
    ([max_patches, 3*16*16 + 2]), so the Factory data pipeline moves a single tensor per image."""

    def __init__(self, repo):
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.image_mean = self.processor.image_mean

    def __call__(self, images, return_tensors="pt"):
        out = self.processor(images, return_tensors="pt")
        pv = out["pixel_values"]
        return {"pixel_values": torch.cat([pv, out["image_position_ids"].to(pv.dtype)], dim=-1)}


@register_vision_tower("gemma-4")
class Gemma4VisionTower(HarvestedVisionTower):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._vision_tower = Gemma4VisionModel(cfg)
        self._image_processor = Gemma4ImageProcessorForFactory(cfg.model_name_or_path)

    def forward(self, x, **kwargs):
        pixel_values, positions = x[..., :-2], x[..., -2:].round().long()
        feats = self._vision_tower(pixel_values=pixel_values, pixel_position_ids=positions).last_hidden_state
        # padding tokens are stripped and the batch flattened; square inputs give equal counts per image
        if feats.shape[0] % x.shape[0]:
            raise ValueError("Gemma 4 images produced unequal token counts; use image_aspect_ratio='pad'")
        # Parameter-free RMS norm that Gemma 4 applies before its own projector (embed_vision); the pooled
        # features carry a sqrt(hidden_size) scale that otherwise overflows fp16 in the Gemma 4 decoder
        f = feats.float()
        f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.config.rms_norm_eps)
        return f.to(feats.dtype).view(x.shape[0], -1, feats.shape[-1])


class PixtralImageProcessorForFactory:
    """Pixtral processor at a fixed square size (multiple of 2 x patch size)."""

    def __init__(self, repo, size=448):
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.size = size
        self.image_mean = self.processor.image_mean

    def __call__(self, images, return_tensors="pt"):
        images = images if isinstance(images, list) else [images]
        images = [im.convert("RGB").resize((self.size, self.size), resample=3) for im in images]
        out = self.processor(images, size={"longest_edge": self.size}, return_tensors="pt")
        return {"pixel_values": out["pixel_values"]}


@register_vision_tower("ministral-3")
class PixtralVisionTower(HarvestedVisionTower):
    feature_multiplier = 4   # 2x2 neighbouring patches concatenated (Ministral 3 uses spatial_merge_size=2)

    def __init__(self, cfg):
        super().__init__(cfg)
        self._vision_tower = PixtralVisionModel(cfg)
        self._image_processor = PixtralImageProcessorForFactory(cfg.model_name_or_path)

    def forward(self, x, **kwargs):
        b, grid = x.shape[0], x.shape[-1] // self._vision_tower.patch_size
        feats = self._vision_tower(pixel_values=x).last_hidden_state   # [1, b * grid * grid, d]
        d = feats.shape[-1]
        feats = feats.view(b, grid // 2, 2, grid // 2, 2, d).permute(0, 1, 3, 2, 4, 5)
        return feats.reshape(b, (grid // 2) ** 2, 4 * d)


@register_vision_tower("paligemma")
class PaliGemmaSiglipVisionTower(HarvestedVisionTower):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._vision_tower = SiglipVisionModel(cfg)
        self._image_processor = SiglipImageProcessor.from_pretrained(cfg.model_name_or_path)

    def forward(self, x, **kwargs):
        # SigLIP has no CLS token, so all 256 patch tokens are kept
        return self._vision_tower(pixel_values=x).last_hidden_state
