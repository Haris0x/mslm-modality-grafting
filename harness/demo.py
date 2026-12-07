"""Interactive inference with a grafted model (vision tower of one model + language backbone of another,
joined by a trained MLP projector). Used for the live demonstration; no training.

    from demo import Graft
    g = Graft(FACTORY, "ministral-3", "paligemma", "connector.pt")      # variant A
    g.caption("photo.jpg")                    # free description (the task Stage 2 trains)
    g.ask("photo.jpg", "Is there a dog in the image?")   # short answer, POPE-style prompt

Images may be file paths, URLs or PIL images. After Stage 2 only the projector is trained, so captions and
yes/no questions work; free-form chat needs Stage 3 (visual instruction tuning).

Command line (local test with tiny checkpoints):
    python demo.py <factory_dir> --backbone KEY --donor KEY --connector C.pt --image IMG [--question Q]
        [--models DIR] [--device cpu]
"""
import io, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = {"google/gemma-4-E2B-it": "tiny-gemma-4-e2b", "mistralai/Ministral-3-3B-Instruct-2512-BF16": "tiny-ministral-3-3b",
         "google/paligemma2-3b-pt-224": "tiny-paligemma2-224", "Qwen/Qwen2.5-3B": "tiny-qwen2.5-3b"}
VARIANTS = {"A": ("ministral-3", "paligemma"), "B": ("ministral-3", "gemma-4"), "C": ("qwen2", "paligemma")}
SHORT = "\nAnswer the question using a single word or phrase."


class Graft:
    def __init__(self, factory_dir, backbone, donor, connector, device="cuda", models=None):
        for p in (factory_dir, os.path.join(HERE, "factory_ext"), HERE):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        from tinyllava.model import TinyLlavaConfig, TinyLlavaForConditionalGeneration
        from tinyllava.data import TextPreprocess, ImagePreprocess
        from tinyllava.utils.constants import IMAGE_TOKEN_INDEX
        import mslm_factory_ext as ext
        self.torch = torch
        find = lambda key: next(r for r in REPOS if key.lower() in r.lower())
        path = lambda repo: os.path.join(models, REPOS[repo]) if models else repo
        self.backbone, self.donor, self.device = find(backbone), find(donor), device
        self.cuda = device.startswith("cuda")
        dtype = torch.float16 if self.cuda else torch.float32
        t0 = time.time()
        cfg = TinyLlavaConfig(llm_model_name_or_path=path(self.backbone), vision_model_name_or_path=path(self.donor),
                              connector_type="mlp2x_gelu", image_aspect_ratio="pad", tokenizer_use_fast=True)
        m = TinyLlavaForConditionalGeneration(cfg)
        m.load_llm(model_name_or_path=path(self.backbone), torch_dtype=dtype)
        m.load_vision_tower(model_name_or_path=path(self.donor))
        m.load_connector()
        ext.release()
        m.to(device=device, dtype=dtype)
        m.connector.float()
        m.connector.load_state_dict(torch.load(connector, map_location="cpu"))
        m.eval()
        self.model, self.tok = m, m.tokenizer
        self.load_s = round(time.time() - t0, 1)
        self.image_pp = ImagePreprocess(m.vision_tower._image_processor, cfg)
        self.chat_tp = TextPreprocess(self.tok, ext.BACKBONES[self.backbone])
        cap = TextPreprocess(self.tok, "pretrain")([{"from": "human", "value": "<image>"}, {"from": "gpt", "value": ""}],
                                                   mode="eval")["input_ids"]
        self.caption_ids = cap[:int((cap == IMAGE_TOKEN_INDEX).nonzero()[0]) + 1]   # up to and including <image>
        self.last_s = None

    @staticmethod
    def load_image(src):
        from PIL import Image
        if isinstance(src, Image.Image):
            return src.convert("RGB")
        if str(src).startswith(("http://", "https://")):
            req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"})
            return Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=30).read())).convert("RGB")
        return Image.open(src).convert("RGB")

    def _generate(self, input_ids, image, n):
        torch, m = self.torch, self.model
        px = self.image_pp(self.load_image(image))[None].to(self.device)
        t0 = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda):
            if len(input_ids) == 1:
                # TinyLLaVA Factory skips the image for one-token inputs (cached-decoding shortcut); embed directly
                emb = m.encode_images(px).to(m.language_model.dtype)
                out = m.language_model.generate(inputs_embeds=emb, do_sample=False, max_new_tokens=n,
                                                pad_token_id=self.tok.pad_token_id)
            else:
                out = m.generate(input_ids[None].to(self.device), images=px, do_sample=False, max_new_tokens=n,
                                 pad_token_id=self.tok.pad_token_id)
        self.last_s = round(time.time() - t0, 2)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    def caption(self, image, max_new_tokens=40):
        return self._generate(self.caption_ids, image, max_new_tokens).split("\n")[0]

    def ask(self, image, question, max_new_tokens=16, short=True):
        q = self.chat_tp([{"from": "human", "value": "<image>\n" + question + (SHORT if short else "")},
                          {"from": "gpt", "value": None}], mode="eval")
        return self._generate(q["input_ids"], image, max_new_tokens).split("\n")[0]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("factory_dir"); p.add_argument("--backbone", required=True); p.add_argument("--donor", required=True)
    p.add_argument("--connector", required=True); p.add_argument("--image", required=True); p.add_argument("--question")
    p.add_argument("--models"); p.add_argument("--device", default="cuda")
    a = p.parse_args()
    g = Graft(a.factory_dir, a.backbone, a.donor, a.connector, a.device, a.models)
    print(f"loaded {g.backbone} + {g.donor} in {g.load_s}s")
    print("caption:", repr(g.caption(a.image)), f"({g.last_s}s)")
    if a.question:
        print("answer:", repr(g.ask(a.image, a.question)), f"({g.last_s}s)")
