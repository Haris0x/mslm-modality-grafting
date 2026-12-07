"""Shared reference list for the semester report and presentation.

Each document numbers its references sequentially in order of first citation (IEEE style):
    R = Refs(); R.cite("llava", "tinyllava") -> "[1], [2]"; R.listing() -> ["[1] ...", "[2] ..."]
Journal papers for the literature review table are in journal_papers.json (verified against Crossref).
"""
import json, os

BASE = {
    "wang_slm": "F. Wang, Z. Zhang, X. Zhang, et al., “A comprehensive survey of small language models in the era of large "
                "language models: Techniques, enhancements, applications, collaboration with LLMs, and trustworthiness,” "
                "ACM Trans. Intell. Syst. Technol., vol. 16, no. 6, 2025.",
    "llava": "H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in Proc. NeurIPS, 2023.",
    "tinyllava": "B. Zhou, Y. Hu, X. Weng, et al., “TinyLLaVA: A framework of small-scale large multimodal models,” "
                 "arXiv:2402.14289, 2024.",
    "llava15": "H. Liu, C. Li, Y. Li, and Y. J. Lee, “Improved baselines with visual instruction tuning,” in Proc. CVPR, 2024.",
    "paligemma": "L. Beyer, A. Steiner, A. S. Pinto, et al., “PaliGemma: A versatile 3B VLM for transfer,” arXiv:2407.07726, 2024.",
    "qwen25vl": "S. Bai, K. Chen, X. Liu, et al., “Qwen2.5-VL technical report,” arXiv:2502.13923, 2025.",
    "chair": "A. Rohrbach, L. A. Hendricks, K. Burns, T. Darrell, and K. Saenko, “Object hallucination in image captioning,” "
             "in Proc. EMNLP, 2018.",
    "pope": "Y. Li, Y. Du, K. Zhou, J. Wang, W. X. Zhao, and J.-R. Wen, “Evaluating object hallucination in large "
            "vision-language models,” in Proc. EMNLP, 2023.",
    "lora": "E. J. Hu, Y. Shen, P. Wallis, et al., “LoRA: Low-rank adaptation of large language models,” in Proc. ICLR, 2022.",
    "qlora": "T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Efficient finetuning of quantized LLMs,” "
             "in Proc. NeurIPS, 2023.",
    "mmlu": "D. Hendrycks, C. Burns, S. Basart, et al., “Measuring massive multitask language understanding,” in Proc. ICLR, 2021.",
}

# foundational works from the approved proposal, in the seven-column format of the literature table
FOUNDATIONAL = [
    {"key": "llava", "short": "Liu et al. (LLaVA)", "venue": "NeurIPS", "year": 2023,
     "methodology": "Frozen CLIP encoder linked to an LLM by a projection; two stages: feature alignment, then visual instruction tuning.",
     "model_technique": "CLIP ViT-L/14 + Vicuna; linear projector", "dataset": "595K CC3M pairs; 158K GPT-generated instructions (COCO)",
     "key_findings": "Strong multimodal instruction following at modest cost; state of the art on ScienceQA at publication.",
     "limitations": "7B–13B backbones; one fixed encoder–backbone pair; hallucination not controlled."},
    {"key": "llava15", "short": "Liu et al. (LLaVA-1.5)", "venue": "CVPR", "year": 2024,
     "methodology": "Simple improvements to LLaVA: two-layer MLP projector, higher resolution and academic VQA data.",
     "model_technique": "CLIP ViT-L/336 + Vicuna; MLP projector", "dataset": "558K caption pairs; 665K instruction mixture",
     "key_findings": "State of the art across 11 benchmarks using only public data; full training in about one day on one 8-GPU node.",
     "limitations": "7B–13B scale; the MLP connector this thesis adopts is tested with one encoder only."},
    {"key": "tinyllava", "short": "Zhou et al. (TinyLLaVA)", "venue": "arXiv", "year": 2024,
     "methodology": "Unified framework studying vision encoders, connectors, small backbones, data and training recipes.",
     "model_technique": "SigLIP / CLIP + Phi-2, StableLM, TinyLlama", "dataset": "LLaVA-1.5 and ShareGPT4V training sets",
     "key_findings": "Best 3.1B model (SigLIP + Phi-2) matches or exceeds 7B models; encoder and backbone choice both matter.",
     "limitations": "Components chosen by design; hallucination and efficiency not reported together."},
    {"key": "paligemma", "short": "Beyer et al. (PaliGemma)", "venue": "arXiv", "year": 2024,
     "methodology": "Small VLM pretrained on a broad multimodal mixture, designed for transfer by fine-tuning.",
     "model_technique": "SigLIP-So400m + Gemma-2B; prefix-LM", "dataset": "Large multimodal pretraining mixture; about 40 transfer tasks",
     "key_findings": "A 3B VLM transfers strongly to a wide range of tasks; the source of the SigLIP donor used here.",
     "limitations": "Pretraining data not public; aimed at fine-tuning, not zero-shot chat."},
    {"key": "pope", "short": "Li et al. (POPE)", "venue": "EMNLP", "year": 2023,
     "methodology": "Polling-based object probing: balanced yes/no questions with random, popular and adversarial negatives.",
     "model_technique": "Evaluation of LLaVA, MiniGPT-4, InstructBLIP and others", "dataset": "MSCOCO val2014 (500 images, 8,910 questions)",
     "key_findings": "Models affirm frequent and co-occurring objects: language priors override visual evidence.",
     "limitations": "Object existence only; models of 7B and above."},
    {"key": "wang_slm", "short": "Wang et al. (SLM survey)", "venue": "ACM TIST", "year": 2025,
     "methodology": "Survey organising SLM research into techniques, enhancement, applications, LLM collaboration and trust.",
     "model_technique": "Small language models (100M–5B)", "dataset": "Survey – no new data",
     "key_findings": "Names multimodal SLMs and joint performance–efficiency benchmarking as open problems.",
     "limitations": "No empirical study of how to build a multimodal SLM."},
]

JOURNAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "journal_papers.json"), encoding="utf-8"))
ALL = {**BASE, **{p["key"]: p["citation"] for p in JOURNAL}}


class Refs:
    def __init__(self):
        self.order = []

    def num(self, key):
        if key not in ALL:
            raise KeyError(key)
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1

    def cite(self, *keys):
        return ", ".join(f"[{self.num(k)}]" for k in keys)

    def listing(self):
        return [f"[{i + 1}] {ALL[k]}" for i, k in enumerate(self.order)]
