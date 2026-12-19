#!/usr/bin/env python
"""Download (and optionally smoke-test) the models for the Evidence-Grounded MLLM project.

Models (sized for an 8 GB GPU):
  llava      llava-hf/llava-1.5-7b-hf          ~14 GB on disk, run in 4-bit (~5 GB VRAM)
  qwen       Qwen/Qwen2.5-VL-3B-Instruct        ~7.5 GB on disk, run in 4-bit (~3 GB VRAM)
             OPTIONAL: the project uses Qwen2.5-VL-7B through Ollama (`ollama pull qwen2.5vl:7b`)
             instead; download this only for white-box experiments on Qwen.
  siglip     google/siglip-so400m-patch14-384   ~3.5 GB on disk, frozen encoder for the detector

Files go to the Hugging Face cache, so from_pretrained("<repo>") finds them later.

Usage:
  python scripts/download_models.py                 # download all three
  python scripts/download_models.py --only qwen     # one model
  python scripts/download_models.py --test          # download, then answer one POPE question with each
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Plain HTTP downloads: they write to disk as they go and resume after an interruption.
# (The hf_xet downloader stalled on this machine with nothing written.) Set to 0 to use Xet.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

MODELS = {
    "llava": "llava-hf/llava-1.5-7b-hf",
    "qwen": "Qwen/Qwen2.5-VL-3B-Instruct",
    "siglip": "google/siglip-so400m-patch14-384",
}
ALLOW = ["*.safetensors", "*.json", "*.model", "*.txt", "*.tiktoken", "*.jinja"]
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def download(key: str) -> None:
    from huggingface_hub import snapshot_download
    repo = MODELS[key]
    print(f"=== {key}: {repo} ===")
    path = snapshot_download(repo, allow_patterns=ALLOW)
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    print(f"  ready in {path}  ({size / 2**30:.1f} GB)")


def four_bit():
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)


def pope_sample() -> tuple[Path, str, str]:
    q = json.loads(open(DATA / "pope/output/coco/coco_pope_adversarial.json").readline())
    return DATA / "coco2014/val2014" / q["image"], q["text"], q["label"]


def test_llava() -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    repo = MODELS["llava"]
    model = LlavaForConditionalGeneration.from_pretrained(repo, quantization_config=four_bit(),
                                                          device_map="cuda:0", torch_dtype=torch.float16)
    proc = AutoProcessor.from_pretrained(repo)
    img, question, label = pope_sample()
    prompt = f"USER: <image>\n{question} Answer yes or no. ASSISTANT:"
    inputs = proc(images=Image.open(img).convert("RGB"), text=prompt, return_tensors="pt").to("cuda:0", torch.float16)
    out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    answer = proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"  LLaVA-1.5-7B (4-bit): {question} -> {answer!r} (truth: {label}); "
          f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def test_qwen() -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    repo = MODELS["qwen"]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(repo, quantization_config=four_bit(),
                                                               device_map="cuda:0", torch_dtype=torch.float16)
    proc = AutoProcessor.from_pretrained(repo, max_pixels=640 * 28 * 28)  # caps image tokens to save memory
    img, question, label = pope_sample()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{question} Answer yes or no."}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(images=[Image.open(img).convert("RGB")], text=[text], return_tensors="pt").to("cuda:0")
    out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    answer = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    print(f"  Qwen2.5-VL-3B (4-bit): {question} -> {answer!r} (truth: {label}); "
          f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def test_siglip() -> None:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    repo = MODELS["siglip"]
    model = AutoModel.from_pretrained(repo, torch_dtype=torch.float16).to("cuda:0").eval()
    proc = AutoProcessor.from_pretrained(repo)
    img, question, _ = pope_sample()
    obj = question.removeprefix("Is there a ").removeprefix("Is there an ").rstrip(" in the image?")
    texts = [f"a photo with a {obj}", "a photo of an empty room"]
    inputs = proc(text=texts, images=Image.open(img).convert("RGB"), padding="max_length",
                  return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        probs = torch.sigmoid(model(**inputs).logits_per_image[0].float())
    print(f"  SigLIP so400m: " + ", ".join(f"{t!r}={p:.2f}" for t, p in zip(texts, probs.tolist()))
          + f"; GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=MODELS, help="download only these")
    ap.add_argument("--test", action="store_true", help="after downloading, run one POPE question per model")
    args = ap.parse_args()
    keys = args.only or ["llava", "siglip"]      # qwen comes from Ollama; --only qwen to download it
    for k in keys:
        download(k)
    if args.test:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("PyTorch cannot see the GPU; install the CUDA build of torch first")
        print("=== smoke test ===")
        for k in keys:
            {"llava": test_llava, "qwen": test_qwen, "siglip": test_siglip}[k]()


if __name__ == "__main__":
    main()
