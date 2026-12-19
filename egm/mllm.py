"""Drafting MLLMs (proposal Sec. 5.1), on one 8 GB GPU:
  llava        LLaVA-1.5-7B, Hugging Face Transformers, 4-bit (white-box: logits, attention)
  qwen-ollama  Qwen2.5-VL-7B through a local Ollama server (Q4; token log-probs, no internals)
  qwen         Qwen2.5-VL-3B, Hugging Face Transformers (optional white-box Qwen)

generate() returns the answer plus per-token log-probabilities (the white-box signal of Sec. 5.3);
sample() returns several temperature samples (the sampling-consistency signal).
load_mllm(name) picks the backend.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import torch
from PIL import Image

MODELS = {"llava": "llava-hf/llava-1.5-7b-hf", "qwen": "Qwen/Qwen2.5-VL-3B-Instruct",
          "qwen-ollama": "qwen2.5vl:7b"}


@dataclass
class Generation:
    text: str
    tokens: list[str] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)     # log p of each generated token
    offsets: list[tuple[int, int]] = field(default_factory=list)   # char span of each token in text

    def span_logprob(self, start: int, end: int) -> float | None:
        """Mean token log-prob over the tokens inside text[start:end] (one claim)."""
        v = [lp for (s, e), lp in zip(self.offsets, self.logprobs) if s < end and e > start]
        return sum(v) / len(v) if v else None


class MLLM:
    def __init__(self, name: str = "llava", four_bit: bool = True, max_pixels: int = 640 * 28 * 28):
        from transformers import AutoProcessor, BitsAndBytesConfig
        self.name, self.repo = name, MODELS[name]
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_use_double_quant=True) if four_bit else None
        kw = dict(quantization_config=q, device_map="cuda:0", dtype=torch.float16)
        if name == "llava":
            from transformers import LlavaForConditionalGeneration
            self.model = LlavaForConditionalGeneration.from_pretrained(self.repo, **kw)
            self.proc = AutoProcessor.from_pretrained(self.repo)
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.repo, **kw)
            self.proc = AutoProcessor.from_pretrained(self.repo, max_pixels=max_pixels)
        self.model.eval()
        self.tok = self.proc.tokenizer

    def _inputs(self, image: Image.Image, prompt: str, context: str | None = None):
        text = f"{context}\n\n{prompt}" if context else prompt
        if self.name == "llava":
            chat = f"USER: <image>\n{text} ASSISTANT:"
            return self.proc(images=image, text=chat, return_tensors="pt").to("cuda:0", torch.float16)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        chat = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        return self.proc(images=[image], text=[chat], return_tensors="pt").to("cuda:0")

    @torch.no_grad()
    def generate(self, image, prompt, context=None, max_new_tokens=256, temperature=0.0, n=1) -> list[Generation]:
        inputs = self._inputs(image, prompt, context)
        sample = temperature > 0
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=sample,
                                  temperature=temperature if sample else None, top_p=None, top_k=None,
                                  num_return_sequences=n, output_scores=True, return_dict_in_generate=True)
        start = inputs["input_ids"].shape[1]
        # log-probs of the chosen tokens under the (temperature-free) model distribution
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        gens = []
        for seq, sc in zip(out.sequences, scores):
            ids = seq[start:].tolist()
            text, toks, lps, offs = "", [], [], []
            for tid, lp in zip(ids, sc.tolist()):
                if tid in (self.tok.eos_token_id, self.tok.pad_token_id):
                    break
                piece = self.tok.decode(ids[:len(toks) + 1], skip_special_tokens=True)
                new = piece[len(text):]
                offs.append((len(text), len(piece)))
                text = piece
                toks.append(new)
                lps.append(lp)
            lead = len(text) - len(text.lstrip())
            gens.append(Generation(text.strip(), toks, lps, [(max(0, s - lead), max(0, e - lead)) for s, e in offs]))
        return gens

    def answer(self, image, prompt, context=None, **kw) -> Generation:
        return self.generate(image, prompt, context, temperature=0.0, n=1, **kw)[0]

    def sample(self, image, prompt, context=None, n=5, temperature=0.7, **kw) -> list[Generation]:
        return self.generate(image, prompt, context, temperature=temperature, n=n, **kw)

    def unload(self):
        del self.model
        torch.cuda.empty_cache()


class OllamaMLLM:
    """Same interface as MLLM, served by Ollama (record `ollama --version` and the model digest)."""

    def __init__(self, model: str = MODELS["qwen-ollama"], host: str = "http://localhost:11434",
                 max_side: int = 1024):
        import requests
        self.name, self.repo, self.host, self.max_side = "qwen-ollama", model, host, max_side
        self.http = requests.Session()
        tags = self.http.get(f"{host}/api/tags", timeout=10).json()["models"]
        info = next((m for m in tags if m["name"] == model), None)
        if info is None:
            raise RuntimeError(f"{model} is not in Ollama; run: ollama pull {model}")
        self.digest = info["digest"][:12]

    def _b64(self, image: Image.Image) -> str:
        im = image.convert("RGB")
        im.thumbnail((self.max_side, self.max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode()

    def generate(self, image, prompt, context=None, max_new_tokens=256, temperature=0.0, n=1,
                 seed=0) -> list[Generation]:
        text = f"{context}\n\n{prompt}" if context else prompt
        img = self._b64(image)
        gens = []
        for i in range(n):
            body = {"model": self.repo, "stream": False, "logprobs": True, "top_logprobs": 5, "keep_alive": "10m",
                    "options": {"temperature": temperature, "num_predict": max_new_tokens, "seed": seed + i},
                    "messages": [{"role": "user", "content": text, "images": [img]}]}
            r = self.http.post(f"{self.host}/api/chat", json=body, timeout=600)
            r.raise_for_status()
            r = r.json()
            if i == 0:
                self.last_raw_logprobs = r.get("logprobs")      # with top-k alternatives
            toks, lps, offs, pos = [], [], [], 0
            raw = b"".join(bytes(t.get("bytes") or t["token"].encode()) for t in r.get("logprobs") or [])
            for t in r.get("logprobs") or []:
                piece = bytes(t.get("bytes") or t["token"].encode()).decode("utf-8", "replace")
                toks.append(piece)
                lps.append(t["logprob"])
                offs.append((pos, pos + len(piece)))
                pos += len(piece)
            full = raw.decode("utf-8", "replace") if raw else r["message"]["content"]
            lead = len(full) - len(full.lstrip())
            gens.append(Generation(full.strip(), toks, lps, [(max(0, s - lead), max(0, e - lead)) for s, e in offs]))
        return gens

    def answer(self, image, prompt, context=None, **kw) -> Generation:
        return self.generate(image, prompt, context, temperature=0.0, n=1, **kw)[0]

    def sample(self, image, prompt, context=None, n=5, temperature=0.7, **kw) -> list[Generation]:
        return self.generate(image, prompt, context, temperature=temperature, n=n, seed=1000, **kw)

    def unload(self):
        """Free the GPU so a Transformers model can load."""
        self.http.post(f"{self.host}/api/generate", json={"model": self.repo, "keep_alive": 0}, timeout=60)


def load_mllm(name: str):
    return OllamaMLLM() if name == "qwen-ollama" else MLLM(name)
