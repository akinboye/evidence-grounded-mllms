"""Image-grouped batches for the detector: each image is encoded once for all its claims."""
from __future__ import annotations

import gzip
import json
import random

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from egm.paths import DATA, PROCESSED


def read_jsonl(name_or_path):
    p = PROCESSED / f"{name_or_path}.jsonl.gz" if "/" not in str(name_or_path) and "\\" not in str(name_or_path) \
        else name_or_path
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


class ClaimImageDataset(Dataset):
    def __init__(self, records, max_claims=None, seed=0):
        self.records, self.max_claims, self.rng = records, max_claims, random.Random(seed)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        claims = r["claims"]
        if self.max_claims and len(claims) > self.max_claims:
            claims = self.rng.sample(claims, self.max_claims)
        img = Image.open(DATA / r["image"]).convert("RGB")
        return {"image": img, "claims": claims, "context": r.get("context"), "conflicts": r.get("conflicts", []),
                "id": r.get("coco_id")}


class Collate:
    def __init__(self, processor, max_len=64):
        self.proc, self.max_len = processor, max_len

    def _tok(self, texts):
        t = self.proc.tokenizer(texts, padding="max_length", truncation=True, max_length=self.max_len,
                                return_tensors="pt")
        ids = t["input_ids"]
        pad = ids == self.proc.tokenizer.pad_token_id
        pad[:, 0] = False                               # never fully masked
        return ids, pad

    def __call__(self, batch):
        pixel = self.proc.image_processor([b["image"] for b in batch], return_tensors="pt")["pixel_values"]
        texts, labels, img_idx, types, ctx = [], [], [], [], []
        c_texts, c_labels, c_idx = [], [], []
        for i, b in enumerate(batch):
            for c in b["claims"]:
                texts.append(c["text"])
                labels.append(c["label"])
                types.append(c["type"])
                img_idx.append(i)
                ctx.append(b["context"] or "")
            for c in b["conflicts"]:
                c_texts.append(c["context"])
                c_labels.append(c["conflict"])
                c_idx.append(i)
        out = {"pixel_values": pixel, "labels": torch.tensor(labels), "img_index": torch.tensor(img_idx),
               "types": types, "ids": [b["id"] for b in batch]}
        out["claim_ids"], out["claim_pad"] = self._tok(texts)
        if any(ctx):
            out["ctx_ids"], out["ctx_pad"] = self._tok(ctx)
        if c_texts:
            out["conf_ids"], out["conf_pad"] = self._tok(c_texts)
            out["conf_labels"] = torch.tensor(c_labels, dtype=torch.float)
            out["conf_index"] = torch.tensor(c_idx)
        return out


def make_loader(records, processor, batch_size, shuffle, max_claims=None, workers=2, seed=0):
    return DataLoader(ClaimImageDataset(records, max_claims, seed), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, collate_fn=Collate(processor), persistent_workers=workers > 0,
                      pin_memory=True)
