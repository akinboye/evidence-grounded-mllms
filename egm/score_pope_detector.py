"""Score POPE object claims with the trained grounding detector (proposal Sec. 6.1: POPE ->
detector accuracy). Each question "Is there a X in the image?" becomes the claim
"There is a X in the image."; truth: supported if label == yes, contradicted otherwise.

Output: runs/pope_detector_<tag>.jsonl  {split, question_id, p_sup, p_con, p_unv}
Usage: python -m egm.score_pope_detector --ckpt runs/det_syn_mhal/best.pt --tag syn_mhal
"""
from __future__ import annotations

import argparse
import json
import re

import torch
from PIL import Image
from transformers import AutoProcessor

from egm.models.detector import DetectorConfig, GroundingDetector
from egm.paths import DATA, RUNS

Q = re.compile(r"is there (an? |)(.+?) in the (image|picture)\??", re.I)


def claim_from_question(q: str) -> str:
    m = Q.search(q)
    obj = m.group(2) if m else q
    art = m.group(1) if m else ""
    return f"There is {art}{obj} in the image."


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splits", nargs="+", default=["random", "popular", "adversarial"])
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = DetectorConfig(**ck["config"])
    model = GroundingDetector(cfg).to(dev).eval()
    model.load_state_dict(ck["model"], strict=False)
    proc = AutoProcessor.from_pretrained(cfg.encoder)
    rows = [{**json.loads(l), "split": sp} for sp in args.splits
            for l in open(DATA / f"pope/output/coco/coco_pope_{sp}.json")]
    out = open(RUNS / f"pope_detector_{args.tag}.jsonl", "w")
    for i in range(0, len(rows), args.batch):
        b = rows[i:i + args.batch]
        imgs = [Image.open(DATA / "coco2014/val2014" / r["image"]).convert("RGB") for r in b]
        pix = proc.image_processor(imgs, return_tensors="pt")["pixel_values"].to(dev)
        t = proc.tokenizer([claim_from_question(r["text"]) for r in b], padding="max_length", truncation=True,
                           max_length=64, return_tensors="pt")
        ids = t["input_ids"].to(dev)
        pad = ids == proc.tokenizer.pad_token_id
        pad[:, 0] = False
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            feats = model.encode_images(pix)
            o = model(ids, pad, feats, torch.arange(len(b), device=dev))
        p = GroundingDetector.probs({k: v.float() for k, v in o.items()}).cpu().tolist()
        for r, pp in zip(b, p):
            out.write(json.dumps({"split": r["split"], "question_id": r["question_id"], "label": r["label"],
                                  "claim": claim_from_question(r["text"]), "p_sup": pp[0], "p_con": pp[1],
                                  "p_unv": pp[2]}) + "\n")
    print(f"scored {len(rows)} POPE claims -> runs/pope_detector_{args.tag}.jsonl")


if __name__ == "__main__":
    main()
