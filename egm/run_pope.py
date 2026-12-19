"""Run the drafting MLLM on POPE (proposal Sec. 6.1): answer, yes-probability, sampled answers.

Output: runs/pope_<model>.jsonl (one question per line, resumable).
Usage: python -m egm.run_pope --per-split 200 --samples 3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

from PIL import Image

from egm.mllm import load_mllm
from egm.paths import DATA, RUNS

SPLITS = ["random", "popular", "adversarial"]


def yes_prob(gen_logprobs_raw):
    """P(yes) / (P(yes)+P(no)) from the first token's top log-probs (Ollama format)."""
    if not gen_logprobs_raw:
        return None
    p = {"yes": 0.0, "no": 0.0}
    for t in gen_logprobs_raw[0].get("top_logprobs", []):
        w = t["token"].strip().lower().strip(".,")
        if w in p:
            p[w] += math.exp(t["logprob"])
    s = p["yes"] + p["no"]
    return p["yes"] / s if s > 0 else None


def parse(text):
    t = text.strip().lower()
    return "yes" if t.startswith("yes") else "no" if t.startswith("no") else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen-ollama")
    ap.add_argument("--per-split", type=int, default=200)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    m = load_mllm(args.model)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"pope_{args.model}.jsonl"
    done = {(r["split"], r["question_id"]) for r in map(json.loads, open(out))} if out.exists() else set()
    qs = []
    for sp in SPLITS:
        rows = [json.loads(l) for l in open(DATA / f"pope/output/coco/coco_pope_{sp}.json")]
        random.Random(args.seed).shuffle(rows)
        qs += [{**r, "split": sp} for r in rows[:args.per_split]]
    todo = [q for q in qs if (q["split"], q["question_id"]) not in done]
    print(f"{len(qs)} questions, {len(todo)} to run")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, q in enumerate(todo, 1):
            img = Image.open(DATA / "coco2014/val2014" / q["image"])
            prompt = q["text"] + " Answer yes or no."
            body_extra = {}
            # greedy answer with log-probs (OllamaMLLM keeps the raw top-k in .raw via a direct call)
            try:
                g = m.generate(img, prompt, max_new_tokens=3, temperature=0.0, n=1)[0]
                raw = getattr(m, "last_raw_logprobs", None)
                s = m.sample(img, prompt, n=args.samples, max_new_tokens=3) if args.samples else []
            except Exception as e:                      # one bad request must not stop the run
                print(f"  skipped {q['split']} {q['question_id']}: {str(e)[:120]}", flush=True)
                continue
            rec = {"split": q["split"], "question_id": q["question_id"], "image": q["image"], "question": q["text"],
                   "label": q["label"], "answer": parse(g.text), "answer_text": g.text,
                   "answer_logprob": g.logprobs[0] if g.logprobs else None, "p_yes": yes_prob(raw),
                   "samples": [parse(x.text) for x in s], **body_extra}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el / i:.1f} s/question, ~{(len(todo) - i) * el / i / 60:.0f} min left",
                      flush=True)


if __name__ == "__main__":
    main()
