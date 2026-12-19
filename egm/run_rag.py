"""RQ3 pilot: uncertainty-triggered retrieval on InfoSeek with Qwen2.5-VL-7B (proposal Sec. 5.4).

For each question:
  1. no-RAG answer (greedy) with confidence = mean token probability
  2. entity identification by the MLLM (the image is a lookup key, never evidence)
  3. text retrieval: query = identified entity + question, top-3 passages from the 2022 Wikipedia
     subset (MiniLM sentence embeddings, FAISS inner product)
  4. RAG answer with the passages as context
Policies compared: never retrieve, always retrieve, retrieve only when confidence < tau.

Output: runs/rag_qwen-ollama.jsonl, results/rag.json, results/rag_table.md
Usage: python -m egm.run_rag --n 150
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time

import numpy as np
from PIL import Image

from egm.paths import DATA, ROOT, RUNS

RES = ROOT / "results"
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def correct(pred: str, q: dict) -> bool:
    p = pred.lower().strip()
    for ev in q["answer_eval"]:
        if isinstance(ev, dict) and "range" in ev:
            for m in NUM.findall(p):
                try:
                    v = float(m.replace(",", ""))
                except ValueError:
                    continue
                if ev["range"][0] <= v <= ev["range"][1]:
                    return True
        elif isinstance(ev, str) and ev.lower() in p:
            return True
    return any(a.lower() in p for a in q["answer"] if isinstance(a, str) and len(a) > 1)


def passages():
    out = []
    for l in open(DATA / "infoseek/wiki_2022_subset.jsonl", encoding="utf-8"):
        r = json.loads(l)
        for para in r["paragraphs"]:
            words = para.split()
            for i in range(0, len(words), 120):
                chunk = " ".join(words[i:i + 120])
                if len(chunk) > 40:
                    out.append({"entity": r["wikidata_id"], "title": r["title"], "text": f"{r['title']}: {chunk}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import faiss
    from sentence_transformers import SentenceTransformer

    from egm.mllm import load_mllm

    ps = passages()
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    t0 = time.time()
    E = enc.encode([p["text"] for p in ps], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    index = faiss.IndexFlatIP(E.shape[1])
    index.add(E.astype("float32"))
    print(f"indexed {len(ps)} passages from the 2022 Wikipedia subset in {time.time() - t0:.0f}s")

    have = {json.loads(l)["wikidata_id"] for l in open(DATA / "infoseek/wiki_2022_subset.jsonl", encoding="utf-8")}
    qs = [json.loads(l) for l in open(DATA / "infoseek/infoseek_val_subset.jsonl")]
    qs = [q for q in qs if q["entity_id"] in have and q["image_file"]]
    random.Random(args.seed).shuffle(qs)
    qs = qs[:args.n]
    m = load_mllm("qwen-ollama")
    out = RUNS / "rag_qwen-ollama.jsonl"
    done = {json.loads(l)["data_id"] for l in open(out)} if out.exists() else set()
    instr = " Answer with a short phrase or a number only."
    with open(out, "a", encoding="utf-8") as f:
        for i, q in enumerate([q for q in qs if q["data_id"] not in done], 1):
            img = Image.open(DATA / "infoseek/images" / q["image_file"]).convert("RGB")
            try:
                t = time.time()
                g0 = m.answer(img, q["question"] + instr, max_new_tokens=24)
                t_no = time.time() - t
                ent = m.answer(img, "What is the specific name of the main subject of this image (the species, "
                                    "landmark, building, vehicle model or object)? Answer with the name only.",
                               max_new_tokens=16).text
                qv = enc.encode([f"{ent} {q['question']}"], normalize_embeddings=True).astype("float32")
                _, idx = index.search(qv, args.k)
                hits = [ps[j] for j in idx[0]]
                ctx = "Evidence passages:\n" + "\n".join(f"[{n + 1}] {h['text']}" for n, h in enumerate(hits))
                t = time.time()
                g1 = m.answer(img, q["question"] + " Use the evidence if it is about the subject of the image." + instr,
                              context=ctx, max_new_tokens=24)
                t_rag = time.time() - t
            except Exception as e:
                print("  skipped", q["data_id"], str(e)[:100])
                continue
            conf = math.exp(sum(g0.logprobs) / len(g0.logprobs)) if g0.logprobs else 0.0
            rec = {"data_id": q["data_id"], "question": q["question"], "gold": q["answer"], "entity": q["entity_text"],
                   "entity_pred": ent, "no_rag": g0.text, "no_rag_conf": conf, "no_rag_correct": correct(g0.text, q),
                   "rag": g1.text, "rag_correct": correct(g1.text, q),
                   "retrieved": [h["title"] for h in hits], "recall_at_k": any(h["entity"] == q["entity_id"] for h in hits),
                   "t_no_rag": t_no, "t_rag": t_rag}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"  {i} done", flush=True)
    m.unload()
    summarize(out)


def summarize(path):
    rs = [json.loads(l) for l in open(path)]
    no = np.array([r["no_rag_correct"] for r in rs], float)
    yes = np.array([r["rag_correct"] for r in rs], float)
    conf = np.array([r["no_rag_conf"] for r in rs])
    rec = np.array([r["recall_at_k"] for r in rs], float)
    t_no, t_rag = np.mean([r["t_no_rag"] for r in rs]), np.mean([r["t_rag"] for r in rs])
    rows = [{"policy": "never retrieve", "accuracy": no.mean(), "retrieval_rate": 0.0, "latency_s": t_no},
            {"policy": "always retrieve", "accuracy": yes.mean(), "retrieval_rate": 1.0, "latency_s": t_no + t_rag}]
    for tau in (0.5, 0.7, 0.9):
        trig = conf < tau
        acc = np.where(trig, yes, no).mean()
        rows.append({"policy": f"retrieve if confidence < {tau}", "accuracy": acc, "retrieval_rate": trig.mean(),
                     "latency_s": t_no + trig.mean() * t_rag})
    helped = int(((yes == 1) & (no == 0)).sum())
    hurt = int(((yes == 0) & (no == 1)).sum())
    res = {"n": len(rs), "recall_at_3": rec.mean(),
           "rag_acc_when_recalled": float(yes[rec == 1].mean()) if (rec == 1).any() else None,
           "rag_acc_when_missed": float(yes[rec == 0].mean()) if (rec == 0).any() else None,
           "helped": helped, "hurt": hurt, "policies": rows,
           "entity_id_acc": float(np.mean([r["entity"].lower() in r["entity_pred"].lower() or
                                           r["entity_pred"].lower() in r["entity"].lower() for r in rs]))}
    RES.mkdir(exist_ok=True)
    json.dump(res, open(RES / "rag.json", "w"), indent=1, default=float)
    L = ["| Policy | Accuracy | Retrieval rate | Latency (s/question) |", "|---|---|---|---|"]
    L += [f"| {r['policy']} | {r['accuracy']:.3f} | {r['retrieval_rate']:.2f} | {r['latency_s']:.2f} |" for r in rows]
    L += ["", f"n = {len(rs)}; recall@3 = {rec.mean():.3f}; retrieval helped {helped}, hurt {hurt}; "
              f"RAG accuracy when the right article was retrieved {res['rag_acc_when_recalled']}, "
              f"when it was not {res['rag_acc_when_missed']}; entity identification {res['entity_id_acc']:.3f}"]
    open(RES / "rag_table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
