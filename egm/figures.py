"""Methodology figures for the write-up (results/fig_*.png).
Usage: python -m egm.figures
"""
from __future__ import annotations

import gzip
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
from PIL import Image

from egm.paths import DATA, PROCESSED, ROOT

RES = ROOT / "results"
BLUE, GREEN, RED, GREY, AMBER = "#3b6fb6", "#2e8b57", "#c0392b", "#7f8c8d", "#d68910"


def box(ax, x, y, w, h, text, fc="#ffffff", ec="#555555", fs=9, bold=False):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, text=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2))
    if text:
        ax.text((x1 + x2) / 2 + 0.01, (y1 + y2) / 2, text, fontsize=8, color="#444444")


def framework():
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
    box(ax, 0.30, 0.90, 0.40, 0.07, "Inputs: image, text context, question")
    box(ax, 0.30, 0.77, 0.40, 0.08, "Drafting MLLM\nQwen2.5-VL-7B (LLaVA-1.5 planned)")
    box(ax, 0.30, 0.63, 0.40, 0.09, "Claim splitter + grounding detector (RQ1)\nSigLIP + cross-attention\nsupported / contradicted / unverifiable",
        fc="#e8f0fb", ec=BLUE, bold=True)
    box(ax, 0.30, 0.50, 0.40, 0.08, "Uncertainty estimator (RQ2)\ntoken prob. + sampling consistency + detector",
        fc="#e8f0fb", ec=BLUE, bold=True)
    ax.add_patch(mp.Polygon([[0.5, 0.45], [0.62, 0.38], [0.5, 0.31], [0.38, 0.38]], fc="white", ec="#555"))
    ax.text(0.5, 0.38, "Confidence?", ha="center", va="center", fontsize=9)
    box(ax, 0.03, 0.12, 0.25, 0.08, "Answer\n+ confidence score")
    box(ax, 0.375, 0.12, 0.25, 0.08, "Abstain\nstate what is missing")
    box(ax, 0.72, 0.34, 0.26, 0.09, "Multimodal RAG (RQ3)\nimage crops / OCR,\nWikipedia, charts")
    for y1, y2 in ((0.90, 0.85), (0.77, 0.72), (0.63, 0.58), (0.50, 0.45)):
        arrow(ax, 0.5, y1, 0.5, y2)
    arrow(ax, 0.38, 0.38, 0.155, 0.20, "high")
    arrow(ax, 0.5, 0.31, 0.5, 0.20, "low")
    arrow(ax, 0.62, 0.38, 0.72, 0.385, "medium")
    ax.annotate("", (0.70, 0.81), (0.85, 0.43), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3,
                                                                connectionstyle="arc3,rad=0.3"))
    ax.text(0.86, 0.63, "regenerate and\nre-verify (RQ4),\nat most 2 rounds", fontsize=8, color=AMBER)
    pass
    fig.savefig(RES / "fig_framework.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def detector():
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
    box(ax, 0.02, 0.72, 0.18, 0.12, "Image\n(224x224)")
    box(ax, 0.02, 0.45, 0.18, 0.12, "Claim\n\"The car is red.\"")
    box(ax, 0.02, 0.18, 0.18, 0.12, "Context\n(question, report,\nretrieved text)")
    box(ax, 0.27, 0.72, 0.20, 0.12, "SigLIP vision\nencoder (frozen)\n196 patch tokens", fc="#eeeeee")
    box(ax, 0.27, 0.45, 0.20, 0.12, "SigLIP text\nencoder (frozen)", fc="#eeeeee")
    box(ax, 0.27, 0.18, 0.20, 0.12, "SigLIP text\nencoder (frozen)", fc="#eeeeee")
    box(ax, 0.54, 0.35, 0.20, 0.40, "Fusion (trainable)\n2 layers:\nclaim self-attention\n+ cross-attention to\nimage patches and\ncontext tokens\n+ feed-forward",
        fc="#e8f0fb", ec=BLUE, bold=True)
    box(ax, 0.80, 0.66, 0.19, 0.12, "h_sup: supported\nvs not supported", fc="#eaf7ef", ec=GREEN)
    box(ax, 0.80, 0.44, 0.19, 0.12, "h_con: contradicted\nvs unverifiable", fc="#fbeaea", ec=RED)
    box(ax, 0.80, 0.22, 0.19, 0.12, "h_conflict:\nevidence-conflict flag", fc="#fdf2e3", ec=AMBER)
    for y in (0.78, 0.51, 0.24):
        arrow(ax, 0.20, y, 0.27, y)
    arrow(ax, 0.47, 0.78, 0.54, 0.65)
    arrow(ax, 0.47, 0.51, 0.54, 0.55)
    arrow(ax, 0.47, 0.24, 0.54, 0.45)
    for y in (0.72, 0.50, 0.28):
        arrow(ax, 0.74, 0.55, 0.80, y)
    ax.text(0.5, 0.05, "p(sup) = s(h_sup);  p(con) = (1 - p(sup)) s(h_con);  p(unv) = (1 - p(sup)) (1 - s(h_con))",
            ha="center", fontsize=9, style="italic")
    pass
    fig.savefig(RES / "fig_detector.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def synthetic_example():
    recs = [json.loads(l) for l in gzip.open(PROCESSED / "synthetic_val.jsonl.gz", "rt", encoding="utf-8")]
    ann = {}
    for l in gzip.open(PROCESSED / "annotations_subset.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(l)
        ann[r["coco_id"]] = r
    ex = next(r for r in recs[5:] if len(r["claims"]) >= 12 and r["coco_id"] in ann)
    img = Image.open(DATA / ex["image"]).convert("RGB")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax[0].imshow(img)
    for a in ann[ex["coco_id"]]["coco"]:
        x, y, w, h = a["bbox"]
        ax[0].add_patch(mp.Rectangle((x, y), w, h, fill=False, ec="yellow", lw=1.5))
        ax[0].text(x, y - 3, a["category"], color="black", fontsize=7, backgroundcolor="yellow")
    ax[0].axis("off")
    ax[0].set_title(f"COCO train2014 image {ex['coco_id']} with COCO boxes", fontsize=9)
    ax[1].axis("off")
    col = {0: GREEN, 1: RED, 2: GREY}
    lab = {0: "SUPPORTED", 1: "CONTRADICTED", 2: "UNVERIFIABLE"}
    for i, c in enumerate(sorted(ex["claims"], key=lambda c: c["label"])[:16]):
        ax[1].text(0.0, 0.97 - i * 0.06, f"{lab[c['label']]:<13}", color=col[c["label"]], fontsize=8.5,
                   family="monospace", fontweight="bold", va="top")
        ax[1].text(0.32, 0.97 - i * 0.06, f"[{c['type']}] {c['text']}", fontsize=8.5, va="top")
    pass
    fig.savefig(RES / "fig_synthetic_example.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def dataset_charts():
    types = Counter()
    for l in gzip.open(PROCESSED / "synthetic_train.jsonl.gz", "rt", encoding="utf-8"):
        for c in json.loads(l)["claims"]:
            types[(c["type"], c["label"])] += 1
    mh = {}
    for sp in ("train", "dev", "test"):
        c = Counter()
        for l in gzip.open(PROCESSED / f"mhaldetect_{sp}.jsonl.gz", "rt", encoding="utf-8"):
            for cl in json.loads(l)["claims"]:
                c["supported" if cl["label"] == 0 else "not supported"] += 1
        mh[sp] = c
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    kinds = ["object", "count", "attribute", "relation", "unverifiable"]
    for lab, colr, off, name in ((0, GREEN, -0.27, "supported"), (1, RED, 0, "contradicted"), (2, GREY, 0.27, "unverifiable")):
        ax[0].bar([i + off for i in range(5)], [types[(k, lab)] / 1000 for k in kinds], 0.27, color=colr, label=name)
    ax[0].set_xticks(range(5), kinds, fontsize=8)
    ax[0].set(ylabel="claims (thousands)", title="(a) Phase 1 synthetic claims (train, 18K images)")
    ax[0].legend(fontsize=8)
    sps = ["train", "dev", "test"]
    ax[1].bar(sps, [mh[s]["supported"] / 1000 for s in sps], color=GREEN, label="supported (accurate)")
    ax[1].bar(sps, [mh[s]["not supported"] / 1000 for s in sps], bottom=[mh[s]["supported"] / 1000 for s in sps],
              color=RED, label="not supported (inaccurate)")
    ax[1].set(ylabel="segments (thousands)", title="(b) M-HalDetect splits (Phase 2)")
    ax[1].legend(fontsize=8)
    bench = {"POPE": 3000, "AMBER\n(queries)": 15220, "Hallusion-\nBench": 1129, "MHaluBench\n(img-to-text)": 200 * 2,
             "InfoSeek\nsubset": 2000, "ChartQA\nval+test": 1920, "RDD2022\nUS images": 4805}
    ax[2].bar(range(len(bench)), list(bench.values()), color=BLUE)
    ax[2].set_xticks(range(len(bench)), list(bench.keys()), fontsize=7)
    ax[2].set_yscale("log")
    ax[2].set(ylabel="items (log scale)", title="(c) Evaluation and case-study data")
    pass
    fig.tight_layout()
    fig.savefig(RES / "fig_datasets.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    RES.mkdir(exist_ok=True)
    framework()
    detector()
    dataset_charts()
    synthetic_example()
    print("figures written to", RES)


if __name__ == "__main__":
    main()
