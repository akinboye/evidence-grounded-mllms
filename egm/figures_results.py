"""Result figures for the report: POPE error analysis and the retrieval pilot.
Usage: python -m egm.figures_results  ->  results/fig_pope_errors.png, results/fig_rag.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from egm.paths import ROOT, RUNS

RES = ROOT / "results"
BLUE, ORANGE, GREY, GREEN = "#2a6fdb", "#e8833a", "#9aa0a6", "#2e9e6a"


def pope_errors():
    rs = [json.loads(l) for l in open(RUNS / "pope_qwen-ollama.jsonl")]
    rs = [r for r in rs if r["answer"] in ("yes", "no") and r.get("p_yes") is not None]
    conf = np.array([r["p_yes"] if r["answer"] == "yes" else 1 - r["p_yes"] for r in rs])
    ok = np.array([r["answer"] == r["label"] for r in rs])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    splits = ["random", "popular", "adversarial"]
    cells = {s: {k: 0 for k in ("TP", "FN", "FP", "TN")} for s in splits}
    for r in rs:
        k = {("yes", "yes"): "TP", ("yes", "no"): "FN", ("no", "yes"): "FP", ("no", "no"): "TN"}[(r["label"], r["answer"])]
        cells[r["split"]][k] += 1
    x = np.arange(3)
    w = 0.38
    fn = [cells[s]["FN"] for s in splits]
    fp = [cells[s]["FP"] for s in splits]
    ax[0].bar(x - w / 2, fn, w, color=BLUE, label='missed object ("no" when present)')
    ax[0].bar(x + w / 2, fp, w, color=ORANGE, label='hallucinated object ("yes" when absent)')
    for i in range(3):
        ax[0].text(x[i] - w / 2, fn[i] + 1, fn[i], ha="center", fontsize=9)
        ax[0].text(x[i] + w / 2, fp[i] + 1, fp[i], ha="center", fontsize=9)
    ax[0].set_xticks(x, splits)
    ax[0].set_ylabel("errors (of ~490 per split)")
    ax[0].set_title("(a) Error type by POPE split", fontsize=10)
    ax[0].set_ylim(0, max(fn) * 1.45)
    ax[0].legend(fontsize=8, frameon=False, loc="upper center", ncol=1)
    ax[0].spines[["top", "right"]].set_visible(False)
    bins = np.linspace(0.5, 1.0, 21)
    ax[1].hist(conf[ok], bins, color=GREY, alpha=0.8, density=True, label=f"correct (n={ok.sum()})")
    ax[1].hist(conf[~ok], bins, color=BLUE, alpha=0.7, density=True, label=f"wrong (n={(~ok).sum()})")
    ax[1].axvline(np.median(conf[~ok]), color=BLUE, ls="--", lw=1)
    ax[1].text(np.median(conf[~ok]) - 0.01, ax[1].get_ylim()[1] * 0.9, f"median wrong = {np.median(conf[~ok]):.2f}",
               ha="right", fontsize=8, color=BLUE)
    ax[1].set_xlabel("probability of the model's own answer")
    ax[1].set_ylabel("density")
    ax[1].set_title("(b) Confidence of correct vs wrong answers", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False, loc="upper left")
    ax[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "fig_pope_errors.png", dpi=170)
    plt.close(fig)


def rag():
    res = json.load(open(RES / "rag.json"))
    rs = [json.loads(l) for l in open(RUNS / "rag_qwen-ollama.jsonl")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    pol = res["policies"]
    rate = [p["retrieval_rate"] for p in pol]
    acc = [p["accuracy"] for p in pol]
    order = np.argsort(rate)
    ax[0].plot(np.array(rate)[order], np.array(acc)[order], color=GREY, lw=1, zorder=1)
    for p in pol:
        c = GREEN if p["policy"].startswith("retrieve if") else (GREY if p["policy"] == "never retrieve" else ORANGE)
        ax[0].scatter(p["retrieval_rate"], p["accuracy"], s=55, color=c, zorder=2)
        lab = p["policy"].replace("retrieve if confidence", "conf")
        ax[0].annotate(lab, (p["retrieval_rate"], p["accuracy"]), textcoords="offset points",
                       xytext=(6, 4) if p["policy"] == "never retrieve" else (5, -12), fontsize=8)
    ax[0].set_xlabel("share of questions that trigger retrieval")
    ax[0].set_ylabel("accuracy")
    ax[0].set_xlim(-0.05, 1.2)
    ax[0].set_title(f"(a) Retrieval policies on InfoSeek (n = {res['n']})", fontsize=10)
    ax[0].spines[["top", "right"]].set_visible(False)
    groups = {"right article\nretrieved": [r for r in rs if r["recall_at_k"]],
              "right article\nnot retrieved": [r for r in rs if not r["recall_at_k"]]}
    x = np.arange(2)
    w = 0.38
    no = [np.mean([r["no_rag_correct"] for r in g]) for g in groups.values()]
    yes = [np.mean([r["rag_correct"] for r in g]) for g in groups.values()]
    ax[1].bar(x - w / 2, no, w, color=GREY, label="no retrieval")
    ax[1].bar(x + w / 2, yes, w, color=GREEN, label="with retrieval")
    for i in range(2):
        ax[1].text(x[i] - w / 2, no[i] + 0.01, f"{no[i]:.2f}", ha="center", fontsize=9)
        ax[1].text(x[i] + w / 2, yes[i] + 0.01, f"{yes[i]:.2f}", ha="center", fontsize=9)
    ax[1].set_xticks(x, [f"{k}\n(n={len(v)})" for k, v in groups.items()])
    ax[1].set_ylabel("accuracy")
    ax[1].set_title("(b) Retrieval helps only when the evidence is relevant", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)
    ax[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "fig_rag.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    pope_errors()
    rag()
    print("wrote fig_pope_errors.png and fig_rag.png")
