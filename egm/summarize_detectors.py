"""Detector result figure (per-type accuracy, transfer) and POPE detector accuracy table.
Usage: python -m egm.summarize_detectors
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from egm import metrics
from egm.paths import ROOT, RUNS

RES = ROOT / "results"
NAMES = {"det_syn": "Synthetic", "det_claim_only": "Synthetic, claim only", "det_mhal": "M-HalDetect only",
         "det_syn_mhal": "Synthetic → M-HalDetect"}


def main():
    ev = {k: json.load(open(RUNS / k / "eval.json")) for k in NAMES if (RUNS / k / "eval.json").exists()}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    types = ["object", "count", "attribute", "relation", "unverifiable"]
    keys = [k for k in ("det_syn", "det_claim_only", "det_syn_mhal") if k in ev]
    w = 0.8 / max(1, len(keys))
    for i, k in enumerate(keys):
        acc = [ev[k]["synthetic_test"]["by_type_acc"].get(t, np.nan) for t in types]
        ax[0].bar(np.arange(5) + (i - (len(keys) - 1) / 2) * w, acc, w, label=NAMES[k])
    ax[0].set_xticks(range(5), types)
    ax[0].set(ylim=(0, 1), ylabel="accuracy (supported vs not)", title="(a) Held-out synthetic claims by type")
    ax[0].axhline(0.5, color="k", lw=0.6, ls=":")
    ax[0].legend(fontsize=8)
    ks = [k for k in NAMES if k in ev]
    au = [ev[k]["mhaldetect_test"]["not_supported"].get("auroc", np.nan) for k in ks]
    ax[1].bar(range(len(ks)), au, color=["#3b6fb6", "#7f8c8d", "#d68910", "#2e8b57"][:len(ks)])
    for i, v in enumerate(au):
        ax[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax[1].set_xticks(range(len(ks)), [NAMES[k].replace(" → ", "\n→ ") for k in ks], fontsize=8)
    ax[1].set(ylim=(0.4, 1), ylabel="AUROC (not supported)", title="(b) Real MLLM outputs: M-HalDetect test")
    ax[1].axhline(0.5, color="k", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(RES / "fig_detector_results.png", dpi=170)

    rows = []
    for tag, name in (("syn", "Synthetic"), ("syn_mhal", "Synthetic → M-HalDetect")):
        p = RUNS / f"pope_detector_{tag}.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(l) for l in open(p)]
        for sp in ("random", "popular", "adversarial"):
            rs = [r for r in recs if r["split"] == sp]
            y = np.array([r["label"] == "no" for r in rs])
            s = 1 - np.array([r["p_sup"] for r in rs])
            d = metrics.detection(y, s)
            rows.append({"detector": name, "split": sp, "accuracy": d["accuracy"], "f1": d["f1"], "auroc": d["auroc"]})
    json.dump(rows, open(RES / "pope_detector.json", "w"), indent=1, default=float)
    for r in rows:
        print(r)
    print("wrote fig_detector_results.png and pope_detector.json")


if __name__ == "__main__":
    main()
