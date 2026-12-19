"""RQ2 (calibrated uncertainty) and RQ4 (abstention) on POPE with the drafting MLLM.

Signals per answer (proposal Sec. 5.3):
  token      probability the MLLM gives its own answer (from first-token log-probs)
  consist    share of sampled answers that agree with the greedy answer
  detector   grounding detector's probability that the answer is grounded:
             p_sup if the answer is "yes", 1 - p_sup if "no"
Each single signal is calibrated with Platt scaling; the combiner is a logistic regression
over all signals. Fit on POPE random + popular, tested on POPE adversarial (held out).

Usage: python -m egm.analyze_uncertainty --detector-tag syn_mhal
Writes results/uncertainty.json, results/uncertainty_table.md and figures.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from egm import metrics
from egm.paths import ROOT, RUNS

RES = ROOT / "results"


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load(model, det_tag):
    q = {(r["split"], r["question_id"]): r for r in map(json.loads, open(RUNS / f"pope_{model}.jsonl"))}
    if det_tag:
        for r in map(json.loads, open(RUNS / f"pope_detector_{det_tag}.jsonl")):
            if (r["split"], r["question_id"]) in q:
                q[(r["split"], r["question_id"])]["p_sup"] = r["p_sup"]
    rows = [r for r in q.values() if r["answer"] in ("yes", "no") and r.get("p_yes") is not None]
    out = []
    for r in rows:
        yes = r["answer"] == "yes"
        feat = {"token": r["p_yes"] if yes else 1 - r["p_yes"],
                "answer_prior": 0.9 if yes else 0.1,     # control: which answer was given, nothing else
                "consist": np.mean([s == r["answer"] for s in r["samples"]]) if r["samples"] else 1.0}
        if "p_sup" in r:
            feat["detector"] = r["p_sup"] if yes else 1 - r["p_sup"]
        out.append({**r, **feat, "correct": int(r["answer"] == r["label"])})
    return out


def X(rows, names):
    cols = []
    for n in names:
        v = np.array([r[n] for r in rows], float)
        cols.append(logit(v) if n != "consist" else v)
    return np.stack(cols, 1)


def evaluate(y, conf):
    out = {**metrics.calibration(y, conf), **metrics.selective(y, conf)}
    err = 1 - y
    if 0 < err.sum() < len(err):
        d = metrics.detection(err, 1 - conf)
        out["auroc_error"], out["auprc_error"] = d["auroc"], d["auprc"]
        out["auroc_ci"] = metrics.bootstrap_ci(lambda e, c: metrics.detection(e, c)["auroc"], err, 1 - conf, n=500)[1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen-ollama")
    ap.add_argument("--detector-tag")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    rows = load(args.model, args.detector_tag)
    train = [r for r in rows if r["split"] != "adversarial"]
    test = [r for r in rows if r["split"] == "adversarial"]
    yt, ye = np.array([r["correct"] for r in train]), np.array([r["correct"] for r in test])

    base = {"n_train": len(train), "n_test": len(test), "mllm": args.model}
    for sp in ("random", "popular", "adversarial"):
        rs = [r for r in rows if r["split"] == sp]
        acc = np.mean([r["correct"] for r in rs])
        yes = np.mean([r["answer"] == "yes" for r in rs])
        tp = sum(r["answer"] == "yes" and r["label"] == "yes" for r in rs)
        prec = tp / max(1, sum(r["answer"] == "yes" for r in rs))
        rec = tp / max(1, sum(r["label"] == "yes" for r in rs))
        base[sp] = {"n": len(rs), "accuracy": acc, "f1": 2 * prec * rec / max(1e-9, prec + rec), "yes_ratio": yes,
                    "hallucination_rate": float(np.mean([r["answer"] == "yes" and r["label"] == "no" for r in rs]))}

    names = ["token", "consist"] + (["detector"] if args.detector_tag else [])
    results = {"baseline": base, "signals": {}}
    for n in names:                                    # raw (uncalibrated) single signals
        results["signals"][f"{n} (raw)"] = evaluate(ye, np.array([r[n] for r in test], float))
    for n in names:                                    # Platt-calibrated single signals
        lr = LogisticRegression().fit(X(train, [n]), yt)
        results["signals"][f"{n} (calibrated)"] = evaluate(ye, lr.predict_proba(X(test, [n]))[:, 1])
    combos = [["token", "consist"], ["token", "answer_prior"]] + (
        [["token", "detector"], ["token", "answer_prior", "detector"], names] if args.detector_tag else [])
    conf_by = {}
    for c in combos:
        lr = LogisticRegression().fit(X(train, c), yt)
        p = lr.predict_proba(X(test, c))[:, 1]
        key = "combined: " + " + ".join(c)
        results["signals"][key] = evaluate(ye, p)
        results["signals"][key]["weights"] = dict(zip(c, lr.coef_[0].round(3).tolist()))
        conf_by[key] = p
    best_key = "combined: " + " + ".join(names)
    if args.detector_tag:
        best_key = "combined: token + answer_prior + detector"
    best = conf_by.get(best_key, next(iter(conf_by.values())))

    # RQ4: abstention policy -- answer only above a threshold; report accuracy vs coverage
    pol = []
    for tau in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95):
        ans = best >= tau
        pol.append({"threshold": tau, "coverage": float(ans.mean()),
                    "accuracy_answered": float(ye[ans].mean()) if ans.any() else float("nan"),
                    "errors_answered": int((1 - ye[ans]).sum()), "abstained": int((~ans).sum()),
                    "abstention_precision": metrics.abstention_precision(ye, ~ans)})
    results["abstention"] = {"confidence": best_key, "policy": pol}
    tag = args.detector_tag or "none"
    json.dump(results, open(RES / f"uncertainty_{tag}.json", "w"), indent=1, default=float)

    # markdown table
    L = ["| Confidence signal | AUROC (error) | 95% CI | AUPRC (error) | ECE | Brier | AURC | Risk@80% |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in results["signals"].items():
        ci = v.get("auroc_ci", (float("nan"),) * 2)
        L.append(f"| {k} | {v.get('auroc_error', float('nan')):.3f} | {ci[0]:.3f}-{ci[1]:.3f} | "
                 f"{v.get('auprc_error', float('nan')):.3f} | {v['ece']:.3f} | {v['brier']:.3f} | {v['aurc']:.3f} | "
                 f"{v['risk@80']:.3f} |")
    L += ["", "| Threshold | Coverage | Accuracy on answered | Errors | Abstained | Abstention precision |",
          "|---|---|---|---|---|---|"]
    for p in pol:
        L.append(f"| {p['threshold']:.2f} | {p['coverage']:.3f} | {p['accuracy_answered']:.3f} | {p['errors_answered']} "
                 f"| {p['abstained']} | {p['abstention_precision']:.3f} |")
    open(RES / f"uncertainty_table_{tag}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps(base, indent=1, default=float))

    # figures: risk-coverage and reliability
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    keep = [f"{n} (calibrated)" for n in names] + [k for k in conf_by if k in (
        "combined: token + answer_prior", "combined: token + answer_prior + detector")]
    for k in keep:
        conf = conf_by.get(k)
        if conf is None:
            lr = LogisticRegression().fit(X(train, [k.split(" ")[0]]), yt)
            conf = lr.predict_proba(X(test, [k.split(" ")[0]]))[:, 1]
        rc = metrics.risk_coverage(ye, conf)
        ax[0].plot(rc["coverage"], rc["risk"], label=f"{k} (AURC {rc['aurc']:.3f})")
    ax[0].set(xlabel="Coverage", ylabel="Risk (error rate on answered)", title="Risk-coverage, POPE adversarial")
    ax[0].legend(fontsize=7, loc="upper left", frameon=False)
    ax[0].set_ylim(0, 0.3)
    rel = metrics.reliability(ye, best)
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].plot([b["confidence"] for b in rel], [b["accuracy"] for b in rel], "o-", label=best_key)
    ax[1].set(xlabel="Confidence", ylabel="Accuracy", title="Reliability (combined)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / f"uncertainty_{tag}.png", dpi=150)
    print(f"wrote {RES / 'uncertainty_table.md'} and uncertainty.png")


if __name__ == "__main__":
    main()
