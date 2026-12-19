"""Metrics from proposal Sec. 6.3: detection (P/R/F1, AUROC, AUPRC), calibration (ECE, Brier,
reliability bins, high-confidence error rate), selective prediction (risk-coverage, AURC,
abstention precision) and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score


def detection(y_true_bad, p_bad, threshold=0.5) -> dict:
    """Binary hallucination detection; positive class = hallucinated / not supported."""
    y = np.asarray(y_true_bad).astype(int)
    p = np.asarray(p_bad, dtype=float)
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = {"precision": prec, "recall": rec, "f1": f1, "accuracy": float((pred == y).mean()),
           "positive_rate": float(y.mean())}
    if 0 < y.sum() < len(y):
        out["auroc"] = roc_auc_score(y, p)
        out["auprc"] = average_precision_score(y, p)
    return out


def three_way(y_true, probs) -> dict:
    """Supported / contradicted / unverifiable; probs shape [N, 3]."""
    y = np.asarray(y_true)
    pred = np.asarray(probs).argmax(1)
    per = f1_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(per.mean()),
            "f1_supported": per[0], "f1_contradicted": per[1], "f1_unverifiable": per[2]}


def ece(correct, conf, n_bins=15) -> float:
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability(correct, conf, n_bins=10) -> list[dict]:
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    return [{"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int((idx == b).sum()),
             "confidence": float(conf[idx == b].mean()), "accuracy": float(correct[idx == b].mean())}
            for b in range(n_bins) if (idx == b).any()]


def calibration(correct, conf, high=0.9) -> dict:
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    hi = conf >= high
    return {"ece": ece(correct, conf), "brier": float(((conf - correct) ** 2).mean()),
            "high_conf_error_rate": float((1 - correct[hi]).mean()) if hi.any() else float("nan"),
            "high_conf_fraction": float(hi.mean())}


def risk_coverage(correct, conf) -> dict:
    """Answer the most confident first; risk = error rate among answered."""
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    order = np.argsort(-conf, kind="stable")
    errs = 1 - correct[order]
    n = np.arange(1, len(errs) + 1)
    risk = np.cumsum(errs) / n
    coverage = n / len(errs)
    return {"coverage": coverage, "risk": risk, "aurc": float(np.trapezoid(risk, coverage))}


def abstention_precision(correct, abstained) -> float:
    """Share of abstentions that were on questions the model would have got wrong."""
    correct, abstained = np.asarray(correct, bool), np.asarray(abstained, bool)
    return float((~correct[abstained]).mean()) if abstained.any() else float("nan")


def selective(correct, conf, coverage_levels=(1.0, 0.9, 0.8, 0.7, 0.5)) -> dict:
    rc = risk_coverage(correct, conf)
    out = {"aurc": rc["aurc"]}
    for c in coverage_levels:
        k = max(1, int(round(c * len(rc["risk"]))))
        out[f"risk@{int(c * 100)}"] = float(rc["risk"][k - 1])
    return out


def bootstrap_ci(fn, *arrays, n=1000, seed=0, alpha=0.05):
    """Percentile CI for fn(*arrays) by resampling items with replacement."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(arrays[0]), len(arrays[0]))
        try:
            stats.append(fn(*[a[i] for a in arrays]))
        except ValueError:      # e.g. a resample with one class only
            continue
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(fn(*arrays)), float(lo), float(hi)
