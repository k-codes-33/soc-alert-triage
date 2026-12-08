"""Metrics framed for a SOC: how much analyst workload is saved at a fixed detection rate."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def recall_at_fpr(y, s, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= max_fpr].max())


def threshold_for_recall(y, s, target_recall: float) -> float:
    """Highest score threshold that still catches >= target_recall of true attacks."""
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    k = int(np.searchsorted(tp / y.sum(), target_recall - 1e-12)) + 1
    return float(s[order][min(k, len(s)) - 1])


def at_threshold(y, s, thr: float) -> dict:
    y, s = np.asarray(y), np.asarray(s)
    flagged = s >= thr
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    return {
        "threshold": thr,
        "recall": tp / max(1, int(y.sum())),
        "precision": tp / max(1, tp + fp),
        "false_positive_rate": fp / max(1, int((y == 0).sum())),
        "workload_reduction": 1.0 - float(flagged.mean()),  # share of alerts analysts can skip
    }


def evaluate(y, s, thr: float) -> dict:
    out = {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
           "recall_at_1pct_fpr": recall_at_fpr(y, s, 0.01),
           "n_test": int(len(y)), "n_attacks_test": int(np.sum(y))}
    out.update(at_threshold(y, s, thr))
    return out


def per_type_recall(types, s, thr: float, min_n: int = 30) -> dict:
    """Recall for each attack type separately. Aggregate recall hides the attacks a model misses;
    types with fewer than min_n test rows are flagged unreliable rather than hidden."""
    types, s = np.asarray(types), np.asarray(s)
    out = {}
    for t in sorted(set(types.tolist()) - {"benign"}):
        m = types == t
        n = int(m.sum())
        out[t] = {"n": n, "recall": float((s[m] >= thr).mean()), "reliable": n >= min_n}
    return out
