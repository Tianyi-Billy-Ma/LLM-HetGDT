"""Macro-F1 and GMean (Sec. 4.2), reported in percent like the paper."""

import numpy as np
from sklearn.metrics import f1_score, recall_score


def gmean(y_true, y_pred) -> float:
    """Geometric mean of per-class recall; binary case = sqrt(TPR * TNR)."""
    rec = recall_score(y_true, y_pred, average=None, labels=np.unique(y_true))
    return float(np.prod(rec) ** (1 / len(rec)))


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "macro_f1": 100 * float(f1_score(y_true, y_pred, average="macro")),
        "gmean": 100 * gmean(y_true, y_pred),
    }
