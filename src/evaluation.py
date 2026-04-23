"""
Metric reporting for binary classification with class imbalance awareness.

"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def report(y_true, y_pred, y_proba=None, title: str = "") -> dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    prec_pos, rec_pos, f1_pos, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary"
    )
    f1_macro = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    out = {
        "accuracy": acc,
        "precision_pos": prec_pos,
        "recall_pos": rec_pos,
        "f1_pos": f1_pos,
        "f1_macro": f1_macro,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
    }

    if title:
        print(f"\n================  {title}  ================")
    print(f"  accuracy     : {acc:.4f}")
    print(f"  precision(+) : {prec_pos:.4f}")
    print(f"  recall(+)    : {rec_pos:.4f}")
    print(f"  F1 (+)       : {f1_pos:.4f}")
    print(f"  F1 macro     : {f1_macro:.4f}")
    if auc is not None:
        print(f"  ROC-AUC      : {auc:.4f}")
    print(f"  confusion    : [[TN={cm[0,0]}, FP={cm[0,1]}],")
    print(f"                  [FN={cm[1,0]}, TP={cm[1,1]}]]")
    return out


def compute_metrics_hf(eval_pred) -> dict[str, float]:
    """Callback for HF Trainer's compute_metrics."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs = _softmax(logits)[:, 1]
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_pos": f1_score(labels, preds, pos_label=1),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "roc_auc": roc_auc_score(labels, probs),
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=-1, keepdims=True)
