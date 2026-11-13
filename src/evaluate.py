"""Shared evaluation (Person B). Every model must use this file.

Computes: accuracy, balanced accuracy, per-class recall, melanoma recall,
macro F1, macro AUC, confusion matrix.

Call as: evaluate(y_true, y_pred, y_prob)
    y_true: (N,) int labels, y_pred: (N,) int predictions (= y_prob.argmax(1)),
    y_prob: (N, 8) softmax probabilities.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def evaluate(y_true, y_pred, y_prob=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal, nonzero lengths.")
    labels = list(range(8))
    results = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=labels,
            average="macro", zero_division=0
        )),
        "per_class_recall": recall_score(
            y_true, y_pred, labels=labels,
            average=None, zero_division=0
        ).tolist(),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
        "macro_auc": None,
    }
    # Melanoma is class index 0 (MEL); needed for Table A.
    results["melanoma_recall"] = results["per_class_recall"][0]
    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        if y_prob.shape != (len(y_true), 8):
            raise ValueError("y_prob must have shape (N, 8).")
        # AUC requires every class to be represented in y_true.
        if set(np.unique(y_true)) == set(labels):
            try:
                auc = roc_auc_score(
                    y_true, y_prob, labels=labels,
                    multi_class="ovr", average="macro"
                )
                if np.isfinite(auc):
                    results["macro_auc"] = float(auc)
            except ValueError:
                results["macro_auc"] = None
    return results