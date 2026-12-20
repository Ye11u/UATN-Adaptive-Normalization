from __future__ import annotations

import numpy as np


def classification_metrics(y_true: list[int], y_pred: list[int], num_classes: int) -> dict[str, float]:
    y, p = np.asarray(y_true), np.asarray(y_pred)
    per_class = []
    for c in range(num_classes):
        mask = y == c
        per_class.append(float((p[mask] == c).mean()) if mask.any() else np.nan)
    finite = np.asarray(per_class)[~np.isnan(per_class)]
    return {
        "accuracy": float((y == p).mean()),
        "balanced_accuracy": float(finite.mean()),
        "worst_class_accuracy": float(finite.min()),
    }

