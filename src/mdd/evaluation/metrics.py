"""Detection metrics, with bootstrap confidence intervals.

Scores are "probability of fake": higher means more likely fake, and label 1
means fake. The decision threshold is chosen on validation data and then frozen,
so test numbers are never tuned on the test set.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import roc_auc_score, roc_curve

Labels = NDArray[np.int_]
Scores = NDArray[np.float64]


@dataclass(frozen=True)
class Threshold:
    value: float
    method: str


def _arrays(labels: ArrayLike, scores: ArrayLike) -> tuple[Labels, Scores]:
    y = np.asarray(labels, dtype=np.int_)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("labels and scores must be 1-D arrays of the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 (real) or 1 (fake)")
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or infinite values")
    return y, s


def _both_classes(y: Labels) -> bool:
    return bool(y.min() == 0 and y.max() == 1)


def auc(labels: ArrayLike, scores: ArrayLike) -> float:
    y, s = _arrays(labels, scores)
    if not _both_classes(y):
        raise ValueError("AUC needs both real and fake samples")
    return float(roc_auc_score(y, s))


def eer(labels: ArrayLike, scores: ArrayLike) -> tuple[float, float]:
    """Equal error rate and the threshold where it occurs.

    EER is where the share of fakes missed equals the share of real images
    flagged. Between ROC points it is linearly interpolated.
    """
    y, s = _arrays(labels, scores)
    if not _both_classes(y):
        raise ValueError("EER needs both real and fake samples")
    fpr, tpr, thresholds = roc_curve(y, s)
    fnr = 1 - tpr
    difference = fpr - fnr  # rises from negative to positive along the curve
    i = int(np.argmax(difference >= 0))
    if i == 0 or difference[i] == 0:
        threshold = float(min(thresholds[i], s.max()))
        return float((fpr[i] + fnr[i]) / 2), threshold
    j = i - 1
    weight = -difference[j] / (difference[i] - difference[j])
    rate = fpr[j] + weight * (fpr[i] - fpr[j])
    upper = min(thresholds[j], s.max())
    threshold = upper + weight * (thresholds[i] - upper)
    return float(rate), float(threshold)


def choose_threshold(val_labels: ArrayLike, val_scores: ArrayLike) -> Threshold:
    """Pick the decision threshold on validation data (at the EER point)."""
    _, value = eer(val_labels, val_scores)
    return Threshold(value=value, method="validation_eer")


def at_threshold(labels: ArrayLike, scores: ArrayLike, threshold: float) -> dict[str, float]:
    """Accuracy, precision, recall and F1 for 'fake' at a fixed threshold."""
    y, s = _arrays(labels, scores)
    predicted = s >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def point_metrics(labels: ArrayLike, scores: ArrayLike, threshold: float) -> dict[str, float]:
    y, s = _arrays(labels, scores)
    return {"auc": auc(y, s), "eer": eer(y, s)[0], **at_threshold(y, s, threshold)}


def bootstrap(
    labels: ArrayLike,
    scores: ArrayLike,
    threshold: float,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Point estimate plus a percentile confidence interval for every metric.

    Real and fake samples are resampled separately, so every resample keeps
    the original class balance and both classes.
    """
    y, s = _arrays(labels, scores)
    estimate = point_metrics(y, s, threshold)
    rng = np.random.default_rng(seed)
    real, fake = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    draws: dict[str, list[float]] = {name: [] for name in estimate}
    for _ in range(resamples):
        idx = np.concatenate([rng.choice(real, len(real)), rng.choice(fake, len(fake))])
        for name, value in point_metrics(y[idx], s[idx], threshold).items():
            draws[name].append(value)
    tail = (1 - confidence) / 2 * 100
    return {
        name: {
            "value": round(estimate[name], 4),
            "low": round(float(np.percentile(draws[name], tail)), 4),
            "high": round(float(np.percentile(draws[name], 100 - tail)), 4),
        }
        for name in estimate
    }


def describe(result: dict[str, dict[str, float]], name: str) -> str:
    item = result[name]
    return f"{item['value']:.4f} [{item['low']:.4f}, {item['high']:.4f}]"


def summary_row(result: dict[str, Any]) -> dict[str, str]:
    return {name: describe(result, name) for name in result}
