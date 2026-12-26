"""How well can the label be guessed without looking at the image content?

A classifier that sees only file properties sets the bar every real model must
clear. If it already scores highly, a detector's score means little until the
same shortcut has been removed.
"""

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

RAW_FEATURES = [
    "is_jpeg",
    "is_png",
    "mode_rgb",
    "mode_rgba",
    "mode_grey",
    "width",
    "height",
    "aspect_ratio",
    "is_square",
    "log_file_size",
    "bytes_per_pixel",
    "jpeg_quality",
]
PROCESSED_FEATURES = ["log_file_size", "jpeg_quality"]


def raw_features(record: dict[str, Any]) -> list[float]:
    """File properties from the manifest. -1 marks a missing JPEG quality."""
    width, height = record["width"], record["height"]
    quality = record["jpeg_quality"]
    return [
        float(record["format"] == "JPEG"),
        float(record["format"] == "PNG"),
        float(record["color_mode"] == "RGB"),
        float(record["color_mode"] == "RGBA"),
        float(record["color_mode"] == "L"),
        float(width),
        float(height),
        width / height,
        float(width == height),
        math.log(record["file_size_bytes"]),
        record["file_size_bytes"] / (width * height),
        -1.0 if quality is None else float(quality),
    ]


def separability(labels: NDArray[np.int_], values: NDArray[np.float64]) -> float | None:
    """AUC of one feature, flipped so 0.5 means useless and 1.0 means perfect."""
    if len(set(labels.tolist())) < 2 or len(set(values.tolist())) < 2:
        return 0.5 if len(set(labels.tolist())) == 2 else None
    auc = float(roc_auc_score(labels, values))
    return round(max(auc, 1 - auc), 4)


def run_audit(
    train: tuple[NDArray[np.float64], NDArray[np.int_]],
    evaluations: dict[str, tuple[NDArray[np.float64], NDArray[np.int_]]],
    feature_names: list[str],
    seed: int,
) -> dict[str, Any]:
    """Fit a gradient-boosted classifier on file properties; score each set."""
    x_train, y_train = train
    # The default of 20 samples per leaf is kept for real datasets; tiny test
    # sets get a smaller minimum so the model can still split.
    leaf = max(1, min(20, len(y_train) // 20))
    model = HistGradientBoostingClassifier(min_samples_leaf=leaf, random_state=seed)
    model.fit(x_train, y_train)

    results: dict[str, Any] = {"train_samples": len(y_train), "features": feature_names}
    for name, (x, y) in evaluations.items():
        scores = model.predict_proba(x)[:, 1]
        both_labels = len(set(y.tolist())) == 2
        results[name] = {
            "samples": len(y),
            "auc": round(float(roc_auc_score(y, scores)), 4) if both_labels else None,
            "accuracy": round(float(accuracy_score(y, scores >= 0.5)), 4),
            "single_feature_separability": {
                feature: separability(y, x[:, i]) for i, feature in enumerate(feature_names)
            },
        }
    return results
