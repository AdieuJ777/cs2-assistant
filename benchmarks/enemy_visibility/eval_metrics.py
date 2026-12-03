"""Binary calibration/rotation metrics and bootstrap confidence intervals.

Used by ``run_baselines.py`` (W4). Kept separate so the metric definitions are
reviewable and testable without loading the dataset.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    """Expected calibration error for a binary probabilistic prediction."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if not len(y):
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (p >= lower) & (p < upper)
        if index == bins - 1:
            mask = (p >= lower) & (p <= upper)
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(p[mask].mean())
        accuracy = float(y[mask].mean())
        ece += count / len(y) * abs(accuracy - confidence)
    return float(ece)


def binary_rotation_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.6
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predicted = (p >= threshold).astype(int)
    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    tn = int(((predicted == 0) & (y == 0)).sum())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "false_rotation": fp / (fp + tn) if fp + tn else 0.0,
        "missed_rotation": fn / (fn + tp) if fn + tp else 0.0,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    require_two_classes: bool = True,
) -> tuple[float | None, float | None]:
    """Percentile 95% CI over row resamples.

    With only a handful of test matches a cluster bootstrap is not meaningful;
    row resampling is used and the limitation is recorded in the results file.
    """
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    if not len(y):
        return None, None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(y), len(y))
        y_sample = y[indices]
        p_sample = p[indices]
        if require_two_classes and len(np.unique(y_sample)) < 2:
            continue
        value = float(metric(y_sample, p_sample))
        if np.isnan(value):
            continue
        values.append(value)
    if not values:
        return None, None
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def bootstrap_multiclass_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Percentile 95% CI for a multiclass metric over row resamples."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    if not len(y):
        return None, None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(y), len(y))
        value = float(metric(y[indices], p[indices]))
        if np.isnan(value):
            continue
        values.append(value)
    if not values:
        return None, None
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)
