"""Evaluation metrics: Fake-positive P/R/F1/Acc, trivial baselines, CIs."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .config import LABEL_FAKE, LABEL_REAL, POSITIVE_LABEL, T_CRIT_DF3_95


def compute_binary_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive: str = POSITIVE_LABEL,
) -> dict:
    """Precision/Recall/F1 with Fake as positive; Accuracy over both classes."""
    yt = list(y_true)
    yp = list(y_pred)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred length mismatch")
    if not yt:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "n": 0,
            "n_fake": 0,
            "n_real": 0,
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        yt,
        yp,
        labels=[positive],
        average="binary",
        pos_label=positive,
        zero_division=0,
    )
    acc = accuracy_score(yt, yp)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(acc),
        "n": len(yt),
        "n_fake": sum(1 for y in yt if y == LABEL_FAKE),
        "n_real": sum(1 for y in yt if y == LABEL_REAL),
    }


def trivial_baselines(y_true: Sequence[str]) -> dict:
    """Always-Fake and always-Real metrics (Sec 5.1 / 4.3)."""
    yt = list(y_true)
    n = len(yt)
    n_fake = sum(1 for y in yt if y == LABEL_FAKE)
    always_fake_pred = [LABEL_FAKE] * n
    always_real_pred = [LABEL_REAL] * n
    return {
        "always_fake": compute_binary_metrics(yt, always_fake_pred),
        "always_real": compute_binary_metrics(yt, always_real_pred),
        "fake_prior": (n_fake / n) if n else 0.0,
    }


def relative_impact(f1_with: float, f1_without: float) -> float | None:
    """Table 10: (F1+ − F1−) / F1−."""
    if f1_without == 0:
        return None
    return (f1_with - f1_without) / f1_without


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score 95% CI for a proportion. Returns (p, lo, hi)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return float(p), float(max(0.0, center - margin)), float(min(1.0, center + margin))


def stability_summary(f1_scores: Sequence[float]) -> dict:
    """Table 8: mean ± std and 95% CI with t_crit df=3 (n=4)."""
    arr = np.asarray(list(f1_scores), dtype=float)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n == 4:
        half = T_CRIT_DF3_95 * std / np.sqrt(n)
    elif n > 1:
        # fallback generic normal approx if not exactly 4
        half = 1.96 * std / np.sqrt(n)
    else:
        half = 0.0
    return {
        "mean_f1": mean,
        "std": std,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "n_runs": n,
        "scores": [float(x) for x in arr],
    }


def fallback_rate(used_fallback: Sequence[bool]) -> float:
    vals = list(used_fallback)
    if not vals:
        return 0.0
    return sum(1 for v in vals if v) / len(vals)
