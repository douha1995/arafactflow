"""Evaluation metrics: Fake-positive P/R/F1/Acc, two-class metrics, trivial baselines, CIs, agreement."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from .config import LABEL_FAKE, LABEL_REAL, POSITIVE_LABEL, T_CRIT_DF3_95

METRIC_KEYS = (
    "precision",
    "recall",
    "f1",
    "accuracy",
    "real_precision",
    "real_recall",
    "real_f1",
    "macro_f1",
    "balanced_accuracy",
    "mcc",
)


def compute_binary_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive: str = POSITIVE_LABEL,
) -> dict:
    """Fake-positive P/R/F1, accuracy, and two-class metrics (Sec 4.3).

    precision/recall/f1 are for the Fake class; real_* for the Real class;
    macro_f1, balanced_accuracy (mean per-class recall) and MCC summarize both classes.
    """
    yt = list(y_true)
    yp = list(y_pred)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred length mismatch")
    if not yt:
        return {**{k: 0.0 for k in METRIC_KEYS}, "n": 0, "n_fake": 0, "n_real": 0}

    negative = LABEL_REAL if positive == LABEL_FAKE else LABEL_FAKE
    labels = [positive, negative]
    prec, rec, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    mcc = float(matthews_corrcoef(yt, yp)) if len(set(yt) | set(yp)) > 1 else 0.0
    return {
        "precision": float(prec[0]),
        "recall": float(rec[0]),
        "f1": float(f1[0]),
        "accuracy": float(accuracy_score(yt, yp)),
        "real_precision": float(prec[1]),
        "real_recall": float(rec[1]),
        "real_f1": float(f1[1]),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(np.mean(rec)),
        "mcc": mcc,
        "n": len(yt),
        "n_fake": sum(1 for y in yt if y == LABEL_FAKE),
        "n_real": sum(1 for y in yt if y == LABEL_REAL),
    }


def trivial_baselines(y_true: Sequence[str]) -> dict:
    """Always-Fake and always-Real metrics (Sec 5.1 / 4.3)."""
    yt = list(y_true)
    n = len(yt)
    n_fake = sum(1 for y in yt if y == LABEL_FAKE)
    return {
        "always_fake": compute_binary_metrics(yt, [LABEL_FAKE] * n),
        "always_real": compute_binary_metrics(yt, [LABEL_REAL] * n),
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


def agreement(a: Sequence, b: Sequence) -> dict:
    """Inter-annotator agreement for binary labels: raw agreement, Cohen's kappa, PABAK (= 2·Po − 1)."""
    pairs = [(int(x), int(y)) for x, y in zip(a, b) if not _missing(x) and not _missing(y)]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "cohen_kappa": None, "pabak": None}
    xa = [p[0] for p in pairs]
    xb = [p[1] for p in pairs]
    po = sum(1 for x, y in pairs if x == y) / n
    if len(set(xa) | set(xb)) < 2:
        kappa = 1.0  # both annotators used a single identical category
    else:
        kappa = float(cohen_kappa_score(xa, xb))
        if np.isnan(kappa):
            kappa = 0.0
    return {"n": n, "raw_agreement": float(po), "cohen_kappa": kappa, "pabak": float(2 * po - 1)}


def _missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()
