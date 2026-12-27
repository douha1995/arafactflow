"""Paired significance tests on aligned per-claim predictions (Sec 5.4.1).

Fake-class F1 differences: two-sided paired bootstrap (10,000 resamples, seed 42).
Accuracy differences: exact McNemar test. Holm step-down correction (alpha = 0.05)
is applied independently within each evaluation family.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .config import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DATASET_NAMES,
    LABEL_FAKE,
    RESULTS_DIR,
    SIGNIFICANCE_ALPHA,
)


def _fake_f1_vectorized(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Fake-class F1 for each row of (B, n) boolean arrays (True = Fake)."""
    tp = np.sum(gold & pred, axis=-1)
    fp = np.sum(~gold & pred, axis=-1)
    fn = np.sum(gold & ~pred, axis=-1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def paired_bootstrap_f1(
    y: Sequence[str],
    a: Sequence[str],
    b: Sequence[str],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    batch: int = 1000,
) -> dict:
    """Two-sided paired bootstrap for F1(a) − F1(b), resampling claims jointly."""
    gold = np.asarray([v == LABEL_FAKE for v in y])
    pa = np.asarray([v == LABEL_FAKE for v in a])
    pb = np.asarray([v == LABEL_FAKE for v in b])
    n = len(gold)
    observed = float(_fake_f1_vectorized(gold, pa) - _fake_f1_vectorized(gold, pb))
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=float)
    for start in range(0, n_resamples, batch):
        size = min(batch, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        g = gold[idx]
        deltas[start : start + size] = _fake_f1_vectorized(g, pa[idx]) - _fake_f1_vectorized(g, pb[idx])
    p = min(1.0, 2.0 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas >= 0))))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta_f1": observed, "ci_low": float(lo), "ci_high": float(hi), "p_value": p}


def mcnemar_exact(y: Sequence[str], a: Sequence[str], b: Sequence[str]) -> dict:
    """Exact McNemar test on discordant pairs for accuracy(a) − accuracy(b)."""
    ca = np.asarray([p == g for p, g in zip(a, y)])
    cb = np.asarray([p == g for p, g in zip(b, y)])
    n01 = int(np.sum(ca & ~cb))  # a correct, b wrong
    n10 = int(np.sum(~ca & cb))  # a wrong, b correct
    discordant = n01 + n10
    p = 1.0 if discordant == 0 else float(binomtest(n01, discordant, 0.5).pvalue)
    return {
        "delta_accuracy": float(ca.mean() - cb.mean()) if len(ca) else 0.0,
        "a_only_correct": n01,
        "b_only_correct": n10,
        "p_value": p,
    }


def holm(p_values: Sequence[float], alpha: float = SIGNIFICANCE_ALPHA) -> tuple[list[float], list[bool]]:
    """Holm step-down adjusted p-values and rejection flags."""
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist(), (adjusted <= alpha).tolist()


def _load_preds(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("id", keep="last").set_index("id")


def compare(flow_path: Path, ref_path: Path) -> dict | None:
    """Align two prediction files by claim id and run both tests."""
    flow = _load_preds(flow_path)
    ref = _load_preds(ref_path)
    if flow is None or ref is None:
        return None
    if set(flow.index) != set(ref.index):
        raise ValueError(
            f"Claim ids differ between {flow_path.name} ({len(flow)}) and {ref_path.name} ({len(ref)}); "
            "finish both runs on the same test split first."
        )
    ref = ref.loc[flow.index]
    y = flow["gold"].tolist()
    a = flow["pred"].tolist()
    b = ref["pred"].tolist()
    boot = paired_bootstrap_f1(y, a, b)
    mc = mcnemar_exact(y, a, b)
    return {
        "n": len(y),
        "delta_f1": boot["delta_f1"],
        "f1_ci_low": boot["ci_low"],
        "f1_ci_high": boot["ci_high"],
        "f1_p": boot["p_value"],
        "delta_accuracy": mc["delta_accuracy"],
        "flow_only_correct": mc["a_only_correct"],
        "ref_only_correct": mc["b_only_correct"],
        "acc_p": mc["p_value"],
    }


def _apply_holm(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("f1", "acc"):
        adj, sig = holm(df[f"{col}_p"].tolist())
        df[f"{col}_p_holm"] = adj
        df[f"{col}_significant"] = sig
    return df


def ablation_pairs(model_keys: Iterable[str], results_dir: Path = RESULTS_DIR) -> list[tuple[dict, Path, Path]]:
    """27 comparisons: AraFactFlow (ablation run) vs one-shot RAG, retrieval+ranking only, restructuring only."""
    out = []
    for ds in DATASET_NAMES:
        for model in model_keys:
            flow = results_dir / "ablation" / f"{ds}_test_{model}_arafactflow.jsonl"
            for ref in ("oneshot_rag", "retrieval_rank_only", "restructure_only"):
                meta = {"family": "ablation", "dataset": ds, "model": model, "reference": ref}
                out.append((meta, flow, results_dir / "ablation" / f"{ds}_test_{model}_{ref}.jsonl"))
    return out


def baseline_pairs(model_keys: Iterable[str], results_dir: Path = RESULTS_DIR) -> list[tuple[dict, Path, Path]]:
    """24 comparisons: AraFactFlow (primary run) vs prompt-only (9), transfer LoRA (6), in-domain LoRA (9).

    The Infodemic-trained adapter is in-domain on ArCOVID-19-Infodemic and transfer on Rumors/ANS.
    """
    preds = results_dir / "preds"
    out = []
    for ds in DATASET_NAMES:
        for model in model_keys:
            flow = preds / f"{ds}_test_{model}_arafactflow.jsonl"
            refs = {"prompt_only": preds / f"{ds}_test_{model}_prompt_only.jsonl"}
            if ds == "infodemic":
                refs["indomain_lora"] = preds / f"{ds}_test_{model}_prompt_only_lora.jsonl"
            else:
                refs["transfer_lora"] = preds / f"{ds}_test_{model}_prompt_only_lora.jsonl"
                refs["indomain_lora"] = preds / f"{ds}_test_{model}_prompt_only_lora_indomain.jsonl"
            for ref, path in refs.items():
                meta = {"family": "baseline", "dataset": ds, "model": model, "reference": ref}
                out.append((meta, flow, path))
    return out


def run_family(pairs: list[tuple[dict, Path, Path]]) -> tuple[pd.DataFrame, list[dict]]:
    rows, missing = [], []
    for meta, flow, ref in pairs:
        try:
            res = compare(flow, ref)
            reason = "missing predictions"
        except ValueError as exc:
            res, reason = None, str(exc)
        if res is None:
            missing.append({**meta, "flow_path": str(flow), "ref_path": str(ref), "reason": reason})
            continue
        rows.append({**meta, **res})
    return _apply_holm(rows), missing
