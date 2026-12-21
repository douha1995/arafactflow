"""Export packs for Sec 4.4 (claim restructure) and Sec 4.6 (evidence quality)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import (
    CLAIM_SAMPLE_SIZES,
    EVIDENCE_SAMPLE_SEED,
    EVIDENCE_SAMPLE_SIZE,
    K_SNIPPETS,
    MANUAL_DIR,
    N_RESULTS,
    SPLIT_SEED,
    TAU,
    ensure_dirs,
)
from .metrics import wilson_ci
from .pipeline import AraFactFlowPipeline
from .prompts import format_claim_restructure


def _sample_nonoverlapping(df: pd.DataFrame, sizes: tuple[int, ...], seed: int) -> dict[int, pd.DataFrame]:
    """Draw non-overlapping random samples (Sec 4.4 / 5.5)."""
    remaining = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out = {}
    offset = 0
    for size in sizes:
        chunk = remaining.iloc[offset : offset + size].copy()
        out[size] = chunk.reset_index(drop=True)
        offset += size
    return out


def export_claim_restructure_samples(
    val_df: pd.DataFrame,
    pipeline: AraFactFlowPipeline,
    out_dir: Path | None = None,
    seed: int = SPLIT_SEED,
) -> dict[str, Path]:
    """
    Sec 4.4: samples of 50 and 100 from Infodemic val.
    Export original_text + restructured_claim only (gold/pred/evidence hidden).
    """
    ensure_dirs()
    out_dir = Path(out_dir or MANUAL_DIR / "claim_restructure")
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = _sample_nonoverlapping(val_df, CLAIM_SAMPLE_SIZES, seed)
    paths = {}
    for size, sdf in samples.items():
        rows = []
        for _, row in sdf.iterrows():
            rs = pipeline.llm.restructure_claim(format_claim_restructure(row["text"]))
            rows.append(
                {
                    "sample_id": row["id"],
                    "original_text": row["text"],
                    "restructured_claim": rs["claim"],
                    # annotation columns (fill manually)
                    "crit_i_primary_claim": "",
                    "crit_ii_meaning_preserved": "",
                    "crit_iii_self_contained": "",
                    "correct_all_three": "",
                }
            )
        path = out_dir / f"claim_restructure_n{size}.csv"
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        paths[f"n{size}"] = path
    with (out_dir / "README.txt").open("w", encoding="utf-8") as f:
        f.write(
            "Sec 4.4 manual annotation.\n"
            "Set each crit_* to 1/0. correct_all_three = 1 iff all three are 1.\n"
            "Hide gold labels / predictions / evidence from annotators.\n"
        )
    return paths


def score_claim_restructure_annotations(csv_path: Path) -> dict:
    """Compute accuracy + Wilson 95% CI after manual labels filled."""
    df = pd.read_csv(csv_path)
    if "correct_all_three" in df.columns and df["correct_all_three"].notna().any():
        correct = df["correct_all_three"].fillna(0).astype(int)
    else:
        cols = [
            "crit_i_primary_claim",
            "crit_ii_meaning_preserved",
            "crit_iii_self_contained",
        ]
        correct = (df[cols].fillna(0).astype(int).sum(axis=1) == 3).astype(int)
    n = len(correct)
    successes = int(correct.sum())
    p, lo, hi = wilson_ci(successes, n)
    return {
        "path": str(csv_path),
        "successes": successes,
        "n": n,
        "accuracy": p,
        "wilson_low": lo,
        "wilson_high": hi,
    }


def export_evidence_quality_sample(
    val_df: pd.DataFrame,
    pipeline: AraFactFlowPipeline,
    out_dir: Path | None = None,
    n: int = EVIDENCE_SAMPLE_SIZE,
    seed: int = EVIDENCE_SAMPLE_SEED,
) -> Path:
    """
    Sec 4.6: 50 Infodemic val claims (seed 42).
    Export restructured claim + n=10 snippets + selected K for annotation.
    """
    ensure_dirs()
    out_dir = Path(out_dir or MANUAL_DIR / "evidence_quality")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = val_df.sample(n=min(n, len(val_df)), random_state=seed).reset_index(drop=True)

    claim_rows = []
    snip_rows = []
    for _, row in sample.iterrows():
        result = pipeline.run(row["text"], mode="arafactflow", use_cache=True)
        claim_rows.append(
            {
                "sample_id": row["id"],
                "original_text": row["text"],
                "restructured_claim": result.get("restructured_claim"),
                "r_max": result.get("r_max"),
                "used_fallback": result.get("used_fallback"),
                "n_selected": len(result.get("selected_evidence") or []),
                # sufficiency annotated only when not fallback
                "sufficient_for_verification": "",
                "has_relevant_in_selected": "",
            }
        )
        ranked = result.get("all_ranked") or []
        selected_urls = {s.get("url") for s in (result.get("selected_evidence") or [])}
        for sn in ranked[:N_RESULTS]:
            snip_rows.append(
                {
                    "sample_id": row["id"],
                    "sim_rank": sn.get("sim_rank"),
                    "score": sn.get("score"),
                    "url": sn.get("url"),
                    "title": sn.get("title"),
                    "snippet": sn.get("snippet"),
                    "selected_topk": sn.get("url") in selected_urls,
                    "relevant_same_event": "",
                }
            )

    claims_path = out_dir / "evidence_claims.csv"
    snips_path = out_dir / "evidence_snippets.csv"
    pd.DataFrame(claim_rows).to_csv(claims_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(snip_rows).to_csv(snips_path, index=False, encoding="utf-8-sig")
    meta = {
        "n_claims": len(claim_rows),
        "seed": seed,
        "n_results": N_RESULTS,
        "k": K_SNIPPETS,
        "tau": TAU,
        "fallback_rate": sum(1 for r in claim_rows if r["used_fallback"]) / max(len(claim_rows), 1),
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_dir


def score_evidence_annotations(out_dir: Path) -> dict:
    """Compute Sec 4.6 metrics after relevant_same_event / sufficiency filled."""
    out_dir = Path(out_dir)
    claims = pd.read_csv(out_dir / "evidence_claims.csv")
    snips = pd.read_csv(out_dir / "evidence_snippets.csv")
    snips["relevant"] = snips["relevant_same_event"].fillna(0).astype(int)
    retrieved_prec = float(snips["relevant"].mean()) if len(snips) else 0.0
    selected = snips[snips["selected_topk"] == True]  # noqa: E712
    selected_prec = float(selected["relevant"].mean()) if len(selected) else 0.0

    # evidence-hit / sufficiency among non-fallback claims
    non_fb = claims[claims["used_fallback"] == False]  # noqa: E712
    hit = 0
    for sid in non_fb["sample_id"]:
        sub = snips[(snips["sample_id"] == sid) & (snips["selected_topk"] == True)]  # noqa: E712
        if (sub["relevant"] == 1).any():
            hit += 1
    hit_rate = hit / len(non_fb) if len(non_fb) else 0.0
    if "sufficient_for_verification" in claims.columns:
        suf = claims.loc[non_fb.index, "sufficient_for_verification"].fillna(0).astype(int)
        sufficiency = float(suf.mean()) if len(suf) else 0.0
    else:
        sufficiency = None
    fallback = float(claims["used_fallback"].astype(float).mean()) if len(claims) else 0.0
    return {
        "retrieved_precision": retrieved_prec,
        "selected_precision": selected_prec,
        "evidence_hit_rate": hit_rate,
        "sufficiency_rate": sufficiency,
        "fallback_rate": fallback,
        "n_claims": len(claims),
        "n_non_fallback": len(non_fb),
    }
