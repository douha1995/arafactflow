"""Export packs for Sec 4.4 (claim restructure) and Sec 4.6 (evidence quality).

Each annotation field has three columns: ``<field>_a`` and ``<field>_b`` for the two
independent annotators, and ``<field>_final`` for the adjudicated label. Accuracy and
Wilson CIs use ``_final`` where filled (else annotator A); inter-annotator agreement
(raw agreement, Cohen's kappa, PABAK) compares A with B.
"""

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
from .metrics import agreement, wilson_ci
from .pipeline import AraFactFlowPipeline
from .prompts import format_claim_restructure

ANNOTATORS = ("a", "b")
CLAIM_CRITERIA = (
    "crit_i_primary_claim",
    "crit_ii_meaning_preserved",
    "crit_iii_self_contained",
)


def _annotation_columns(field: str) -> dict[str, str]:
    return {f"{field}_{who}": "" for who in (*ANNOTATORS, "final")}


def _labels(df: pd.DataFrame, field: str, who: str) -> pd.Series:
    """Numeric labels of one annotator (NaN when empty); ``field`` alone is read as annotator A."""
    col = f"{field}_{who}"
    if col not in df.columns and who == "a" and field in df.columns:
        col = field
    if col not in df.columns:
        return pd.Series([float("nan")] * len(df), index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def _final(df: pd.DataFrame, field: str) -> pd.Series:
    """Adjudicated labels: ``_final`` where filled, otherwise annotator A."""
    return _labels(df, field, "final").fillna(_labels(df, field, "a"))


def _rate(values: pd.Series) -> dict:
    vals = values.dropna().astype(int)
    p, lo, hi = wilson_ci(int(vals.sum()), len(vals))
    return {"successes": int(vals.sum()), "n": len(vals), "rate": p, "wilson_low": lo, "wilson_high": hi}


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
            record = {
                "sample_id": row["id"],
                "original_text": row["text"],
                "restructured_claim": rs["claim"],
            }
            for crit in CLAIM_CRITERIA:
                record.update(_annotation_columns(crit))
            rows.append(record)
        path = out_dir / f"claim_restructure_n{size}.csv"
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        paths[f"n{size}"] = path
    with (out_dir / "README.txt").open("w", encoding="utf-8") as f:
        f.write(
            "Sec 4.4 manual annotation by two independent annotators.\n"
            "Annotator A fills the *_a columns and annotator B the *_b columns with 1/0.\n"
            "After discussing disagreements, put the agreed label in *_final.\n"
            "A restructuring is correct iff all three criteria are 1.\n"
            "Hide gold labels / predictions / evidence from annotators.\n"
        )
    return paths


def _overall_pass(df: pd.DataFrame, who: str | None) -> pd.Series:
    """1 if all three criteria pass, NaN if any criterion is unlabelled (``who=None`` = adjudicated)."""
    lab = pd.concat(
        [_final(df, c) if who is None else _labels(df, c, who) for c in CLAIM_CRITERIA], axis=1
    )
    return (lab.sum(axis=1) == len(CLAIM_CRITERIA)).astype(float).where(lab.notna().all(axis=1))


def score_claim_restructure_annotations(csv_path: Path | list[Path]) -> dict:
    """Sec 4.4 scores for one sheet, or pooled over several sheets (the paper pools n50 + n100 = 150).

    Reports accuracy + Wilson 95% CI on adjudicated labels, the failed criterion of each
    incorrect claim (first failing of i, ii, iii), per-annotator pass rates, and A-vs-B agreement.
    """
    paths = [Path(p) for p in (csv_path if isinstance(csv_path, list) else [csv_path])]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    final_pass = _overall_pass(df, None)
    rate = _rate(final_pass)

    finals = pd.concat([_final(df, c) for c in CLAIM_CRITERIA], axis=1, keys=CLAIM_CRITERIA)
    failed_by = {c: 0 for c in CLAIM_CRITERIA}
    for _, row in finals[final_pass == 0].iterrows():
        for c in CLAIM_CRITERIA:
            if row[c] == 0:
                failed_by[c] += 1
                break

    agree = {c: agreement(_labels(df, c, "a"), _labels(df, c, "b")) for c in CLAIM_CRITERIA}
    agree["overall_correct"] = agreement(_overall_pass(df, "a"), _overall_pass(df, "b"))
    return {
        "paths": [str(p) for p in paths],
        "successes": rate["successes"],
        "n": rate["n"],
        "accuracy": rate["rate"],
        "wilson_low": rate["wilson_low"],
        "wilson_high": rate["wilson_high"],
        "incorrect_by_first_failed_criterion": failed_by,
        "per_criterion": {c: _rate(_final(df, c)) for c in CLAIM_CRITERIA},
        "per_annotator": {
            who: {
                "overall_pass": _rate(_overall_pass(df, who)),
                **{c: _rate(_labels(df, c, who)) for c in CLAIM_CRITERIA},
            }
            for who in ANNOTATORS
        },
        "agreement": agree,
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
                # annotated only for claims that passed tau (used_fallback == False)
                **_annotation_columns("sufficient_for_verification"),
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
                    **_annotation_columns("relevant_same_event"),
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
    with (out_dir / "README.txt").open("w", encoding="utf-8") as f:
        f.write(
            "Sec 4.6 evidence annotation by two independent annotators.\n"
            "evidence_snippets.csv: relevant_same_event_a / _b = 1 if the snippet concerns the same event.\n"
            "evidence_claims.csv: sufficient_for_verification_a / _b = 1 if the selected snippets suffice\n"
            "to verify the claim (only for rows with used_fallback == False).\n"
            "Put adjudicated labels in the *_final columns.\n"
        )
    return out_dir


def _bool_col(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


def _claim_level(claims: pd.DataFrame, snips: pd.DataFrame, who: str | None) -> pd.DataFrame:
    """Per-claim evidence hit (any selected snippet relevant) and sufficiency for one annotator.

    ``who=None`` uses adjudicated labels. Fallback claims have no selected evidence,
    so hit and sufficiency are 0 by definition.
    """
    rel = _final(snips, "relevant_same_event") if who is None else _labels(snips, "relevant_same_event", who)
    sel = snips.assign(rel=rel)[_bool_col(snips["selected_topk"])]
    fallback = _bool_col(claims["used_fallback"])
    hits, suffs = [], []
    suf_all = _final(claims, "sufficient_for_verification") if who is None else _labels(
        claims, "sufficient_for_verification", who
    )
    for idx, sid in claims["sample_id"].items():
        if fallback[idx]:
            hits.append(0.0)
            suffs.append(0.0)
            continue
        sub = sel.loc[sel["sample_id"] == sid, "rel"]
        hits.append(float("nan") if sub.isna().any() or sub.empty else float((sub == 1).any()))
        suffs.append(suf_all[idx])
    return pd.DataFrame({"hit": hits, "sufficient": suffs, "fallback": fallback.values}, index=claims.index)


def score_evidence_annotations(out_dir: Path) -> dict:
    """Sec 4.6 metrics on adjudicated labels plus A-vs-B agreement.

    Agreement is reported for snippet relevance and for claim-level hit / sufficiency,
    over all claims and over the claims that passed tau.
    """
    out_dir = Path(out_dir)
    claims = pd.read_csv(out_dir / "evidence_claims.csv")
    snips = pd.read_csv(out_dir / "evidence_snippets.csv")
    rel = _final(snips, "relevant_same_event")
    selected = _bool_col(snips["selected_topk"])
    final = _claim_level(claims, snips, None)
    passed = ~final["fallback"]

    lv = {who: _claim_level(claims, snips, who) for who in ANNOTATORS}
    agree = {
        "snippet_relevance": agreement(
            _labels(snips, "relevant_same_event", "a"), _labels(snips, "relevant_same_event", "b")
        ),
    }
    for field in ("hit", "sufficient"):
        agree[f"claim_{field}_all"] = agreement(lv["a"][field], lv["b"][field])
        agree[f"claim_{field}_tau_passing"] = agreement(lv["a"][field][passed], lv["b"][field][passed])

    def _summary(rel_s: pd.Series, lvl: pd.DataFrame) -> dict:
        return {
            "retrieved_precision": _rate(rel_s),
            "selected_precision": _rate(rel_s[selected]),
            "evidence_hit_rate": _rate(lvl["hit"][passed]),
            "sufficiency_rate": _rate(lvl["sufficient"][passed]),
            "sufficiency_rate_all_claims": _rate(lvl["sufficient"]),
        }

    return {
        **_summary(rel, final),
        "fallback_rate": float(final["fallback"].mean()) if len(final) else 0.0,
        "n_claims": int(len(claims)),
        "n_snippets": int(len(snips)),
        "n_non_fallback": int(passed.sum()),
        "per_annotator": {
            who: _summary(_labels(snips, "relevant_same_event", who), lv[who]) for who in ANNOTATORS
        },
        "agreement": agree,
    }
