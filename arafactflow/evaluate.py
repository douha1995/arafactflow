"""Experiment runners E0–E11 → CSV/JSON under <working dir>/results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from tqdm.auto import tqdm

from .config import (
    COST_BACKBONE,
    COST_SAMPLE_SIZE,
    DATASET_NAMES,
    EMBEDDING_COMPARE_BACKBONE,
    K_GRID,
    K_SNIPPETS,
    LORA_DIR,
    RESULTS_DIR,
    SIGNIFICANCE_ALPHA,
    STABILITY_SEEDS,
    TAU,
    TAU_GRID,
    ensure_dirs,
)
from .data import load_all_datasets, split_all, summarize_labels, assert_table2_counts
from .embeddings import build_ranker
from .export_manual import (
    export_claim_restructure_samples,
    export_evidence_quality_sample,
)
from .llm import LLMBackend, stability_gen_kwargs
from .metrics import (
    METRIC_KEYS,
    compute_binary_metrics,
    fallback_rate,
    relative_impact,
    stability_summary,
    trivial_baselines,
)
from .pipeline import AraFactFlowPipeline, Mode
from .search import SerperSearchClient


def _result_path(*parts: str) -> Path:
    ensure_dirs()
    path = RESULTS_DIR.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _merge_summary(name: str, outputs: list[dict]) -> list[dict]:
    """Merge run summaries into ``name`` keyed by prediction file, so per-backbone runs accumulate."""
    path = _result_path(name)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    keyed = {item["pred_path"]: item for item in existing}
    keyed.update({item["pred_path"]: item for item in outputs})
    merged = list(keyed.values())
    _save_json(path, merged)
    return merged


def _read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with path.open(encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _load_done_ids(jsonl_path: Path) -> set[str]:
    done = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def prepare_datasets(data_root=None) -> dict[str, Any]:
    """Load the three datasets and their stratified 70/10/20 splits (seed 42).

    ``splits`` is the Infodemic split (kept for E0/E8/E10 which use Infodemic val);
    ``all_splits[name]`` holds train/val/test for every dataset.
    """
    datasets = load_all_datasets(root=data_root)
    report = assert_table2_counts(datasets)
    all_splits = split_all(datasets)
    return {
        "datasets": datasets,
        "splits": all_splits["infodemic"],
        "all_splits": all_splits,
        "table2": report,
        "summaries": {k: summarize_labels(v) for k, v in datasets.items()},
        "split_sizes": {k: {s: len(v) for s, v in sp.items()} for k, sp in all_splits.items()},
    }


def eval_test_sets(prep: dict) -> dict[tuple[str, str], pd.DataFrame]:
    """Held-out 20% test partitions used for all primary evaluations (Tables 5–11)."""
    return {(ds, "test"): prep["all_splits"][ds]["test"] for ds in DATASET_NAMES}


def build_pipeline(
    model_key: str,
    adapter_path: str | None = None,
    embed_name: str = "arabert",
    k: int = K_SNIPPETS,
    tau: float = TAU,
    with_search: bool = True,
) -> tuple[AraFactFlowPipeline, LLMBackend, SerperSearchClient | None]:
    llm = LLMBackend(model_key, adapter_path=adapter_path)
    searcher = SerperSearchClient() if with_search else None
    ranker = build_ranker(embed_name) if with_search else None
    pipe = AraFactFlowPipeline(llm, searcher=searcher, ranker=ranker, k=k, tau=tau)
    return pipe, llm, searcher


def run_dataframe(
    pipe: AraFactFlowPipeline,
    df: pd.DataFrame,
    mode: Mode,
    out_jsonl: Path,
    use_cache: bool = True,
    force_live: bool = False,
    do_sample: bool = False,
    temperature: float = 1.0,
    seed: int | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    done = _load_done_ids(out_jsonl) if resume else set()
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{mode}"):
        rid = str(row["id"])
        if rid in done:
            continue
        result = pipe.run(
            row["text"],
            mode=mode,
            use_cache=use_cache,
            force_live=force_live,
            do_sample=do_sample,
            temperature=temperature,
            seed=seed,
        )
        _append_jsonl(
            out_jsonl,
            {
                "id": rid,
                "gold": row["label"],
                "pred": result["label"],
                "label_valid": result.get("label_valid"),
                "used_fallback": result.get("used_fallback"),
                "r_max": result.get("r_max"),
                "restructured_claim": result.get("restructured_claim"),
                "llm_calls": result.get("llm_calls"),
                "search_queries": result.get("search_queries"),
                "n_embeddings": result.get("n_embeddings"),
                "input_tokens": result.get("input_tokens"),
                "output_tokens": result.get("output_tokens"),
                "total_s": result.get("total_s"),
                "timings": result.get("timings"),
                "mode": mode,
            },
        )
    return _read_jsonl(out_jsonl)


def metrics_from_jsonl(df: pd.DataFrame) -> dict:
    if df.empty:
        return compute_binary_metrics([], [])
    df = df.drop_duplicates("id", keep="last")
    m = compute_binary_metrics(df["gold"].tolist(), df["pred"].tolist())
    if "used_fallback" in df:
        m["fallback_rate"] = fallback_rate(df["used_fallback"].fillna(False).tolist())
    if "label_valid" in df:
        m["invalid_label_rate"] = float((~df["label_valid"].fillna(True).astype(bool)).mean())
    return m


# ---------------------------------------------------------------------------
# E0 — hyperparameter grid on Infodemic val
# ---------------------------------------------------------------------------
def run_e0_hyperparam_grid(
    model_key: str = "silma",
    max_samples: int | None = None,
) -> dict:
    from .prompts import format_claim_restructure, format_fact_checking, format_prompt_only

    prep = prepare_datasets()
    val = prep["splits"]["val"]
    if max_samples:
        val = val.head(max_samples)
    pipe, llm, _ = build_pipeline(model_key, k=K_SNIPPETS, tau=TAU)
    best = {"accuracy": -1.0, "k": K_SNIPPETS, "tau": TAU}
    results = []
    try:
        # Restructure + search + rank once per claim; the grid only varies K/tau on the ranked lists.
        cache_path = _result_path("e0", model_key, "ranked_cache.jsonl")
        ranked_map = {}
        if cache_path.exists():
            with cache_path.open(encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    ranked_map[obj["id"]] = obj
        for _, row in tqdm(val.iterrows(), total=len(val), desc="e0-prefetch"):
            rid = str(row["id"])
            if rid in ranked_map:
                continue
            rs = llm.restructure_claim(format_claim_restructure(row["text"]))
            claim = rs["claim"] or row["text"]
            ev = pipe._select_evidence(claim, use_cache=True)
            obj = {
                "id": rid,
                "gold": row["label"],
                "restructured": claim,
                "ranked": ev["all_ranked"],
            }
            _append_jsonl(cache_path, obj)
            ranked_map[rid] = obj

        for k in K_GRID:
            for tau in TAU_GRID:
                preds = []
                golds = []
                for obj in ranked_map.values():
                    ranked = obj["ranked"]
                    r_max = ranked[0]["score"] if ranked else 0.0
                    if r_max >= tau:
                        prompt = format_fact_checking(obj["restructured"], ranked[:k])
                    else:
                        prompt = format_prompt_only(obj["restructured"])
                    pred = llm.predict_label(prompt)
                    preds.append(pred["label"] or "Fake")
                    golds.append(obj["gold"])
                m = compute_binary_metrics(golds, preds)
                results.append({"k": k, "tau": tau, **m})
                if m["accuracy"] > best["accuracy"]:
                    best = {"accuracy": m["accuracy"], "k": k, "tau": tau, **m}
    finally:
        llm.unload()

    out = {"best": best, "grid": results, "defaults_paper": {"k": 3, "tau": 0.75}}
    _save_json(_result_path("e0_hyperparams.json"), out)
    pd.DataFrame(results).to_csv(_result_path("e0_hyperparams.csv"), index=False)
    return out


# ---------------------------------------------------------------------------
# E1 / E2 helpers — main tables + LoRA
# ---------------------------------------------------------------------------
def run_mode_on_split(
    model_key: str,
    dataset_name: str,
    split_name: str,
    mode: Mode,
    df: pd.DataFrame,
    adapter_path: str | None = None,
    k: int = K_SNIPPETS,
    tau: float = TAU,
    tag_suffix: str = "",
    category: str | None = None,
) -> dict:
    tag = f"{dataset_name}_{split_name}_{model_key}_{mode}"
    if adapter_path:
        tag += "_lora"
    tag += tag_suffix
    jsonl = _result_path("preds", f"{tag}.jsonl")
    with_search = mode not in {"prompt_only", "restructure_only"}
    pipe, llm, _ = build_pipeline(model_key, adapter_path=adapter_path, with_search=with_search, k=k, tau=tau)
    try:
        pred_df = run_dataframe(pipe, df, mode=mode, out_jsonl=jsonl)
    finally:
        llm.unload()
    out = {
        "dataset": dataset_name,
        "split": split_name,
        "model": model_key,
        "mode": mode,
        "category": category or ("AraFactFlow" if mode == "arafactflow" else "Baseline"),
        "adapter": adapter_path,
        "metrics": metrics_from_jsonl(pred_df),
        "trivial": trivial_baselines(df["label"].tolist()),
        "pred_path": str(jsonl),
    }
    _save_json(_result_path("e1", f"{tag}.json"), out)
    return out


def run_e1_main(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    modes: Iterable[Mode] = ("prompt_only", "arafactflow"),
) -> list[dict]:
    """Tables 5–7 (prompt-only baseline and AraFactFlow) on the three held-out test splits."""
    prep = prepare_datasets()
    outputs = []
    for model_key in model_keys:
        for mode in modes:
            for (ds, split), df in eval_test_sets(prep).items():
                outputs.append(run_mode_on_split(model_key, ds, split, mode, df))
    _merge_summary("e1_main_summary.json", outputs)
    _save_json(
        _result_path("trivial_baselines.json"),
        {ds: trivial_baselines(df["label"].tolist()) for (ds, _), df in eval_test_sets(prep).items()},
    )
    return outputs


def lora_adapter_dir(train_dataset: str, model_key: str) -> Path:
    return LORA_DIR / train_dataset / model_key


def _resolve_adapter(train_dataset: str, model_key: str) -> Path:
    best = lora_adapter_dir(train_dataset, model_key) / "best"
    legacy = LORA_DIR / model_key / "best"
    if train_dataset == "infodemic" and not best.exists() and legacy.exists():
        return legacy
    return best


def _train_or_reuse(prep: dict, train_dataset: str, model_key: str, skip_train: bool) -> Path:
    from .train_lora import train_lora

    adapter = _resolve_adapter(train_dataset, model_key)
    if skip_train and adapter.exists():
        return adapter
    sp = prep["all_splits"][train_dataset]
    return train_lora(
        model_key,
        sp["train"],
        sp["val"],
        output_dir=lora_adapter_dir(train_dataset, model_key),
        train_dataset=train_dataset,
    )


def run_e2_lora(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    skip_train: bool = False,
) -> list[dict]:
    """LoRA trained on Infodemic train: in-domain on Infodemic test, transfer on Rumors/ANS test (Tables 5–7)."""
    prep = prepare_datasets()
    outputs = []
    for model_key in model_keys:
        adapter = _train_or_reuse(prep, "infodemic", model_key, skip_train)
        for (ds, split), df in eval_test_sets(prep).items():
            outputs.append(
                run_mode_on_split(
                    model_key,
                    ds,
                    split,
                    mode="prompt_only",  # LoRA is classification without RAG
                    df=df,
                    adapter_path=str(adapter),
                    category="Fine-Tuned" if ds == "infodemic" else "Fine-Tuned (transfer)",
                )
            )
    _merge_summary("e2_lora_summary.json", outputs)
    return outputs


def run_e2b_indomain_lora(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    skip_train: bool = False,
    datasets: Iterable[str] = ("rumors", "ans"),
) -> list[dict]:
    """Tables 6.b / 7.b: LoRA trained on the 70% train split of Rumors/ANS (val for selection), tested on its 20% test split."""
    prep = prepare_datasets()
    outputs = []
    for ds in datasets:
        for model_key in model_keys:
            adapter = _train_or_reuse(prep, ds, model_key, skip_train)
            outputs.append(
                run_mode_on_split(
                    model_key,
                    ds,
                    "test",
                    mode="prompt_only",
                    df=prep["all_splits"][ds]["test"],
                    adapter_path=str(adapter),
                    tag_suffix="_indomain",
                    category="Fine-Tuned (in-domain)",
                )
            )
    _merge_summary("e2b_indomain_lora_summary.json", outputs)
    return outputs


# ---------------------------------------------------------------------------
# E3 — stability
# ---------------------------------------------------------------------------
def run_e3_stability(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    seeds: Iterable[int] = STABILITY_SEEDS,
) -> dict:
    prep = prepare_datasets()
    path = _result_path("e3_stability.json")
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for model_key in model_keys:
        for (ds, split), df in eval_test_sets(prep).items():
            f1s = []
            for seed in seeds:
                kw = stability_gen_kwargs(seed)
                jsonl = _result_path("stability", f"{ds}_{split}_{model_key}_seed{seed}.jsonl")
                pipe, llm, _ = build_pipeline(model_key)
                try:
                    pred_df = run_dataframe(pipe, df, mode="arafactflow", out_jsonl=jsonl, use_cache=True, **kw)
                finally:
                    llm.unload()
                f1s.append(metrics_from_jsonl(pred_df)["f1"])
            summary[f"{ds}:{model_key}"] = stability_summary(f1s)
    _save_json(path, summary)
    return summary


# ---------------------------------------------------------------------------
# E4 / E5 — ablations
# ---------------------------------------------------------------------------
def run_e4_e5_ablations(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
) -> dict:
    prep = prepare_datasets()
    path = _result_path("e4_e5_ablations.json")
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    keyed = {(r["dataset"], r["model"]): r for r in existing}
    for model_key in model_keys:
        for (ds, split), df in eval_test_sets(prep).items():
            metrics_by_mode = {}

            # 1) restructure_only (−Search)
            jsonl = _result_path("ablation", f"{ds}_{split}_{model_key}_restructure_only.jsonl")
            pipe, llm, _ = build_pipeline(model_key, with_search=False)
            try:
                pred_df = run_dataframe(pipe, df, mode="restructure_only", out_jsonl=jsonl)
                metrics_by_mode["restructure_only"] = metrics_from_jsonl(pred_df)
            finally:
                llm.unload()

            # 2) retrieval_rank_only
            jsonl = _result_path("ablation", f"{ds}_{split}_{model_key}_retrieval_rank_only.jsonl")
            pipe, llm, _ = build_pipeline(model_key, with_search=True)
            try:
                pred_df = run_dataframe(pipe, df, mode="retrieval_rank_only", out_jsonl=jsonl)
                metrics_by_mode["retrieval_rank_only"] = metrics_from_jsonl(pred_df)
            finally:
                llm.unload()

            # 3+4) arafactflow + oneshot_rag with shared evidence
            jsonl_full = _result_path("ablation", f"{ds}_{split}_{model_key}_arafactflow.jsonl")
            jsonl_one = _result_path("ablation", f"{ds}_{split}_{model_key}_oneshot_rag.jsonl")
            pipe, llm, _ = build_pipeline(model_key, with_search=True)
            try:
                done_full = _load_done_ids(jsonl_full) & _load_done_ids(jsonl_one)
                for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{model_key}-{ds}-pair"):
                    rid = str(row["id"])
                    if rid in done_full:
                        continue
                    paired = pipe.run_arafactflow_and_oneshot(row["text"], use_cache=True)
                    for mname, result in paired.items():
                        _append_jsonl(
                            jsonl_full if mname == "arafactflow" else jsonl_one,
                            {
                                "id": rid,
                                "gold": row["label"],
                                "pred": result["label"],
                                "label_valid": result.get("label_valid"),
                                "used_fallback": result.get("used_fallback"),
                                "r_max": result.get("r_max"),
                                "mode": mname,
                                "total_s": result.get("total_s"),
                                "timings": result.get("timings"),
                                "llm_calls": result.get("llm_calls"),
                                "search_queries": result.get("search_queries"),
                                "n_embeddings": result.get("n_embeddings"),
                                "input_tokens": result.get("input_tokens"),
                                "output_tokens": result.get("output_tokens"),
                            },
                        )
                metrics_by_mode["arafactflow"] = metrics_from_jsonl(_read_jsonl(jsonl_full))
                metrics_by_mode["oneshot_rag"] = metrics_from_jsonl(_read_jsonl(jsonl_one))
            finally:
                llm.unload()

            f1_search = metrics_by_mode["arafactflow"]["f1"]
            f1_nosearch = metrics_by_mode["restructure_only"]["f1"]
            keyed[(ds, model_key)] = {
                "dataset": ds,
                "model": model_key,
                "retrieval_rank_only_f1": metrics_by_mode["retrieval_rank_only"]["f1"],
                "oneshot_rag_f1": metrics_by_mode["oneshot_rag"]["f1"],
                "arafactflow_f1": f1_search,
                "restructure_only_f1": f1_nosearch,
                "relative_impact": relative_impact(f1_search, f1_nosearch),
                "metrics_by_mode": metrics_by_mode,
            }
    rows = list(keyed.values())
    _save_json(path, rows)
    pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "model": r["model"],
                "retrieval_rank_only": r["retrieval_rank_only_f1"],
                "oneshot_rag": r["oneshot_rag_f1"],
                "arafactflow": r["arafactflow_f1"],
                "restructure_only": r["restructure_only_f1"],
                "relative_impact": r["relative_impact"],
            }
            for r in rows
        ]
    ).to_csv(_result_path("e4_e5_ablations.csv"), index=False)
    return {"rows": rows}


# ---------------------------------------------------------------------------
# E7 — embedding comparison (Table 11)
# ---------------------------------------------------------------------------
def run_e7_embeddings(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    max_samples: int | None = None,
    include_dev: bool = True,
) -> dict:
    """AraBERT vs MARBERT on every held-out test split × backbone (Table 11).

    The AraBERT runs reuse the primary E1 predictions (same JSONL, resumed);
    the dev comparison on Infodemic val with SILMA-9B is kept as the pre-test selection run.
    """
    prep = prepare_datasets()
    path = _result_path("e7_embeddings.json")
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out.setdefault("test", {})

    if include_dev:
        val = prep["splits"]["val"]
        if max_samples:
            val = val.head(max_samples)
        dev = {}
        for embed_name in ("arabert", "marbert"):
            jsonl = _result_path("embeddings", f"infodemic_val_{EMBEDDING_COMPARE_BACKBONE}_{embed_name}.jsonl")
            pipe, llm, _ = build_pipeline(EMBEDDING_COMPARE_BACKBONE, embed_name=embed_name)
            try:
                dev[embed_name] = metrics_from_jsonl(run_dataframe(pipe, val, mode="arafactflow", out_jsonl=jsonl))
            finally:
                llm.unload()
        out["dev_infodemic_val"] = {"model": EMBEDDING_COMPARE_BACKBONE, **dev}

    for model_key in model_keys:
        for (ds, split), df in eval_test_sets(prep).items():
            if max_samples:
                df = df.head(max_samples)
            for embed_name in ("arabert", "marbert"):
                if embed_name == "arabert":
                    jsonl = _result_path("preds", f"{ds}_{split}_{model_key}_arafactflow.jsonl")
                else:
                    jsonl = _result_path("embeddings", f"{ds}_{split}_{model_key}_marbert.jsonl")
                pipe, llm, _ = build_pipeline(model_key, embed_name=embed_name)
                try:
                    pred_df = run_dataframe(pipe, df, mode="arafactflow", out_jsonl=jsonl)
                finally:
                    llm.unload()
                out["test"][f"{ds}:{model_key}:{embed_name}"] = {
                    "dataset": ds,
                    "model": model_key,
                    "embedding": embed_name,
                    **metrics_from_jsonl(pred_df),
                }
    _save_json(path, out)
    return out


# ---------------------------------------------------------------------------
# Significance tests (Sec 5.4.1)
# ---------------------------------------------------------------------------
def run_significance(model_keys: Iterable[str] = ("allam", "silma", "fanar")) -> dict:
    """Paired bootstrap (Fake-F1) + exact McNemar (accuracy), Holm within ablation and baseline families."""
    from .significance import ablation_pairs, baseline_pairs, run_family

    model_keys = list(model_keys)
    summary = {}
    for family, pairs in (
        ("ablation", ablation_pairs(model_keys, RESULTS_DIR)),
        ("baseline", baseline_pairs(model_keys, RESULTS_DIR)),
    ):
        df, missing = run_family(pairs)
        df.to_csv(_result_path("significance", f"{family}.csv"), index=False)
        summary[family] = {
            "n_comparisons": int(len(df)),
            "n_expected": len(pairs),
            "f1_significant_holm": int(df["f1_significant"].sum()) if not df.empty else 0,
            "f1_significant_raw": int((df["f1_p"] <= SIGNIFICANCE_ALPHA).sum()) if not df.empty else 0,
            "acc_significant_holm": int(df["acc_significant"].sum()) if not df.empty else 0,
            "missing": missing,
        }
    _save_json(_result_path("significance", "summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# E8 / E9 — computational cost
# ---------------------------------------------------------------------------
def run_e8_e9_cost(
    model_key: str = COST_BACKBONE,
    n: int = COST_SAMPLE_SIZE,
    force_live: bool = True,
) -> dict:
    """Table 12: sequential, unbatched per-claim runs on 100 Infodemic val claims with live search."""
    import numpy as np

    prep = prepare_datasets()
    sample = prep["splits"]["val"].sample(
        n=min(n, len(prep["splits"]["val"])), random_state=42
    ).reset_index(drop=True)

    def _pack_stats(mode: str, results: list[dict]) -> dict:
        times = [r["total_s"] for r in results]
        stage_sums = {"restructure": [], "search": [], "embed": [], "verify": []}
        for r in results:
            for k in stage_sums:
                if k in (r.get("timings") or {}):
                    stage_sums[k].append(r["timings"][k])
        return {
            "time_mean": float(np.mean(times)) if times else 0.0,
            "time_std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
            "llm_calls_mean": float(np.mean([r["llm_calls"] for r in results])) if results else 0.0,
            "search_queries_mean": float(np.mean([r["search_queries"] for r in results])) if results else 0.0,
            "embeddings_mean": float(np.mean([r["n_embeddings"] for r in results])) if results else 0.0,
            "input_tokens_mean": float(np.mean([r["input_tokens"] for r in results])) if results else 0.0,
            "output_tokens_mean": float(np.mean([r["output_tokens"] for r in results])) if results else 0.0,
            "stage_means": {k: float(np.mean(v)) if v else 0.0 for k, v in stage_sums.items()},
            "n": len(results),
            "note": "oneshot total_s is composed estimate (paper Sec 5.4.4)"
            if mode == "oneshot_rag"
            else "",
        }

    summary = {}
    pipe, llm, _ = build_pipeline(model_key)
    try:
        prompt_results = []
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="cost-prompt_only"):
            prompt_results.append(pipe.run(row["text"], mode="prompt_only", use_cache=True, force_live=False))
        summary["prompt_only"] = _pack_stats("prompt_only", prompt_results)

        retr_results = []
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="cost-retrieval"):
            retr_results.append(
                pipe.run(row["text"], mode="retrieval_rank_only", use_cache=not force_live, force_live=force_live)
            )
        summary["retrieval_rank_only"] = _pack_stats("retrieval_rank_only", retr_results)

        # arafactflow + oneshot share one live search/restructure pass
        full_results, one_results = [], []
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="cost-pair"):
            paired = pipe.run_arafactflow_and_oneshot(row["text"], use_cache=not force_live, force_live=force_live)
            full_results.append(paired["arafactflow"])
            one_results.append(paired["oneshot_rag"])
        summary["arafactflow"] = _pack_stats("arafactflow", full_results)
        summary["oneshot_rag"] = _pack_stats("oneshot_rag", one_results)
    finally:
        llm.unload()

    _save_json(_result_path("e8_e9_cost.json"), summary)
    pd.DataFrame(
        [
            {
                "configuration": mode,
                **{k: v for k, v in stats.items() if k != "stage_means"},
                **{f"stage_{sk}": sv for sk, sv in stats["stage_means"].items()},
            }
            for mode, stats in summary.items()
        ]
    ).to_csv(_result_path("e8_e9_cost.csv"), index=False)
    return summary


# ---------------------------------------------------------------------------
# E10 / E11 — manual exports
# ---------------------------------------------------------------------------
def run_e10_e11_manual_exports(model_key: str = "silma") -> dict:
    prep = prepare_datasets()
    pipe, llm, _ = build_pipeline(model_key)
    try:
        claim_paths = export_claim_restructure_samples(prep["splits"]["val"], pipe)
        evidence_dir = export_evidence_quality_sample(prep["splits"]["val"], pipe)
    finally:
        llm.unload()
    out = {
        "claim_paths": {k: str(v) for k, v in claim_paths.items()},
        "evidence_dir": str(evidence_dir),
    }
    _save_json(_result_path("e10_e11_manual.json"), out)
    return out


def score_manual_annotations() -> dict:
    """Score filled E10/E11 sheets: accuracy/Wilson CI plus inter-annotator agreement."""
    from .config import MANUAL_DIR
    from .export_manual import score_claim_restructure_annotations, score_evidence_annotations

    out: dict = {"claim_restructure": {}, "evidence_quality": None}
    sheets = sorted((MANUAL_DIR / "claim_restructure").glob("claim_restructure_n*.csv"))
    for path in sheets:
        out["claim_restructure"][path.stem] = score_claim_restructure_annotations(path)
    if len(sheets) > 1:
        out["claim_restructure"]["pooled"] = score_claim_restructure_annotations(sheets)
    ev_dir = MANUAL_DIR / "evidence_quality"
    if (ev_dir / "evidence_claims.csv").exists():
        out["evidence_quality"] = score_evidence_annotations(ev_dir)
    _save_json(_result_path("e10_e11_scores.json"), out)
    return out


def prefetch_search_cache(
    model_key: str = "silma",
    datasets: Iterable[str] | None = None,
) -> dict:
    """Restructure (once) + cache Serper for the evaluated claims to save quota."""
    prep = prepare_datasets()
    targets = {
        "infodemic_val": prep["all_splits"]["infodemic"]["val"],
        "infodemic_test": prep["all_splits"]["infodemic"]["test"],
        "rumors_test": prep["all_splits"]["rumors"]["test"],
        "ans_test": prep["all_splits"]["ans"]["test"],
    }
    if datasets:
        targets = {k: v for k, v in targets.items() if k in datasets or k.split("_")[0] in datasets}

    from .prompts import format_claim_restructure

    pipe, llm, searcher = build_pipeline(model_key)
    n_cached = 0
    try:
        for name, df in targets.items():
            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"prefetch-{name}"):
                rs = llm.restructure_claim(format_claim_restructure(row["text"]))
                claim = rs["claim"] or row["text"]
                searcher.search(claim, use_cache=True)
                # also cache raw for retrieval_rank_only
                searcher.search(row["text"], use_cache=True)
                n_cached += 1
    finally:
        llm.unload()
    return {"prefetch_calls_approx": n_cached, "live_calls": searcher.live_calls if searcher else 0}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _metric_cols(m: dict) -> dict:
    return {k: m.get(k) for k in METRIC_KEYS}


def aggregate_tables() -> dict[str, pd.DataFrame]:
    """Load available JSON summaries into paper-like tables."""
    tables: dict[str, pd.DataFrame] = {}
    rows = []
    for name in ("e1_main_summary.json", "e2_lora_summary.json", "e2b_indomain_lora_summary.json"):
        path = _result_path(name)
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            rows.append(
                {
                    "category": item.get("category")
                    or ("Fine-Tuned" if item.get("adapter") else ("AraFactFlow" if item.get("mode") == "arafactflow" else "Baseline")),
                    "dataset": item.get("dataset"),
                    "split": item.get("split"),
                    "model": item.get("model"),
                    "mode": item.get("mode"),
                    **_metric_cols(item.get("metrics") or {}),
                }
            )
    if rows:
        main = pd.DataFrame(rows)
        tables["tables_5_7"] = main[main["category"] != "Fine-Tuned (in-domain)"]
        tables["tables_5_7"].to_csv(_result_path("tables_5_7.csv"), index=False)
        indomain = main[
            main["dataset"].isin(["rumors", "ans"])
            & main["category"].isin(["Baseline", "Fine-Tuned (in-domain)", "AraFactFlow"])
        ]
        if (indomain["category"] == "Fine-Tuned (in-domain)").any():
            tables["tables_6b_7b"] = indomain
            indomain.to_csv(_result_path("tables_6b_7b.csv"), index=False)

    triv = _result_path("trivial_baselines.json")
    if triv.exists():
        tables["trivial_baselines"] = pd.DataFrame(
            [
                {"dataset": ds, "baseline": b, "fake_prior": v["fake_prior"], **_metric_cols(v[b])}
                for ds, v in json.loads(triv.read_text(encoding="utf-8")).items()
                for b in ("always_fake", "always_real")
            ]
        )
        tables["trivial_baselines"].to_csv(_result_path("trivial_baselines.csv"), index=False)

    stab = _result_path("e3_stability.json")
    if stab.exists():
        tables["table_8"] = pd.DataFrame(
            [{"key": k, **v} for k, v in json.loads(stab.read_text(encoding="utf-8")).items()]
        )
        tables["table_8"].to_csv(_result_path("table_8.csv"), index=False)

    abl = _result_path("e4_e5_ablations.csv")
    if abl.exists():
        tables["tables_9_10"] = pd.read_csv(abl)

    emb = _result_path("e7_embeddings.json")
    if emb.exists():
        data = json.loads(emb.read_text(encoding="utf-8"))
        test_rows = [
            {k: v.get(k) for k in ("dataset", "model", "embedding")} | _metric_cols(v)
            for v in (data.get("test") or {}).values()
        ]
        if test_rows:
            tables["table_11"] = pd.DataFrame(test_rows).sort_values(["dataset", "model", "embedding"])
            tables["table_11"].to_csv(_result_path("table_11.csv"), index=False)
        dev = data.get("dev_infodemic_val")
        if dev:
            tables["table_11_dev"] = pd.DataFrame(
                [{"embedding": e, "model": dev.get("model"), **_metric_cols(dev[e])} for e in ("arabert", "marbert") if e in dev]
            )

    for family in ("ablation", "baseline"):
        sig = _result_path("significance", f"{family}.csv")
        if sig.exists():
            tables[f"significance_{family}"] = pd.read_csv(sig)

    cost = _result_path("e8_e9_cost.csv")
    if cost.exists():
        tables["table_12"] = pd.read_csv(cost)
    return tables
