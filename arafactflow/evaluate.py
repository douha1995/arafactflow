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
    EMBEDDING_COMPARE_BACKBONE,
    K_GRID,
    K_SNIPPETS,
    LORA_DIR,
    RESULTS_DIR,
    STABILITY_SEEDS,
    TAU,
    TAU_GRID,
    ensure_dirs,
)
from .data import load_all_datasets, split_infodemic, summarize_labels, assert_table2_counts
from .embeddings import build_ranker
from .export_manual import (
    export_claim_restructure_samples,
    export_evidence_quality_sample,
)
from .llm import LLMBackend, stability_gen_kwargs
from .metrics import (
    compute_binary_metrics,
    fallback_rate,
    relative_impact,
    stability_summary,
    trivial_baselines,
)
from .pipeline import AraFactFlowPipeline, Mode
from .search import SerperSearchClient
from .train_lora import train_lora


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
    datasets = load_all_datasets(root=data_root)
    report = assert_table2_counts(datasets)
    splits = split_infodemic(datasets["infodemic"])
    return {
        "datasets": datasets,
        "splits": splits,
        "table2": report,
        "summaries": {k: summarize_labels(v) for k, v in datasets.items()},
    }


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
    rows = []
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
        record = {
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
        }
        _append_jsonl(out_jsonl, record)
        rows.append(record)
    # reload full for metrics
    all_rows = []
    if out_jsonl.exists():
        with out_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_rows.append(json.loads(line))
    return pd.DataFrame(all_rows)


def metrics_from_jsonl(df: pd.DataFrame) -> dict:
    if df.empty:
        return compute_binary_metrics([], [])
    m = compute_binary_metrics(df["gold"].tolist(), df["pred"].tolist())
    m["fallback_rate"] = fallback_rate(df["used_fallback"].fillna(False).tolist())
    m["invalid_label_rate"] = float((~df["label_valid"].fillna(True).astype(bool)).mean())
    return m


# ---------------------------------------------------------------------------
# E0 — hyperparameter grid on Infodemic val
# ---------------------------------------------------------------------------
def run_e0_hyperparam_grid(
    model_key: str = "silma",
    max_samples: int | None = None,
) -> dict:
    prep = prepare_datasets()
    val = prep["splits"]["val"]
    if max_samples:
        val = val.head(max_samples)
    pipe, llm, _ = build_pipeline(model_key, k=K_SNIPPETS, tau=TAU)
    best = {"accuracy": -1.0, "k": K_SNIPPETS, "tau": TAU}
    results = []
    try:
        # Prefetch cache with default restructure+search once using arafactflow path
        # For grid we only vary K/tau on cached ranked lists — restructure+search once.
        cache_dir = _result_path("e0", model_key, "ranked_cache.jsonl")
        ranked_map = {}
        if cache_dir.exists():
            with cache_dir.open(encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    ranked_map[obj["id"]] = obj
        for _, row in tqdm(val.iterrows(), total=len(val), desc="e0-prefetch"):
            rid = str(row["id"])
            if rid in ranked_map:
                continue
            # restructure + search + rank once
            from .prompts import format_claim_restructure

            rs = llm.restructure_claim(format_claim_restructure(row["text"]))
            claim = rs["claim"] or row["text"]
            ev = pipe._select_evidence(claim, use_cache=True)
            obj = {
                "id": rid,
                "gold": row["label"],
                "restructured": claim,
                "ranked": ev["all_ranked"],
            }
            _append_jsonl(cache_dir, obj)
            ranked_map[rid] = obj

        for k in K_GRID:
            for tau in TAU_GRID:
                preds = []
                golds = []
                for rid, obj in ranked_map.items():
                    ranked = obj["ranked"]
                    r_max = ranked[0]["score"] if ranked else 0.0
                    if r_max >= tau:
                        selected = ranked[:k]
                        from .prompts import format_fact_checking

                        prompt = format_fact_checking(obj["restructured"], selected)
                    else:
                        from .prompts import format_prompt_only

                        prompt = format_prompt_only(obj["restructured"])
                    pred = llm.predict_label(prompt)
                    label = pred["label"] or "Fake"
                    preds.append(label)
                    golds.append(obj["gold"])
                m = compute_binary_metrics(golds, preds)
                entry = {"k": k, "tau": tau, **m}
                results.append(entry)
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
) -> dict:
    tag = f"{dataset_name}_{split_name}_{model_key}_{mode}"
    if adapter_path:
        tag += "_lora"
    jsonl = _result_path("preds", f"{tag}.jsonl")
    pipe, llm, _ = build_pipeline(
        model_key,
        adapter_path=adapter_path,
        with_search=mode not in {"prompt_only", "restructure_only"},
        k=k,
        tau=tau,
    )
    # restructure_only still needs no searcher — pipeline handles it
    if mode == "restructure_only":
        pipe.searcher = None
        pipe.ranker = None
    try:
        pred_df = run_dataframe(pipe, df, mode=mode, out_jsonl=jsonl)
    finally:
        llm.unload()
    metrics = metrics_from_jsonl(pred_df)
    triv = trivial_baselines(df["label"].tolist())
    out = {
        "dataset": dataset_name,
        "split": split_name,
        "model": model_key,
        "mode": mode,
        "adapter": adapter_path,
        "metrics": metrics,
        "trivial": triv,
        "pred_path": str(jsonl),
    }
    _save_json(_result_path("e1", f"{tag}.json"), out)
    return out


def run_e1_main(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    modes: Iterable[Mode] = ("prompt_only", "arafactflow"),
) -> list[dict]:
    prep = prepare_datasets()
    outputs = []
    eval_sets = {
        ("infodemic", "test"): prep["splits"]["test"],
        ("rumors", "full"): prep["datasets"]["rumors"],
        ("ans", "full"): prep["datasets"]["ans"],
    }
    for model_key in model_keys:
        for mode in modes:
            for (ds, split), df in eval_sets.items():
                outputs.append(run_mode_on_split(model_key, ds, split, mode, df))
    _save_json(_result_path("e1_main_summary.json"), outputs)
    return outputs


def run_e2_lora(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    skip_train: bool = False,
) -> list[dict]:
    prep = prepare_datasets()
    outputs = []
    for model_key in model_keys:
        adapter = LORA_DIR / model_key / "best"
        if not skip_train or not adapter.exists():
            adapter = train_lora(
                model_key,
                prep["splits"]["train"],
                prep["splits"]["val"],
                output_dir=LORA_DIR / model_key,
            )
        eval_sets = {
            ("infodemic", "test"): prep["splits"]["test"],
            ("rumors", "full"): prep["datasets"]["rumors"],
            ("ans", "full"): prep["datasets"]["ans"],
        }
        for (ds, split), df in eval_sets.items():
            outputs.append(
                run_mode_on_split(
                    model_key,
                    ds,
                    split,
                    mode="prompt_only",  # LoRA is classification without RAG
                    df=df,
                    adapter_path=str(adapter),
                )
            )
    _save_json(_result_path("e2_lora_summary.json"), outputs)
    return outputs


# ---------------------------------------------------------------------------
# E3 — stability
# ---------------------------------------------------------------------------
def run_e3_stability(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
    seeds: Iterable[int] = STABILITY_SEEDS,
) -> dict:
    prep = prepare_datasets()
    eval_sets = {
        ("infodemic", "test"): prep["splits"]["test"],
        ("rumors", "full"): prep["datasets"]["rumors"],
        ("ans", "full"): prep["datasets"]["ans"],
    }
    summary = {}
    for model_key in model_keys:
        for (ds, split), df in eval_sets.items():
            f1s = []
            for seed in seeds:
                kw = stability_gen_kwargs(seed)
                tag = f"{ds}_{split}_{model_key}_seed{seed}"
                jsonl = _result_path("stability", f"{tag}.jsonl")
                pipe, llm, _ = build_pipeline(model_key)
                try:
                    pred_df = run_dataframe(
                        pipe,
                        df,
                        mode="arafactflow",
                        out_jsonl=jsonl,
                        use_cache=True,
                        **kw,
                    )
                finally:
                    llm.unload()
                m = metrics_from_jsonl(pred_df)
                f1s.append(m["f1"])
            key = f"{ds}:{model_key}"
            summary[key] = stability_summary(f1s)
    _save_json(_result_path("e3_stability.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# E4 / E5 — ablations
# ---------------------------------------------------------------------------
def run_e4_e5_ablations(
    model_keys: Iterable[str] = ("allam", "silma", "fanar"),
) -> dict:
    prep = prepare_datasets()
    eval_sets = {
        ("infodemic", "test"): prep["splits"]["test"],
        ("rumors", "full"): prep["datasets"]["rumors"],
        ("ans", "full"): prep["datasets"]["ans"],
    }
    rows = []
    for model_key in model_keys:
        for (ds, split), df in eval_sets.items():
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
                done_full = _load_done_ids(jsonl_full)
                for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{model_key}-{ds}-pair"):
                    rid = str(row["id"])
                    if rid in done_full:
                        continue
                    paired = pipe.run_arafactflow_and_oneshot(row["text"], use_cache=True)
                    for mname, result in paired.items():
                        path = jsonl_full if mname == "arafactflow" else jsonl_one
                        _append_jsonl(
                            path,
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
                for mname, path in (
                    ("arafactflow", jsonl_full),
                    ("oneshot_rag", jsonl_one),
                ):
                    pred_df = pd.DataFrame(
                        [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
                    ) if path.exists() else pd.DataFrame()
                    metrics_by_mode[mname] = metrics_from_jsonl(pred_df)
            finally:
                llm.unload()

            f1_search = metrics_by_mode.get("arafactflow", {}).get("f1")
            f1_nosearch = metrics_by_mode.get("restructure_only", {}).get("f1")
            rows.append(
                {
                    "dataset": ds,
                    "model": model_key,
                    "retrieval_rank_only_f1": metrics_by_mode.get("retrieval_rank_only", {}).get("f1"),
                    "oneshot_rag_f1": metrics_by_mode.get("oneshot_rag", {}).get("f1"),
                    "arafactflow_f1": f1_search,
                    "restructure_only_f1": f1_nosearch,
                    "relative_impact": relative_impact(f1_search or 0, f1_nosearch or 0)
                    if f1_search is not None and f1_nosearch is not None
                    else None,
                    "metrics_by_mode": metrics_by_mode,
                }
            )
    _save_json(_result_path("e4_e5_ablations.json"), rows)
    flat = []
    for r in rows:
        flat.append(
            {
                "dataset": r["dataset"],
                "model": r["model"],
                "retrieval_rank_only": r["retrieval_rank_only_f1"],
                "oneshot_rag": r["oneshot_rag_f1"],
                "arafactflow": r["arafactflow_f1"],
                "restructure_only": r["restructure_only_f1"],
                "relative_impact": r["relative_impact"],
            }
        )
    pd.DataFrame(flat).to_csv(_result_path("e4_e5_ablations.csv"), index=False)
    return {"rows": rows}


# ---------------------------------------------------------------------------
# E7 — embedding comparison
# ---------------------------------------------------------------------------
def run_e7_embeddings(
    model_key: str = EMBEDDING_COMPARE_BACKBONE,
    max_samples: int | None = None,
) -> dict:
    prep = prepare_datasets()
    val = prep["splits"]["val"]
    if max_samples:
        val = val.head(max_samples)
    out = {}
    for embed_name in ("arabert", "marbert"):
        tag = f"infodemic_val_{model_key}_{embed_name}"
        jsonl = _result_path("embeddings", f"{tag}.jsonl")
        pipe, llm, _ = build_pipeline(model_key, embed_name=embed_name)
        try:
            pred_df = run_dataframe(pipe, val, mode="arafactflow", out_jsonl=jsonl)
        finally:
            llm.unload()
        out[embed_name] = metrics_from_jsonl(pred_df)
    _save_json(_result_path("e7_embeddings.json"), out)
    return out


# ---------------------------------------------------------------------------
# E8 / E9 — computational cost
# ---------------------------------------------------------------------------
def run_e8_e9_cost(
    model_key: str = COST_BACKBONE,
    n: int = COST_SAMPLE_SIZE,
    force_live: bool = True,
) -> dict:
    prep = prepare_datasets()
    sample = prep["splits"]["val"].sample(
        n=min(n, len(prep["splits"]["val"])), random_state=42
    ).reset_index(drop=True)

    import numpy as np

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
        # prompt_only
        prompt_results = []
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="cost-prompt_only"):
            prompt_results.append(
                pipe.run(row["text"], mode="prompt_only", use_cache=True, force_live=False)
            )
        summary["prompt_only"] = _pack_stats("prompt_only", prompt_results)

        # retrieval_rank_only
        retr_results = []
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="cost-retrieval"):
            retr_results.append(
                pipe.run(
                    row["text"],
                    mode="retrieval_rank_only",
                    use_cache=not force_live,
                    force_live=force_live,
                )
            )
        summary["retrieval_rank_only"] = _pack_stats("retrieval_rank_only", retr_results)

        # arafactflow + oneshot share one live search/restructure pass
        full_results, one_results = [], []
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="cost-pair"):
            paired = pipe.run_arafactflow_and_oneshot(
                row["text"], use_cache=not force_live, force_live=force_live
            )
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


def prefetch_search_cache(
    model_key: str = "silma",
    datasets: Iterable[str] | None = None,
) -> dict:
    """Restructure (once) + cache Serper for eval claims to save quota."""
    prep = prepare_datasets()
    targets = {
        "infodemic_test": prep["splits"]["test"],
        "infodemic_val": prep["splits"]["val"],
        "rumors": prep["datasets"]["rumors"],
        "ans": prep["datasets"]["ans"],
    }
    if datasets:
        targets = {k: v for k, v in targets.items() if k in datasets or k.split("_")[0] in datasets}

    pipe, llm, searcher = build_pipeline(model_key)
    n_cached = 0
    try:
        from .prompts import format_claim_restructure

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


def aggregate_tables() -> dict[str, pd.DataFrame]:
    """Load available JSON summaries into paper-like tables."""
    tables = {}
    e1 = _result_path("e1_main_summary.json")
    e2 = _result_path("e2_lora_summary.json")
    rows = []
    for path, category in ((e1, "baseline_or_flow"), (e2, "lora")):
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            m = item.get("metrics") or {}
            rows.append(
                {
                    "category": "Fine-Tuned"
                    if item.get("adapter")
                    else ("AraFactFlow" if item.get("mode") == "arafactflow" else "Baseline"),
                    "dataset": item.get("dataset"),
                    "model": item.get("model"),
                    "mode": item.get("mode"),
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "f1": m.get("f1"),
                    "accuracy": m.get("accuracy"),
                }
            )
    if rows:
        tables["tables_5_7"] = pd.DataFrame(rows)
        tables["tables_5_7"].to_csv(_result_path("tables_5_7.csv"), index=False)

    abl = _result_path("e4_e5_ablations.csv")
    if abl.exists():
        tables["tables_9_10"] = pd.read_csv(abl)

    stab = _result_path("e3_stability.json")
    if stab.exists():
        tables["table_8"] = pd.DataFrame(
            [
                {"key": k, **v}
                for k, v in json.loads(stab.read_text(encoding="utf-8")).items()
            ]
        )
        tables["table_8"].to_csv(_result_path("table_8.csv"), index=False)

    emb = _result_path("e7_embeddings.json")
    if emb.exists():
        tables["table_11"] = pd.DataFrame(
            [{"embedding": k, **v} for k, v in json.loads(emb.read_text(encoding="utf-8")).items()]
        )
        tables["table_11"].to_csv(_result_path("table_11.csv"), index=False)

    cost = _result_path("e8_e9_cost.csv")
    if cost.exists():
        tables["table_12"] = pd.read_csv(cost)
    return tables
