"""AraFactFlow Algorithm 1 + ablation modes (Sec 3, 5.4)."""

from __future__ import annotations

import time
from typing import Any, Literal

from .config import K_SNIPPETS, LABEL_FAKE, LABEL_REAL, TAU
from .embeddings import EmbeddingRanker
from .llm import LLMBackend
from .prompts import (
    format_claim_restructure,
    format_fact_checking,
    format_prompt_only,
)
from .search import SerperSearchClient

Mode = Literal[
    "prompt_only",
    "restructure_only",
    "retrieval_rank_only",
    "oneshot_rag",
    "arafactflow",
]


class AraFactFlowPipeline:
    def __init__(
        self,
        llm: LLMBackend,
        searcher: SerperSearchClient | None = None,
        ranker: EmbeddingRanker | None = None,
        k: int = K_SNIPPETS,
        tau: float = TAU,
    ):
        self.llm = llm
        self.searcher = searcher
        self.ranker = ranker
        self.k = k
        self.tau = tau

    def _require_retrieval(self) -> None:
        if self.searcher is None or self.ranker is None:
            raise RuntimeError("searcher and ranker required for retrieval modes")

    def _select_evidence(
        self,
        query: str,
        use_cache: bool = True,
        force_live: bool = False,
    ) -> dict[str, Any]:
        """Search, rank, gate by r_max >= tau, then TopK over full ranked S."""
        self._require_retrieval()
        t0 = time.perf_counter()
        payload = self.searcher.search(query, use_cache=use_cache, force_live=force_live)
        search_s = time.perf_counter() - t0
        snippets = list(payload.get("results") or [])

        t1 = time.perf_counter()
        ranked = self.ranker.rank_snippets(query, snippets)
        embed_s = time.perf_counter() - t1

        r_max = ranked[0]["score"] if ranked else 0.0
        used_fallback = r_max < self.tau
        selected = [] if used_fallback else ranked[: self.k]
        return {
            "query": query,
            "all_ranked": ranked,
            "selected": selected,
            "r_max": r_max,
            "used_fallback": used_fallback,
            "search_s": search_s,
            "embed_s": embed_s,
            "n_embeddings": 1 + len(snippets),  # claim + snippets
            "cache_query": payload.get("query"),
        }

    def run(
        self,
        text: str,
        mode: Mode = "arafactflow",
        use_cache: bool = True,
        force_live: bool = False,
        do_sample: bool = False,
        temperature: float = 1.0,
        seed: int | None = None,
        precomputed_evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one claim through the selected mode."""
        t_all = time.perf_counter()
        timings: dict[str, float] = {}
        llm_calls = 0
        search_queries = 0
        n_embeddings = 0
        input_tokens = 0
        output_tokens = 0
        restructured = None
        used_fallback = False
        selected: list[dict] = []
        all_ranked: list[dict] = []
        r_max = None
        evidence_info: dict[str, Any] | None = None

        gen_kw = dict(do_sample=do_sample, temperature=temperature, seed=seed)

        if mode == "prompt_only":
            prompt = format_prompt_only(text)
            t0 = time.perf_counter()
            pred = self.llm.predict_label(prompt, **gen_kw)
            timings["verify"] = time.perf_counter() - t0
            llm_calls = 1
            input_tokens += pred["input_tokens"]
            output_tokens += pred["output_tokens"]
            label = pred["label"] or LABEL_REAL  # unparseable → count via metrics mismatch risk; keep None?
            # Prefer leaving invalid as Fake? Paper expects Real/Fake. Mark invalid separately.
            if pred["label"] is None:
                label = LABEL_FAKE  # conservative; also store invalid flag
            result = {
                "mode": mode,
                "input_text": text,
                "restructured_claim": None,
                "label": label,
                "raw_label_text": pred.get("text"),
                "label_valid": pred["label"] is not None,
                "used_fallback": False,
                "selected_evidence": [],
                "r_max": None,
                "llm_calls": llm_calls,
                "search_queries": 0,
                "n_embeddings": 0,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "timings": timings,
                "total_s": time.perf_counter() - t_all,
            }
            return result

        # Modes that restructure
        needs_restructure = mode in {
            "restructure_only",
            "oneshot_rag",
            "arafactflow",
        }
        if needs_restructure:
            t0 = time.perf_counter()
            rs = self.llm.restructure_claim(format_claim_restructure(text), **gen_kw)
            timings["restructure"] = time.perf_counter() - t0
            llm_calls += 1
            input_tokens += rs["input_tokens"]
            output_tokens += rs["output_tokens"]
            restructured = rs["claim"] or text
        else:
            restructured = text

        if mode == "restructure_only":
            prompt = format_prompt_only(restructured)
            t0 = time.perf_counter()
            pred = self.llm.predict_label(prompt, **gen_kw)
            timings["verify"] = time.perf_counter() - t0
            llm_calls += 1
            input_tokens += pred["input_tokens"]
            output_tokens += pred["output_tokens"]
            label = pred["label"] if pred["label"] is not None else LABEL_FAKE
            return {
                "mode": mode,
                "input_text": text,
                "restructured_claim": restructured,
                "label": label,
                "raw_label_text": pred.get("text"),
                "label_valid": pred["label"] is not None,
                "used_fallback": True,  # no evidence by design
                "selected_evidence": [],
                "r_max": None,
                "llm_calls": llm_calls,
                "search_queries": 0,
                "n_embeddings": 0,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "timings": timings,
                "total_s": time.perf_counter() - t_all,
            }

        # Retrieval modes
        if precomputed_evidence is not None:
            evidence_info = precomputed_evidence
        else:
            if mode == "retrieval_rank_only":
                query = text
            else:
                # oneshot_rag and arafactflow: search with restructured claim
                query = restructured
            evidence_info = self._select_evidence(
                query, use_cache=use_cache, force_live=force_live
            )
            search_queries = 1

        timings["search"] = evidence_info.get("search_s", 0.0)
        timings["embed"] = evidence_info.get("embed_s", 0.0)
        n_embeddings = evidence_info.get("n_embeddings", 0)
        selected = evidence_info.get("selected") or []
        all_ranked = evidence_info.get("all_ranked") or []
        used_fallback = bool(evidence_info.get("used_fallback"))
        r_max = evidence_info.get("r_max")

        # Build verifier prompt
        if mode == "retrieval_rank_only":
            claim_for_verify = text
        elif mode == "oneshot_rag":
            claim_for_verify = text  # raw post + same evidence
        else:  # arafactflow
            claim_for_verify = restructured

        if used_fallback or not selected:
            prompt = format_prompt_only(claim_for_verify)
            used_fallback = True
        else:
            prompt = format_fact_checking(claim_for_verify, selected)

        t0 = time.perf_counter()
        pred = self.llm.predict_label(prompt, **gen_kw)
        timings["verify"] = time.perf_counter() - t0
        llm_calls += 1
        input_tokens += pred["input_tokens"]
        output_tokens += pred["output_tokens"]
        label = pred["label"] if pred["label"] is not None else LABEL_FAKE

        return {
            "mode": mode,
            "input_text": text,
            "restructured_claim": restructured if needs_restructure else None,
            "label": label,
            "raw_label_text": pred.get("text"),
            "label_valid": pred["label"] is not None,
            "used_fallback": used_fallback,
            "selected_evidence": selected,
            "all_ranked": all_ranked,
            "r_max": r_max,
            "llm_calls": llm_calls,
            "search_queries": search_queries,
            "n_embeddings": n_embeddings,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "timings": timings,
            "total_s": time.perf_counter() - t_all,
            "search_query": evidence_info.get("query"),
        }

    def run_arafactflow_and_oneshot(
        self,
        text: str,
        use_cache: bool = True,
        force_live: bool = False,
        **gen_kw,
    ) -> dict[str, dict[str, Any]]:
        """
        Shared evidence for fair Table 9 comparison:
        restructure once, search/rank once, then verify both ways.
        """
        t0 = time.perf_counter()
        rs = self.llm.restructure_claim(format_claim_restructure(text), **gen_kw)
        restructure_s = time.perf_counter() - t0
        restructured = rs["claim"] or text

        evidence = self._select_evidence(
            restructured, use_cache=use_cache, force_live=force_live
        )

        # Full AraFactFlow verify
        if evidence["used_fallback"] or not evidence["selected"]:
            prompt_full = format_prompt_only(restructured)
        else:
            prompt_full = format_fact_checking(restructured, evidence["selected"])
        t1 = time.perf_counter()
        pred_full = self.llm.predict_label(prompt_full, **gen_kw)
        verify_full_s = time.perf_counter() - t1

        # One-shot: raw + same evidence
        if evidence["used_fallback"] or not evidence["selected"]:
            prompt_one = format_prompt_only(text)
        else:
            prompt_one = format_fact_checking(text, evidence["selected"])
        t2 = time.perf_counter()
        pred_one = self.llm.predict_label(prompt_one, **gen_kw)
        verify_one_s = time.perf_counter() - t2

        def pack(mode, pred, claim_field, verify_s, composed_total=None):
            return {
                "mode": mode,
                "input_text": text,
                "restructured_claim": restructured,
                "label": pred["label"] if pred["label"] is not None else LABEL_FAKE,
                "raw_label_text": pred.get("text"),
                "label_valid": pred["label"] is not None,
                "used_fallback": evidence["used_fallback"],
                "selected_evidence": evidence["selected"],
                "r_max": evidence["r_max"],
                "llm_calls": 2,
                "search_queries": 1,
                "n_embeddings": evidence["n_embeddings"],
                "input_tokens": rs["input_tokens"] + pred["input_tokens"],
                "output_tokens": rs["output_tokens"] + pred["output_tokens"],
                "timings": {
                    "restructure": restructure_s,
                    "search": evidence["search_s"],
                    "embed": evidence["embed_s"],
                    "verify": verify_s,
                },
                "total_s": composed_total
                if composed_total is not None
                else (restructure_s + evidence["search_s"] + evidence["embed_s"] + verify_s),
            }

        full = pack(
            "arafactflow",
            pred_full,
            restructured,
            verify_full_s,
        )
        # Paper: oneshot time is composed (restructure+search+rank + its verify)
        oneshot = pack(
            "oneshot_rag",
            pred_one,
            text,
            verify_one_s,
            composed_total=restructure_s
            + evidence["search_s"]
            + evidence["embed_s"]
            + verify_one_s,
        )
        return {"arafactflow": full, "oneshot_rag": oneshot}
