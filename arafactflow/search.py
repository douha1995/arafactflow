"""Serper Google Search client with disk cache (Sec 4.5)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import (
    CACHE_DIR,
    N_RESULTS,
    SERPER_API_URL,
    SERPER_GL,
    SERPER_HL,
    ensure_dirs,
    get_serper_api_key,
)


def normalize_query(query: str) -> str:
    return " ".join((query or "").strip().split())


def cache_key(query: str) -> str:
    return hashlib.sha256(normalize_query(query).encode("utf-8")).hexdigest()


class SerperSearchClient:
    """One Arabic query per claim; organic snippets only; gl=eg, hl=ar."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        n: int = N_RESULTS,
        gl: str = SERPER_GL,
        hl: str = SERPER_HL,
        timeout: float = 30.0,
        sleep_s: float = 0.05,
    ):
        ensure_dirs()
        self.api_key = api_key or get_serper_api_key()
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.n = n
        self.gl = gl
        self.hl = hl
        self.timeout = timeout
        self.sleep_s = sleep_s
        self.live_calls = 0
        self.cache_hits = 0

    def _cache_path(self, query: str) -> Path:
        return self.cache_dir / f"{cache_key(query)}.json"

    def load_cached(self, query: str) -> dict[str, Any] | None:
        path = self._cache_path(query)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as f:
            return json.load(f)

    def save_cache(self, payload: dict[str, Any]) -> Path:
        path = self._cache_path(payload["query"])
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    def _live_search(self, query: str) -> dict[str, Any]:
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        # Paper: no location / google_domain parameters
        body = {
            "q": query,
            "gl": self.gl,
            "hl": self.hl,
            "num": self.n,
        }
        resp = requests.post(
            SERPER_API_URL,
            headers=headers,
            json=body,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        organic = data.get("organic") or []
        # Use organic only; exclude ads / answer boxes by ignoring those keys
        results = []
        for rank, item in enumerate(organic[: self.n], start=1):
            results.append(
                {
                    "rank": rank,
                    "url": item.get("link") or item.get("url") or "",
                    "title": item.get("title") or "",
                    "snippet": item.get("snippet") or "",
                    "date": item.get("date") or item.get("datePublished") or None,
                }
            )
        payload = {
            "query": normalize_query(query),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "gl": self.gl,
            "hl": self.hl,
            "n": self.n,
            "results": results,
            "raw_keys": sorted(list(data.keys())),
        }
        self.live_calls += 1
        if self.sleep_s:
            time.sleep(self.sleep_s)
        return payload

    def search(self, query: str, use_cache: bool = True, force_live: bool = False) -> dict[str, Any]:
        q = normalize_query(query)
        if not q:
            return {
                "query": "",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "gl": self.gl,
                "hl": self.hl,
                "n": self.n,
                "results": [],
            }
        if use_cache and not force_live:
            cached = self.load_cached(q)
            if cached is not None:
                self.cache_hits += 1
                return cached
        payload = self._live_search(q)
        self.save_cache(payload)
        return payload

    def get_snippets(self, query: str, use_cache: bool = True, force_live: bool = False) -> list[dict]:
        payload = self.search(query, use_cache=use_cache, force_live=force_live)
        return list(payload.get("results") or [])
