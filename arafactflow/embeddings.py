"""AraBERT / MARBERT mean-pooled embeddings + cosine ranking."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .config import ARABERT_ID, MARBERT_ID, get_hf_token


class EmbeddingRanker:
    def __init__(self, model_id: str = ARABERT_ID, device: str | None = None, max_length: int = 256):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        token = get_hf_token()
        kwargs = {"token": token} if token else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
        self.model = AutoModel.from_pretrained(model_id, **kwargs)
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length

    @torch.inference_mode()
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        outputs = self.model(**batch)
        # Mean pool with attention mask
        last = outputs.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).expand(last.size()).float()
        summed = (last * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        emb = summed / counts
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.detach().cpu().numpy().astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def rank_snippets(self, claim: str, snippets: list[dict]) -> list[dict]:
        """Return snippets sorted by cosine similarity desc, with 'score' field."""
        if not snippets:
            return []
        texts = [s.get("snippet") or s.get("title") or "" for s in snippets]
        claim_vec = self.encode_one(claim)
        snip_vecs = self.encode(texts)
        ranked = []
        for s, vec in zip(snippets, snip_vecs):
            item = dict(s)
            item["score"] = self.cosine(claim_vec, vec)
            ranked.append(item)
        ranked.sort(key=lambda x: x["score"], reverse=True)
        # reassign rank by similarity
        for i, item in enumerate(ranked, start=1):
            item["sim_rank"] = i
        return ranked


def build_ranker(name: str = "arabert", device: str | None = None) -> EmbeddingRanker:
    name = name.lower()
    if name in {"arabert", "ara"}:
        return EmbeddingRanker(ARABERT_ID, device=device)
    if name in {"marbert", "mar"}:
        return EmbeddingRanker(MARBERT_ID, device=device)
    raise ValueError(f"Unknown embedding model: {name}")
