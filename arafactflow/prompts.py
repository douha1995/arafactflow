"""Verbatim Table 1 prompts + evidence-free fallback (Sec 3.5)."""

from __future__ import annotations

import re
from typing import Iterable

from .config import LABEL_FAKE, LABEL_REAL

# ---------------------------------------------------------------------------
# Table 1 — Claim Detection and Restructuring
# ---------------------------------------------------------------------------
CLAIM_RESTRUCTURE_TEMPLATE = (
    "You are an expert in extracting factual claims from Arabic social media posts "
    "and news articles. Identify and isolate the main verifiable factual claim from "
    "the provided text. The extracted claim must be clear and meaningful, written "
    "only in Arabic, and free of hashtags, links, emojis, and unrelated content. "
    "Return only the extracted Arabic claim.\n"
    "Input: {input}\n"
    "Rewritten claim:"
)

# ---------------------------------------------------------------------------
# Table 1 — Fact-Checking (with evidence)
# ---------------------------------------------------------------------------
FACT_CHECKING_TEMPLATE = (
    "You are an experienced fact-checker with expertise in verifying factual claims. "
    "Determine whether the provided evidence supports or refutes the Arabic claim. "
    "Return exactly one label: Real or Fake.\n"
    "Claim: {claim}\n"
    "Evidence:\n"
    "{evidence}\n"
    "Label:"
)

# ---------------------------------------------------------------------------
# Table 1 — Prompt-only Zero-Shot Baseline
# (also used as evidence-free fallback on the restructured claim)
# ---------------------------------------------------------------------------
PROMPT_ONLY_TEMPLATE = (
    "You are an experienced fact-checker. Classify the following Arabic claim as "
    "Real or Fake. Return exactly one label: Real or Fake.\n"
    "Claim: {claim}\n"
    "Label:"
)

# LoRA supervised instruction template (causal LM)
LORA_INSTRUCTION_TEMPLATE = (
    "You are an experienced fact-checker. Classify the following Arabic claim as "
    "Real or Fake. Return exactly one label: Real or Fake.\n"
    "Claim: {claim}\n"
    "Label: {label}"
)


def format_claim_restructure(input_text: str) -> str:
    return CLAIM_RESTRUCTURE_TEMPLATE.format(input=input_text)


def format_evidence_block(snippets: Iterable[dict]) -> str:
    """Format ranked snippets as [{rank}] {title}: {snippet}."""
    lines = []
    for i, s in enumerate(snippets, start=1):
        title = (s.get("title") or "").strip()
        snippet = (s.get("snippet") or "").strip()
        if title:
            lines.append(f"[{i}] {title}: {snippet}")
        else:
            lines.append(f"[{i}] {snippet}")
    return "\n".join(lines)


def format_fact_checking(claim: str, evidence_snippets: Iterable[dict]) -> str:
    return FACT_CHECKING_TEMPLATE.format(
        claim=claim,
        evidence=format_evidence_block(evidence_snippets),
    )


def format_prompt_only(claim: str) -> str:
    """Prompt-only baseline and evidence-free fallback."""
    return PROMPT_ONLY_TEMPLATE.format(claim=claim)


def format_lora_example(claim: str, label: str) -> str:
    return LORA_INSTRUCTION_TEMPLATE.format(claim=claim, label=label)


_LABEL_RE = re.compile(r"\b(Real|Fake)\b", re.IGNORECASE)


def parse_veracity_label(text: str) -> str | None:
    """Extract Real/Fake from model output; None if unparseable."""
    if not text:
        return None
    # Prefer last explicit label occurrence
    matches = _LABEL_RE.findall(text.strip())
    if not matches:
        lowered = text.strip().lower()
        if "fake" in lowered and "real" not in lowered:
            return LABEL_FAKE
        if "real" in lowered and "fake" not in lowered:
            return LABEL_REAL
        return None
    last = matches[-1].capitalize()
    if last.lower() == "fake":
        return LABEL_FAKE
    if last.lower() == "real":
        return LABEL_REAL
    return None


def clean_restructured_claim(text: str) -> str:
    """Strip common wrappers from restructure output."""
    if not text:
        return ""
    out = text.strip()
    # Drop leading labels the model sometimes echoes
    for prefix in ("Rewritten claim:", "Claim:", "Extracted claim:"):
        if out.lower().startswith(prefix.lower()):
            out = out[len(prefix) :].strip()
    # First non-empty line
    for line in out.splitlines():
        line = line.strip()
        if line:
            return line
    return out
