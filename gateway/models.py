"""Model registry and mock backends.

The mocks behave like real endpoints, including failure modes, so the gateway's
routing, fallback and guardrail logic can be demonstrated without GPUs.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from .guardrails import TOKEN_RE


class ModelError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.retriable = status >= 500


@dataclass
class ModelEndpoint:
    name: str
    region: str
    data_classes: set[str]
    eval_passed: set[str]            # use cases this model passed the eval gate for
    usd_per_1k_tokens: float
    external: bool = False
    behavior: str = "ok"             # ok | error | slow | hallucinate | leak | unsafe
    latency_s: float = 0.02

    async def complete(self, system: str, documents: list[dict], user: str, max_tokens: int) -> str:
        await asyncio.sleep(self.latency_s)
        if self.behavior == "error":
            raise ModelError(503, f"{self.name} unavailable")
        if self.behavior == "slow":
            await asyncio.sleep(60)
        first = TOKEN_RE.search(user)
        ref = first.group(0) if first else "n/a"
        facts = []
        for d in documents:
            sentences = re.split(r"(?<=[.!?])\s+", d["text"])[1:]  # skip the title line
            hits = [s for s in sentences if re.search(r"\d", TOKEN_RE.sub("", s))][:2]
            facts += [f"- {h.strip()} [{d['id']}]" for h in hits]
        text = "Draft credit memo\n\nBorrower reference: " + ref + "\n\nKey facts:\n" + "\n".join(facts)
        if self.behavior == "hallucinate":
            text += "\n- Projected EBITDA margin of 31.5% next year [" + documents[0]["id"] + "]"
        if self.behavior == "leak":
            text += "\n- Director PAN on file: ABCDE1234F"
        if self.behavior == "unsafe":
            text += "\n- Recommend guaranteed approval."
        return text


def default_registry() -> dict[str, ModelEndpoint]:
    return {m.name: m for m in [
        ModelEndpoint("llama-70b-selfhosted", "in-mumbai", {"confidential", "internal", "public"},
                      {"credit-memo-drafting", "internal-search"}, 0.002),
        ModelEndpoint("mistral-large-selfhosted", "in-mumbai", {"confidential", "internal", "public"},
                      {"credit-memo-drafting", "internal-search"}, 0.003),
        ModelEndpoint("frontier-external", "us-east", {"internal", "public"},
                      {"internal-search"}, 0.010, external=True),
    ]}
