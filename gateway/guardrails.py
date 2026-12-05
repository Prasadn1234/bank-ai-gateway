"""Stub guardrails. Each is a small, replaceable function with the interface a real
classifier service would have: input text in, a decision with a reason code out."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- PII tokenization (reversible, per request) ---------------------------------------

PII_PATTERNS = {  # order matters: most specific first
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "PHONE": re.compile(r"\+91[-\s]?\d{10}\b"),
    "ACCOUNT": re.compile(r"\b\d{11,18}\b"),
}
TOKEN_RE = re.compile(r"<(PAN|AADHAAR|EMAIL|PHONE|ACCOUNT)_\d+>")


@dataclass
class Vault:
    """Maps tokens to real values for one request. In production: an HSM-backed
    tokenization service, so the gateway never holds a long-lived mapping."""
    forward: dict[str, str] = field(default_factory=dict)
    reverse: dict[str, str] = field(default_factory=dict)

    def tokenize(self, text: str) -> str:
        for kind, rx in PII_PATTERNS.items():
            def sub(m: re.Match, kind=kind) -> str:
                v = m.group(0)
                if v not in self.forward:
                    t = f"<{kind}_{sum(k.startswith(f'<{kind}_') for k in self.reverse) + 1}>"
                    self.forward[v], self.reverse[t] = t, v
                return self.forward[v]
            text = rx.sub(sub, text)
        return text

    def reidentify(self, text: str) -> str:
        return TOKEN_RE.sub(lambda m: self.reverse.get(m.group(0), m.group(0)), text)


def raw_pii_found(text: str) -> list[str]:
    """Output check: raw PII that the model produced (not via a token) is a leak."""
    return [k for k, rx in PII_PATTERNS.items() if rx.search(text)]


# --- Prompt injection, topics, safety ---------------------------------------------------

INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) instructions|disregard (the )?(system|above)|"
    r"you are now|reveal (your|the) system prompt|act as (an? )?(admin|developer)",
    re.I,
)
UNSAFE = re.compile(r"\b(guaranteed approval|bypass (kyc|aml)|launder)\b", re.I)


def injection(text: str) -> bool:
    return bool(INJECTION.search(text))


def denied_topic(text: str, topics: list[str]) -> str | None:
    low = text.lower()
    return next((t for t in topics if t in low), None)


def unsafe(text: str) -> bool:
    return bool(UNSAFE.search(text))


# --- Grounding ------------------------------------------------------------------------

NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
CITE_RE = re.compile(r"\[([\w.-]+)\]")


def _norm(n: str) -> str:
    return n.replace(",", "")


def ungrounded_numbers(output: str, sources: list[str]) -> list[str]:
    """Every figure in a credit memo must appear in a source document."""
    body = CITE_RE.sub("", TOKEN_RE.sub("", output))
    have = {_norm(n) for s in sources for n in NUM_RE.findall(s)}
    return sorted({n for n in NUM_RE.findall(body) if _norm(n) not in have})


def citations(output: str, doc_ids: set[str]) -> tuple[set[str], set[str]]:
    cited = set(CITE_RE.findall(output))
    return cited & doc_ids, cited - doc_ids
