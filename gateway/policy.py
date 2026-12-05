"""Use-case policies, loaded from YAML and pinned by version."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Policy:
    use_case: str
    version: int
    enabled: bool
    risk_tier: str
    allowed_workloads: list[str]
    user_entitlement: str
    data_class: str
    region: str
    models: list[str]                      # primary first, then fallbacks, in order
    per_attempt_s: float
    deadline_s: float
    reidentify_scope: str
    input_guardrails: list[str]
    output_guardrails: list[str]
    fail_closed: bool
    denied_topics: list[str]
    output_stamp: str
    monthly_usd: float
    max_tokens: int
    rpm: int
    full_payload_audit: bool
    raw: dict = field(repr=False, default_factory=dict)


def _from_dict(d: dict) -> Policy:
    g = d["guardrails"]
    return Policy(
        use_case=d["use_case"], version=int(d["version"]), enabled=bool(d.get("enabled", True)),
        risk_tier=d["risk_tier"], allowed_workloads=list(d["allowed_workloads"]),
        user_entitlement=d["user_entitlement"], data_class=d["data_class"], region=d["region"],
        models=[d["models"]["primary"], *d["models"].get("fallback", [])],
        per_attempt_s=float(d["timeouts"]["per_attempt_s"]), deadline_s=float(d["timeouts"]["deadline_s"]),
        reidentify_scope=d["pii"]["reidentify_scope"],
        input_guardrails=list(g["input"]), output_guardrails=list(g["output"]),
        fail_closed=g.get("on_error", "fail_closed") == "fail_closed",
        denied_topics=[t.lower() for t in d.get("denied_topics", [])],
        output_stamp=d.get("output_stamp", ""),
        monthly_usd=float(d["budget"]["monthly_usd"]), max_tokens=int(d["budget"]["per_request_max_tokens"]),
        rpm=int(d["rate_limit"]["requests_per_minute"]),
        full_payload_audit=bool(d["audit"]["full_payload"]), raw=d,
    )


def load_policies(directory: Path) -> dict[str, Policy]:
    out: dict[str, Policy] = {}
    for f in sorted(directory.glob("*.yaml")):
        p = _from_dict(yaml.safe_load(f.read_text()))
        out[p.use_case] = p
    return out
